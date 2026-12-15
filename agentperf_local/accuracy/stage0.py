"""Run the Stage 0 step-mode KL divergence probe against an OpenAI-compatible server."""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import httpx
import orjson
from pydantic import BaseModel, SecretStr, model_validator

from agentperf_local.accuracy._io import write_bytes_atomic
from agentperf_local.accuracy.bundle import load_manifest, load_stage0_reference
from agentperf_local.accuracy.models import (
    GateStatus,
    GatingConfig,
    Stage0Cost,
    Stage0PositionScore,
    Stage0Prefix,
    Stage0ReferenceBundle,
    Stage0Report,
    Stage0SelfRepeatSummary,
    TokenDistribution,
)
from agentperf_local.client.endpoint import (
    MEASURED_USER_AGENT,
    normalize_base_url,
    url_is_cleartext_remote,
)
from agentperf_local.common.json_types import JsonObject, normalize_json_object
from agentperf_local.common.models import replace_fields
from agentperf_local.common.statistics import percentile

STAGE0_REPORT_FILENAME = "stage0_report.json"
STAGE0_POSITIONS_FILENAME = "stage0_positions.jsonl"
DEFAULT_STAGE0_TOP_K = 20
DEFAULT_STAGE0_CONCURRENCY = 2
DEFAULT_STAGE0_TIMEOUT_SECONDS = 300.0
DEFAULT_STAGE0_MAX_RETRIES = 4
HIGH_CONF_PROB_THRESHOLD = 0.9
_KL_EPS = 1e-9
_RETRYABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))
_FATAL_STATUS_CODES = frozenset((401, 403, 404))
_TOKEN_ID_PREFIX = "token_id:"


class _Stage0HttpError(RuntimeError):
    """Carry the HTTP status code for non-retryable Stage 0 responses."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class Stage0ProbeConfig(BaseModel, frozen=True):
    """Configure one Stage 0 KL probe run."""

    base_url: str
    model: str
    reference_model_id: str
    api_key: SecretStr | None = None
    bundle_dir: Path | None = None
    output_dir: Path | None = None
    top_k: int = DEFAULT_STAGE0_TOP_K
    concurrency: int = DEFAULT_STAGE0_CONCURRENCY
    timeout_seconds: float = DEFAULT_STAGE0_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_STAGE0_MAX_RETRIES
    prompt_cache: bool = True
    check_self_repeat: bool = False
    auto_self_repeat_on_red: bool = True
    max_docs: int | None = None

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        normalized = normalize_base_url(self.base_url)
        if self.api_key is not None and url_is_cleartext_remote(normalized):
            raise ValueError("refusing to send an API key over cleartext HTTP to a non-loopback host")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.max_docs is not None and self.max_docs < 1:
            raise ValueError("max_docs must be at least 1")
        return self


@dataclass(slots=True)
class _CostAccumulator:
    model: str
    requests: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    generated_tokens: int = 0
    positions: int = 0
    skipped_positions: int = 0
    wall_seconds: float = 0.0
    request_seconds: float = 0.0

    def snapshot(self) -> Stage0Cost:
        return Stage0Cost(
            model=self.model,
            requests=self.requests,
            prompt_tokens=self.prompt_tokens,
            cached_prompt_tokens=self.cached_prompt_tokens,
            generated_tokens=self.generated_tokens,
            positions=self.positions,
            skipped_positions=self.skipped_positions,
            wall_seconds=round(self.wall_seconds, 4),
            request_seconds=round(self.request_seconds, 4),
        )


@dataclass(slots=True)
class _StepProbeClient:
    base_url: str
    model: str
    api_key: SecretStr | None
    top_k: int
    timeout_seconds: float
    max_retries: int
    prompt_cache: bool
    _client: httpx.Client
    _lock: threading.Lock
    cost: _CostAccumulator

    @classmethod
    def create(
        cls,
        *,
        base_url: str,
        model: str,
        api_key: SecretStr | None,
        top_k: int,
        timeout_seconds: float,
        max_retries: int,
        prompt_cache: bool,
    ) -> _StepProbeClient:
        normalized = normalize_base_url(base_url)
        if api_key is not None and url_is_cleartext_remote(normalized):
            raise ValueError("refusing to send an API key over cleartext HTTP to a non-loopback host")
        client = httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=30.0))
        return cls(
            base_url=normalized,
            model=model,
            api_key=api_key,
            top_k=top_k,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            prompt_cache=prompt_cache,
            _client=client,
            _lock=threading.Lock(),
            cost=_CostAccumulator(model=model),
        )

    def close(self) -> None:
        self._client.close()

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": MEASURED_USER_AGENT}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        return headers

    def _post_completion(self, body: JsonObject) -> JsonObject:
        started = time.monotonic()
        url = f"{self.base_url}/completions"
        last_error: str = "unknown error"
        for attempt in range(self.max_retries):
            try:
                response = self._client.post(url, json=body, headers=self._headers())
            except httpx.TransportError as error:
                last_error = f"{type(error).__name__}: {error}"
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 10.0))
                continue
            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 10.0))
                continue
            if response.status_code != 200:
                raise _Stage0HttpError(
                    response.status_code,
                    f"{self.model}: HTTP {response.status_code}: {response.text[:300]}",
                )
            try:
                payload = normalize_json_object(orjson.loads(response.content))
            except (orjson.JSONDecodeError, ValueError) as error:
                raise RuntimeError(f"{self.model}: malformed completion JSON: {error}") from error
            self._record_usage(payload, time.monotonic() - started)
            return payload
        raise RuntimeError(f"{self.model}: /completions failed after {self.max_retries} attempts ({last_error})")

    def _record_usage(self, payload: JsonObject, elapsed: float) -> None:
        usage = payload.get("usage")
        prompt_tokens = 0
        cached_tokens = 0
        generated_tokens = 0
        if isinstance(usage, dict):
            raw_prompt = usage.get("prompt_tokens")
            if isinstance(raw_prompt, int) and not isinstance(raw_prompt, bool):
                prompt_tokens = raw_prompt
            raw_completion = usage.get("completion_tokens")
            if isinstance(raw_completion, int) and not isinstance(raw_completion, bool):
                generated_tokens = raw_completion
            raw_details = usage.get("prompt_tokens_details")
            if isinstance(raw_details, dict):
                raw_cached = raw_details.get("cached_tokens")
                if isinstance(raw_cached, int) and not isinstance(raw_cached, bool):
                    cached_tokens = raw_cached
        with self._lock:
            self.cost.requests += 1
            self.cost.prompt_tokens += prompt_tokens
            self.cost.cached_prompt_tokens += cached_tokens
            self.cost.generated_tokens += generated_tokens
            self.cost.request_seconds += elapsed

    def probe_step(self, prefix: Stage0Prefix, char_offset: int, token_index: int) -> TokenDistribution | None:
        """Query top-k logprobs for the single next token after `prefix.text[:char_offset]`."""
        body: JsonObject = {
            "model": self.model,
            "prompt": prefix.text[:char_offset],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": self.top_k,
            "return_tokens_as_token_ids": True,
        }
        if not self.prompt_cache:
            body["cache_prompt"] = False
        payload = self._post_completion(body)

        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None
        reported_prompt = usage.get("prompt_tokens")
        if not isinstance(reported_prompt, int) or isinstance(reported_prompt, bool) or reported_prompt != token_index:
            return None

        return _parse_step_distribution(prefix.id, token_index, payload)


def _parse_step_distribution(doc: str, index: int, payload: JsonObject) -> TokenDistribution | None:
    """Parse step-mode top logprobs from either llama.cpp or vLLM/SGLang completion payloads."""
    raw_choices = payload.get("choices")
    if not isinstance(raw_choices, list) or not raw_choices:
        return None
    first_choice = raw_choices[0]
    if not isinstance(first_choice, dict):
        return None
    raw_logprobs = first_choice.get("logprobs")
    if not isinstance(raw_logprobs, dict):
        return None

    # llama.cpp returns logprobs.content = [{id, token, logprob, top_logprobs: [{id, token, logprob}]}].
    content = raw_logprobs.get("content")
    if content is not None:
        if not isinstance(content, list) or not content:
            return None
        first_entry = content[0]
        if not isinstance(first_entry, dict):
            return None
        raw_top = first_entry.get("top_logprobs")
        if not isinstance(raw_top, list) or not raw_top:
            return None
        parsed_entries: list[tuple[int | None, str | None, float]] = []
        for item in raw_top:
            if not isinstance(item, dict):
                continue
            raw_lp = item.get("logprob")
            if not isinstance(raw_lp, int | float) or isinstance(raw_lp, bool):
                continue
            raw_id = item.get("id")
            token_id = raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            raw_tok = item.get("token")
            token_text = raw_tok if isinstance(raw_tok, str) else None
            parsed_entries.append((token_id, token_text, float(raw_lp)))
        if not parsed_entries:
            return None
        parsed_entries.sort(key=lambda entry: -entry[2])
        ids_list = [entry[0] for entry in parsed_entries]
        toks_list = [entry[1] for entry in parsed_entries]
        ids_tuple = tuple(token_id for token_id in ids_list if token_id is not None)
        toks_tuple = tuple(token_text for token_text in toks_list if token_text is not None)
        return TokenDistribution(
            doc=doc,
            index=index,
            mode="step",
            ids=ids_tuple if len(ids_tuple) == len(parsed_entries) else None,
            toks=toks_tuple if len(toks_tuple) == len(parsed_entries) else None,
            lps=tuple(entry[2] for entry in parsed_entries),
        )

    # vLLM and SGLang return logprobs.top_logprobs = [{"token_id:123": -0.1, ...}].
    raw_top_list = raw_logprobs.get("top_logprobs")
    if not isinstance(raw_top_list, list) or not raw_top_list:
        return None
    top_map = raw_top_list[0]
    if not isinstance(top_map, dict) or not top_map:
        return None
    pairs: list[tuple[str, float]] = []
    for key, value in top_map.items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            pairs.append((key, float(value)))
    if not pairs:
        return None
    pairs.sort(key=lambda pair: -pair[1])
    if all(key.startswith(_TOKEN_ID_PREFIX) for key, _ in pairs):
        parsed_ids: list[int] = []
        for key, _ in pairs:
            suffix = key.removeprefix(_TOKEN_ID_PREFIX)
            try:
                parsed_ids.append(int(suffix))
            except ValueError:
                parsed_ids = []
                break
        if len(parsed_ids) == len(pairs):
            return TokenDistribution(
                doc=doc,
                index=index,
                mode="step",
                ids=tuple(parsed_ids),
                toks=None,
                lps=tuple(lp for _, lp in pairs),
            )
    return TokenDistribution(
        doc=doc,
        index=index,
        mode="step",
        ids=None,
        toks=tuple(key for key, _ in pairs),
        lps=tuple(lp for _, lp in pairs),
    )


def truncated_kl(
    p: dict[int | str, float],
    q: dict[int | str, float],
    q_floor: float,
) -> float:
    """Compute forward KL(p || q) in nats over p's top tokens plus one residual tail bucket."""
    missing = [token for token in p if token not in q]
    q_tail = max(1.0 - sum(math.exp(lp) for lp in q.values()), _KL_EPS)
    q_missing = min(math.exp(q_floor), q_tail / len(missing)) if missing else 0.0
    kl = 0.0
    p_sum = 0.0
    q_sum = 0.0
    for token, lp in p.items():
        pi = math.exp(lp)
        qi = max(math.exp(q[token]), _KL_EPS) if token in q else max(q_missing, _KL_EPS)
        kl += pi * (lp - math.log(qi))
        p_sum += pi
        q_sum += qi
    p_rest = max(1.0 - p_sum, _KL_EPS)
    q_rest = max(1.0 - q_sum, _KL_EPS)
    kl += p_rest * math.log(p_rest / q_rest)
    return max(kl, 0.0)


def _require_percentile(values: Sequence[float], fraction: float) -> float:
    result = percentile(values, fraction)
    if result is None:
        raise ValueError("cannot compute percentile of empty sequence")
    return result


def _keyed_distribution(dist: TokenDistribution, by_id: bool, top_k: int) -> dict[int | str, float]:
    keys: Sequence[int | str] | None = dist.ids if by_id else dist.toks
    if keys is None:
        raise ValueError("reference and candidate distributions share neither token ids nor token text")
    out: dict[int | str, float] = {}
    for key, lp in zip(keys[:top_k], dist.lps[:top_k], strict=True):
        out.setdefault(key, lp)
    return out


def _compare_distributions_with_drops(
    reference: Sequence[TokenDistribution],
    candidate: Sequence[TokenDistribution],
    prefixes: Sequence[Stage0Prefix],
    *,
    top_k: int = DEFAULT_STAGE0_TOP_K,
) -> tuple[tuple[Stage0PositionScore, ...], Literal["token_id", "token_text"], int]:
    prefix_by_id = {prefix.id: prefix for prefix in prefixes}
    cand_by_pos = {(dist.doc, dist.index): dist for dist in candidate}
    pairs = [(ref, cand_by_pos[(ref.doc, ref.index)]) for ref in reference if (ref.doc, ref.index) in cand_by_pos]
    if not pairs:
        raise ValueError("reference and candidate share no scored positions")

    dropped = 0
    if any(ref.toks is None for ref, _ in pairs):
        compatible = [(ref, cand) for ref, cand in pairs if ref.ids is not None and cand.ids is not None]
        dropped = len(pairs) - len(compatible)
        if not compatible:
            raise ValueError(
                "reference distributions require token-id joins, but candidate returned no token IDs "
                "(verify the server supports return_tokens_as_token_ids)"
            )
        by_id = True
    elif all(ref.ids is not None and cand.ids is not None for ref, cand in pairs):
        compatible = pairs
        by_id = True
    else:
        tok_pairs = [(ref, cand) for ref, cand in pairs if ref.toks is not None and cand.toks is not None]
        id_pairs = [(ref, cand) for ref, cand in pairs if ref.ids is not None and cand.ids is not None]
        if len(tok_pairs) == len(pairs):
            compatible = tok_pairs
            by_id = False
        elif id_pairs:
            compatible = id_pairs
            dropped = len(pairs) - len(id_pairs)
            by_id = True
        elif tok_pairs:
            compatible = tok_pairs
            dropped = len(pairs) - len(tok_pairs)
            by_id = False
        else:
            raise ValueError("reference and candidate share no compatible token-id or token-text distributions")

    scores: list[Stage0PositionScore] = []
    for ref, cand in compatible:
        p = _keyed_distribution(ref, by_id, top_k)
        q = _keyed_distribution(cand, by_id, top_k)
        p_floor = min(p.values())
        q_floor = min(q.values())
        p_top = max(p, key=lambda token: p[token])
        q_top = max(q, key=lambda token: q[token])
        censored = p_top not in q
        build_lp = q_floor if censored else q[p_top]
        prefix = prefix_by_id.get(ref.doc)
        workload = prefix.workload if prefix is not None else "coding"
        scores.append(
            Stage0PositionScore(
                doc=ref.doc,
                index=ref.index,
                workload=workload,
                kl=truncated_kl(p, q, q_floor),
                rev_kl=truncated_kl(q, p, p_floor),
                top1_agree=p_top == q_top,
                ref_top_lp=p[p_top],
                build_lp_of_ref_top=build_lp,
                build_lp_censored=censored,
                shared=len(p.keys() & q.keys()),
            )
        )
    joined_by: Literal["token_id", "token_text"] = "token_id" if by_id else "token_text"
    return tuple(scores), joined_by, dropped


def compare_distributions(
    reference: Sequence[TokenDistribution],
    candidate: Sequence[TokenDistribution],
    prefixes: Sequence[Stage0Prefix],
    *,
    top_k: int = DEFAULT_STAGE0_TOP_K,
) -> tuple[tuple[Stage0PositionScore, ...], Literal["token_id", "token_text"]]:
    """Score every shared cut position between reference and candidate distributions."""
    scores, joined_by, _ = _compare_distributions_with_drops(reference, candidate, prefixes, top_k=top_k)
    return scores, joined_by


def evaluate_stage0_gate(
    *,
    kl_all_net: float,
    kl_mid_net: float | None,
    kl_long_net: float | None,
    kl_p95_net: float,
    high_conf_top1: float | None,
    gating: GatingConfig,
    positions_scored: int | None = None,
    positions_expected: int | None = None,
    positions_skipped: int = 0,
    expected_workloads: Sequence[str] = (),
    observed_workloads: Sequence[str] = (),
) -> tuple[GateStatus, tuple[str, ...]]:
    """Apply manifest Stage 0 thresholds and coverage checks to floor-subtracted KL metrics."""
    status, reasons, _ = _evaluate_stage0_gate_detailed(
        kl_all_net=kl_all_net,
        kl_mid_net=kl_mid_net,
        kl_long_net=kl_long_net,
        kl_p95_net=kl_p95_net,
        high_conf_top1=high_conf_top1,
        gating=gating,
        positions_scored=positions_scored,
        positions_expected=positions_expected,
        positions_skipped=positions_skipped,
        expected_workloads=expected_workloads,
        observed_workloads=observed_workloads,
    )
    return status, reasons


def _evaluate_stage0_gate_detailed(
    *,
    kl_all_net: float,
    kl_mid_net: float | None,
    kl_long_net: float | None,
    kl_p95_net: float,
    high_conf_top1: float | None,
    gating: GatingConfig,
    positions_scored: int | None = None,
    positions_expected: int | None = None,
    positions_skipped: int = 0,
    expected_workloads: Sequence[str] = (),
    observed_workloads: Sequence[str] = (),
) -> tuple[GateStatus, tuple[str, ...], bool]:
    coverage_red_reasons: list[str] = []
    red_reasons: list[str] = []
    yellow_reasons: list[str] = []

    if positions_expected is not None and positions_scored is not None:
        if positions_expected <= 0 or positions_scored <= 0:
            coverage_red_reasons.append(
                f"insufficient coverage: {positions_scored}/{positions_expected} positions scored"
            )
        else:
            missing = max(positions_expected - positions_scored, positions_skipped)
            missing_pct = 100.0 * missing / positions_expected
            if missing_pct >= gating.fail_rate_red_pct:
                coverage_red_reasons.append(
                    f"insufficient coverage: {positions_scored}/{positions_expected} positions scored "
                    f"({missing} missing/skipped, {missing_pct:.1f}% >= {gating.fail_rate_red_pct:.1f}%)"
                )
            elif missing_pct >= gating.fail_rate_yellow_pct:
                yellow_reasons.append(
                    f"incomplete coverage: {positions_scored}/{positions_expected} positions scored "
                    f"({missing} missing/skipped, {missing_pct:.1f}% >= {gating.fail_rate_yellow_pct:.1f}%)"
                )

    observed_set = set(observed_workloads)
    for workload in sorted(set(expected_workloads)):
        if workload in {"coding_mid", "coding_long"} and workload not in observed_set:
            coverage_red_reasons.append(f"missing required workload bucket {workload} (0 positions scored)")

    if kl_mid_net is not None:
        if kl_mid_net >= gating.stage_0_kl_red:
            red_reasons.append(f"mid KL net {kl_mid_net:.4f} >= {gating.stage_0_kl_red:.3f}")
        elif kl_mid_net >= gating.stage_0_kl_yellow:
            yellow_reasons.append(f"mid KL net {kl_mid_net:.4f} >= {gating.stage_0_kl_yellow:.3f}")
    if kl_long_net is not None:
        if kl_long_net >= gating.stage_0_kl_red:
            red_reasons.append(f"long KL net {kl_long_net:.4f} >= {gating.stage_0_kl_red:.3f}")
        elif kl_long_net >= gating.stage_0_kl_yellow:
            yellow_reasons.append(f"long KL net {kl_long_net:.4f} >= {gating.stage_0_kl_yellow:.3f}")
    if kl_mid_net is None and kl_long_net is None:
        if kl_all_net >= gating.stage_0_kl_red:
            red_reasons.append(f"all KL net {kl_all_net:.4f} >= {gating.stage_0_kl_red:.3f}")
        elif kl_all_net >= gating.stage_0_kl_yellow:
            yellow_reasons.append(f"all KL net {kl_all_net:.4f} >= {gating.stage_0_kl_yellow:.3f}")

    if kl_p95_net >= gating.stage_0_p95_red:
        red_reasons.append(f"p95 KL net {kl_p95_net:.4f} >= {gating.stage_0_p95_red:.3f}")
    elif kl_p95_net >= gating.stage_0_p95_yellow:
        yellow_reasons.append(f"p95 KL net {kl_p95_net:.4f} >= {gating.stage_0_p95_yellow:.3f}")

    if high_conf_top1 is not None and high_conf_top1 < gating.stage_0_hiconf_red:
        red_reasons.append(f"high-conf top-1 agreement {high_conf_top1:.3f} < {gating.stage_0_hiconf_red:.3f}")

    all_red = [*coverage_red_reasons, *red_reasons]
    if all_red:
        return "RED", tuple(all_red), bool(coverage_red_reasons)
    if yellow_reasons:
        return "YELLOW", tuple(yellow_reasons), False
    return "GREEN", (), False


def _collect_pass(
    client: _StepProbeClient,
    prefixes: Sequence[Stage0Prefix],
    concurrency: int,
) -> tuple[tuple[TokenDistribution, ...], Stage0Cost]:
    started = time.monotonic()
    client.cost = _CostAccumulator(model=client.model)
    abort_event = threading.Event()

    def _probe_doc(prefix: Stage0Prefix) -> list[TokenDistribution]:
        collected: list[TokenDistribution] = []
        # Traverse cuts in ascending order so the server prompt cache can reuse each prefix.
        for char_offset, token_index in prefix.cuts:
            if abort_event.is_set():
                return collected
            try:
                dist = client.probe_step(prefix, char_offset, token_index)
            except _Stage0HttpError as error:
                if error.status_code in _FATAL_STATUS_CODES:
                    abort_event.set()
                    raise
                dist = None
            except RuntimeError:
                dist = None
            if dist is None:
                with client._lock:
                    client.cost.skipped_positions += 1
            else:
                collected.append(dist)
        return collected

    results: list[TokenDistribution] = []
    workers = max(1, concurrency)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_probe_doc, prefix) for prefix in prefixes]
        for future in as_completed(futures):
            results.extend(future.result())

    client.cost.positions = len(results)
    client.cost.wall_seconds = time.monotonic() - started
    return tuple(results), client.cost.snapshot()


def _summarize_stage0_scores(
    scores: Sequence[Stage0PositionScore],
    reference: Stage0ReferenceBundle,
    *,
    candidate_model: str,
    base_url: str,
    positions_expected: int,
    positions_skipped: int,
    expected_workloads: Sequence[str],
    joined_by: Literal["token_id", "token_text"],
    gating: GatingConfig,
    cost: Stage0Cost,
    self_repeat_scores: Sequence[Stage0PositionScore] | None = None,
) -> tuple[Stage0Report, bool]:
    all_kls = [row.kl for row in scores]
    mid_kls = [row.kl for row in scores if row.workload == "coding_mid"]
    long_kls = [row.kl for row in scores if row.workload == "coding_long"]

    kl_all_raw = statistics.fmean(all_kls)
    kl_mid_raw = statistics.fmean(mid_kls) if mid_kls else None
    kl_long_raw = statistics.fmean(long_kls) if long_kls else None
    kl_p95_raw = _require_percentile(all_kls, 0.95)
    kl_p99_raw = _require_percentile(all_kls, 0.99)

    floor = reference.native_repeat_floor
    kl_all_net = max(kl_all_raw - floor.all, 0.0)
    kl_mid_net = max(kl_mid_raw - floor.mid, 0.0) if kl_mid_raw is not None else None
    kl_long_net = max(kl_long_raw - floor.long, 0.0) if kl_long_raw is not None else None
    kl_p95_net = max(kl_p95_raw - floor.p95, 0.0)

    top1_all = statistics.fmean(1.0 if row.top1_agree else 0.0 for row in scores)
    high_conf_cutoff = math.log(HIGH_CONF_PROB_THRESHOLD)
    high_conf = [row for row in scores if row.ref_top_lp >= high_conf_cutoff]
    high_conf_top1 = statistics.fmean(1.0 if row.top1_agree else 0.0 for row in high_conf) if high_conf else None

    status, reasons, coverage_red = _evaluate_stage0_gate_detailed(
        kl_all_net=kl_all_net,
        kl_mid_net=kl_mid_net,
        kl_long_net=kl_long_net,
        kl_p95_net=kl_p95_net,
        high_conf_top1=high_conf_top1,
        gating=gating,
        positions_scored=len(scores),
        positions_expected=positions_expected,
        positions_skipped=positions_skipped,
        expected_workloads=expected_workloads,
        observed_workloads=tuple(row.workload for row in scores),
    )

    self_repeat_summary: Stage0SelfRepeatSummary | None = None
    if self_repeat_scores:
        sr_all = [row.kl for row in self_repeat_scores]
        sr_mid = [row.kl for row in self_repeat_scores if row.workload == "coding_mid"]
        sr_long = [row.kl for row in self_repeat_scores if row.workload == "coding_long"]
        sr_mean = statistics.fmean(sr_all)
        downgraded = status == "RED" and not coverage_red and sr_mean >= gating.stage_0_cand_self_noise_downgrade
        self_repeat_summary = Stage0SelfRepeatSummary(
            positions=len(self_repeat_scores),
            kl_all_mean=round(sr_mean, 6),
            kl_mid_mean=round(statistics.fmean(sr_mid), 6) if sr_mid else None,
            kl_long_mean=round(statistics.fmean(sr_long), 6) if sr_long else None,
            kl_p95=round(_require_percentile(sr_all, 0.95), 6),
            downgraded_red_to_yellow=downgraded,
        )
        if downgraded:
            status = "YELLOW"
            reasons = (
                "high candidate self-noise; verify via Stage 1",
                f"candidate self-repeat KL {sr_mean:.4f} >= {gating.stage_0_cand_self_noise_downgrade:.3f}",
                *reasons,
            )

    return (
        Stage0Report(
            reference_model_id=reference.model_id,
            reference_host_slug=reference.reference_host_slug,
            candidate_model=candidate_model,
            base_url=normalize_base_url(base_url),
            positions_scored=len(scores),
            positions_expected=positions_expected,
            positions_skipped=positions_skipped,
            joined_by=joined_by,
            kl_all_raw=round(kl_all_raw, 6),
            kl_mid_raw=round(kl_mid_raw, 6) if kl_mid_raw is not None else None,
            kl_long_raw=round(kl_long_raw, 6) if kl_long_raw is not None else None,
            kl_p95_raw=round(kl_p95_raw, 6),
            kl_p99_raw=round(kl_p99_raw, 6),
            native_repeat_floor=floor,
            kl_all_net=round(kl_all_net, 6),
            kl_mid_net=round(kl_mid_net, 6) if kl_mid_net is not None else None,
            kl_long_net=round(kl_long_net, 6) if kl_long_net is not None else None,
            kl_p95_net=round(kl_p95_net, 6),
            top1_all=round(top1_all, 6),
            high_conf_positions=len(high_conf),
            high_conf_top1=round(high_conf_top1, 6) if high_conf_top1 is not None else None,
            status=status,
            reasons=reasons,
            self_repeat=self_repeat_summary,
            cost=cost,
            created_utc=datetime.now(UTC).isoformat(),
        ),
        coverage_red,
    )


def write_stage0_artifacts(
    output_dir: Path,
    report: Stage0Report,
    positions: Sequence[Stage0PositionScore],
) -> tuple[Path, Path]:
    """Write `stage0_report.json` and `stage0_positions.jsonl` into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / STAGE0_REPORT_FILENAME
    positions_path = output_dir / STAGE0_POSITIONS_FILENAME
    write_bytes_atomic(
        report_path,
        orjson.dumps(report.model_dump(mode="json"), option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE),
    )
    lines = b"".join(orjson.dumps(row.model_dump(mode="json")) + b"\n" for row in positions)
    write_bytes_atomic(positions_path, lines)
    return report_path, positions_path


def run_stage0_probe(config: Stage0ProbeConfig) -> tuple[Stage0Report, tuple[Stage0PositionScore, ...]]:
    """Run the complete Stage 0 KL probe against the candidate server and optionally re-probe for Option A."""
    manifest = load_manifest(config.bundle_dir, verify_checksums=True)
    reference = load_stage0_reference(
        config.reference_model_id,
        config.bundle_dir,
        verify_checksums=False,
        manifest=manifest,
    )
    prefixes = reference.prefixes[: config.max_docs] if config.max_docs is not None else reference.prefixes
    selected_doc_ids = {prefix.id for prefix in prefixes}
    ref_dists = tuple(dist for dist in reference.reference_distributions if dist.doc in selected_doc_ids)
    expected_positions = sum(len(prefix.cuts) for prefix in prefixes)
    expected_workloads = tuple(prefix.workload for prefix in prefixes)

    client = _StepProbeClient.create(
        base_url=config.base_url,
        model=config.model,
        api_key=config.api_key,
        top_k=config.top_k,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        prompt_cache=config.prompt_cache,
    )
    try:
        cand_dists, cost = _collect_pass(client, prefixes, config.concurrency)
        positions, joined_by, dropped = _compare_distributions_with_drops(
            ref_dists,
            cand_dists,
            prefixes,
            top_k=config.top_k,
        )
        total_skipped = cost.skipped_positions + dropped
        adjusted_cost = (
            replace_fields(cost, positions=len(positions), skipped_positions=total_skipped) if dropped else cost
        )
        initial_report, coverage_red = _summarize_stage0_scores(
            positions,
            reference,
            candidate_model=config.model,
            base_url=config.base_url,
            positions_expected=expected_positions,
            positions_skipped=total_skipped,
            expected_workloads=expected_workloads,
            joined_by=joined_by,
            gating=manifest.gating,
            cost=adjusted_cost,
        )

        should_self_repeat = config.check_self_repeat or (
            initial_report.status == "RED" and not coverage_red and config.auto_self_repeat_on_red
        )
        final_report = initial_report
        if should_self_repeat:
            cand_dists_pass2, cost2 = _collect_pass(client, prefixes, config.concurrency)
            combined_cost = Stage0Cost(
                model=adjusted_cost.model,
                requests=adjusted_cost.requests + cost2.requests,
                prompt_tokens=adjusted_cost.prompt_tokens + cost2.prompt_tokens,
                cached_prompt_tokens=adjusted_cost.cached_prompt_tokens + cost2.cached_prompt_tokens,
                generated_tokens=adjusted_cost.generated_tokens + cost2.generated_tokens,
                positions=adjusted_cost.positions,
                skipped_positions=adjusted_cost.skipped_positions,
                wall_seconds=round(adjusted_cost.wall_seconds + cost2.wall_seconds, 4),
                request_seconds=round(adjusted_cost.request_seconds + cost2.request_seconds, 4),
            )
            self_repeat_positions: tuple[Stage0PositionScore, ...] = ()
            if cand_dists_pass2:
                try:
                    self_repeat_positions, _ = compare_distributions(
                        cand_dists, cand_dists_pass2, prefixes, top_k=config.top_k
                    )
                except ValueError:
                    self_repeat_positions = ()
            if self_repeat_positions:
                final_report, _ = _summarize_stage0_scores(
                    positions,
                    reference,
                    candidate_model=config.model,
                    base_url=config.base_url,
                    positions_expected=expected_positions,
                    positions_skipped=total_skipped,
                    expected_workloads=expected_workloads,
                    joined_by=joined_by,
                    gating=manifest.gating,
                    cost=combined_cost,
                    self_repeat_scores=self_repeat_positions,
                )
            else:
                final_report = replace_fields(initial_report, cost=combined_cost)
    finally:
        client.close()

    if config.output_dir is not None:
        write_stage0_artifacts(config.output_dir, final_report, positions)
    return final_report, positions
