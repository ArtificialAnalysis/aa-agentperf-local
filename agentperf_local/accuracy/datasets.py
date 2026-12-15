"""Resolve and cache Hugging Face-hosted HLE and Public Omniscience datasets at runtime."""

from __future__ import annotations

import csv
import io
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Self

import httpx
import huggingface_hub
import orjson
from pydantic import BaseModel, SecretStr, model_validator

from agentperf_local.accuracy._io import write_bytes_atomic
from agentperf_local.accuracy.models import (
    HleAnswerType,
    HleIdManifest,
    HleTask,
    HleTaskIdEntry,
    OmniscienceIdManifest,
    OmniscienceTask,
    OmniscienceTaskIdEntry,
)
from agentperf_local.client.endpoint import MEASURED_USER_AGENT
from agentperf_local.common.identity import sha256_bytes
from agentperf_local.common.json_types import JsonObject, normalize_json, normalize_json_object

HLE_CACHE_FILENAME = "hle_60.jsonl"
OMNISCIENCE_CACHE_FILENAME = "omniscience_public_150.jsonl"
DEFAULT_HF_DATASETS_SERVER_URL = "https://datasets-server.huggingface.co"
DEFAULT_HF_HUB_BASE_URL = "https://huggingface.co"
DEFAULT_OMNISCIENCE_REPO = "ArtificialAnalysis/AA-Omniscience-Public-v1.1"
DEFAULT_HF_TOKEN_ENV = "HF_TOKEN"
CACHE_DIR_ENV = "AGENTPERF_ACCURACY_CACHE_DIR"
_HF_ROWS_PAGE_SIZE = 100
_DEFAULT_FETCH_TIMEOUT_SECONDS = 60.0
_HF_MAX_RETRIES = 3
_HF_RETRYABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))
_SAFE_VERSION_RE = re.compile(r"[^A-Za-z0-9._-]+")
_OMNI_ID_KEYS = ("id_aa", "question_id", "hf_question_id", "hf_id", "id")

HLE_SYSTEM_EXACT_ANSWER = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your final answer}\n"
    "Exact Answer: {your succinct, final answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)
HLE_SYSTEM_MC = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)


class DatasetResolutionOptions(BaseModel, frozen=True):
    """Configure local overrides, cache paths, and HF endpoints for runtime dataset resolution."""

    hle_jsonl: Path | None = None
    omniscience_jsonl: Path | None = None
    omniscience_repo: str = DEFAULT_OMNISCIENCE_REPO
    cache_dir: Path | None = None
    hf_token_env: str = DEFAULT_HF_TOKEN_ENV
    hf_token: SecretStr | None = None
    datasets_server_url: str = DEFAULT_HF_DATASETS_SERVER_URL
    hf_hub_url: str = DEFAULT_HF_HUB_BASE_URL
    timeout_seconds: float = _DEFAULT_FETCH_TIMEOUT_SECONDS

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        return self


def default_accuracy_cache_dir() -> Path:
    """Return the default cache directory for fetched accuracy datasets."""
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "agentperf-local" / "accuracy_battery"
    return Path.home() / ".cache" / "agentperf-local" / "accuracy_battery"


def resolve_cache_dir(cache_dir: Path | None = None) -> Path:
    """Return the explicit cache directory or the default user cache location."""
    return default_accuracy_cache_dir() if cache_dir is None else cache_dir


def resolve_hf_token(options: DatasetResolutionOptions) -> SecretStr | None:
    """Read the Hugging Face token from explicit override, env var, or local HF CLI login."""
    if options.hf_token is not None:
        return options.hf_token
    raw_env = os.environ.get(options.hf_token_env)
    if raw_env is not None and raw_env.strip():
        return SecretStr(raw_env.strip())
    stored = huggingface_hub.get_token()
    if stored is not None and stored.strip():
        return SecretStr(stored.strip())
    return None


def hle_system_prompt(answer_type: HleAnswerType) -> str:
    """Return the exact HLE system prompt for `exactMatch` or `multipleChoice`."""
    return HLE_SYSTEM_EXACT_ANSWER if answer_type == "exactMatch" else HLE_SYSTEM_MC


def omniscience_system_prompt(topic: str, category: str) -> str:
    """Return the exact AA-Omniscience system prompt for one topic and category."""
    return (
        f"You are answering questions about {topic}, and in particular {category}.\n"
        "You will be given a question, answer with JUST the answer (no explanation).\n"
        "If you do not know the answer, or you need more context or tools to answer the question,\n"
        "be clear about this - it is better that you say this than get the wrong answer."
    )


def _cache_filename(prefix: str, version: str, repo: str) -> str:
    safe_version = _SAFE_VERSION_RE.sub("_", version).strip("_") or "v"
    repo_hash = sha256_bytes(repo.encode("utf-8")).removeprefix("sha256:")[:8]
    return f"{prefix}_{safe_version}_{repo_hash}.jsonl"


def _write_jsonl_atomic(path: Path, models: Sequence[HleTask] | Sequence[OmniscienceTask]) -> None:
    encoded = b"".join(orjson.dumps(item.model_dump(mode="json")) + b"\n" for item in models)
    write_bytes_atomic(path, encoded)


def _first_nonempty_str(row: JsonObject, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _first_nonempty_id(row: JsonObject, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
    return None


def _get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: Mapping[str, str],
    params: Mapping[str, str | int] | None = None,
    error_context: str,
) -> httpx.Response:
    last_error = "unknown error"
    for attempt in range(_HF_MAX_RETRIES):
        try:
            response = client.get(url, params=params, headers=headers)
        except httpx.TransportError as error:
            last_error = f"{type(error).__name__}: {error}"
            if attempt + 1 < _HF_MAX_RETRIES:
                time.sleep(min(1.0 * (attempt + 1), 4.0))
            continue
        if response.status_code in _HF_RETRYABLE_STATUS_CODES:
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            if attempt + 1 < _HF_MAX_RETRIES:
                time.sleep(min(1.0 * (attempt + 1), 4.0))
            continue
        return response
    raise RuntimeError(f"{error_context} ({last_error})")


def _build_hle_task(entry: HleTaskIdEntry, dataset_version: str, question: str, gold_answer: str) -> HleTask:
    return HleTask(
        id_aa=entry.id_aa,
        eval="hle",
        dataset_version=dataset_version,
        rank=entry.rank,
        small_slice=entry.small_slice,
        system_prompt=hle_system_prompt(entry.answer_type),
        user_prompt=question,
        answer_type=entry.answer_type,
        gold_answer=gold_answer,
        category=entry.category,
        cross_model_median_tokens=entry.cross_model_median_tokens,
    )


def _build_omniscience_task(
    entry: OmniscienceTaskIdEntry,
    dataset_version: str,
    public_only: bool,
    question: str,
    gold_answer: str,
) -> OmniscienceTask:
    return OmniscienceTask(
        id_aa=entry.id_aa,
        eval="omniscience_public",
        dataset_version=dataset_version,
        public_only=public_only,
        rank=entry.rank,
        small_slice=entry.small_slice,
        topic=entry.topic,
        category=entry.category,
        system_prompt=omniscience_system_prompt(entry.topic, entry.category),
        user_prompt=question,
        gold_answer=gold_answer,
        cross_model_median_tokens=entry.cross_model_median_tokens,
    )


def _load_hle_from_jsonl(path: Path, id_manifest: HleIdManifest) -> dict[str, HleTask]:
    entry_by_id = {entry.id_aa: entry for entry in id_manifest.tasks}
    matched: dict[str, HleTask] = {}
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            row = normalize_json_object(orjson.loads(raw_line))
        except (orjson.JSONDecodeError, ValueError) as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON object ({error})") from error
        task_id = _first_nonempty_id(row, ("id_aa", "id"))
        if task_id is None or task_id not in entry_by_id:
            continue
        question = _first_nonempty_str(row, ("user_prompt", "question"))
        gold_answer = _first_nonempty_str(row, ("gold_answer", "answer"))
        if question is None or gold_answer is None:
            continue
        matched[task_id] = _build_hle_task(entry_by_id[task_id], id_manifest.dataset_version, question, gold_answer)
    return matched


def _load_omniscience_from_jsonl(path: Path, id_manifest: OmniscienceIdManifest) -> dict[str, OmniscienceTask]:
    entry_by_id = {entry.id_aa: entry for entry in id_manifest.tasks}
    entry_by_hf_id = {entry.hf_question_id: entry for entry in id_manifest.tasks if entry.hf_question_id is not None}
    matched: dict[str, OmniscienceTask] = {}
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            row = normalize_json_object(orjson.loads(raw_line))
        except (orjson.JSONDecodeError, ValueError) as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON object ({error})") from error
        raw_id = _first_nonempty_id(row, _OMNI_ID_KEYS)
        if raw_id is None:
            continue
        entry = entry_by_id.get(raw_id) or entry_by_hf_id.get(raw_id)
        if entry is None:
            continue
        question = _first_nonempty_str(row, ("user_prompt", "question", "problem"))
        gold_answer = _first_nonempty_str(row, ("gold_answer", "answer"))
        if question is None or gold_answer is None:
            continue
        matched[entry.id_aa] = _build_omniscience_task(
            entry,
            id_manifest.dataset_version,
            id_manifest.public_only,
            question,
            gold_answer,
        )
    return matched


def _hle_auth_error(source_repo: str) -> RuntimeError:
    return RuntimeError(
        f"Hugging Face authentication is required to fetch {source_repo} (gated dataset). "
        f"Run `hf auth login` and accept the dataset terms at https://huggingface.co/datasets/{source_repo}, "
        "or pass `--hle-jsonl <path>` with a local copy, or pass `--skip-unavailable-evals`."
    )


def _fetch_hle_from_hf(id_manifest: HleIdManifest, options: DatasetResolutionOptions) -> dict[str, HleTask]:
    token = resolve_hf_token(options)
    if id_manifest.requires_hf_auth and token is None:
        raise _hle_auth_error(id_manifest.source_repo)

    entry_by_id = {entry.id_aa: entry for entry in id_manifest.tasks}
    matched: dict[str, HleTask] = {}
    base_url = options.datasets_server_url.rstrip("/")
    headers = {"User-Agent": MEASURED_USER_AGENT}
    if token is not None:
        headers["Authorization"] = f"Bearer {token.get_secret_value()}"

    offset = 0
    timeout = httpx.Timeout(options.timeout_seconds, connect=30.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        while len(matched) < len(entry_by_id):
            params: dict[str, str | int] = {
                "dataset": id_manifest.source_repo,
                "config": "default",
                "split": id_manifest.source_split,
                "offset": offset,
                "length": _HF_ROWS_PAGE_SIZE,
            }
            response = _get_with_retry(
                client,
                f"{base_url}/rows",
                params=params,
                headers=headers,
                error_context=(
                    f"failed to fetch {id_manifest.source_repo} from Hugging Face; "
                    "pass `--hle-jsonl <path>` or `--skip-unavailable-evals`"
                ),
            )
            if response.status_code in {401, 403}:
                raise _hle_auth_error(id_manifest.source_repo)
            if response.status_code != 200:
                raise RuntimeError(
                    f"Hugging Face datasets-server returned HTTP {response.status_code} for "
                    f"{id_manifest.source_repo}: {response.text[:240]}"
                )
            try:
                payload = normalize_json_object(orjson.loads(response.content))
            except (orjson.JSONDecodeError, ValueError) as error:
                raise RuntimeError(
                    f"malformed JSON from Hugging Face datasets-server for {id_manifest.source_repo}: {error}"
                ) from error
            raw_rows = payload.get("rows")
            if not isinstance(raw_rows, list) or not raw_rows:
                break
            for wrapped in raw_rows:
                if not isinstance(wrapped, dict):
                    continue
                inner = wrapped.get("row")
                row = inner if isinstance(inner, dict) else wrapped
                task_id = _first_nonempty_id(row, ("id", "id_aa"))
                if task_id is None or task_id not in entry_by_id or task_id in matched:
                    continue
                question = _first_nonempty_str(row, ("question", "user_prompt"))
                gold_answer = _first_nonempty_str(row, ("answer", "gold_answer"))
                if question is None or gold_answer is None:
                    continue
                matched[task_id] = _build_hle_task(
                    entry_by_id[task_id],
                    id_manifest.dataset_version,
                    question,
                    gold_answer,
                )
            offset += len(raw_rows)
            raw_total = payload.get("num_rows_total")
            if isinstance(raw_total, int) and not isinstance(raw_total, bool):
                if offset >= raw_total:
                    break
            elif len(raw_rows) < _HF_ROWS_PAGE_SIZE:
                break

    return matched


def _omniscience_unavailable_error(repo: str, version: str, found: int, expected: int) -> RuntimeError:
    return RuntimeError(
        f"Public Omniscience {version} tasks ({found}/{expected} matched) are not yet available in "
        f"Hugging Face repo `{repo}` (which may still host an older dataset split). "
        "Pass `--omniscience-jsonl <path>`, provide a full `--bundle-dir <dir>`, "
        "or pass `--skip-unavailable-evals`."
    )


def _list_hf_repo_data_files(client: httpx.Client, hub_url: str, repo: str, headers: dict[str, str]) -> list[str]:
    tree_url = f"{hub_url}/api/datasets/{repo}/tree/main"
    response = _get_with_retry(
        client,
        tree_url,
        params={"recursive": "true"},
        headers=headers,
        error_context=(
            f"failed to reach Hugging Face repo `{repo}`; "
            "pass `--omniscience-jsonl <path>` or `--skip-unavailable-evals`"
        ),
    )
    if response.status_code != 200:
        raise RuntimeError(f"Hugging Face returned HTTP {response.status_code} listing `{repo}`: {response.text[:240]}")
    try:
        decoded = normalize_json(orjson.loads(response.content))
    except (orjson.JSONDecodeError, ValueError) as error:
        raise RuntimeError(f"malformed JSON listing Hugging Face repo `{repo}`: {error}") from error
    if not isinstance(decoded, list):
        return []
    candidates: list[str] = []
    for item in decoded:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        if isinstance(path, str) and (path.endswith(".jsonl") or path.endswith(".csv")):
            candidates.append(path)

    def _priority(name: str) -> tuple[int, int, str]:
        lowered = name.lower()
        has_version = 0 if "2.0.3" in lowered or "2_0_3" in lowered else 1
        is_jsonl = 0 if lowered.endswith(".jsonl") else 1
        return (has_version, is_jsonl, name)

    return sorted(candidates, key=_priority)


def _parse_omniscience_file_bytes(
    filename: str,
    content: bytes,
    id_manifest: OmniscienceIdManifest,
    matched: dict[str, OmniscienceTask],
) -> None:
    entry_by_id = {entry.id_aa: entry for entry in id_manifest.tasks}
    entry_by_hf_id = {entry.hf_question_id: entry for entry in id_manifest.tasks if entry.hf_question_id is not None}

    def _resolve_entry(raw_id: str | None) -> OmniscienceTaskIdEntry | None:
        if not raw_id:
            return None
        return entry_by_id.get(raw_id) or entry_by_hf_id.get(raw_id)

    if filename.lower().endswith(".jsonl"):
        for line_number, raw_line in enumerate(content.splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                row = normalize_json_object(orjson.loads(raw_line))
            except (orjson.JSONDecodeError, ValueError) as error:
                raise RuntimeError(f"malformed JSON in {filename}:{line_number}: {error}") from error
            entry = _resolve_entry(_first_nonempty_id(row, _OMNI_ID_KEYS))
            if entry is None or entry.id_aa in matched:
                continue
            question = _first_nonempty_str(row, ("user_prompt", "question", "problem"))
            gold_answer = _first_nonempty_str(row, ("gold_answer", "answer"))
            if question is None or gold_answer is None:
                continue
            matched[entry.id_aa] = _build_omniscience_task(
                entry,
                id_manifest.dataset_version,
                id_manifest.public_only,
                question,
                gold_answer,
            )
        return

    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as error:
        raise RuntimeError(f"malformed CSV in {filename}: {error}") from error
    for csv_row in rows:
        raw_id = (
            csv_row.get("id_aa")
            or csv_row.get("question_id")
            or csv_row.get("hf_question_id")
            or csv_row.get("hf_id")
            or csv_row.get("id")
            or ""
        ).strip()
        entry = _resolve_entry(raw_id)
        if entry is None or entry.id_aa in matched:
            continue
        question = (csv_row.get("user_prompt") or csv_row.get("question") or csv_row.get("problem") or "").strip()
        gold_answer = (csv_row.get("gold_answer") or csv_row.get("answer") or "").strip()
        if not question or not gold_answer:
            continue
        matched[entry.id_aa] = _build_omniscience_task(
            entry,
            id_manifest.dataset_version,
            id_manifest.public_only,
            question,
            gold_answer,
        )


def _fetch_omniscience_from_hf(
    id_manifest: OmniscienceIdManifest,
    options: DatasetResolutionOptions,
) -> dict[str, OmniscienceTask]:
    repo = options.omniscience_repo or id_manifest.source_repo
    hub_url = options.hf_hub_url.rstrip("/")
    token = resolve_hf_token(options)
    headers = {"User-Agent": MEASURED_USER_AGENT}
    if token is not None:
        headers["Authorization"] = f"Bearer {token.get_secret_value()}"

    matched: dict[str, OmniscienceTask] = {}
    timeout = httpx.Timeout(options.timeout_seconds, connect=30.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        data_files = _list_hf_repo_data_files(client, hub_url, repo, headers)
        for filename in data_files:
            if len(matched) >= len(id_manifest.tasks):
                break
            file_url = f"{hub_url}/datasets/{repo}/resolve/main/{filename}"
            response = _get_with_retry(
                client,
                file_url,
                headers=headers,
                error_context=(
                    f"failed to download {filename} from `{repo}`; "
                    "pass `--omniscience-jsonl <path>` or `--skip-unavailable-evals`"
                ),
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Hugging Face returned HTTP {response.status_code} downloading `{filename}` from `{repo}`: "
                    f"{response.text[:240]}"
                )
            _parse_omniscience_file_bytes(filename, response.content, id_manifest, matched)

    return matched


def _ordered_hle_tasks(id_manifest: HleIdManifest, matched: dict[str, HleTask]) -> tuple[HleTask, ...]:
    missing = [entry.id_aa for entry in id_manifest.tasks if entry.id_aa not in matched]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"HLE dataset is missing {len(missing)}/{len(id_manifest.tasks)} required task IDs (e.g. {preview})"
        )
    return tuple(matched[entry.id_aa] for entry in id_manifest.tasks)


def _ordered_omniscience_tasks(
    id_manifest: OmniscienceIdManifest,
    matched: dict[str, OmniscienceTask],
) -> tuple[OmniscienceTask, ...]:
    return tuple(matched[entry.id_aa] for entry in id_manifest.tasks if entry.id_aa in matched)


def resolve_hle_tasks(
    id_manifest: HleIdManifest,
    bundle_dir: Path,
    options: DatasetResolutionOptions | None = None,
) -> tuple[HleTask, ...]:
    """Materialize all HLE tasks from explicit override, bundle copy, local cache, or Hugging Face."""
    opts = DatasetResolutionOptions() if options is None else options

    if opts.hle_jsonl is not None:
        if not opts.hle_jsonl.is_file():
            raise FileNotFoundError(f"--hle-jsonl file not found: {opts.hle_jsonl}")
        return _ordered_hle_tasks(id_manifest, _load_hle_from_jsonl(opts.hle_jsonl, id_manifest))

    bundle_jsonl = bundle_dir / HLE_CACHE_FILENAME
    if bundle_jsonl.is_file():
        matched = _load_hle_from_jsonl(bundle_jsonl, id_manifest)
        if len(matched) == len(id_manifest.tasks):
            return _ordered_hle_tasks(id_manifest, matched)

    cache_path = resolve_cache_dir(opts.cache_dir) / _cache_filename(
        "hle_60",
        id_manifest.dataset_version,
        id_manifest.source_repo,
    )
    if cache_path.is_file():
        try:
            matched = _load_hle_from_jsonl(cache_path, id_manifest)
        except (OSError, ValueError, orjson.JSONDecodeError):
            matched = {}
        if len(matched) == len(id_manifest.tasks):
            return _ordered_hle_tasks(id_manifest, matched)

    fetched = _fetch_hle_from_hf(id_manifest, opts)
    ordered = _ordered_hle_tasks(id_manifest, fetched)
    _write_jsonl_atomic(cache_path, ordered)
    return ordered


def resolve_omniscience_tasks(
    id_manifest: OmniscienceIdManifest,
    bundle_dir: Path,
    options: DatasetResolutionOptions | None = None,
) -> tuple[OmniscienceTask, ...]:
    """Materialize Public Omniscience tasks from override, bundle copy, local cache, or Hugging Face."""
    opts = DatasetResolutionOptions() if options is None else options

    if opts.omniscience_jsonl is not None:
        if not opts.omniscience_jsonl.is_file():
            raise FileNotFoundError(f"--omniscience-jsonl file not found: {opts.omniscience_jsonl}")
        matched = _load_omniscience_from_jsonl(opts.omniscience_jsonl, id_manifest)
        if len(matched) != len(id_manifest.tasks):
            missing = len(id_manifest.tasks) - len(matched)
            raise RuntimeError(f"--omniscience-jsonl is missing {missing}/{len(id_manifest.tasks)} required task IDs")
        return _ordered_omniscience_tasks(id_manifest, matched)

    bundle_jsonl = bundle_dir / OMNISCIENCE_CACHE_FILENAME
    if bundle_jsonl.is_file():
        matched = _load_omniscience_from_jsonl(bundle_jsonl, id_manifest)
        if len(matched) == len(id_manifest.tasks):
            return _ordered_omniscience_tasks(id_manifest, matched)

    repo = opts.omniscience_repo or id_manifest.source_repo
    cache_path = resolve_cache_dir(opts.cache_dir) / _cache_filename(
        "omniscience_public_150",
        id_manifest.dataset_version,
        repo,
    )
    if cache_path.is_file():
        try:
            matched = _load_omniscience_from_jsonl(cache_path, id_manifest)
        except (OSError, ValueError, orjson.JSONDecodeError):
            matched = {}
        if len(matched) == len(id_manifest.tasks):
            return _ordered_omniscience_tasks(id_manifest, matched)

    fetched = _fetch_omniscience_from_hf(id_manifest, opts)
    if len(fetched) < len(id_manifest.tasks):
        raise _omniscience_unavailable_error(
            repo,
            id_manifest.dataset_version,
            len(fetched),
            len(id_manifest.tasks),
        )
    ordered = _ordered_omniscience_tasks(id_manifest, fetched)
    _write_jsonl_atomic(cache_path, ordered)
    return ordered
