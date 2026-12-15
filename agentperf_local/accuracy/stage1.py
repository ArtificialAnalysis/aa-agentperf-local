"""Run Stage 1 chat-completion generation with durable JSONL checkpointing and resume."""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import httpx
import orjson
import tiktoken
from pydantic import BaseModel, SecretStr, model_validator

from agentperf_local.accuracy._io import append_jsonl_record, load_jsonl_by_attempt_id, write_bytes_atomic
from agentperf_local.accuracy.bundle import LoadedStage1Bank, load_stage1_bank
from agentperf_local.accuracy.datasets import DatasetResolutionOptions
from agentperf_local.accuracy.judge import HLE_GRADES_FILENAME, OMNISCIENCE_GRADES_FILENAME
from agentperf_local.accuracy.models import (
    AttemptStatus,
    BatteryProfile,
    EvalName,
    RecordedToolCall,
    ScheduledAttempt,
    Stage1AttemptRecord,
    Stage1RunMetadata,
)
from agentperf_local.client.endpoint import (
    MEASURED_USER_AGENT,
    normalize_base_url,
    url_is_cleartext_remote,
)
from agentperf_local.common.json_types import JsonObject, JsonValue, normalize_json_object
from agentperf_local.common.models import read_record

RESPONSES_FILENAME = "responses.jsonl"
STAGE1_META_FILENAME = "stage1_meta.json"
DEFAULT_STAGE1_CONCURRENCY = 4
DEFAULT_STAGE1_TIMEOUT_SECONDS = 300.0
DEFAULT_STAGE1_MAX_RETRIES = 3
_RETRYABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))


class Stage1RunConfig(BaseModel, frozen=True):
    """Configure one Stage 1 generation run."""

    base_url: str
    model: str
    output_dir: Path
    profile: BatteryProfile = "standard"
    reference_model: str | None = None
    api_key: SecretStr | None = None
    bundle_dir: Path | None = None
    evals: tuple[EvalName, ...] | None = None
    dataset_options: DatasetResolutionOptions | None = None
    skip_unavailable_evals: bool = False
    concurrency: int = DEFAULT_STAGE1_CONCURRENCY
    max_tasks: int | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    timeout_seconds: float = DEFAULT_STAGE1_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_STAGE1_MAX_RETRIES
    resume: bool = True

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        normalized = normalize_base_url(self.base_url)
        if self.api_key is not None and url_is_cleartext_remote(normalized):
            raise ValueError("refusing to send an API key over cleartext HTTP to a non-loopback host")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.max_tasks is not None and self.max_tasks < 1:
            raise ValueError("max_tasks must be at least 1")
        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        return self


@functools.lru_cache(maxsize=1)
def _get_cl100k_encoding() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    encoding = _get_cl100k_encoding()
    if encoding is None:
        return max(1, len(text) // 4)
    return len(encoding.encode(text, disallowed_special=()))


def load_recorded_responses(responses_path: Path) -> tuple[Stage1AttemptRecord, ...]:
    """Read all recorded Stage 1 attempts from a JSONL checkpoint file."""
    return load_jsonl_by_attempt_id(
        responses_path,
        Stage1AttemptRecord,
        should_replace=lambda existing, new: existing.status == "error" or new.status != "error",
    )


def _extract_message_fields(
    payload: JsonObject,
) -> tuple[str, str | None, tuple[RecordedToolCall, ...], str | None, int | None, int | None]:
    raw_choices = payload.get("choices")
    if not isinstance(raw_choices, list) or not raw_choices:
        raise ValueError("completion payload missing choices")
    first_choice = raw_choices[0]
    if not isinstance(first_choice, dict):
        raise ValueError("completion choice is not an object")
    raw_finish = first_choice.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) else None

    raw_message = first_choice.get("message")
    if not isinstance(raw_message, dict):
        raise ValueError("completion choice missing message object")

    raw_content = raw_message.get("content")
    response_text = raw_content if isinstance(raw_content, str) else ""

    raw_reasoning = raw_message.get("reasoning_content")
    if not isinstance(raw_reasoning, str) or not raw_reasoning:
        raw_reasoning = raw_message.get("reasoning")
    reasoning_text = raw_reasoning if isinstance(raw_reasoning, str) and raw_reasoning else None

    tool_calls: list[RecordedToolCall] = []
    raw_tool_calls = raw_message.get("tool_calls")
    if isinstance(raw_tool_calls, list):
        for raw_call in raw_tool_calls:
            if not isinstance(raw_call, dict):
                continue
            raw_fn = raw_call.get("function")
            if not isinstance(raw_fn, dict):
                continue
            fn_name = raw_fn.get("name")
            if not isinstance(fn_name, str) or not fn_name:
                continue
            raw_args = raw_fn.get("arguments")
            if isinstance(raw_args, str):
                arguments = raw_args
            elif isinstance(raw_args, dict):
                arguments = orjson.dumps(raw_args).decode("utf-8")
            else:
                arguments = ""
            raw_call_id = raw_call.get("id")
            call_id = raw_call_id if isinstance(raw_call_id, str) else None
            tool_calls.append(RecordedToolCall(name=fn_name, arguments=arguments, call_id=call_id))

    prompt_tokens: int | None = None
    output_tokens: int | None = None
    raw_usage = payload.get("usage")
    if isinstance(raw_usage, dict):
        raw_prompt = raw_usage.get("prompt_tokens")
        if isinstance(raw_prompt, int) and not isinstance(raw_prompt, bool):
            prompt_tokens = raw_prompt
        raw_completion = raw_usage.get("completion_tokens")
        if isinstance(raw_completion, int) and not isinstance(raw_completion, bool):
            output_tokens = raw_completion

    return response_text, reasoning_text, tuple(tool_calls), finish_reason, prompt_tokens, output_tokens


def _build_chat_request_body(config: Stage1RunConfig, attempt: ScheduledAttempt) -> JsonObject:
    messages: list[JsonValue] = []
    if attempt.system_prompt:
        messages.append({"role": "system", "content": attempt.system_prompt})
    messages.append({"role": "user", "content": attempt.user_prompt})
    body: JsonObject = {
        "model": config.model,
        "messages": messages,
        "stream": False,
    }
    if config.max_output_tokens is not None:
        body["max_tokens"] = config.max_output_tokens
    if config.temperature is not None:
        body["temperature"] = config.temperature
    if attempt.tools:
        body["tools"] = list(attempt.tools)
        body["tool_choice"] = "auto"
    return body


@dataclass(slots=True)
class _Stage1Runner:
    config: Stage1RunConfig
    normalized_url: str
    headers: dict[str, str]
    responses_path: Path
    write_lock: asyncio.Lock

    async def execute_attempt(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        attempt: ScheduledAttempt,
    ) -> Stage1AttemptRecord:
        async with semaphore:
            record = await self._send_attempt(client, attempt)
            async with self.write_lock:
                append_jsonl_record(self.responses_path, orjson.dumps(record.model_dump(mode="json")))
            return record

    async def _send_attempt(self, client: httpx.AsyncClient, attempt: ScheduledAttempt) -> Stage1AttemptRecord:
        body = _build_chat_request_body(self.config, attempt)
        url = f"{self.normalized_url}/chat/completions"
        started = time.monotonic()
        last_error = "unknown error"

        for retry in range(self.config.max_retries):
            try:
                response = await client.post(url, json=body, headers=self.headers)
            except httpx.TransportError as error:
                last_error = f"{type(error).__name__}: {error}"
                if retry + 1 < self.config.max_retries:
                    await asyncio.sleep(min(1.5 * (retry + 1), 8.0))
                continue
            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                if retry + 1 < self.config.max_retries:
                    await asyncio.sleep(min(1.5 * (retry + 1), 8.0))
                continue
            if response.status_code != 200:
                return Stage1AttemptRecord(
                    attempt_id=attempt.attempt_id,
                    eval_name=attempt.eval_name,
                    id_aa=attempt.id_aa,
                    repeat_index=attempt.repeat_index,
                    rank=attempt.rank,
                    status="error",
                    response_text="",
                    latency_seconds=round(time.monotonic() - started, 4),
                    error_message=f"HTTP {response.status_code}: {response.text[:300]}",
                    cross_model_median_tokens=attempt.cross_model_median_tokens,
                    created_utc=datetime.now(UTC).isoformat(),
                )
            try:
                payload = normalize_json_object(orjson.loads(response.content))
                (
                    response_text,
                    reasoning_text,
                    tool_calls,
                    finish_reason,
                    prompt_tokens,
                    output_tokens,
                ) = _extract_message_fields(payload)
            except (orjson.JSONDecodeError, ValueError) as error:
                return Stage1AttemptRecord(
                    attempt_id=attempt.attempt_id,
                    eval_name=attempt.eval_name,
                    id_aa=attempt.id_aa,
                    repeat_index=attempt.repeat_index,
                    rank=attempt.rank,
                    status="error",
                    response_text="",
                    latency_seconds=round(time.monotonic() - started, 4),
                    error_message=f"malformed completion response: {error}",
                    cross_model_median_tokens=attempt.cross_model_median_tokens,
                    created_utc=datetime.now(UTC).isoformat(),
                )

            estimated = False
            if output_tokens is None:
                combined = "\n".join(
                    part
                    for part in (
                        reasoning_text or "",
                        response_text,
                        *(f"{call.name}({call.arguments})" for call in tool_calls),
                    )
                    if part
                )
                output_tokens = _estimate_tokens(combined)
                estimated = True

            status: AttemptStatus = "truncated" if finish_reason == "length" else "completed"
            return Stage1AttemptRecord(
                attempt_id=attempt.attempt_id,
                eval_name=attempt.eval_name,
                id_aa=attempt.id_aa,
                repeat_index=attempt.repeat_index,
                rank=attempt.rank,
                status=status,
                response_text=response_text,
                reasoning_text=reasoning_text,
                tool_calls=tool_calls,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                output_tokens_estimated=estimated,
                finish_reason=finish_reason,
                latency_seconds=round(time.monotonic() - started, 4),
                error_message=None,
                cross_model_median_tokens=attempt.cross_model_median_tokens,
                created_utc=datetime.now(UTC).isoformat(),
            )

        return Stage1AttemptRecord(
            attempt_id=attempt.attempt_id,
            eval_name=attempt.eval_name,
            id_aa=attempt.id_aa,
            repeat_index=attempt.repeat_index,
            rank=attempt.rank,
            status="error",
            response_text="",
            latency_seconds=round(time.monotonic() - started, 4),
            error_message=f"request failed after {self.config.max_retries} attempts: {last_error}",
            cross_model_median_tokens=attempt.cross_model_median_tokens,
            created_utc=datetime.now(UTC).isoformat(),
        )


def validate_stage1_resume(
    output_dir: Path,
    *,
    model: str,
    profile: BatteryProfile,
    bank_name: str | None = None,
    reference_model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> Stage1RunMetadata | None:
    """Verify an existing Stage 1 checkpoint matches the requested model, profile, bank, and sampling."""
    meta_path = output_dir / STAGE1_META_FILENAME
    responses_path = output_dir / RESPONSES_FILENAME
    if meta_path.is_file():
        existing_meta = read_record(Stage1RunMetadata, meta_path.read_bytes(), str(meta_path))
        mismatches: list[str] = []
        if existing_meta.model != model:
            mismatches.append(f"model {existing_meta.model!r} != {model!r}")
        if existing_meta.profile != profile:
            mismatches.append(f"profile {existing_meta.profile!r} != {profile!r}")
        if bank_name is not None and existing_meta.bank_name != bank_name:
            mismatches.append(f"bank {existing_meta.bank_name!r} != {bank_name!r}")
        if existing_meta.reference_model != reference_model:
            mismatches.append(f"reference_model {existing_meta.reference_model!r} != {reference_model!r}")
        if existing_meta.temperature != temperature:
            mismatches.append(f"temperature {existing_meta.temperature!r} != {temperature!r}")
        if existing_meta.max_output_tokens != max_output_tokens:
            mismatches.append(f"max_output_tokens {existing_meta.max_output_tokens!r} != {max_output_tokens!r}")
        if mismatches:
            details = "; ".join(mismatches)
            raise ValueError(
                f"cannot resume {output_dir}: existing checkpoint does not match requested run ({details}); "
                "use a fresh --output-dir or pass --no-resume"
            )
        return existing_meta
    if responses_path.is_file() and responses_path.stat().st_size > 0:
        raise ValueError(
            f"cannot resume {output_dir}: {RESPONSES_FILENAME} exists without {STAGE1_META_FILENAME}; "
            "use a fresh --output-dir or pass --no-resume"
        )
    return None


def _write_stage1_meta(output_dir: Path, meta: Stage1RunMetadata) -> Path:
    meta_path = output_dir / STAGE1_META_FILENAME
    write_bytes_atomic(
        meta_path,
        orjson.dumps(meta.model_dump(mode="json"), option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE),
    )
    return meta_path


async def run_stage1_generation(
    config: Stage1RunConfig,
    *,
    bank: LoadedStage1Bank | None = None,
) -> tuple[LoadedStage1Bank, tuple[Stage1AttemptRecord, ...]]:
    """Execute Stage 1 chat-completion attempts with durable checkpointing and resume."""
    normalized_url = normalize_base_url(config.base_url)

    loaded_bank = (
        bank
        if bank is not None
        else load_stage1_bank(
            config.profile,
            config.bundle_dir,
            max_tasks=config.max_tasks,
            verify_checksums=True,
            evals=config.evals,
            dataset_options=config.dataset_options,
            skip_unavailable_evals=config.skip_unavailable_evals,
        )
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = config.output_dir / RESPONSES_FILENAME

    if config.resume:
        validate_stage1_resume(
            config.output_dir,
            model=config.model,
            profile=config.profile,
            bank_name=loaded_bank.manifest.bank_name,
            reference_model=config.reference_model,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    else:
        for stale_name in (RESPONSES_FILENAME, HLE_GRADES_FILENAME, OMNISCIENCE_GRADES_FILENAME):
            stale_path = config.output_dir / stale_name
            if stale_path.exists():
                stale_path.unlink()

    existing_records = load_recorded_responses(responses_path) if config.resume else ()
    completed_ids = {record.attempt_id for record in existing_records if record.status != "error"}

    _write_stage1_meta(
        config.output_dir,
        Stage1RunMetadata(
            bank_name=loaded_bank.manifest.bank_name,
            profile=config.profile,
            model=config.model,
            base_url=normalized_url,
            reference_model=config.reference_model,
            max_tasks=config.max_tasks,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            concurrency=config.concurrency,
            created_utc=datetime.now(UTC).isoformat(),
        ),
    )

    pending: Sequence[ScheduledAttempt] = tuple(
        attempt for attempt in loaded_bank.attempts if attempt.attempt_id not in completed_ids
    )
    if pending:
        headers = {"User-Agent": MEASURED_USER_AGENT}
        if config.api_key is not None:
            headers["Authorization"] = f"Bearer {config.api_key.get_secret_value()}"
        runner = _Stage1Runner(
            config=config,
            normalized_url=normalized_url,
            headers=headers,
            responses_path=responses_path,
            write_lock=asyncio.Lock(),
        )
        semaphore = asyncio.Semaphore(config.concurrency)
        timeout = httpx.Timeout(config.timeout_seconds, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            tasks = [runner.execute_attempt(client, semaphore, attempt) for attempt in pending]
            await asyncio.gather(*tasks)

    all_records = load_recorded_responses(responses_path)
    scheduled_order = {attempt.attempt_id: idx for idx, attempt in enumerate(loaded_bank.attempts)}
    ordered = tuple(
        sorted(
            (record for record in all_records if record.attempt_id in scheduled_order),
            key=lambda record: scheduled_order[record.attempt_id],
        )
    )
    return loaded_bank, ordered
