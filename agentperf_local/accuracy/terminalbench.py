"""Run Terminal-Bench 2.1 coding tasks locally through Harbor and Docker."""

from __future__ import annotations

import os
import platform
import secrets
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import orjson
from pydantic import BaseModel, SecretStr, model_validator

from agentperf_local.accuracy._io import append_jsonl_record, load_jsonl_by_attempt_id
from agentperf_local.accuracy.bundle import make_attempt_id
from agentperf_local.accuracy.models import (
    AttemptStatus,
    Stage1AttemptRecord,
    TerminalBenchGrade,
    TerminalBenchIdManifest,
    TerminalBenchTaskIdEntry,
)
from agentperf_local.accuracy.stage1 import RESPONSES_FILENAME, load_recorded_responses
from agentperf_local.client.endpoint import normalize_base_url, url_is_cleartext_remote
from agentperf_local.common.json_types import JsonObject, normalize_json_object

TERMINALBENCH_GRADES_FILENAME = "terminalbench_grades.jsonl"
TERMINALBENCH_JOBS_DIRNAME = "harbor_jobs"
DEFAULT_HARBOR_DATASET = "terminal-bench/terminal-bench-2-1@6"
DEFAULT_HARBOR_AGENT = "terminus-2"
DEFAULT_DOCKER_BIN = "docker"
DEFAULT_DOCKER_CHECK_TIMEOUT_SECONDS = 10.0
DEFAULT_TERMINALBENCH_CONCURRENCY = 4
DEFAULT_TERMINALBENCH_TIMEOUT_SECONDS = 7200.0
MAX_HARBOR_CONCURRENCY = 8


class TerminalBenchRunConfig(BaseModel, frozen=True):
    """Configure one local Harbor + Docker Terminal-Bench 2.1 run."""

    base_url: str
    model: str
    output_dir: Path
    api_key: SecretStr | None = None
    dataset: str | None = None
    local_dataset_path: Path | None = None
    agent: str | None = None
    temperature: float | None = None
    concurrency: int = DEFAULT_TERMINALBENCH_CONCURRENCY
    timeout_seconds: float = DEFAULT_TERMINALBENCH_TIMEOUT_SECONDS
    harbor_bin: str | None = None
    docker_bin: str = DEFAULT_DOCKER_BIN
    force_build: bool = False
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
        return self


def check_docker_available(docker_bin: str = DEFAULT_DOCKER_BIN) -> tuple[bool, str]:
    """Check whether Docker is installed and its daemon is reachable."""
    resolved = shutil.which(docker_bin)
    if resolved is None:
        return False, f"Docker executable {docker_bin!r} was not found on PATH"
    try:
        completed = subprocess.run(
            [resolved, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=DEFAULT_DOCKER_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return False, f"failed to query Docker daemon ({error})"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip() or f"exit code {completed.returncode}"
        return False, f"Docker daemon is not reachable: {detail[:240]}"
    version = completed.stdout.strip() or "unknown"
    return True, version


def resolve_harbor_command(harbor_bin: str | None = None) -> tuple[str, ...] | None:
    """Resolve the Harbor CLI executable from explicit path, PATH, or `uvx --from harbor harbor`."""
    if harbor_bin is not None:
        return (harbor_bin,)
    direct = shutil.which("harbor")
    if direct is not None:
        return (direct,)
    uvx = shutil.which("uvx")
    if uvx is not None:
        return (uvx, "--from", "harbor", "harbor")
    return None


def format_harbor_model(model: str) -> str:
    """Prefix model names with `openai/` so Harbor routes them through OpenAI-compatible mode."""
    return model if model.startswith("openai/") else f"openai/{model}"


def normalize_harbor_task_name(raw_task_name: str) -> str:
    """Strip Harbor package namespaces and revision pins (e.g. `terminal-bench/mteb-retrieve@6` -> `mteb-retrieve`)."""
    bare = raw_task_name.strip().rsplit("/", 1)[-1]
    return bare.split("@", 1)[0]


def _warn_if_arm64_without_force_build(config: TerminalBenchRunConfig) -> None:
    arch = platform.machine().lower()
    if arch in {"arm64", "aarch64"} and not config.force_build and config.local_dataset_path is None:
        print(
            "warning: running Terminal-Bench 2.1 on ARM64 without --terminalbench-force-build; "
            "7 of 8 pinned images are amd64-only and verifiers may crash under QEMU emulation. "
            "Pass --terminalbench-force-build or supply native ARM64 images via --terminalbench-path.",
            file=sys.stderr,
        )


def build_harbor_command(
    *,
    harbor_cmd: Sequence[str],
    task_ids: Sequence[str],
    model: str,
    base_url: str,
    jobs_dir: Path,
    job_name: str,
    dataset: str = DEFAULT_HARBOR_DATASET,
    local_dataset_path: Path | None = None,
    agent: str = DEFAULT_HARBOR_AGENT,
    temperature: float | None = None,
    concurrency: int = DEFAULT_TERMINALBENCH_CONCURRENCY,
    force_build: bool = False,
) -> list[str]:
    """Build the Harbor CLI command line for running a frozen slice of Terminal-Bench 2.1."""
    if not task_ids:
        raise ValueError("build_harbor_command requires at least one task_id")
    normalized_url = normalize_base_url(base_url)
    clamped_concurrency = max(1, min(concurrency, MAX_HARBOR_CONCURRENCY))

    cmd: list[str] = [*harbor_cmd, "run"]
    if local_dataset_path is not None:
        cmd.extend(["--path", str(local_dataset_path)])
    else:
        cmd.extend(["--dataset", dataset])
    for task_id in task_ids:
        cmd.extend(["--include-task-name", task_id])
    cmd.extend(["--agent", agent])
    cmd.extend(["--model", format_harbor_model(model)])
    cmd.extend(["--ak", f"api_base={normalized_url}"])
    if temperature is not None:
        cmd.extend(["--ak", f"temperature={temperature}"])
    if force_build:
        cmd.append("--force-build")
    cmd.extend(
        [
            "--env",
            "docker",
            "--jobs-dir",
            str(jobs_dir),
            "--job-name",
            job_name,
            "--n-concurrent",
            str(clamped_concurrency),
            "--n-attempts",
            "1",
            "--yes",
        ]
    )
    return cmd


def load_terminalbench_grades(path: Path) -> tuple[TerminalBenchGrade, ...]:
    """Read previously recorded Terminal-Bench 2.1 grades from a JSONL file."""
    return load_jsonl_by_attempt_id(
        path,
        TerminalBenchGrade,
        should_replace=lambda existing, new: existing.error_type is not None or new.error_type is None,
    )


def _optional_int(obj: JsonObject, key: str) -> int | None:
    value = obj.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _extract_reward(payload: JsonObject) -> float | None:
    verifier_result = payload.get("verifier_result")
    if not isinstance(verifier_result, dict):
        return None
    rewards = verifier_result.get("rewards")
    if not isinstance(rewards, dict) or not rewards:
        return None
    direct = rewards.get("reward")
    if isinstance(direct, int | float) and not isinstance(direct, bool):
        return float(direct)
    numeric = [float(val) for val in rewards.values() if isinstance(val, int | float) and not isinstance(val, bool)]
    return max(numeric) if numeric else None


def _extract_exception(payload: JsonObject) -> tuple[str | None, str | None]:
    raw_exc = payload.get("exception_info")
    if raw_exc is None:
        return None, None
    if isinstance(raw_exc, dict):
        raw_type = raw_exc.get("exception_type")
        raw_msg = raw_exc.get("exception_message")
        exc_type = raw_type if isinstance(raw_type, str) and raw_type else "HarborException"
        exc_msg = raw_msg if isinstance(raw_msg, str) and raw_msg else orjson.dumps(raw_exc).decode("utf-8")[:300]
        return exc_type, exc_msg
    return "HarborException", str(raw_exc)[:300]


def _parse_latency_seconds(payload: JsonObject) -> float:
    started = payload.get("started_at")
    finished = payload.get("finished_at")
    if not isinstance(started, str) or not isinstance(finished, str):
        return 0.0
    try:
        start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(finished.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    return max(0.0, round((end_dt - start_dt).total_seconds(), 4))


def parse_harbor_job_results(
    job_dir: Path,
    tasks: Sequence[TerminalBenchTaskIdEntry],
) -> tuple[tuple[Stage1AttemptRecord, ...], tuple[TerminalBenchGrade, ...]]:
    """Parse Harbor `<job_dir>/*/result.json` trial files into Stage 1 records and Terminal-Bench grades."""
    trials_by_task: dict[str, JsonObject] = {}
    if job_dir.is_dir():
        for result_file in sorted(job_dir.glob("*/result.json")):
            if not result_file.is_file():
                continue
            try:
                payload = normalize_json_object(orjson.loads(result_file.read_bytes()))
            except (OSError, orjson.JSONDecodeError, ValueError):
                continue
            raw_task = payload.get("task_name")
            if isinstance(raw_task, str) and raw_task:
                trials_by_task[raw_task] = payload
                normalized_task = normalize_harbor_task_name(raw_task)
                if normalized_task:
                    trials_by_task[normalized_task] = payload

    now_utc = datetime.now(UTC).isoformat()
    records: list[Stage1AttemptRecord] = []
    grades: list[TerminalBenchGrade] = []

    for task in tasks:
        attempt_id = make_attempt_id("terminalbench_v2_1", task.id_aa, 0)
        trial = trials_by_task.get(task.id_aa)
        if trial is None:
            records.append(
                Stage1AttemptRecord(
                    attempt_id=attempt_id,
                    eval_name="terminalbench_v2_1",
                    id_aa=task.id_aa,
                    repeat_index=0,
                    rank=task.rank,
                    status="error",
                    response_text="",
                    latency_seconds=0.0,
                    error_message=f"Harbor produced no trial result for task {task.id_aa}",
                    cross_model_median_tokens=task.cross_model_median_tokens,
                    created_utc=now_utc,
                )
            )
            grades.append(
                TerminalBenchGrade(
                    attempt_id=attempt_id,
                    id_aa=task.id_aa,
                    repeat_index=0,
                    passed=False,
                    reward=0.0,
                    error_type="missing_trial",
                    error_message=f"Harbor produced no trial result for task {task.id_aa}",
                )
            )
            continue

        raw_reward = _extract_reward(trial)
        exc_type, exc_msg = _extract_exception(trial)
        raw_trial_name = trial.get("trial_name")
        trial_name = raw_trial_name if isinstance(raw_trial_name, str) and raw_trial_name else None

        input_tokens: int | None = None
        output_tokens: int | None = None
        agent_result = trial.get("agent_result")
        if isinstance(agent_result, dict):
            input_tokens = _optional_int(agent_result, "n_input_tokens")
            output_tokens = _optional_int(agent_result, "n_output_tokens")

        if exc_type is None and raw_reward is None:
            exc_type = "missing_verifier_result"
            exc_msg = f"Harbor trial missing verifier_result/rewards for task {task.id_aa}"
        reward = 0.0 if raw_reward is None else raw_reward
        passed = exc_type is None and reward >= 1.0
        status: AttemptStatus = "error" if exc_type is not None else "completed"
        latency = _parse_latency_seconds(trial)

        records.append(
            Stage1AttemptRecord(
                attempt_id=attempt_id,
                eval_name="terminalbench_v2_1",
                id_aa=task.id_aa,
                repeat_index=0,
                rank=task.rank,
                status=status,
                response_text="",
                prompt_tokens=input_tokens,
                output_tokens=output_tokens,
                finish_reason="error" if status == "error" else "stop",
                latency_seconds=latency,
                error_message=exc_msg,
                cross_model_median_tokens=task.cross_model_median_tokens,
                created_utc=now_utc,
            )
        )
        grades.append(
            TerminalBenchGrade(
                attempt_id=attempt_id,
                id_aa=task.id_aa,
                repeat_index=0,
                passed=passed,
                reward=reward,
                output_tokens=output_tokens,
                input_tokens=input_tokens,
                trial_name=trial_name,
                error_type=exc_type,
                error_message=exc_msg,
            )
        )

    return tuple(records), tuple(grades)


def _read_log_tail(log_path: Path, secret_value: str | None, max_chars: int = 300) -> str:
    if not log_path.is_file():
        return ""
    try:
        raw = log_path.read_bytes()
    except OSError:
        return ""
    text = raw[-4096:].decode("utf-8", errors="replace").strip()
    if secret_value:
        text = text.replace(secret_value, "[REDACTED]")
    return text[-max_chars:]


def _checkpoint_harbor_results(
    *,
    job_dir: Path,
    pending_tasks: Sequence[TerminalBenchTaskIdEntry],
    responses_path: Path,
    grades_path: Path,
    existing_responses: dict[str, Stage1AttemptRecord],
    existing_grades: dict[str, TerminalBenchGrade],
    only_present_trials: bool = False,
) -> None:
    new_records, new_grades = parse_harbor_job_results(job_dir, pending_tasks)
    for record, grade in zip(new_records, new_grades, strict=True):
        if only_present_trials and grade.error_type == "missing_trial":
            continue
        append_jsonl_record(responses_path, orjson.dumps(record.model_dump(mode="json")))
        existing_responses[record.attempt_id] = record
        append_jsonl_record(grades_path, orjson.dumps(grade.model_dump(mode="json")))
        existing_grades[grade.attempt_id] = grade


def run_terminalbench_tasks(
    config: TerminalBenchRunConfig,
    tasks: Sequence[TerminalBenchTaskIdEntry],
    *,
    manifest: TerminalBenchIdManifest | None = None,
) -> tuple[tuple[Stage1AttemptRecord, ...], tuple[TerminalBenchGrade, ...]]:
    """Run pending Terminal-Bench 2.1 tasks via Harbor + Docker and checkpoint results to disk."""
    if not tasks:
        return (), ()
    normalized_url = normalize_base_url(config.base_url)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = config.output_dir / RESPONSES_FILENAME
    grades_path = config.output_dir / TERMINALBENCH_GRADES_FILENAME

    if not config.resume and grades_path.exists():
        grades_path.unlink()

    existing_responses = (
        {
            record.attempt_id: record
            for record in load_recorded_responses(responses_path)
            if record.eval_name == "terminalbench_v2_1"
        }
        if config.resume
        else {}
    )
    existing_grades = (
        {grade.attempt_id: grade for grade in load_terminalbench_grades(grades_path)} if config.resume else {}
    )

    pending_tasks: list[TerminalBenchTaskIdEntry] = []
    for task in tasks:
        attempt_id = make_attempt_id("terminalbench_v2_1", task.id_aa, 0)
        existing_rec = existing_responses.get(attempt_id)
        existing_grade = existing_grades.get(attempt_id)
        if (
            existing_rec is not None
            and existing_rec.status != "error"
            and existing_grade is not None
            and existing_grade.error_type is None
        ):
            continue
        pending_tasks.append(task)

    if pending_tasks:
        docker_ok, docker_detail = check_docker_available(config.docker_bin)
        if not docker_ok:
            raise RuntimeError(
                f"Terminal-Bench 2.1 requires Docker ({docker_detail}). "
                "Start Docker, run `--profile small` for HTTP-only checks, or pass `--skip-unavailable-evals`."
            )
        harbor_cmd = resolve_harbor_command(config.harbor_bin)
        if harbor_cmd is None:
            raise RuntimeError(
                "Terminal-Bench 2.1 requires the Harbor CLI (`harbor` or `uvx` on PATH). "
                "Install Harbor (`uv tool install harbor` or pass `--harbor-bin <path>`), "
                "run `--profile small`, or pass `--skip-unavailable-evals`."
            )

        _warn_if_arm64_without_force_build(config)

        dataset_spec = (
            config.dataset
            if config.dataset is not None
            else (manifest.harbor_dataset if manifest is not None else DEFAULT_HARBOR_DATASET)
        )
        agent_name = (
            config.agent
            if config.agent is not None
            else (manifest.agent if manifest is not None else DEFAULT_HARBOR_AGENT)
        )
        jobs_dir = config.output_dir / TERMINALBENCH_JOBS_DIRNAME
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_name = f"tb21-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
        job_dir = jobs_dir / job_name
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "harbor.log"

        cmd = build_harbor_command(
            harbor_cmd=harbor_cmd,
            task_ids=[task.id_aa for task in pending_tasks],
            model=config.model,
            base_url=normalized_url,
            jobs_dir=jobs_dir,
            job_name=job_name,
            dataset=dataset_spec,
            local_dataset_path=config.local_dataset_path,
            agent=agent_name,
            temperature=config.temperature,
            concurrency=config.concurrency,
            force_build=config.force_build,
        )

        secret_value = config.api_key.get_secret_value() if config.api_key is not None else None
        env = dict(os.environ)
        env["OPENAI_API_BASE"] = normalized_url
        env["OPENAI_API_KEY"] = secret_value if secret_value is not None else "not-required"

        try:
            with log_path.open("wb") as log_handle:
                completed = subprocess.run(
                    cmd,
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=config.timeout_seconds,
                    check=False,
                )
        except subprocess.TimeoutExpired as error:
            if any(job_dir.glob("*/result.json")):
                _checkpoint_harbor_results(
                    job_dir=job_dir,
                    pending_tasks=pending_tasks,
                    responses_path=responses_path,
                    grades_path=grades_path,
                    existing_responses=existing_responses,
                    existing_grades=existing_grades,
                    only_present_trials=True,
                )
            detail = _read_log_tail(log_path, secret_value)
            suffix = f" (log tail: {detail})" if detail else ""
            raise RuntimeError(
                f"Harbor timed out after {config.timeout_seconds:.0f}s{suffix}; partial trials checkpointed"
            ) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f"Harbor execution failed: {error}") from error

        result_files = list(job_dir.glob("*/result.json")) if job_dir.is_dir() else []
        if completed.returncode != 0 and not result_files:
            detail = _read_log_tail(log_path, secret_value)
            raise RuntimeError(
                f"Harbor exited with code {completed.returncode} and produced no trial results: {detail}"
            )

        _checkpoint_harbor_results(
            job_dir=job_dir,
            pending_tasks=pending_tasks,
            responses_path=responses_path,
            grades_path=grades_path,
            existing_responses=existing_responses,
            existing_grades=existing_grades,
        )

    ordered_records = tuple(
        existing_responses[make_attempt_id("terminalbench_v2_1", task.id_aa, 0)]
        for task in tasks
        if make_attempt_id("terminalbench_v2_1", task.id_aa, 0) in existing_responses
    )
    ordered_grades = tuple(
        existing_grades[make_attempt_id("terminalbench_v2_1", task.id_aa, 0)]
        for task in tasks
        if make_attempt_id("terminalbench_v2_1", task.id_aa, 0) in existing_grades
    )
    return ordered_records, ordered_grades
