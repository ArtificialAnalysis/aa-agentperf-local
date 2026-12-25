"""Shared atomic file and JSONL checkpoint helpers for the accuracy battery."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from pathlib import Path

from agentperf_local.accuracy.models import (
    HleJudgeGrade,
    OmniscienceJudgeGrade,
    Stage1AttemptRecord,
    TerminalBenchGrade,
)
from agentperf_local.common.models import read_record


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` via a same-directory temporary file with fsync and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with temp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def append_jsonl_record(path: Path, payload: bytes) -> None:
    """Append one compact JSON record line to `path` and fsync to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as target:
        target.write(payload + b"\n")
        target.flush()
        os.fsync(target.fileno())


def load_jsonl_by_attempt_id[Model: (Stage1AttemptRecord, HleJudgeGrade, OmniscienceJudgeGrade, TerminalBenchGrade)](
    path: Path,
    model_type: type[Model],
    *,
    should_replace: Callable[[Model, Model], bool] | None = None,
) -> tuple[Model, ...]:
    """Read JSONL records deduplicated by `attempt_id`, optionally keeping preferred entries."""
    if not path.is_file():
        return ()
    by_id: dict[str, Model] = {}
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(), start=1):
        if not raw_line.strip():
            continue
        record = read_record(model_type, raw_line, f"{path.name}:{line_number}")
        existing = by_id.get(record.attempt_id)
        if existing is None or should_replace is None or should_replace(existing, record):
            by_id[record.attempt_id] = record
    return tuple(by_id.values())
