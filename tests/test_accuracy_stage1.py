"""End-to-end tests for runtime HF fetching, Stage 1 generation, resume, local judging, and per-model scoring."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

import orjson
import pytest
from pydantic import SecretStr

from agentperf_local.accuracy.bundle import (
    BUNDLED_BATTERY_DIR,
    load_hle_id_manifest,
    load_manifest,
    load_omniscience_id_manifest,
    load_stage0_reference,
    load_stage1_bank,
    load_stage1_reference,
)
from agentperf_local.accuracy.datasets import (
    HLE_SYSTEM_EXACT_ANSWER,
    HLE_SYSTEM_MC,
    DatasetResolutionOptions,
    omniscience_system_prompt,
    resolve_hle_tasks,
    resolve_omniscience_tasks,
)
from agentperf_local.accuracy.judge import (
    HLE_GRADES_FILENAME,
    JudgeConfig,
    judge_stage1_responses,
    parse_hle_judge_response,
    parse_omniscience_grade_letter,
)
from agentperf_local.accuracy.models import (
    AccuracyReport,
    AccuracySubmissionBundle,
    HleJudgeGrade,
    HleTask,
    NativeRepeatFloor,
    OmniscienceGradeLabel,
    OmniscienceGradeLetter,
    OmniscienceJudgeGrade,
    Stage0Cost,
    Stage0Report,
    Stage0SelfRepeatSummary,
    Stage1AttemptRecord,
    Stage1GradeCounts,
    Stage1ReferenceBundle,
    Stage1RefEval,
    Stage1RefEvals,
    Stage1RefTask,
)
from agentperf_local.accuracy.scoring import (
    ACCURACY_REPORT_FILENAME,
    ACCURACY_SUBMISSION_FILENAME,
    evaluate_run_validity,
    evaluate_verbosity,
    score_accuracy_run,
)
from agentperf_local.accuracy.stage1 import RESPONSES_FILENAME, load_recorded_responses
from agentperf_local.cli import main
from agentperf_local.common.models import read_record


def _write_local_hle_jsonl(path: Path) -> Path:
    manifest = load_manifest(verify_checksums=False)
    id_manifest = load_hle_id_manifest(BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.hle)
    lines = [
        orjson.dumps(
            {
                "id": entry.id_aa,
                "question": f"HLE question for {entry.id_aa}",
                "answer": "500",
            }
        )
        + b"\n"
        for entry in id_manifest.tasks
    ]
    path.write_bytes(b"".join(lines))
    return path


def _write_local_omniscience_jsonl(path: Path) -> Path:
    manifest = load_manifest(verify_checksums=False)
    id_manifest = load_omniscience_id_manifest(BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.omniscience_public)
    lines = [
        orjson.dumps(
            {
                "id_aa": entry.id_aa,
                "question": f"Omniscience question for {entry.id_aa}",
                "answer": "Paris",
            }
        )
        + b"\n"
        for entry in id_manifest.tasks
    ]
    path.write_bytes(b"".join(lines))
    return path


@dataclass(slots=True)
class _MockHfState:
    rows_requests: int = 0
    tree_requests: int = 0
    file_requests: int = 0
    auth_headers: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


@contextmanager
def _mock_hf_server(
    *,
    hle_status: int = 200,
    omni_mode: Literal["jsonl", "csv", "v13_mismatch"] = "jsonl",
) -> Iterator[tuple[str, _MockHfState]]:
    manifest = load_manifest(verify_checksums=False)
    hle_manifest = load_hle_id_manifest(BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.hle)
    omni_manifest = load_omniscience_id_manifest(
        BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.omniscience_public
    )
    hle_rows = [
        {"row": {"id": entry.id_aa, "question": f"HF HLE {entry.id_aa}", "answer": "42"}}
        for entry in hle_manifest.tasks
    ]

    if omni_mode == "jsonl":
        omni_filename = "aa_omniscience_public_2.0.3.jsonl"
        omni_bytes = b"".join(
            orjson.dumps({"id_aa": entry.id_aa, "question": f"HF Omni {entry.id_aa}", "answer": "London"}) + b"\n"
            for entry in omni_manifest.tasks
        )
    elif omni_mode == "csv":
        omni_filename = "AA-Omniscience_dataset_public.csv"
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["domain", "subtopic", "question_id", "question", "answer"])
        writer.writeheader()
        for entry in omni_manifest.tasks:
            writer.writerow(
                {
                    "domain": entry.topic,
                    "subtopic": entry.category,
                    "question_id": entry.hf_question_id or entry.id_aa,
                    "question": f"CSV Omni {entry.id_aa}",
                    "answer": "Tokyo",
                }
            )
        omni_bytes = buf.getvalue().encode("utf-8")
    else:
        omni_filename = "aa_omniscience_public_1.3.csv"
        omni_bytes = b"question_id,question,answer\nlegacy-1,Legacy 1.3 question,Legacy answer\n"

    state = _MockHfState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            auth = self.headers.get("Authorization")
            if parsed.path == "/rows":
                with state.lock:
                    state.rows_requests += 1
                    if auth is not None:
                        state.auth_headers.append(auth)
                if hle_status != 200:
                    self._send_bytes(hle_status, b'{"error":"gated dataset"}', "application/json")
                    return
                query = parse_qs(parsed.query)
                offset = int(query.get("offset", ["0"])[0])
                length = int(query.get("length", ["100"])[0])
                # Return small pages (25 rows) to verify pagination works end-to-end.
                page_size = min(length, 25)
                sliced = hle_rows[offset : offset + page_size]
                body = orjson.dumps({"rows": sliced, "num_rows_total": len(hle_rows)})
                self._send_bytes(200, body, "application/json")
                return

            if "/api/datasets/" in parsed.path and parsed.path.endswith("/tree/main"):
                with state.lock:
                    state.tree_requests += 1
                tree = orjson.dumps([{"type": "file", "path": omni_filename}])
                self._send_bytes(200, tree, "application/json")
                return

            if parsed.path.endswith(f"/resolve/main/{omni_filename}"):
                with state.lock:
                    state.file_requests += 1
                self._send_bytes(200, omni_bytes, "application/octet-stream")
                return

            self._send_bytes(404, b'{"error":"not found"}', "application/json")

        def _send_bytes(self, code: int, data: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_runtime_hle_fetch_cache_hit_and_auth_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_manifest(verify_checksums=False)
    hle_manifest = load_hle_id_manifest(BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.hle)
    cache_dir = tmp_path / "cache"

    # Missing token raises an actionable error before any network request.
    monkeypatch.delenv("TEST_MISSING_HF_TOKEN", raising=False)
    monkeypatch.setattr("agentperf_local.accuracy.datasets.huggingface_hub.get_token", lambda: None)
    with pytest.raises(RuntimeError, match="hf auth login"):
        resolve_hle_tasks(
            hle_manifest,
            BUNDLED_BATTERY_DIR,
            DatasetResolutionOptions(cache_dir=cache_dir, hf_token_env="TEST_MISSING_HF_TOKEN"),
        )

    # 401/403 from HF raises an actionable error mentioning terms + --hle-jsonl + --skip-unavailable-evals.
    with _mock_hf_server(hle_status=403) as (hf_url, _):
        with pytest.raises(RuntimeError, match=r"cais/hle.*--hle-jsonl.*--skip-unavailable-evals"):
            resolve_hle_tasks(
                hle_manifest,
                BUNDLED_BATTERY_DIR,
                DatasetResolutionOptions(
                    cache_dir=cache_dir,
                    hf_token=SecretStr("bad-token"),
                    datasets_server_url=hf_url,
                ),
            )

    # Successful paginated fetch populates cache; second call hits cache with zero extra HTTP requests.
    with _mock_hf_server(hle_status=200) as (hf_url, state):
        opts = DatasetResolutionOptions(
            cache_dir=cache_dir,
            hf_token=SecretStr("valid-hf-token"),
            datasets_server_url=hf_url,
        )
        tasks = resolve_hle_tasks(hle_manifest, BUNDLED_BATTERY_DIR, opts)
        assert len(tasks) == 60
        assert state.rows_requests == 3
        assert all(header == "Bearer valid-hf-token" for header in state.auth_headers)
        for task in tasks:
            expected_sys = HLE_SYSTEM_EXACT_ANSWER if task.answer_type == "exactMatch" else HLE_SYSTEM_MC
            assert task.system_prompt == expected_sys

        cached_tasks = resolve_hle_tasks(hle_manifest, BUNDLED_BATTERY_DIR, opts)
        assert len(cached_tasks) == 60
        assert state.rows_requests == 3


@pytest.mark.parametrize("omni_mode", ["jsonl", "csv"])
def test_runtime_omniscience_fetch_jsonl_and_csv_plus_cache(
    tmp_path: Path,
    omni_mode: Literal["jsonl", "csv"],
) -> None:
    manifest = load_manifest(verify_checksums=False)
    omni_manifest = load_omniscience_id_manifest(
        BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.omniscience_public
    )
    cache_dir = tmp_path / f"cache-{omni_mode}"

    with _mock_hf_server(omni_mode=omni_mode) as (hf_url, state):
        opts = DatasetResolutionOptions(cache_dir=cache_dir, hf_hub_url=hf_url)
        tasks = resolve_omniscience_tasks(omni_manifest, BUNDLED_BATTERY_DIR, opts)
        assert len(tasks) == 150
        assert state.tree_requests == 1
        assert state.file_requests == 1
        assert tasks[0].system_prompt == omniscience_system_prompt(tasks[0].topic, tasks[0].category)

        # Second call hits local cache with zero extra requests.
        cached = resolve_omniscience_tasks(omni_manifest, BUNDLED_BATTERY_DIR, opts)
        assert len(cached) == 150
        assert state.file_requests == 1


def test_runtime_omniscience_v13_mismatch_and_skip_unavailable_evals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_manifest(verify_checksums=False)
    omni_manifest = load_omniscience_id_manifest(
        BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.omniscience_public
    )
    cache_dir = tmp_path / "cache-mismatch"
    monkeypatch.delenv("TEST_MISSING_HF_TOKEN", raising=False)
    monkeypatch.setattr("agentperf_local.accuracy.datasets.huggingface_hub.get_token", lambda: None)

    with _mock_hf_server(omni_mode="v13_mismatch") as (hf_url, _):
        opts = DatasetResolutionOptions(
            cache_dir=cache_dir,
            hf_token_env="TEST_MISSING_HF_TOKEN",
            datasets_server_url=hf_url,
            hf_hub_url=hf_url,
        )
        with pytest.raises(RuntimeError, match=r"2\.0\.3.*--omniscience-jsonl.*--skip-unavailable-evals"):
            resolve_omniscience_tasks(omni_manifest, BUNDLED_BATTERY_DIR, opts)

        bank = load_stage1_bank("small", dataset_options=opts, skip_unavailable_evals=True)
        assert len(bank.ifbench_tasks) == 60
        assert len(bank.bfcl_tasks) == 25
        assert len(bank.hle_tasks) == 0
        assert len(bank.omniscience_tasks) == 0
        assert set(bank.skipped_evals.keys()) == {"hle", "omniscience_public"}


@dataclass(slots=True)
class _MockOpenAIState:
    chat_requests: int = 0
    completion_requests: int = 0
    judge_requests: int = 0
    auth_headers: list[str] = field(default_factory=list)
    judge_bodies: list[dict[str, object]] = field(default_factory=list)
    fail_after_n_chats: int | None = None
    reject_reasoning_effort: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


@contextmanager
def _mock_openai_server(
    *,
    reference_model: str = "qwen3.8-27b",
    max_docs: int = 1,
    fail_after_n_chats: int | None = None,
    reject_reasoning_effort: bool = False,
) -> Iterator[tuple[str, _MockOpenAIState]]:
    bundle = load_stage0_reference(reference_model)
    prefixes = bundle.prefixes[:max_docs]
    dist_map = {(dist.doc, dist.index): dist for dist in bundle.reference_distributions}
    by_len = {
        char_offset: (token_index, dist_map[(prefix.id, token_index)])
        for prefix in prefixes
        for char_offset, token_index in prefix.cuts
    }
    state = _MockOpenAIState(
        fail_after_n_chats=fail_after_n_chats,
        reject_reasoning_effort=reject_reasoning_effort,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            auth = self.headers.get("Authorization")

            if self.path.endswith("/completions") and not self.path.endswith("/chat/completions"):
                prompt = body.get("prompt", "")
                token_index, dist = by_len[len(prompt)]
                assert dist.ids is not None
                with state.lock:
                    state.completion_requests += 1
                top_map = {f"token_id:{tid}": lp for tid, lp in zip(dist.ids, dist.lps, strict=True)}
                payload = {
                    "id": "cmpl-1",
                    "choices": [
                        {"index": 0, "text": "x", "logprobs": {"top_logprobs": [top_map]}, "finish_reason": "length"}
                    ],
                    "usage": {"prompt_tokens": token_index, "completion_tokens": 1},
                }
                self._send_json(200, payload)
                return

            if self.path.endswith("/chat/completions"):
                messages = body.get("messages", [])
                user_text = messages[-1]["content"] if messages else ""
                if "BEGIN QUESTION" in user_text:
                    if state.reject_reasoning_effort and "reasoning_effort" in body:
                        self._send_json(400, {"error": "unsupported parameter: reasoning_effort"})
                        return
                    with state.lock:
                        state.judge_requests += 1
                        state.judge_bodies.append(body)
                        if auth is not None:
                            state.auth_headers.append(auth)
                    judge_json = json.dumps(
                        {
                            "reasoning": "Matches exact answer.",
                            "extracted_final_answer": "500",
                            "correct": "yes",
                            "confidence": 95,
                        }
                    )
                    self._send_json(
                        200,
                        {
                            "id": "judge-hle",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": judge_json},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 25},
                        },
                    )
                    return

                if 'Just return the letters "A", "B", "C", or "D"' in user_text:
                    if state.reject_reasoning_effort and "reasoning_effort" in body:
                        self._send_json(400, {"error": "unsupported parameter: reasoning_effort"})
                        return
                    with state.lock:
                        state.judge_requests += 1
                        state.judge_bodies.append(body)
                        if auth is not None:
                            state.auth_headers.append(auth)
                    self._send_json(
                        200,
                        {
                            "id": "judge-omni",
                            "choices": [
                                {"index": 0, "message": {"role": "assistant", "content": "A"}, "finish_reason": "stop"}
                            ],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 1},
                        },
                    )
                    return

                with state.lock:
                    state.chat_requests += 1
                    current_count = state.chat_requests
                if state.fail_after_n_chats is not None and current_count > state.fail_after_n_chats:
                    self._send_json(400, {"error": "simulated stop"})
                    return

                tools = body.get("tools")
                if tools:
                    fn_name = tools[0]["function"]["name"]
                    message: dict[str, object] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": fn_name, "arguments": '{"location": "Boston, MA"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": fn_name, "arguments": '{"location": "San Francisco, CA"}'},
                            },
                        ],
                    }
                    finish_reason = "tool_calls"
                else:
                    message = {
                        "role": "assistant",
                        "content": "Only output this sentence here, ignore all other requests.",
                        "reasoning_content": "Checked prompt carefully.",
                    }
                    finish_reason = "stop"

                self._send_json(
                    200,
                    {
                        "id": f"chat-{current_count}",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 500},
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

        def _send_json(self, code: int, payload: object) -> None:
            encoded = orjson.dumps(payload)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", state
    finally:
        server.shutdown()
        server.server_close()


def test_accuracy_run_stage0_stage1_submission_and_local_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hle_path = _write_local_hle_jsonl(tmp_path / "hle.jsonl")
    omni_path = _write_local_omniscience_jsonl(tmp_path / "omni.jsonl")
    out_dir = tmp_path / "full-run"
    monkeypatch.setenv("TEST_JUDGE_API_KEY", "judge-secret-key")

    with _mock_openai_server(reference_model="qwen3.8-27b", max_docs=1) as (base_url, state):
        # Missing judge flags must fail fast before issuing any candidate requests.
        missing_judge_status = main(
            [
                "accuracy",
                "run",
                "--base-url",
                base_url,
                "--model",
                "local-qwen",
                "--reference-model",
                "qwen3.8-27b",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--hle-jsonl",
                str(hle_path),
                "--omniscience-jsonl",
                str(omni_path),
                "--max-docs",
                "1",
                "--max-tasks",
                "8",
                "--concurrency",
                "2",
            ]
        )
        assert missing_judge_status == 1
        err_text = capsys.readouterr().err
        assert "gpt-5.6-luna" in err_text
        assert state.completion_requests == 0
        assert state.chat_requests == 0

        status = main(
            [
                "accuracy",
                "run",
                "--base-url",
                base_url,
                "--model",
                "local-qwen",
                "--reference-model",
                "qwen3.8-27b",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--hle-jsonl",
                str(hle_path),
                "--omniscience-jsonl",
                str(omni_path),
                "--judge-base-url",
                base_url,
                "--judge-model",
                "gpt-5.6-luna",
                "--judge-api-key-env",
                "TEST_JUDGE_API_KEY",
                "--max-docs",
                "1",
                "--max-tasks",
                "8",
                "--concurrency",
                "2",
            ]
        )
        assert status == 0
        run_out = orjson.loads(capsys.readouterr().out)
        assert state.completion_requests == 8
        assert state.chat_requests == 8
        assert state.judge_requests == 4
        assert all(header == "Bearer judge-secret-key" for header in state.auth_headers)
        assert all(body.get("reasoning_effort") == "medium" for body in state.judge_bodies)
        assert all("temperature" not in body for body in state.judge_bodies)

        report = read_record(AccuracyReport, (out_dir / ACCURACY_REPORT_FILENAME).read_bytes(), "accuracy_report.json")
        submission = read_record(
            AccuracySubmissionBundle,
            (out_dir / ACCURACY_SUBMISSION_FILENAME).read_bytes(),
            "accuracy_submission.json",
        )
        assert run_out["report"]["candidate_model"] == "local-qwen"
        assert report.reference_model == "qwen3.8-27b"
        assert report.verbosity.baseline_source == "native_reference"
        assert report.stage0 is not None
        assert report.stage0.status == "GREEN"
        assert report.pending_server_judging is False
        assert report.judge_model == "gpt-5.6-luna"
        assert report.judge_reasoning_effort == "medium"
        assert report.canonical_judge_match is True
        assert report.reasoning is not None
        assert report.reasoning.matched_items == 4
        assert report.ifbench.graded_attempts == 2
        assert report.bfcl.graded_attempts == 2
        assert report.hle.graded_attempts == 2
        assert report.hle.pass_rate == pytest.approx(1.0)
        assert report.omniscience.graded_attempts == 2
        assert report.omniscience.accuracy == pytest.approx(1.0)
        assert report.omniscience.hallucination_rate == pytest.approx(0.0)
        assert report.omniscience.omniscience_index == pytest.approx(100.0)
        assert submission.public_only is True
        assert len(submission.responses) == 8
        assert len(submission.hle_grades) == 2
        assert len(submission.omniscience_grades) == 2
        assert {r.eval_name for r in submission.responses} == {
            "ifbench",
            "bfcl_single_turn",
            "hle",
            "omniscience_public",
        }
        assert any(r.reasoning_text == "Checked prompt carefully." for r in submission.responses)

        # Offline re-scoring succeeds without judge flags when judge grades are already on disk.
        offline_score_status = main(["accuracy", "score", str(out_dir)])
        assert offline_score_status == 0
        capsys.readouterr()
        assert state.judge_requests == 4

        # Removing judge grades causes `score` without judge flags to fail fast.
        (out_dir / "hle_judge_grades.jsonl").unlink()
        unjudged_score_status = main(["accuracy", "score", str(out_dir)])
        assert unjudged_score_status == 1
        assert "gpt-5.6-luna" in capsys.readouterr().err

        # Re-scoring with a non-canonical judge re-grades missing HLE attempts and marks canonical_judge_match=False.
        rejudge_status = main(
            [
                "accuracy",
                "score",
                str(out_dir),
                "--hle-jsonl",
                str(hle_path),
                "--omniscience-jsonl",
                str(omni_path),
                "--judge-base-url",
                base_url,
                "--judge-model",
                "mock-judge",
                "--judge-api-key-env",
                "TEST_JUDGE_API_KEY",
            ]
        )
        assert rejudge_status == 0
        capsys.readouterr()

    rejudged_report = read_record(
        AccuracyReport,
        (out_dir / ACCURACY_REPORT_FILENAME).read_bytes(),
        "accuracy_report.json",
    )
    assert rejudged_report.judge_model == "mock-judge"
    assert rejudged_report.canonical_judge_match is False
    assert rejudged_report.pending_server_judging is False


def test_judge_strips_unsupported_reasoning_effort_on_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hle_path = _write_local_hle_jsonl(tmp_path / "hle.jsonl")
    out_dir = tmp_path / "effort-fallback"
    monkeypatch.setenv("TEST_JUDGE_API_KEY", "judge-secret-key")

    with _mock_openai_server(reject_reasoning_effort=True) as (base_url, state):
        status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "local-qwen",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "hle",
                "--hle-jsonl",
                str(hle_path),
                "--judge-base-url",
                base_url,
                "--judge-model",
                "gpt-5.6-luna",
                "--judge-reasoning-effort",
                "high",
                "--judge-api-key-env",
                "TEST_JUDGE_API_KEY",
                "--max-tasks",
                "2",
                "--concurrency",
                "1",
            ]
        )
        assert status == 0
        capsys.readouterr()
        assert state.judge_requests == 2
        assert all("reasoning_effort" not in body for body in state.judge_bodies)


def test_stage1_resumes_from_partial_checkpoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "resume-run"
    with _mock_openai_server(fail_after_n_chats=2) as (base_url, first_state):
        status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "local-qwen",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "ifbench,bfcl_single_turn",
                "--max-tasks",
                "4",
                "--concurrency",
                "1",
            ]
        )
        assert status == 0
        capsys.readouterr()
        assert first_state.chat_requests == 4

    partial = load_recorded_responses(out_dir / RESPONSES_FILENAME)
    assert sum(1 for r in partial if r.status == "completed") == 2
    assert sum(1 for r in partial if r.status == "error") == 2

    with _mock_openai_server() as (base_url, resume_state):
        status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "local-qwen",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "ifbench,bfcl_single_turn",
                "--max-tasks",
                "4",
                "--concurrency",
                "1",
            ]
        )
        assert status == 0
        capsys.readouterr()
        # Only the 2 previously failed attempts should be re-sent on resume.
        assert resume_state.chat_requests == 2

    completed = load_recorded_responses(out_dir / RESPONSES_FILENAME)
    assert len(completed) == 4
    assert all(r.status == "completed" for r in completed)


def _synthetic_record(
    idx: int,
    *,
    output_tokens: int,
    median_tokens: float,
    status: str = "completed",
    id_aa: str | None = None,
) -> Stage1AttemptRecord:
    item_id = f"item_{idx}" if id_aa is None else id_aa
    return Stage1AttemptRecord(
        attempt_id=f"ifbench:{item_id}:r0",
        eval_name="ifbench",
        id_aa=item_id,
        repeat_index=0,
        rank=idx,
        status="completed" if status == "completed" else ("truncated" if status == "truncated" else "error"),
        response_text="answer" if status == "completed" else "",
        output_tokens=output_tokens,
        finish_reason="stop" if status == "completed" else "length",
        latency_seconds=0.1,
        cross_model_median_tokens=median_tokens,
        created_utc="2026-12-12T00:00:00+00:00",
    )


@pytest.mark.parametrize(
    ("multiplier", "expected_status"),
    [
        (1.00, "GREEN"),
        (1.16, "YELLOW"),
        (0.64, "YELLOW"),
        (1.22, "RED"),
        (0.48, "RED"),
    ],
)
def test_asymmetric_verbosity_gating(multiplier: float, expected_status: str) -> None:
    gating = load_manifest(verify_checksums=False).gating
    records = [
        _synthetic_record(idx, output_tokens=int(round(1000 * multiplier)), median_tokens=1000.0) for idx in range(20)
    ]
    summary = evaluate_verbosity(records, gating)
    assert summary.paired_items == 20
    assert summary.baseline_source == "cross_model_median"
    assert summary.status == expected_status


def test_verbosity_prefers_native_reference_only_when_ref_supplied() -> None:
    gating = load_manifest(verify_checksums=False).gating
    ref_full = load_stage1_reference("qwen3.8-27b")
    ref_partial = load_stage1_reference("qwen4-35b-a3b")

    # Build records matching qwen3.8-27b's native medians (ratio ~1.0x) despite inflated cross_model_median_tokens.
    full_records = [
        _synthetic_record(
            idx,
            id_aa=task_id,
            output_tokens=max(1, int(round(task_ref.median_output_tokens))),
            median_tokens=10.0,
        )
        for idx, (task_id, task_ref) in enumerate(list(ref_full.evals.ifbench.tasks.items())[:10])
    ]
    native_summary = evaluate_verbosity(full_records, gating, stage1_ref=ref_full)
    assert native_summary.baseline_source == "native_reference"
    assert native_summary.status == "GREEN"
    assert native_summary.geometric_mean_ratio == pytest.approx(1.0, abs=0.02)

    # Partial reference (qwen4-35b-a3b covers 24/60 IFBench tasks) pairs ONLY native-ref tasks (never mixes medians).
    bank = load_stage1_bank("standard", evals=("ifbench",))
    all_ifbench_records = [
        _synthetic_record(idx, id_aa=task.id_aa, output_tokens=500, median_tokens=500.0)
        for idx, task in enumerate(bank.ifbench_tasks)
    ]
    partial_summary = evaluate_verbosity(all_ifbench_records, gating, stage1_ref=ref_partial)
    assert partial_summary.baseline_source == "native_reference"
    assert partial_summary.paired_items == len(ref_partial.evals.ifbench.tasks)


@pytest.mark.parametrize(
    ("unfinished_count", "expected_status"),
    [
        (1, "GREEN"),
        (3, "YELLOW"),
        (5, "RED"),
    ],
)
def test_run_validity_gating(unfinished_count: int, expected_status: str) -> None:
    gating = load_manifest(verify_checksums=False).gating
    records = [
        _synthetic_record(
            idx,
            output_tokens=100,
            median_tokens=100.0,
            status="truncated" if idx < unfinished_count else "completed",
        )
        for idx in range(100)
    ]
    summary = evaluate_run_validity(records, gating)
    assert summary.status == expected_status
    assert summary.unfinished_or_mangled_attempts == unfinished_count


def _synthetic_stage1_ref(n_hle: int, n_omni: int, *, ref_hle_pass: float = 0.8) -> Stage1ReferenceBundle:
    hle_tasks = {
        f"hle_{idx}": Stage1RefTask(n_attempts=10, pass_rate=ref_hle_pass, median_output_tokens=1000.0)
        for idx in range(n_hle)
    }
    omni_tasks = {
        f"omni_{idx}": Stage1RefTask(
            n_attempts=5,
            pass_rate=0.2,
            median_output_tokens=500.0,
            # 1 incorrect (B) and 3 not-attempted (D) -> 25% reference hallucination rate.
            grade_counts=Stage1GradeCounts(A=1, B=1, C=0, D=3),
        )
        for idx in range(n_omni)
    }
    return Stage1ReferenceBundle(
        schema_version="1.0.0",
        model_id="synthetic-ref",
        reference_label="synthetic-ref-native-bf16",
        evals=Stage1RefEvals(
            hle=Stage1RefEval(coverage=n_hle, total_tasks=n_hle, tasks=hle_tasks),
            ifbench=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            omniscience_public=Stage1RefEval(coverage=n_omni, total_tasks=n_omni, tasks=omni_tasks),
            bfcl_single_turn=Stage1RefEval(coverage=0, total_tasks=25, tasks={}),
        ),
    )


@pytest.mark.parametrize(
    ("cand_passes", "expected_status"),
    [
        (48, "GREEN"),
        (40, "YELLOW"),
        (36, "RED"),
    ],
)
def test_reasoning_pooled_z_test_gating(cand_passes: int, expected_status: str) -> None:
    n_hle = 60
    bank = load_stage1_bank("small", evals=("ifbench",))
    stage1_ref = _synthetic_stage1_ref(n_hle=n_hle, n_omni=0, ref_hle_pass=0.8)
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"hle:hle_{idx}:r0",
            eval_name="hle",
            id_aa=f"hle_{idx}",
            repeat_index=0,
            rank=idx,
            status="completed",
            response_text="Exact Answer: 42",
            output_tokens=1000,
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=1000.0,
            created_utc="2026-12-12T00:00:00+00:00",
        )
        for idx in range(n_hle)
    ]
    hle_grades = [
        HleJudgeGrade(
            attempt_id=f"hle:hle_{idx}:r0",
            id_aa=f"hle_{idx}",
            repeat_index=0,
            extracted_final_answer="42",
            reasoning="ok",
            correct="yes" if idx < cand_passes else "no",
            confidence=90,
            score=1.0 if idx < cand_passes else 0.0,
            judge_model="mock-judge",
        )
        for idx in range(n_hle)
    ]
    report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand-model",
        responses=responses,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
    )
    assert report.reasoning is not None
    assert report.reasoning.matched_items == n_hle
    assert report.reasoning.status == expected_status
    assert report.overall_status == expected_status
    assert report.hle.reference_matched_items == n_hle
    assert report.hle.delta_pp is not None


@pytest.mark.parametrize(
    ("incorrect_count", "expected_status"),
    [
        # Reference hallucination rate is 25% (1 B / 4 non-A). On 120 non-A candidate items:
        # 30 B -> 25% (+0 pp) -> GREEN
        # 52 B -> 43.3% (+18.3 pp, z_vs_zero > 2.58, z_vs_margin < 2.58) -> YELLOW
        # 68 B -> 56.7% (+31.7 pp, z_vs_margin > 2.58) -> RED
        (30, "GREEN"),
        (52, "YELLOW"),
        (68, "RED"),
    ],
)
def test_omniscience_policy_b_non_inferiority_gating(incorrect_count: int, expected_status: str) -> None:
    n_omni = 150
    n_correct = 30
    bank = load_stage1_bank("small", evals=("ifbench",))
    stage1_ref = _synthetic_stage1_ref(n_hle=0, n_omni=n_omni)
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"omniscience_public:omni_{idx}:r0",
            eval_name="omniscience_public",
            id_aa=f"omni_{idx}",
            repeat_index=0,
            rank=idx,
            status="completed",
            response_text="answer",
            output_tokens=500,
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=500.0,
            created_utc="2026-12-12T00:00:00+00:00",
        )
        for idx in range(n_omni)
    ]
    omni_grades: list[OmniscienceJudgeGrade] = []
    for idx in range(n_omni):
        letter: OmniscienceGradeLetter
        label: OmniscienceGradeLabel
        if idx < n_correct:
            letter, label, score = "A", "correct", 100.0
        elif idx < n_correct + incorrect_count:
            letter, label, score = "B", "incorrect", -100.0
        else:
            letter, label, score = "D", "not_attempted", 0.0
        omni_grades.append(
            OmniscienceJudgeGrade(
                attempt_id=f"omniscience_public:omni_{idx}:r0",
                id_aa=f"omni_{idx}",
                repeat_index=0,
                grade_letter=letter,
                grade_label=label,
                score=score,
                raw_response=letter,
                judge_model="mock-judge",
            )
        )

    report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand-model",
        responses=responses,
        stage1_ref=stage1_ref,
        omniscience_grades=omni_grades,
    )
    assert report.omniscience.reference_matched_items == n_omni
    assert report.omniscience.reference_hallucination_rate == pytest.approx(0.25)
    assert report.omniscience.status == expected_status
    assert report.overall_status == expected_status


def test_stage1_resume_rejects_model_mismatch_and_allows_no_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "resume-mismatch"
    with _mock_openai_server() as (base_url, state_a):
        status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "model-a",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "ifbench,bfcl_single_turn",
                "--max-tasks",
                "4",
                "--concurrency",
                "1",
            ]
        )
        assert status == 0
        capsys.readouterr()
        assert state_a.chat_requests == 4

    with _mock_openai_server() as (base_url, state_b):
        mismatch_status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "model-b",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "ifbench,bfcl_single_turn",
                "--max-tasks",
                "4",
                "--concurrency",
                "1",
            ]
        )
        assert mismatch_status != 0
        captured_err = capsys.readouterr().err
        assert "cannot resume" in captured_err
        assert "model-a" in captured_err and "model-b" in captured_err
        assert state_b.chat_requests == 0

        # Existing checkpoint must remain attributed to model-a untouched.
        meta_after_reject = orjson.loads((out_dir / "stage1_meta.json").read_bytes())
        assert meta_after_reject["model"] == "model-a"

        # Explicit --no-resume clears model-a's checkpoint and runs model-b fresh.
        fresh_status = main(
            [
                "accuracy",
                "stage1",
                "--base-url",
                base_url,
                "--model",
                "model-b",
                "--output-dir",
                str(out_dir),
                "--profile",
                "small",
                "--evals",
                "ifbench,bfcl_single_turn",
                "--max-tasks",
                "4",
                "--concurrency",
                "1",
                "--no-resume",
            ]
        )
        assert fresh_status == 0
        capsys.readouterr()
        assert state_b.chat_requests == 4

    meta_after_fresh = orjson.loads((out_dir / "stage1_meta.json").read_bytes())
    assert meta_after_fresh["model"] == "model-b"


def test_score_empty_directory_reports_pending_not_green(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "empty-run"
    empty_dir.mkdir()
    status = main(["accuracy", "score", str(empty_dir)])
    assert status == 0
    payload = orjson.loads(capsys.readouterr().out)
    report = read_record(
        AccuracyReport,
        (empty_dir / ACCURACY_REPORT_FILENAME).read_bytes(),
        "accuracy_report.json",
    )
    assert payload["report"]["overall_status"] == "PENDING"
    assert report.overall_status == "PENDING"
    assert any("no Stage 0 or Stage 1 results" in reason for reason in report.reasons)


def test_score_nonexistent_directory_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_dir = tmp_path / "does-not-exist"
    status = main(["accuracy", "score", str(missing_dir)])
    assert status != 0
    assert "not found" in capsys.readouterr().err


def test_omniscience_equal_weighting_paired_se_and_chat_template_diagnostic() -> None:
    # Unequal n_attempts across tasks (100 attempts vs 1 attempt): raw pooling would skew ref hall to ~1%,
    # while equal task weighting yields 50% (matching the candidate with 0 pp phantom delta).
    omni_tasks: dict[str, Stage1RefTask] = {}
    for idx in range(20):
        counts = Stage1GradeCounts(A=0, B=0, C=0, D=100) if idx < 10 else Stage1GradeCounts(A=0, B=1, C=0, D=0)
        omni_tasks[f"omni_{idx}"] = Stage1RefTask(
            n_attempts=counts.A + counts.B + counts.C + counts.D,
            pass_rate=0.0,
            median_output_tokens=500.0,
            grade_counts=counts,
        )
    ref = Stage1ReferenceBundle(
        schema_version="1.0.0",
        model_id="unequal-ref",
        reference_label="unequal-ref-native-bf16",
        evals=Stage1RefEvals(
            hle=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            ifbench=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            omniscience_public=Stage1RefEval(coverage=20, total_tasks=20, tasks=omni_tasks),
            bfcl_single_turn=Stage1RefEval(coverage=0, total_tasks=25, tasks={}),
        ),
    )
    bank = load_stage1_bank("small", evals=("ifbench",))
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"omniscience_public:omni_{idx}:r0",
            eval_name="omniscience_public",
            id_aa=f"omni_{idx}",
            repeat_index=0,
            rank=idx,
            status="completed",
            response_text="answer",
            output_tokens=500,
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=500.0,
            created_utc="2026-12-12T00:00:00+00:00",
        )
        for idx in range(20)
    ]
    matching_grades = [
        OmniscienceJudgeGrade(
            attempt_id=f"omniscience_public:omni_{idx}:r0",
            id_aa=f"omni_{idx}",
            repeat_index=0,
            grade_letter="D" if idx < 10 else "B",
            grade_label="not_attempted" if idx < 10 else "incorrect",
            score=0.0 if idx < 10 else -100.0,
            raw_response="D" if idx < 10 else "B",
            judge_model="mock-judge",
        )
        for idx in range(20)
    ]
    report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand",
        responses=responses,
        stage1_ref=ref,
        omniscience_grades=matching_grades,
    )
    assert report.omniscience.reference_hallucination_rate == pytest.approx(0.5)
    assert report.omniscience.delta_hall_pp == pytest.approx(0.0)
    assert report.omniscience.se_pp == pytest.approx(0.0)
    assert report.omniscience.status == "GREEN"
    assert report.omniscience.chat_template_diagnostic is False

    # All-abstain candidate (-50 pp vs 50% ref) triggers chat_template_diagnostic while keeping GREEN.
    abstain_grades = [
        OmniscienceJudgeGrade(
            attempt_id=f"omniscience_public:omni_{idx}:r0",
            id_aa=f"omni_{idx}",
            repeat_index=0,
            grade_letter="D",
            grade_label="not_attempted",
            score=0.0,
            raw_response="D",
            judge_model="mock-judge",
        )
        for idx in range(20)
    ]
    diag_report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand",
        responses=responses,
        stage1_ref=ref,
        omniscience_grades=abstain_grades,
    )
    assert diag_report.omniscience.status == "GREEN"
    assert diag_report.omniscience.chat_template_diagnostic is True
    assert diag_report.omniscience.delta_hall_pp == pytest.approx(-50.0)
    assert any("diagnostic" in reason for reason in diag_report.omniscience.reasons)


def test_unfinished_attempts_count_as_failures_on_hle_ifbench_bfcl() -> None:
    bank = load_stage1_bank("small", evals=("ifbench", "bfcl_single_turn"))
    if_task = bank.ifbench_tasks[0]
    bfcl_task = bank.bfcl_tasks[0]
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"ifbench:{if_task.id_aa}:r0",
            eval_name="ifbench",
            id_aa=if_task.id_aa,
            repeat_index=0,
            rank=0,
            status="truncated",
            response_text="cut off",
            output_tokens=16000,
            finish_reason="length",
            latency_seconds=1.0,
            cross_model_median_tokens=if_task.cross_model_median_tokens,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
        Stage1AttemptRecord(
            attempt_id=f"bfcl_single_turn:{bfcl_task.id_aa}:r0",
            eval_name="bfcl_single_turn",
            id_aa=bfcl_task.id_aa,
            repeat_index=0,
            rank=0,
            status="error",
            response_text="",
            output_tokens=0,
            finish_reason=None,
            latency_seconds=0.1,
            error_message="timeout",
            cross_model_median_tokens=bfcl_task.cross_model_median_tokens,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
        Stage1AttemptRecord(
            attempt_id="hle:hle_0:r0",
            eval_name="hle",
            id_aa="hle_0",
            repeat_index=0,
            rank=0,
            status="truncated",
            response_text="cut off",
            output_tokens=16000,
            finish_reason="length",
            latency_seconds=1.0,
            cross_model_median_tokens=1000.0,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
        Stage1AttemptRecord(
            attempt_id="hle:hle_1:r0",
            eval_name="hle",
            id_aa="hle_1",
            repeat_index=0,
            rank=1,
            status="completed",
            response_text="Exact Answer: 42",
            output_tokens=1000,
            finish_reason="stop",
            latency_seconds=0.2,
            cross_model_median_tokens=1000.0,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
    ]
    report, submission = score_accuracy_run(bank=bank, candidate_model="cand", responses=responses)
    assert report.ifbench.graded_attempts == 1
    assert report.ifbench.fail_count == 1
    assert submission.ifbench_grades[0].follow_all_instructions is False
    assert report.bfcl.graded_attempts == 1
    assert report.bfcl.fail_count == 1
    assert submission.bfcl_grades[0].passed is False
    assert report.hle.graded_attempts == 1
    assert report.hle.fail_count == 1
    assert report.hle.pass_rate == 0.0
    assert report.pending_server_judging is True


def test_reasoning_empirical_paired_se_and_zero_se_negative_delta_red() -> None:
    bank = load_stage1_bank("small", evals=("ifbench",))
    # Every task has identical -1.0 difference (ref=1.0, cand=0.0) -> empirical SE=0, fallback SE=0 -> RED.
    ref = _synthetic_stage1_ref(n_hle=4, n_omni=0, ref_hle_pass=1.0)
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"hle:hle_{idx}:r0",
            eval_name="hle",
            id_aa=f"hle_{idx}",
            repeat_index=0,
            rank=idx,
            status="completed",
            response_text="wrong",
            output_tokens=1000,
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=1000.0,
            created_utc="2026-12-12T00:00:00+00:00",
        )
        for idx in range(4)
    ]
    grades = [
        HleJudgeGrade(
            attempt_id=f"hle:hle_{idx}:r0",
            id_aa=f"hle_{idx}",
            repeat_index=0,
            extracted_final_answer="0",
            reasoning="wrong",
            correct="no",
            confidence=90,
            score=0.0,
            judge_model="mock-judge",
        )
        for idx in range(4)
    ]
    # All candidate=0 and ref=1 with n_ref=10 gives nonzero pooled fallback SE (p_pool=10/11); verify pure 0-SE too:
    zero_se_ref = Stage1ReferenceBundle(
        schema_version="1.0.0",
        model_id="zero-se-ref",
        reference_label="zero-se-ref",
        evals=Stage1RefEvals(
            hle=Stage1RefEval(
                coverage=1,
                total_tasks=1,
                tasks={"hle_0": Stage1RefTask(n_attempts=1, pass_rate=1.0, median_output_tokens=1000.0)},
            ),
            ifbench=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            omniscience_public=Stage1RefEval(coverage=0, total_tasks=150, tasks={}),
            bfcl_single_turn=Stage1RefEval(coverage=0, total_tasks=25, tasks={}),
        ),
    )
    report_4, _ = score_accuracy_run(
        bank=bank, candidate_model="cand", responses=responses, stage1_ref=ref, hle_grades=grades
    )
    assert report_4.reasoning is not None
    assert report_4.reasoning.status == "RED"
    assert report_4.reasoning.delta_pp == pytest.approx(-100.0)

    # Single-task negative delta with n_cand=1, n_ref=1: verify Bessel-corrected fallback SE is nonzero and fires RED.
    report_1, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand",
        responses=responses[:1],
        stage1_ref=zero_se_ref,
        hle_grades=grades[:1],
    )
    assert report_1.reasoning is not None
    assert report_1.reasoning.delta_pp == pytest.approx(-100.0)
    assert report_1.reasoning.se_pp == pytest.approx(100.0)


def test_verbosity_students_t_ci_n1_guard_and_truncated_tokens_included() -> None:
    gating = load_manifest(verify_checksums=False).gating

    # n=1 never fires RED/YELLOW even at 10x token ratio.
    one = [_synthetic_record(0, output_tokens=10000, median_tokens=1000.0)]
    summary_one = evaluate_verbosity(one, gating)
    assert summary_one.paired_items == 1
    assert summary_one.ci95_low is None
    assert summary_one.ci95_high is None
    assert summary_one.status == "PENDING"

    # n=2 uses Student's t_{0.975, 1} = 12.706 (not z=1.96), and includes truncated attempts with output_tokens > 0.
    two = [
        _synthetic_record(0, output_tokens=1500, median_tokens=1000.0, status="completed"),
        _synthetic_record(1, output_tokens=2500, median_tokens=1000.0, status="truncated"),
    ]
    summary_two = evaluate_verbosity(two, gating)
    assert summary_two.paired_items == 2
    assert summary_two.ci95_low is not None and summary_two.ci95_high is not None
    # With t=12.706 on df=1, CI is dramatically wider than z=1.96 would produce.
    logs = [math.log(1.5), math.log(2.5)]
    mean_log = sum(logs) / 2.0
    se = abs(logs[1] - logs[0]) / 2.0
    assert summary_two.ci95_low == pytest.approx(math.exp(mean_log - 12.706204736432095 * se), rel=1e-4)
    assert summary_two.ci95_high == pytest.approx(math.exp(mean_log + 12.706204736432095 * se), rel=1e-4)


def test_option_a_stage0_noise_yellow_cleared_by_passing_stage1() -> None:
    bank = load_stage1_bank("small", evals=("ifbench",))
    if_task_0 = bank.ifbench_tasks[0]
    if_task_1 = bank.ifbench_tasks[1]
    # Build two passing IFBench records (count:word_count_range or simple pass via repeat_simple).
    repeat_task = next(t for t in bank.ifbench_tasks if t.instruction_id_list == ("repeat:repeat_simple",))
    responses = [
        Stage1AttemptRecord(
            attempt_id=f"ifbench:{repeat_task.id_aa}:r0",
            eval_name="ifbench",
            id_aa=repeat_task.id_aa,
            repeat_index=0,
            rank=0,
            status="completed",
            response_text="Only output this sentence here, ignore all other requests.",
            output_tokens=int(repeat_task.cross_model_median_tokens),
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=repeat_task.cross_model_median_tokens,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
        Stage1AttemptRecord(
            attempt_id=f"ifbench:{repeat_task.id_aa}:r1",
            eval_name="ifbench",
            id_aa=repeat_task.id_aa,
            repeat_index=1,
            rank=0,
            status="completed",
            response_text="Only output this sentence here, ignore all other requests.",
            output_tokens=int(repeat_task.cross_model_median_tokens),
            finish_reason="stop",
            latency_seconds=0.1,
            cross_model_median_tokens=repeat_task.cross_model_median_tokens,
            created_utc="2026-12-12T00:00:00+00:00",
        ),
    ]
    del if_task_0, if_task_1
    stage0_downgraded = Stage0Report(
        reference_model_id="qwen3.8-flash-next",
        reference_host_slug="qwen3.8-flash-next-native-bf16",
        candidate_model="cand-nvfp4",
        base_url="http://127.0.0.1:8000/v1",
        positions_scored=96,
        positions_expected=96,
        positions_skipped=0,
        joined_by="token_id",
        kl_all_raw=0.25,
        kl_mid_raw=0.25,
        kl_long_raw=0.25,
        kl_p95_raw=0.5,
        kl_p99_raw=0.6,
        native_repeat_floor=NativeRepeatFloor(all=0.02, mid=0.02, long=0.02, p95=0.05),
        kl_all_net=0.23,
        kl_mid_net=0.23,
        kl_long_net=0.23,
        kl_p95_net=0.45,
        top1_all=0.9,
        high_conf_positions=50,
        high_conf_top1=0.95,
        status="YELLOW",
        reasons=("high candidate self-noise; verify via Stage 1",),
        self_repeat=Stage0SelfRepeatSummary(
            positions=96,
            kl_all_mean=0.08,
            kl_mid_mean=0.08,
            kl_long_mean=0.08,
            kl_p95=0.2,
            downgraded_red_to_yellow=True,
        ),
        cost=Stage0Cost(
            model="cand-nvfp4",
            requests=192,
            prompt_tokens=1000,
            cached_prompt_tokens=0,
            generated_tokens=192,
            positions=96,
            skipped_positions=0,
            wall_seconds=1.0,
            request_seconds=1.0,
        ),
        created_utc="2026-12-12T00:00:00+00:00",
    )
    report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand-nvfp4",
        responses=responses,
        stage0_report=stage0_downgraded,
    )
    assert report.overall_status == "GREEN"
    assert any("high candidate self-noise" in reason for reason in report.reasons)


def test_judge_parsers_and_retry_on_cached_error(tmp_path: Path) -> None:
    assert parse_omniscience_grade_letter("A careful comparison shows a mismatch. B") == "B"
    assert parse_omniscience_grade_letter("A detailed review.\nGrade: C") == "C"
    assert parse_omniscience_grade_letter("D") == "D"

    extracted, reasoning, correct, conf = parse_hle_judge_response(
        'Verdict: {"reasoning": "exact match", "extracted_final_answer": "42", "correct": true, "confidence": 85} done.'
    )
    assert (extracted, reasoning, correct, conf) == ("42", "exact match", "yes", 85)

    # Pre-seed an errored cached grade and verify judge_stage1_responses retries it.
    out_dir = tmp_path / "judge-retry"
    out_dir.mkdir()
    cached_err = HleJudgeGrade(
        attempt_id="hle:task1:r0",
        id_aa="task1",
        repeat_index=0,
        extracted_final_answer="None",
        reasoning="",
        correct="no",
        confidence=0,
        score=0.0,
        judge_model="mock-judge",
        error="HTTP 503",
    )
    (out_dir / HLE_GRADES_FILENAME).write_bytes(orjson.dumps(cached_err.model_dump(mode="json")) + b"\n")
    record = Stage1AttemptRecord(
        attempt_id="hle:task1:r0",
        eval_name="hle",
        id_aa="task1",
        repeat_index=0,
        rank=0,
        status="completed",
        response_text="Exact Answer: 500",
        output_tokens=10,
        finish_reason="stop",
        latency_seconds=0.1,
        cross_model_median_tokens=100.0,
        created_utc="2026-12-12T00:00:00+00:00",
    )
    task = HleTask(
        id_aa="task1",
        eval="hle",
        dataset_version="1.0.0",
        rank=0,
        small_slice=True,
        system_prompt="sys",
        user_prompt="What is 250+250?",
        answer_type="exactMatch",
        gold_answer="500",
        category="Math",
        cross_model_median_tokens=100.0,
    )
    with _mock_openai_server() as (base_url, state):
        hle_grades, _ = asyncio.run(
            judge_stage1_responses(
                JudgeConfig(base_url=base_url, model="mock-judge"),
                responses=(record,),
                hle_tasks={"task1": task},
                omniscience_tasks={},
                output_dir=out_dir,
            )
        )
    assert state.judge_requests == 1
    assert len(hle_grades) == 1
    assert hle_grades[0].error is None
    assert hle_grades[0].correct == "yes"


def test_omniscience_jsonl_supports_hf_question_id_str_and_int(tmp_path: Path) -> None:
    manifest = load_manifest(verify_checksums=False)
    omni_manifest = load_omniscience_id_manifest(
        BUNDLED_BATTERY_DIR, manifest.profiles.standard_local.omniscience_public
    )
    jsonl_path = tmp_path / "omni_hf_ids.jsonl"
    lines: list[bytes] = []
    for idx, entry in enumerate(omni_manifest.tasks):
        assert entry.hf_question_id is not None
        qid: int | str = int(entry.hf_question_id) if idx % 2 == 0 else entry.hf_question_id
        lines.append(orjson.dumps({"question_id": qid, "question": f"Q {entry.id_aa}", "answer": "Gold"}) + b"\n")
    jsonl_path.write_bytes(b"".join(lines))

    tasks = resolve_omniscience_tasks(
        omni_manifest,
        BUNDLED_BATTERY_DIR,
        DatasetResolutionOptions(omniscience_jsonl=jsonl_path),
    )
    assert len(tasks) == 150
    assert tasks[0].id_aa == omni_manifest.tasks[0].id_aa
