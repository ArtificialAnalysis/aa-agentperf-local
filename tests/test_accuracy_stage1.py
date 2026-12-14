"""End-to-end tests for runtime HF fetching, Stage 1 generation, resume, local judging, and per-model scoring."""

from __future__ import annotations

import csv
import io
import json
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
from agentperf_local.accuracy.models import (
    AccuracyReport,
    AccuracySubmissionBundle,
    HleJudgeGrade,
    OmniscienceGradeLabel,
    OmniscienceGradeLetter,
    OmniscienceJudgeGrade,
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
    fail_after_n_chats: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@contextmanager
def _mock_openai_server(
    *,
    reference_model: str = "qwen3.8-27b",
    max_docs: int = 1,
    fail_after_n_chats: int | None = None,
) -> Iterator[tuple[str, _MockOpenAIState]]:
    bundle = load_stage0_reference(reference_model)
    prefixes = bundle.prefixes[:max_docs]
    dist_map = {(dist.doc, dist.index): dist for dist in bundle.reference_distributions}
    by_len = {
        char_offset: (token_index, dist_map[(prefix.id, token_index)])
        for prefix in prefixes
        for char_offset, token_index in prefix.cuts
    }
    state = _MockOpenAIState(fail_after_n_chats=fail_after_n_chats)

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
                    with state.lock:
                        state.judge_requests += 1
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
                    with state.lock:
                        state.judge_requests += 1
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
    capsys: pytest.CaptureFixture[str],
) -> None:
    hle_path = _write_local_hle_jsonl(tmp_path / "hle.jsonl")
    omni_path = _write_local_omniscience_jsonl(tmp_path / "omni.jsonl")
    out_dir = tmp_path / "full-run"

    with _mock_openai_server(reference_model="qwen3.8-27b", max_docs=1) as (base_url, state):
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
        assert report.pending_server_judging is True
        assert report.hle.status == "PENDING"
        assert report.omniscience.status == "PENDING"
        assert report.ifbench.graded_attempts == 2
        assert report.bfcl.graded_attempts == 2
        assert submission.public_only is True
        assert len(submission.responses) == 8
        assert {r.eval_name for r in submission.responses} == {
            "ifbench",
            "bfcl_single_turn",
            "hle",
            "omniscience_public",
        }
        assert any(r.reasoning_text == "Checked prompt carefully." for r in submission.responses)

        # Re-score the same directory with the local LLM judge enabled.
        score_status = main(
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
                "--judge-api-key",
                "judge-secret-key",
            ]
        )
        assert score_status == 0
        capsys.readouterr()

    judged_report = read_record(
        AccuracyReport,
        (out_dir / ACCURACY_REPORT_FILENAME).read_bytes(),
        "accuracy_report.json",
    )
    judged_submission = read_record(
        AccuracySubmissionBundle,
        (out_dir / ACCURACY_SUBMISSION_FILENAME).read_bytes(),
        "accuracy_submission.json",
    )
    assert state.judge_requests == 4
    assert all(header == "Bearer judge-secret-key" for header in state.auth_headers)
    assert judged_report.pending_server_judging is False
    assert judged_report.judge_model == "mock-judge"
    assert judged_report.reference_model == "qwen3.8-27b"
    assert judged_report.reasoning is not None
    assert judged_report.reasoning.matched_items == 4
    assert judged_report.hle.graded_attempts == 2
    assert judged_report.hle.pass_rate == pytest.approx(1.0)
    assert judged_report.omniscience.graded_attempts == 2
    assert judged_report.omniscience.accuracy == pytest.approx(1.0)
    assert judged_report.omniscience.hallucination_rate == pytest.approx(0.0)
    assert judged_report.omniscience.omniscience_index == pytest.approx(100.0)
    assert len(judged_submission.hle_grades) == 2
    assert len(judged_submission.omniscience_grades) == 2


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


def test_verbosity_prefers_native_reference_baseline_and_reports_mixed() -> None:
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

    # Partial reference (qwen4-35b-a3b covers 24/60 IFBench tasks) produces "mixed" when unmatched items are present.
    bank = load_stage1_bank("standard", evals=("ifbench",))
    all_ifbench_records = [
        _synthetic_record(idx, id_aa=task.id_aa, output_tokens=500, median_tokens=500.0)
        for idx, task in enumerate(bank.ifbench_tasks)
    ]
    mixed_summary = evaluate_verbosity(all_ifbench_records, gating, stage1_ref=ref_partial)
    assert mixed_summary.baseline_source == "mixed"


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
        (42, "YELLOW"),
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
