"""End-to-end tests for Stage 0 KL probing, Option A self-repeat downgrade, and bundle refs."""

from __future__ import annotations

import gzip
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal

import orjson
import pytest

from agentperf_local.accuracy.bundle import (
    BUNDLED_BATTERY_DIR,
    load_manifest,
    load_stage0_reference,
    load_stage1_reference,
)
from agentperf_local.accuracy.models import Stage0Report, TokenDistribution
from agentperf_local.accuracy.stage0 import (
    STAGE0_POSITIONS_FILENAME,
    STAGE0_REPORT_FILENAME,
    Stage0ProbeConfig,
    _parse_step_distribution,
    evaluate_stage0_gate,
    run_stage0_probe,
    truncated_kl,
)
from agentperf_local.cli import main
from agentperf_local.common.models import read_record

type WireFormat = Literal["vllm", "llamacpp"]
type ServerMode = Literal["exact", "degraded_stable", "degraded_noisy"]


@dataclass(slots=True)
class _MockStage0State:
    by_prompt_len: dict[int, tuple[int, TokenDistribution]]
    wire_format: WireFormat
    mode: ServerMode
    fail_after_n: int | None = None
    call_counts: dict[int, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    requests_seen: int = 0


def _build_lookup(reference_model: str, max_docs: int) -> dict[int, tuple[int, TokenDistribution]]:
    bundle = load_stage0_reference(reference_model)
    prefixes = bundle.prefixes[:max_docs]
    dist_map = {(dist.doc, dist.index): dist for dist in bundle.reference_distributions}
    by_len: dict[int, tuple[int, TokenDistribution]] = {}
    for prefix in prefixes:
        for char_offset, token_index in prefix.cuts:
            by_len[char_offset] = (token_index, dist_map[(prefix.id, token_index)])
    return by_len


def _make_response_logprobs(
    dist: TokenDistribution,
    *,
    wire_format: WireFormat,
    mode: ServerMode,
    call_index: int,
) -> dict[str, object]:
    assert dist.ids is not None
    ids = list(dist.ids)
    lps = list(dist.lps)

    if mode == "degraded_stable":
        # Rotate token ids so the candidate consistently disagrees with the reference.
        ids = ids[3:] + ids[:3]
    elif mode == "degraded_noisy":
        # Shift differently on pass 1 vs pass 2 so candidate self-repeat KL exceeds 0.05 nats.
        shift = 3 if call_index == 0 else 7
        ids = ids[shift:] + ids[:shift]

    if wire_format == "llamacpp":
        entries = [
            {"id": token_id, "token": f"t{token_id}", "logprob": lp} for token_id, lp in zip(ids, lps, strict=True)
        ]
        return {"content": [{"id": ids[0], "token": f"t{ids[0]}", "logprob": lps[0], "top_logprobs": entries}]}

    top_map = {f"token_id:{token_id}": lp for token_id, lp in zip(ids, lps, strict=True)}
    return {"top_logprobs": [top_map]}


@contextmanager
def _mock_stage0_server(
    reference_model: str,
    *,
    max_docs: int,
    wire_format: WireFormat,
    mode: ServerMode,
    fail_after_n: int | None = None,
) -> Iterator[tuple[str, _MockStage0State]]:
    state = _MockStage0State(
        by_prompt_len=_build_lookup(reference_model, max_docs),
        wire_format=wire_format,
        mode=mode,
        fail_after_n=fail_after_n,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            prompt = body.get("prompt", "")
            char_len = len(prompt)
            with state.lock:
                state.requests_seen += 1
                req_num = state.requests_seen
                call_idx = state.call_counts.get(char_len, 0)
                state.call_counts[char_len] = call_idx + 1
            if state.fail_after_n is not None and req_num > state.fail_after_n:
                encoded = orjson.dumps({"error": "context length exceeded"})
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            token_index, dist = state.by_prompt_len[char_len]
            logprobs = _make_response_logprobs(
                dist,
                wire_format=state.wire_format,
                mode=state.mode,
                call_index=call_idx,
            )
            payload = {
                "id": "cmpl-test",
                "choices": [{"index": 0, "text": "x", "logprobs": logprobs, "finish_reason": "length"}],
                "usage": {"prompt_tokens": token_index, "completion_tokens": 1},
            }
            encoded = orjson.dumps(payload)
            self.send_response(200)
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


def test_list_refs_verifies_bundled_manifest_and_checksums(capsys: pytest.CaptureFixture[str]) -> None:
    manifest = load_manifest(verify_checksums=True)
    assert manifest.public_only is True
    assert len(manifest.stage0_references) == 4
    assert len(manifest.stage1_references) == 4
    assert not (BUNDLED_BATTERY_DIR / "hle_60.jsonl").exists()
    assert not (BUNDLED_BATTERY_DIR / "omniscience_public_150.jsonl").exists()

    status = main(["accuracy", "list-refs", "--verify"])
    assert status == 0
    output = orjson.loads(capsys.readouterr().out)
    assert output["public_only"] is True
    assert output["checksums_verified"] is True
    assert output["verified_files"] == 13
    assert output["recommended_judge"] == {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "medium",
    }
    assert output["profiles"]["standard"]["hle"]["distribution"] == "huggingface"
    assert output["profiles"]["standard"]["hle"]["source_repo"] == "cais/hle"
    assert output["profiles"]["standard"]["omniscience_public"]["distribution"] == "huggingface"
    assert output["profiles"]["standard"]["ifbench"]["distribution"] == "bundled"
    assert output["profiles"]["standard"]["bfcl_single_turn"]["distribution"] == "bundled"
    assert output["profiles"]["standard"]["terminalbench_v2_1"]["distribution"] == "harbor"
    assert output["profiles"]["standard"]["terminalbench_v2_1"]["requires_docker"] is True
    assert output["profiles"]["small"]["terminalbench_v2_1"] is None
    ref0_ids = [entry["model_id"] for entry in output["stage0_references"]]
    ref1_ids = [entry["model_id"] for entry in output["stage1_references"]]
    expected_models = {"qwen3.8-27b", "qwen4-35b-a3b", "qwen3.8-flash-next", "inkling-2-mini"}
    assert set(ref0_ids) == expected_models
    assert set(ref1_ids) == expected_models


def test_bundled_references_are_scrubbed_and_prompt_free() -> None:
    manifest = load_manifest(verify_checksums=True)
    for ref0 in manifest.stage0_references:
        expected_slug = f"{ref0.model_id}-native-bf16"
        assert ref0.reference_host_slug == expected_slug
        bundle0 = load_stage0_reference(ref0.model_id, verify_checksums=True)
        assert bundle0.reference_host_slug == expected_slug
        for prefix in bundle0.prefixes:
            assert prefix.source.startswith(expected_slug)
        with gzip.open(BUNDLED_BATTERY_DIR / ref0.file, "rb") as handle:
            raw_doc0 = orjson.loads(handle.read())
        assert raw_doc0["reference_host_slug"] == expected_slug

    forbidden_keys = {"user_prompt", "system_prompt", "question", "problem", "gold_answer", "answer"}
    for ref1 in manifest.stage1_references:
        bundle = load_stage1_reference(ref1.model_id, verify_checksums=True)
        assert bundle.model_id == ref1.model_id
        raw_doc = orjson.loads((BUNDLED_BATTERY_DIR / ref1.file).read_bytes())
        for eval_payload in raw_doc["evals"].values():
            for task_row in eval_payload["tasks"].values():
                assert forbidden_keys.isdisjoint(task_row.keys())


def test_reference_model_lookup_normalizes_hyphens_and_dots() -> None:
    ref0 = load_stage0_reference("qwen3-8-27b", verify_checksums=False)
    ref1 = load_stage1_reference("qwen3-8-27b", verify_checksums=False)
    assert ref0.model_id == "qwen3.8-27b"
    assert ref1.model_id == "qwen3.8-27b"


def test_stage0_truncated_kl_extreme_negative_logprob_and_content_null() -> None:
    kl = truncated_kl({1: -0.1, 2: -2.5}, {1: -1000.0, 2: -1000.0}, q_floor=-1000.0)
    assert kl > 0.0

    parsed = _parse_step_distribution(
        "doc-1",
        10,
        {
            "choices": [
                {
                    "logprobs": {
                        "content": None,
                        "top_logprobs": [{"token_id:42": -0.05, "token_id:99": -3.1}],
                    }
                }
            ]
        },
    )
    assert parsed is not None
    assert parsed.ids == (42, 99)
    assert parsed.lps == pytest.approx((-0.05, -3.1))


@pytest.mark.parametrize("status_code", [401, 404])
def test_stage0_fails_fast_on_401_and_404(status_code: int) -> None:
    requests_seen = 0
    lock = threading.Lock()

    class FatalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            nonlocal requests_seen
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            with lock:
                requests_seen += 1
            encoded = orjson.dumps({"error": f"status {status_code}"})
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FatalHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match=f"HTTP {status_code}"):
            run_stage0_probe(
                Stage0ProbeConfig(
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="missing-model",
                    reference_model_id="qwen3.8-27b",
                    max_docs=2,
                    concurrency=1,
                )
            )
    finally:
        server.shutdown()
        server.server_close()

    assert requests_seen == 1


@pytest.mark.parametrize(
    ("wire_format", "mode", "expected_status", "expect_self_repeat", "expect_downgrade"),
    [
        ("vllm", "exact", "GREEN", False, False),
        ("llamacpp", "exact", "GREEN", False, False),
        ("llamacpp", "degraded_stable", "RED", True, False),
        ("vllm", "degraded_noisy", "YELLOW", True, True),
    ],
)
def test_stage0_probe_modes_and_option_a_self_repeat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    wire_format: WireFormat,
    mode: ServerMode,
    expected_status: str,
    expect_self_repeat: bool,
    expect_downgrade: bool,
) -> None:
    max_docs = 2
    out_dir = tmp_path / f"{wire_format}-{mode}"
    with _mock_stage0_server("qwen3.8-27b", max_docs=max_docs, wire_format=wire_format, mode=mode) as (
        base_url,
        state,
    ):
        status = main(
            [
                "accuracy",
                "stage0",
                "--base-url",
                base_url,
                "--model",
                "local-candidate",
                "--reference-model",
                "qwen3.8-27b",
                "--output-dir",
                str(out_dir),
                "--max-docs",
                str(max_docs),
                "--concurrency",
                "2",
            ]
        )

    assert status == 0
    payload = orjson.loads(capsys.readouterr().out)
    report = read_record(Stage0Report, (out_dir / STAGE0_REPORT_FILENAME).read_bytes(), "stage0_report.json")
    assert payload["report"]["status"] == expected_status
    assert report.status == expected_status
    assert report.positions_scored == max_docs * 8
    assert report.positions_skipped == 0
    assert report.joined_by == "token_id"
    assert (out_dir / STAGE0_POSITIONS_FILENAME).is_file()

    if mode == "exact":
        assert report.kl_all_net == pytest.approx(0.0, abs=1e-6)
        assert report.top1_all == pytest.approx(1.0)
        assert state.requests_seen == max_docs * 8
    if expect_self_repeat:
        assert report.self_repeat is not None
        assert state.requests_seen == max_docs * 8 * 2
        assert report.self_repeat.downgraded_red_to_yellow is expect_downgrade
    if expect_downgrade:
        assert any("high candidate self-noise; verify via Stage 1" in reason for reason in report.reasons)
        assert report.self_repeat is not None
        assert report.self_repeat.kl_all_mean >= 0.05


def test_stage0_subtracts_nonzero_native_repeat_floor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "floor-check"
    with _mock_stage0_server("qwen3.8-flash-next", max_docs=1, wire_format="vllm", mode="exact") as (base_url, _):
        status = main(
            [
                "accuracy",
                "stage0",
                "--base-url",
                base_url,
                "--model",
                "local-flash-next",
                "--reference-model",
                "qwen3.8-flash-next",
                "--output-dir",
                str(out_dir),
                "--max-docs",
                "1",
            ]
        )

    assert status == 0
    capsys.readouterr()
    report = read_record(Stage0Report, (out_dir / STAGE0_REPORT_FILENAME).read_bytes(), "stage0_report.json")
    assert report.native_repeat_floor.all > 0.02
    assert report.kl_all_net == 0.0
    assert report.status == "GREEN"


def test_stage0_insufficient_coverage_fails_red_and_skips_option_a_downgrade(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "low-coverage"
    with _mock_stage0_server(
        "qwen3.8-27b",
        max_docs=2,
        wire_format="vllm",
        mode="exact",
        fail_after_n=1,
    ) as (base_url, state):
        status = main(
            [
                "accuracy",
                "stage0",
                "--base-url",
                base_url,
                "--model",
                "broken-server",
                "--reference-model",
                "qwen3.8-27b",
                "--output-dir",
                str(out_dir),
                "--max-docs",
                "2",
                "--concurrency",
                "1",
            ]
        )

    assert status == 0
    capsys.readouterr()
    report = read_record(Stage0Report, (out_dir / STAGE0_REPORT_FILENAME).read_bytes(), "stage0_report.json")
    assert report.positions_scored == 1
    assert report.positions_expected == 16
    assert report.positions_skipped == 15
    assert report.status == "RED"
    assert any("insufficient coverage" in reason for reason in report.reasons)
    # Coverage failure should not trigger Option A self-repeat pass.
    assert report.self_repeat is None
    assert state.requests_seen == 16


def test_stage0_gate_coverage_thresholds_and_missing_workload_bucket() -> None:
    gating = load_manifest(verify_checksums=False).gating

    status_1_of_96, reasons_1 = evaluate_stage0_gate(
        kl_all_net=0.0,
        kl_mid_net=0.0,
        kl_long_net=None,
        kl_p95_net=0.0,
        high_conf_top1=1.0,
        gating=gating,
        positions_scored=1,
        positions_expected=96,
        positions_skipped=95,
        expected_workloads=("coding_mid", "coding_long"),
        observed_workloads=("coding_mid",),
    )
    assert status_1_of_96 == "RED"
    assert any("insufficient coverage" in r for r in reasons_1)
    assert any("coding_long" in r for r in reasons_1)

    status_yellow, reasons_yellow = evaluate_stage0_gate(
        kl_all_net=0.0,
        kl_mid_net=0.0,
        kl_long_net=0.0,
        kl_p95_net=0.0,
        high_conf_top1=1.0,
        gating=gating,
        positions_scored=93,
        positions_expected=96,
        positions_skipped=3,
        expected_workloads=("coding_mid", "coding_long"),
        observed_workloads=("coding_mid", "coding_long"),
    )
    assert status_yellow == "YELLOW"
    assert any("incomplete coverage" in r for r in reasons_yellow)
