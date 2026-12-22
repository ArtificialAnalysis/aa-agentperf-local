"""Cover the served-context and ignore_eos probes and the policy they bind a run to."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

import pytest

from agentperf_local.cli import main
from agentperf_local.deployment.endpoint_probes import (
    IGNORE_EOS_PROBE_OUTPUT_TOKENS,
    OLLAMA_RECORDED_POLICY_WARNING,
    TOOL_CHOICE_PROBE_TOOL,
    IgnoreEosSupport,
    IgnoreEosToolConflict,
    is_ollama_endpoint,
    probe_ignore_eos,
    probe_served_context_tokens,
    probe_tools_with_ignore_eos,
)
from agentperf_local.provenance.context import ContextObservationReason
from agentperf_local.workload.schema import ToolDefinition
from tests.localhost_sse import HTTP_BAD_REQUEST, HTTP_OK, SSE_OK_RESPONSE, LocalSseServer
from tests.replay_workload import write_replay_workload

MODEL = "served-model"
# One byte per read arrives well inside any per-read timeout, so only an overall deadline ends it.
OLLAMA_TRICKLE_BYTE_SECONDS = 0.05
OLLAMA_TEST_DEADLINE_SECONDS = 0.5
# The detection may overrun its deadline by connection teardown, never by the whole trickle.
OLLAMA_TEST_ELAPSED_LIMIT_SECONDS = 1.0

# A stream that already fills the probe's budget on its own, as a long-winded model does.
SSE_FILLED_BUDGET_RESPONSE = (
    b'data: {"choices":[{"delta":{"content":"o"},"finish_reason":null}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"k"},"finish_reason":"length"}]}\n\n'
    + b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":%d,"total_tokens":%d}}\n\n'
    % (IGNORE_EOS_PROBE_OUTPUT_TOKENS, IGNORE_EOS_PROBE_OUTPUT_TOKENS + 3)
    + b"data: [DONE]\n\n"
)
# A stream that stops without reporting usage, so only the finish reason speaks.
SSE_NO_USAGE_RESPONSE = (
    b'data: {"choices":[{"delta":{"content":"o"},"finish_reason":null}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"k"},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.mark.parametrize(
    ("chunks", "honours_ignore_eos", "rejected_field", "status", "expected_support", "expected_requests"),
    (
        pytest.param(SSE_OK_RESPONSE, True, None, 200, IgnoreEosSupport.HONOURED, 2, id="honoring"),
        pytest.param(SSE_NO_USAGE_RESPONSE, True, None, 200, IgnoreEosSupport.HONOURED, 2, id="honoring-no-usage"),
        pytest.param(SSE_OK_RESPONSE, False, None, 200, IgnoreEosSupport.IGNORED, 1, id="dropping"),
        pytest.param(SSE_OK_RESPONSE, True, "ignore_eos", 200, IgnoreEosSupport.IGNORED, 2, id="strict-ignore-eos"),
        pytest.param(SSE_OK_RESPONSE, True, "min_tokens", 200, IgnoreEosSupport.IGNORED, 2, id="strict-min-tokens"),
        pytest.param(SSE_FILLED_BUDGET_RESPONSE, False, None, 200, IgnoreEosSupport.UNDETERMINED, 2, id="long-winded"),
        pytest.param(SSE_OK_RESPONSE, True, None, 500, IgnoreEosSupport.UNDETERMINED, 2, id="unusable"),
    ),
)
async def test_probe_reads_ignore_eos_support_and_binds_the_policy(
    chunks: bytes,
    honours_ignore_eos: bool,
    rejected_field: Literal["ignore_eos", "min_tokens"] | None,
    status: int,
    expected_support: IgnoreEosSupport,
    expected_requests: int,
) -> None:
    """A dropped or rejected exact-length request is the only outcome that gives up the exact policy."""
    async with LocalSseServer(
        (chunks,), honours_ignore_eos=honours_ignore_eos, rejected_field=rejected_field, status=status
    ) as stub:
        result = await probe_ignore_eos(stub.base_url, MODEL, "python")

    assert result.support is expected_support
    assert result.output_token_policy == ("recorded" if expected_support is IgnoreEosSupport.IGNORED else "exact")
    # The control request is sent only when the first answer did not settle it, and every
    # probe request streams, as the replay's turns do.
    assert [request.asks_ignore_eos for request in stub.requests] == [True, False][:expected_requests]
    assert [
        request.body_json.get("min_tokens") if request.body_json is not None else None for request in stub.requests
    ] == [
        IGNORE_EOS_PROBE_OUTPUT_TOKENS,
        None,
    ][:expected_requests]
    assert all(request.body_json is not None and request.body_json.get("stream") is True for request in stub.requests)


FULL = IGNORE_EOS_PROBE_OUTPUT_TOKENS


@pytest.mark.parametrize(
    ("rejects_with_tools", "rejected_field", "none_breaks", "busy_first", "status", "choice", "error", "budgets"),
    (
        pytest.param(False, None, None, False, HTTP_OK, None, None, [1], id="no-conflict"),
        pytest.param(True, None, None, False, HTTP_OK, "none", None, [1, 1, 1, FULL], id="none-rescues"),
        pytest.param(
            True, None, "prompt", False, HTTP_OK, None, "changes the prompt", [1, 1, 1, FULL], id="changes-prompt"
        ),
        pytest.param(
            True, None, "length", False, HTTP_OK, None, "stops at 2 of 512", [1, 1, 1, FULL], id="stops-short"
        ),
        pytest.param(
            False, "min_tokens", None, False, HTTP_OK, None, "is refused too", [1, 1, 1, FULL], id="rejects-min-tokens"
        ),
        # A refusal that does not repeat, or that the request without ignore_eos shares, is not the conflict.
        pytest.param(False, None, None, True, HTTP_OK, None, None, [1, 1, 1], id="busy-first-request"),
        pytest.param(False, None, None, False, HTTP_BAD_REQUEST, None, None, [1, 1], id="refuses-every-tool-request"),
    ),
)
async def test_tool_choice_none_is_used_only_when_it_alone_serves_an_exact_tool_turn(
    rejects_with_tools: bool,
    rejected_field: Literal["ignore_eos", "min_tokens"] | None,
    none_breaks: Literal["prompt", "length"] | None,
    busy_first: bool,
    status: int,
    choice: str | None,
    error: str | None,
    budgets: list[int],
) -> None:
    """Replace default tool_choice with none only when exact-policy fields trigger a refusal that none rescues.

    A refusal that tool_choice none cannot rescue raises before the run, since every turn with tools would fail.
    """
    async with LocalSseServer(
        (SSE_OK_RESPONSE,),
        status=status,
        rejected_field=rejected_field,
        rejects_ignore_eos_with_tools=rejects_with_tools,
        tool_choice_none_breaks=none_breaks,
        unavailable_first_request=busy_first,
    ) as stub:
        if error is None:
            assert await probe_tools_with_ignore_eos(stub.base_url, MODEL, "python") == choice
        else:
            with pytest.raises(IgnoreEosToolConflict, match=f"tool_choice none {error}"):
                await probe_tools_with_ignore_eos(stub.base_url, MODEL, "python")

    # The checks take one token each; only tool_choice none runs the whole budget.
    assert [request.body_json and request.body_json.get("max_tokens") for request in stub.requests] == budgets
    assert all(
        request.body_json is not None
        and request.body_json.get("min_tokens")
        == (request.body_json.get("max_tokens") if request.asks_ignore_eos else None)
        for request in stub.requests
    )
    assert all(request.body_json is not None and request.body_json.get("tools") for request in stub.requests)


@pytest.mark.parametrize(
    ("served_context_tokens", "asked_model", "expected_tokens", "expected_reason"),
    (
        pytest.param(131_072, MODEL, 131_072, ContextObservationReason.REPORTED, id="reported"),
        pytest.param(131_072, "unknown-model", None, ContextObservationReason.MODEL_NOT_LISTED, id="unlisted"),
        pytest.param(None, MODEL, None, ContextObservationReason.CONTEXT_NOT_REPORTED, id="silent"),
        # A non-positive n_ctx is recorded as unobserved, never crashed on.
        pytest.param(0, MODEL, None, ContextObservationReason.NON_POSITIVE_CONTEXT, id="non-positive"),
    ),
)
async def test_context_probe_reports_the_served_length_or_why_it_holds_none(
    served_context_tokens: int | None,
    asked_model: str,
    expected_tokens: int | None,
    expected_reason: ContextObservationReason,
) -> None:
    async with LocalSseServer(
        (SSE_OK_RESPONSE,), models=(MODEL,), served_context_tokens=served_context_tokens
    ) as server:
        # The probe is a blocking GET; the server answers on this event loop.
        result = await asyncio.to_thread(probe_served_context_tokens, server.base_url, asked_model)

    assert result.observed_tokens == expected_tokens
    assert result.reason is expected_reason


@pytest.mark.parametrize(
    ("owned_by", "expected_framework"),
    (
        pytest.param("splash", "splash", id="splash"),
        pytest.param("omlx", "omlx", id="omlx"),
        pytest.param("vllm", None, id="other"),
        pytest.param(None, None, id="unnamed"),
    ),
)
async def test_context_probe_names_a_self_naming_server_from_its_model_listing(
    owned_by: str | None, expected_framework: str | None
) -> None:
    async with LocalSseServer(
        (SSE_OK_RESPONSE,), models=(MODEL,), served_context_tokens=131_072, owned_by=owned_by
    ) as server:
        result = await asyncio.to_thread(probe_served_context_tokens, server.base_url, MODEL)

    assert result.listed_framework == expected_framework


async def test_probes_of_an_unreachable_server_record_no_answer() -> None:
    """A server that never answers gets one ignore_eos attempt, not two, and no context."""
    async with LocalSseServer((SSE_OK_RESPONSE,)) as stub:
        closed_url = stub.base_url
    result = await probe_ignore_eos(closed_url, MODEL, "python")
    context = await asyncio.to_thread(probe_served_context_tokens, closed_url, MODEL)

    assert result.support is IgnoreEosSupport.UNDETERMINED
    assert result.observed is None
    assert context.observed_tokens is None
    assert context.reason is ContextObservationReason.ENDPOINT_UNREACHABLE


@pytest.mark.parametrize(
    ("answers_as_ollama", "policy_args"),
    (
        pytest.param(False, (), id="unnamed-server-default-policy"),
        pytest.param(True, ("--output-token-policy", "exact"), id="ollama-explicit-exact"),
    ),
)
async def test_run_refuses_exact_policy_when_the_server_drops_ignore_eos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], answers_as_ollama: bool, policy_args: tuple[str, ...]
) -> None:
    """The CLI names the recorded policy instead of failing every turn against Ollama-like servers."""
    manifest_path = write_replay_workload(tmp_path / "workload", name="Probe refusal test")
    output_dir = tmp_path / "results"

    async with LocalSseServer(
        (SSE_OK_RESPONSE,), honours_ignore_eos=False, answers_as_ollama=answers_as_ollama
    ) as server:
        status = await asyncio.to_thread(
            main,
            [
                "run",
                str(manifest_path),
                "--base-url",
                server.base_url,
                "--model",
                "drops-ignore-eos",
                "--output-dir",
                str(output_dir),
                "--client",
                "python",
                *policy_args,
            ],
        )

    captured = capsys.readouterr()
    assert status == 1
    assert "server ignores ignore_eos" in captured.err
    assert "--output-token-policy recorded" in captured.err
    # One probe request settled it; no turn ran and no binding was written.
    assert [request.method for request in server.requests if request.method == "POST"] == ["POST"]
    assert not (output_dir / "measurement.json").exists()


@pytest.mark.parametrize(
    ("tool_choice_args", "expected_note"),
    (((), True), (("--tool-choice", "none"), False)),
    ids=("server-decides", "user-choice"),
)
async def test_attached_run_sends_tool_choice_none_to_a_server_that_refuses_ignore_eos_with_tools(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tool_choice_args: tuple[str, ...], expected_note: bool
) -> None:
    """An attached server that refuses ignore_eos with tools keeps the exact policy through tool_choice none."""
    manifest_path = write_replay_workload(
        tmp_path / "workload",
        name="Tools with ignore_eos test",
        tools=(ToolDefinition(definition=TOOL_CHOICE_PROBE_TOOL),),
    )
    output_dir = tmp_path / "results"

    async with LocalSseServer((SSE_OK_RESPONSE,), rejects_ignore_eos_with_tools=True) as server:
        status = await asyncio.to_thread(
            main,
            [
                "run",
                str(manifest_path),
                "--base-url",
                server.base_url,
                "--model",
                "served-model",
                "--output-dir",
                str(output_dir),
                "--client",
                "python",
                *tool_choice_args,
            ],
        )

    captured = capsys.readouterr()
    assert status == 0, captured.err
    assert ("sending tool_choice none" in captured.err) is expected_note
    # The replay's turn is the last request; it offers its tool, keeps exact-policy fields, and sends tool_choice none.
    turn = server.requests[-1]
    assert turn.body_json is not None and turn.body_json.get("tools")
    assert turn.asks_ignore_eos
    assert turn.body_json.get("min_tokens") == turn.body_json.get("max_tokens")
    assert turn.asks_tool_choice_none


@pytest.mark.parametrize("margin_args", ((), ("--output-token-margin", "16")), ids=("default-margin", "margin"))
async def test_run_warns_early_and_switches_to_recorded_against_ollama(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], margin_args: tuple[str, ...]
) -> None:
    """An Ollama server is named before any generation, and the default policy becomes recorded.

    A recorded-only option such as the output token margin is then accepted.
    """
    manifest_path = write_replay_workload(tmp_path / "workload", name="Ollama warning test")
    output_dir = tmp_path / "results"

    async with LocalSseServer((SSE_OK_RESPONSE,), honours_ignore_eos=False, answers_as_ollama=True) as server:
        status = await asyncio.to_thread(
            main,
            [
                "run",
                str(manifest_path),
                "--base-url",
                server.base_url,
                "--model",
                "ollama-model",
                "--output-dir",
                str(output_dir),
                "--client",
                "python",
                *margin_args,
            ],
        )

    captured = capsys.readouterr()
    assert status == 0, captured.err
    assert f"warning: {OLLAMA_RECORDED_POLICY_WARNING}" in captured.err
    # The identity check came first, and the only POST is the replay's own turn, without ignore_eos.
    assert server.requests[0].path == "/api/version"
    posts = [request for request in server.requests if request.method == "POST"]
    assert len(posts) == 1
    assert not posts[0].asks_ignore_eos
    assert posts[0].body_json is not None and "min_tokens" not in posts[0].body_json


@pytest.mark.parametrize(
    ("answers_as_ollama", "version_only", "trickle_seconds", "expected"),
    (
        pytest.param(True, False, 0.0, True, id="ollama"),
        pytest.param(False, True, 0.0, False, id="version-only-impostor"),
        pytest.param(True, False, OLLAMA_TRICKLE_BYTE_SECONDS, False, id="trickling-ollama"),
        pytest.param(False, False, 0.0, False, id="openai-only"),
    ),
)
async def test_ollama_detection_needs_both_identity_answers_within_one_deadline(
    answers_as_ollama: bool, version_only: bool, trickle_seconds: float, expected: bool
) -> None:
    async with LocalSseServer(
        (SSE_OK_RESPONSE,),
        models=(MODEL,),
        keep_alive=True,
        answers_as_ollama=answers_as_ollama,
        answers_ollama_version_only=version_only,
        ollama_trickle_seconds=trickle_seconds,
    ) as server:
        started = time.monotonic()
        detected = await asyncio.to_thread(
            is_ollama_endpoint, server.base_url, deadline_seconds=OLLAMA_TEST_DEADLINE_SECONDS
        )
        elapsed = time.monotonic() - started

    assert detected is expected
    assert elapsed < OLLAMA_TEST_ELAPSED_LIMIT_SECONDS
