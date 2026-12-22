"""Ask an OpenAI-compatible endpoint what it serves and how it behaves.

- `probe_served_context_tokens`: one GET /models that reads the served context length.
- `model_entry`, `reported_context_tokens`: the model-list reading that managed readiness shares.
- `is_ollama_endpoint`: two cheap GETs that name an Ollama server before any long probe.
- `probe_ignore_eos`: the behavioral probe the exact policy depends on.
- `probe_tools_with_ignore_eos`, `IgnoreEosToolConflict`: whether tool_choice none rescues exact
  turns that carry tools.
- `exact_run_tool_choice`, `ToolChoiceProber`: the tool_choice a run sends, and the probe it asks.
- `server_root`: the server address without its OpenAI-compatible path.
- `require_measurable_exact_policy`: the refusal both run commands apply to its result.
- `probe_request`, `stream_usage`, `PROBE_MAX_CONNECTIONS`: the request, usage reader, and
  connection cap every endpoint probe shares, runtime qualification included.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from enum import StrEnum

import httpx
import orjson
from pydantic import BaseModel, SecretStr

from agentperf_local.client.backends import ClientBackend, streaming_client
from agentperf_local.client.protocol import CompletionClient, CompletionError
from agentperf_local.client.request import CompletionRequest
from agentperf_local.common.json_fields import lenient_integer
from agentperf_local.common.json_types import JsonObject, JsonValue, normalize_json_object
from agentperf_local.deployment.catalog import DeploymentFramework
from agentperf_local.metrics.decode import StreamChunk, decode_sse_reads
from agentperf_local.metrics.request import whole_count
from agentperf_local.metrics.response import parse_response_channels
from agentperf_local.provenance.context import ContextObservationReason
from agentperf_local.replay.config import OutputTokenPolicy, ToolChoice
from agentperf_local.replay.fidelity import generated_whole_budget

DEFAULT_PROBE_OUTPUT_TOKENS = 128
# Probes send one request at a time.
PROBE_MAX_CONNECTIONS = 1
CONTEXT_PROBE_TIMEOUT_SECONDS = 5.0

# The budget must exceed what a thinking model spends on a one-word answer, or both probe
# requests fill it and the verdict is undetermined on exactly the endpoints the probe is
# for. 512 leaves room for reasoning at low effort; an honoring server generates it all
# once per run, which also warms the model before the first measured turn.
IGNORE_EOS_PROBE_OUTPUT_TOKENS = 512
IGNORE_EOS_PROBE_TIMEOUT_SECONDS = 180.0
IGNORE_EOS_PROBE_PROMPT = "Reply with exactly the word: hi"
# A server rejects request options that conflict when it checks the request, before it
# generates a token (llama.cpp b12887: HTTP 400 in 5 ms). Usage reports the prompt at any
# length. So one token answers both questions. A server that fails only mid-generation
# passes this check, and its turns fail in the replay instead.
REFUSAL_CHECK_OUTPUT_TOKENS = 1
# One tool, so the server renders tool definitions and applies its tool-call handling
# the way it does for a replay turn.
TOOL_CHOICE_PROBE_TOOL: JsonObject = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
}

OLLAMA_IDENTITY_TIMEOUT_SECONDS = 5.0
OPENAI_COMPATIBLE_PATH_SUFFIX = "/v1"
# Splash lists its models as owned by "splash" and reports the granted context on its status endpoint.
SPLASH_MODEL_OWNER = "splash"
SPLASH_STATUS_PATH = "/status"
# oMLX lists its models as owned by "omlx" (omlx/server.py:3896).
OMLX_MODEL_OWNER = "omlx"
OLLAMA_VERSION_PATH = "/api/version"
OLLAMA_TAGS_PATH = "/api/tags"
# The CLI prints this and the TUI shows it, so both say the same thing about Ollama.
OLLAMA_RECORDED_POLICY_WARNING = (
    "this server is Ollama, which cannot honor ignore_eos, so the run uses the recorded output policy; "
    "end-to-end latency is reported as a normalized estimate and is not directly comparable with exact-policy runs"
)


def probe_request(
    *,
    model: str,
    messages: tuple[JsonObject, ...],
    tools: tuple[JsonObject, ...] = (),
    max_tokens: int = DEFAULT_PROBE_OUTPUT_TOKENS,
    tool_choice: str | None = None,
    parallel_tool_calls: bool = False,
    ignore_eos: bool = False,
) -> CompletionRequest:
    """Build one deterministic synthetic request; every endpoint probe samples the same way.

    When ignore_eos is True, also send min_tokens equal to max_tokens so probes match
    exact-policy replay turns.
    """
    extra_body: list[tuple[str, JsonValue]] = []
    if tool_choice is not None:
        extra_body.append(("tool_choice", tool_choice))
    if parallel_tool_calls:
        extra_body.append(("parallel_tool_calls", True))
    return CompletionRequest(
        messages=messages,
        model=model,
        tools=tools,
        max_tokens=max_tokens,
        min_tokens=max_tokens if ignore_eos else None,
        reasoning_effort="low",
        temperature=0.0,
        top_p=1.0,
        ignore_eos=ignore_eos,
        extra_body=tuple(extra_body),
    )


def stream_usage(chunks: tuple[StreamChunk, ...]) -> tuple[int | None, int | None]:
    """Read final server token counts (prompt, completion) from decoded events."""
    for chunk in reversed(chunks):
        value = chunk.data.get("usage")
        if not isinstance(value, dict):
            continue
        # The replay's own count rule, so a probe and a turn read one usage block alike.
        return whole_count(value.get("prompt_tokens")), whole_count(value.get("completion_tokens"))
    return None, None


def model_entry(raw_models: Sequence[object], model_id: str) -> JsonObject | None:
    """Return the model-list entry served under this id, when the list names it."""
    for raw_model in raw_models:
        if isinstance(raw_model, dict) and raw_model.get("id") == model_id:
            return raw_model
    return None


def served_context_tokens(raw_model: JsonObject) -> int | None:
    """Return the context length one model entry reports, when it reports one.

    llama.cpp reports it as meta.n_ctx; SGLang reports max_model_len on the entry.
    """
    meta = raw_model.get("meta")
    if isinstance(meta, dict):
        reported = meta.get("n_ctx")
        if isinstance(reported, int) and not isinstance(reported, bool):
            return reported
    reported = raw_model.get("max_model_len")
    if isinstance(reported, int) and not isinstance(reported, bool):
        return reported
    return None


def server_root(base_url: str) -> str:
    """Return the server address without the OpenAI-compatible path, for its own endpoints."""
    return base_url.rstrip("/").removesuffix(OPENAI_COMPATIBLE_PATH_SUFFIX)


def _splash_status_context_tokens(client: httpx.Client, base_url: str) -> int | None:
    """Return the context window a Splash server reports on its status endpoint.

    Splash lists its models without a context length. Its status endpoint reports
    the window the engine granted, and the server exits rather than grant a smaller
    window than it was asked for.
    """
    status_url = server_root(base_url) + SPLASH_STATUS_PATH
    try:
        response = client.get(status_url)
        response.raise_for_status()
        payload = normalize_json_object(orjson.loads(response.content))
    except (httpx.HTTPError, orjson.JSONDecodeError, ValueError):
        return None
    return lenient_integer(payload, "maximum_context_tokens")


def listed_framework(raw_model: JsonObject) -> DeploymentFramework | None:
    """Return the framework one model entry names. Only Splash and oMLX name themselves, through owned_by."""
    owner = raw_model.get("owned_by")
    if owner == SPLASH_MODEL_OWNER:
        return "splash"
    if owner == OMLX_MODEL_OWNER:
        return "omlx"
    return None


def reported_context_tokens(client: httpx.Client, base_url: str, raw_model: JsonObject) -> int | None:
    """Return the context length a server reports for one listed model, wherever it reports it."""
    served = served_context_tokens(raw_model)
    if served is None and listed_framework(raw_model) == "splash":
        return _splash_status_context_tokens(client, base_url)
    return served


class ContextProbeResult(BaseModel, frozen=True):
    """Store one served-context probe outcome and why an observation is missing."""

    observed_tokens: int | None
    reason: ContextObservationReason
    listed_framework: DeploymentFramework | None = None

    @property
    def endpoint_answered(self) -> bool:
        """Return whether the server answered the probe at all, whatever it said."""
        return self.reason not in (
            ContextObservationReason.ENDPOINT_UNREACHABLE,
            ContextObservationReason.HTTP_ERROR,
        )


def _unobserved(reason: ContextObservationReason) -> ContextProbeResult:
    return ContextProbeResult(observed_tokens=None, reason=reason)


def probe_served_context_tokens(base_url: str, model: str, api_key: SecretStr | None = None) -> ContextProbeResult:
    """Ask an OpenAI-compatible endpoint what context length it serves one model at.

    Endpoint misbehavior never raises: any failure to observe returns None with the
    reason, because an unknown context is itself non-comparable evidence.
    """
    headers = {} if api_key is None else {"Authorization": f"Bearer {api_key.get_secret_value()}"}
    with httpx.Client(timeout=CONTEXT_PROBE_TIMEOUT_SECONDS, headers=headers) as client:
        try:
            response = client.get(f"{base_url.rstrip('/')}/models")
        except httpx.HTTPError:
            return _unobserved(ContextObservationReason.ENDPOINT_UNREACHABLE)
        if not response.is_success:
            return _unobserved(ContextObservationReason.HTTP_ERROR)
        try:
            payload = normalize_json_object(orjson.loads(response.content))
        except (orjson.JSONDecodeError, ValueError):
            return _unobserved(ContextObservationReason.MALFORMED_RESPONSE)
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            return _unobserved(ContextObservationReason.MALFORMED_RESPONSE)
        entry = model_entry(raw_models, model)
        if entry is None:
            return _unobserved(ContextObservationReason.MODEL_NOT_LISTED)
        served = reported_context_tokens(client, base_url, entry)
    if served is None:
        reason = ContextObservationReason.CONTEXT_NOT_REPORTED
    elif served <= 0:
        # A nonsense report is recorded as unobserved so it cannot crash the run.
        reason = ContextObservationReason.NON_POSITIVE_CONTEXT
        served = None
    else:
        reason = ContextObservationReason.REPORTED
    return ContextProbeResult(observed_tokens=served, reason=reason, listed_framework=listed_framework(entry))


class IgnoreEosSupport(StrEnum):
    """Say what one probe proved about an endpoint's handling of ignore_eos."""

    HONOURED = "honoured"
    IGNORED = "ignored"
    UNDETERMINED = "undetermined"


class ProbeFailure(StrEnum):
    """Say why one probe request produced no answer to judge."""

    # The endpoint answered with an error status, or with a stream that carried no verdict.
    REFUSED = "refused"
    # The request never reached an answer: connection, timeout, or an aborted stream.
    UNREACHABLE = "unreachable"


class ProbeAnswer(BaseModel, frozen=True):
    """Hold the two facts one probe completion is judged on, read the way a replay turn is."""

    finish_reason: str | None
    completion_tokens: int | None
    prompt_tokens: int | None = None

    @property
    def spent_whole_budget(self) -> bool:
        """Report whether the response ran to the cap the probe set."""
        return generated_whole_budget(self.finish_reason, self.completion_tokens, IGNORE_EOS_PROBE_OUTPUT_TOKENS)


type ProbeOutcome = ProbeAnswer | ProbeFailure


class IgnoreEosProbeResult(BaseModel, frozen=True):
    """Record what the probe observed and the policy that observation supports."""

    support: IgnoreEosSupport
    # The answer to the request that carried ignore_eos, or None when it produced none.
    observed: ProbeAnswer | None

    @property
    def summary(self) -> str:
        """State the observation in one sentence for a log line or an error."""
        budget = f"{IGNORE_EOS_PROBE_OUTPUT_TOKENS}-token probe"
        if self.support is IgnoreEosSupport.HONOURED:
            return f"server honors ignore_eos: the {budget} generated its whole budget"
        if self.support is IgnoreEosSupport.UNDETERMINED:
            return "could not determine whether the server honors ignore_eos"
        if self.observed is None:
            return f"server refused the {budget} with ignore_eos and min_tokens"
        tokens = "" if self.observed.completion_tokens is None else f" after {self.observed.completion_tokens} tokens"
        return f"server ignores ignore_eos: a {budget} finished with {self.observed.finish_reason!r}{tokens}"

    @property
    def output_token_policy(self) -> OutputTokenPolicy:
        """Return the policy this endpoint can actually measure under.

        Only a proven-ignored endpoint gives up the exact policy. An undetermined probe
        keeps the stronger default, because a run under exact stays comparable and a
        guess that silently weakened it would not.
        """
        return "recorded" if self.support is IgnoreEosSupport.IGNORED else "exact"


def require_measurable_exact_policy(capability: IgnoreEosProbeResult) -> None:
    """Refuse the exact policy against a server that drops ignore_eos.

    Such a server fails every exact-policy turn with a message that blames the model.
    The command-line policy is an explicit flag, so this never switches it on the
    user's behalf; the error names the flag that does.
    """
    if capability.output_token_policy != "exact":
        raise RuntimeError(
            f"{capability.summary}; pass --output-token-policy {capability.output_token_policy} "
            "(its results are normalized, not exact, and are not comparable)"
        )


def is_ollama_endpoint(
    base_url: str, api_key: SecretStr | None = None, *, deadline_seconds: float = OLLAMA_IDENTITY_TIMEOUT_SECONDS
) -> bool:
    """Return whether the server behind this OpenAI-compatible base URL is Ollama.

    Call it off the event loop; it runs its own. Any failure to get both answers means not Ollama.
    """
    return asyncio.run(_answers_as_ollama(base_url, api_key, deadline_seconds))


async def _answers_as_ollama(base_url: str, api_key: SecretStr | None, deadline_seconds: float) -> bool:
    """Ask both Ollama identity paths under one overall deadline.

    Ollama serves its native API next to the OpenAI one. GET /api/version answers with a
    version string, and GET /api/tags lists models. Other servers can answer the first
    path, so both answers are required. The port alone proves nothing, because any
    server can listen on 11434. httpx timeouts apply per read, so a server that trickles
    bytes would outlast them; the deadline bounds the whole check.
    """
    root = server_root(base_url)
    headers = {} if api_key is None else {"Authorization": f"Bearer {api_key.get_secret_value()}"}
    try:
        async with (
            asyncio.timeout(deadline_seconds),
            httpx.AsyncClient(timeout=deadline_seconds, headers=headers) as client,
        ):
            version = _json_object_answer(await client.get(f"{root}{OLLAMA_VERSION_PATH}"))
            if version is None or not isinstance(version.get("version"), str):
                return False
            tags = _json_object_answer(await client.get(f"{root}{OLLAMA_TAGS_PATH}"))
    except (httpx.HTTPError, TimeoutError):
        return False
    return tags is not None and isinstance(tags.get("models"), list)


def _json_object_answer(response: httpx.Response) -> JsonObject | None:
    """Return a successful response's JSON object body, or None for anything else."""
    if not response.is_success:
        return None
    try:
        return normalize_json_object(orjson.loads(response.content))
    except (orjson.JSONDecodeError, ValueError):
        return None


def ignore_eos_probe_request(model: str, *, ignore_eos: bool) -> CompletionRequest:
    """Build the one-word probe, with or without the exact-policy fields under test."""
    return probe_request(
        model=model,
        messages=({"role": "user", "content": IGNORE_EOS_PROBE_PROMPT},),
        max_tokens=IGNORE_EOS_PROBE_OUTPUT_TOKENS,
        ignore_eos=ignore_eos,
    )


def _tool_probe_request(
    model: str, *, ignore_eos: bool, max_tokens: int, tool_choice: ToolChoice | None = None
) -> CompletionRequest:
    """Build the one-word probe with one tool, as a replay turn that offers tools is built."""
    return probe_request(
        model=model,
        messages=({"role": "user", "content": IGNORE_EOS_PROBE_PROMPT},),
        tools=(TOOL_CHOICE_PROBE_TOOL,),
        max_tokens=max_tokens,
        tool_choice=tool_choice,
        ignore_eos=ignore_eos,
    )


async def _answer(client: CompletionClient, request: CompletionRequest) -> ProbeOutcome:
    """Send one probe request and read it the way the replay reads a turn."""
    try:
        result = await client.complete(request)
    except CompletionError as error:
        return ProbeFailure.UNREACHABLE if error.status_code is None else ProbeFailure.REFUSED
    chunks = decode_sse_reads(result.reads)
    if result.aborted or not chunks:
        return ProbeFailure.REFUSED
    try:
        finish_reason = parse_response_channels(chunks).finish_reason
    except ValueError:
        # A 200 stream that carries an error event refused the request as surely as a 400.
        return ProbeFailure.REFUSED
    prompt_tokens, completion_tokens = stream_usage(chunks)
    return ProbeAnswer(finish_reason=finish_reason, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


def _needs_control(asked: ProbeOutcome) -> bool:
    """A short answer already proves the field was dropped; a full budget or a refusal needs the control."""
    if asked is ProbeFailure.UNREACHABLE:
        return False
    return not isinstance(asked, ProbeAnswer) or asked.spent_whole_budget


def _support(asked: ProbeOutcome, control: ProbeOutcome | None) -> IgnoreEosSupport:
    """Judge the field from the answer with it and, when needed, the answer without it.

    A server that honors the field always returns the whole budget, so a shorter answer
    proves it was dropped. A full budget proves nothing on its own: only a control that
    stops early shows the field made the difference, because a model long-winded enough
    to reach the cap by itself fills it either way. A refusal is read the same way: a
    strict endpoint rejects the field outright, and a control it does answer shows the
    refusal was the field, not the model.
    """
    if asked is ProbeFailure.UNREACHABLE:
        return IgnoreEosSupport.UNDETERMINED
    if asked is ProbeFailure.REFUSED:
        return IgnoreEosSupport.UNDETERMINED if not isinstance(control, ProbeAnswer) else IgnoreEosSupport.IGNORED
    if not asked.spent_whole_budget:
        return IgnoreEosSupport.IGNORED
    if isinstance(control, ProbeAnswer) and not control.spent_whole_budget:
        return IgnoreEosSupport.HONOURED
    return IgnoreEosSupport.UNDETERMINED


async def probe_ignore_eos(
    base_url: str,
    model: str,
    client_backend: ClientBackend,
    api_key: SecretStr | None = None,
) -> IgnoreEosProbeResult:
    """Return whether this endpoint generates past end-of-sequence when asked to.

    The probe travels the client the run will use and is judged by the predicate the
    replay applies to every exact-policy turn, so what it proves is what the run needs.
    Endpoint misbehavior never raises; it leaves the question undetermined.
    """
    client = streaming_client(
        client_backend,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=IGNORE_EOS_PROBE_TIMEOUT_SECONDS,
        max_connections=PROBE_MAX_CONNECTIONS,
    )
    try:
        asked = await _answer(client, ignore_eos_probe_request(model, ignore_eos=True))
        control = (
            await _answer(client, ignore_eos_probe_request(model, ignore_eos=False)) if _needs_control(asked) else None
        )
    finally:
        await client.close()
    return IgnoreEosProbeResult(
        support=_support(asked, control),
        observed=asked if isinstance(asked, ProbeAnswer) else None,
    )


async def probe_tools_with_ignore_eos(
    base_url: str,
    model: str,
    client_backend: ClientBackend,
    api_key: SecretStr | None = None,
) -> ToolChoice | None:
    """Return "none" when only tool_choice none lets an exact turn with tools run, else None.

    The replay sends each turn's recorded history and never reads the model's tool calls.
    So the server's tool-call handling (a decoding grammar, a call parser, a stop at a
    parsed call) is not part of the measurement. Only the prompt and the output length
    must stay the same. Some servers let that handling override ignore_eos. tool_choice
    none switches the handling off, and the template still renders the tools. For
    example, llama.cpp from b12489 refuses ignore_eos while a tool-call grammar is active.

    The probe finds a refusal only. A one-word prompt does not make the model call a tool,
    so it cannot see a server that stops at a parsed call. The probe keeps the server
    default unless ignore_eos alone makes the default refuse: the same request without it
    must succeed, and the refusal must repeat. So a transient error or an unrelated
    refusal changes nothing. It gives tool_choice none only when that request runs to its
    whole budget with the prompt token count of the default. Otherwise it raises, because
    every exact turn with tools would fail.
    """
    client = streaming_client(
        client_backend,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=IGNORE_EOS_PROBE_TIMEOUT_SECONDS,
        max_connections=PROBE_MAX_CONNECTIONS,
    )
    default_request = _tool_probe_request(model, ignore_eos=True, max_tokens=REFUSAL_CHECK_OUTPUT_TOKENS)
    try:
        if await _answer(client, default_request) is not ProbeFailure.REFUSED:
            return None
        rendered = await _answer(
            client, _tool_probe_request(model, ignore_eos=False, max_tokens=REFUSAL_CHECK_OUTPUT_TOKENS)
        )
        # Only a refusal that ignore_eos causes, and that repeats, is this conflict.
        if not isinstance(rendered, ProbeAnswer) or await _answer(client, default_request) is not ProbeFailure.REFUSED:
            return None
        none_answer = await _answer(
            client,
            _tool_probe_request(model, ignore_eos=True, max_tokens=IGNORE_EOS_PROBE_OUTPUT_TOKENS, tool_choice="none"),
        )
    finally:
        await client.close()
    problem = _tool_choice_none_problem(rendered, none_answer)
    if problem is None:
        return "none"
    raise IgnoreEosToolConflict(
        f"the server refuses ignore_eos and min_tokens on a request with tools, and tool_choice none {problem}; "
        "use the recorded output-token policy"
    )


class IgnoreEosToolConflict(RuntimeError):
    """Report a server whose exact turns with tools fail, and that tool_choice none cannot rescue."""


def _tool_choice_none_problem(rendered: ProbeAnswer, none_answer: ProbeOutcome) -> str | None:
    """Say why tool_choice none cannot stand in for the default, or None when it can."""
    if not isinstance(none_answer, ProbeAnswer):
        return "is refused too"
    if rendered.prompt_tokens is None or none_answer.prompt_tokens is None:
        return "cannot be checked, because the server reports no prompt token count"
    if rendered.prompt_tokens != none_answer.prompt_tokens:
        return f"changes the prompt from {rendered.prompt_tokens} to {none_answer.prompt_tokens} tokens"
    if not none_answer.spent_whole_budget:
        return f"stops at {none_answer.completion_tokens} of {IGNORE_EOS_PROBE_OUTPUT_TOKENS} tokens"
    return None


type ToolChoiceProber = Callable[[str, str, ClientBackend, SecretStr | None], Awaitable[ToolChoice | None]]


async def exact_run_tool_choice(
    base_url: str,
    model: str,
    client_backend: ClientBackend,
    api_key: SecretStr | None,
    *,
    output_token_policy: OutputTokenPolicy,
    chosen: ToolChoice | None,
    prober: ToolChoiceProber = probe_tools_with_ignore_eos,
) -> ToolChoice | None:
    """Return the tool_choice a run sends: the user's choice, else what the server needs.

    Only the exact policy sends ignore_eos, so only it can need tool_choice none.
    """
    if chosen is not None or output_token_policy != "exact":
        return chosen
    return await prober(base_url, model, client_backend, api_key)
