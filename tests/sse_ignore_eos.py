"""Rewrite a scripted SSE response the way a server that honors ignore_eos does.

A request with ignore_eos generates exactly max_tokens and finishes on "length". Both
localhost test servers share this transform so each emulates a real server the same way.
"""

from __future__ import annotations

from collections.abc import Callable

import orjson

# One real refusal text: llama.cpp from b12489 answers ignore_eos with tools with this 400.
LLAMA_CPP_TOOL_GRAMMAR_REFUSAL = "EOG tokens cannot be banned when a grammar is set"


def parse_request(request_body: bytes) -> dict[str, object] | None:
    """Return the request's JSON object, or None when the body is not one."""
    try:
        request = orjson.loads(request_body)
    except orjson.JSONDecodeError:
        return None
    return request if isinstance(request, dict) else None


def ignore_eos_max_tokens(request_body: bytes) -> int | None:
    """Return the request's max_tokens when it asked to ignore end-of-sequence, else None."""
    return ignore_eos_max_tokens_of(parse_request(request_body))


def ignore_eos_max_tokens_of(request: dict[str, object] | None) -> int | None:
    """Read the ignore_eos budget from an already parsed request."""
    if request is None or request.get("ignore_eos") is not True:
        return None
    max_tokens = request.get("max_tokens")
    return max_tokens if isinstance(max_tokens, int) else None


def refuses_ignore_eos_with_tools(request: dict[str, object] | None) -> bool:
    """Return whether a server that refuses ignore_eos with tools refuses this request.

    tool_choice none turns the server's tool handling off, so it is accepted.
    """
    return (
        request is not None
        and request.get("ignore_eos") is True
        and bool(request.get("tools"))
        and request.get("tool_choice") != "none"
    )


def map_data_event(event: bytes, mutate: Callable[[dict[str, object]], None]) -> bytes:
    """Apply mutate to one `data: {...}` SSE event's JSON and re-encode it.

    A line that is not a JSON data event (a blank separator, `data: [DONE]`) is returned
    unchanged. The event carries no trailing blank line; the caller frames the events.
    """
    if not event.startswith(b"data: {"):
        return event
    data = orjson.loads(event[len(b"data: ") :])
    mutate(data)
    return b"data: " + orjson.dumps(data)


def rewrite_event(event: bytes, max_tokens: int) -> bytes:
    """Rewrite one SSE event to finish on length with max_tokens of usage."""

    def finish_on_length(data: dict[str, object]) -> None:
        choices = data.get("choices")
        for choice in choices if isinstance(choices, list) else ():
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                choice["finish_reason"] = "length"
        usage = data.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", 0)
            usage["completion_tokens"] = max_tokens
            usage["total_tokens"] = (prompt_tokens if isinstance(prompt_tokens, int) else 0) + max_tokens

    return map_data_event(event, finish_on_length)
