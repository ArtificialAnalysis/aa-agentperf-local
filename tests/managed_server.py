"""Serve the minimal model-list endpoint used by managed deployment tests."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import orjson

from tests.sse_ignore_eos import (
    LLAMA_CPP_TOOL_GRAMMAR_REFUSAL,
    ignore_eos_max_tokens,
    parse_request,
    refuses_ignore_eos_with_tools,
    rewrite_event,
)

DEFAULT_SERVED_CONTEXT_TOKENS = 65536
# One short streamed answer: two visible tokens, a usage block, then the terminator.
# Each event is flushed after a pause so every turn has a measurable decode window.
SSE_EVENTS = (
    b'data: {"choices":[{"delta":{"content":"o"},"finish_reason":null}]}\n\n',
    b'data: {"choices":[{"delta":{"content":"k"},"finish_reason":"stop"}]}\n\n',
    b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,'
    b'"prompt_tokens_details":{"cached_tokens":1}}}\n\n',
    b"data: [DONE]\n\n",
)
EVENT_DELAY_SECONDS = 0.005
STARTUP_LINES = {
    "metal": "ggml_metal_init: Metal fixture; offloaded 1/1 layers to GPU",
    "cuda": "using device CUDA0 (fixture); CUDA0 model buffer size = 1 MiB; offloaded 1/1 layers to GPU",
    "rocm": "using device ROCm0 (fixture); ROCm0 model buffer size = 1 MiB; offloaded 1/1 layers to GPU",
    "vulkan": "using device Vulkan0 (fixture); Vulkan0 model buffer size = 1 MiB; offloaded 1/1 layers to GPU",
}
SPLASH_STARTUP_LINE = "20:59:43 Kernel policy for GPU family 10 with 20 cores."
OMLX_STARTUP_LINE = "2026-12-01 19:50:57,119 - omlx.engine_pool - INFO - Loaded model: {alias} (actual: 16.76GB)"
OMLX_DRAFTER_LINE = (
    "2026-12-01 19:50:57,113 - omlx.engine.vlm - INFO - DFlash drafter attached to engine: {path} (kind=dspark)"
)
# oMLX lists a pinned model before it has loaded it, and /health answers 503 until then.
# It logs the load as it finishes, so readiness that skips /health finds no load line.
OMLX_LOADING_HEALTH_CHECKS = 2


def _events_for(body: bytes, honors_ignore_eos: bool) -> tuple[bytes, ...]:
    """Answer an ignore_eos request the way a real server does: the full length, ending on "length"."""
    max_tokens = ignore_eos_max_tokens(body)
    if max_tokens is None or not honors_ignore_eos:
        return SSE_EVENTS
    # Each scripted event already carries its trailing blank line; rewrite the body and restore it.
    return tuple(rewrite_event(event.removesuffix(b"\n\n"), max_tokens) + b"\n\n" for event in SSE_EVENTS)


def _handler(
    model_alias: str,
    served_context_tokens: int | None,
    backend: str,
    honors_ignore_eos: bool,
    refuse_ignore_eos_with_tools: bool,
    omlx_drafter_path: str | None,
) -> type[BaseHTTPRequestHandler]:
    health_checks = 0

    class ModelHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if refuse_ignore_eos_with_tools and refuses_ignore_eos_with_tools(parse_request(body)):
                self.send_error(HTTPStatus.BAD_REQUEST, LLAMA_CPP_TOOL_GRAMMAR_REFUSAL)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in _events_for(body, honors_ignore_eos):
                self.wfile.write(event)
                self.wfile.flush()
                time.sleep(EVENT_DELAY_SECONDS)

        def do_GET(self) -> None:
            nonlocal health_checks
            if backend == "omlx" and self.path == "/health":
                health_checks += 1
                if health_checks <= OMLX_LOADING_HEALTH_CHECKS:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                if health_checks == OMLX_LOADING_HEALTH_CHECKS + 1:
                    if omlx_drafter_path is not None:
                        print(OMLX_DRAFTER_LINE.format(path=omlx_drafter_path), file=sys.stderr, flush=True)
                    print(OMLX_STARTUP_LINE.format(alias=model_alias), file=sys.stderr, flush=True)
                self._send_json(b'{"status":"healthy"}')
                return
            if backend == "splash" and self.path == "/status":
                # Splash lists its models without a context and reports it on its status endpoint.
                status = {} if served_context_tokens is None else {"maximum_context_tokens": served_context_tokens}
                self._send_json(orjson.dumps(status))
                return
            if self.path != "/v1/models":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            model: dict[str, object] = {"id": model_alias, "object": "model"}
            if backend == "splash":
                model["owned_by"] = "splash"
            elif served_context_tokens is not None:
                # llama.cpp reports the served context under meta; SGLang reports max_model_len.
                if backend in ("sglang", "vllm", "omlx"):
                    model["max_model_len"] = served_context_tokens
                else:
                    model["meta"] = {"n_ctx": served_context_tokens}
            self._send_json(orjson.dumps({"object": "list", "data": [model]}))

        def _send_json(self, body: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ModelHandler


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local model-list fixture until its parent terminates it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--offloaded", default="1/1")
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_SERVED_CONTEXT_TOKENS)
    parser.add_argument("--hide-ctx", action="store_true", help="omit the served context like a silent server")
    parser.add_argument("--platform", choices=tuple(STARTUP_LINES), default="metal")
    parser.add_argument("--device")
    parser.add_argument("--backend", default="llama-cpp", choices=("llama-cpp", "sglang", "vllm", "splash", "omlx"))
    parser.add_argument("--token-pool", type=int, default=DEFAULT_SERVED_CONTEXT_TOKENS)
    parser.add_argument("--drop-ignore-eos", action="store_true", help="stop early like a server without ignore_eos")
    parser.add_argument("--omlx-drafter-path", help="log oMLX's drafter line for this model folder")
    parser.add_argument(
        "--refuse-ignore-eos-with-tools", action="store_true", help="refuse ignore_eos on a request with tools"
    )
    namespace = parser.parse_args(argv)
    port = namespace.port
    model_alias = namespace.alias
    offloaded = namespace.offloaded
    context_tokens = namespace.ctx_size
    if not isinstance(port, int) or isinstance(port, bool):
        raise RuntimeError("test port was not parsed as an integer")
    if not isinstance(model_alias, str):
        raise RuntimeError("test model alias was not parsed as text")
    if not isinstance(offloaded, str):
        raise RuntimeError("test offload count was not parsed as text")
    if not isinstance(context_tokens, int) or isinstance(context_tokens, bool):
        raise RuntimeError("test context size was not parsed as an integer")
    backend = namespace.backend
    token_pool = namespace.token_pool
    if not isinstance(backend, str) or not isinstance(token_pool, int) or isinstance(token_pool, bool):
        raise RuntimeError("test backend or token pool was not parsed")
    served_context_tokens = None if namespace.hide_ctx else context_tokens
    if backend == "sglang":
        print("Detected platform cuda; capture target decode CUDA graph", file=sys.stderr, flush=True)
        print(f"max_total_num_tokens={token_pool}, max_running_requests=1", file=sys.stderr, flush=True)
    elif backend == "vllm":
        print("Automatically detected platform cuda.", file=sys.stderr, flush=True)
        print(f"GPU KV cache size: {token_pool} tokens", file=sys.stderr, flush=True)
    elif backend == "splash":
        print(SPLASH_STARTUP_LINE, file=sys.stderr, flush=True)
    elif backend != "omlx":
        print(STARTUP_LINES[namespace.platform].replace("1/1", offloaded), file=sys.stderr, flush=True)
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        _handler(
            model_alias,
            served_context_tokens,
            backend,
            not namespace.drop_ignore_eos,
            namespace.refuse_ignore_eos_with_tools,
            namespace.omlx_drafter_path,
        ),
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
