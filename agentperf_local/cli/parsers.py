"""Define every subcommand and its flags."""

from __future__ import annotations

import argparse

from agentperf_local import __version__
from agentperf_local.accuracy.datasets import DEFAULT_HF_TOKEN_ENV, DEFAULT_OMNISCIENCE_REPO
from agentperf_local.accuracy.judge import (
    AA_JUDGE_BASE_URL,
    AA_JUDGE_MODEL,
    AA_JUDGE_REASONING_EFFORT,
    DEFAULT_JUDGE_CONCURRENCY,
    JUDGE_REASONING_EFFORTS,
)
from agentperf_local.accuracy.models import BATTERY_PROFILES
from agentperf_local.accuracy.stage0 import (
    DEFAULT_STAGE0_CONCURRENCY,
    DEFAULT_STAGE0_TIMEOUT_SECONDS,
    DEFAULT_STAGE0_TOP_K,
)
from agentperf_local.accuracy.stage1 import (
    DEFAULT_STAGE1_CONCURRENCY,
    DEFAULT_STAGE1_TIMEOUT_SECONDS,
)
from agentperf_local.cli.options import (
    DEFAULT_MANAGED_PROFILE_ID,
    DEFAULT_RECIPES_ROOT,
    MANAGED_OUTPUT_TOKEN_POLICIES,
    MESSAGE_SOURCES,
    OUTPUT_TOKEN_POLICIES,
    SAMPLING_PRESETS,
    TOOL_REPLAY_MODES,
    nonempty_path,
)
from agentperf_local.client.backends import CLIENT_BACKENDS
from agentperf_local.client.request import DEFAULT_MAX_OUTPUT_TOKENS
from agentperf_local.deployment.catalog import (
    DEPLOYMENT_FRAMEWORK_ORDER,
)
from agentperf_local.deployment.managed import (
    DEFAULT_DEPLOYMENT_PORT,
    DEFAULT_STARTUP_TIMEOUT_SECONDS,
)
from agentperf_local.deployment.model_cache import (
    MODEL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS,
    default_model_cache_root,
)
from agentperf_local.provenance.benchmark import (
    BENCHMARK_CONTEXT_TOKENS,
)
from agentperf_local.replay.cache_isolation import CACHE_NAMESPACE_ENV
from agentperf_local.replay.config import (
    DEFAULT_LIVE_TOOL_TIMEOUT_SECONDS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    TOOL_CHOICES,
)
from agentperf_local.submission.client import (
    SUBMIT_BASE_URL,
    SUBMIT_KEY_ENV,
)
from agentperf_local.workload.bundled import BUNDLED_REPLAYS, DEFAULT_BUNDLED_REPLAY

PROGRAM_NAME = "agentperf-local"
VERSION_TEXT = f"{PROGRAM_NAME} {__version__}"
CLIENT_HELP = "measured streaming client; rust is an experimental client that records timings outside Python"


PROGRAM_DESCRIPTION = (
    "Replay recorded agent tasks against an OpenAI-compatible endpoint. "
    "With no command, open the guided full-screen benchmark app."
)
# Run this command when the user types no command at all.
DEFAULT_COMMAND = "tui"


def _add_api_key_env_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--api-key-env",
        metavar="NAME",
        help="read the endpoint API key from this environment variable",
    )


def _add_streaming_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--client",
        choices=CLIENT_BACKENDS,
        default="python",
        help=CLIENT_HELP,
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="render AA progress frames to stderr after response streams close",
    )


def _add_tool_choice_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tool-choice",
        choices=TOOL_CHOICES,
        help=(
            "send tool_choice none so the server applies no tool-call grammar; vLLM with auto tool choice "
            "stops a turn at the first parsed call, and llama.cpp can fail an exact-length request when "
            "the grammar ends before the recorded length"
        ),
    )


def _add_cache_root_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-root",
        type=nonempty_path,
        default=default_model_cache_root(),
        help="model cache root (default: the Hugging Face hub cache, honoring HF_HUB_CACHE and HF_HOME)",
    )


def _add_managed_target_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recipes",
        type=nonempty_path,
        default=DEFAULT_RECIPES_ROOT,
        help="folder of recipe YAML files (default: the bundled recipes)",
    )
    parser.add_argument("--profile-id", default=DEFAULT_MANAGED_PROFILE_ID, help="managed catalog model profile")
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="index of the detected accelerator to use; required when more than one is detected",
    )


def _add_replay_selection(parser: argparse.ArgumentParser) -> None:
    """Pick the workload by bundled identifier, or by a custom manifest path in its place."""
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument(
        "manifest",
        nargs="?",
        type=nonempty_path,
        default=None,
        help="custom converted replay manifest JSON, in place of --replay",
    )
    replay.add_argument(
        "--replay",
        choices=tuple(item.replay_id for item in BUNDLED_REPLAYS),
        default=DEFAULT_BUNDLED_REPLAY.replay_id,
        help=f"bundled replay identifier (default: {DEFAULT_BUNDLED_REPLAY.replay_id})",
    )


def _add_convert_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("convert", help="convert agent recording data into a replay manifest")
    parser.add_argument("input", type=nonempty_path, help="agent recording or manifest JSON")
    parser.add_argument("--output-dir", required=True, type=nonempty_path)
    parser.add_argument("--kind", choices=("recording", "manifest"), default="recording")
    parser.add_argument("--family")
    parser.add_argument("--adapter")
    parser.add_argument("--message-source", choices=MESSAGE_SOURCES, default="provider-request")
    parser.add_argument("--include-tool-outputs", action="store_true")
    parser.add_argument("--manifest-name")


def _add_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("run", help="replay one workload against a server you run")
    _add_replay_selection(parser)
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible API base before chat/completions; stored in private results",
    )
    parser.add_argument("--model", required=True, help="endpoint model identifier; stored in private results")
    parser.add_argument("--output-dir", required=True, type=nonempty_path, help="new private result directory")
    parser.add_argument(
        "--attached-server",
        type=nonempty_path,
        metavar="FILE",
        help="YAML file that describes the server you started on this computer; needed to submit the run",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="index of the detected accelerator the server uses; required when more than one is detected",
    )
    parser.add_argument(
        "--power",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample GPU power with nvidia-smi in a child process; NVIDIA only, skipped when nvidia-smi is absent",
    )
    _add_api_key_env_flag(parser)
    _add_streaming_flags(parser)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help="per-request timeout",
    )
    parser.add_argument(
        "--output-token-policy",
        choices=OUTPUT_TOKEN_POLICIES,
        default=None,
        help=(
            "exact generates each turn's recorded length with end-of-sequence ignored (default; "
            "an Ollama server switches the default to recorded); recorded caps at the recorded length; "
            "fixed uses one cap for every turn"
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help="fixed limit or upper bound/fallback for recorded targets",
    )
    parser.add_argument(
        "--output-token-margin",
        type=int,
        default=None,
        help="tokens added to a recorded target before applying the upper bound",
    )
    parser.add_argument(
        "--sampling",
        choices=SAMPLING_PRESETS,
        default="standard",
        help="Standard sampling defaults or only explicitly supplied sampling values",
    )
    parser.add_argument("--temperature", type=float, help="override sampling temperature")
    parser.add_argument("--top-p", type=float, help="override nucleus sampling probability")
    parser.add_argument("--top-k", type=int, help="override top-k sampling")
    parser.add_argument("--min-p", type=float, help="override min-p sampling")
    parser.add_argument("--reasoning-effort", help="optional endpoint reasoning-effort label")
    _add_tool_choice_flag(parser)
    parser.add_argument(
        "--cache-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prefix prompts with one private run namespace",
    )
    parser.add_argument(
        "--cache-namespace",
        help=f"explicit private namespace; generated by default (env {CACHE_NAMESPACE_ENV} overrides)",
    )
    parser.add_argument(
        "--tool-mode",
        choices=TOOL_REPLAY_MODES,
        default="none",
        help="skip tool time, sleep for each turn's recorded tool time, or run the recorded tools",
    )
    parser.add_argument("--live-tool-image", help="override the recorded container image in live mode")
    parser.add_argument(
        "--live-workspace-root",
        type=nonempty_path,
        help="private workspace root for live tools; defaults to OUTPUT_DIR/workspaces",
    )
    parser.add_argument("--live-network", help="Docker network mode for live tools")
    parser.add_argument(
        "--live-timeout-seconds",
        type=float,
        default=DEFAULT_LIVE_TOOL_TIMEOUT_SECONDS,
        help="per-command live-tool timeout",
    )
    parser.add_argument("--live-docker-executable", help="Docker-compatible executable for live tools")


def _add_tui_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(DEFAULT_COMMAND, help="open the guided full-screen benchmark app")
    parser.add_argument(
        "--recipes",
        type=nonempty_path,
        default=DEFAULT_RECIPES_ROOT,
        help="folder of recipe YAML files (default: the bundled recipes)",
    )
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument(
        "--replay",
        choices=tuple(item.replay_id for item in BUNDLED_REPLAYS),
        default=DEFAULT_BUNDLED_REPLAY.replay_id,
        help=f"bundled replay identifier (default: {DEFAULT_BUNDLED_REPLAY.replay_id})",
    )
    replay.add_argument(
        "--manifest",
        type=nonempty_path,
        help="replay a custom converted manifest instead of a bundled replay",
    )
    parser.add_argument(
        "--output-dir",
        type=nonempty_path,
        help="prefill the private results folder; each run writes one fresh run-<timestamp> subdirectory",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:30000/v1",
        help="prefill the API base URL; a non-loopback endpoint with an API key requires HTTPS",
    )
    parser.add_argument("--model", help="prefill the model name your server reports")
    parser.add_argument("--api-key-env", metavar="NAME", help="prefill the API key environment-variable name")
    parser.add_argument(
        "--client",
        choices=CLIENT_BACKENDS,
        default="python",
        help=CLIENT_HELP,
    )
    _add_cache_root_flag(parser)
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_DEPLOYMENT_PORT,
        help="localhost port used when this app starts the model server",
    )
    parser.add_argument(
        "--startup-timeout-seconds",
        type=float,
        default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
        help="maximum seconds to wait for a started model server to become ready",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="index of the detected accelerator to use when this app starts the model",
    )
    _add_tool_choice_flag(parser)
    parser.add_argument("--submit-base-url", default=SUBMIT_BASE_URL, help="submission service base URL")
    parser.add_argument(
        "--submit-key-env",
        metavar="NAME",
        default=SUBMIT_KEY_ENV,
        help=f"optional environment variable holding the submit key ({SUBMIT_KEY_ENV})",
    )


def _add_doctor_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("doctor", help="inspect identifier-free local hardware facts")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")


def _add_deployment_options_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("deployment-options", help="detect local GPU deployment choices")
    _add_managed_target_flags(parser)


def _add_managed_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("managed-run", help="deploy a canonical local model and benchmark it")
    _add_replay_selection(parser)
    parser.add_argument("--output-dir", required=True, type=nonempty_path, help="new private result directory")
    _add_managed_target_flags(parser)
    parser.add_argument("--framework", required=True, choices=DEPLOYMENT_FRAMEWORK_ORDER)
    _add_cache_root_flag(parser)
    parser.add_argument("--port", type=int, default=DEFAULT_DEPLOYMENT_PORT, help="owned localhost server port")
    parser.add_argument(
        "--startup-timeout-seconds",
        type=float,
        default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
        help="maximum time for the managed endpoint to become ready",
    )
    parser.add_argument(
        "--download-timeout-seconds",
        type=float,
        default=MODEL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS,
        help="maximum total time for the model download; an interrupted download resumes on the next run",
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=None,
        help=(
            f"serve a smaller context than the {BENCHMARK_CONTEXT_TOKENS}-token benchmark for smaller devices; "
            "reduced-context runs are recorded separately from full-context results"
        ),
    )
    _add_streaming_flags(parser)
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help="maximum time for each replay model request",
    )
    parser.add_argument(
        "--output-token-policy",
        choices=MANAGED_OUTPUT_TOKEN_POLICIES,
        default="exact",
        help=(
            "exact generates each turn's recorded length with end-of-sequence ignored (default); "
            "recorded caps at the recorded length, for a runtime that drops ignore_eos"
        ),
    )
    parser.add_argument(
        "--power",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample GPU power with nvidia-smi in a child process; NVIDIA only, skipped when nvidia-smi is absent",
    )
    parser.add_argument("--submit-base-url", default=SUBMIT_BASE_URL, help="submission service base URL")
    parser.add_argument(
        "--submit-key-env",
        metavar="NAME",
        default=SUBMIT_KEY_ENV,
        help="environment variable holding the submit key; when set, the commit allowlist is checked",
    )


def _add_prepare_submission_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("prepare-submission", help="build the submission file without uploading it")
    parser.add_argument("results_dir", type=nonempty_path, help="bound benchmark results containing measurement.json")
    parser.add_argument(
        "--output", required=True, type=nonempty_path, help="new JSON file, outside the results directory"
    )


def _add_submit_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("submit", help="send one prepared submission to Artificial Analysis")
    parser.add_argument("submission", type=nonempty_path, help="JSON file written by prepare-submission")
    parser.add_argument("--base-url", default=SUBMIT_BASE_URL, help="submission service base URL")
    parser.add_argument(
        "--key-env",
        metavar="NAME",
        default=SUBMIT_KEY_ENV,
        help=f"environment variable holding the submit key (default: {SUBMIT_KEY_ENV}); unset sends anonymously",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="acknowledge the private-audit notice without an interactive prompt",
    )


def _add_submission_status_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("submission-status", help="read one submission's status and reason codes")
    parser.add_argument("submission_id", help="identifier returned by submit")
    parser.add_argument("--base-url", default=SUBMIT_BASE_URL, help="submission service base URL")
    parser.add_argument("--key-env", metavar="NAME", default=SUBMIT_KEY_ENV)


def _add_accuracy_bundle_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bundle-dir",
        type=nonempty_path,
        default=None,
        help="custom accuracy battery bundle directory (default: bundled public battery)",
    )


def _add_accuracy_judge_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help=(
            "OpenAI-compatible LLM judge API base URL (required for HLE and Public Omniscience; "
            f"canonical AA judge endpoint: {AA_JUDGE_BASE_URL})"
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help=(
            "LLM judge model identifier (required for HLE and Public Omniscience; "
            f"canonical AA judge: {AA_JUDGE_MODEL})"
        ),
    )
    parser.add_argument(
        "--judge-reasoning-effort",
        choices=JUDGE_REASONING_EFFORTS,
        default=None,
        help=(
            "reasoning_effort passed to the LLM judge "
            f"(defaults to {AA_JUDGE_REASONING_EFFORT} for {AA_JUDGE_MODEL}; pass none to omit)"
        ),
    )
    parser.add_argument(
        "--judge-api-key-env",
        metavar="NAME",
        default=None,
        help="environment variable holding the LLM judge API key (e.g. OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--judge-concurrency",
        type=int,
        default=DEFAULT_JUDGE_CONCURRENCY,
        help="maximum concurrent LLM judge requests",
    )


def _add_accuracy_stage0_flags(parser: argparse.ArgumentParser, *, concurrency_flag: str = "--concurrency") -> None:
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_STAGE0_TOP_K,
        help="top-k logprobs requested per cut position",
    )
    parser.add_argument(
        concurrency_flag,
        type=int,
        default=DEFAULT_STAGE0_CONCURRENCY,
        help="maximum concurrent Stage 0 documents probed",
    )
    parser.add_argument(
        "--prompt-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="allow server prompt caching across cuts in the same document",
    )
    parser.add_argument(
        "--check-self-repeat",
        action="store_true",
        default=False,
        help="always run an Option A candidate self-repeat KL pass",
    )
    parser.add_argument(
        "--auto-self-repeat-on-red",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="automatically run an Option A candidate self-repeat check when Stage 0 hits RED",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="limit Stage 0 to the first N coding trajectory documents (smoke testing)",
    )


def _add_accuracy_dataset_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hle-jsonl",
        type=nonempty_path,
        default=None,
        help="local HLE JSONL override (instead of fetching cais/hle from Hugging Face)",
    )
    parser.add_argument(
        "--omniscience-jsonl",
        type=nonempty_path,
        default=None,
        help="local Omniscience Public JSONL override (instead of fetching from Hugging Face)",
    )
    parser.add_argument(
        "--omniscience-repo",
        default=DEFAULT_OMNISCIENCE_REPO,
        help=f"Hugging Face dataset repo for Public Omniscience (default: {DEFAULT_OMNISCIENCE_REPO})",
    )
    parser.add_argument(
        "--cache-dir",
        type=nonempty_path,
        default=None,
        help="cache directory for fetched HLE/Omniscience datasets",
    )
    parser.add_argument(
        "--hf-token-env",
        metavar="NAME",
        default=DEFAULT_HF_TOKEN_ENV,
        help=f"environment variable holding the Hugging Face token (default: {DEFAULT_HF_TOKEN_ENV})",
    )
    parser.add_argument(
        "--skip-unavailable-evals",
        action="store_true",
        default=False,
        help="warn and continue with remaining evals if HLE or Omniscience cannot be fetched",
    )


def _add_accuracy_stage1_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        choices=BATTERY_PROFILES,
        default="standard",
        help=(
            "public accuracy battery profile: standard (303 tasks / 423 attempts, includes Terminal-Bench 2.1 "
            "via Docker) or small (190 attempts, HTTP-only)"
        ),
    )
    parser.add_argument(
        "--evals",
        default=None,
        help=(
            "comma-separated subset of evals to run "
            "(hle,ifbench,omniscience_public,bfcl_single_turn,terminalbench_v2_1)"
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_STAGE1_CONCURRENCY,
        help="maximum concurrent Stage 1 chat-completion requests",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="cap total Stage 1 attempts (interleaved across evals for smoke runs)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="optional max_tokens cap passed to /chat/completions",
    )
    parser.add_argument("--temperature", type=float, default=None, help="optional sampling temperature")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume from existing responses.jsonl checkpoints in --output-dir",
    )
    parser.add_argument(
        "--terminalbench-dataset",
        default=None,
        help="override Harbor dataset spec for Terminal-Bench 2.1 (default: terminal-bench/terminal-bench-2-1@6)",
    )
    parser.add_argument(
        "--terminalbench-path",
        type=nonempty_path,
        default=None,
        help="optional local Terminal-Bench 2.1 dataset directory passed to Harbor --path",
    )
    parser.add_argument(
        "--terminalbench-concurrency",
        type=int,
        default=None,
        help="maximum concurrent Docker containers for Terminal-Bench 2.1 (default: min(--concurrency, 4))",
    )
    parser.add_argument(
        "--terminalbench-force-build",
        action="store_true",
        default=False,
        help="pass --force-build to Harbor so Docker images build locally for the host architecture (useful on ARM64)",
    )
    parser.add_argument(
        "--harbor-bin",
        default=None,
        help="optional explicit path to the harbor executable (default: harbor on PATH or uvx --from harbor harbor)",
    )
    _add_accuracy_dataset_flags(parser)


def _add_accuracy_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "accuracy",
        help="run the deployment accuracy battery (Stage 0 KL probe, Stage 1 public evals, local scoring)",
    )
    accuracy_sub = parser.add_subparsers(dest="accuracy_command", required=True)

    list_refs = accuracy_sub.add_parser(
        "list-refs",
        help="list bundled Stage 0 and Stage 1 reference models, profiles, and verify bundle checksums",
    )
    _add_accuracy_bundle_flag(list_refs)
    list_refs.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify SHA-256 checksums of all bundled files",
    )

    stage0 = accuracy_sub.add_parser(
        "stage0",
        help="run the Stage 0 step-mode KL divergence probe against an OpenAI-compatible server",
    )
    stage0.add_argument(
        "--base-url", required=True, help="OpenAI-compatible API base URL (e.g. http://127.0.0.1:8000/v1)"
    )
    stage0.add_argument("--model", required=True, help="candidate model identifier served at --base-url")
    stage0.add_argument("--reference-model", required=True, help="bundled Stage 0 reference model id")
    stage0.add_argument("--output-dir", required=True, type=nonempty_path, help="directory for Stage 0 reports")
    _add_api_key_env_flag(stage0)
    _add_accuracy_bundle_flag(stage0)
    _add_accuracy_stage0_flags(stage0)
    stage0.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_STAGE0_TIMEOUT_SECONDS,
        help="per-request HTTP timeout",
    )

    stage1 = accuracy_sub.add_parser(
        "stage1",
        help="run Stage 1 public battery generations (HLE, IFBench, Omniscience, BFCL, Terminal-Bench 2.1) and score",
    )
    stage1.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL")
    stage1.add_argument("--model", required=True, help="candidate model identifier served at --base-url")
    stage1.add_argument("--output-dir", required=True, type=nonempty_path, help="directory for checkpoints and reports")
    stage1.add_argument(
        "--reference-model",
        default=None,
        help="optional bundled Stage 1 native BF16 reference model id for per-model relative scoring",
    )
    _add_api_key_env_flag(stage1)
    _add_accuracy_bundle_flag(stage1)
    _add_accuracy_stage1_flags(stage1)
    _add_accuracy_judge_flags(stage1)
    stage1.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_STAGE1_TIMEOUT_SECONDS,
        help="per-request HTTP timeout",
    )

    run_all = accuracy_sub.add_parser(
        "run",
        help="run Stage 0 KL probe followed by Stage 1 generation and local scoring",
    )
    run_all.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL")
    run_all.add_argument("--model", required=True, help="candidate model identifier served at --base-url")
    run_all.add_argument("--output-dir", required=True, type=nonempty_path, help="directory for all battery outputs")
    run_all.add_argument(
        "--reference-model",
        default=None,
        help="bundled Stage 0/1 reference model id (required unless --skip-stage0 is passed)",
    )
    run_all.add_argument(
        "--skip-stage0",
        action="store_true",
        default=False,
        help="skip the Stage 0 KL probe and run Stage 1 directly",
    )
    _add_api_key_env_flag(run_all)
    _add_accuracy_bundle_flag(run_all)
    _add_accuracy_stage0_flags(run_all, concurrency_flag="--stage0-concurrency")
    _add_accuracy_stage1_flags(run_all)
    _add_accuracy_judge_flags(run_all)
    run_all.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_STAGE1_TIMEOUT_SECONDS,
        help="per-request HTTP timeout",
    )

    score = accuracy_sub.add_parser(
        "score",
        help="re-score an accuracy output directory (requires judge flags if HLE/Omniscience attempts are unjudged)",
    )
    score.add_argument("output_dir", type=nonempty_path, help="accuracy output directory containing responses.jsonl")
    _add_accuracy_bundle_flag(score)
    score.add_argument(
        "--profile",
        choices=BATTERY_PROFILES,
        default=None,
        help="override the battery profile recorded in stage1_meta.json",
    )
    score.add_argument(
        "--reference-model",
        default=None,
        help="override the bundled Stage 1 reference model id used for relative scoring",
    )
    _add_accuracy_dataset_flags(score)
    _add_accuracy_judge_flags(score)
    score.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_STAGE1_TIMEOUT_SECONDS,
        help="per-request HTTP timeout for LLM judging",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog=PROGRAM_NAME, description=PROGRAM_DESCRIPTION)
    parser.add_argument("--version", action="version", version=VERSION_TEXT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_convert_parser(subparsers)
    _add_run_parser(subparsers)
    _add_tui_parser(subparsers)
    _add_doctor_parser(subparsers)
    _add_deployment_options_parser(subparsers)
    _add_managed_run_parser(subparsers)
    _add_prepare_submission_parser(subparsers)
    _add_submit_parser(subparsers)
    _add_submission_status_parser(subparsers)
    _add_accuracy_parser(subparsers)
    return parser
