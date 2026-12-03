"""Decide which installed runtime can serve one recipe on this host.

A framework is offered only when the host's accelerator, the recipe's declared
support, an installed executable, and the memory a served context needs all
agree. Every refusal carries the local reason that produced it.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import orjson
from pydantic import BaseModel

from agentperf_local.common.identity import sha256_bytes, sha256_file
from agentperf_local.common.json_records import json_record
from agentperf_local.common.json_types import JsonObject
from agentperf_local.deployment.catalog import (
    DeploymentFramework,
    DeviceId,
    ModelCandidate,
    ModelDeployment,
    is_development_build,
    release_version,
)
from agentperf_local.deployment.context_policy import (
    derived_minimum_memory_bytes,
    memory_fits,
    resolve_context_tokens,
)
from agentperf_local.metrics.response import FirstTokenMark
from agentperf_local.provenance.hardware import (
    AcceleratorPlatform,
    HardwareSnapshot,
    accelerator_platform,
    selected_accelerator,
)

# `sglang version` imports torch and initializes CUDA before it can answer: measured at
# 8.5 s from a cold page cache on a DGX Spark, 2.9 s warm. A bound that a cold first run
# trips reports a real 0.5.18 as unreported and refuses the recipe.
FRAMEWORK_VERSION_TIMEOUT_SECONDS = 60.0


MAX_FRAMEWORK_VERSION_CHARACTERS = 160
VERSION_LINE_PREFIX = "version:"
VERSION_NUMBER_PATTERN = re.compile(r"\d+\.\d+")


# A packaged Splash install keeps its runtime beside the `splash` launcher, under
# libexec: a private Python, the HTTP server, and the Metal engine it drives.
# release.json only exists in a packaged install, not in a source checkout.
SPLASH_LIBEXEC_DIRECTORY = "libexec"
SPLASH_RELEASE_FILENAME = "release.json"
SPLASH_PYTHON_PATH = Path("python/bin/python3")
SPLASH_SERVER_PATH = Path("server/server.py")
# Splash 1.2 runs that file as a module of the install root, not as a script.
SPLASH_SERVER_MODULE = ".".join(SPLASH_SERVER_PATH.with_suffix("").parts)
SPLASH_ENGINE_PATH = Path("engine/splash")


type CommandFinder = Callable[[str], str | None]


class FrameworkExecutable(BaseModel, frozen=True):
    """Store one installed framework command without a shell."""

    framework: DeploymentFramework
    command_prefix: tuple[str, ...]
    version_command: tuple[str, ...]
    executable_path: Path
    # The folder a packaged install keeps its runtime in, which a launch command names by placeholder.
    install_root: Path | None = None
    # Variables the command needs beside the caller's environment.
    environment: tuple[tuple[str, str], ...] = ()


class FrameworkOffer(BaseModel, frozen=True):
    """Describe one framework compatible with the detected accelerator."""

    framework: DeploymentFramework
    display_name: str
    accelerator_platform: AcceleratorPlatform
    installed: bool
    available_memory_bytes: int | None
    minimum_memory_bytes: int
    memory_fit: bool | None
    installation_hint: str
    support_note: str

    def to_json(self) -> JsonObject:
        """Return the offer as JSON data."""
        return json_record(self)


class FrameworkIdentity(BaseModel, frozen=True):
    """Identify the executable selected for one managed deployment."""

    version: str
    executable_sha256: str
    fingerprint: str


def first_token_mark(framework: DeploymentFramework | None) -> FirstTokenMark:
    """Return which stream chunk carries the server's first token.

    vLLM, SGLang, and llama.cpp send their first chunk with the first token, and an
    unknown server is treated like them. Splash 1.2.1 does not. It sends its role
    chunk when it admits a request, before prefill (server/backend.py:705-713,
    server/server.py:1389-1404), and empty keepalive chunks while prefill runs. So its
    first token is its first visible output.

    oMLX 0.8.4 sends early chunks too: a keepalive chunk when the stream opens
    (omlx/server.py:3139-3144), then a role chunk before it reads the first engine
    output (omlx/server.py:6767-6777). Its visible output is no better a mark. It holds
    a tool call until the call is complete, and some turns show no output at all. With
    return_progress it sends a prompt_progress chunk that reports the whole prompt
    right before the first engine output (omlx/server.py:2993-3045), on every turn.
    """
    if framework == "omlx":
        return "prompt_progress"
    if framework == "splash":
        return "visible_output"
    return "first_chunk"


def framework_supported(framework: DeploymentFramework, platform: AcceleratorPlatform) -> bool:
    if framework == "llama-cpp":
        return True
    if framework in ("splash", "omlx"):
        return platform == "apple-metal"
    return platform == "nvidia-cuda"


def platform_device_id(platform: AcceleratorPlatform) -> DeviceId:
    if platform == "nvidia-cuda":
        return "nvidia-cuda"
    if platform == "amd-rocm":
        return "amd-rocm"
    return "apple-silicon"


def framework_display_name(framework: DeploymentFramework) -> str:
    """Name one deployment framework the way its project spells it."""
    if framework == "llama-cpp":
        return "llama.cpp"
    if framework == "vllm":
        return "vLLM"
    if framework == "splash":
        return "Splash"
    if framework == "omlx":
        return "oMLX"
    return "SGLang"


def installation_hint(framework: DeploymentFramework) -> str:
    if framework == "llama-cpp":
        return "Install a backend-enabled llama.cpp build that provides llama-server or llama."
    if framework == "vllm":
        return "Install vLLM in the selected CUDA environment."
    if framework == "splash":
        return "Install Splash with `brew install incoai/tap/splash`."
    if framework == "omlx":
        return "Install oMLX with `brew install jundot/omlx/omlx`."
    return "Install SGLang in the selected CUDA environment."


def _support_note(framework: DeploymentFramework, platform: AcceleratorPlatform) -> str:
    if framework == "llama-cpp":
        return "Native GGUF path using the framework's CUDA, HIP, or Metal backend."
    if framework == "splash":
        return "Packed four-bit path with DFlash 2 speculation on Splash's Metal engine; Apple Silicon only."
    if framework == "omlx":
        return "MLX weights path on oMLX's Metal engine; Apple Silicon only."
    if platform == "nvidia-cuda":
        return "Native weights path using the framework's CUDA backend; this path is not offered on ROCm."
    raise ValueError(f"{framework_display_name(framework)} is not supported on this platform")


def available_accelerator_memory(snapshot: HardwareSnapshot, platform: AcceleratorPlatform) -> int | None:
    """Return the memory one managed deployment may use on the selected accelerator.

    A unified-memory accelerator draws on host memory and reports no capacity of its
    own, so the host total is the honest figure. That covers Apple Silicon and NVIDIA's
    coherent-memory parts alike; the platform itself does not decide it.
    """
    del platform
    accelerator = selected_accelerator(snapshot)
    if accelerator.memory_is_unified:
        # An AMD APU can expose a GPU pool smaller than the host's shared memory.
        if accelerator.memory_bytes is not None:
            if snapshot.memory_bytes is None:
                return accelerator.memory_bytes
            return min(accelerator.memory_bytes, snapshot.memory_bytes)
        return snapshot.memory_bytes
    return accelerator.memory_bytes


def find_executable(command: str) -> str | None:
    """Look up shutil.which at call time so tests can patch it after import."""
    return shutil.which(command)


def _resolve_splash_executable(command_finder: CommandFinder) -> FrameworkExecutable | None:
    """Resolve the server inside one packaged Splash install.

    `splash serve` downloads whatever revision the model repository's main branch
    names, into its own model directory. A recipe pins one revision, so the launcher
    starts the install's own server module on the verified snapshot instead. `-P` keeps
    the working directory off the import path and PYTHONPATH names the install root,
    as Splash's own launcher does. The engine binary it drives is what the fingerprint
    hashes.
    """
    launcher = command_finder("splash")
    if launcher is None:
        return None
    install_root = Path(launcher).resolve().parent.parent / SPLASH_LIBEXEC_DIRECTORY
    if not (install_root / SPLASH_RELEASE_FILENAME).is_file():
        return None
    python = install_root / SPLASH_PYTHON_PATH
    server = install_root / SPLASH_SERVER_PATH
    engine = install_root / SPLASH_ENGINE_PATH
    if not (python.is_file() and server.is_file() and engine.is_file()):
        return None
    return FrameworkExecutable(
        framework="splash",
        command_prefix=(str(python), "-u", "-P", "-m", SPLASH_SERVER_MODULE, "--binary", str(engine)),
        version_command=(launcher, "--version"),
        executable_path=engine,
        install_root=install_root,
        environment=(("PYTHONPATH", str(install_root)),),
    )


def resolve_framework_executable(
    framework: DeploymentFramework,
    *,
    command_finder: CommandFinder = find_executable,
) -> FrameworkExecutable | None:
    """Resolve one installed framework without invoking a shell."""
    if framework == "llama-cpp":
        server = command_finder("llama-server")
        if server is not None:
            return FrameworkExecutable(
                framework=framework,
                command_prefix=(server,),
                version_command=(server, "--version"),
                executable_path=Path(server),
            )
        unified = command_finder("llama")
        if unified is not None:
            return FrameworkExecutable(
                framework=framework,
                command_prefix=(unified, "serve"),
                version_command=(unified, "--version"),
                executable_path=Path(unified),
            )
        return None
    if framework == "vllm":
        # vLLM serves through `vllm serve` and answers `vllm --version` on a zero exit.
        vllm = command_finder("vllm")
        if vllm is not None:
            return FrameworkExecutable(
                framework=framework,
                command_prefix=(vllm, "serve"),
                version_command=(vllm, "--version"),
                executable_path=Path(vllm),
            )
        # Fall back to the module the managed interpreter imports, the way SGLang does.
        if importlib.util.find_spec("vllm") is None:
            return None
        return FrameworkExecutable(
            framework=framework,
            command_prefix=(sys.executable, "-m", "vllm", "serve"),
            version_command=(sys.executable, "-c", "import vllm; print(vllm.__version__)"),
            executable_path=Path(sys.executable),
        )
    if framework == "splash":
        return _resolve_splash_executable(command_finder)
    if framework == "omlx":
        # `omlx serve` runs the server in the foreground; `omlx start` would hand it to a background service.
        omlx = command_finder("omlx")
        if omlx is None:
            return None
        return FrameworkExecutable(
            framework=framework,
            command_prefix=(omlx, "serve"),
            version_command=(omlx, "--version"),
            executable_path=Path(omlx),
        )
    executable = command_finder("sglang")
    if executable is not None:
        return FrameworkExecutable(
            framework=framework,
            # The SGLang CLI reports its version through a subcommand; --version exits
            # non-zero, which would record every SGLang run as an unreported version.
            command_prefix=(executable, "serve"),
            version_command=(executable, "version"),
            executable_path=Path(executable),
        )
    if importlib.util.find_spec("sglang") is None:
        return None
    return FrameworkExecutable(
        framework=framework,
        command_prefix=(sys.executable, "-m", "sglang.launch_server"),
        # `python -m sglang.version` prints only a RuntimeWarning, so the attribute is read.
        version_command=(sys.executable, "-c", "import sglang; print(sglang.__version__)"),
        executable_path=Path(sys.executable),
    )


def framework_offers(
    snapshot: HardwareSnapshot,
    candidate: ModelCandidate,
    context_tokens: int | None = None,
    *,
    command_finder: CommandFinder = find_executable,
) -> tuple[FrameworkOffer, ...]:
    """Return compatible frameworks in the model's canonical order.

    The memory requirement scales with the requested context; the default is the
    recipe's full benchmark context.
    """
    deployment = candidate.deployment
    platform = accelerator_platform(snapshot)
    minimum_memory_bytes = derived_minimum_memory_bytes(deployment, resolve_context_tokens(deployment, context_tokens))
    platform_device = platform_device_id(platform)
    available_memory_bytes = available_accelerator_memory(snapshot, platform)
    memory_fit = None if available_memory_bytes is None else memory_fits(available_memory_bytes, minimum_memory_bytes)
    offers: list[FrameworkOffer] = []
    candidate_devices = frozenset(candidate.devices)
    for framework in deployment.frameworks:
        if platform_device not in candidate_devices:
            continue
        if not framework_supported(framework, platform):
            continue
        offers.append(
            FrameworkOffer(
                framework=framework,
                display_name=framework_display_name(framework),
                accelerator_platform=platform,
                installed=resolve_framework_executable(framework, command_finder=command_finder) is not None,
                available_memory_bytes=available_memory_bytes,
                minimum_memory_bytes=minimum_memory_bytes,
                memory_fit=memory_fit,
                installation_hint=installation_hint(framework),
                support_note=_support_note(framework, platform),
            )
        )
    return tuple(offers)


def _version_line(lines: tuple[str, ...]) -> str | None:
    """Pick the line that states the version.

    A CUDA build of llama.cpp prints its devices before its "version:" line, and other
    runtimes may log before the bare version, so the first line is only the last resort.
    """
    for line in lines:
        if line.lower().startswith(VERSION_LINE_PREFIX):
            return line
    return next((line for line in lines if VERSION_NUMBER_PATTERN.search(line)), lines[0] if lines else None)


def _safe_version(encoded: bytes) -> str:
    lines = tuple(line.strip() for line in encoded.decode("utf-8", errors="replace").splitlines() if line.strip())
    version = _version_line(lines)
    if (
        version is None
        or len(version) > MAX_FRAMEWORK_VERSION_CHARACTERS
        or not version.isascii()
        or not version.isprintable()
    ):
        return "unreported"
    return version


def framework_identity(executable: FrameworkExecutable) -> FrameworkIdentity:
    try:
        completed = subprocess.run(
            executable.version_command,
            check=False,
            capture_output=True,
            timeout=FRAMEWORK_VERSION_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        # Distinct from "unreported": the runtime exists and may be the pinned release,
        # it just did not answer in time. The gate names this so the fix is obvious.
        version = "unreported (version check timed out)"
    except OSError:
        version = "unreported"
    else:
        # Some runtimes print their version on stdout, and llama.cpp prints it on stderr.
        output = completed.stdout + completed.stderr
        version = _safe_version(output) if completed.returncode == 0 else "unreported"
    try:
        executable_sha256 = sha256_file(executable.executable_path)
    except OSError as error:
        raise ValueError("managed framework executable could not be fingerprinted") from error
    fingerprint = sha256_bytes(orjson.dumps([executable.framework, version, executable_sha256]))
    return FrameworkIdentity(version=version, executable_sha256=executable_sha256, fingerprint=fingerprint)


RUNTIME_VERSION_PATTERN = re.compile(r"(\d+)\.(\d+)\.(\d+)")


# llama-server reports its build as "version: 0.6.0-dev (build 11583, commit 988015788)",
# and before its 0.x versions as "version: 6890 (c1d0e7a00)".
_LLAMA_CPP_BUILD_PATTERNS = (re.compile(r"\(build (\d+),"), re.compile(r"^version: (\d+) \("))


def _llama_cpp_build(version: str) -> int | None:
    """Return the build number a llama.cpp version line reports, or None when it names none."""
    for pattern in _LLAMA_CPP_BUILD_PATTERNS:
        match = pattern.search(version)
        if match is not None:
            return int(match.group(1))
    return None


def _require_llama_cpp_build(minimum_build: int, version: str) -> None:
    """Refuse a llama.cpp older than the recipe's minimum build, or one that reports no build."""
    build = _llama_cpp_build(version)
    if build is None:
        raise ValueError(
            f"this recipe needs llama.cpp build {minimum_build} or newer, and the installed llama.cpp "
            f"did not report a build number ({version})"
        )
    if build < minimum_build:
        # A source build cloned without its history counts its commits from the clone, so it reports build 1.
        raise ValueError(
            f"this recipe needs llama.cpp build {minimum_build} or newer, but build {build} is installed; "
            "install a newer release (a build from source needs its full git history to report its build number)"
        )


class InstalledRuntime(BaseModel, frozen=True):
    """Pair the installed framework command with the identity it reported."""

    executable: FrameworkExecutable
    identity: FrameworkIdentity


def require_installed_runtime(
    deployment: ModelDeployment,
    framework: DeploymentFramework,
    *,
    command_finder: CommandFinder = find_executable,
) -> InstalledRuntime:
    """Return the installed runtime. Raise when it is missing or the recipe does not support it."""
    executable = resolve_framework_executable(framework, command_finder=command_finder)
    if executable is None:
        raise ValueError(installation_hint(framework))
    identity = framework_identity(executable)
    require_supported_runtime(deployment, identity, framework)
    return InstalledRuntime(executable=executable, identity=identity)


def require_supported_runtime(
    deployment: ModelDeployment, runtime: FrameworkIdentity, framework: DeploymentFramework
) -> None:
    """Refuse any runtime other than the one release or build this recipe is verified against.

    A runtime can load the pinned weights, report the right context, and report its GPU
    backend while generating nonsense. No later check reads generated text, so the only
    place to catch it is here, before a replay produces a plausible-looking number. Each
    profile names the runtime version that produced its verified behavior.
    """
    if framework == "llama-cpp" and deployment.llama_cpp is not None and deployment.llama_cpp.minimum_build is not None:
        _require_llama_cpp_build(deployment.llama_cpp.minimum_build, runtime.version)
    required = deployment.runtime_version_for(framework)
    if required is None:
        return
    if is_development_build(required):
        # A development build has no release to compare against, so only the exact build is served.
        if runtime.version != required:
            raise ValueError(
                f"this recipe is verified against the {framework} development build {required}, "
                f"but the installed {framework} reports {runtime.version}"
            )
        return
    match = RUNTIME_VERSION_PATTERN.search(runtime.version)
    if match is None:
        raise ValueError(
            f"this recipe is verified against {framework} {required}, and the installed "
            f"{framework} did not report a version it can be compared against ({runtime.version})"
        )
    found = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if found != release_version(required, "runtime_version"):
        installed = ".".join(str(part) for part in found)
        raise ValueError(f"this recipe is verified against {framework} {required}, but {installed} is installed")
