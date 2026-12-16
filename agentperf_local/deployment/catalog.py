"""Load the recipe folder into typed catalog records."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt, ValidationInfo, field_validator, model_validator

from agentperf_local.common.durable_files import read_bounded_file
from agentperf_local.common.identity import is_git_commit, sha256_bytes, validate_identifier
from agentperf_local.common.json_types import JsonObject, normalize_json_object
from agentperf_local.common.models import read_object
from agentperf_local.common.package_paths import PACKAGE_DATA_ROOT, PACKAGE_ROOT
from agentperf_local.provenance.benchmark import BENCHMARK_CONTEXT_TOKENS
from agentperf_local.submission.contract import MODEL_RELEASE_SLUG_PATTERN

MAX_LABEL_CHARACTERS = 160
MAX_RECIPE_BYTES = 262_144
MAX_RECIPES = 512
MAX_DEPLOYMENT_ARTIFACTS = 512
MAX_ARTIFACT_PATH_CHARACTERS = 255
HF_REVISION_HEX_DIGITS = 40
SHA256_HEX_DIGITS = 64
REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
# The Artificial Analysis model_releases.slug of the recipe's base model, such as qwen3-8-27b.
MODEL_RELEASE_SLUG = re.compile(MODEL_RELEASE_SLUG_PATTERN)
RELEASE_VERSION_PARTS = 3
# A development build is pinned by its exact version string, such as 0.1.dev20073+g8e685d198
# or 0.34.1rc1.dev353+g94e09ea83: a base version, an optional release candidate, a commit
# count, and the abbreviated commit it was built from. A build from a modified checkout also
# carries the date setuptools-scm gives it, such as 0.1.dev21830+g8244d1c44.d20261015. Other
# forms are refused until a recipe needs one.
DEVELOPMENT_BUILD_PATTERN = re.compile(r"^\d+\.\d+(?:\.\d+(?:rc\d+)?)?\.dev\d+\+g[0-9a-f]{7,40}(?:\.d\d{8})?$")
PLE_TABLE_MEMORY_VARIABLE = "VLLM_PLE_TABLE_MEMORY"
PLE_TABLE_ON_DISK = "disk"
ARTIFACT_PATH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9._+-]*[A-Za-z0-9_])?$")
# Recipes live at recipes/<model_release_slug>/<hardware>/<profile_id>.yaml.
# libyaml's loader parses the recipes about four times faster; the pure-Python one is the fallback.
_YAML_SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
RECIPE_SUFFIX = ".yaml"
RECIPES_README = "README.md"
# A wheel carries a copy of the repository's recipes/ folder inside the package. A
# source checkout has no copy, so it reads the folder at the repository root.
_PACKAGED_RECIPES_ROOT = PACKAGE_DATA_ROOT / "recipes"
BUNDLED_RECIPES_ROOT = _PACKAGED_RECIPES_ROOT if _PACKAGED_RECIPES_ROOT.is_dir() else PACKAGE_ROOT.parent / "recipes"
BUNDLED_RECIPES_DIGEST = "sha256:35068f79e28c9d22827556d2dc675330ef9248bd6ef24511996c605cda677304"

type ToolCallParser = Literal["gemma4", "glm45", "gpt-oss", "inkling", "lfm2", "qwen3_coder", "qwen3_xml"]
type ReasoningParser = Literal["gemma4", "gpt-oss", "inkling", "nemotron_v3", "qwen3"]
type ThinkingPolicy = Literal["disabled", "enabled", "enabled-medium-candidate"]
type SpeculationPolicy = Literal[
    "disabled-target-only-baseline",
    "enabled-mtp-self-draft",
    "enabled-mtp-external-draft",
    "enabled-dflash-external-draft",
    "enabled-dflash-draft",
    "enabled-dspark-external-draft",
    "enabled-dspark-draft",
    "enabled-vllm-external-draft",
]
type DeviceId = Literal["nvidia-cuda", "amd-rocm", "apple-silicon"]
type DeploymentFramework = Literal["llama-cpp", "sglang", "vllm", "splash", "omlx"]
type ArtifactKind = Literal["gguf-single-file", "gguf-file-set", "safetensors-repository", "splash-package"]
type LlamaCppBackend = Literal["rocm", "vulkan", "metal"]
type LlamaCppLoadMode = Literal["none", "mmap"]
# The GGUF tensor types convert_hf_to_gguf.py writes that a draft recipe may ask for.
type LlamaCppConversionType = Literal["bf16", "f16", "q8_0"]
# How llama.cpp serves tensors it reads on demand. Both modes serve the rows of a
# per-layer-embedding table with explicit reads from disk, so the table is never resident.
# The pwilkin strix-halo fork calls this mode "on-direct"; ggml-org/llama.cpp#29030 calls it "on".
type LlamaCppLazyMode = Literal["on", "on-direct"]
LLAMA_CPP_BACKENDS: tuple[LlamaCppBackend, ...] = ("rocm", "vulkan", "metal")
LLAMA_CPP_LOAD_MODES: tuple[LlamaCppLoadMode, ...] = ("none", "mmap")
LLAMA_CPP_LAZY_MODES: tuple[LlamaCppLazyMode, ...] = ("on", "on-direct")
# Which fused-expert kernel serves a mixture-of-experts recipe. SGLang picks one from
# the device when this is unset, and its choice is not always implemented for the
# recipe's quantization, so a recipe that needs a particular kernel names it.
type MoeRunnerBackend = Literal["flashinfer_cutlass"]

DEPLOYMENT_FRAMEWORK_ORDER: tuple[DeploymentFramework, ...] = ("llama-cpp", "sglang", "vllm", "splash", "omlx")
DEVICE_IDS: tuple[DeviceId, ...] = ("nvidia-cuda", "amd-rocm", "apple-silicon")
MOE_RUNNER_BACKENDS: tuple[MoeRunnerBackend, ...] = ("flashinfer_cutlass",)
REASONING_PARSERS: tuple[ReasoningParser, ...] = ("gemma4", "gpt-oss", "inkling", "nemotron_v3", "qwen3")
THINKING_POLICIES: tuple[ThinkingPolicy, ...] = ("disabled", "enabled", "enabled-medium-candidate")
# The speculative decoding method each policy uses; the target-only baseline uses none.
SPECULATION_METHODS: dict[SpeculationPolicy, str | None] = {
    "disabled-target-only-baseline": None,
    "enabled-mtp-self-draft": "MTP",
    "enabled-mtp-external-draft": "MTP",
    "enabled-dflash-external-draft": "DFlash",
    "enabled-dflash-draft": "DFlash",
    "enabled-dspark-external-draft": "DSpark",
    "enabled-dspark-draft": "DSpark",
    "enabled-vllm-external-draft": "Draft model",
}
SPECULATION_POLICIES: tuple[SpeculationPolicy, ...] = (
    "disabled-target-only-baseline",
    "enabled-mtp-self-draft",
    "enabled-mtp-external-draft",
    "enabled-dflash-external-draft",
    "enabled-dflash-draft",
    "enabled-dspark-external-draft",
    "enabled-dspark-draft",
    "enabled-vllm-external-draft",
)
TOOL_CALL_PARSERS: tuple[ToolCallParser, ...] = (
    "gemma4",
    "glm45",
    "gpt-oss",
    "inkling",
    "lfm2",
    "qwen3_coder",
    "qwen3_xml",
)
ARTIFACT_KINDS: tuple[ArtifactKind, ...] = (
    "gguf-single-file",
    "gguf-file-set",
    "safetensors-repository",
    "splash-package",
)
# A weights repository is only servable when the runtime can read the model shape
# and the tokenizer beside the tensors.
REQUIRED_REPOSITORY_FILES: tuple[str, ...] = ("config.json", "tokenizer.json")
# Splash serves a package from its target, draft, and tokenizer directories, and checks
# every packed file against the manifest beside them.
REQUIRED_SPLASH_PACKAGE_FILES: tuple[str, ...] = ("manifest.json", "tokenizer/tokenizer.json")
SPLASH_PACKAGE_DIRECTORIES: tuple[str, ...] = ("target", "draft", "tokenizer")


def _revision(value: str, field: str) -> str:
    if len(value) != HF_REVISION_HEX_DIGITS or value != value.lower():
        raise ValueError(f"{field} must be 40 lowercase hexadecimal digits")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{field} must be 40 lowercase hexadecimal digits")
    return value


def _sha256(value: str, field: str) -> str:
    if len(value) != SHA256_HEX_DIGITS or value != value.lower():
        raise ValueError(f"{field} must be 64 lowercase hexadecimal digits")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{field} must be 64 lowercase hexadecimal digits")
    return value


def release_version(value: str, field: str) -> tuple[int, int, int]:
    """Read one three-part release version as comparable numbers."""
    parts = value.split(".")
    if len(parts) != RELEASE_VERSION_PARTS or not all(part.isdigit() for part in parts):
        raise ValueError(f"{field} must be a three-part release version such as 0.5.18")
    major, minor, patch = (int(part) for part in parts)
    return major, minor, patch


def is_development_build(value: str) -> bool:
    """Return whether a runtime pin names one exact development build instead of a release."""
    return DEVELOPMENT_BUILD_PATTERN.fullmatch(value) is not None


def _pairs_without_object(value: object, info: ValidationInfo, field: str) -> object:
    """Handle a pairs field whose input is not a JSON object.

    A recipe writes the field as an object, or leaves it out or null for no pairs.
    Any other JSON value is an error. A Python caller passes the pairs itself.
    """
    if value is None:
        return ()
    if info.mode == "json":
        raise ValueError(f"{field} must be an object or null")
    return value


def _framework_rank(name: object) -> int:
    """Return a framework's canonical position; an unknown name sorts last and fails validation."""
    for rank, framework in enumerate(DEPLOYMENT_FRAMEWORK_ORDER):
        if name == framework:
            return rank
    return len(DEPLOYMENT_FRAMEWORK_ORDER)


def validate_artifact_path(value: str, field: str) -> str:
    """Require one relative repository path that can never escape the model cache."""
    if not value or len(value) > MAX_ARTIFACT_PATH_CHARACTERS:
        raise ValueError(f"{field} must be a short repository path")
    segments = value.split("/")
    if any(ARTIFACT_PATH_SEGMENT_PATTERN.fullmatch(segment) is None for segment in segments):
        raise ValueError(f"{field} must be a relative path of plain name segments")
    return value


class DeploymentArtifact(BaseModel, frozen=True):
    """Pin one file of a managed deployment by path, digest, and size."""

    filename: str
    sha256: str
    size_bytes: NonNegativeInt
    source_repository: str | None = None
    source_revision: str | None = None

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require a relative path with an exact digest and a non-negative size."""
        validate_artifact_path(self.filename, "artifact.filename")
        _sha256(self.sha256, "artifact.sha256")
        if (self.source_repository is None) != (self.source_revision is None):
            raise ValueError("artifact source_repository and source_revision must be set together")
        if self.source_repository is not None:
            if REPOSITORY_PATTERN.fullmatch(self.source_repository) is None:
                raise ValueError("artifact.source_repository must contain one owner and repository name")
            if self.source_revision is None:
                raise ValueError("artifact.source_revision must be set with source_repository")
            _revision(self.source_revision, "artifact.source_revision")
        return self


class LlamaCppDraftConversion(BaseModel, frozen=True):
    """Pin a draft model that llama.cpp's own converter turns into GGUF at deployment.

    A draft published only as safetensors has no GGUF to pin, and the converted bytes
    differ from one machine to the next. So the recipe pins the converter's inputs and
    the llama.cpp commit whose converter runs, and the GGUF itself is not pinned.
    """

    # The llama.cpp commit whose convert_hf_to_gguf.py and requirements run.
    converter_commit: str
    outtype: LlamaCppConversionType
    # The name the converted draft is written under, such as Ling-3.0-flash-DSpark-bf16.gguf.
    output_filename: str
    # The draft repository's config and tensors, all from one repository and revision.
    model_files: Annotated[tuple[DeploymentArtifact, ...], Field(min_length=1)]
    # The target model's tokenizer and config, which the converter copies into the draft.
    tokenizer_files: Annotated[tuple[DeploymentArtifact, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require one pinned source repository per file group and the files the converter reads."""
        if not is_git_commit(self.converter_commit):
            raise ValueError("draft_conversion.converter_commit must be one full, lowercase git commit")
        validate_artifact_path(self.output_filename, "draft_conversion.output_filename")
        if not self.output_filename.endswith(".gguf"):
            raise ValueError("draft_conversion.output_filename must name a .gguf file")
        for files, field, required in (
            (self.model_files, "model_files", ("config.json",)),
            (self.tokenizer_files, "tokenizer_files", ("config.json", "tokenizer.json")),
        ):
            sources = {(artifact.source_repository, artifact.source_revision) for artifact in files}
            if len(sources) != 1 or None in next(iter(sources)):
                raise ValueError(f"draft_conversion.{field} must come from one pinned source repository and revision")
            filenames = tuple(artifact.filename for artifact in files)
            if len(set(filenames)) != len(filenames) or filenames != tuple(sorted(filenames)):
                raise ValueError(f"draft_conversion.{field} filenames must be unique and sorted")
            missing = tuple(name for name in required if name not in filenames)
            if missing:
                raise ValueError(f"draft_conversion.{field} must pin {', '.join(missing)}")
        if not any(artifact.filename.endswith(".safetensors") for artifact in self.model_files):
            raise ValueError("draft_conversion.model_files must pin at least one safetensors file")
        return self

    @property
    def source_files(self) -> tuple[DeploymentArtifact, ...]:
        """Return every pinned file the converter reads."""
        return (*self.model_files, *self.tokenizer_files)


class LlamaCppLaunch(BaseModel, frozen=True):
    """Pin llama.cpp loading, batching, and speculative decoding."""

    batch_size: int
    ubatch_size: int
    # A target-only recipe drafts nothing, so it leaves the draft depth out.
    speculative_tokens: PositiveInt | None = None
    draft_model_filename: str | None = None
    target_backend_sampling: bool
    draft_backend_sampling: bool
    backend: LlamaCppBackend | None = None
    load_mode: LlamaCppLoadMode | None = None
    lazy_mode: LlamaCppLazyMode | None = None
    threads: PositiveInt | None = None
    flash_attention: bool = False
    disable_fit: bool = False
    cache_ram_mib: int | None = None
    # How many recurrent-state checkpoints llama.cpp keeps per slot. A checkpoint also
    # copies an external draft's KV cache, so a draft recipe caps them to bound memory.
    context_checkpoints: PositiveInt | None = None
    # A draft converted from safetensors at deployment, in place of a pinned draft GGUF.
    draft_conversion: LlamaCppDraftConversion | None = None
    # The oldest llama.cpp build this recipe is known to work on. llama.cpp ships builds
    # too often to pin one, but an older build can serve a recipe badly without failing.
    minimum_build: PositiveInt | None = None

    @field_validator("flash_attention", "disable_fit", mode="before")
    @classmethod
    def _null_is_off(cls, value: object) -> object:
        """Read a null switch as off, as a recipe may write it."""
        return False if value is None else value

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require usable batch sizes."""
        if min(self.batch_size, self.ubatch_size) <= 0:
            raise ValueError("llama.cpp batch sizes must be positive")
        if self.ubatch_size > self.batch_size:
            raise ValueError("llama.cpp ubatch_size must not exceed batch_size")
        if self.draft_model_filename is not None:
            validate_artifact_path(self.draft_model_filename, "llama_cpp.draft_model_filename")
        if self.backend is not None and self.backend not in LLAMA_CPP_BACKENDS:
            raise ValueError("llama.cpp backend must be rocm, vulkan, or metal")
        if self.load_mode is not None and self.load_mode not in LLAMA_CPP_LOAD_MODES:
            raise ValueError("llama.cpp load_mode must be none or mmap")
        if self.lazy_mode is not None and self.lazy_mode not in LLAMA_CPP_LAZY_MODES:
            raise ValueError("llama.cpp lazy_mode must be on or on-direct")
        if self.cache_ram_mib is not None and self.cache_ram_mib < 0:
            raise ValueError("llama.cpp cache_ram_mib must be non-negative")
        if self.draft_model_filename is not None and self.draft_conversion is not None:
            raise ValueError("a llama.cpp draft is either a pinned GGUF or a conversion, not both")
        return self

    @property
    def uses_draft_model(self) -> bool:
        """Return whether llama.cpp is given a separate draft model file."""
        return self.draft_model_filename is not None or self.draft_conversion is not None

    @property
    def backend_device(self) -> str | None:
        """Name the first device in the requested backend."""
        if self.backend == "rocm":
            return "ROCm0"
        if self.backend == "vulkan":
            return "Vulkan0"
        if self.backend == "metal":
            return "MTL0"
        return None


class VllmLaunch(BaseModel, frozen=True):
    """Pin extra vLLM arguments and environment variables for one recipe."""

    arguments: tuple[str, ...]
    environment: tuple[tuple[str, str], ...] = ()

    @field_validator("environment", mode="before")
    @classmethod
    def _environment_pairs(cls, value: object, info: ValidationInfo) -> object:
        """Read the recipe's name-to-value object as pairs sorted by name."""
        if isinstance(value, dict):
            return tuple(sorted(value.items()))
        return _pairs_without_object(value, info, "deployment.vllm.environment")

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require stable arguments and a unique sorted environment."""
        if not self.arguments or any(not argument or not argument.isprintable() for argument in self.arguments):
            raise ValueError("vLLM arguments must be non-empty printable text")
        names = tuple(name for name, _ in self.environment)
        if len(set(names)) != len(names) or names != tuple(sorted(names)):
            raise ValueError("vLLM environment names must be unique and sorted")
        for name, value in self.environment:
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", name) is None or not value or not value.isprintable():
                raise ValueError("vLLM environment must use uppercase names and printable values")
        return self

    @property
    def reads_ple_table_from_disk(self) -> bool:
        """Return whether vLLM reads per-layer-embedding rows from the checkpoint files.

        With VLLM_PLE_TABLE_MEMORY=disk, vLLM reads the rows it needs on each step and
        holds no copy of the table.
        """
        return (PLE_TABLE_MEMORY_VARIABLE, PLE_TABLE_ON_DISK) in self.environment


class DeploymentMemory(BaseModel, frozen=True):
    """Describe how one model's resident memory grows with the served context.

    A recipe stores the attention shape rather than a single opaque number, so the
    memory floor can be computed for any context.
    """

    # Full and sliding layers can hold different head shapes: a Gemma 4 global layer
    # keeps one or two wide heads while its sliding layers keep eight narrow ones, so
    # one shape for both classes would misprice the cache by several gigabytes.
    full_attention_layers: NonNegativeInt
    full_kv_heads: NonNegativeInt
    full_kv_head_dimension: NonNegativeInt
    sliding_attention_layers: NonNegativeInt
    sliding_kv_heads: NonNegativeInt
    sliding_kv_head_dimension: NonNegativeInt
    # Tokens each sliding-attention layer keeps. This is the runtime's choice, not
    # only the model's window: llama.cpp pads the window, while SGLang sizes a share
    # of the token pool, so the pinned value is read from the runtime.
    sliding_cached_tokens: NonNegativeInt
    kv_bytes_per_scalar: PositiveInt
    recurrent_state_slots: NonNegativeInt
    constant_state_bytes: NonNegativeInt
    runtime_overhead_bytes: int
    # Artifact bytes the runtime reads from disk on demand and never holds resident,
    # such as a per-layer-embedding table served by llama.cpp lazy reads or by vLLM
    # with VLLM_PLE_TABLE_MEMORY=disk. The memory floor leaves them out.
    lazy_read_bytes: NonNegativeInt = 0

    @field_validator("lazy_read_bytes", mode="before")
    @classmethod
    def _null_is_zero(cls, value: object) -> object:
        """Read a null lazy byte count as zero, as a recipe may write it."""
        return 0 if value is None else value

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require an attention shape that can hold a cache."""
        if self.full_attention_layers < 0 or self.sliding_attention_layers < 0:
            raise ValueError("attention layer counts must not be negative")
        if self.full_attention_layers + self.sliding_attention_layers <= 0:
            raise ValueError("a managed recipe must have at least one attention layer")
        for layers, heads, dimension, name in (
            (self.full_attention_layers, self.full_kv_heads, self.full_kv_head_dimension, "full"),
            (self.sliding_attention_layers, self.sliding_kv_heads, self.sliding_kv_head_dimension, "sliding"),
        ):
            if layers > 0 and min(heads, dimension) <= 0:
                raise ValueError(f"{name}-attention layers need a positive KV head shape")
            if layers == 0 and (heads or dimension):
                raise ValueError(f"a recipe without {name} attention must not declare its head shape")
        if self.sliding_attention_layers > 0 and self.sliding_cached_tokens <= 0:
            raise ValueError("sliding attention layers must cache a positive number of tokens")
        if self.sliding_attention_layers == 0 and self.sliding_cached_tokens != 0:
            raise ValueError("a recipe without sliding attention must not cache sliding tokens")
        if self.constant_state_bytes < 0 or self.runtime_overhead_bytes <= 0:
            raise ValueError("memory reserves must be non-negative and the runtime overhead positive")
        if (self.recurrent_state_slots > 0) != (self.constant_state_bytes > 0):
            raise ValueError("recurrent state slots and constant state bytes must both be set or both be zero")
        return self


class ModelDeployment(BaseModel, frozen=True):
    """Describe one exact managed model artifact set and its runtimes."""

    artifact_kind: ArtifactKind
    artifacts: tuple[DeploymentArtifact, ...]
    context_tokens: int
    frameworks: tuple[DeploymentFramework, ...]
    memory: DeploymentMemory
    # The release each framework is verified against, keyed by framework in canonical
    # order. A runtime can load a checkpoint, pass every startup check, and still emit
    # nonsense, and nothing downstream reads generated text, so the launcher serves the
    # named version and refuses every other. A framework with no comparable release
    # (llama.cpp) is simply absent from the map.
    runtime_versions: tuple[tuple[DeploymentFramework, str], ...] = ()
    # The fused-expert kernel this recipe is served with, or None when it has no
    # mixture-of-experts layers or the runtime's own choice is known to serve it.
    moe_runner_backend: MoeRunnerBackend | None = None
    model_filename: str | None = None
    llama_cpp: LlamaCppLaunch | None = None
    vllm: VllmLaunch | None = None

    @field_validator("runtime_versions", mode="before")
    @classmethod
    def _runtime_version_pairs(cls, value: object, info: ValidationInfo) -> object:
        """Read the recipe's framework-to-version object as pairs in canonical framework order."""
        if isinstance(value, dict):
            return tuple(sorted(value.items(), key=lambda pair: _framework_rank(pair[0])))
        return _pairs_without_object(value, info, "deployment.runtime_versions")

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require one complete pinned recipe the managed launcher can serve."""
        if not self.artifacts or len(self.artifacts) > MAX_DEPLOYMENT_ARTIFACTS:
            raise ValueError("a managed deployment must pin between one and 512 files")
        filenames = tuple(artifact.filename for artifact in self.artifacts)
        if len(set(filenames)) != len(filenames) or filenames != tuple(sorted(filenames)):
            raise ValueError("managed artifact filenames must be unique and sorted")
        if self.artifact_kind in ("gguf-single-file", "gguf-file-set"):
            if self.artifact_kind == "gguf-single-file" and len(self.artifacts) != 1:
                raise ValueError("a GGUF recipe must pin exactly one .gguf file")
            if not all(filename.endswith(".gguf") for filename in filenames):
                raise ValueError("a GGUF recipe must pin only .gguf files")
            if self.frameworks != ("llama-cpp",):
                raise ValueError("a GGUF recipe is served by llama.cpp alone")
            if self.artifact_kind == "gguf-file-set" and self.model_filename is None:
                raise ValueError("a multi-file GGUF recipe must name its pinned target model file")
            if self.model_filename is not None and self.model_filename not in filenames:
                raise ValueError("a GGUF recipe must name its pinned target model file")
            if self.vllm is not None:
                raise ValueError("a GGUF recipe must not carry vLLM launch settings")
        elif self.artifact_kind == "splash-package":
            missing = tuple(name for name in REQUIRED_SPLASH_PACKAGE_FILES if name not in filenames)
            if missing:
                raise ValueError(f"a Splash package recipe must pin {', '.join(missing)}")
            for directory in SPLASH_PACKAGE_DIRECTORIES:
                if not any(filename.startswith(f"{directory}/") for filename in filenames):
                    raise ValueError(f"a Splash package recipe must pin files under {directory}/")
            if self.frameworks != ("splash",):
                raise ValueError("a Splash package is served by Splash alone")
            if self.model_filename is not None or self.llama_cpp is not None or self.vllm is not None:
                raise ValueError("a Splash package recipe must not carry another runtime's launch settings")
        else:
            missing = tuple(name for name in REQUIRED_REPOSITORY_FILES if name not in filenames)
            if missing:
                raise ValueError(f"a weights recipe must pin {', '.join(missing)}")
            if not any(name.endswith(".safetensors") for name in filenames):
                raise ValueError("a weights recipe must pin at least one safetensors file")
            if "llama-cpp" in self.frameworks or "splash" in self.frameworks:
                raise ValueError("llama.cpp and Splash do not serve a safetensors weights repository")
            # oMLX reads MLX-format weights, which the CUDA runtimes cannot load, and they cannot read its.
            if "omlx" in self.frameworks and (self.frameworks != ("omlx",) or self.vllm is not None):
                raise ValueError("an MLX weights recipe is served by oMLX alone")
            if self.model_filename is not None or self.llama_cpp is not None:
                raise ValueError("a weights recipe must not carry llama.cpp file or launch settings")
        if self.context_tokens != BENCHMARK_CONTEXT_TOKENS:
            raise ValueError(f"context_tokens must be {BENCHMARK_CONTEXT_TOKENS}")
        if self.memory.lazy_read_bytes > self.artifact_size_bytes:
            raise ValueError("lazy_read_bytes must not exceed the model artifacts")
        llama_cpp_reads_lazily = self.llama_cpp is not None and self.llama_cpp.lazy_mode is not None
        vllm_reads_lazily = self.vllm is not None and self.vllm.reads_ple_table_from_disk
        if self.memory.lazy_read_bytes and not (llama_cpp_reads_lazily or vllm_reads_lazily):
            raise ValueError(
                "only a llama.cpp recipe with a lazy_mode or a vLLM recipe with VLLM_PLE_TABLE_MEMORY=disk "
                "can read artifact bytes on demand"
            )
        if not self.frameworks:
            raise ValueError("a managed recipe must name at least one framework")
        expected_order = tuple(framework for framework in DEPLOYMENT_FRAMEWORK_ORDER if framework in self.frameworks)
        if len(set(self.frameworks)) != len(self.frameworks) or self.frameworks != expected_order:
            raise ValueError("managed frameworks must be unique and use canonical order")
        pinned_frameworks = tuple(name for name, _ in self.runtime_versions)
        if pinned_frameworks != tuple(name for name in DEPLOYMENT_FRAMEWORK_ORDER if name in pinned_frameworks):
            raise ValueError("runtime_versions must name each framework once, in canonical order")
        for name, version in self.runtime_versions:
            if name not in self.frameworks:
                raise ValueError(f"runtime_versions names {name}, which this recipe does not serve")
            if name == "llama-cpp":
                raise ValueError("llama.cpp publishes no comparable release version to pin")
            if not is_development_build(version):
                release_version(version, "runtime_versions")
        if self.moe_runner_backend is not None and "sglang" not in self.frameworks:
            raise ValueError("only an SGLang recipe can name a fused-expert kernel")
        if self.llama_cpp is not None:
            if "llama-cpp" not in self.frameworks:
                raise ValueError("only a llama.cpp recipe can name llama.cpp launch settings")
            draft_filename = self.llama_cpp.draft_model_filename
            if draft_filename is not None and draft_filename not in filenames:
                raise ValueError("llama.cpp draft_model_filename must name a pinned artifact")
        if self.vllm is not None and "vllm" not in self.frameworks:
            raise ValueError("only a vLLM recipe can name vLLM launch settings")
        return self

    @property
    def artifact_size_bytes(self) -> int:
        """Return the bytes every pinned file of this recipe occupies together.

        A converted draft's sources count, so its tensors count toward the memory floor.
        """
        conversion = self.draft_conversion
        sources = conversion.source_files if conversion is not None else ()
        return sum(artifact.size_bytes for artifact in (*self.artifacts, *sources))

    @property
    def draft_conversion(self) -> LlamaCppDraftConversion | None:
        """Return the llama.cpp draft this recipe converts at deployment, if any."""
        return self.llama_cpp.draft_conversion if self.llama_cpp is not None else None

    @property
    def resident_artifact_bytes(self) -> int:
        """Return the artifact bytes the served model holds in memory."""
        return self.artifact_size_bytes - self.memory.lazy_read_bytes

    @property
    def target_model_filename(self) -> str | None:
        """Return the GGUF target filename, including the single-file default."""
        if self.model_filename is not None:
            return self.model_filename
        if self.artifact_kind == "gguf-single-file":
            return self.artifacts[0].filename
        return None

    def runtime_version_for(self, framework: DeploymentFramework) -> str | None:
        """Return the release this recipe pins for one framework, or None when unpinned."""
        for name, version in self.runtime_versions:
            if name == framework:
                return version
        return None


class ModelCandidate(BaseModel, frozen=True):
    """Describe one recipe: what to download, where it runs, and how to launch it."""

    profile_id: str
    as_of: str
    # The base model, named the same way in every recipe of one model folder. The hardware
    # the recipe was built for is its folder, which the catalog records.
    model_name: str
    # The weight format as its files name it, such as Q4_K_M, UD-Q4_K_M, or NVFP4.
    quantization: str
    # What tells this build apart from another of the same model, quantization, speed-up, and
    # hardware, such as a kernel or a packing; left out when nothing needs telling apart.
    variant: str | None = None
    model_release_slug: str
    hf_repository: str
    hf_revision: str
    # The accelerator platforms this recipe may launch on, in canonical order.
    devices: tuple[DeviceId, ...]
    tool_call_parser: ToolCallParser
    reasoning_parser: ReasoningParser
    thinking_policy: ThinkingPolicy
    speculation_policy: SpeculationPolicy
    deployment: ModelDeployment

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require a portable identity and launch settings that agree with each other."""
        validate_identifier(self.profile_id, "profile_id")
        _iso_date(self.as_of, "as_of")
        _label(self.model_name, "model_name")
        _label(self.quantization, "quantization")
        if self.variant is not None:
            _label(self.variant, "variant")
        if MODEL_RELEASE_SLUG.fullmatch(self.model_release_slug) is None:
            raise ValueError("model_release_slug must be letters and digits joined by single dots or hyphens")
        if REPOSITORY_PATTERN.fullmatch(self.hf_repository) is None:
            raise ValueError("hf_repository must contain one owner and repository name")
        _revision(self.hf_revision, "hf_revision")
        expected_device_order = tuple(device_id for device_id in DEVICE_IDS if device_id in self.devices)
        if not self.devices or len(set(self.devices)) != len(self.devices) or self.devices != expected_device_order:
            raise ValueError("devices must be a canonical subset of nvidia-cuda, amd-rocm, and apple-silicon")
        llama_cpp = self.deployment.llama_cpp
        if llama_cpp is not None and llama_cpp.backend is not None:
            expected_devices = ("apple-silicon",) if llama_cpp.backend == "metal" else ("amd-rocm",)
            if self.devices != expected_devices:
                raise ValueError("llama.cpp backend must match the recipe's devices")
        if self.speculation_policy in (
            "enabled-mtp-external-draft",
            "enabled-dflash-external-draft",
            "enabled-dspark-external-draft",
        ):
            if llama_cpp is None or not llama_cpp.uses_draft_model:
                raise ValueError("an external-draft policy requires a pinned or converted llama.cpp draft model")
        if llama_cpp is not None:
            drafts = self.speculation_policy != "disabled-target-only-baseline"
            if drafts and llama_cpp.speculative_tokens is None:
                raise ValueError("a speculative llama.cpp recipe must set speculative_tokens")
            if not drafts and llama_cpp.speculative_tokens is not None:
                raise ValueError("a target-only llama.cpp recipe must not set speculative_tokens")
        if self.speculation_policy == "enabled-mtp-self-draft" and llama_cpp is not None:
            if llama_cpp.uses_draft_model:
                raise ValueError("an MTP self-draft policy must not name an external draft model")
        return self


class RecipeSource(BaseModel, frozen=True):
    """Hold one recipe file's exact text, which a managed submission sends as it is."""

    profile_id: str
    text: str


class ModelCatalog(BaseModel, frozen=True):
    """Store every recipe of one folder, the text of each recipe file, and the folder's identity."""

    models: Annotated[tuple[ModelCandidate, ...], Field(min_length=1)]
    sources: tuple[RecipeSource, ...]
    digest: str
    # Each recipe's hardware folder by profile_id, such as rtx-5090 or any. The folder
    # names what a recipe was built for, so recipes do not repeat it.
    hardware_folders: dict[str, str]

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        """Require recipes with unique names, each with its source text in order and its hardware folder."""
        profile_ids = tuple(model.profile_id for model in self.models)
        if len(set(profile_ids)) != len(profile_ids):
            raise ValueError("recipe profile_id values must be unique")
        if tuple(source.profile_id for source in self.sources) != profile_ids:
            raise ValueError("every recipe needs its source text, in recipe order")
        if set(self.hardware_folders) != set(profile_ids):
            raise ValueError("every recipe needs its hardware folder")
        return self

    def hardware_of(self, candidate: ModelCandidate) -> str:
        """Return the hardware folder one recipe sits in."""
        return self.hardware_folders[candidate.profile_id]

    def recipe_text(self, profile_id: str) -> str:
        """Return the exact text of one recipe file."""
        source = next((source for source in self.sources if source.profile_id == profile_id), None)
        if source is None:
            raise ValueError(f"no recipe has profile_id {profile_id}")
        return source.text

    @property
    def as_of(self) -> str:
        """Return the newest recipe date, which names this catalog's epoch."""
        return max(model.as_of for model in self.models)

    @property
    def is_bundled_snapshot(self) -> bool:
        """Return whether the recipes match the ones shipped with this release."""
        return self.digest == BUNDLED_RECIPES_DIGEST


def _label(value: str, field: str) -> None:
    if not value or len(value) > MAX_LABEL_CHARACTERS or not value.isprintable():
        raise ValueError(f"{field} must be short printable text")


def _iso_date(value: str, field: str) -> None:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO date") from error
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be an ISO date")


def _parse_recipe(encoded: bytes, name: str) -> JsonObject:
    try:
        decoded = yaml.load(encoded, Loader=_YAML_SAFE_LOADER)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid recipe YAML: {name}") from error
    try:
        return normalize_json_object(decoded)
    except ValueError as error:
        raise ValueError(f"recipe {name} must be a mapping of JSON values; quote dates") from error


def _subfolders(folder: Path, skip: str | None = None) -> tuple[Path, ...]:
    """Return the named subfolders of one recipe folder level, in name order, ignoring one named file."""
    folders: list[Path] = []
    # Sort on the name: WindowsPath ignores case when it sorts, and the digest needs byte order.
    for path in sorted(folder.iterdir(), key=lambda entry: entry.name):
        if path.name == skip:
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"recipe folder {folder.name} may only hold folders, but holds {path.name}")
        validate_identifier(path.name, f"recipe folder {path.name}")
        folders.append(path)
    return tuple(folders)


def _recipe_paths(root: Path) -> tuple[Path, ...]:
    """Return every recipe file under root/<model_release_slug>/<hardware>/, in path order."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("recipe folder must be a directory, not a symbolic link")
    paths: list[Path] = []
    for model_folder in _subfolders(root, skip=RECIPES_README):
        for hardware_folder in _subfolders(model_folder):
            for path in sorted(hardware_folder.iterdir(), key=lambda entry: entry.name):
                if path.suffix != RECIPE_SUFFIX:
                    raise ValueError(f"recipe folder holds {path.name}; recipes must be {RECIPE_SUFFIX} files")
                paths.append(path)
    if len(paths) > MAX_RECIPES:
        raise ValueError(f"recipe folder must not hold more than {MAX_RECIPES} recipes")
    return tuple(paths)


def load_model_catalog(root: Path) -> ModelCatalog:
    """Load every recipe under root/<model_release_slug>/<hardware>/<profile_id>.yaml, in path order.

    The digest is the SHA-256 of the `sha256sum */*/*.yaml` listing, so running
    `LC_ALL=C sha256sum */*/*.yaml | sha256sum` in the folder reproduces it.
    """
    models: list[ModelCandidate] = []
    model_names: dict[str, str] = {}
    hardware_folders: dict[str, str] = {}
    # A recipe is shown by model, quantization, variant, speed-up, and hardware, so no two may share all five.
    shown_as: dict[tuple[str, str, str | None, str | None, str], str] = {}
    sources: list[RecipeSource] = []
    listing = bytearray()
    for path in _recipe_paths(root):
        relative = path.relative_to(root).as_posix()
        encoded = read_bounded_file(path, MAX_RECIPE_BYTES, label="recipe")
        model = read_object(ModelCandidate, _parse_recipe(encoded, relative), relative)
        if model.profile_id != path.stem:
            raise ValueError(f"recipe {relative} must be named after its profile_id {model.profile_id}")
        if model.model_release_slug != path.parent.parent.name:
            raise ValueError(
                f"recipe {relative} must sit in the folder of its model_release_slug {model.model_release_slug}"
            )
        model_folder = path.parent.parent.name
        if model_names.setdefault(model_folder, model.model_name) != model.model_name:
            raise ValueError(f"every recipe in {model_folder} must share the model_name {model_names[model_folder]}")
        shown = (
            model.model_name,
            model.quantization,
            model.variant,
            SPECULATION_METHODS[model.speculation_policy],
            path.parent.name,
        )
        twin = shown_as.setdefault(shown, relative)
        if twin != relative:
            raise ValueError(f"recipes {twin} and {relative} would show the same name; give one a variant")
        models.append(model)
        hardware_folders[model.profile_id] = path.parent.name
        try:
            sources.append(RecipeSource(profile_id=model.profile_id, text=encoded.decode("utf-8")))
        except UnicodeDecodeError as error:
            raise ValueError(f"recipe {relative} must be UTF-8 text") from error
        listing += f"{hashlib.sha256(encoded).hexdigest()}  {relative}\n".encode()
    return ModelCatalog(
        models=tuple(models),
        sources=tuple(sources),
        digest=sha256_bytes(bytes(listing)),
        hardware_folders=hardware_folders,
    )
