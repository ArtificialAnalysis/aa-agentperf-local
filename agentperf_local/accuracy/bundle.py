"""Load and checksum-verify the bundled public accuracy battery and Stage 0/1 references."""

from __future__ import annotations

import gzip
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from agentperf_local.accuracy.bfcl_grader import bfcl_functions_to_openai_tools
from agentperf_local.accuracy.datasets import (
    DatasetResolutionOptions,
    resolve_hle_tasks,
    resolve_omniscience_tasks,
)
from agentperf_local.accuracy.models import (
    EVAL_NAMES,
    BatteryManifest,
    BatteryProfile,
    BfclTask,
    EvalName,
    HleIdManifest,
    HleTask,
    IfbenchTask,
    OmniscienceIdManifest,
    OmniscienceTask,
    ProfileEvalSpec,
    ScheduledAttempt,
    Stage0ReferenceBundle,
    Stage0ReferenceEntry,
    Stage1ReferenceBundle,
    Stage1ReferenceEntry,
    TerminalBenchIdManifest,
    TerminalBenchTaskIdEntry,
)
from agentperf_local.common.identity import sha256_bytes
from agentperf_local.common.models import read_record
from agentperf_local.common.package_paths import PACKAGE_DATA_ROOT

BUNDLED_BATTERY_DIR = PACKAGE_DATA_ROOT / "accuracy_battery"
MANIFEST_FILENAME = "manifest.json"


class LoadedStage1Bank(BaseModel, frozen=True):
    """Hold parsed Stage 1 task banks and scheduled attempts for one profile."""

    bundle_dir: Path
    manifest: BatteryManifest
    profile: BatteryProfile
    manifest_digests: dict[str, str]
    hle_tasks: tuple[HleTask, ...]
    ifbench_tasks: tuple[IfbenchTask, ...]
    omniscience_tasks: tuple[OmniscienceTask, ...]
    bfcl_tasks: tuple[BfclTask, ...]
    attempts: tuple[ScheduledAttempt, ...]
    terminalbench_tasks: tuple[TerminalBenchTaskIdEntry, ...] = ()
    terminalbench_manifest: TerminalBenchIdManifest | None = None
    skipped_evals: dict[EvalName, str] = Field(default_factory=dict)

    def hle_by_id(self) -> dict[str, HleTask]:
        return {task.id_aa: task for task in self.hle_tasks}

    def ifbench_by_id(self) -> dict[str, IfbenchTask]:
        return {task.id_aa: task for task in self.ifbench_tasks}

    def omniscience_by_id(self) -> dict[str, OmniscienceTask]:
        return {task.id_aa: task for task in self.omniscience_tasks}

    def bfcl_by_id(self) -> dict[str, BfclTask]:
        return {task.id_aa: task for task in self.bfcl_tasks}


def resolve_bundle_dir(bundle_dir: Path | None = None) -> Path:
    """Return the requested bundle directory, or the bundled package copy."""
    resolved = BUNDLED_BATTERY_DIR if bundle_dir is None else bundle_dir
    if not resolved.is_dir():
        raise FileNotFoundError(f"accuracy battery bundle directory not found: {resolved}")
    return resolved


def _normalize_model_key(value: str) -> str:
    return value.strip().lower().replace(".", "-")


def _resolve_relative_path(bundle_dir: Path, relative_path: str) -> Path:
    candidate = (bundle_dir / relative_path).resolve()
    root = bundle_dir.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"bundle entry escapes bundle directory: {relative_path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"bundle file missing: {relative_path}")
    return candidate


def _verify_file_sha256(bundle_dir: Path, relative_path: str, expected_sha256: str) -> str:
    file_path = _resolve_relative_path(bundle_dir, relative_path)
    actual = sha256_bytes(file_path.read_bytes()).removeprefix("sha256:")
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {relative_path}: expected {expected_sha256}, got {actual}")
    return actual


def verify_bundle_checksums(bundle_dir: Path, manifest: BatteryManifest) -> dict[str, str]:
    """Verify SHA-256 digests of every task bank, ID manifest, and Stage 0/1 reference in the manifest."""
    digests: dict[str, str] = {}
    seen_files: dict[str, str] = {}
    for profile in ("standard", "small"):
        profile_spec = manifest.profiles.for_profile(profile)
        for _eval_name, spec in profile_spec.iter_eval_specs():
            previous = seen_files.get(spec.file)
            if previous is not None and previous != spec.sha256:
                raise ValueError(f"manifest lists conflicting checksums for {spec.file}")
            seen_files[spec.file] = spec.sha256
    for relative_path, expected in seen_files.items():
        digests[relative_path] = _verify_file_sha256(bundle_dir, relative_path, expected)
    for ref0 in manifest.stage0_references:
        digests[ref0.file] = _verify_file_sha256(bundle_dir, ref0.file, ref0.sha256)
    for ref1 in manifest.stage1_references:
        digests[ref1.file] = _verify_file_sha256(bundle_dir, ref1.file, ref1.sha256)
    return digests


def load_manifest(bundle_dir: Path | None = None, *, verify_checksums: bool = True) -> BatteryManifest:
    """Load `manifest.json` from the bundle directory and optionally verify all file digests."""
    root = resolve_bundle_dir(bundle_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"accuracy battery manifest missing: {manifest_path}")
    manifest = read_record(BatteryManifest, manifest_path.read_bytes(), str(manifest_path))
    if verify_checksums:
        verify_bundle_checksums(root, manifest)
    return manifest


def find_stage0_reference_entry(manifest: BatteryManifest, model_id: str) -> Stage0ReferenceEntry:
    """Return the manifest entry for one bundled Stage 0 reference model."""
    target = _normalize_model_key(model_id)
    for entry in manifest.stage0_references:
        if (
            entry.model_id == model_id
            or entry.reference_host_slug == model_id
            or _normalize_model_key(entry.model_id) == target
            or _normalize_model_key(entry.reference_host_slug) == target
        ):
            return entry
    available = ", ".join(entry.model_id for entry in manifest.stage0_references)
    raise ValueError(f"unknown Stage 0 reference model {model_id!r}; available: {available}")


def find_stage1_reference_entry(manifest: BatteryManifest, model_id: str) -> Stage1ReferenceEntry:
    """Return the manifest entry for one bundled Stage 1 reference model."""
    target = _normalize_model_key(model_id)
    for entry in manifest.stage1_references:
        if (
            entry.model_id == model_id
            or entry.reference_label == model_id
            or _normalize_model_key(entry.model_id) == target
            or _normalize_model_key(entry.reference_label) == target
        ):
            return entry
    available = ", ".join(entry.model_id for entry in manifest.stage1_references) or "none"
    raise ValueError(f"unknown Stage 1 reference model {model_id!r}; available: {available}")


def load_stage0_reference(
    model_id: str,
    bundle_dir: Path | None = None,
    *,
    verify_checksums: bool = True,
    manifest: BatteryManifest | None = None,
) -> Stage0ReferenceBundle:
    """Load and verify one compressed Stage 0 KL reference bundle."""
    root = resolve_bundle_dir(bundle_dir)
    resolved_manifest = manifest if manifest is not None else load_manifest(root, verify_checksums=False)
    entry = find_stage0_reference_entry(resolved_manifest, model_id)
    if verify_checksums:
        _verify_file_sha256(root, entry.file, entry.sha256)
    ref_path = _resolve_relative_path(root, entry.file)
    with gzip.open(ref_path, "rb") as source:
        encoded = source.read()
    bundle = read_record(Stage0ReferenceBundle, encoded, str(ref_path))
    if len(bundle.prefixes) != entry.n_documents:
        raise ValueError(f"{entry.file}: expected {entry.n_documents} prefixes, got {len(bundle.prefixes)}")
    if len(bundle.reference_distributions) != entry.n_positions:
        raise ValueError(
            f"{entry.file}: expected {entry.n_positions} positions, got {len(bundle.reference_distributions)}"
        )
    return bundle


def load_stage1_reference(
    model_id: str,
    bundle_dir: Path | None = None,
    *,
    verify_checksums: bool = True,
    manifest: BatteryManifest | None = None,
) -> Stage1ReferenceBundle:
    """Load and verify one bundled Stage 1 native BF16 per-task reference file."""
    root = resolve_bundle_dir(bundle_dir)
    resolved_manifest = manifest if manifest is not None else load_manifest(root, verify_checksums=False)
    entry = find_stage1_reference_entry(resolved_manifest, model_id)
    if verify_checksums:
        _verify_file_sha256(root, entry.file, entry.sha256)
    ref_path = _resolve_relative_path(root, entry.file)
    return read_record(Stage1ReferenceBundle, ref_path.read_bytes(), str(ref_path))


def _load_jsonl_tasks[TaskModel: (HleTask, IfbenchTask, OmniscienceTask, BfclTask)](
    bundle_dir: Path,
    spec: ProfileEvalSpec,
    model_type: type[TaskModel],
    profile: BatteryProfile,
) -> tuple[TaskModel, ...]:
    path = _resolve_relative_path(bundle_dir, spec.file)
    raw_lines = [line for line in path.read_bytes().splitlines() if line.strip()]
    tasks = tuple(
        read_record(model_type, line, f"{spec.file}:{line_number}")
        for line_number, line in enumerate(raw_lines, start=1)
    )
    return _slice_profile_tasks(tasks, spec.count, profile, spec.file)


def _slice_profile_tasks[TaskModel: (HleTask, IfbenchTask, OmniscienceTask, BfclTask)](
    tasks: tuple[TaskModel, ...],
    count: int,
    profile: BatteryProfile,
    source: str,
) -> tuple[TaskModel, ...]:
    selected = tuple(task for task in tasks if task.small_slice) if profile == "small" else tasks
    if len(selected) < count:
        raise ValueError(f"{source}: profile {profile} requires {count} tasks, found {len(selected)}")
    return selected[:count]


def load_hle_id_manifest(bundle_dir: Path, spec: ProfileEvalSpec) -> HleIdManifest:
    """Load the bundled `hle_60_ids.json` ID manifest."""
    path = _resolve_relative_path(bundle_dir, spec.file)
    return read_record(HleIdManifest, path.read_bytes(), str(path))


def load_omniscience_id_manifest(bundle_dir: Path, spec: ProfileEvalSpec) -> OmniscienceIdManifest:
    """Load the bundled `omniscience_public_150_ids.json` ID manifest."""
    path = _resolve_relative_path(bundle_dir, spec.file)
    return read_record(OmniscienceIdManifest, path.read_bytes(), str(path))


def load_terminalbench_id_manifest(
    bundle_dir: Path | None = None,
    *,
    verify_checksums: bool = False,
) -> TerminalBenchIdManifest:
    """Load the bundled `terminalbench_8_ids.json` Harbor task manifest."""
    root = resolve_bundle_dir(bundle_dir)
    manifest = load_manifest(root, verify_checksums=False)
    tb_spec = manifest.profiles.standard_local.terminalbench_v2_1
    if tb_spec is None:
        raise ValueError("manifest does not declare a terminalbench_v2_1 slice")
    if verify_checksums:
        _verify_file_sha256(root, tb_spec.file, tb_spec.sha256)
    path = _resolve_relative_path(root, tb_spec.file)
    return read_record(TerminalBenchIdManifest, path.read_bytes(), str(path))


def make_attempt_id(eval_name: EvalName, id_aa: str, repeat_index: int) -> str:
    """Build the stable identifier for one task attempt."""
    return f"{eval_name}:{id_aa}:r{repeat_index}"


def _resolve_selected_evals(evals: Sequence[EvalName] | None) -> tuple[EvalName, ...]:
    if evals is None:
        return EVAL_NAMES
    if not evals:
        raise ValueError("evals must contain at least one evaluation name")
    seen: set[EvalName] = set()
    ordered: list[EvalName] = []
    for name in evals:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def load_stage1_bank(
    profile: BatteryProfile,
    bundle_dir: Path | None = None,
    *,
    max_tasks: int | None = None,
    verify_checksums: bool = True,
    evals: Sequence[EvalName] | None = None,
    dataset_options: DatasetResolutionOptions | None = None,
    skip_unavailable_evals: bool = False,
    require_prompts: bool = True,
) -> LoadedStage1Bank:
    """Load Stage 1 public task banks (bundled + runtime HF + Harbor TB IDs) and build the attempt schedule."""
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be at least 1")
    root = resolve_bundle_dir(bundle_dir)
    manifest = load_manifest(root, verify_checksums=False)
    digests = verify_bundle_checksums(root, manifest) if verify_checksums else {}
    profile_spec = manifest.profiles.for_profile(profile)
    selected_evals = frozenset(_resolve_selected_evals(evals))
    if evals is not None:
        unsupported = [name for name in evals if profile_spec.eval_spec(name) is None]
        if unsupported:
            names = ", ".join(unsupported)
            raise ValueError(f"profile {profile!r} does not include eval(s): {names}")
    skipped_evals: dict[EvalName, str] = {}

    ifbench_tasks: tuple[IfbenchTask, ...] = ()
    if "ifbench" in selected_evals:
        ifbench_tasks = _load_jsonl_tasks(root, profile_spec.ifbench, IfbenchTask, profile)

    bfcl_tasks: tuple[BfclTask, ...] = ()
    if "bfcl_single_turn" in selected_evals:
        bfcl_tasks = _load_jsonl_tasks(root, profile_spec.bfcl_single_turn, BfclTask, profile)

    hle_tasks: tuple[HleTask, ...] = ()
    if "hle" in selected_evals and require_prompts:
        try:
            if profile_spec.hle.distribution == "bundled":
                hle_tasks = _load_jsonl_tasks(root, profile_spec.hle, HleTask, profile)
            else:
                hle_manifest = load_hle_id_manifest(root, profile_spec.hle)
                resolved_hle = resolve_hle_tasks(hle_manifest, root, dataset_options)
                hle_tasks = _slice_profile_tasks(resolved_hle, profile_spec.hle.count, profile, profile_spec.hle.file)
        except (RuntimeError, FileNotFoundError) as error:
            if not skip_unavailable_evals:
                raise
            skipped_evals["hle"] = str(error)
            print(f"warning: skipping hle ({error})", file=sys.stderr)

    omniscience_tasks: tuple[OmniscienceTask, ...] = ()
    if "omniscience_public" in selected_evals and require_prompts:
        try:
            if profile_spec.omniscience_public.distribution == "bundled":
                omniscience_tasks = _load_jsonl_tasks(root, profile_spec.omniscience_public, OmniscienceTask, profile)
            else:
                omni_manifest = load_omniscience_id_manifest(root, profile_spec.omniscience_public)
                resolved_omni = resolve_omniscience_tasks(omni_manifest, root, dataset_options)
                omniscience_tasks = _slice_profile_tasks(
                    resolved_omni,
                    profile_spec.omniscience_public.count,
                    profile,
                    profile_spec.omniscience_public.file,
                )
        except (RuntimeError, FileNotFoundError) as error:
            if not skip_unavailable_evals:
                raise
            skipped_evals["omniscience_public"] = str(error)
            print(f"warning: skipping omniscience_public ({error})", file=sys.stderr)

    terminalbench_manifest: TerminalBenchIdManifest | None = None
    terminalbench_tasks: tuple[TerminalBenchTaskIdEntry, ...] = ()
    tb_spec = profile_spec.terminalbench_v2_1
    if "terminalbench_v2_1" in selected_evals and tb_spec is not None:
        tb_path = _resolve_relative_path(root, tb_spec.file)
        terminalbench_manifest = read_record(TerminalBenchIdManifest, tb_path.read_bytes(), str(tb_path))
        if len(terminalbench_manifest.tasks) < tb_spec.count:
            raise ValueError(
                f"{tb_spec.file}: profile {profile} requires {tb_spec.count} tasks, "
                f"found {len(terminalbench_manifest.tasks)}"
            )
        terminalbench_tasks = terminalbench_manifest.tasks[: tb_spec.count]

    attempts: list[ScheduledAttempt] = []

    for repeat_index in range(profile_spec.ifbench.repeats):
        for if_task in ifbench_tasks:
            attempts.append(
                ScheduledAttempt(
                    attempt_id=make_attempt_id("ifbench", if_task.id_aa, repeat_index),
                    eval_name="ifbench",
                    id_aa=if_task.id_aa,
                    repeat_index=repeat_index,
                    rank=if_task.rank,
                    system_prompt=None,
                    user_prompt=if_task.user_prompt,
                    cross_model_median_tokens=if_task.cross_model_median_tokens,
                )
            )

    for repeat_index in range(profile_spec.bfcl_single_turn.repeats):
        for bfcl_task in bfcl_tasks:
            attempts.append(
                ScheduledAttempt(
                    attempt_id=make_attempt_id("bfcl_single_turn", bfcl_task.id_aa, repeat_index),
                    eval_name="bfcl_single_turn",
                    id_aa=bfcl_task.id_aa,
                    repeat_index=repeat_index,
                    rank=bfcl_task.rank,
                    system_prompt=None,
                    user_prompt=bfcl_task.user_prompt,
                    tools=tuple(bfcl_functions_to_openai_tools(bfcl_task.functions)),
                    cross_model_median_tokens=bfcl_task.cross_model_median_tokens,
                )
            )

    for repeat_index in range(profile_spec.hle.repeats):
        for hle_task in hle_tasks:
            attempts.append(
                ScheduledAttempt(
                    attempt_id=make_attempt_id("hle", hle_task.id_aa, repeat_index),
                    eval_name="hle",
                    id_aa=hle_task.id_aa,
                    repeat_index=repeat_index,
                    rank=hle_task.rank,
                    system_prompt=hle_task.system_prompt,
                    user_prompt=hle_task.user_prompt,
                    cross_model_median_tokens=hle_task.cross_model_median_tokens,
                )
            )

    for repeat_index in range(profile_spec.omniscience_public.repeats):
        for omni_task in omniscience_tasks:
            attempts.append(
                ScheduledAttempt(
                    attempt_id=make_attempt_id("omniscience_public", omni_task.id_aa, repeat_index),
                    eval_name="omniscience_public",
                    id_aa=omni_task.id_aa,
                    repeat_index=repeat_index,
                    rank=omni_task.rank,
                    system_prompt=omni_task.system_prompt,
                    user_prompt=omni_task.user_prompt,
                    cross_model_median_tokens=omni_task.cross_model_median_tokens,
                )
            )

    if max_tasks is not None:
        # Interleave active eval slices when capping via --max-tasks so smoke runs exercise every active eval.
        by_eval: dict[EvalName, list[ScheduledAttempt]] = {
            "ifbench": [],
            "bfcl_single_turn": [],
            "hle": [],
            "omniscience_public": [],
            "terminalbench_v2_1": [],
        }
        for attempt in attempts:
            by_eval[attempt.eval_name].append(attempt)
        interleaved: list[ScheduledAttempt] = []
        picked_tb: list[TerminalBenchTaskIdEntry] = []
        index = 0
        total_picked = 0
        while total_picked < max_tasks:
            added = False
            for eval_name in ("ifbench", "bfcl_single_turn", "hle", "omniscience_public"):
                bucket = by_eval[eval_name]
                if index < len(bucket):
                    interleaved.append(bucket[index])
                    total_picked += 1
                    added = True
                    if total_picked >= max_tasks:
                        break
            if total_picked < max_tasks and index < len(terminalbench_tasks):
                picked_tb.append(terminalbench_tasks[index])
                total_picked += 1
                added = True
            if not added:
                break
            index += 1
        attempts = interleaved
        terminalbench_tasks = tuple(picked_tb)

    return LoadedStage1Bank(
        bundle_dir=root,
        manifest=manifest,
        profile=profile,
        manifest_digests=digests,
        hle_tasks=hle_tasks,
        ifbench_tasks=ifbench_tasks,
        omniscience_tasks=omniscience_tasks,
        bfcl_tasks=bfcl_tasks,
        attempts=tuple(attempts),
        terminalbench_tasks=terminalbench_tasks,
        terminalbench_manifest=terminalbench_manifest,
        skipped_evals=skipped_evals,
    )
