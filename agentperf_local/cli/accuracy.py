"""Run deployment accuracy battery commands: list-refs, stage0, stage1, run, and score."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import SecretStr

from agentperf_local.accuracy.bundle import (
    LoadedStage1Bank,
    load_manifest,
    load_stage1_reference,
    resolve_bundle_dir,
    verify_bundle_checksums,
)
from agentperf_local.accuracy.datasets import DatasetResolutionOptions
from agentperf_local.accuracy.judge import (
    AA_JUDGE_BASE_URL,
    AA_JUDGE_MODEL,
    AA_JUDGE_REASONING_EFFORT,
    HLE_GRADES_FILENAME,
    LLM_JUDGED_EVALS,
    OMNISCIENCE_GRADES_FILENAME,
    JudgeConfig,
    judge_stage1_responses,
    load_hle_grades,
    load_omniscience_grades,
    resolve_judge_reasoning_effort,
)
from agentperf_local.accuracy.models import (
    BATTERY_PROFILES,
    EVAL_NAMES,
    BatteryManifest,
    BatteryProfile,
    EvalName,
    HleJudgeGrade,
    OmniscienceJudgeGrade,
    Stage0Report,
    Stage1AttemptRecord,
    Stage1ReferenceBundle,
    TerminalBenchGrade,
)
from agentperf_local.accuracy.scoring import (
    clear_stage1_artifacts,
    is_unfinished_or_mangled,
    load_directory_inputs,
    score_accuracy_run,
    write_scoring_artifacts,
)
from agentperf_local.accuracy.stage0 import (
    STAGE0_POSITIONS_FILENAME,
    STAGE0_REPORT_FILENAME,
    Stage0ProbeConfig,
    run_stage0_probe,
)
from agentperf_local.accuracy.stage1 import (
    RESPONSES_FILENAME,
    Stage1RunConfig,
    load_recorded_responses,
    run_stage1_generation,
    validate_stage1_resume,
)
from agentperf_local.accuracy.terminalbench import (
    DEFAULT_TERMINALBENCH_CONCURRENCY,
    TERMINALBENCH_GRADES_FILENAME,
    TerminalBenchRunConfig,
    run_terminalbench_tasks,
)
from agentperf_local.cli.options import print_json, read_api_key
from agentperf_local.common.argparse_fields import (
    read_boolean,
    read_integer,
    read_number,
    read_optional_integer,
    read_optional_number,
    read_optional_path,
    read_optional_string,
    read_path,
    read_string,
)
from agentperf_local.common.json_fields import one_of
from agentperf_local.common.json_types import JsonObject, normalize_json_object
from agentperf_local.replay.config import API_KEY_ENV_PATTERN, read_api_key_env


def _read_profile(namespace: argparse.Namespace) -> BatteryProfile:
    return one_of(read_string(namespace, "profile"), BATTERY_PROFILES, "--profile")


def _read_optional_profile(namespace: argparse.Namespace) -> BatteryProfile | None:
    raw = read_optional_string(namespace, "profile")
    return None if raw is None else one_of(raw, BATTERY_PROFILES, "--profile")


def _read_optional_evals(namespace: argparse.Namespace) -> tuple[EvalName, ...] | None:
    raw = read_optional_string(namespace, "evals")
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--evals must name at least one evaluation")
    return tuple(one_of(part, EVAL_NAMES, "--evals") for part in parts)


def _validate_evals_for_profile(
    manifest: BatteryManifest,
    profile: BatteryProfile,
    evals: tuple[EvalName, ...] | None,
) -> None:
    if evals is None:
        return
    profile_spec = manifest.profiles.for_profile(profile)
    unsupported = [name for name in evals if profile_spec.eval_spec(name) is None]
    if unsupported:
        names = ", ".join(unsupported)
        raise ValueError(f"profile {profile!r} does not include eval(s): {names}")


def _read_dataset_options(namespace: argparse.Namespace) -> DatasetResolutionOptions:
    return DatasetResolutionOptions(
        hle_jsonl=read_optional_path(namespace, "hle_jsonl"),
        omniscience_jsonl=read_optional_path(namespace, "omniscience_jsonl"),
        omniscience_repo=read_string(namespace, "omniscience_repo"),
        cache_dir=read_optional_path(namespace, "cache_dir"),
        hf_token_env=read_string(namespace, "hf_token_env"),
    )


def _read_judge_api_key(namespace: argparse.Namespace) -> SecretStr | None:
    env_name = read_optional_string(namespace, "judge_api_key_env")
    if env_name is None:
        return None
    if API_KEY_ENV_PATTERN.fullmatch(env_name) is None:
        raise ValueError("--judge-api-key-env must name a portable environment variable")
    secret = read_api_key_env(env_name)
    if secret is None:
        raise ValueError(f"judge API key environment variable {env_name} is not set, is empty, or contains whitespace")
    return secret


def _scheduled_llm_judged_evals(
    manifest: BatteryManifest,
    profile: BatteryProfile,
    evals: tuple[EvalName, ...] | None,
) -> tuple[EvalName, ...]:
    profile_spec = manifest.profiles.for_profile(profile)
    selected = (
        evals if evals is not None else tuple(name for name in EVAL_NAMES if profile_spec.eval_spec(name) is not None)
    )
    return tuple(name for name in selected if name in LLM_JUDGED_EVALS)


def _unjudged_llm_evals(
    responses: Sequence[Stage1AttemptRecord],
    hle_grades: Sequence[HleJudgeGrade],
    omniscience_grades: Sequence[OmniscienceJudgeGrade],
) -> tuple[EvalName, ...]:
    valid_hle = {grade.attempt_id for grade in hle_grades if grade.error is None}
    valid_omni = {grade.attempt_id for grade in omniscience_grades if grade.error is None}
    missing: list[EvalName] = []
    if any(
        record.eval_name == "hle" and not is_unfinished_or_mangled(record) and record.attempt_id not in valid_hle
        for record in responses
    ):
        missing.append("hle")
    if any(
        record.eval_name == "omniscience_public"
        and not is_unfinished_or_mangled(record)
        and record.attempt_id not in valid_omni
        for record in responses
    ):
        missing.append("omniscience_public")
    return tuple(missing)


def _require_judge_for_evals(judge_config: JudgeConfig | None, judged_evals: Sequence[EvalName]) -> None:
    if judge_config is not None or not judged_evals:
        return
    names = ", ".join(judged_evals)
    raise ValueError(
        f"LLM judge flags are required when grading {names} to match Artificial Analysis methodology. "
        "Pass --judge-base-url, --judge-model, and --judge-api-key-env "
        f"(canonical AA judge: --judge-base-url {AA_JUDGE_BASE_URL} "
        f"--judge-model {AA_JUDGE_MODEL} --judge-reasoning-effort {AA_JUDGE_REASONING_EFFORT} "
        "--judge-api-key-env OPENAI_API_KEY), or restrict --evals to deterministic slices "
        "(ifbench,bfcl_single_turn,terminalbench_v2_1)."
    )


def _read_optional_judge_config(namespace: argparse.Namespace) -> JudgeConfig | None:
    base_url = read_optional_string(namespace, "judge_base_url")
    model = read_optional_string(namespace, "judge_model")
    raw_effort = read_optional_string(namespace, "judge_reasoning_effort")
    api_key = _read_judge_api_key(namespace)
    if base_url is None and model is None:
        if api_key is not None or raw_effort is not None:
            raise ValueError(
                "--judge-api-key-env and --judge-reasoning-effort require --judge-base-url and --judge-model"
            )
        return None
    if base_url is None or model is None:
        raise ValueError("LLM judging requires both --judge-base-url and --judge-model")
    return JudgeConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=resolve_judge_reasoning_effort(model, raw_effort),
        concurrency=read_integer(namespace, "judge_concurrency"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
    )


def _build_stage0_config(
    namespace: argparse.Namespace,
    *,
    reference_model: str,
    concurrency_field: str,
    api_key: SecretStr | None,
) -> Stage0ProbeConfig:
    return Stage0ProbeConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        reference_model_id=reference_model,
        api_key=api_key,
        bundle_dir=read_optional_path(namespace, "bundle_dir"),
        output_dir=read_path(namespace, "output_dir"),
        top_k=read_integer(namespace, "top_k"),
        concurrency=read_integer(namespace, concurrency_field),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
        prompt_cache=read_boolean(namespace, "prompt_cache"),
        check_self_repeat=read_boolean(namespace, "check_self_repeat"),
        auto_self_repeat_on_red=read_boolean(namespace, "auto_self_repeat_on_red"),
        max_docs=read_optional_integer(namespace, "max_docs"),
    )


def _run_terminalbench_if_scheduled(
    namespace: argparse.Namespace,
    *,
    bank: LoadedStage1Bank,
    base_url: str,
    model: str,
    output_dir: Path,
    api_key: SecretStr | None,
    resume: bool,
    skip_unavailable_evals: bool,
) -> tuple[tuple[Stage1AttemptRecord, ...], tuple[TerminalBenchGrade, ...], str | None]:
    if not bank.terminalbench_tasks:
        return (), (), None
    tb_concurrency = read_optional_integer(namespace, "terminalbench_concurrency")
    effective_concurrency = (
        tb_concurrency
        if tb_concurrency is not None
        else min(read_integer(namespace, "concurrency"), DEFAULT_TERMINALBENCH_CONCURRENCY)
    )
    tb_config = TerminalBenchRunConfig(
        base_url=base_url,
        model=model,
        output_dir=output_dir,
        api_key=api_key,
        dataset=read_optional_string(namespace, "terminalbench_dataset"),
        local_dataset_path=read_optional_path(namespace, "terminalbench_path"),
        temperature=read_optional_number(namespace, "temperature"),
        concurrency=max(1, effective_concurrency),
        harbor_bin=read_optional_string(namespace, "harbor_bin"),
        force_build=read_boolean(namespace, "terminalbench_force_build"),
        resume=resume,
    )
    try:
        tb_records, tb_grades = run_terminalbench_tasks(
            tb_config,
            bank.terminalbench_tasks,
            manifest=bank.terminalbench_manifest,
        )
        return tb_records, tb_grades, None
    except RuntimeError as error:
        if not skip_unavailable_evals:
            raise
        print(f"warning: skipping terminalbench_v2_1 ({error})", file=sys.stderr)
        return (), (), str(error)


def _build_stage1_config(
    namespace: argparse.Namespace,
    *,
    api_key: SecretStr | None,
    canonical_reference_model: str | None,
    evals: tuple[EvalName, ...] | None,
    dataset_options: DatasetResolutionOptions,
) -> Stage1RunConfig:
    return Stage1RunConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        output_dir=read_path(namespace, "output_dir"),
        profile=_read_profile(namespace),
        reference_model=canonical_reference_model,
        api_key=api_key,
        bundle_dir=read_optional_path(namespace, "bundle_dir"),
        evals=evals,
        dataset_options=dataset_options,
        skip_unavailable_evals=read_boolean(namespace, "skip_unavailable_evals"),
        concurrency=read_integer(namespace, "concurrency"),
        max_tasks=read_optional_integer(namespace, "max_tasks"),
        max_output_tokens=read_optional_integer(namespace, "max_output_tokens"),
        temperature=read_optional_number(namespace, "temperature"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
        resume=read_boolean(namespace, "resume"),
    )


def _run_stage1_pipeline(
    namespace: argparse.Namespace,
    *,
    stage1_config: Stage1RunConfig,
    stage0_report: Stage0Report | None,
    stage1_ref: Stage1ReferenceBundle | None,
    judge_config: JudgeConfig | None,
    clear_stage0_on_no_resume: bool,
) -> int:
    output_dir = stage1_config.output_dir
    if not stage1_config.resume:
        clear_stage1_artifacts(output_dir, clear_stage0=clear_stage0_on_no_resume)

    bank, http_responses = asyncio.run(run_stage1_generation(stage1_config))
    tb_responses, tb_grades, tb_skipped_reason = _run_terminalbench_if_scheduled(
        namespace,
        bank=bank,
        base_url=stage1_config.base_url,
        model=stage1_config.model,
        output_dir=output_dir,
        api_key=stage1_config.api_key,
        resume=stage1_config.resume,
        skip_unavailable_evals=stage1_config.skip_unavailable_evals,
    )
    if tb_responses:
        recorded_by_id = {
            record.attempt_id: record for record in load_recorded_responses(output_dir / RESPONSES_FILENAME)
        }
        responses = tuple(
            recorded_by_id[record.attempt_id]
            for record in (*http_responses, *tb_responses)
            if record.attempt_id in recorded_by_id
        )
    else:
        responses = http_responses

    hle_grades: tuple[HleJudgeGrade, ...] = ()
    omni_grades: tuple[OmniscienceJudgeGrade, ...] = ()
    if judge_config is not None:
        hle_grades, omni_grades = asyncio.run(
            judge_stage1_responses(
                judge_config,
                responses=responses,
                hle_tasks=bank.hle_by_id(),
                omniscience_tasks=bank.omniscience_by_id(),
                output_dir=output_dir,
            )
        )
    elif stage1_config.resume:
        hle_grades = load_hle_grades(output_dir / HLE_GRADES_FILENAME)
        omni_grades = load_omniscience_grades(output_dir / OMNISCIENCE_GRADES_FILENAME)

    report, submission = score_accuracy_run(
        bank=bank,
        candidate_model=stage1_config.model,
        responses=responses,
        stage0_report=stage0_report,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        terminalbench_grades=tb_grades,
        judge_model=None if judge_config is None else judge_config.model,
        judge_reasoning_effort=None if judge_config is None else judge_config.reasoning_effort,
    )
    report_path, submission_path = write_scoring_artifacts(output_dir, report, submission)
    artifacts: JsonObject = {
        "responses": str(output_dir / RESPONSES_FILENAME),
        "accuracy_report": str(report_path),
        "accuracy_submission": str(submission_path),
    }
    if stage0_report is not None:
        artifacts["stage0_report"] = str(output_dir / STAGE0_REPORT_FILENAME)
        artifacts["stage0_positions"] = str(output_dir / STAGE0_POSITIONS_FILENAME)
    if tb_grades:
        artifacts["terminalbench_grades"] = str(output_dir / TERMINALBENCH_GRADES_FILENAME)
    skipped_evals: dict[str, str] = {str(key): value for key, value in bank.skipped_evals.items()}
    if tb_skipped_reason is not None:
        skipped_evals["terminalbench_v2_1"] = tb_skipped_reason

    output: JsonObject = {"report": normalize_json_object(report.model_dump(mode="json")), "artifacts": artifacts}
    if skipped_evals:
        output["skipped_evals"] = {key: value for key, value in skipped_evals.items()}
    print_json(output)
    return 0


def _list_refs_command(namespace: argparse.Namespace) -> int:
    bundle_dir = resolve_bundle_dir(read_optional_path(namespace, "bundle_dir"))
    verify = read_boolean(namespace, "verify")
    manifest = load_manifest(bundle_dir, verify_checksums=False)
    digests = verify_bundle_checksums(bundle_dir, manifest) if verify else {}
    output: JsonObject = {
        "bundle_dir": str(bundle_dir),
        "bank_name": manifest.bank_name,
        "schema_version": manifest.schema_version,
        "public_only": manifest.public_only,
        "checksums_verified": verify,
        "recommended_judge": {
            "base_url": AA_JUDGE_BASE_URL,
            "model": AA_JUDGE_MODEL,
            "reasoning_effort": AA_JUDGE_REASONING_EFFORT,
        },
        "profiles": {
            "standard": normalize_json_object(manifest.profiles.standard_local.model_dump(mode="json")),
            "small": normalize_json_object(manifest.profiles.small_local.model_dump(mode="json")),
        },
        "stage0_references": [
            normalize_json_object(entry.model_dump(mode="json")) for entry in manifest.stage0_references
        ],
        "stage1_references": [
            normalize_json_object(entry.model_dump(mode="json")) for entry in manifest.stage1_references
        ],
    }
    if verify:
        output["verified_files"] = len(digests)
    print_json(output)
    return 0


def _stage0_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    config = _build_stage0_config(
        namespace,
        reference_model=read_string(namespace, "reference_model"),
        concurrency_field="concurrency",
        api_key=read_api_key(namespace),
    )
    report, _ = run_stage0_probe(config)
    print_json(
        {
            "report": normalize_json_object(report.model_dump(mode="json")),
            "artifacts": {
                "stage0_report": str(output_dir / STAGE0_REPORT_FILENAME),
                "stage0_positions": str(output_dir / STAGE0_POSITIONS_FILENAME),
            },
        }
    )
    return 0


def _stage1_command(namespace: argparse.Namespace) -> int:
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    profile = _read_profile(namespace)
    api_key = read_api_key(namespace)
    reference_model = read_optional_string(namespace, "reference_model")
    evals = _read_optional_evals(namespace)
    dataset_options = _read_dataset_options(namespace)
    judge_config = _read_optional_judge_config(namespace)

    manifest = load_manifest(bundle_dir, verify_checksums=False)
    _validate_evals_for_profile(manifest, profile, evals)
    _require_judge_for_evals(judge_config, _scheduled_llm_judged_evals(manifest, profile, evals))
    stage1_ref = (
        load_stage1_reference(reference_model, bundle_dir, verify_checksums=True, manifest=manifest)
        if reference_model is not None
        else None
    )
    stage1_config = _build_stage1_config(
        namespace,
        api_key=api_key,
        canonical_reference_model=None if stage1_ref is None else stage1_ref.model_id,
        evals=evals,
        dataset_options=dataset_options,
    )
    return _run_stage1_pipeline(
        namespace,
        stage1_config=stage1_config,
        stage0_report=None,
        stage1_ref=stage1_ref,
        judge_config=judge_config,
        clear_stage0_on_no_resume=True,
    )


def _run_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    profile = _read_profile(namespace)
    api_key = read_api_key(namespace)
    reference_model = read_optional_string(namespace, "reference_model")
    skip_stage0 = read_boolean(namespace, "skip_stage0")
    evals = _read_optional_evals(namespace)
    dataset_options = _read_dataset_options(namespace)
    judge_config = _read_optional_judge_config(namespace)

    if not skip_stage0 and reference_model is None:
        raise ValueError("pass --reference-model <id> for Stage 0 or --skip-stage0 to run Stage 1 only")

    manifest = load_manifest(bundle_dir, verify_checksums=False)
    _validate_evals_for_profile(manifest, profile, evals)
    _require_judge_for_evals(judge_config, _scheduled_llm_judged_evals(manifest, profile, evals))
    stage1_ref = (
        load_stage1_reference(reference_model, bundle_dir, verify_checksums=True, manifest=manifest)
        if reference_model is not None
        else None
    )
    canonical_ref = None if stage1_ref is None else stage1_ref.model_id
    stage1_config = _build_stage1_config(
        namespace,
        api_key=api_key,
        canonical_reference_model=canonical_ref,
        evals=evals,
        dataset_options=dataset_options,
    )

    stage0_config: Stage0ProbeConfig | None = None
    if not skip_stage0 and reference_model is not None:
        stage0_config = _build_stage0_config(
            namespace,
            reference_model=canonical_ref or reference_model,
            concurrency_field="stage0_concurrency",
            api_key=api_key,
        )

    if stage1_config.resume:
        validate_stage1_resume(
            output_dir,
            model=stage1_config.model,
            profile=stage1_config.profile,
            bank_name=manifest.bank_name,
            reference_model=canonical_ref,
            temperature=stage1_config.temperature,
            max_output_tokens=stage1_config.max_output_tokens,
        )

    stage0_report: Stage0Report | None = None
    if stage0_config is not None:
        stage0_report, _ = run_stage0_probe(stage0_config)

    return _run_stage1_pipeline(
        namespace,
        stage1_config=stage1_config,
        stage0_report=stage0_report,
        stage1_ref=stage1_ref,
        judge_config=judge_config,
        clear_stage0_on_no_resume=skip_stage0,
    )


def _score_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    profile_override = _read_optional_profile(namespace)
    reference_model_override = read_optional_string(namespace, "reference_model")
    judge_config = _read_optional_judge_config(namespace)
    dataset_options = _read_dataset_options(namespace)
    skip_unavailable = read_boolean(namespace, "skip_unavailable_evals")

    inputs = load_directory_inputs(
        output_dir,
        bundle_dir=bundle_dir,
        profile_override=profile_override,
        reference_model_override=reference_model_override,
        dataset_options=dataset_options,
        require_prompts=judge_config is not None,
        skip_unavailable_evals=skip_unavailable,
    )

    hle_grades = inputs.hle_grades
    omni_grades = inputs.omniscience_grades
    _require_judge_for_evals(judge_config, _unjudged_llm_evals(inputs.responses, hle_grades, omni_grades))
    if judge_config is not None:
        hle_grades, omni_grades = asyncio.run(
            judge_stage1_responses(
                judge_config,
                responses=inputs.responses,
                hle_tasks=inputs.bank.hle_by_id(),
                omniscience_tasks=inputs.bank.omniscience_by_id(),
                output_dir=output_dir,
            )
        )

    report, submission = score_accuracy_run(
        bank=inputs.bank,
        candidate_model=inputs.candidate_model,
        responses=inputs.responses,
        stage0_report=inputs.stage0_report,
        stage1_ref=inputs.stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        terminalbench_grades=inputs.terminalbench_grades,
        judge_model=None if judge_config is None else judge_config.model,
        judge_reasoning_effort=None if judge_config is None else judge_config.reasoning_effort,
    )
    report_path, submission_path = write_scoring_artifacts(output_dir, report, submission)
    print_json(
        {
            "report": normalize_json_object(report.model_dump(mode="json")),
            "artifacts": {
                "accuracy_report": str(report_path),
                "accuracy_submission": str(submission_path),
            },
        }
    )
    return 0


def accuracy_command(namespace: argparse.Namespace) -> int:
    """Dispatch `agentperf-local accuracy <action>`."""
    action = read_string(namespace, "accuracy_command")
    if action == "list-refs":
        return _list_refs_command(namespace)
    if action == "stage0":
        return _stage0_command(namespace)
    if action == "stage1":
        return _stage1_command(namespace)
    if action == "run":
        return _run_command(namespace)
    if action == "score":
        return _score_command(namespace)
    raise ValueError(f"unsupported accuracy subcommand: {action}")
