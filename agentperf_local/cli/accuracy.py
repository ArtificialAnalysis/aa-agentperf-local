"""Run deployment accuracy battery commands: list-refs, stage0, stage1, run, and score."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence

from pydantic import SecretStr

from agentperf_local.accuracy.bundle import (
    load_manifest,
    load_stage1_reference,
    resolve_bundle_dir,
    verify_bundle_checksums,
)
from agentperf_local.accuracy.judge import (
    AA_JUDGE_API_KEY_ENV,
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
from agentperf_local.client.endpoint import normalize_base_url, url_names_loopback_host
from agentperf_local.common.argparse_fields import (
    read_boolean,
    read_integer,
    read_optional_string,
    read_path,
    read_string,
)
from agentperf_local.common.json_fields import one_of
from agentperf_local.common.json_types import JsonObject, normalize_json_object
from agentperf_local.replay.config import API_KEY_ENV_PATTERN, read_api_key_env


def _read_profile(namespace: argparse.Namespace) -> BatteryProfile:
    return one_of(read_string(namespace, "profile"), BATTERY_PROFILES, "--profile")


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


def _resolve_judge_config(
    namespace: argparse.Namespace,
    *,
    required_for: Sequence[EvalName],
) -> JudgeConfig | None:
    raw_url = read_optional_string(namespace, "judge_base_url")
    raw_model = read_optional_string(namespace, "judge_model")
    raw_key_env = read_optional_string(namespace, "judge_api_key_env")
    explicit = any(value is not None for value in (raw_url, raw_model, raw_key_env))
    if not required_for and not explicit:
        return None

    base_url = raw_url or AA_JUDGE_BASE_URL
    model = raw_model or AA_JUDGE_MODEL
    normalized_url = normalize_base_url(base_url)
    is_loopback = url_names_loopback_host(normalized_url)

    key_env = raw_key_env or (None if is_loopback else AA_JUDGE_API_KEY_ENV)
    api_key: SecretStr | None = None
    if key_env is not None:
        if API_KEY_ENV_PATTERN.fullmatch(key_env) is None:
            raise ValueError("--judge-api-key-env must name a portable environment variable")
        api_key = read_api_key_env(key_env)
        if api_key is None:
            names = ", ".join(required_for) if required_for else "HLE/Omniscience"
            raise ValueError(
                f"LLM judge API key env var {key_env} is not set (required to grade {names}). "
                f"Export {AA_JUDGE_API_KEY_ENV} to use the canonical AA judge "
                f"({AA_JUDGE_MODEL} @ {AA_JUDGE_REASONING_EFFORT} on {AA_JUDGE_BASE_URL}), "
                "or pass --judge-base-url and --judge-api-key-env for your endpoint."
            )

    return JudgeConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=resolve_judge_reasoning_effort(model),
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
    tb_responses: tuple[Stage1AttemptRecord, ...] = ()
    tb_grades = ()
    if bank.terminalbench_tasks:
        tb_config = TerminalBenchRunConfig(
            base_url=stage1_config.base_url,
            model=stage1_config.model,
            output_dir=output_dir,
            api_key=stage1_config.api_key,
            concurrency=max(1, min(stage1_config.concurrency, DEFAULT_TERMINALBENCH_CONCURRENCY)),
            force_build=read_boolean(namespace, "terminalbench_force_build"),
            resume=stage1_config.resume,
        )
        tb_responses, tb_grades = run_terminalbench_tasks(
            tb_config,
            bank.terminalbench_tasks,
            manifest=bank.terminalbench_manifest,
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

    print_json({"report": normalize_json_object(report.model_dump(mode="json")), "artifacts": artifacts})
    return 0


def _list_refs_command() -> int:
    bundle_dir = resolve_bundle_dir()
    manifest = load_manifest(bundle_dir, verify_checksums=False)
    digests = verify_bundle_checksums(bundle_dir, manifest)
    print_json(
        {
            "bundle_dir": str(bundle_dir),
            "bank_name": manifest.bank_name,
            "schema_version": manifest.schema_version,
            "public_only": manifest.public_only,
            "checksums_verified": True,
            "verified_files": len(digests),
            "recommended_judge": {
                "base_url": AA_JUDGE_BASE_URL,
                "model": AA_JUDGE_MODEL,
                "reasoning_effort": AA_JUDGE_REASONING_EFFORT,
                "api_key_env": AA_JUDGE_API_KEY_ENV,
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
    )
    return 0


def _stage0_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    config = Stage0ProbeConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        reference_model_id=read_string(namespace, "reference_model"),
        api_key=read_api_key(namespace),
        output_dir=output_dir,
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
    profile = _read_profile(namespace)
    api_key = read_api_key(namespace)
    reference_model = read_optional_string(namespace, "reference_model")
    evals = _read_optional_evals(namespace)

    manifest = load_manifest(verify_checksums=False)
    _validate_evals_for_profile(manifest, profile, evals)
    judge_config = _resolve_judge_config(
        namespace,
        required_for=_scheduled_llm_judged_evals(manifest, profile, evals),
    )
    stage1_ref = (
        load_stage1_reference(reference_model, verify_checksums=True, manifest=manifest)
        if reference_model is not None
        else None
    )
    stage1_config = Stage1RunConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        output_dir=read_path(namespace, "output_dir"),
        profile=profile,
        reference_model=None if stage1_ref is None else stage1_ref.model_id,
        api_key=api_key,
        evals=evals,
        concurrency=read_integer(namespace, "concurrency"),
        resume=read_boolean(namespace, "resume"),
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
    profile = _read_profile(namespace)
    api_key = read_api_key(namespace)
    reference_model = read_string(namespace, "reference_model")
    evals = _read_optional_evals(namespace)

    manifest = load_manifest(verify_checksums=False)
    _validate_evals_for_profile(manifest, profile, evals)
    judge_config = _resolve_judge_config(
        namespace,
        required_for=_scheduled_llm_judged_evals(manifest, profile, evals),
    )
    stage1_ref = load_stage1_reference(reference_model, verify_checksums=True, manifest=manifest)
    stage1_config = Stage1RunConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        output_dir=output_dir,
        profile=profile,
        reference_model=stage1_ref.model_id,
        api_key=api_key,
        evals=evals,
        concurrency=read_integer(namespace, "concurrency"),
        resume=read_boolean(namespace, "resume"),
    )

    if stage1_config.resume:
        validate_stage1_resume(
            output_dir,
            model=stage1_config.model,
            profile=stage1_config.profile,
            bank_name=manifest.bank_name,
            reference_model=stage1_ref.model_id,
        )

    stage0_report, _ = run_stage0_probe(
        Stage0ProbeConfig(
            base_url=stage1_config.base_url,
            model=stage1_config.model,
            reference_model_id=stage1_ref.model_id,
            api_key=api_key,
            output_dir=output_dir,
        )
    )
    return _run_stage1_pipeline(
        namespace,
        stage1_config=stage1_config,
        stage0_report=stage0_report,
        stage1_ref=stage1_ref,
        judge_config=judge_config,
        clear_stage0_on_no_resume=False,
    )


def _score_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    reference_model_override = read_optional_string(namespace, "reference_model")
    explicit_judge = any(
        read_optional_string(namespace, field) is not None
        for field in ("judge_base_url", "judge_model", "judge_api_key_env")
    )

    initial_inputs = load_directory_inputs(
        output_dir,
        reference_model_override=reference_model_override,
        require_prompts=explicit_judge,
    )
    unjudged = _unjudged_llm_evals(
        initial_inputs.responses,
        initial_inputs.hle_grades,
        initial_inputs.omniscience_grades,
    )
    judge_config = _resolve_judge_config(namespace, required_for=unjudged)

    inputs = (
        load_directory_inputs(
            output_dir,
            reference_model_override=reference_model_override,
            require_prompts=True,
        )
        if judge_config is not None and not explicit_judge
        else initial_inputs
    )

    hle_grades = inputs.hle_grades
    omni_grades = inputs.omniscience_grades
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
        return _list_refs_command()
    if action == "stage0":
        return _stage0_command(namespace)
    if action == "stage1":
        return _stage1_command(namespace)
    if action == "run":
        return _run_command(namespace)
    if action == "score":
        return _score_command(namespace)
    raise ValueError(f"unsupported accuracy subcommand: {action}")
