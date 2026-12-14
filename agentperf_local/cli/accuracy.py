"""Run deployment accuracy battery commands: list-refs, stage0, stage1, run, and score."""

from __future__ import annotations

import argparse
import asyncio

from pydantic import SecretStr

from agentperf_local.accuracy.bundle import (
    load_manifest,
    load_stage1_reference,
    resolve_bundle_dir,
    verify_bundle_checksums,
)
from agentperf_local.accuracy.datasets import DatasetResolutionOptions
from agentperf_local.accuracy.judge import JudgeConfig, judge_stage1_responses
from agentperf_local.accuracy.models import (
    BATTERY_PROFILES,
    EVAL_NAMES,
    BatteryProfile,
    EvalName,
    HleJudgeGrade,
    OmniscienceJudgeGrade,
    Stage0Report,
)
from agentperf_local.accuracy.scoring import (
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
    run_stage1_generation,
    validate_stage1_resume,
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


def _read_dataset_options(namespace: argparse.Namespace) -> DatasetResolutionOptions:
    return DatasetResolutionOptions(
        hle_jsonl=read_optional_path(namespace, "hle_jsonl"),
        omniscience_jsonl=read_optional_path(namespace, "omniscience_jsonl"),
        omniscience_repo=read_string(namespace, "omniscience_repo"),
        cache_dir=read_optional_path(namespace, "cache_dir"),
        hf_token_env=read_string(namespace, "hf_token_env"),
    )


def _read_judge_api_key(namespace: argparse.Namespace) -> SecretStr | None:
    direct = read_optional_string(namespace, "judge_api_key")
    env_name = read_optional_string(namespace, "judge_api_key_env")
    if direct is not None and env_name is not None:
        raise ValueError("pass either --judge-api-key or --judge-api-key-env, not both")
    if direct is not None:
        if not direct or any(char.isspace() for char in direct):
            raise ValueError("--judge-api-key must be non-empty and contain no whitespace")
        return SecretStr(direct)
    if env_name is None:
        return None
    if API_KEY_ENV_PATTERN.fullmatch(env_name) is None:
        raise ValueError("--judge-api-key-env must name a portable environment variable")
    secret = read_api_key_env(env_name)
    if secret is None:
        raise ValueError(f"judge API key environment variable {env_name} is not set, is empty, or contains whitespace")
    return secret


def _read_optional_judge_config(namespace: argparse.Namespace) -> JudgeConfig | None:
    base_url = read_optional_string(namespace, "judge_base_url")
    model = read_optional_string(namespace, "judge_model")
    api_key = _read_judge_api_key(namespace)
    if base_url is None and model is None:
        if api_key is not None:
            raise ValueError("--judge-api-key / --judge-api-key-env requires --judge-base-url and --judge-model")
        return None
    if base_url is None or model is None:
        raise ValueError("local LLM judging requires both --judge-base-url and --judge-model")
    return JudgeConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        concurrency=read_integer(namespace, "judge_concurrency"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
    )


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
    config = Stage0ProbeConfig(
        base_url=read_string(namespace, "base_url"),
        model=read_string(namespace, "model"),
        reference_model_id=read_string(namespace, "reference_model"),
        api_key=read_api_key(namespace),
        bundle_dir=read_optional_path(namespace, "bundle_dir"),
        output_dir=output_dir,
        top_k=read_integer(namespace, "top_k"),
        concurrency=read_integer(namespace, "concurrency"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
        prompt_cache=read_boolean(namespace, "prompt_cache"),
        check_self_repeat=read_boolean(namespace, "check_self_repeat"),
        auto_self_repeat_on_red=read_boolean(namespace, "auto_self_repeat_on_red"),
        max_docs=read_optional_integer(namespace, "max_docs"),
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
    output_dir = read_path(namespace, "output_dir")
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    profile = _read_profile(namespace)
    model = read_string(namespace, "model")
    reference_model = read_optional_string(namespace, "reference_model")
    judge_config = _read_optional_judge_config(namespace)
    stage1_ref = (
        load_stage1_reference(reference_model, bundle_dir, verify_checksums=True)
        if reference_model is not None
        else None
    )

    config = Stage1RunConfig(
        base_url=read_string(namespace, "base_url"),
        model=model,
        output_dir=output_dir,
        profile=profile,
        reference_model=reference_model,
        api_key=read_api_key(namespace),
        bundle_dir=bundle_dir,
        evals=_read_optional_evals(namespace),
        dataset_options=_read_dataset_options(namespace),
        skip_unavailable_evals=read_boolean(namespace, "skip_unavailable_evals"),
        concurrency=read_integer(namespace, "concurrency"),
        max_tasks=read_optional_integer(namespace, "max_tasks"),
        max_output_tokens=read_optional_integer(namespace, "max_output_tokens"),
        temperature=read_optional_number(namespace, "temperature"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
        resume=read_boolean(namespace, "resume"),
    )
    bank, responses = asyncio.run(run_stage1_generation(config))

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

    report, submission = score_accuracy_run(
        bank=bank,
        candidate_model=model,
        responses=responses,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        judge_model=None if judge_config is None else judge_config.model,
    )
    report_path, submission_path = write_scoring_artifacts(output_dir, report, submission)
    output: JsonObject = {
        "report": normalize_json_object(report.model_dump(mode="json")),
        "artifacts": {
            "responses": str(output_dir / RESPONSES_FILENAME),
            "accuracy_report": str(report_path),
            "accuracy_submission": str(submission_path),
        },
    }
    if bank.skipped_evals:
        output["skipped_evals"] = {str(key): value for key, value in bank.skipped_evals.items()}
    print_json(output)
    return 0


def _run_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    base_url = read_string(namespace, "base_url")
    model = read_string(namespace, "model")
    api_key = read_api_key(namespace)
    profile = _read_profile(namespace)
    reference_model = read_optional_string(namespace, "reference_model")
    skip_stage0 = read_boolean(namespace, "skip_stage0")
    resume = read_boolean(namespace, "resume")
    judge_config = _read_optional_judge_config(namespace)

    if resume:
        validate_stage1_resume(
            output_dir,
            model=model,
            profile=profile,
            reference_model=reference_model,
        )

    stage0_report: Stage0Report | None = None
    if not skip_stage0 and reference_model is not None:
        stage0_config = Stage0ProbeConfig(
            base_url=base_url,
            model=model,
            reference_model_id=reference_model,
            api_key=api_key,
            bundle_dir=bundle_dir,
            output_dir=output_dir,
            top_k=read_integer(namespace, "top_k"),
            concurrency=read_integer(namespace, "stage0_concurrency"),
            timeout_seconds=read_number(namespace, "timeout_seconds"),
            prompt_cache=read_boolean(namespace, "prompt_cache"),
            check_self_repeat=read_boolean(namespace, "check_self_repeat"),
            auto_self_repeat_on_red=read_boolean(namespace, "auto_self_repeat_on_red"),
            max_docs=read_optional_integer(namespace, "max_docs"),
        )
        stage0_report, _ = run_stage0_probe(stage0_config)
    elif not skip_stage0 and reference_model is None:
        raise ValueError("pass --reference-model <id> for Stage 0 or --skip-stage0 to run Stage 1 only")

    stage1_ref = (
        load_stage1_reference(reference_model, bundle_dir, verify_checksums=True)
        if reference_model is not None
        else None
    )

    stage1_config = Stage1RunConfig(
        base_url=base_url,
        model=model,
        output_dir=output_dir,
        profile=profile,
        reference_model=reference_model,
        api_key=api_key,
        bundle_dir=bundle_dir,
        evals=_read_optional_evals(namespace),
        dataset_options=_read_dataset_options(namespace),
        skip_unavailable_evals=read_boolean(namespace, "skip_unavailable_evals"),
        concurrency=read_integer(namespace, "concurrency"),
        max_tasks=read_optional_integer(namespace, "max_tasks"),
        max_output_tokens=read_optional_integer(namespace, "max_output_tokens"),
        temperature=read_optional_number(namespace, "temperature"),
        timeout_seconds=read_number(namespace, "timeout_seconds"),
        resume=read_boolean(namespace, "resume"),
    )
    bank, responses = asyncio.run(run_stage1_generation(stage1_config))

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

    report, submission = score_accuracy_run(
        bank=bank,
        candidate_model=model,
        responses=responses,
        stage0_report=stage0_report,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        judge_model=None if judge_config is None else judge_config.model,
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
    output: JsonObject = {"report": normalize_json_object(report.model_dump(mode="json")), "artifacts": artifacts}
    if bank.skipped_evals:
        output["skipped_evals"] = {str(key): value for key, value in bank.skipped_evals.items()}
    print_json(output)
    return 0


def _score_command(namespace: argparse.Namespace) -> int:
    output_dir = read_path(namespace, "output_dir")
    bundle_dir = read_optional_path(namespace, "bundle_dir")
    profile_override = _read_optional_profile(namespace)
    reference_model_override = read_optional_string(namespace, "reference_model")
    judge_config = _read_optional_judge_config(namespace)
    dataset_options = _read_dataset_options(namespace)
    skip_unavailable = read_boolean(namespace, "skip_unavailable_evals")

    bank, candidate_model, responses, stage0_report, stage1_ref, hle_grades, omni_grades = load_directory_inputs(
        output_dir,
        bundle_dir=bundle_dir,
        profile_override=profile_override,
        reference_model_override=reference_model_override,
        dataset_options=dataset_options,
        require_prompts=judge_config is not None,
        skip_unavailable_evals=skip_unavailable,
    )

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

    report, submission = score_accuracy_run(
        bank=bank,
        candidate_model=candidate_model,
        responses=responses,
        stage0_report=stage0_report,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        judge_model=None if judge_config is None else judge_config.model,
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
