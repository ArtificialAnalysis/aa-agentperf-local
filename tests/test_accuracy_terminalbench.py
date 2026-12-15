"""End-to-end tests for Terminal-Bench 2.1 manifest, Harbor/Docker runner, resume, and coding gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

import orjson
import pytest
from pydantic import SecretStr

from agentperf_local.accuracy.bundle import (
    BUNDLED_BATTERY_DIR,
    load_manifest,
    load_stage1_bank,
    load_stage1_reference,
    load_terminalbench_id_manifest,
)
from agentperf_local.accuracy.models import (
    AccuracyReport,
    AccuracySubmissionBundle,
    Stage1AttemptRecord,
    Stage1ReferenceBundle,
    Stage1RefEval,
    Stage1RefEvals,
    Stage1RefTask,
    TerminalBenchGrade,
)
from agentperf_local.accuracy.scoring import (
    ACCURACY_REPORT_FILENAME,
    ACCURACY_SUBMISSION_FILENAME,
    score_accuracy_run,
)
from agentperf_local.accuracy.stage1 import RESPONSES_FILENAME, load_recorded_responses
from agentperf_local.accuracy.terminalbench import (
    TERMINALBENCH_GRADES_FILENAME,
    TerminalBenchRunConfig,
    build_harbor_command,
    format_harbor_model,
    load_terminalbench_grades,
    normalize_harbor_task_name,
    parse_harbor_job_results,
    run_terminalbench_tasks,
)
from agentperf_local.cli import main
from agentperf_local.common.models import read_record

EXPECTED_TB_TASK_IDS = (
    "mteb-retrieve",
    "fix-code-vulnerability",
    "log-summary-date-ranges",
    "vulnerable-secret",
    "nginx-request-logging",
    "sqlite-with-gcov",
    "kv-store-grpc",
    "constraints-scheduling",
)


def test_terminalbench_manifest_profiles_and_stage1_refs() -> None:
    manifest = load_manifest(verify_checksums=True)
    assert manifest.profiles.standard_local.terminalbench_v2_1 is not None
    assert manifest.profiles.standard_local.terminalbench_v2_1.distribution == "harbor"
    assert manifest.profiles.standard_local.terminalbench_v2_1.count == 8
    assert manifest.profiles.standard_local.terminalbench_v2_1.requires_docker is True
    assert manifest.profiles.small_local.terminalbench_v2_1 is None

    tb_manifest = load_terminalbench_id_manifest(verify_checksums=True)
    assert tb_manifest.dataset_version == "2.1"
    assert tb_manifest.harbor_dataset == "terminal-bench/terminal-bench-2-1@6"
    assert tb_manifest.agent == "terminus-2"
    assert tb_manifest.environment == "docker"
    assert tb_manifest.requires_docker is True
    assert tuple(task.id_aa for task in tb_manifest.tasks) == EXPECTED_TB_TASK_IDS

    standard_tb_only = load_stage1_bank("standard", evals=("terminalbench_v2_1",))
    assert tuple(task.id_aa for task in standard_tb_only.terminalbench_tasks) == EXPECTED_TB_TASK_IDS
    assert standard_tb_only.attempts == ()

    with pytest.raises(ValueError, match="does not include eval"):
        load_stage1_bank("small", evals=("ifbench", "bfcl_single_turn", "terminalbench_v2_1"))

    forbidden_keys = {"user_prompt", "system_prompt", "question", "problem", "gold_answer", "answer"}
    for ref_entry in manifest.stage1_references:
        ref_bundle = load_stage1_reference(ref_entry.model_id, verify_checksums=True)
        assert ref_bundle.evals.terminalbench_v2_1 is not None
        assert ref_bundle.evals.terminalbench_v2_1.coverage == 8
        assert set(ref_bundle.evals.terminalbench_v2_1.tasks.keys()) == set(EXPECTED_TB_TASK_IDS)
        raw_doc = orjson.loads((BUNDLED_BATTERY_DIR / ref_entry.file).read_bytes())
        for task_row in raw_doc["evals"]["terminalbench_v2_1"]["tasks"].values():
            assert forbidden_keys.isdisjoint(task_row.keys())


def test_build_harbor_command_dataset_and_local_path(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "harbor_jobs"
    cmd = build_harbor_command(
        harbor_cmd=("uvx", "--from", "harbor", "harbor"),
        task_ids=EXPECTED_TB_TASK_IDS,
        model="qwen3.8-27b-q4",
        base_url="http://127.0.0.1:8000/v1/",
        jobs_dir=jobs_dir,
        job_name="tb21-test",
        temperature=0.2,
        concurrency=12,
    )
    assert cmd[:4] == ["uvx", "--from", "harbor", "harbor"]
    assert cmd[4] == "run"
    assert "--dataset" in cmd and cmd[cmd.index("--dataset") + 1] == "terminal-bench/terminal-bench-2-1@6"
    for task_id in EXPECTED_TB_TASK_IDS:
        assert task_id in cmd
    assert cmd[cmd.index("--agent") + 1] == "terminus-2"
    assert cmd[cmd.index("--model") + 1] == "openai/qwen3.8-27b-q4"
    assert "api_base=http://127.0.0.1:8000/v1" in cmd
    assert "temperature=0.2" in cmd
    assert cmd[cmd.index("--env") + 1] == "docker"
    assert cmd[cmd.index("--n-concurrent") + 1] == "8"
    assert cmd[cmd.index("--n-attempts") + 1] == "1"
    assert "--yes" in cmd
    assert "--force-build" not in cmd

    local_dir = tmp_path / "tb_local"
    local_cmd = build_harbor_command(
        harbor_cmd=("/usr/local/bin/harbor",),
        task_ids=("mteb-retrieve",),
        model="Qwen/Qwen3-32B",
        base_url="http://127.0.0.1:8000/v1",
        jobs_dir=jobs_dir,
        job_name="tb21-local",
        local_dataset_path=local_dir,
        force_build=True,
    )
    assert "--path" in local_cmd and local_cmd[local_cmd.index("--path") + 1] == str(local_dir)
    assert "--dataset" not in local_cmd
    assert "--force-build" in local_cmd
    assert local_cmd[local_cmd.index("--model") + 1] == "openai/Qwen/Qwen3-32B"
    assert format_harbor_model("openai/my-model") == "openai/my-model"
    assert format_harbor_model("Qwen/Qwen3-32B") == "openai/Qwen/Qwen3-32B"


def test_normalize_harbor_task_name_handles_bare_and_namespaced_ids() -> None:
    assert normalize_harbor_task_name("mteb-retrieve") == "mteb-retrieve"
    assert normalize_harbor_task_name("terminal-bench/mteb-retrieve") == "mteb-retrieve"
    assert normalize_harbor_task_name("terminal-bench/mteb-retrieve@6") == "mteb-retrieve"


def _write_trial_result(
    job_dir: Path,
    *,
    task_name: str,
    reward: float,
    output_tokens: int,
    input_tokens: int = 1200,
    exception_info: dict[str, str] | None = None,
) -> None:
    safe_dir = task_name.replace("/", "__")
    trial_dir = job_dir / f"{safe_dir}__trial0"
    trial_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "task_name": task_name,
        "trial_name": f"{safe_dir}__trial0",
        "verifier_result": {"rewards": {"reward": reward}},
        "agent_result": {"n_input_tokens": input_tokens, "n_output_tokens": output_tokens},
        "exception_info": exception_info,
        "started_at": "2026-12-14T10:00:00Z",
        "finished_at": "2026-12-14T10:01:30Z",
    }
    (trial_dir / "result.json").write_bytes(orjson.dumps(payload))


@pytest.mark.parametrize("task_name_prefix", ["", "terminal-bench/"])
def test_terminalbench_runner_parses_trials_resumes_and_scores_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    task_name_prefix: str,
) -> None:
    tb_manifest = load_terminalbench_id_manifest()
    subset = tb_manifest.tasks[:3]
    out_dir = tmp_path / ("tb-run-namespaced" if task_name_prefix else "tb-run-bare")

    monkeypatch.setattr(
        "agentperf_local.accuracy.terminalbench.check_docker_available",
        lambda docker_bin="docker": (True, "27.3.1"),
    )
    monkeypatch.setattr(
        "agentperf_local.accuracy.terminalbench.resolve_harbor_command",
        lambda harbor_bin=None: ("/fake/harbor",),
    )

    recorded_invocations: list[tuple[list[str], dict[str, str]]] = []

    def fake_subprocess_run(
        cmd: list[str],
        *,
        env: dict[str, str],
        stdout: object,
        stderr: object,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        del stdout, stderr, timeout, check
        recorded_invocations.append((list(cmd), dict(env)))
        jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
        job_name = cmd[cmd.index("--job-name") + 1]
        job_dir = jobs_dir / job_name
        requested = [cmd[idx + 1] for idx, tok in enumerate(cmd) if tok == "--include-task-name"]

        if len(recorded_invocations) == 1:
            _write_trial_result(job_dir, task_name=f"{task_name_prefix}{requested[0]}", reward=1.0, output_tokens=7000)
            _write_trial_result(job_dir, task_name=f"{task_name_prefix}{requested[1]}", reward=0.0, output_tokens=7200)
            _write_trial_result(
                job_dir,
                task_name=f"{task_name_prefix}{requested[2]}",
                reward=0.0,
                output_tokens=500,
                exception_info={"exception_type": "ContainerTimeout", "exception_message": "sandbox timed out"},
            )
        else:
            # On resume, only the errored third task should be retried.
            assert requested == [subset[2].id_aa]
            _write_trial_result(job_dir, task_name=f"{task_name_prefix}{requested[0]}", reward=1.0, output_tokens=5000)

        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("agentperf_local.accuracy.terminalbench.subprocess.run", fake_subprocess_run)

    config = TerminalBenchRunConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="local-qwen",
        output_dir=out_dir,
        api_key=SecretStr("secret-local-key"),
        resume=True,
    )

    records_1, grades_1 = run_terminalbench_tasks(config, subset, manifest=tb_manifest)
    assert len(recorded_invocations) == 1
    assert recorded_invocations[0][1]["OPENAI_API_BASE"] == "http://127.0.0.1:8000/v1"
    assert recorded_invocations[0][1]["OPENAI_API_KEY"] == "secret-local-key"
    assert len(records_1) == 3
    assert [g.passed for g in grades_1] == [True, False, False]
    assert [r.status for r in records_1] == ["completed", "completed", "error"]
    assert records_1[0].latency_seconds == pytest.approx(90.0)

    # Resume must skip the 2 completed trials (pass + fail) and only retry the errored trial.
    records_2, grades_2 = run_terminalbench_tasks(config, subset, manifest=tb_manifest)
    assert len(recorded_invocations) == 2
    assert [g.passed for g in grades_2] == [True, False, True]
    assert all(r.status == "completed" for r in records_2)
    assert len(load_recorded_responses(out_dir / RESPONSES_FILENAME)) == 3
    assert len(load_terminalbench_grades(out_dir / TERMINALBENCH_GRADES_FILENAME)) == 3

    # A third call with all 3 completed must make zero Harbor invocations.
    run_terminalbench_tasks(config, subset, manifest=tb_manifest)
    assert len(recorded_invocations) == 2

    # Offline `accuracy score` reads terminalbench_grades.jsonl without invoking Docker or Harbor.
    status = main(["accuracy", "score", str(out_dir), "--reference-model", "qwen3.8-27b"])
    assert status == 0
    capsys.readouterr()
    report = read_record(AccuracyReport, (out_dir / ACCURACY_REPORT_FILENAME).read_bytes(), "accuracy_report.json")
    submission = read_record(
        AccuracySubmissionBundle,
        (out_dir / ACCURACY_SUBMISSION_FILENAME).read_bytes(),
        "accuracy_submission.json",
    )
    assert report.terminalbench.total_attempts == 3
    assert report.terminalbench.pass_count == 2
    assert report.terminalbench.fail_count == 1
    assert report.terminalbench.reference_matched_items == 3
    assert report.terminalbench.token_baseline_source == "native_reference"
    assert len(submission.terminalbench_grades) == 3


def test_missing_docker_raises_and_skips_cleanly_with_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tb_manifest = load_terminalbench_id_manifest()
    monkeypatch.setattr(
        "agentperf_local.accuracy.terminalbench.check_docker_available",
        lambda docker_bin="docker": (False, "Docker daemon is not reachable"),
    )

    config = TerminalBenchRunConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="local-qwen",
        output_dir=tmp_path / "no-docker",
    )
    with pytest.raises(RuntimeError, match=r"Docker.*--profile small.*--skip-unavailable-evals"):
        run_terminalbench_tasks(config, tb_manifest.tasks[:1], manifest=tb_manifest)

    # With --skip-unavailable-evals on CLI, terminalbench_v2_1 is skipped cleanly and reported in skipped_evals.
    out_dir = tmp_path / "cli-skip"
    status = main(
        [
            "accuracy",
            "stage1",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "local-qwen",
            "--output-dir",
            str(out_dir),
            "--profile",
            "standard",
            "--evals",
            "terminalbench_v2_1",
            "--skip-unavailable-evals",
        ]
    )
    assert status == 0
    output = orjson.loads(capsys.readouterr().out)
    assert "terminalbench_v2_1" in output["skipped_evals"]
    assert output["report"]["terminalbench"]["status"] == "PENDING"
    assert output["report"]["overall_status"] == "PENDING"


def _synthetic_tb_ref() -> Stage1ReferenceBundle:
    # Reference passes all 8 tasks (0.0 expected failures) with 5000 median output tokens each.
    tb_tasks = {
        task_id: Stage1RefTask(n_attempts=10, pass_rate=1.0, median_output_tokens=5000.0)
        for task_id in EXPECTED_TB_TASK_IDS
    }
    return Stage1ReferenceBundle(
        schema_version="1.0.0",
        model_id="synthetic-tb-ref",
        reference_label="synthetic-tb-ref-native-bf16",
        evals=Stage1RefEvals(
            hle=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            ifbench=Stage1RefEval(coverage=0, total_tasks=60, tasks={}),
            omniscience_public=Stage1RefEval(coverage=0, total_tasks=150, tasks={}),
            bfcl_single_turn=Stage1RefEval(coverage=0, total_tasks=25, tasks={}),
            terminalbench_v2_1=Stage1RefEval(coverage=8, total_tasks=8, tasks=tb_tasks),
        ),
    )


@pytest.mark.parametrize(
    ("num_failures", "failed_repeats", "token_multiplier", "expected_status"),
    [
        (1, 1, 1.0, "GREEN"),
        (2, 1, 1.0, "YELLOW"),
        # Unconfirmed delta_fails >= 3 (only 1 repeat on failed tasks) stays YELLOW until confirmed.
        (3, 1, 1.0, "YELLOW"),
        # Confirmed delta_fails >= 3 across >= 3 repeats on failed tasks fires RED.
        (3, 3, 1.0, "RED"),
        # Token blowup >= 2.00x with CI low > 1.10x triggers immediate RED even when 8/8 pass.
        (0, 1, 2.2, "RED"),
    ],
)
def test_terminalbench_coding_gating_rules(
    num_failures: int,
    failed_repeats: int,
    token_multiplier: float,
    expected_status: str,
) -> None:
    bank = load_stage1_bank("standard", evals=("terminalbench_v2_1",))
    ref = _synthetic_tb_ref()
    responses: list[Stage1AttemptRecord] = []
    grades: list[TerminalBenchGrade] = []
    for idx, task in enumerate(bank.terminalbench_tasks):
        passed = idx >= num_failures
        reps = 1 if passed else failed_repeats
        tokens = int(round(5000.0 * token_multiplier))
        for rep in range(reps):
            attempt_id = f"terminalbench_v2_1:{task.id_aa}:r{rep}"
            responses.append(
                Stage1AttemptRecord(
                    attempt_id=attempt_id,
                    eval_name="terminalbench_v2_1",
                    id_aa=task.id_aa,
                    repeat_index=rep,
                    rank=task.rank,
                    status="completed",
                    response_text="",
                    output_tokens=tokens,
                    finish_reason="stop",
                    latency_seconds=30.0,
                    cross_model_median_tokens=task.cross_model_median_tokens,
                    created_utc="2026-12-14T00:00:00+00:00",
                )
            )
            grades.append(
                TerminalBenchGrade(
                    attempt_id=attempt_id,
                    id_aa=task.id_aa,
                    repeat_index=rep,
                    passed=passed,
                    reward=1.0 if passed else 0.0,
                    output_tokens=tokens,
                )
            )

    report, _ = score_accuracy_run(
        bank=bank,
        candidate_model="cand-model",
        responses=responses,
        stage1_ref=ref,
        terminalbench_grades=grades,
    )
    assert report.terminalbench.status == expected_status
    assert report.overall_status == expected_status
    assert report.terminalbench.delta_fails == pytest.approx(float(num_failures))
    if expected_status == "YELLOW":
        assert any("+2 confirmation repeats" in reason for reason in report.terminalbench.reasons)
    if token_multiplier >= 2.0:
        assert report.terminalbench.coding_token_ratio == pytest.approx(token_multiplier, abs=0.02)
        assert report.terminalbench.coding_token_ci95_low is not None
        assert report.terminalbench.coding_token_ci95_low > 1.10


def test_parse_harbor_job_results_handles_corrupt_json_and_missing_verifier(tmp_path: Path) -> None:
    tb_manifest = load_terminalbench_id_manifest()
    subset = tb_manifest.tasks[:3]
    job_dir = tmp_path / "job"
    _write_trial_result(job_dir, task_name=subset[0].id_aa, reward=1.0, output_tokens=5000)

    corrupt_dir = job_dir / f"{subset[1].id_aa}__corrupt"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "result.json").write_bytes(b"{not valid json")

    no_verifier_dir = job_dir / f"{subset[2].id_aa}__noverifier"
    no_verifier_dir.mkdir(parents=True)
    (no_verifier_dir / "result.json").write_bytes(
        orjson.dumps({"task_name": subset[2].id_aa, "verifier_result": None, "exception_info": None})
    )

    records, grades = parse_harbor_job_results(job_dir, subset)
    assert [r.status for r in records] == ["completed", "error", "error"]
    assert [g.passed for g in grades] == [True, False, False]
    assert grades[1].error_type == "missing_trial"
    assert grades[2].error_type == "missing_verifier_result"


def test_terminalbench_force_build_flag_and_arm64_emulation_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tb_manifest = load_terminalbench_id_manifest()
    single_task = tb_manifest.tasks[:1]
    monkeypatch.setattr(
        "agentperf_local.accuracy.terminalbench.check_docker_available",
        lambda docker_bin="docker": (True, "27.3.1"),
    )
    monkeypatch.setattr(
        "agentperf_local.accuracy.terminalbench.resolve_harbor_command",
        lambda harbor_bin=None: ("/fake/harbor",),
    )
    monkeypatch.setattr("agentperf_local.accuracy.terminalbench.platform.machine", lambda: "aarch64")

    seen_cmds: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        *,
        env: dict[str, str],
        stdout: object,
        stderr: object,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        del env, stdout, stderr, timeout, check
        seen_cmds.append(list(cmd))
        jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
        job_name = cmd[cmd.index("--job-name") + 1]
        _write_trial_result(
            jobs_dir / job_name,
            task_name=f"terminal-bench/{single_task[0].id_aa}",
            reward=1.0,
            output_tokens=6000,
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("agentperf_local.accuracy.terminalbench.subprocess.run", fake_run)

    # Without --terminalbench-force-build on ARM64: warns about amd64 emulation and omits --force-build.
    run_terminalbench_tasks(
        TerminalBenchRunConfig(
            base_url="http://127.0.0.1:8000/v1",
            model="local-qwen",
            output_dir=tmp_path / "arm64-warn",
            force_build=False,
        ),
        single_task,
        manifest=tb_manifest,
    )
    assert "--force-build" not in seen_cmds[0]
    assert "ARM64 without --terminalbench-force-build" in capsys.readouterr().err

    # With --terminalbench-force-build via CLI: passes --force-build and emits no ARM64 emulation warning.
    status = main(
        [
            "accuracy",
            "stage1",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "local-qwen",
            "--output-dir",
            str(tmp_path / "arm64-force-build"),
            "--profile",
            "standard",
            "--evals",
            "terminalbench_v2_1",
            "--terminalbench-force-build",
        ]
    )
    assert status == 0
    captured = capsys.readouterr()
    assert "ARM64 without --terminalbench-force-build" not in captured.err
    assert "--force-build" in seen_cmds[1]
