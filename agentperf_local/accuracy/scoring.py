"""Score Stage 0 + Stage 1 accuracy runs and assemble upload-ready submission bundles."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import orjson
from pydantic import BaseModel

from agentperf_local.accuracy._io import write_bytes_atomic
from agentperf_local.accuracy.bfcl_grader import grade_bfcl_response
from agentperf_local.accuracy.bundle import (
    LoadedStage1Bank,
    load_stage1_bank,
    load_stage1_reference,
)
from agentperf_local.accuracy.datasets import DatasetResolutionOptions
from agentperf_local.accuracy.ifbench_grader import grade_ifbench_response
from agentperf_local.accuracy.judge import (
    HLE_GRADES_FILENAME,
    OMNISCIENCE_GRADES_FILENAME,
    OMNISCIENCE_METRIC_MULTIPLIER,
    is_canonical_aa_judge,
    load_hle_grades,
    load_omniscience_grades,
    resolve_judge_reasoning_effort,
)
from agentperf_local.accuracy.models import (
    AccuracyReport,
    AccuracySubmissionBundle,
    BatteryProfile,
    BfclGrade,
    EvalName,
    EvalSummary,
    GateStatus,
    GatingConfig,
    HleJudgeGrade,
    IfbenchGrade,
    IfbenchInstructionOutcome,
    OmniscienceGradeLetter,
    OmniscienceJudgeGrade,
    OmniscienceSummary,
    ReasoningSummary,
    RunValiditySummary,
    Stage0Report,
    Stage1AttemptRecord,
    Stage1ReferenceBundle,
    Stage1RunMetadata,
    TerminalBenchGrade,
    TerminalBenchSummary,
    VerbosityBaselineSource,
    VerbositySummary,
)
from agentperf_local.accuracy.stage0 import STAGE0_POSITIONS_FILENAME, STAGE0_REPORT_FILENAME
from agentperf_local.accuracy.stage1 import (
    RESPONSES_FILENAME,
    STAGE1_META_FILENAME,
    load_recorded_responses,
)
from agentperf_local.accuracy.terminalbench import (
    TERMINALBENCH_GRADES_FILENAME,
    load_terminalbench_grades,
)
from agentperf_local.common.models import read_record

ACCURACY_REPORT_FILENAME = "accuracy_report.json"
ACCURACY_SUBMISSION_FILENAME = "accuracy_submission.json"
_Z_975 = 1.959963984540054
_T_CRIT_975_TABLE: tuple[float, ...] = (
    12.706204736432095,
    4.302652729911275,
    3.182446305284263,
    2.7764451051977987,
    2.5705818366147395,
    2.4469118487916806,
    2.3646242510102993,
    2.3060041350333704,
    2.2621571627409915,
    2.2281388519649385,
    2.200985160082949,
    2.1788128296634177,
    2.1603686564610127,
    2.1447866879169273,
    2.131449545559323,
    2.1199052992210112,
    2.1098155778331806,
    2.10092204024096,
    2.093024054408263,
    2.0859634472658364,
    2.079613844727662,
    2.0738730679040147,
    2.0686576104190406,
    2.0638985616280205,
    2.059538552753294,
    2.055529438642871,
    2.0518305164802833,
    2.048407141795244,
    2.045229642132703,
    2.0422724563012373,
)
_STATUS_ORDER: dict[GateStatus, int] = {"GREEN": 0, "PENDING": 1, "YELLOW": 2, "RED": 3}


class DirectoryScoringInputs(BaseModel, frozen=True):
    """Hold all inputs loaded from an accuracy output directory for offline scoring."""

    bank: LoadedStage1Bank
    candidate_model: str
    responses: tuple[Stage1AttemptRecord, ...]
    stage0_report: Stage0Report | None
    stage1_ref: Stage1ReferenceBundle | None
    hle_grades: tuple[HleJudgeGrade, ...]
    omniscience_grades: tuple[OmniscienceJudgeGrade, ...]
    terminalbench_grades: tuple[TerminalBenchGrade, ...]


def _t_crit_975(df: int) -> float:
    """Return the two-sided 95% (p=0.975) Student's t critical value for `df >= 1`."""
    if df < 1:
        raise ValueError("degrees of freedom must be at least 1")
    if df <= len(_T_CRIT_975_TABLE):
        return _T_CRIT_975_TABLE[df - 1]
    z = _Z_975
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    g4 = (79.0 * z**9 + 776.0 * z**7 + 1482.0 * z**5 - 1920.0 * z**3 - 945.0 * z) / 92160.0
    return z + g1 / df + g2 / (df**2) + g3 / (df**3) + g4 / (df**4)


def clear_stage1_artifacts(output_dir: Path, *, clear_stage0: bool = False) -> None:
    """Remove stale Stage 1 (and optionally Stage 0) artifacts before a fresh `--no-resume` run."""
    names: list[str] = [
        RESPONSES_FILENAME,
        HLE_GRADES_FILENAME,
        OMNISCIENCE_GRADES_FILENAME,
        TERMINALBENCH_GRADES_FILENAME,
        ACCURACY_REPORT_FILENAME,
        ACCURACY_SUBMISSION_FILENAME,
    ]
    if clear_stage0:
        names.extend([STAGE0_REPORT_FILENAME, STAGE0_POSITIONS_FILENAME])
    for name in names:
        path = output_dir / name
        if path.exists():
            path.unlink()


def _worst_status(statuses: Sequence[GateStatus]) -> GateStatus:
    non_pending = [status for status in statuses if status != "PENDING"]
    if not non_pending:
        return "PENDING"
    worst: GateStatus = "GREEN"
    for status in non_pending:
        if _STATUS_ORDER[status] > _STATUS_ORDER[worst]:
            worst = status
    return worst


def is_unfinished_or_mangled(record: Stage1AttemptRecord) -> bool:
    """Return whether one Stage 1 attempt errored, truncated, or returned empty output."""
    if record.status != "completed":
        return True
    if record.eval_name == "terminalbench_v2_1":
        return False
    if record.eval_name == "bfcl_single_turn":
        return not record.tool_calls and not record.response_text.strip()
    return not record.response_text.strip()


def evaluate_run_validity(
    responses: Sequence[Stage1AttemptRecord],
    gating: GatingConfig,
) -> RunValiditySummary:
    """Compute unfinished/mangled attempt rate and apply the run-validity gate."""
    total = len(responses)
    if total == 0:
        return RunValiditySummary(
            total_attempts=0,
            completed_attempts=0,
            unfinished_or_mangled_attempts=0,
            fail_rate_pct=0.0,
            status="PENDING",
            reasons=("no Stage 1 attempts recorded",),
        )
    unfinished = sum(1 for record in responses if is_unfinished_or_mangled(record))
    completed = total - unfinished
    fail_rate_pct = 100.0 * unfinished / total

    status: GateStatus = "GREEN"
    reasons: list[str] = []
    if fail_rate_pct >= gating.fail_rate_red_pct:
        status = "RED"
        reasons.append(f"unfinished/mangled rate {fail_rate_pct:.2f}% >= {gating.fail_rate_red_pct:.1f}%")
    elif fail_rate_pct >= gating.fail_rate_yellow_pct:
        status = "YELLOW"
        reasons.append(f"unfinished/mangled rate {fail_rate_pct:.2f}% >= {gating.fail_rate_yellow_pct:.1f}%")

    return RunValiditySummary(
        total_attempts=total,
        completed_attempts=completed,
        unfinished_or_mangled_attempts=unfinished,
        fail_rate_pct=round(fail_rate_pct, 4),
        status=status,
        reasons=tuple(reasons),
    )


def _compute_paired_token_ratio(
    responses: Sequence[Stage1AttemptRecord],
    *,
    stage1_ref: Stage1ReferenceBundle | None,
) -> tuple[int, float | None, float | None, float | None, VerbosityBaselineSource]:
    by_item: dict[tuple[EvalName, str], list[float]] = defaultdict(list)
    medians: dict[tuple[EvalName, str], float] = {}
    baseline_source: VerbosityBaselineSource = "native_reference" if stage1_ref is not None else "cross_model_median"

    for record in responses:
        # Include truncated/unfinished attempts that emitted output tokens so runaway loops are caught.
        if record.output_tokens is None or record.output_tokens <= 0:
            continue
        key = (record.eval_name, record.id_aa)
        baseline_tokens: float | None = None
        if stage1_ref is not None:
            ref_eval = stage1_ref.evals.for_eval(record.eval_name)
            ref_task = None if ref_eval is None else ref_eval.tasks.get(record.id_aa)
            if ref_task is not None and ref_task.median_output_tokens > 0.0:
                baseline_tokens = ref_task.median_output_tokens
        elif record.cross_model_median_tokens > 0.0:
            baseline_tokens = record.cross_model_median_tokens
        if baseline_tokens is None:
            continue
        by_item[key].append(math.log(float(record.output_tokens)))
        medians[key] = baseline_tokens

    log_ratios: list[float] = [
        statistics.fmean(log_tokens) - math.log(medians[key]) for key, log_tokens in by_item.items()
    ]
    n = len(log_ratios)
    if n == 0:
        return 0, None, None, None, baseline_source

    mean_log = statistics.fmean(log_ratios)
    ratio = math.exp(mean_log)
    if n < 2:
        return n, ratio, None, None, baseline_source

    sd = statistics.stdev(log_ratios)
    se = sd / math.sqrt(n)
    t_crit = _t_crit_975(n - 1)
    ci_low = math.exp(mean_log - t_crit * se)
    ci_high = math.exp(mean_log + t_crit * se)
    return n, ratio, ci_low, ci_high, baseline_source


def evaluate_verbosity(
    responses: Sequence[Stage1AttemptRecord],
    gating: GatingConfig,
    *,
    stage1_ref: Stage1ReferenceBundle | None = None,
) -> VerbositySummary:
    """Compute paired geometric-mean output-token ratio across all Stage 1 evals."""
    n, ratio, ci_low, ci_high, baseline_source = _compute_paired_token_ratio(responses, stage1_ref=stage1_ref)
    if n == 0 or ratio is None:
        return VerbositySummary(
            paired_items=0,
            geometric_mean_ratio=None,
            ci95_low=None,
            ci95_high=None,
            baseline_source=baseline_source,
            status="PENDING",
            reasons=("no paired output-token counts available",),
        )
    if ci_low is None or ci_high is None:
        return VerbositySummary(
            paired_items=n,
            geometric_mean_ratio=round(ratio, 6),
            ci95_low=None,
            ci95_high=None,
            baseline_source=baseline_source,
            status="PENDING",
            reasons=("fewer than 2 paired items available for 95% confidence interval",),
        )

    red_low_band, red_high_band = gating.output_token_ci_red_band
    yellow_low_band, yellow_high_band = gating.output_token_ci_yellow_band

    status: GateStatus = "GREEN"
    reasons: list[str] = []
    if ratio <= gating.output_token_ratio_red_low and ci_high < red_low_band:
        status = "RED"
        reasons.append(
            f"output-token ratio {ratio:.3f}x (95% CI [{ci_low:.3f}x, {ci_high:.3f}x]) "
            f"<= {gating.output_token_ratio_red_low:.2f}x and CI upper < {red_low_band:.2f}x"
        )
    elif ratio >= gating.output_token_ratio_red_high and ci_low > red_high_band:
        status = "RED"
        reasons.append(
            f"output-token ratio {ratio:.3f}x (95% CI [{ci_low:.3f}x, {ci_high:.3f}x]) "
            f">= {gating.output_token_ratio_red_high:.2f}x and CI lower > {red_high_band:.2f}x"
        )
    elif ratio <= gating.output_token_ratio_yellow_low and ci_high < yellow_low_band:
        status = "YELLOW"
        reasons.append(
            f"output-token ratio {ratio:.3f}x (95% CI [{ci_low:.3f}x, {ci_high:.3f}x]) "
            f"<= {gating.output_token_ratio_yellow_low:.2f}x and CI upper < {yellow_low_band:.2f}x"
        )
    elif ratio >= gating.output_token_ratio_yellow_high and ci_low > yellow_high_band:
        status = "YELLOW"
        reasons.append(
            f"output-token ratio {ratio:.3f}x (95% CI [{ci_low:.3f}x, {ci_high:.3f}x]) "
            f">= {gating.output_token_ratio_yellow_high:.2f}x and CI lower > {yellow_high_band:.2f}x"
        )

    return VerbositySummary(
        paired_items=n,
        geometric_mean_ratio=round(ratio, 6),
        ci95_low=round(ci_low, 6),
        ci95_high=round(ci_high, 6),
        baseline_source=baseline_source,
        status=status,
        reasons=tuple(reasons),
    )


def _matched_binary_stats(
    item_scores: dict[str, list[float]],
    eval_name: EvalName,
    stage1_ref: Stage1ReferenceBundle | None,
) -> tuple[int, float | None, float | None, list[tuple[float, int, float, int]]]:
    if stage1_ref is None:
        return 0, None, None, []
    ref_eval = stage1_ref.evals.for_eval(eval_name)
    if ref_eval is None:
        return 0, None, None, []
    ref_tasks = ref_eval.tasks
    matched_rows: list[tuple[float, int, float, int]] = []
    for task_id, scores in item_scores.items():
        ref_task = ref_tasks.get(task_id)
        if ref_task is None or not scores:
            continue
        matched_rows.append((statistics.fmean(scores), len(scores), ref_task.pass_rate, ref_task.n_attempts))
    if not matched_rows:
        return 0, None, None, []
    cand_mean = statistics.fmean(row[0] for row in matched_rows)
    ref_mean = statistics.fmean(row[2] for row in matched_rows)
    delta_pp = 100.0 * (cand_mean - ref_mean)
    return len(matched_rows), round(ref_mean, 6), round(delta_pp, 4), matched_rows


def _evaluate_reasoning_pool(
    matched_rows: Sequence[tuple[float, int, float, int]],
    gating: GatingConfig,
) -> ReasoningSummary | None:
    if not matched_rows:
        return None
    m = len(matched_rows)
    cand_mean = statistics.fmean(row[0] for row in matched_rows)
    ref_mean = statistics.fmean(row[2] for row in matched_rows)
    diffs = [row[0] - row[2] for row in matched_rows]
    mean_d = statistics.fmean(diffs)
    delta_pp = 100.0 * mean_d

    # Exact unbiased empirical paired-difference SE across matched tasks.
    if m >= 2:
        emp_var = sum((diff - mean_d) ** 2 for diff in diffs) / (m * (m - 1))
        se = math.sqrt(emp_var)
    else:
        se = 0.0

    if se == 0.0:
        var_sum = 0.0
        for p_cand, n_cand, p_ref, n_ref in matched_rows:
            n_total = n_cand + n_ref
            p_pool = (p_cand * n_cand + p_ref * n_ref) / n_total
            bessel = n_total / (n_total - 1) if n_total > 1 else 1.0
            var_sum += bessel * p_pool * (1.0 - p_pool) * (1.0 / n_cand + 1.0 / n_ref)
        se = math.sqrt(var_sum) / m if var_sum > 0.0 else 0.0

    se_pp = 100.0 * se
    status: GateStatus = "GREEN"
    reasons: list[str] = []
    z_score: float | None
    if se_pp > 0.0:
        z_val = delta_pp / se_pp
        z_score = round(z_val, 4)
        if z_val <= gating.stage_1_reasoning_red_z:
            status = "RED"
            reasons.append(
                f"pooled reasoning delta {delta_pp:+.2f} pp (z={z_val:.2f} <= {gating.stage_1_reasoning_red_z:.2f}, "
                f"n={m} matched tasks)"
            )
        elif z_val <= gating.stage_1_reasoning_yellow_z:
            status = "YELLOW"
            reasons.append(
                f"pooled reasoning delta {delta_pp:+.2f} pp (z={z_val:.2f} <= {gating.stage_1_reasoning_yellow_z:.2f}, "
                f"n={m} matched tasks)"
            )
    elif delta_pp < 0.0:
        z_score = None
        status = "RED"
        reasons.append(f"pooled reasoning delta {delta_pp:+.2f} pp with zero SE (n={m} matched tasks)")
    else:
        z_score = 0.0

    return ReasoningSummary(
        matched_items=m,
        candidate_pass_rate=round(cand_mean, 6),
        reference_pass_rate=round(ref_mean, 6),
        delta_pp=round(delta_pp, 4),
        se_pp=round(se_pp, 4),
        z_score=z_score,
        status=status,
        reasons=tuple(reasons),
    )


def _summarize_ifbench(
    responses: Sequence[Stage1AttemptRecord],
    grades: Sequence[IfbenchGrade],
    stage1_ref: Stage1ReferenceBundle | None,
) -> tuple[EvalSummary, list[tuple[float, int, float, int]]]:
    ifbench_records = [record for record in responses if record.eval_name == "ifbench"]
    completed = sum(1 for record in ifbench_records if not is_unfinished_or_mangled(record))
    graded = len(grades)
    pass_count = sum(1 for grade in grades if grade.follow_all_instructions)
    fail_count = graded - pass_count
    pass_rate = round(pass_count / graded, 6) if graded > 0 else None

    by_item: dict[str, list[float]] = defaultdict(list)
    for grade in grades:
        by_item[grade.id_aa].append(1.0 if grade.follow_all_instructions else 0.0)
    matched_count, ref_pass_rate, delta_pp, matched_rows = _matched_binary_stats(by_item, "ifbench", stage1_ref)

    status: GateStatus = "GREEN" if graded > 0 else "PENDING"
    summary = EvalSummary(
        eval_name="ifbench",
        total_attempts=len(ifbench_records),
        completed_attempts=completed,
        graded_attempts=graded,
        pass_count=pass_count,
        fail_count=fail_count,
        pass_rate=pass_rate,
        reference_matched_items=matched_count,
        reference_pass_rate=ref_pass_rate,
        delta_pp=delta_pp,
        status=status,
        reasons=(),
    )
    return summary, matched_rows


def _summarize_bfcl(
    responses: Sequence[Stage1AttemptRecord],
    grades: Sequence[BfclGrade],
    gating: GatingConfig,
    stage1_ref: Stage1ReferenceBundle | None,
) -> EvalSummary:
    bfcl_records = [record for record in responses if record.eval_name == "bfcl_single_turn"]
    completed = sum(1 for record in bfcl_records if not is_unfinished_or_mangled(record))
    graded = len(grades)
    pass_count = sum(1 for grade in grades if grade.passed)
    fail_count = graded - pass_count
    pass_rate = round(pass_count / graded, 6) if graded > 0 else None

    by_item: dict[str, list[float]] = defaultdict(list)
    for grade in grades:
        by_item[grade.id_aa].append(1.0 if grade.passed else 0.0)
    matched_count, ref_pass_rate, delta_pp, _ = _matched_binary_stats(by_item, "bfcl_single_turn", stage1_ref)

    ref_fail_count: float | None = None
    red_threshold = float(gating.bfcl_fails_red_abs)
    cand_failed = sum(1.0 - statistics.fmean(scores) for scores in by_item.values())
    if stage1_ref is not None and matched_count > 0:
        ref_tasks = stage1_ref.evals.bfcl_single_turn.tasks
        matched_ids = [task_id for task_id in by_item if task_id in ref_tasks]
        cand_failed = sum(1.0 - statistics.fmean(by_item[task_id]) for task_id in matched_ids)
        expected_ref_fails = sum(1.0 - ref_tasks[task_id].pass_rate for task_id in matched_ids)
        ref_fail_count = round(expected_ref_fails, 4)
        red_threshold = max(float(gating.bfcl_fails_red_abs), expected_ref_fails + float(gating.bfcl_fails_red_delta))

    status: GateStatus = "GREEN" if graded > 0 else "PENDING"
    reasons: list[str] = []
    if graded > 0 and cand_failed >= red_threshold - 1e-9:
        status = "RED"
        if ref_fail_count is not None:
            reasons.append(
                f"BFCL tool-calling failures {cand_failed:.2f}/{matched_count} >= {red_threshold:.2f} "
                f"(native reference expected {ref_fail_count:.2f} fails)"
            )
        else:
            reasons.append(f"BFCL tool-calling failures {cand_failed:.2f}/{len(by_item)} >= {red_threshold:.2f}")

    return EvalSummary(
        eval_name="bfcl_single_turn",
        total_attempts=len(bfcl_records),
        completed_attempts=completed,
        graded_attempts=graded,
        pass_count=pass_count,
        fail_count=fail_count,
        pass_rate=pass_rate,
        reference_matched_items=matched_count,
        reference_pass_rate=ref_pass_rate,
        delta_pp=delta_pp,
        reference_fail_count=ref_fail_count,
        status=status,
        reasons=tuple(reasons),
    )


def _summarize_hle(
    responses: Sequence[Stage1AttemptRecord],
    grades: Sequence[HleJudgeGrade],
    stage1_ref: Stage1ReferenceBundle | None,
) -> tuple[EvalSummary, list[tuple[float, int, float, int]]]:
    hle_records = [record for record in responses if record.eval_name == "hle"]
    completed = sum(1 for record in hle_records if not is_unfinished_or_mangled(record))
    valid_grades = [grade for grade in grades if grade.error is None]
    valid_by_attempt = {grade.attempt_id: grade for grade in valid_grades}

    by_item: dict[str, list[float]] = defaultdict(list)
    graded = 0
    pass_count = 0
    unjudged_completed = 0
    if hle_records:
        for record in hle_records:
            if is_unfinished_or_mangled(record):
                graded += 1
                by_item[record.id_aa].append(0.0)
                continue
            grade = valid_by_attempt.get(record.attempt_id)
            if grade is None:
                unjudged_completed += 1
                continue
            graded += 1
            passed = grade.correct == "yes"
            if passed:
                pass_count += 1
            by_item[record.id_aa].append(1.0 if passed else 0.0)
    else:
        for grade in valid_grades:
            graded += 1
            passed = grade.correct == "yes"
            if passed:
                pass_count += 1
            by_item[grade.id_aa].append(1.0 if passed else 0.0)

    fail_count = graded - pass_count
    pass_rate = round(pass_count / graded, 6) if graded > 0 else None
    matched_count, ref_pass_rate, delta_pp, matched_rows = _matched_binary_stats(by_item, "hle", stage1_ref)

    status: GateStatus = "GREEN" if graded > 0 and unjudged_completed == 0 else "PENDING"
    reasons = () if status == "GREEN" else ("awaiting LLM judge (local --judge-* or AA server-side)",)
    summary = EvalSummary(
        eval_name="hle",
        total_attempts=len(hle_records),
        completed_attempts=completed,
        graded_attempts=graded,
        pass_count=pass_count,
        fail_count=fail_count,
        pass_rate=pass_rate,
        reference_matched_items=matched_count,
        reference_pass_rate=ref_pass_rate,
        delta_pp=delta_pp,
        status=status,
        reasons=reasons,
    )
    return summary, matched_rows


def _summarize_omniscience(
    responses: Sequence[Stage1AttemptRecord],
    grades: Sequence[OmniscienceJudgeGrade],
    gating: GatingConfig,
    stage1_ref: Stage1ReferenceBundle | None,
) -> OmniscienceSummary:
    omni_records = [record for record in responses if record.eval_name == "omniscience_public"]
    completed = sum(1 for record in omni_records if not is_unfinished_or_mangled(record))
    valid_grades = [grade for grade in grades if grade.error is None]
    graded = len(valid_grades)
    num_correct = sum(1 for grade in valid_grades if grade.grade_letter == "A")
    num_incorrect = sum(1 for grade in valid_grades if grade.grade_letter == "B")
    num_partial = sum(1 for grade in valid_grades if grade.grade_letter == "C")
    num_not_attempted = sum(1 for grade in valid_grades if grade.grade_letter == "D")

    if graded == 0:
        return OmniscienceSummary(
            total_attempts=len(omni_records),
            completed_attempts=completed,
            graded_attempts=0,
            num_correct=0,
            num_incorrect=0,
            num_partial=0,
            num_not_attempted=0,
            accuracy=None,
            hallucination_rate=None,
            attempt_rate=None,
            omniscience_index=None,
            status="PENDING",
            reasons=("awaiting LLM judge (local --judge-* or AA server-side)",),
        )

    hall_denom = num_incorrect + num_partial + num_not_attempted
    hallucination_rate = num_incorrect / hall_denom if hall_denom > 0 else 0.0
    attempt_rate = (num_correct + num_incorrect + num_partial) / graded
    accuracy = num_correct / graded
    omniscience_index = OMNISCIENCE_METRIC_MULTIPLIER * (num_correct - num_incorrect) / graded

    ref_matched_items = 0
    ref_hall_rate: float | None = None
    delta_hall_pp: float | None = None
    se_pp: float | None = None
    z_vs_zero: float | None = None
    z_vs_margin: float | None = None
    chat_template_diagnostic = False
    status: GateStatus = "GREEN"
    reasons: list[str] = []

    if stage1_ref is not None:
        ref_tasks = stage1_ref.evals.omniscience_public.tasks
        cand_by_id: dict[str, list[OmniscienceGradeLetter]] = defaultdict(list)
        for grade in valid_grades:
            cand_by_id[grade.id_aa].append(grade.grade_letter)

        # Equal-task-weighted (a_c, b_c, a_r, b_r) avoids pooling unequal reference n_attempts.
        matched_rates: list[tuple[float, float, float, float]] = []
        for task_id, letters in cand_by_id.items():
            ref_task = ref_tasks.get(task_id)
            if ref_task is None or ref_task.grade_counts is None:
                continue
            counts = ref_task.grade_counts
            total_r = counts.A + counts.B + counts.C + counts.D
            if total_r <= 0:
                continue
            a_r = counts.A / total_r
            b_r = counts.B / total_r
            a_c = sum(1 for letter in letters if letter == "A") / len(letters)
            b_c = sum(1 for letter in letters if letter == "B") / len(letters)
            matched_rates.append((a_c, b_c, a_r, b_r))

        ref_matched_items = len(matched_rates)
        if matched_rates:
            mean_a_c = statistics.fmean(row[0] for row in matched_rates)
            mean_b_c = statistics.fmean(row[1] for row in matched_rates)
            mean_a_r = statistics.fmean(row[2] for row in matched_rates)
            mean_b_r = statistics.fmean(row[3] for row in matched_rates)
            denom_c = 1.0 - mean_a_c
            denom_r = 1.0 - mean_a_r
            if denom_c > 0.0 and denom_r > 0.0:
                h_c = mean_b_c / denom_c
                h_r = mean_b_r / denom_r
                ref_hall_rate = round(h_r, 6)
                delta_val = 100.0 * (h_c - h_r)
                delta_hall_pp = round(delta_val, 4)

                if ref_matched_items >= 2:
                    psis = [
                        ((b_c - h_c * (1.0 - a_c)) / denom_c) - ((b_r - h_r * (1.0 - a_r)) / denom_r)
                        for a_c, b_c, a_r, b_r in matched_rates
                    ]
                    mean_psi = statistics.fmean(psis)
                    se_pp_val = 100.0 * math.sqrt(
                        sum((psi - mean_psi) ** 2 for psi in psis) / (ref_matched_items * (ref_matched_items - 1))
                    )
                    se_pp = round(se_pp_val, 4)
                    z0 = delta_val / se_pp_val if se_pp_val > 0.0 else 0.0
                    zm = (delta_val - gating.hall_red_margin_pp) / se_pp_val if se_pp_val > 0.0 else 0.0
                    z_vs_zero = round(z0, 4)
                    z_vs_margin = round(zm, 4)

                    if (se_pp_val > 0.0 and zm >= gating.stage_1_red_z) or (
                        se_pp_val == 0.0 and delta_val > gating.hall_red_margin_pp
                    ):
                        status = "RED"
                        reasons.append(
                            f"hallucination rate {delta_val:+.2f} pp vs reference "
                            f"((delta - {gating.hall_red_margin_pp:.1f})/SE = {zm:.2f} >= {gating.stage_1_red_z:.2f})"
                        )
                    elif delta_val >= gating.hall_yellow_min_pp and (z0 >= gating.stage_1_red_z or se_pp_val == 0.0):
                        status = "YELLOW"
                        reasons.append(
                            f"hallucination rate {delta_val:+.2f} pp vs reference "
                            f"(>= {gating.hall_yellow_min_pp:.1f} pp, z={z0:.2f} >= {gating.stage_1_red_z:.2f})"
                        )

                if delta_val <= -gating.hall_yellow_min_pp:
                    chat_template_diagnostic = True
                    reasons.append(
                        f"diagnostic: hallucination rate {delta_val:+.2f} pp vs reference "
                        f"(<= -{gating.hall_yellow_min_pp:.1f} pp); inspect chat template or abstention formatting"
                    )

    return OmniscienceSummary(
        total_attempts=len(omni_records),
        completed_attempts=completed,
        graded_attempts=graded,
        num_correct=num_correct,
        num_incorrect=num_incorrect,
        num_partial=num_partial,
        num_not_attempted=num_not_attempted,
        accuracy=round(accuracy, 6),
        hallucination_rate=round(hallucination_rate, 6),
        attempt_rate=round(attempt_rate, 6),
        omniscience_index=round(omniscience_index, 4),
        reference_matched_items=ref_matched_items,
        reference_hallucination_rate=ref_hall_rate,
        delta_hall_pp=delta_hall_pp,
        se_pp=se_pp,
        z_vs_zero=z_vs_zero,
        z_vs_margin=z_vs_margin,
        chat_template_diagnostic=chat_template_diagnostic,
        status=status,
        reasons=tuple(reasons),
    )


def _summarize_terminalbench(
    responses: Sequence[Stage1AttemptRecord],
    grades: Sequence[TerminalBenchGrade],
    gating: GatingConfig,
    stage1_ref: Stage1ReferenceBundle | None,
) -> TerminalBenchSummary:
    tb_records = [record for record in responses if record.eval_name == "terminalbench_v2_1"]
    grade_by_attempt = {grade.attempt_id: grade for grade in grades}

    if not tb_records and not grades:
        return TerminalBenchSummary(
            total_attempts=0,
            completed_attempts=0,
            graded_attempts=0,
            pass_count=0,
            fail_count=0,
            pass_rate=None,
            status="PENDING",
            reasons=(),
        )

    # Every Terminal-Bench attempt (including errored/unfinished trials) counts toward pass/fail.
    attempt_outcomes: list[tuple[str, bool]] = []
    if tb_records:
        completed = sum(1 for record in tb_records if record.status == "completed")
        for record in tb_records:
            grade = grade_by_attempt.get(record.attempt_id)
            passed = record.status == "completed" and grade is not None and grade.passed
            attempt_outcomes.append((record.id_aa, passed))
        total_attempts = len(tb_records)
    else:
        completed = sum(1 for grade in grades if grade.error_type is None)
        for grade in grades:
            attempt_outcomes.append((grade.id_aa, grade.error_type is None and grade.passed))
        total_attempts = len(grades)

    graded_attempts = len(attempt_outcomes)
    pass_count = sum(1 for _, passed in attempt_outcomes if passed)
    fail_count = graded_attempts - pass_count
    pass_rate = round(pass_count / graded_attempts, 6) if graded_attempts > 0 else None

    by_task: dict[str, list[bool]] = defaultdict(list)
    for task_id, passed in attempt_outcomes:
        by_task[task_id].append(passed)

    ref_matched_items = 0
    ref_fail_count: float | None = None
    delta_fails: float | None = None
    failed_rep_counts: list[int] = []
    ref_tb = None if stage1_ref is None else stage1_ref.evals.terminalbench_v2_1
    if ref_tb is not None:
        matched_ids = [task_id for task_id in by_task if task_id in ref_tb.tasks]
        ref_matched_items = len(matched_ids)
        if matched_ids:
            cand_failed = 0.0
            expected_ref_fails = 0.0
            for task_id in matched_ids:
                outcomes = by_task[task_id]
                p_c = statistics.fmean(1.0 if ok else 0.0 for ok in outcomes)
                cand_failed += 1.0 - p_c
                expected_ref_fails += 1.0 - ref_tb.tasks[task_id].pass_rate
                if p_c < 1.0:
                    failed_rep_counts.append(len(outcomes))
            ref_fail_count = round(expected_ref_fails, 4)
            delta_fails = round(cand_failed - expected_ref_fails, 4)

    paired_n, token_ratio, ci_low, ci_high, token_source = _compute_paired_token_ratio(
        tb_records, stage1_ref=stage1_ref
    )
    resolved_token_source = token_source if paired_n > 0 else None

    red_reasons: list[str] = []
    yellow_reasons: list[str] = []

    if delta_fails is not None:
        confirmed = bool(failed_rep_counts) and all(count >= 3 for count in failed_rep_counts)
        if delta_fails >= gating.coding_fails_red_delta and confirmed:
            red_reasons.append(
                f"coding failures delta +{delta_fails:.2f} >= {gating.coding_fails_red_delta} "
                f"(confirmed across >=3 repeats on failed tasks; native ref {ref_fail_count:.2f})"
            )
        elif delta_fails >= gating.coding_fails_red_delta:
            yellow_reasons.append(
                f"coding failures delta +{delta_fails:.2f} >= {gating.coding_fails_red_delta} "
                "(unconfirmed; +2 confirmation repeats required on failed tasks)"
            )
        elif delta_fails >= gating.coding_fails_yellow_delta:
            yellow_reasons.append(
                f"coding failures delta +{delta_fails:.2f} >= {gating.coding_fails_yellow_delta} "
                "(+2 confirmation repeats recommended on failed tasks)"
            )

    if (
        token_ratio is not None
        and ci_low is not None
        and ci_high is not None
        and token_ratio >= gating.coding_tokens_red
        and ci_low > gating.coding_tokens_ci_low_red
    ):
        red_reasons.append(
            f"coding output-token ratio {token_ratio:.3f}x (95% CI [{ci_low:.3f}x, {ci_high:.3f}x]) "
            f">= {gating.coding_tokens_red:.2f}x and CI lower > {gating.coding_tokens_ci_low_red:.2f}x"
        )

    status: GateStatus
    reasons: tuple[str, ...]
    if red_reasons:
        status = "RED"
        reasons = tuple(red_reasons)
    elif yellow_reasons:
        status = "YELLOW"
        reasons = tuple(yellow_reasons)
    else:
        status = "GREEN"
        reasons = ()

    return TerminalBenchSummary(
        total_attempts=total_attempts,
        completed_attempts=completed,
        graded_attempts=graded_attempts,
        pass_count=pass_count,
        fail_count=fail_count,
        pass_rate=pass_rate,
        reference_matched_items=ref_matched_items,
        reference_fail_count=ref_fail_count,
        delta_fails=delta_fails,
        coding_token_ratio=round(token_ratio, 6) if token_ratio is not None else None,
        coding_token_ci95_low=round(ci_low, 6) if ci_low is not None else None,
        coding_token_ci95_high=round(ci_high, 6) if ci_high is not None else None,
        token_baseline_source=resolved_token_source,
        status=status,
        reasons=reasons,
    )


def score_accuracy_run(
    *,
    bank: LoadedStage1Bank,
    candidate_model: str,
    responses: Sequence[Stage1AttemptRecord],
    stage0_report: Stage0Report | None = None,
    stage1_ref: Stage1ReferenceBundle | None = None,
    hle_grades: Sequence[HleJudgeGrade] = (),
    omniscience_grades: Sequence[OmniscienceJudgeGrade] = (),
    terminalbench_grades: Sequence[TerminalBenchGrade] = (),
    judge_model: str | None = None,
    judge_reasoning_effort: str | None = None,
) -> tuple[AccuracyReport, AccuracySubmissionBundle]:
    """Run local deterministic graders, apply gating rules, and build the submission bundle."""
    ifbench_by_id = bank.ifbench_by_id()
    bfcl_by_id = bank.bfcl_by_id()

    ifbench_grades: list[IfbenchGrade] = []
    bfcl_grades: list[BfclGrade] = []
    for record in responses:
        unfinished = is_unfinished_or_mangled(record)
        if record.eval_name == "ifbench":
            if_task = ifbench_by_id.get(record.id_aa)
            if if_task is not None:
                if unfinished:
                    ifbench_grades.append(
                        IfbenchGrade(
                            attempt_id=record.attempt_id,
                            id_aa=record.id_aa,
                            repeat_index=record.repeat_index,
                            follow_all_instructions=False,
                            outcomes=tuple(
                                IfbenchInstructionOutcome(instruction_id=iid, followed=False)
                                for iid in if_task.instruction_id_list
                            ),
                            score=0.0,
                        )
                    )
                else:
                    ifbench_grades.append(
                        grade_ifbench_response(if_task, record.response_text, repeat_index=record.repeat_index)
                    )
        elif record.eval_name == "bfcl_single_turn":
            bfcl_task = bfcl_by_id.get(record.id_aa)
            if bfcl_task is not None:
                if unfinished:
                    error_type = record.status if record.status != "completed" else "empty_response"
                    bfcl_grades.append(
                        BfclGrade(
                            attempt_id=record.attempt_id,
                            id_aa=record.id_aa,
                            repeat_index=record.repeat_index,
                            passed=False,
                            error_type=error_type,
                            errors=(record.error_message or f"attempt {error_type}",),
                            expected_call_count=len(bfcl_task.ground_truth),
                            actual_call_count=len(record.tool_calls),
                        )
                    )
                else:
                    bfcl_grades.append(
                        grade_bfcl_response(bfcl_task, record.tool_calls, repeat_index=record.repeat_index)
                    )

    gating = bank.manifest.gating
    validity = evaluate_run_validity(responses, gating)
    verbosity = evaluate_verbosity(responses, gating, stage1_ref=stage1_ref)
    ifbench_summary, ifbench_matched = _summarize_ifbench(responses, ifbench_grades, stage1_ref)
    bfcl_summary = _summarize_bfcl(responses, bfcl_grades, gating, stage1_ref)
    hle_summary, hle_matched = _summarize_hle(responses, hle_grades, stage1_ref)
    reasoning_summary = _evaluate_reasoning_pool([*hle_matched, *ifbench_matched], gating)
    omni_summary = _summarize_omniscience(responses, omniscience_grades, gating, stage1_ref)
    tb_summary = _summarize_terminalbench(responses, terminalbench_grades, gating, stage1_ref)

    valid_hle_ids = {grade.attempt_id for grade in hle_grades if grade.error is None}
    valid_omni_ids = {grade.attempt_id for grade in omniscience_grades if grade.error is None}
    pending_server_judging = any(
        not is_unfinished_or_mangled(record) and record.attempt_id not in valid_hle_ids
        for record in responses
        if record.eval_name == "hle"
    ) or any(
        not is_unfinished_or_mangled(record) and record.attempt_id not in valid_omni_ids
        for record in responses
        if record.eval_name == "omniscience_public"
    )

    stage1_statuses: list[GateStatus] = [
        validity.status,
        verbosity.status,
        ifbench_summary.status,
        bfcl_summary.status,
        hle_summary.status,
        omni_summary.status,
        tb_summary.status,
    ]
    if reasoning_summary is not None:
        stage1_statuses.append(reasoning_summary.status)

    stage1_non_pending = [status for status in stage1_statuses if status != "PENDING"]
    stage1_all_green = (
        bool(responses)
        and not pending_server_judging
        and bool(stage1_non_pending)
        and all(status == "GREEN" for status in stage1_non_pending)
    )
    stage0_noise_yellow_cleared = (
        stage0_report is not None
        and stage0_report.status == "YELLOW"
        and stage0_report.self_repeat is not None
        and stage0_report.self_repeat.downgraded_red_to_yellow
        and stage1_all_green
    )

    gate_statuses: list[GateStatus] = list(stage1_statuses)
    all_reasons: list[str] = []
    if stage0_report is not None:
        if not stage0_noise_yellow_cleared:
            gate_statuses.append(stage0_report.status)
        all_reasons.extend(f"stage0: {reason}" for reason in stage0_report.reasons)
    if reasoning_summary is not None:
        all_reasons.extend(
            f"reasoning: {reason}"
            for reason in reasoning_summary.reasons
            if reasoning_summary.status in {"YELLOW", "RED"}
        )
    all_reasons.extend(f"validity: {reason}" for reason in validity.reasons if validity.status in {"YELLOW", "RED"})
    all_reasons.extend(f"verbosity: {reason}" for reason in verbosity.reasons if verbosity.status in {"YELLOW", "RED"})
    all_reasons.extend(f"bfcl: {reason}" for reason in bfcl_summary.reasons if bfcl_summary.status in {"YELLOW", "RED"})
    all_reasons.extend(
        f"omniscience: {reason}"
        for reason in omni_summary.reasons
        if omni_summary.status in {"YELLOW", "RED"} or omni_summary.chat_template_diagnostic
    )
    all_reasons.extend(
        f"terminalbench: {reason}" for reason in tb_summary.reasons if tb_summary.status in {"YELLOW", "RED"}
    )

    overall_status = _worst_status(gate_statuses)
    if stage0_report is None and not responses and not terminalbench_grades:
        all_reasons.append("no Stage 0 or Stage 1 results found")
    resolved_judge_model = judge_model
    if resolved_judge_model is None:
        if hle_grades:
            resolved_judge_model = hle_grades[0].judge_model
        elif omniscience_grades:
            resolved_judge_model = omniscience_grades[0].judge_model
    resolved_judge_effort = (
        judge_reasoning_effort
        if judge_reasoning_effort is not None
        else (
            resolve_judge_reasoning_effort(resolved_judge_model, None)
            if resolved_judge_model is not None and judge_model is None
            else None
        )
    )
    canonical_judge_match = (
        is_canonical_aa_judge(resolved_judge_model, resolved_judge_effort) if resolved_judge_model is not None else None
    )
    resolved_reference_model = (
        stage1_ref.model_id
        if stage1_ref is not None
        else (stage0_report.reference_model_id if stage0_report is not None else None)
    )

    now_utc = datetime.now(UTC).isoformat()
    report = AccuracyReport(
        bank_name=bank.manifest.bank_name,
        profile=bank.profile,
        candidate_model=candidate_model,
        reference_model=resolved_reference_model,
        overall_status=overall_status,
        reasons=tuple(all_reasons),
        stage0=stage0_report,
        verbosity=verbosity,
        validity=validity,
        reasoning=reasoning_summary,
        ifbench=ifbench_summary,
        bfcl=bfcl_summary,
        hle=hle_summary,
        omniscience=omni_summary,
        terminalbench=tb_summary,
        judge_model=resolved_judge_model,
        judge_reasoning_effort=resolved_judge_effort,
        canonical_judge_match=canonical_judge_match,
        pending_server_judging=pending_server_judging,
        created_utc=now_utc,
    )
    submission = AccuracySubmissionBundle(
        bank_name=bank.manifest.bank_name,
        public_only=bank.manifest.public_only,
        profile=bank.profile,
        candidate_model=candidate_model,
        manifest_digests=dict(bank.manifest_digests),
        stage0=stage0_report,
        report=report,
        responses=tuple(responses),
        ifbench_grades=tuple(ifbench_grades),
        bfcl_grades=tuple(bfcl_grades),
        hle_grades=tuple(hle_grades),
        omniscience_grades=tuple(omniscience_grades),
        terminalbench_grades=tuple(terminalbench_grades),
        created_utc=now_utc,
    )
    return report, submission


def write_scoring_artifacts(
    output_dir: Path,
    report: AccuracyReport,
    submission: AccuracySubmissionBundle,
) -> tuple[Path, Path]:
    """Write `accuracy_report.json` and `accuracy_submission.json` atomically into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / ACCURACY_REPORT_FILENAME
    submission_path = output_dir / ACCURACY_SUBMISSION_FILENAME
    write_bytes_atomic(
        report_path,
        orjson.dumps(report.model_dump(mode="json"), option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE),
    )
    write_bytes_atomic(
        submission_path,
        orjson.dumps(submission.model_dump(mode="json"), option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE),
    )
    return report_path, submission_path


def load_directory_inputs(
    output_dir: Path,
    *,
    bundle_dir: Path | None = None,
    profile_override: BatteryProfile | None = None,
    reference_model_override: str | None = None,
    dataset_options: DatasetResolutionOptions | None = None,
    require_prompts: bool = False,
    skip_unavailable_evals: bool = False,
) -> DirectoryScoringInputs:
    """Load Stage 0 report, Stage 1 metadata/responses, optional Stage 1 reference, and cached grades."""
    if not output_dir.is_dir():
        raise FileNotFoundError(f"accuracy output directory not found: {output_dir}")
    meta_path = output_dir / STAGE1_META_FILENAME
    stage0_path = output_dir / STAGE0_REPORT_FILENAME
    responses_path = output_dir / RESPONSES_FILENAME

    meta: Stage1RunMetadata | None = (
        read_record(Stage1RunMetadata, meta_path.read_bytes(), str(meta_path)) if meta_path.is_file() else None
    )
    stage0: Stage0Report | None = (
        read_record(Stage0Report, stage0_path.read_bytes(), str(stage0_path)) if stage0_path.is_file() else None
    )
    if meta is not None and stage0 is not None and stage0.candidate_model != meta.model:
        raise ValueError(
            f"cannot score {output_dir}: Stage 0 candidate_model {stage0.candidate_model!r} "
            f"does not match Stage 1 model {meta.model!r}"
        )

    responses = load_recorded_responses(responses_path)
    hle_grades = load_hle_grades(output_dir / HLE_GRADES_FILENAME)
    omni_grades = load_omniscience_grades(output_dir / OMNISCIENCE_GRADES_FILENAME)
    tb_grades = load_terminalbench_grades(output_dir / TERMINALBENCH_GRADES_FILENAME)

    profile: BatteryProfile = (
        profile_override if profile_override is not None else (meta.profile if meta is not None else "standard")
    )
    candidate_model = meta.model if meta is not None else (stage0.candidate_model if stage0 is not None else "unknown")

    evals_needed: list[EvalName] = ["ifbench", "bfcl_single_turn"]
    if require_prompts:
        present_evals = {record.eval_name for record in responses}
        if "hle" in present_evals:
            evals_needed.append("hle")
        if "omniscience_public" in present_evals:
            evals_needed.append("omniscience_public")

    bank = load_stage1_bank(
        profile,
        bundle_dir,
        verify_checksums=True,
        evals=evals_needed,
        dataset_options=dataset_options,
        skip_unavailable_evals=skip_unavailable_evals,
        require_prompts=require_prompts,
    )

    resolved_ref_id = (
        reference_model_override
        if reference_model_override is not None
        else (
            meta.reference_model
            if meta is not None and meta.reference_model is not None
            else (stage0.reference_model_id if stage0 is not None else None)
        )
    )
    stage1_ref = (
        load_stage1_reference(resolved_ref_id, bundle_dir, verify_checksums=False, manifest=bank.manifest)
        if resolved_ref_id is not None
        else None
    )
    return DirectoryScoringInputs(
        bank=bank,
        candidate_model=candidate_model,
        responses=responses,
        stage0_report=stage0,
        stage1_ref=stage1_ref,
        hle_grades=hle_grades,
        omniscience_grades=omni_grades,
        terminalbench_grades=tb_grades,
    )
