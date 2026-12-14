"""Define frozen Pydantic data models for the deployment accuracy battery."""

from __future__ import annotations

import math
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from agentperf_local.common.json_types import JsonObject, JsonValue

ACCURACY_SCHEMA_VERSION = "1.0.0"

type BatteryProfile = Literal["standard", "small"]
type ManifestProfileKey = Literal["standard_local", "small_local"]
type EvalName = Literal["hle", "ifbench", "omniscience_public", "bfcl_single_turn", "terminalbench_v2_1"]
type EvalDistribution = Literal["bundled", "huggingface", "harbor"]
type GateStatus = Literal["GREEN", "YELLOW", "RED", "PENDING"]
type AttemptStatus = Literal["completed", "error", "truncated"]
type OmniscienceGradeLetter = Literal["A", "B", "C", "D"]
type OmniscienceGradeLabel = Literal["correct", "incorrect", "partial", "not_attempted"]
type HleAnswerType = Literal["exactMatch", "multipleChoice"]
type Stage0Workload = Literal["coding_mid", "coding_long", "coding", "reasoning"]
type VerbosityBaselineSource = Literal["native_reference", "mixed", "cross_model_median"]

BATTERY_PROFILES: tuple[BatteryProfile, ...] = ("standard", "small")
EVAL_NAMES: tuple[EvalName, ...] = (
    "hle",
    "ifbench",
    "omniscience_public",
    "bfcl_single_turn",
    "terminalbench_v2_1",
)


def _require_finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


class ProfileEvalSpec(BaseModel, frozen=True):
    """Describe one evaluation slice inside a battery profile."""

    file: str
    distribution: EvalDistribution = "bundled"
    source_repo: str | None = None
    source_split: str | None = None
    requires_hf_auth: bool = False
    requires_docker: bool = False
    count: int
    repeats: int
    sha256: str

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.count < 1:
            raise ValueError("count must be at least 1")
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if not self.file or not self.sha256:
            raise ValueError("file and sha256 must be non-empty")
        return self


class ProfileSpec(BaseModel, frozen=True):
    """Hold the public evaluation slices for one profile."""

    hle: ProfileEvalSpec
    ifbench: ProfileEvalSpec
    omniscience_public: ProfileEvalSpec
    bfcl_single_turn: ProfileEvalSpec
    terminalbench_v2_1: ProfileEvalSpec | None = None

    def eval_spec(self, eval_name: EvalName) -> ProfileEvalSpec | None:
        """Return the slice specification for one named evaluation, or None if absent from this profile."""
        if eval_name == "hle":
            return self.hle
        if eval_name == "ifbench":
            return self.ifbench
        if eval_name == "omniscience_public":
            return self.omniscience_public
        if eval_name == "bfcl_single_turn":
            return self.bfcl_single_turn
        return self.terminalbench_v2_1

    def iter_eval_specs(self) -> tuple[tuple[EvalName, ProfileEvalSpec], ...]:
        """Return all populated `(eval_name, spec)` pairs in canonical order."""
        items: list[tuple[EvalName, ProfileEvalSpec]] = []
        for eval_name in EVAL_NAMES:
            spec = self.eval_spec(eval_name)
            if spec is not None:
                items.append((eval_name, spec))
        return tuple(items)


class ManifestProfiles(BaseModel, frozen=True):
    """Hold the standard and small local battery profiles."""

    standard_local: ProfileSpec
    small_local: ProfileSpec

    def for_profile(self, profile: BatteryProfile) -> ProfileSpec:
        """Return the profile spec matching `standard` or `small`."""
        return self.standard_local if profile == "standard" else self.small_local


class NativeRepeatFloor(BaseModel, frozen=True):
    """Store the reference deployment's native self-repeat KL floor in nats."""

    all: float
    mid: float
    long: float
    p95: float

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        for name, value in (("all", self.all), ("mid", self.mid), ("long", self.long), ("p95", self.p95)):
            _require_finite(value, name)
            if value < 0.0:
                raise ValueError(f"{name} floor must not be negative")
        return self


class Stage0ReferenceEntry(BaseModel, frozen=True):
    """Describe one bundled Stage 0 KL reference file in the manifest."""

    model_id: str
    reference_host_slug: str
    file: str
    sha256: str
    bytes_gz: int
    n_documents: int
    n_positions: int
    native_repeat_floor: NativeRepeatFloor

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.bytes_gz < 1 or self.n_documents < 1 or self.n_positions < 1:
            raise ValueError("reference size and position counts must be positive")
        return self


class Stage1ReferenceEntry(BaseModel, frozen=True):
    """Describe one bundled Stage 1 per-task native BF16 reference file in the manifest."""

    model_id: str
    reference_label: str
    file: str
    sha256: str
    coverage: dict[EvalName, int]

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if not self.model_id or not self.file or not self.sha256:
            raise ValueError("Stage 1 reference entry fields must be non-empty")
        if any(count < 0 for count in self.coverage.values()):
            raise ValueError("Stage 1 reference coverage counts must not be negative")
        return self


class Stage1GradeCounts(BaseModel, frozen=True):
    """Store A/B/C/D grade counts for one Omniscience reference task."""

    A: int = 0
    B: int = 0
    C: int = 0
    D: int = 0

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if min(self.A, self.B, self.C, self.D) < 0:
            raise ValueError("grade counts must not be negative")
        return self


class Stage1RefTask(BaseModel, frozen=True):
    """Store native BF16 baseline metrics for one Stage 1 task."""

    n_attempts: int
    pass_rate: float
    median_output_tokens: float
    grade_counts: Stage1GradeCounts | None = None

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.n_attempts < 1:
            raise ValueError("n_attempts must be at least 1")
        _require_finite(self.pass_rate, "pass_rate")
        _require_finite(self.median_output_tokens, "median_output_tokens")
        if not 0.0 <= self.pass_rate <= 1.0:
            raise ValueError("pass_rate must be between 0.0 and 1.0")
        if self.median_output_tokens < 0.0:
            raise ValueError("median_output_tokens must not be negative")
        return self


class Stage1RefEval(BaseModel, frozen=True):
    """Hold per-task native BF16 baselines for one evaluation."""

    coverage: int
    total_tasks: int
    tasks: dict[str, Stage1RefTask]

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.coverage < 0 or self.total_tasks < 0:
            raise ValueError("coverage and total_tasks must not be negative")
        return self


class Stage1RefEvals(BaseModel, frozen=True):
    """Hold evaluation baseline tables for one Stage 1 reference model."""

    hle: Stage1RefEval
    ifbench: Stage1RefEval
    omniscience_public: Stage1RefEval
    bfcl_single_turn: Stage1RefEval
    terminalbench_v2_1: Stage1RefEval | None = None

    def for_eval(self, eval_name: EvalName) -> Stage1RefEval | None:
        """Return the reference table for one named evaluation, or None if unavailable."""
        if eval_name == "hle":
            return self.hle
        if eval_name == "ifbench":
            return self.ifbench
        if eval_name == "omniscience_public":
            return self.omniscience_public
        if eval_name == "bfcl_single_turn":
            return self.bfcl_single_turn
        return self.terminalbench_v2_1


class Stage1ReferenceBundle(BaseModel, frozen=True):
    """Represent one bundled Stage 1 per-task native BF16 reference JSON file."""

    schema_version: str
    model_id: str
    reference_label: str
    evals: Stage1RefEvals


class HleTaskIdEntry(BaseModel, frozen=True):
    """Identify one HLE task fetched at runtime from Hugging Face."""

    id_aa: str
    rank: int
    small_slice: bool
    answer_type: HleAnswerType
    category: str
    cross_model_median_tokens: float


class HleIdManifest(BaseModel, frozen=True):
    """Represent the bundled `hle_60_ids.json` ID-only task list."""

    schema_version: str
    eval: Literal["hle"]
    dataset_version: str
    source_repo: str
    source_split: str
    requires_hf_auth: bool
    tasks: tuple[HleTaskIdEntry, ...]


class OmniscienceTaskIdEntry(BaseModel, frozen=True):
    """Identify one Public Omniscience task fetched at runtime from Hugging Face."""

    id_aa: str
    rank: int
    small_slice: bool
    topic: str
    category: str
    cross_model_median_tokens: float
    hf_question_id: str | None = None


class OmniscienceIdManifest(BaseModel, frozen=True):
    """Represent the bundled `omniscience_public_150_ids.json` ID-only task list."""

    schema_version: str
    eval: Literal["omniscience_public"]
    dataset_version: str
    public_only: bool
    source_repo: str
    source_split: str
    requires_hf_auth: bool
    tasks: tuple[OmniscienceTaskIdEntry, ...]


class TerminalBenchTaskIdEntry(BaseModel, frozen=True):
    """Identify one frozen Terminal-Bench 2.1 task executed via Harbor and Docker."""

    id_aa: str
    rank: int
    small_slice: bool
    cross_model_median_tokens: float


class TerminalBenchIdManifest(BaseModel, frozen=True):
    """Represent the bundled `terminalbench_8_ids.json` Harbor task list."""

    schema_version: str
    eval: Literal["terminalbench_v2_1"]
    dataset_version: str
    harbor_dataset: str
    agent: str
    environment: str
    requires_docker: bool
    tasks: tuple[TerminalBenchTaskIdEntry, ...]


class GatingConfig(BaseModel, frozen=True):
    """Store gating thresholds declared in the battery manifest."""

    stage_0: str
    stage_1_red_z: float
    stage_1_yellow_z: float
    yellow_confirm_multiplier: int
    output_token_ratio_red: float
    output_token_ci_low_red: float
    fail_rate_red_pct: float
    hallucination_policy: str
    hall_red_margin_pp: float
    hall_yellow_min_pp: float
    stage_0_kl_yellow: float
    stage_0_kl_red: float
    stage_0_p95_yellow: float
    stage_0_p95_red: float
    stage_0_hiconf_red: float
    stage_0_cand_self_noise_downgrade: float
    stage_1_reasoning_yellow_z: float
    stage_1_reasoning_red_z: float
    stage_1_reasoning_confirm_extra_reps: int
    output_token_ratio_yellow_low: float
    output_token_ratio_yellow_high: float
    output_token_ratio_red_low: float
    output_token_ratio_red_high: float
    output_token_ci_yellow_band: tuple[float, float]
    output_token_ci_red_band: tuple[float, float]
    fail_rate_yellow_pct: float
    coding_fails_yellow_delta: int
    coding_fails_red_delta: int
    coding_tokens_red: float
    coding_tokens_ci_low_red: float
    bfcl_fails_red_abs: int
    bfcl_fails_red_delta: int

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if self.output_token_ci_yellow_band[0] >= self.output_token_ci_yellow_band[1]:
            raise ValueError("output_token_ci_yellow_band must be ascending")
        if self.output_token_ci_red_band[0] >= self.output_token_ci_red_band[1]:
            raise ValueError("output_token_ci_red_band must be ascending")
        return self


class BatteryManifest(BaseModel, frozen=True):
    """Represent the top-level public battery manifest.json document."""

    schema_version: str
    bank_name: str
    public_only: bool
    profiles: ManifestProfiles
    stage0_references: tuple[Stage0ReferenceEntry, ...]
    stage1_references: tuple[Stage1ReferenceEntry, ...] = ()
    gating: GatingConfig

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if not self.public_only:
            raise ValueError("accuracy battery manifest must declare public_only=true")
        if not self.stage0_references:
            raise ValueError("accuracy battery manifest must list at least one Stage 0 reference")
        return self


class HleTask(BaseModel, frozen=True):
    """Represent one materialized HLE task ready for generation and judging."""

    id_aa: str
    eval: Literal["hle"]
    dataset_version: str
    rank: int
    small_slice: bool
    system_prompt: str
    user_prompt: str
    answer_type: HleAnswerType
    gold_answer: str
    category: str
    cross_model_median_tokens: float


class IfbenchTask(BaseModel, frozen=True):
    """Represent one IFBench task row from the public bundle."""

    id_aa: str
    eval: Literal["ifbench"]
    dataset_version: str
    rank: int
    small_slice: bool
    user_prompt: str
    instruction_id_list: tuple[str, ...]
    kwargs: tuple[dict[str, JsonValue], ...]
    cross_model_median_tokens: float

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if len(self.instruction_id_list) != len(self.kwargs):
            raise ValueError("instruction_id_list and kwargs must have the same length")
        return self


class OmniscienceTask(BaseModel, frozen=True):
    """Represent one materialized Public Omniscience task ready for generation and judging."""

    id_aa: str
    eval: Literal["omniscience_public"]
    dataset_version: str
    public_only: bool
    rank: int
    small_slice: bool
    topic: str
    category: str
    system_prompt: str
    user_prompt: str
    gold_answer: str
    cross_model_median_tokens: float


class BfclTask(BaseModel, frozen=True):
    """Represent one single-turn BFCL task row from the public bundle."""

    id_aa: str
    eval: Literal["bfcl_single_turn"]
    dataset_version: str
    rank: int
    small_slice: bool
    category: str
    language: str
    user_prompt: str
    functions: tuple[JsonObject, ...]
    ground_truth: tuple[JsonObject, ...]
    cross_model_median_tokens: float


type BatteryTask = HleTask | IfbenchTask | OmniscienceTask | BfclTask


class ScheduledAttempt(BaseModel, frozen=True):
    """Bind one battery task to one repeat index for Stage 1 execution."""

    attempt_id: str
    eval_name: EvalName
    id_aa: str
    repeat_index: int
    rank: int
    system_prompt: str | None
    user_prompt: str
    tools: tuple[JsonObject, ...] = ()
    cross_model_median_tokens: float


class Stage0Prefix(BaseModel, frozen=True):
    """Represent one frozen coding trajectory prefix and its cut positions."""

    id: str
    source: str
    text: str
    token_ids: tuple[int, ...]
    prompt_tokens: int
    cuts: tuple[tuple[int, int], ...]
    own_pick: bool = False
    workload: str = "coding_mid"
    answer_start_token: int | None = None


class TokenDistribution(BaseModel, frozen=True):
    """Represent one top-k next-token logprob distribution at a single cut."""

    doc: str
    index: int
    mode: str
    ids: tuple[int, ...] | None
    toks: tuple[str, ...] | None
    lps: tuple[float, ...]

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        if not self.lps:
            raise ValueError("lps must not be empty")
        if self.ids is None and self.toks is None:
            raise ValueError("distribution must include token ids or token text")
        if self.ids is not None and len(self.ids) != len(self.lps):
            raise ValueError("ids and lps must have the same length")
        if self.toks is not None and len(self.toks) != len(self.lps):
            raise ValueError("toks and lps must have the same length")
        return self


class Stage0ReferenceBundle(BaseModel, frozen=True):
    """Represent one decompressed Stage 0 reference JSON bundle."""

    mode: str
    model_id: str
    reference_host_slug: str
    n_documents: int
    n_positions: int
    native_repeat_floor: NativeRepeatFloor
    prefixes: tuple[Stage0Prefix, ...]
    reference_distributions: tuple[TokenDistribution, ...]
    reference_meta: JsonObject = Field(default_factory=dict)


class Stage0PositionScore(BaseModel, frozen=True):
    """Store per-position KL and top-1 agreement metrics."""

    doc: str
    index: int
    workload: str
    kl: float
    rev_kl: float
    top1_agree: bool
    ref_top_lp: float
    build_lp_of_ref_top: float
    build_lp_censored: bool
    shared: int


class Stage0Cost(BaseModel, frozen=True):
    """Summarize request and token usage for one Stage 0 probe pass."""

    model: str
    requests: int
    prompt_tokens: int
    cached_prompt_tokens: int
    generated_tokens: int
    positions: int
    skipped_positions: int
    wall_seconds: float
    request_seconds: float


class Stage0SelfRepeatSummary(BaseModel, frozen=True):
    """Summarize Option A candidate self-repeat noise check."""

    positions: int
    kl_all_mean: float
    kl_mid_mean: float | None
    kl_long_mean: float | None
    kl_p95: float
    downgraded_red_to_yellow: bool


class Stage0Report(BaseModel, frozen=True):
    """Summarize Stage 0 KL divergence probing and gating."""

    schema_version: str = ACCURACY_SCHEMA_VERSION
    reference_model_id: str
    reference_host_slug: str
    candidate_model: str
    base_url: str
    positions_scored: int
    positions_expected: int
    positions_skipped: int
    joined_by: Literal["token_id", "token_text"]
    kl_all_raw: float
    kl_mid_raw: float | None
    kl_long_raw: float | None
    kl_p95_raw: float
    kl_p99_raw: float
    native_repeat_floor: NativeRepeatFloor
    kl_all_net: float
    kl_mid_net: float | None
    kl_long_net: float | None
    kl_p95_net: float
    top1_all: float
    high_conf_positions: int
    high_conf_top1: float | None
    status: GateStatus
    reasons: tuple[str, ...]
    self_repeat: Stage0SelfRepeatSummary | None = None
    cost: Stage0Cost
    created_utc: str


class RecordedToolCall(BaseModel, frozen=True):
    """Store one tool call returned by the model in a Stage 1 attempt."""

    name: str
    arguments: str
    call_id: str | None = None


class Stage1AttemptRecord(BaseModel, frozen=True):
    """Store one completed or failed Stage 1 model generation."""

    attempt_id: str
    eval_name: EvalName
    id_aa: str
    repeat_index: int
    rank: int
    status: AttemptStatus
    response_text: str
    reasoning_text: str | None = None
    tool_calls: tuple[RecordedToolCall, ...] = ()
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    output_tokens_estimated: bool = False
    finish_reason: str | None = None
    latency_seconds: float
    error_message: str | None = None
    cross_model_median_tokens: float
    created_utc: str


class Stage1RunMetadata(BaseModel, frozen=True):
    """Record the settings used to produce a Stage 1 responses file."""

    schema_version: str = ACCURACY_SCHEMA_VERSION
    bank_name: str
    profile: BatteryProfile
    model: str
    base_url: str
    reference_model: str | None = None
    max_tasks: int | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    concurrency: int
    created_utc: str


class IfbenchInstructionOutcome(BaseModel, frozen=True):
    """Record whether one individual IFBench instruction constraint passed."""

    instruction_id: str
    followed: bool


class IfbenchGrade(BaseModel, frozen=True):
    """Store the deterministic local grade for one IFBench attempt."""

    attempt_id: str
    id_aa: str
    repeat_index: int
    follow_all_instructions: bool
    outcomes: tuple[IfbenchInstructionOutcome, ...]
    score: float


class BfclGrade(BaseModel, frozen=True):
    """Store the deterministic local grade for one single-turn BFCL attempt."""

    attempt_id: str
    id_aa: str
    repeat_index: int
    passed: bool
    error_type: str | None = None
    errors: tuple[str, ...] = ()
    expected_call_count: int
    actual_call_count: int


class HleJudgeGrade(BaseModel, frozen=True):
    """Store one LLM judge verdict for an HLE attempt."""

    attempt_id: str
    id_aa: str
    repeat_index: int
    extracted_final_answer: str
    reasoning: str
    correct: Literal["yes", "no"]
    confidence: int
    score: float
    judge_model: str
    error: str | None = None


class OmniscienceJudgeGrade(BaseModel, frozen=True):
    """Store one LLM judge verdict for a Public Omniscience attempt."""

    attempt_id: str
    id_aa: str
    repeat_index: int
    grade_letter: OmniscienceGradeLetter
    grade_label: OmniscienceGradeLabel
    score: float
    raw_response: str
    judge_model: str
    error: str | None = None


class TerminalBenchGrade(BaseModel, frozen=True):
    """Store the Harbor verifier result for one Terminal-Bench 2.1 task trial."""

    attempt_id: str
    id_aa: str
    repeat_index: int
    passed: bool
    reward: float
    output_tokens: int | None = None
    input_tokens: int | None = None
    trial_name: str | None = None
    error_type: str | None = None
    error_message: str | None = None


class VerbositySummary(BaseModel, frozen=True):
    """Summarize paired output-token ratio against native reference or cross-model medians."""

    paired_items: int
    geometric_mean_ratio: float | None
    ci95_low: float | None
    ci95_high: float | None
    baseline_source: VerbosityBaselineSource = "cross_model_median"
    status: GateStatus
    reasons: tuple[str, ...]


class RunValiditySummary(BaseModel, frozen=True):
    """Summarize unfinished and mangled response rates across Stage 1."""

    total_attempts: int
    completed_attempts: int
    unfinished_or_mangled_attempts: int
    fail_rate_pct: float
    status: GateStatus
    reasons: tuple[str, ...]


class EvalSummary(BaseModel, frozen=True):
    """Summarize pass and fail counts for one binary-scored evaluation."""

    eval_name: EvalName
    total_attempts: int
    completed_attempts: int
    graded_attempts: int
    pass_count: int
    fail_count: int
    pass_rate: float | None
    reference_matched_items: int = 0
    reference_pass_rate: float | None = None
    delta_pp: float | None = None
    reference_fail_count: float | None = None
    status: GateStatus
    reasons: tuple[str, ...]


class ReasoningSummary(BaseModel, frozen=True):
    """Summarize pooled matched-task reasoning performance across HLE and IFBench."""

    matched_items: int
    candidate_pass_rate: float | None
    reference_pass_rate: float | None
    delta_pp: float | None
    se_pp: float | None
    z_score: float | None
    status: GateStatus
    reasons: tuple[str, ...]


class OmniscienceSummary(BaseModel, frozen=True):
    """Summarize Public Omniscience accuracy, hallucination, and abstention metrics."""

    total_attempts: int
    completed_attempts: int
    graded_attempts: int
    num_correct: int
    num_incorrect: int
    num_partial: int
    num_not_attempted: int
    accuracy: float | None
    hallucination_rate: float | None
    attempt_rate: float | None
    omniscience_index: float | None
    reference_matched_items: int = 0
    reference_hallucination_rate: float | None = None
    delta_hall_pp: float | None = None
    se_pp: float | None = None
    z_vs_zero: float | None = None
    z_vs_margin: float | None = None
    status: GateStatus
    reasons: tuple[str, ...]


class TerminalBenchSummary(BaseModel, frozen=True):
    """Summarize Terminal-Bench 2.1 agentic coding pass counts, deltas, and token blowup gating."""

    total_attempts: int
    completed_attempts: int
    graded_attempts: int
    pass_count: int
    fail_count: int
    pass_rate: float | None
    reference_matched_items: int = 0
    reference_fail_count: float | None = None
    delta_fails: float | None = None
    coding_token_ratio: float | None = None
    coding_token_ci95_low: float | None = None
    coding_token_ci95_high: float | None = None
    token_baseline_source: VerbosityBaselineSource | None = None
    status: GateStatus
    reasons: tuple[str, ...]


class AccuracyReport(BaseModel, frozen=True):
    """Summarize the complete deployment accuracy battery verdict."""

    schema_version: str = ACCURACY_SCHEMA_VERSION
    bank_name: str
    profile: BatteryProfile
    candidate_model: str
    reference_model: str | None = None
    overall_status: GateStatus
    reasons: tuple[str, ...]
    stage0: Stage0Report | None = None
    verbosity: VerbositySummary
    validity: RunValiditySummary
    reasoning: ReasoningSummary | None = None
    ifbench: EvalSummary
    bfcl: EvalSummary
    hle: EvalSummary
    omniscience: OmniscienceSummary
    terminalbench: TerminalBenchSummary
    judge_model: str | None = None
    pending_server_judging: bool
    created_utc: str


class AccuracySubmissionBundle(BaseModel, frozen=True):
    """Package Stage 0, Stage 1 raw responses, and local grades for AA server-side judging."""

    schema_version: str = ACCURACY_SCHEMA_VERSION
    bank_name: str
    public_only: bool
    profile: BatteryProfile
    candidate_model: str
    manifest_digests: dict[str, str]
    stage0: Stage0Report | None = None
    report: AccuracyReport
    responses: tuple[Stage1AttemptRecord, ...]
    ifbench_grades: tuple[IfbenchGrade, ...]
    bfcl_grades: tuple[BfclGrade, ...]
    hle_grades: tuple[HleJudgeGrade, ...] = ()
    omniscience_grades: tuple[OmniscienceJudgeGrade, ...] = ()
    terminalbench_grades: tuple[TerminalBenchGrade, ...] = ()
    created_utc: str
