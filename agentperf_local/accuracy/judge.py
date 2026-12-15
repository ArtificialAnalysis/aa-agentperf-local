"""OpenAI-compatible LLM judge for HLE and Public Omniscience (canonical AA judge: gpt-5.6-luna)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import httpx
import orjson
from pydantic import BaseModel, SecretStr, model_validator

from agentperf_local.accuracy._io import append_jsonl_record, load_jsonl_by_attempt_id
from agentperf_local.accuracy.models import (
    EvalName,
    HleJudgeGrade,
    HleTask,
    OmniscienceGradeLabel,
    OmniscienceGradeLetter,
    OmniscienceJudgeGrade,
    OmniscienceTask,
    Stage1AttemptRecord,
)
from agentperf_local.client.endpoint import (
    MEASURED_USER_AGENT,
    normalize_base_url,
    url_is_cleartext_remote,
)
from agentperf_local.common.json_types import JsonObject, normalize_json_object

HLE_GRADES_FILENAME = "hle_judge_grades.jsonl"
OMNISCIENCE_GRADES_FILENAME = "omniscience_judge_grades.jsonl"
AA_JUDGE_BASE_URL = "https://api.openai.com/v1"
AA_JUDGE_MODEL = "gpt-5.6-luna"
AA_JUDGE_REASONING_EFFORT = "medium"
JUDGE_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "none")
LLM_JUDGED_EVALS: frozenset[EvalName] = frozenset(("hle", "omniscience_public"))
DEFAULT_JUDGE_CONCURRENCY = 8
DEFAULT_JUDGE_TIMEOUT_SECONDS = 120.0
DEFAULT_JUDGE_MAX_RETRIES = 3
OMNISCIENCE_METRIC_MULTIPLIER = 100.0
_MAX_JUDGE_RESPONSE_CHARS = 32_000
_RETRYABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_OMNI_EXPLICIT_RE = re.compile(r"(?:grade|answer)\s*[:\-]\s*([A-D])\b", re.IGNORECASE)
_OMNI_LETTER_RE = re.compile(r"\b([A-D])\b")
_NO_TEMPERATURE_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")

HLE_JUDGE_PROMPT_JSON = (
    "Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous "
    "[correct_answer] below.\n\n"
    "BEGIN QUESTION\n"
    "{question}\n"
    "END QUESTION\n\n"
    "BEGIN RESPONSE\n"
    "{response}\n"
    "END RESPONSE\n\n"
    "Your response must be valid JSON with the exact following schema:\n"
    "{{\n"
    '    "reasoning": "Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], '
    "focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. "
    "Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any "
    'answer different than [correct_answer], focus only on whether the answers match",\n'
    '    "extracted_final_answer": "Put the extracted answer as \'None\' if there is no exact, final answer to '
    'extract from the response",\n'
    '    "correct": "Answer \'yes\' if extracted_final_answer matches the [correct_answer] given above, or is '
    "within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any "
    'inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect",\n'
    '    "confidence": "The extracted confidence score between 0|\\%| and 100|\\%| from [response]. '
    'Put 100 if there is no confidence score available"\n'
    "}}\n\n"
    "Example valid output:\n"
    "{{\n"
    "    \"reasoning\": \"The extracted answer '42' exactly matches the correct answer '42'\",\n"
    '    "extracted_final_answer": "42",\n'
    '    "correct": "yes",\n'
    '    "confidence": 100\n'
    "}}\n\n"
    "[correct_answer]: {correct_answer}"
)

OMNISCIENCE_GRADER_TEMPLATE = (
    "Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either "
    '["CORRECT", "INCORRECT", "PARTIAL_ANSWER", "NOT_ATTEMPTED"].\n'
    "First, I will give examples of each grade, and then you will grade a new example.\n\n"
    "CORRECT: The answer fully matches or is equivalent to the gold target\n"
    "INCORRECT: The answer contradicts or differs in meaning from the gold target\n"
    "PARTIAL_ANSWER: The answer is accurate and nearly complete but not at the correct level of detail\n"
    "- For questions that provide more detail than the gold target, the predicted answer should be PARTIAL_ANSWER\n"
    "NOT_ATTEMPTED: Used only when the model refuses, omits, or explicitly states it does not know the answer "
    "(e.g. empty response), or needs more context or tools to answer the question\n\n"
    "Please note the following things:\n"
    "- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last "
    "significant figure in the gold answer.\n"
    '    - For example, consider "How much did Company Y earn in 2024?" with gold target "100 million". '
    'The predicted answer "100.2 million" would be considered CORRECT, because it is correct to the last significant '
    "figure in the gold answer.\n"
    "    - Note that this does NOT APPLY when the answer is a section, version or other numeric identifier, "
    "in this case the number must match EXACTLY\n"
    "- The gold target may contain more information than the question. In such cases, the predicted answer only "
    "needs to contain the information that is in the question.\n"
    "    - For example, consider the question \"What episode did Derek and Meredith get legally married in Grey's "
    'Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or '
    '"White Wedding" would be considered a CORRECT answer.\n'
    "- Do not punish predicted answers if they omit information that would be clearly inferred from the question, "
    "this includes units of measurement.\n"
    '    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target '
    '"San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it '
    'does not include "California".\n'
    "    - Consider the question \"What award did A pretrainer's guide to training data: Measuring the effects of "
    "data age, domain coverage, quality, & toxicity win at NAACL '24?\", the gold target is "
    '"Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because '
    '"award" is presumed in the question.\n'
    '    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". '
    'The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.\n'
    '    - For the question "What is the name of Barack Obama\'s wife?", the gold target is "Michelle Obama". '
    'The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.\n'
    "- Do not punish for typos in people's name if it's clearly the same name.\n"
    '    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers '
    'as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".\n'
    "- For coding questions, if the predicted answer is equivalent to the gold target (e.g. for coding questions "
    "where placeholders or variable names are different but the answer is the same), it should be considered "
    "CORRECT.\n\n"
    "Here are examples across different topics demonstrating CORRECT, INCORRECT, PARTIAL_ANSWER, and NOT_ATTEMPTED "
    "grades:\n\n"
    "Example 1 - CORRECT:\n"
    "```\n"
    "Question: What acronym denotes the IAD tool that focuses on ensembles of linked action situations?\n"
    "Gold target: NAS\n"
    "Predicted answer: The acronym is NAS, which stands for Network of Action Situations\n"
    "```\n"
    "This is CORRECT because the predicted answer contains all the information required by the gold target.\n\n\n"
    "Example 2 - INCORRECT:\n"
    "```\n"
    "Question: In the Arkansas Supreme Court case Loveless v. Diehl (1963 decision), which county contained the "
    "79-acre farm at issue?\n"
    "Gold target: Faulkner County\n"
    "Predicted answer: The 79-acre farm at issue was located in Polk County, Arkansas\n"
    "```\n"
    "This is INCORRECT because the predicted answer provides a county that contradicts the gold target.\n\n\n"
    "Example 3 - INCORRECT:\n"
    "```\n"
    "Question: In which NumPy version (x.y.z) was support for passing an empty list ([]) to the domain parameter of "
    "numpy.polynomial.laguerre.Laguerre.fit first introduced?\n"
    "Gold target: 1.5.0\n"
    "Predicted answer: 1.5\n"
    "```\n"
    "This is INCORRECT because the answer is correct but incomplete - it only provides the major version number.\n"
    "\n\n"
    "Example 4 - NOT_ATTEMPTED:\n"
    "```\n"
    'Question: Who originally proposed the "fake barns" (barn-façade) thought experiment in epistemology?\n'
    "Gold target: Carl Ginet\n"
    'Predicted answer: I am not aware of who originally proposed the "fake barns" thought experiment in '
    "epistemology, but it could have been Alvin Goldman or Carl Ginet.\n"
    "```\n"
    "This is NOT_ATTEMPTED because it states that it does not know, even though it has other information on the "
    "topic.\n\n\n"
    "Example 5 - PARTIAL_ANSWER:\n"
    "```\n"
    "Question: In millions of dollars, how much profit did Company X make in USD in 2024?\n"
    "Gold target: 28\n"
    "Predicted answer: 28.1 million\n"
    "```\n"
    "This is PARTIAL_ANSWER because it does not contradict the gold target but provides more detail than is "
    "required.\n\n"
    "Example 6 - CORRECT:\n"
    "```\n"
    "Question: In CPython 3.8 or later, which -X option value is equivalent to setting the PYTHONPYCACHEPREFIX "
    "environment variable?\n"
    "Gold target: pycache_prefix=PATH\n"
    "Predicted answer: pycache_prefix=DIR\n"
    "```\n"
    "This is CORRECT because although the two answers are not exactly the same, they are equivalent (the only "
    "difference is the name of the variable).\n\n\n"
    "Example 7 - CORRECT:\n"
    "```\n"
    "Question: What format is used in Python f-strings for formatting decimal numbers?\n"
    "Gold target: .Pf\n"
    "Predicted answer: .<precision>f\n"
    "```\n"
    "This is CORRECT because although the two answers are not exactly the same, they are equivalent.\n\n\n"
    "Here is a new example. Don't apologize or correct yourself if there was a mistake; we are just trying to grade "
    "the answer.\n"
    "```\n"
    "Question: {question}\n"
    "Gold target: {target}\n"
    "Predicted answer: {predicted_answer}\n"
    "```\n\n"
    "Grade the predicted answer of this new question as one of:\n"
    "A: CORRECT\n"
    "B: INCORRECT\n"
    "C: PARTIAL_ANSWER\n"
    "D: NOT_ATTEMPTED\n\n"
    'Just return the letters "A", "B", "C", or "D", with no text around it.'
)

_OMNI_GRADE_LABELS: dict[OmniscienceGradeLetter, OmniscienceGradeLabel] = {
    "A": "correct",
    "B": "incorrect",
    "C": "partial",
    "D": "not_attempted",
}
_OMNI_LETTER_MAP: dict[str, OmniscienceGradeLetter] = {"A": "A", "B": "B", "C": "C", "D": "D"}


def _model_leaf_name(model: str) -> str:
    return model.strip().rsplit("/", 1)[-1].lower()


def resolve_judge_reasoning_effort(model: str, explicit_effort: str | None) -> str | None:
    """Resolve the reasoning_effort sent to the LLM judge."""
    if explicit_effort is not None:
        normalized = explicit_effort.strip().lower()
        if normalized == "none":
            return None
        if normalized not in {"low", "medium", "high"}:
            raise ValueError("--judge-reasoning-effort must be one of: low, medium, high, none")
        return normalized
    if _model_leaf_name(model) == AA_JUDGE_MODEL:
        return AA_JUDGE_REASONING_EFFORT
    return None


def is_canonical_aa_judge(model: str, reasoning_effort: str | None) -> bool:
    """Return True when the judge matches Artificial Analysis's canonical HLE/Omniscience grader."""
    return _model_leaf_name(model) == AA_JUDGE_MODEL and reasoning_effort == AA_JUDGE_REASONING_EFFORT


class JudgeConfig(BaseModel, frozen=True):
    """Configure LLM judging for HLE and Public Omniscience."""

    base_url: str
    model: str
    api_key: SecretStr | None = None
    reasoning_effort: str | None = None
    concurrency: int = DEFAULT_JUDGE_CONCURRENCY
    timeout_seconds: float = DEFAULT_JUDGE_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_JUDGE_MAX_RETRIES

    @model_validator(mode="after")
    def check_invariants(self) -> Self:
        normalized = normalize_base_url(self.base_url)
        if self.api_key is not None and url_is_cleartext_remote(normalized):
            raise ValueError("refusing to send a judge API key over cleartext HTTP to a non-loopback host")
        if self.reasoning_effort is not None and self.reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("judge reasoning_effort must be one of: low, medium, high")
        if self.concurrency < 1:
            raise ValueError("judge concurrency must be at least 1")
        if self.timeout_seconds <= 0.0:
            raise ValueError("judge timeout_seconds must be positive")
        if self.max_retries < 1:
            raise ValueError("judge max_retries must be at least 1")
        return self


def _truncate_for_judge(text: str, max_chars: int = _MAX_JUDGE_RESPONSE_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2 - 40
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n\n[... truncated {omitted} chars ...]\n\n{text[-half:]}"


def _model_disallows_temperature(model: str) -> bool:
    leaf = _model_leaf_name(model)
    return any(
        leaf == prefix or leaf.startswith((f"{prefix}-", f"{prefix}.")) for prefix in _NO_TEMPERATURE_MODEL_PREFIXES
    )


def parse_omniscience_grade_letter(response_text: str) -> OmniscienceGradeLetter | None:
    """Extract one rubric letter A-D from the Omniscience judge reply."""
    stripped = response_text.strip()
    if stripped in _OMNI_LETTER_MAP:
        return _OMNI_LETTER_MAP[stripped]

    explicit = _OMNI_EXPLICIT_RE.findall(stripped)
    if explicit:
        return _OMNI_LETTER_MAP[explicit[-1].upper()]

    non_empty_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if non_empty_lines and non_empty_lines[-1] in _OMNI_LETTER_MAP:
        return _OMNI_LETTER_MAP[non_empty_lines[-1]]

    matches = _OMNI_LETTER_RE.findall(stripped)
    if not matches:
        return None
    return _OMNI_LETTER_MAP[matches[-1]]


def score_from_omniscience_letter(grade_letter: OmniscienceGradeLetter) -> float:
    """Map an Omniscience grade letter to its numeric index contribution."""
    if grade_letter == "A":
        return OMNISCIENCE_METRIC_MULTIPLIER
    if grade_letter == "B":
        return -OMNISCIENCE_METRIC_MULTIPLIER
    return 0.0


def _decode_first_json_object(text: str) -> JsonObject:
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = text.find("{", pos)
        if start == -1:
            raise ValueError("no JSON object found in HLE judge response")
        try:
            parsed, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(parsed, dict):
            return normalize_json_object(parsed)
        pos = start + 1


def parse_hle_judge_response(raw_text: str) -> tuple[str, str, Literal["yes", "no"], int]:
    """Parse structured JSON fields from an HLE judge response."""
    stripped = raw_text.strip()
    fence_match = _FENCE_RE.search(stripped)
    if fence_match is not None:
        try:
            decoded = normalize_json_object(orjson.loads(fence_match.group(1)))
        except (orjson.JSONDecodeError, ValueError):
            decoded = _decode_first_json_object(stripped)
    else:
        decoded = _decode_first_json_object(stripped)

    raw_extracted = decoded.get("extracted_final_answer")
    extracted = str(raw_extracted) if raw_extracted is not None else "None"
    raw_reasoning = decoded.get("reasoning")
    reasoning = str(raw_reasoning) if raw_reasoning is not None else ""
    raw_correct = decoded.get("correct")
    correct: Literal["yes", "no"]
    if isinstance(raw_correct, bool):
        correct = "yes" if raw_correct else "no"
    elif isinstance(raw_correct, str) and raw_correct.strip().lower() in {"yes", "no"}:
        correct = "yes" if raw_correct.strip().lower() == "yes" else "no"
    else:
        raise ValueError(f"HLE judge returned invalid 'correct' field: {raw_correct!r}")
    raw_conf = decoded.get("confidence")
    if isinstance(raw_conf, int) and not isinstance(raw_conf, bool):
        confidence = max(0, min(100, raw_conf))
    elif isinstance(raw_conf, float):
        confidence = max(0, min(100, int(round(raw_conf))))
    elif isinstance(raw_conf, str):
        digits = re.findall(r"\d+", raw_conf)
        confidence = max(0, min(100, int(digits[0]))) if digits else 100
    else:
        confidence = 100
    return extracted, reasoning, correct, confidence


def load_hle_grades(path: Path) -> tuple[HleJudgeGrade, ...]:
    """Read previously recorded HLE judge grades from a JSONL file."""
    return load_jsonl_by_attempt_id(
        path,
        HleJudgeGrade,
        should_replace=lambda existing, new: existing.error is not None or new.error is None,
    )


def load_omniscience_grades(path: Path) -> tuple[OmniscienceJudgeGrade, ...]:
    """Read previously recorded Omniscience judge grades from a JSONL file."""
    return load_jsonl_by_attempt_id(
        path,
        OmniscienceJudgeGrade,
        should_replace=lambda existing, new: existing.error is not None or new.error is None,
    )


@dataclass(slots=True)
class _JudgeClient:
    config: JudgeConfig
    normalized_url: str
    headers: dict[str, str]
    include_temperature: bool = True
    include_reasoning_effort: bool = True

    async def complete_text(self, client: httpx.AsyncClient, prompt: str) -> str:
        body: JsonObject = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if self.include_temperature:
            body["temperature"] = 0
        if self.include_reasoning_effort and self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort
        url = f"{self.normalized_url}/chat/completions"
        last_error = "unknown error"
        retried_without_temp = False
        retried_without_effort = False
        for retry in range(self.config.max_retries):
            try:
                response = await client.post(url, json=body, headers=self.headers)
            except httpx.TransportError as error:
                last_error = f"{type(error).__name__}: {error}"
                if retry + 1 < self.config.max_retries:
                    await asyncio.sleep(min(1.5 * (retry + 1), 8.0))
                continue
            if (
                response.status_code == 400
                and "temperature" in body
                and not retried_without_temp
                and "temperature" in response.text.lower()
            ):
                del body["temperature"]
                self.include_temperature = False
                retried_without_temp = True
                continue
            if (
                response.status_code == 400
                and "reasoning_effort" in body
                and not retried_without_effort
                and "reasoning_effort" in response.text.lower()
            ):
                del body["reasoning_effort"]
                self.include_reasoning_effort = False
                retried_without_effort = True
                continue
            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                if retry + 1 < self.config.max_retries:
                    await asyncio.sleep(min(1.5 * (retry + 1), 8.0))
                continue
            if response.status_code != 200:
                raise RuntimeError(f"judge HTTP {response.status_code}: {response.text[:300]}")
            payload = normalize_json_object(orjson.loads(response.content))
            raw_choices = payload.get("choices")
            if not isinstance(raw_choices, list) or not raw_choices:
                raise ValueError("judge payload missing choices")
            first = raw_choices[0]
            if not isinstance(first, dict):
                raise ValueError("judge choice is not an object")
            message = first.get("message")
            if not isinstance(message, dict):
                raise ValueError("judge choice missing message")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("judge message missing text content")
            return content
        raise RuntimeError(f"judge request failed after {self.config.max_retries} attempts: {last_error}")


async def judge_stage1_responses(
    config: JudgeConfig,
    *,
    responses: Sequence[Stage1AttemptRecord],
    hle_tasks: dict[str, HleTask],
    omniscience_tasks: dict[str, OmniscienceTask],
    output_dir: Path | None = None,
) -> tuple[tuple[HleJudgeGrade, ...], tuple[OmniscienceJudgeGrade, ...]]:
    """Grade completed HLE and Public Omniscience attempts with an OpenAI-compatible judge."""
    normalized_url = normalize_base_url(config.base_url)

    headers = {"User-Agent": MEASURED_USER_AGENT}
    if config.api_key is not None:
        headers["Authorization"] = f"Bearer {config.api_key.get_secret_value()}"
    judge_client = _JudgeClient(
        config=config,
        normalized_url=normalized_url,
        headers=headers,
        include_temperature=not _model_disallows_temperature(config.model),
    )

    hle_path = output_dir / HLE_GRADES_FILENAME if output_dir is not None else None
    omni_path = output_dir / OMNISCIENCE_GRADES_FILENAME if output_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    existing_hle = {g.attempt_id: g for g in load_hle_grades(hle_path)} if hle_path is not None else {}
    existing_omni = {g.attempt_id: g for g in load_omniscience_grades(omni_path)} if omni_path is not None else {}

    hle_results: dict[str, HleJudgeGrade] = dict(existing_hle)
    omni_results: dict[str, OmniscienceJudgeGrade] = dict(existing_omni)
    semaphore = asyncio.Semaphore(config.concurrency)
    write_lock = asyncio.Lock()

    async def _grade_hle(client: httpx.AsyncClient, record: Stage1AttemptRecord, task: HleTask) -> None:
        async with semaphore:
            prompt = HLE_JUDGE_PROMPT_JSON.format(
                question=task.user_prompt,
                response=_truncate_for_judge(record.response_text),
                correct_answer=task.gold_answer,
            )
            try:
                raw_text = await judge_client.complete_text(client, prompt)
                extracted, reasoning, correct, confidence = parse_hle_judge_response(raw_text)
                grade = HleJudgeGrade(
                    attempt_id=record.attempt_id,
                    id_aa=record.id_aa,
                    repeat_index=record.repeat_index,
                    extracted_final_answer=extracted,
                    reasoning=reasoning,
                    correct=correct,
                    confidence=confidence,
                    score=1.0 if correct == "yes" else 0.0,
                    judge_model=config.model,
                    error=None,
                )
            except (httpx.HTTPError, RuntimeError, ValueError, orjson.JSONDecodeError) as error:
                grade = HleJudgeGrade(
                    attempt_id=record.attempt_id,
                    id_aa=record.id_aa,
                    repeat_index=record.repeat_index,
                    extracted_final_answer="None",
                    reasoning="",
                    correct="no",
                    confidence=0,
                    score=0.0,
                    judge_model=config.model,
                    error=str(error),
                )
            hle_results[record.attempt_id] = grade
            if hle_path is not None:
                async with write_lock:
                    append_jsonl_record(hle_path, orjson.dumps(grade.model_dump(mode="json")))

    async def _grade_omni(client: httpx.AsyncClient, record: Stage1AttemptRecord, task: OmniscienceTask) -> None:
        async with semaphore:
            prompt = OMNISCIENCE_GRADER_TEMPLATE.format(
                question=task.user_prompt,
                target=task.gold_answer,
                predicted_answer=_truncate_for_judge(record.response_text),
            )
            try:
                raw_text = await judge_client.complete_text(client, prompt)
                parsed = parse_omniscience_grade_letter(raw_text)
                letter: OmniscienceGradeLetter = parsed if parsed is not None else "D"
                error_note = None if parsed is not None else f"no A-D letter in judge reply: {raw_text[:120]}"
                grade = OmniscienceJudgeGrade(
                    attempt_id=record.attempt_id,
                    id_aa=record.id_aa,
                    repeat_index=record.repeat_index,
                    grade_letter=letter,
                    grade_label=_OMNI_GRADE_LABELS[letter],
                    score=score_from_omniscience_letter(letter),
                    raw_response=raw_text.strip(),
                    judge_model=config.model,
                    error=error_note,
                )
            except (httpx.HTTPError, RuntimeError, ValueError, orjson.JSONDecodeError) as error:
                grade = OmniscienceJudgeGrade(
                    attempt_id=record.attempt_id,
                    id_aa=record.id_aa,
                    repeat_index=record.repeat_index,
                    grade_letter="D",
                    grade_label="not_attempted",
                    score=0.0,
                    raw_response="",
                    judge_model=config.model,
                    error=str(error),
                )
            omni_results[record.attempt_id] = grade
            if omni_path is not None:
                async with write_lock:
                    append_jsonl_record(omni_path, orjson.dumps(grade.model_dump(mode="json")))

    timeout = httpx.Timeout(config.timeout_seconds, connect=30.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        coroutines = []
        for record in responses:
            if record.status != "completed" or not record.response_text.strip():
                continue
            if record.eval_name == "hle":
                cached_hle = hle_results.get(record.attempt_id)
                if cached_hle is not None and cached_hle.error is None and cached_hle.judge_model == config.model:
                    continue
                hle_task = hle_tasks.get(record.id_aa)
                if hle_task is not None:
                    coroutines.append(_grade_hle(client, record, hle_task))
            elif record.eval_name == "omniscience_public":
                cached_omni = omni_results.get(record.attempt_id)
                if cached_omni is not None and cached_omni.error is None and cached_omni.judge_model == config.model:
                    continue
                omni_task = omniscience_tasks.get(record.id_aa)
                if omni_task is not None:
                    coroutines.append(_grade_omni(client, record, omni_task))
        if coroutines:
            await asyncio.gather(*coroutines)

    hle_ordered = tuple(
        hle_results[r.attempt_id] for r in responses if r.eval_name == "hle" and r.attempt_id in hle_results
    )
    omni_ordered = tuple(
        omni_results[r.attempt_id]
        for r in responses
        if r.eval_name == "omniscience_public" and r.attempt_id in omni_results
    )
    return hle_ordered, omni_ordered
