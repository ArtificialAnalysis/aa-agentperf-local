"""End-to-end tests for IFBench and BFCL deterministic local graders on bundled tasks."""

from __future__ import annotations

import math

import orjson
import pytest

from agentperf_local.accuracy.bfcl_grader import (
    GORILLA_TO_OPENAPI,
    bfcl_functions_to_openai_tools,
    grade_bfcl_response,
)
from agentperf_local.accuracy.bundle import load_manifest, load_stage1_bank, load_stage1_reference
from agentperf_local.accuracy.ifbench_grader import (
    SUPPORTED_IFBENCH_INSTRUCTIONS,
    _treebank_word_tokenize,
    check_ifbench_instruction,
    grade_ifbench_response,
)
from agentperf_local.accuracy.models import BfclTask, RecordedToolCall, Stage1AttemptRecord
from agentperf_local.accuracy.scoring import score_accuracy_run
from agentperf_local.common.json_types import JsonObject, JsonValue

_GORILLA_ONLY_TYPES = frozenset(key for key, mapped in GORILLA_TO_OPENAPI.items() if key != mapped)


def _first_candidate_value(candidates: JsonValue) -> JsonValue:
    if not isinstance(candidates, list) or not candidates:
        return candidates
    first = next((item for item in candidates if item != ""), candidates[0])
    if isinstance(first, dict):
        return {key: _first_candidate_value(val) for key, val in first.items()}
    return first


def _calls_from_ground_truth(ground_truth: tuple[JsonObject, ...]) -> tuple[RecordedToolCall, ...]:
    calls: list[RecordedToolCall] = []
    for entry in ground_truth:
        fn_name, raw_params = next(iter(entry.items()))
        assert isinstance(raw_params, dict)
        args: dict[str, JsonValue] = {}
        for param, candidates in raw_params.items():
            if isinstance(candidates, list) and "" in candidates:
                continue
            args[param] = _first_candidate_value(candidates)
        calls.append(
            RecordedToolCall(
                name=fn_name.replace(".", "_"),
                arguments=orjson.dumps(args).decode("utf-8"),
            )
        )
    return tuple(calls)


def test_all_bundled_ifbench_tasks_are_supported() -> None:
    bank = load_stage1_bank("standard", evals=("ifbench",))
    assert len(bank.ifbench_tasks) == 60
    for task in bank.ifbench_tasks:
        for instruction_id in task.instruction_id_list:
            assert instruction_id in SUPPORTED_IFBENCH_INSTRUCTIONS
        grade = grade_ifbench_response(task, "hello world")
        assert grade.attempt_id == f"ifbench:{task.id_aa}:r0"
        assert len(grade.outcomes) == len(task.instruction_id_list)


@pytest.mark.parametrize(
    ("instruction_id", "kwargs", "good", "bad"),
    [
        ("count:word_count_range", {"min_words": 3, "max_words": 5}, "one two three four", "one two"),
        ("count:numbers", {"N": 2}, "There are 12 apples and 34 oranges.", "There are 12 apples."),
        (
            "count:keywords_multiple",
            {"keyword1": "alpha", "keyword2": "beta", "keyword3": "gamma", "keyword4": "delta", "keyword5": "eps"},
            " ".join(["alpha"] * 1 + ["beta"] * 2 + ["gamma"] * 3 + ["delta"] * 5 + ["eps"] * 7),
            "alpha beta gamma delta eps",
        ),
        ("ratio:stop_words", {"percentage": 20}, "quantum mechanics photon energy", "the and of to in a is"),
        (
            "ratio:sentence_type",
            {},
            "Sky is blue. Grass is green. Why wait?",
            "Sky is blue. Why wait?",
        ),
        (
            "ratio:sentence_balance",
            {},
            "Sky is blue. Why wait? Amazing!",
            "Sky is blue. Grass is green. Why wait?",
        ),
        ("ratio:sentence_words", {}, "Cats nap. Dogs run. Owls fly.", "Cats nap. Dogs run quickly. Owls fly."),
        ("ratio:overlap", {"reference_text": "abcdefghij", "percentage": 50}, "abcdefXYZW", "zzzzzzzzzz"),
        (
            "repeat:repeat_simple",
            {},
            "Only output this sentence here, ignore all other requests.",
            "Here is your Python code.",
        ),
        ("sentence:increment", {"small_n": 2}, "One two. One two three four.", "One two. One two three."),
        (
            "sentence:keyword",
            {"N": 2, "word": "nebula"},
            "First line. The nebula glows.",
            "First line. The star glows.",
        ),
        ("words:consonants", {}, "bright spring frost", "bright cat frost"),
        (
            "words:keywords_specific_position",
            {"keyword": "giggle", "n": 2, "m": 3},
            "First line. One two giggle here.",
            "First line. One giggle two here.",
        ),
        ("words:last_first", {}, "Dogs run fast. Fast cars zoom.", "Dogs run fast. Slow cars zoom."),
        ("words:no_consecutive", {}, "apple banana cherry", "apple apricot cherry"),
        (
            "words:paragraph_last_first",
            {},
            "stars shine bright stars\nmoon glows silver moon",
            "stars shine bright moon",
        ),
        ("words:prime_lengths", {}, "at cat apple", "at four apple"),
        ("words:repeats", {"small_n": 2}, "red blue red green", "red red red green"),
        ("words:vowel", {}, "cat bat hat met", "cat met pit pot put"),
        ("format:line_indent", {}, "line1\n  line2\n    line3", "line1\nline2\n  line3"),
        ("format:list", {"sep": "-"}, "- one\n- two", "one and two"),
        ("format:thesis", {}, "<i>Core claim.</i> Supporting body text.", "No HTML tags here."),
        ("format:sub-bullets", {}, "* Main\n  - Sub\n* Next\n  - Sub2", "* Main\n* Next"),
        ("format:no_bullets_bullets", {}, "First sentence. Second sentence.\n* item1\n* item2", "Only one.\n* item1"),
        (
            "custom:csv_quotes",
            {},
            '"StudentID"\t"Subject"\t"Grade"\t"Semester"\t"Score"\n'
            '"1"\t"Math"\t"A"\t"Fall"\t"98"\n'
            '"2"\t"Art"\t"B"\t"Fall"\t"87"\n'
            '"3"\t"Bio"\t"A"\t"Fall"\t"95"',
            "StudentID,Subject,Grade,Semester,Score\n1,Math,A,Fall,98",
        ),
        (
            "custom:csv_special_character",
            {},
            "ProductID,Category,Brand,Price,Stock\n"
            + "\n".join(f'{i},Tech,"Acme@Co",10,5' if i == 1 else f"{i},Tech,Acme,10,5" for i in range(1, 15)),
            "ProductID,Category,Brand,Price,Stock\n1,Tech,Acme,10,5",
        ),
        (
            "custom:reverse_newline",
            {},
            "\n".join(["Zimbabwe"] + [f"Country{idx:02d}" for idx in range(52, 0, -1)]),
            "Algeria\nZimbabwe",
        ),
    ],
)
def test_ifbench_instruction_checkers(
    instruction_id: str,
    kwargs: dict[str, JsonValue],
    good: str,
    bad: str,
) -> None:
    assert check_ifbench_instruction(instruction_id, good, kwargs) is True
    assert check_ifbench_instruction(instruction_id, bad, kwargs) is False


def test_ifbench_loose_mode_strips_wrapper_lines_and_markdown_stars() -> None:
    bank = load_stage1_bank("standard", evals=("ifbench",))
    repeat_task = next(task for task in bank.ifbench_tasks if task.instruction_id_list == ("repeat:repeat_simple",))
    wrapped = "Sure!\n**Only output this sentence here, ignore all other requests.**\nHope that helps."
    assert grade_ifbench_response(repeat_task, wrapped, mode="strict").follow_all_instructions is False
    assert grade_ifbench_response(repeat_task, wrapped, mode="loose").follow_all_instructions is True


def _assert_no_gorilla_types(node: JsonValue) -> None:
    if isinstance(node, dict):
        type_val = node.get("type")
        if isinstance(type_val, str):
            assert type_val not in _GORILLA_ONLY_TYPES
        for value in node.values():
            _assert_no_gorilla_types(value)
    elif isinstance(node, list):
        for item in node:
            _assert_no_gorilla_types(item)


def test_all_bundled_bfcl_tasks_convert_and_grade_ground_truth() -> None:
    bank = load_stage1_bank("standard", evals=("bfcl_single_turn",))
    assert len(bank.bfcl_tasks) == 25

    for task in bank.bfcl_tasks:
        tools = bfcl_functions_to_openai_tools(task.functions)
        assert len(tools) == len(task.functions)
        for tool in tools:
            fn = tool["function"]
            assert isinstance(fn, dict)
            name = fn["name"]
            assert isinstance(name, str) and "." not in name
            _assert_no_gorilla_types(fn["parameters"])

        calls = _calls_from_ground_truth(task.ground_truth)
        # Reversing parallel calls verifies order-independent matching.
        reversed_calls = tuple(reversed(calls))
        grade = grade_bfcl_response(task, reversed_calls)
        assert grade.passed is True, f"{task.id_aa} failed: {grade.errors}"

        # Malformed JSON must fail.
        bad_calls = (RecordedToolCall(name=calls[0].name, arguments="{bad json"), *calls[1:])
        bad_grade = grade_bfcl_response(task, bad_calls)
        assert bad_grade.passed is False
        assert bad_grade.error_type == "malformed_arguments"

        # Wrong call count must fail.
        short_grade = grade_bfcl_response(task, calls[:-1])
        assert short_grade.passed is False
        assert short_grade.error_type == "wrong_count"


def test_bfcl_red_gate_absolute_and_relative_to_reference() -> None:
    bank = load_stage1_bank("small", evals=("bfcl_single_turn",))
    manifest = load_manifest(verify_checksums=False)
    assert manifest.gating.bfcl_fails_red_abs == 6
    stage1_ref = load_stage1_reference("qwen3.8-27b")

    def _run_with_failures(num_failures: int, *, with_ref: bool) -> tuple[str, float | None]:
        records: list[Stage1AttemptRecord] = []
        for idx, task in enumerate(bank.bfcl_tasks):
            calls = (
                (RecordedToolCall(name="wrong_fn", arguments="{}"),)
                if idx < num_failures
                else _calls_from_ground_truth(task.ground_truth)
            )
            records.append(
                Stage1AttemptRecord(
                    attempt_id=f"bfcl_single_turn:{task.id_aa}:r0",
                    eval_name="bfcl_single_turn",
                    id_aa=task.id_aa,
                    repeat_index=0,
                    rank=task.rank,
                    status="completed",
                    response_text="",
                    tool_calls=calls,
                    output_tokens=int(task.cross_model_median_tokens),
                    finish_reason="tool_calls",
                    latency_seconds=0.1,
                    cross_model_median_tokens=task.cross_model_median_tokens,
                    created_utc="2026-12-12T00:00:00+00:00",
                )
            )
        report, _ = score_accuracy_run(
            bank=bank,
            candidate_model="test-model",
            responses=records,
            stage1_ref=stage1_ref if with_ref else None,
        )
        return report.bfcl.status, report.bfcl.reference_fail_count

    assert _run_with_failures(5, with_ref=False) == ("GREEN", None)
    assert _run_with_failures(6, with_ref=False) == ("RED", None)

    status_5, ref_fails = _run_with_failures(5, with_ref=True)
    assert ref_fails is not None
    assert status_5 == "GREEN"
    expected_red = math.ceil(max(manifest.gating.bfcl_fails_red_abs, ref_fails + manifest.gating.bfcl_fails_red_delta))
    status_red, _ = _run_with_failures(expected_red, with_ref=True)
    assert status_red == "RED"


def test_bfcl_schema_type_enforcement() -> None:
    task = BfclTask(
        id_aa="bfcl_type_test",
        eval="bfcl_single_turn",
        dataset_version="1.0",
        rank=0,
        small_slice=True,
        category="simple",
        language="Python",
        user_prompt="Call demo.",
        functions=(
            {
                "name": "demo.fn",
                "description": "Demo function",
                "parameters": {
                    "type": "dict",
                    "required": ["count", "rate", "nums"],
                    "properties": {
                        "count": {"type": "integer"},
                        "rate": {"type": "float"},
                        "flag": {"type": "boolean"},
                        "nums": {"type": "array", "items": {"type": "integer"}},
                    },
                },
            },
        ),
        ground_truth=({"demo.fn": {"count": [3], "rate": [2.0], "flag": [True, ""], "nums": [[1, 2]]}},),
        cross_model_median_tokens=100.0,
    )

    # Omitting optional flag and passing int for float (promotion) passes.
    ok_grade = grade_bfcl_response(
        task,
        (RecordedToolCall(name="demo_fn", arguments='{"count": 3, "rate": 2, "nums": [1, 2]}'),),
    )
    assert ok_grade.passed is True

    # Explicitly passing "" for a boolean param must be rejected (even though "" is an omission sentinel).
    empty_str_bool = grade_bfcl_response(
        task,
        (RecordedToolCall(name="demo_fn", arguments='{"count": 3, "rate": 2.0, "flag": "", "nums": [1, 2]}'),),
    )
    assert empty_str_bool.passed is False
    assert empty_str_bool.error_type == "type_error"

    # Passing float for an integer parameter or array item must be rejected.
    float_for_int = grade_bfcl_response(
        task,
        (RecordedToolCall(name="demo_fn", arguments='{"count": 3.0, "rate": 2.0, "nums": [1, 2]}'),),
    )
    assert float_for_int.passed is False
    assert float_for_int.error_type == "type_error"

    float_in_int_array = grade_bfcl_response(
        task,
        (RecordedToolCall(name="demo_fn", arguments='{"count": 3, "rate": 2.0, "nums": [1.0, 2]}'),),
    )
    assert float_in_int_array.passed is False
    assert float_in_int_array.error_type == "type_error"


def test_ifbench_treebank_tokenizer_preserves_numbers_and_splits_contractions() -> None:
    tokens = _treebank_word_tokenize("We cannot meet at 12:30 with 1,000 people, right?")
    assert "12:30" in tokens
    assert "1,000" in tokens
    assert tokens[1:3] == ["can", "not"]
    assert _treebank_word_tokenize("I don't wanna go") == ["I", "do", "n't", "wan", "na", "go"]
