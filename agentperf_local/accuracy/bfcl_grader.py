"""Convert BFCL function schemas to OpenAI tools and grade single-turn BFCL tool calls."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import orjson

from agentperf_local.accuracy.models import BfclGrade, BfclTask, RecordedToolCall
from agentperf_local.common.json_types import JsonObject, JsonValue, normalize_json

_DOT_PATTERN = re.compile(r"\.")
_STRING_NORMALIZE_PATTERN = re.compile(r"[ ,./\-_*^]")

GORILLA_TO_OPENAPI: dict[str, str] = {
    "integer": "integer",
    "number": "number",
    "float": "number",
    "string": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "dict": "object",
    "object": "object",
    "tuple": "array",
    "any": "string",
    "byte": "integer",
    "short": "integer",
    "long": "integer",
    "double": "number",
    "char": "string",
    "ArrayList": "array",
    "Array": "array",
    "HashMap": "object",
    "Hashtable": "object",
    "Queue": "array",
    "Stack": "array",
    "Any": "string",
    "String": "string",
    "Bigint": "integer",
}


def sanitize_function_name(name: str) -> str:
    """Replace dots with underscores so OpenAI-compatible APIs accept the function name."""
    return _DOT_PATTERN.sub("_", name)


def _rewrite_schema_types(node: JsonValue) -> JsonValue:
    if isinstance(node, dict):
        rewritten: JsonObject = {key: _rewrite_schema_types(value) for key, value in node.items()}
        type_value = rewritten.get("type")
        if isinstance(type_value, str) and type_value in GORILLA_TO_OPENAPI:
            rewritten["type"] = GORILLA_TO_OPENAPI[type_value]
        return rewritten
    if isinstance(node, list):
        return [_rewrite_schema_types(item) for item in node]
    return node


def bfcl_function_to_openai_tool(bfcl_function: JsonObject) -> JsonObject:
    """Convert one BFCL function definition into an OpenAI chat-completions tool object."""
    raw_name = bfcl_function.get("name")
    if not isinstance(raw_name, str) or not raw_name:
        raise ValueError("BFCL function schema is missing a non-empty name")
    raw_description = bfcl_function.get("description")
    description = raw_description if isinstance(raw_description, str) else ""
    raw_parameters = bfcl_function.get("parameters")
    parameters = _rewrite_schema_types(raw_parameters) if isinstance(raw_parameters, dict) else {"type": "object"}
    return {
        "type": "function",
        "function": {
            "name": sanitize_function_name(raw_name),
            "description": description,
            "parameters": parameters,
        },
    }


def bfcl_functions_to_openai_tools(bfcl_functions: Sequence[JsonObject]) -> list[JsonObject]:
    """Convert a task's BFCL function list into OpenAI chat-completions tool definitions."""
    return [bfcl_function_to_openai_tool(fn) for fn in bfcl_functions]


def standardize_bfcl_string(value: str) -> str:
    """Normalize string values the same way BFCL's AST checker compares them."""
    return _STRING_NORMALIZE_PATTERN.sub("", value).lower().replace("'", '"')


def _is_number(value: JsonValue) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _numbers_equal(actual: JsonValue, expected: JsonValue) -> bool:
    if not (_is_number(actual) and _is_number(expected)):
        return False
    assert isinstance(actual, int | float) and isinstance(expected, int | float)
    return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9)


def _match_dict_value(actual: JsonObject, expected_dict: JsonObject) -> tuple[bool, str | None]:
    for key, value in actual.items():
        if key not in expected_dict:
            return False, f"unexpected dict key {key!r}"
        expected_candidates = expected_dict[key]
        if not isinstance(expected_candidates, list):
            if not _match_single_value(value, expected_candidates):
                return False, f"invalid value for dict key {key!r}: {value!r}"
            continue
        if not _value_matches_candidates(value, expected_candidates):
            return False, f"invalid value for dict key {key!r}: {value!r}"
    for key, expected_candidates in expected_dict.items():
        if key in actual:
            continue
        if isinstance(expected_candidates, list) and "" in expected_candidates:
            continue
        return False, f"missing dict key {key!r}"
    return True, None


def _match_single_value(actual: JsonValue, expected: JsonValue) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if _is_number(actual) and _is_number(expected):
        return _numbers_equal(actual, expected)
    if isinstance(actual, str) and isinstance(expected, str):
        return standardize_bfcl_string(actual) == standardize_bfcl_string(expected)
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(_match_single_value(left, right) for left, right in zip(actual, expected, strict=True))
    if isinstance(actual, dict) and isinstance(expected, dict):
        ok, _ = _match_dict_value(actual, expected)
        return ok
    return actual == expected


def _value_matches_candidates(actual: JsonValue, candidates: Sequence[JsonValue]) -> bool:
    for candidate in candidates:
        if isinstance(actual, dict) and isinstance(candidate, dict):
            ok, _ = _match_dict_value(actual, candidate)
            if ok:
                return True
            continue
        if _match_single_value(actual, candidate):
            return True
    return False


def _find_function_schema(functions: Sequence[JsonObject], expected_name: str) -> JsonObject | None:
    expected_sanitized = sanitize_function_name(expected_name)
    for fn in functions:
        name = fn.get("name")
        if isinstance(name, str) and (name == expected_name or sanitize_function_name(name) == expected_sanitized):
            return fn
    return None


def _parse_recorded_call(call: RecordedToolCall) -> tuple[str, JsonObject | None, str | None]:
    name = sanitize_function_name(call.name)
    raw_args = call.arguments.strip()
    if not raw_args:
        return name, {}, None
    try:
        decoded = normalize_json(orjson.loads(raw_args))
    except (orjson.JSONDecodeError, ValueError) as error:
        return name, None, f"{name}: malformed JSON arguments ({error})"
    if not isinstance(decoded, dict):
        return name, None, f"{name}: arguments JSON is not an object"
    cleaned: JsonObject = {key: value for key, value in decoded.items() if value is not None}
    return name, cleaned, None


def _check_schema_type(actual: JsonValue, prop_schema: JsonObject, label: str) -> tuple[bool, str | None]:
    raw_type = prop_schema.get("type")
    if not isinstance(raw_type, str) or raw_type in {"any", "Any"}:
        return True, None
    mapped = GORILLA_TO_OPENAPI.get(raw_type, raw_type)
    if mapped == "integer":
        if isinstance(actual, bool) or not isinstance(actual, int):
            return False, f"type error for {label}: expected integer, got {type(actual).__name__} ({actual!r})"
        return True, None
    if mapped == "number":
        if not _is_number(actual):
            return False, f"type error for {label}: expected number, got {type(actual).__name__} ({actual!r})"
        return True, None
    if mapped == "boolean":
        if not isinstance(actual, bool):
            return False, f"type error for {label}: expected boolean, got {type(actual).__name__} ({actual!r})"
        return True, None
    if mapped == "string":
        if not isinstance(actual, str):
            return False, f"type error for {label}: expected string, got {type(actual).__name__} ({actual!r})"
        return True, None
    if mapped == "array":
        if not isinstance(actual, list):
            return False, f"type error for {label}: expected array, got {type(actual).__name__} ({actual!r})"
        raw_items = prop_schema.get("items")
        if isinstance(raw_items, dict):
            for idx, elem in enumerate(actual):
                ok, err = _check_schema_type(elem, raw_items, f"{label}[{idx}]")
                if not ok:
                    return False, err
        return True, None
    if mapped == "object":
        if not isinstance(actual, dict):
            return False, f"type error for {label}: expected object, got {type(actual).__name__} ({actual!r})"
        raw_props = prop_schema.get("properties")
        if isinstance(raw_props, dict):
            for key, val in actual.items():
                sub_schema = raw_props.get(key)
                if isinstance(sub_schema, dict):
                    ok, err = _check_schema_type(val, sub_schema, f"{label}.{key}")
                    if not ok:
                        return False, err
        return True, None
    return True, None


def _check_single_call(
    actual_name: str,
    actual_params: JsonObject,
    expected_entry: JsonObject,
    functions: Sequence[JsonObject],
) -> tuple[bool, str | None, str | None]:
    if len(expected_entry) != 1:
        return False, "invalid_ground_truth", "ground truth call entry must have exactly one function key"
    expected_name, raw_expected_params = next(iter(expected_entry.items()))
    if not isinstance(raw_expected_params, dict):
        return False, "invalid_ground_truth", "ground truth parameters must be an object"
    expected_sanitized = sanitize_function_name(expected_name)
    if actual_name != expected_sanitized:
        return False, "wrong_func_name", f"expected function {expected_name!r}, got {actual_name!r}"

    schema = _find_function_schema(functions, expected_name)
    required_params: tuple[str, ...] = ()
    schema_properties: JsonObject = {}
    if schema is not None:
        raw_params = schema.get("parameters")
        if isinstance(raw_params, dict):
            raw_required = raw_params.get("required")
            if isinstance(raw_required, list):
                required_params = tuple(item for item in raw_required if isinstance(item, str))
            raw_props = raw_params.get("properties")
            if isinstance(raw_props, dict):
                schema_properties = raw_props

    for req in required_params:
        if req not in actual_params:
            return False, "missing_required", f"missing required parameter {req!r} for {expected_name!r}"

    for param, actual_value in actual_params.items():
        if param not in raw_expected_params:
            return False, "unexpected_param", f"unexpected parameter {param!r} for {expected_name!r}"
        if schema_properties and param not in schema_properties:
            return False, "unexpected_param", f"parameter {param!r} not in schema for {expected_name!r}"
        prop_schema = schema_properties.get(param)
        if isinstance(prop_schema, dict):
            type_ok, type_err = _check_schema_type(actual_value, prop_schema, f"{expected_name}.{param}")
            if not type_ok:
                return False, "type_error", type_err
        expected_candidates = raw_expected_params[param]
        if not isinstance(expected_candidates, list):
            return False, "invalid_ground_truth", f"ground truth for {param!r} is not a candidate list"
        if not _value_matches_candidates(actual_value, expected_candidates):
            return (
                False,
                "value_error",
                f"invalid value for {expected_name}.{param}: {actual_value!r}; expected one of {expected_candidates!r}",
            )

    for param, expected_candidates in raw_expected_params.items():
        if param in actual_params:
            continue
        if isinstance(expected_candidates, list) and "" in expected_candidates:
            continue
        return False, "missing_optional", f"missing parameter {param!r} for {expected_name!r}"

    return True, None, None


def _match_parallel_calls(
    parsed_calls: Sequence[tuple[str, JsonObject]],
    expected_entries: Sequence[JsonObject],
    functions: Sequence[JsonObject],
) -> tuple[bool, str | None, tuple[str, ...]]:
    n = len(expected_entries)
    compatible: list[list[int]] = []
    first_errors: list[str] = []
    for expected_index, expected_entry in enumerate(expected_entries):
        matches: list[int] = []
        entry_errors: list[str] = []
        for actual_index, (actual_name, actual_params) in enumerate(parsed_calls):
            ok, _, message = _check_single_call(actual_name, actual_params, expected_entry, functions)
            if ok:
                matches.append(actual_index)
            elif message is not None:
                entry_errors.append(message)
        compatible.append(matches)
        if not matches and entry_errors:
            first_errors.append(f"expected call {expected_index}: {entry_errors[0]}")

    if first_errors:
        return False, "parallel_no_match", tuple(first_errors)

    # Backtracking bipartite matching finds an exact 1-to-1 assignment regardless of call order.
    used: list[bool] = [False] * n

    def _assign(expected_idx: int) -> bool:
        if expected_idx == n:
            return True
        for actual_idx in compatible[expected_idx]:
            if not used[actual_idx]:
                used[actual_idx] = True
                if _assign(expected_idx + 1):
                    return True
                used[actual_idx] = False
        return False

    if _assign(0):
        return True, None, ()
    return False, "parallel_no_match", ("could not find a 1-to-1 match between actual and expected calls",)


def grade_bfcl_response(
    task: BfclTask,
    tool_calls: Sequence[RecordedToolCall],
    *,
    repeat_index: int = 0,
) -> BfclGrade:
    """Deterministically grade one single-turn BFCL task against its ground-truth calls."""
    attempt_id = f"bfcl_single_turn:{task.id_aa}:r{repeat_index}"
    expected_count = len(task.ground_truth)
    actual_count = len(tool_calls)

    if actual_count != expected_count:
        return BfclGrade(
            attempt_id=attempt_id,
            id_aa=task.id_aa,
            repeat_index=repeat_index,
            passed=False,
            error_type="wrong_count",
            errors=(f"expected {expected_count} tool call(s), got {actual_count}",),
            expected_call_count=expected_count,
            actual_call_count=actual_count,
        )

    parsed_calls: list[tuple[str, JsonObject]] = []
    parse_errors: list[str] = []
    for call in tool_calls:
        name, params, error = _parse_recorded_call(call)
        if error is not None or params is None:
            parse_errors.append(error or f"{name}: malformed arguments")
        else:
            parsed_calls.append((name, params))

    if parse_errors:
        return BfclGrade(
            attempt_id=attempt_id,
            id_aa=task.id_aa,
            repeat_index=repeat_index,
            passed=False,
            error_type="malformed_arguments",
            errors=tuple(parse_errors),
            expected_call_count=expected_count,
            actual_call_count=actual_count,
        )

    if expected_count == 1:
        actual_name, actual_params = parsed_calls[0]
        ok, error_type, message = _check_single_call(actual_name, actual_params, task.ground_truth[0], task.functions)
        return BfclGrade(
            attempt_id=attempt_id,
            id_aa=task.id_aa,
            repeat_index=repeat_index,
            passed=ok,
            error_type=error_type,
            errors=() if message is None else (message,),
            expected_call_count=expected_count,
            actual_call_count=actual_count,
        )

    ok, error_type, errors = _match_parallel_calls(parsed_calls, task.ground_truth, task.functions)
    return BfclGrade(
        attempt_id=attempt_id,
        id_aa=task.id_aa,
        repeat_index=repeat_index,
        passed=ok,
        error_type=error_type,
        errors=errors,
        expected_call_count=expected_count,
        actual_call_count=actual_count,
    )
