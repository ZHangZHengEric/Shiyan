"""Validate the function declarations and arguments rendered by the Agent template."""
import json
from functools import lru_cache

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable


def _check_refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"}:
                if not isinstance(value, str) or not value.startswith("#"):
                    raise ValueError("external_tool_schema_ref")
            _check_refs(value)
    elif isinstance(node, list):
        for item in node:
            _check_refs(item)


@lru_cache(maxsize=2048)
def _validator(schema_json):
    schema = json.loads(schema_json)
    if not isinstance(schema, dict) or not schema or schema.get("type", "object") != "object":
        raise ValueError("expected_object_parameter_schema")
    _check_refs(schema)
    cls = validator_for(schema, default=None) if "$schema" in schema else Draft202012Validator
    if cls is None:
        raise ValueError("unknown_schema_dialect")
    try:
        cls.check_schema(schema)
    except SchemaError as error:
        raise ValueError("invalid_parameter_schema") from error
    return cls(schema, registry=Registry())


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_argument_key")
        result[key] = value
    return result


def validate_tool_calls(messages, tools, *, canonical=False):
    """Check every declared schema and every explicit call, including historical turns."""
    if not isinstance(tools, list):
        raise ValueError("invalid_tool_list")
    validators = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("invalid_tool_declaration")
        func = tool.get("function")
        if not isinstance(func, dict):
            raise ValueError("invalid_tool_declaration")
        name = func.get("name")
        if not isinstance(name, str) or not name.strip() or "parameters" not in func:
            raise ValueError("missing_tool_name_or_parameters")
        if name in validators:
            raise ValueError("duplicate_tool_name")
        schema = json.dumps(func["parameters"], ensure_ascii=False, sort_keys=True, allow_nan=False)
        validators[name] = _validator(schema)
    pending = {}
    for message in messages:
        if canonical:
            if "trainable" in message and type(message["trainable"]) is not bool:
                raise ValueError("invalid_assistant_loss_flag")
            if message.get("role") == "tool":
                key = message.get("tool_call_id")
                if key not in pending or pending.pop(key) != message.get("name"):
                    raise ValueError("unmatched_tool_result")
            elif pending and message.get("role") != "system":
                raise ValueError("missing_tool_result")
        if message.get("function_call"):
            raise ValueError("unnormalized_legacy_call")
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or (calls and message.get("role") != "assistant"):
            raise ValueError("invalid_tool_calls")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("invalid_call_type")
            func = call.get("function")
            if not isinstance(func, dict) or func.get("name") not in validators:
                raise ValueError("undeclared_tool")
            args = func.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args, object_pairs_hook=_unique_keys, parse_constant=_invalid_number)
                except json.JSONDecodeError as error:
                    raise ValueError("invalid_argument_json") from error
            else:
                json.dumps(args, allow_nan=False)
            if not isinstance(args, dict):
                raise ValueError("expected_argument_object")
            try:
                valid = validators[func["name"]].is_valid(args)
            except (Unresolvable, RecursionError) as error:
                raise ValueError("unresolvable_tool_schema") from error
            if not valid:
                raise ValueError("arguments_outside_schema")
            if canonical:
                key = call.get("id")
                if not isinstance(key, str) or not key or key in pending:
                    raise ValueError("missing_or_duplicate_call_id")
                pending[key] = func["name"]
    # A call-selection target can end with the outgoing assistant call.


def _invalid_number(value):
    raise ValueError("nonfinite_argument")
