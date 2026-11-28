"""Curate Chinese API selection examples with no observed tool result."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from curate_agent_sft import identity_reason, partition
from prepare_agent_sft import checksum, encode, valid_arguments
from prepare_zh_agent import FUNCTION, HAN, leaves, obj, tool


def example(row):
    prompt = row["userPrompt"].strip().strip('"').strip()
    reply = orjson.loads(row["assistantResponse"])
    name = reply["function"]
    if not re.match(r"^(Get|List|Describe|Query|Search|Count|Check)", name):
        raise ValueError("outside_readonly_selection")
    args = reply["arguments"]
    if isinstance(args, list) and len(args) == 1:
        args = args[0]
    if not isinstance(args, dict) or not args or not HAN.search(prompt):
        raise ValueError("no_chinese_or_parameters")
    if any(v.casefold() not in prompt.casefold() for v in leaves(args)):
        raise ValueError("arguments_not_in_question")
    choices = {}
    for line in row["systemPrompt"].splitlines():
        if not line.lstrip().startswith('{"function":'):
            continue
        spec = orjson.loads(line)
        func = spec["function"]
        if not FUNCTION.fullmatch(func) or func in choices:
            raise ValueError("ambiguous_function_name")
        props, required = {}, []
        for p in spec["arguments"]:
            field = p["name"]
            if field in props:
                raise ValueError("duplicate_parameter")
            kind = {
                "int": "integer",
                "long": "integer",
                "float": "number",
                "double": "number",
                "bool": "boolean",
                "map": "object",
                "list": "array",
            }.get(str(p.get("type", "")).lower(), str(p.get("type", "")).lower())
            props[field] = {"description": p.get("description", "")}
            if kind in {"string", "integer", "number", "boolean", "array", "object"}:
                props[field]["type"] = kind
            if str(p.get("required", "")).lower() == "true":
                required.append(field)
        choices[func] = tool(func, spec["description"], obj(props, required))
    if (
        name not in choices
        or len(choices) < 2
        or not valid_arguments(args, choices[name]["function"]["parameters"])
    ):
        raise ValueError("invalid_declared_choice")
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": encode(args).decode()},
    }
    messages = [dict(role="user", content=prompt), dict(role="assistant", content="", tool_calls=[call])]
    if identity_reason(messages):
        raise ValueError("identity_question")
    return dict(messages=messages, tools=list(choices.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "manifest", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    info = orjson.loads(a.manifest.read_bytes())
    if a.output.exists() or checksum(a.input) != info["sha256"]:
        raise ValueError("invalid destination or source hash")
    seen = set()
    counts, rejects = Counter(), Counter()
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "selection"
        stage.mkdir()
        with (
            a.input.open(encoding="utf-8-sig", newline="") as f,
            (stage / "train.jsonl").open("wb") as train,
            (stage / "validation.jsonl").open("wb") as val,
        ):
            for i, r in enumerate(csv.DictReader(f), 1):
                try:
                    row = example(r)
                except (ValueError, TypeError, KeyError) as e:
                    rejects[str(e) if re.fullmatch("[a-z_]+", str(e)) else type(e).__name__] += 1
                    continue
                key = encode(row["messages"])
                if key in seen:
                    rejects["same_request_and_call"] += 1
                    continue
                seen.add(key)
                split = partition(row["messages"])
                counts[split] += 1
                row["provenance"] = dict(
                    source_row=i,
                    language="zh",
                    thinking=False,
                    thinking_origin="native_direct",
                    target_type="function_selection",
                    license=info["license"],
                )
                (train if split == "train" else val).write(orjson.dumps(row) + b"\n")
        if not counts["train"] or not counts["validation"]:
            raise ValueError(f"empty split: {counts}, {rejects}")
        report = dict(
            source=info,
            counts=counts,
            rejected=rejects,
            files={s: checksum(stage / (s + ".jsonl")) for s in counts},
        )
        (stage / "report.json").write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
        print(dict(counts), flush=True)
        stage.rename(a.output)


if __name__ == "__main__":
    main()
