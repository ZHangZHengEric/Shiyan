"""Convert selected raw Shiyan JSONL shards into native, schema-checked Agent SFT."""
import argparse
import hashlib
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from scripts.corpus.curate_agent_sft import INLINE, LEAK, identity_reason, partition
from scripts.corpus.prepare_agent_sft import conversation
from shiyan.agent_tools import validate_tool_calls

TOOLS_BLOCK = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)
CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
WIRE = re.compile(r"</?(?:tool_call|function_call|tool_response|function_result|execute_bash|execute_ipython)(?:>|\s)|<\|(?:tool_call|tool_response|action_start)|<function=|<invoke\s+name=|<antml:function_calls>|\[TOOL_CALLS\]", re.I)


def object_value(value):
    return orjson.loads(value) if isinstance(value, str) else value


def declarations(value):
    value = object_value(value)
    if not isinstance(value, list):
        raise ValueError("invalid_tool_list")
    result = {}
    for raw in value:
        tool = object_value(raw)
        if not isinstance(tool, dict):
            raise ValueError("invalid_tool_declaration")
        if tool.get("type", "function") != "function":
            raise ValueError("unsupported_tool_type")
        func = tool.get("function", tool)
        if "parameters" in func:
            schema = object_value(func["parameters"])
        elif "inputSchema" in func:
            schema = object_value(func["inputSchema"])
        else:
            raise ValueError("missing_parameter_schema")
        name = func["name"]
        declaration = {"name": name, "parameters": schema}
        if "description" in func:
            if not isinstance(func["description"], str):
                raise ValueError("invalid_tool_description")
            declaration["description"] = func["description"]
        if "strict" in func:
            declaration["strict"] = func["strict"]
        if name in result:
            raise ValueError("duplicate_tool_name")
        result[name] = {"type": "function", "function": declaration}
    return result


def canonical_call(value):
    if not isinstance(value, dict) or value.get("type", "function") != "function":
        raise ValueError("invalid_call_type")
    f = value.get("function", value)
    if not isinstance(f, dict) or "name" not in f or "arguments" not in f:
        raise ValueError("invalid_tool_call")
    call = {"type": "function", "function": {"name": f["name"], "arguments": f["arguments"]}}
    if value.get("id"):
        call["id"] = value["id"]
    return call


def normalize(row):
    if row.get("filter_reason"):
        raise ValueError("upstream_filter")
    msgs = row.get("messages", row.get("conversations"))
    if msgs is None and "instruction" in row and "response" in row:
        msgs = [{"role": "user", "content": row["instruction"]},
                {"role": "assistant", "content": row["response"], "reasoning_content": row.get("thinking", "")}]
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("invalid_messages")
    tools = declarations(row.get("tools") or row.get("functions") or [])
    started = False
    messages, masks = [], []
    for source in msgs:
        m = dict(object_value(source))
        role = m.get("role")
        text = m.get("content") or ""
        if not isinstance(text, str):
            raise ValueError("nontext_message")
        inventories = [m[k] for k in ("tools", "functions") if m.get(k)]
        if role == "system" and "<tools>" in text:
            for match in TOOLS_BLOCK.finditer(text):
                body = match[1].strip()
                try:
                    items = orjson.loads(body)
                except orjson.JSONDecodeError:
                    items = [orjson.loads(s) for s in body.splitlines() if s.strip()]
                inventories.append(items if isinstance(items, list) else [items])
            text = TOOLS_BLOCK.sub("", text).strip()
            if "<tools>" in text:
                raise ValueError("unparsed_tool_inventory")
        for inventory in inventories:
            for name, spec in declarations(inventory).items():
                if name in tools and tools[name] != spec:
                    raise ValueError("conflicting_tool_schema")
                if name not in tools and (started or role not in {"user", "system"}):
                    raise ValueError("late_tool_declaration")
                tools[name] = spec
        if role == "function":
            role = m["role"] = "tool"
        if role == "assistant":
            started = True
            masks.append(m.get("loss", True) not in (0, False) and m.get("loss_mask", 1) not in (0, False))
            if "<think>" in text or "</think>" in text:
                match = INLINE.fullmatch(text)
                if not match or m.get("reasoning_content") or text.count("<think>") != 1 or text.count("</think>") != 1:
                    raise ValueError("ambiguous_think_boundary")
                m["reasoning_content"], text = match.groups()
            calls = m.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError("invalid_tool_calls")
            if m.get("function_call"):
                if calls:
                    raise ValueError("ambiguous_call_encoding")
                calls = [m.pop("function_call")]
            blocks = list(CALL_BLOCK.finditer(text))
            if blocks:
                if calls:
                    raise ValueError("ambiguous_call_encoding")
                calls = [orjson.loads(b[1]) for b in blocks]
                text = CALL_BLOCK.sub("", text).strip()
            if WIRE.search(text):
                raise ValueError("unparsed_tool_protocol")
            if LEAK.search(text):
                raise ValueError("visible_analysis_marker")
            m["tool_calls"] = [canonical_call(c) for c in calls]
        m["content"] = text
        messages.append(m)
    if not any(masks):
        raise ValueError("no_supervised_assistant")
    inventory = list(tools.values())
    validate_tool_calls(messages, inventory)
    finish = tools.get("finish", {}).get("function", {})
    terminal = {"finish"} if re.search(r"signal task completion|indicate.*task.*completed",
                                        finish.get("description", ""), re.I) else set()
    payload, _, calls = conversation({"messages": messages, "tools": inventory, "metadata": row.get("metadata")},
                                     terminal_tools=terminal)
    for m, mask in zip((m for m in payload["messages"] if m["role"] == "assistant"), masks, strict=True):
        if not mask:
            m["trainable"] = False
    if "reasoning_effort" in row:
        if row["reasoning_effort"] not in ("off", "low", "medium", "high"):
            raise ValueError("unknown_row_effort")
        payload["reasoning_effort"] = row["reasoning_effort"]
    identity = identity_reason(payload["messages"])
    if identity:
        raise ValueError(identity)
    return payload, calls


def convert(job):
    src, root, rel, digest = job
    sha = hashlib.sha256()
    counts, rejects = Counter(), Counter()
    outputs = [root / split / rel for split in ("train", "validation")]
    for p in outputs:
        p.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as inp, outputs[0].open("wb") as train, outputs[1].open("wb") as val:
        for number, line in enumerate(inp, 1):
            sha.update(line)
            counts["input"] += 1
            try:
                payload, calls = normalize(orjson.loads(line))
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                key = str(error) if type(error) is ValueError else type(error).__name__
                rejects[key] += 1
                continue
            split = partition(payload["messages"])
            payload["provenance"] = {"raw_shard": str(rel), "raw_row": number, "language": rel.parts[0]}
            (train if split == "train" else val).write(orjson.dumps(payload) + b"\n")
            counts[split] += 1
            counts["tool_rows"] += bool(calls)
            counts["calls"] += calls
            counts["declared_only"] += bool(payload["tools"]) and not calls
            counts["no_tools"] += not payload["tools"]
    if sha.hexdigest() != digest:
        raise ValueError(f"raw shard digest mismatch: {rel}")
    return {"shard": str(rel), "counts": counts, "rejected": rejects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = orjson.loads((args.raw / "manifest.json").read_bytes())
    with TemporaryDirectory(dir=args.output.parent, prefix=".shiyan-sft-schema-") as tmp:
        stage = Path(tmp) / "pool"
        with ProcessPoolExecutor(args.workers) as workers:
            jobs = [(args.raw / s["path"], stage, Path(s["path"]), s["sha256"]) for s in manifest["shards"]]
            report = list(workers.map(convert, jobs, chunksize=1))
        (stage / "report.json").write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
