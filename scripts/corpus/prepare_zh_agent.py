"""Convert Chinese training sources into complete Shiyan tool conversations."""

import argparse
import hashlib
import re
import os
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from audit_agent_sft import prompt_key
from curate_agent_sft import LEAK, identity_reason, partition
from prepare_agent_sft import checksum, conversation, encode

HAN = re.compile(r"[\u3400-\u9fff]")
FUNCTION = re.compile(r"[a-zA-Z_][a-zA-Z0-9_-]{0,63}")
TOPIC = re.compile(
    r"weather|forecast|music|movie|recipe|book|travel|hotel|restaurant|"
    r"product_recommend|product_info|search_places|translate|translation|"
    r"modelscope_text-(?:ie|ner|address)|food|cooking|literature",
    re.I,
)
LEGACY = re.compile(r"<\|(?:start|end)of(?:exec|think)\|>")
BLOCK = re.compile(
    r"\s*<\|startofthink\|>\s*```(?:json)?\s*(.*?)\s*```\s*<\|endofthink\|>"
    r"\s*<\|startofexec\|>\s*```(?:json)?\s*(.*?)\s*```\s*<\|endofexec\|>\s*",
    re.I | re.S,
)
DECL = re.compile(r"^\s*\d+[.、]\s*(\{.*\})\s*$", re.M)
DOMAINS = {"酒店": "hotel", "餐馆": "restaurant", "景点": "attraction"}
AGG = ("", "AVG", "MAX", "MIN", "COUNT", "SUM")
CMP = (">", "<", "=", "!=")
JOIN = ("", " AND ", " OR ")


def obj(properties, required):
    return dict(type="object", properties=properties, required=required, additionalProperties=False)


def tool(name, description, schema):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


def invocation(name, args, result):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
        },
        {"role": "tool", "name": name, "content": encode(result).decode()},
    ]


def leaves(value):
    if isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from leaves(item)
    elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
        yield str(value).strip()


def ms_schema(text):
    tools = {}
    for raw in DECL.findall(text):
        api = orjson.loads(raw)
        name = api["name"]
        if not FUNCTION.fullmatch(name) or not TOPIC.search(name) or len(api["paths"]) != 1:
            continue
        path = api["paths"][0]
        properties, required = {}, []
        for param in path.get("parameters") or []:
            key = param["name"]
            if key in properties:
                raise ValueError("ambiguous_schema")
            spec = {"description": param.get("description", "")}
            kind = param.get("type")
            if kind in ("string", "number", "integer", "array", "boolean", "object"):
                spec["type"] = kind
            properties[key] = spec
            if str(param.get("required", "")).lower() == "true":
                required.append(key)
        if name in tools:
            raise ValueError("ambiguous_schema")
        tools[name] = tool(
            name, path.get("description") or api.get("description") or name, obj(properties, required)
        )
    return tools


def modelscope(row):
    turns = row["conversations"]
    if not any("<|startofexec|>" in m["value"] for m in turns[1:]):
        raise ValueError("no_observation")
    tools = ms_schema(turns[0]["value"])
    history, messages = "", []
    for turn in turns[1:]:
        role, text = turn["from"], turn["value"].strip()
        if role not in ("assistant", "user"):
            raise ValueError("unknown_role")
        if not LEGACY.search(text):
            messages.append({"role": role, "content": text})
            history += "\n" + text
            continue
        if role != "assistant" or text.count("<|startofexec|>") != 1:
            raise ValueError("ambiguous_blocks")
        match = BLOCK.match(text)
        if not match:
            raise ValueError("noncanonical_blocks")
        call, result = (orjson.loads(v) for v in match.groups())
        answer = text[match.end() :].strip()
        name, args = call["api_name"], call["parameters"]
        if name not in tools or not isinstance(args, dict):
            raise ValueError("outside_declared_text_tools")
        if not answer or LEGACY.search(answer) or not isinstance(result, (dict, list)) or not result:
            raise ValueError("incomplete_observation")
        input_values = list(leaves(args))
        if not any(v and v.casefold() in history.casefold() for v in input_values):
            raise ValueError("no_grounded_argument")
        values = [
            v
            for v in leaves(result)
            if len(v) >= 2
            and v.lower() not in {"true", "false", "success", "none", "null", "成功", "正常", "完成"}
        ]
        if not any(
            v.casefold() in answer.casefold() and v.casefold() not in history.casefold() for v in values
        ):
            raise ValueError("no_new_observation_in_answer")
        evidence = history + "\n" + encode(result).decode()
        if any(n not in evidence for n in re.findall(r"(?<![0-9])[0-9]{2,}(?:\.[0-9]+)?", answer)):
            raise ValueError("unsupported_numeric_claim")
        messages.extend(invocation(name, args, result))
        messages.append({"role": "assistant", "content": answer})
        history += "\n" + encode(result).decode() + "\n" + answer
    joined = "\n".join(m["content"] for m in messages)
    if re.search(r"https?://|<(?:audio|img|video)\b|ModelScopeGPT|魔搭助手|达摩院的工程师", joined, re.I):
        raise ValueError("identity_or_external_artifact")
    return messages, list(tools.values())


def crosswoz(row, databases):
    messages = []
    names = {domain: "search_" + tag for domain, tag in DOMAINS.items()}
    schema = {
        domain: tool(
            names[domain],
            "按约束查询" + domain + "，返回标注选中的场所及数据库资料。",
            obj(
                {
                    k: {"type": "string"}
                    for k in row["messages"][1]["sys_state"][domain]
                    if k != "selectedResults"
                },
                [],
            ),
        )
        for domain in names
    }
    for turn in row["messages"]:
        text = turn["content"]
        if turn["role"] == "usr":
            messages.append({"role": "user", "content": text})
            continue
        if turn["role"] != "sys":
            raise ValueError("unknown_role")
        for domain in names:
            state = turn["sys_state"][domain]
            selected = state.get("selectedResults", [])
            args = {k: v for k, v in state.items() if k != "selectedResults" and v}
            initial = {
                k: v for k, v in turn["sys_state_init"][domain].items() if k != "selectedResults" and v
            }
            if (
                not selected
                or not args
                or args != initial
                or any(n not in databases[domain] for n in selected)
            ):
                continue
            records = [databases[domain][n] for n in selected]
            facts = [
                act for act in turn["dialog_act"] if act[0] in ("Inform", "Recommend") and act[1] == domain
            ]
            if not facts or not all(
                any(str(value) in list(leaves(record.get(slot))) for record in records)
                for _, _, slot, value in facts
            ):
                continue
            if any(str(act[3]) in text for act in facts):
                messages.extend(invocation(names[domain], args, records))
        messages.append({"role": "assistant", "content": text})
    return messages, list(schema.values())


def indexed(choices, i):
    if type(i) is not int or not 0 <= i < len(choices):
        raise ValueError("invalid_gold_index")
    return choices[i]


def tableqa(row, tables, db):
    table = tables[row["table_id"]]
    headers, sql = table["header"], row["sql"]
    if len(set(headers)) != len(headers) or not all(isinstance(v, str) and v.strip() for v in headers):
        raise ValueError("ambiguous_column")
    if not re.fullmatch(r"Table_[a-zA-Z0-9_]+", table["name"]):
        raise ValueError("invalid_table")
    select, projection, predicates, filters, bindings = [], [], [], [], []
    titles = []
    for idx, agg in zip(sql["sel"], sql["agg"], strict=True):
        h, fn = indexed(headers, idx), indexed(AGG, agg)
        if fn in ("SUM", "AVG") and table["types"][idx].casefold() != "real":
            raise ValueError("nonnumeric_aggregate")
        column = f"col_{idx + 1}"
        select.append(f"{fn}({column})" if fn else column)
        projection.append({"column": h, "aggregate": fn or "NONE"})
        titles.append(f"{fn}({h})" if fn else h)
    if not select or not sql["conds"]:
        raise ValueError("empty_query")
    if any(sql["agg"]) and 0 in sql["agg"]:
        raise ValueError("ambiguous_mixed_aggregate")
    connector = indexed(JOIN, sql["cond_conn_op"])
    if len(sql["conds"]) > 1 and not connector:
        raise ValueError("ambiguous_connector")
    for idx, op, value in sql["conds"]:
        h, cmp = indexed(headers, idx), indexed(CMP, op)
        filters.append({"column": h, "op": cmp, "value": value})
        predicates.append(f"col_{idx + 1} {cmp} ?")
        bindings.append(value)
    query = f"SELECT {', '.join(select)} FROM {table['name']} WHERE " + connector.join(predicates)
    values = db.execute(query, bindings).fetchall()
    if not values or any(
        v is None or str(v).strip().casefold() in ("", "none", "null") for vs in values for v in vs
    ):
        raise ValueError("empty_result")
    if any(isinstance(v, str) and v.strip().casefold() in ("none", "null", "") for v in bindings):
        raise ValueError("invalid_predicate")
    col = {"type": "string", "enum": headers}
    properties = {
        "select": {
            "type": "array",
            "items": obj({"column": col, "aggregate": {"enum": ["NONE", *AGG[1:]]}}, ["column", "aggregate"]),
        },
        "filters": {
            "type": "array",
            "items": obj({"column": col, "op": {"enum": list(CMP)}, "value": {}}, ["column", "op", "value"]),
        },
        "match": {"enum": ["all", "any"]},
    }
    args = {"select": projection, "filters": filters, "match": "any" if connector.strip() == "OR" else "all"}
    result = {"columns": titles, "rows": values}
    messages = [{"role": "user", "content": row["question"]}, *invocation("query_table", args, result)]
    answer = "；".join("，".join(f"{k}：{v}" for k, v in zip(titles, vs, strict=True)) for vs in values)
    messages.append({"role": "assistant", "content": answer + "。"})
    return messages, [
        tool("query_table", "查询当前表格「" + table["title"] + "」。", obj(properties, list(properties)))
    ]


def source_rows(raw, source):
    if source == "MSAgent":
        with (raw / "train.jsonl").open("rb") as f:
            for number, line in enumerate(f, 1):
                row = orjson.loads(line)
                yield number, row["id"], row, modelscope
    elif source == "CrossWOZ":
        directory = raw / source
        databases = {
            d: dict(orjson.loads((directory / "database" / (name + "_db.json")).read_bytes()))
            for d, name in DOMAINS.items()
        }
        with zipfile.ZipFile(directory / "train.json.zip") as archive:
            sessions = orjson.loads(archive.read("train.json"))
        for number, (key, row) in enumerate(sessions.items(), 1):
            yield number, key, row, lambda r: crosswoz(r, databases)
    else:
        directory = raw / source
        with (directory / "train.tables.json").open("rb") as f:
            tables = {t["id"]: t for t in map(orjson.loads, f)}
        with sqlite3.connect(
            (directory / "train.db").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        ) as db:
            with (directory / "train.json").open("rb") as f:
                for number, line in enumerate(f, 1):
                    row = orjson.loads(line)
                    yield number, row["table_id"], row, lambda r: tableqa(r, tables, db)


def write_source(raw, stage, source, seen, previous_prompts):
    counts, rejects = Counter(), Counter()
    seen_queries = set()
    rel = Path("zh-agent") / (source + ".jsonl")
    files = {s: stage / s / rel for s in ("train", "validation")}
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    origin = {
        "CrossWOZ": "human_dialogue_annotated_db_selection",
        "TableQA": "executed_gold_table_query",
        "MSAgent": "source_plugin_trace",
    }[source]
    with files["train"].open("wb") as train, files["validation"].open("wb") as val:
        for number, key, row, convert in source_rows(raw, source):
            try:
                query_key = None
                if source == "TableQA":
                    query_key = encode([key, row["sql"]])
                    if query_key in seen_queries:
                        raise ValueError("same_table_and_gold_query")
                msgs, tools = convert(row)
                if not all(
                    any(HAN.search(m["content"]) for m in msgs if m["role"] == role)
                    for role in ("user", "assistant")
                ):
                    raise ValueError("outside_chinese")
                if LEAK.search(msgs[-1]["content"]) or identity_reason(msgs):
                    raise ValueError("source_identity_or_analysis")
                payload, thinking, calls = conversation({"messages": msgs, "tools": tools})
                if thinking or not calls:
                    raise ValueError("no_direct_tool_trajectory")
                if source == "MSAgent":
                    # Synthetic observations often vary for the same request and action.
                    query_key = encode(
                        [
                            m["content"] if m["role"] == "user" else m["tool_calls"]
                            for m in payload["messages"]
                            if m["role"] == "user" or m.get("tool_calls")
                        ]
                    )
                    if query_key in seen_queries:
                        raise ValueError("same_request_and_calls")
                digest = hashlib.sha256(encode(payload["messages"])).digest()
                if digest in seen:
                    raise ValueError("duplicate_trajectory")
                # Table-specific paraphrases and schemas are held out as a group.
                split = (
                    partition([{"role": "user", "content": key}]) if source == "TableQA" else partition(msgs)
                )
                prompt = prompt_key(msgs)
                if prompt in previous_prompts and previous_prompts[prompt] != split:
                    raise ValueError("cross_split_prompt")
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
                reason = (
                    str(e) if type(e) is ValueError and re.fullmatch("[a-z_]+", str(e)) else type(e).__name__
                )
                rejects[reason] += 1
                continue
            seen.add(digest)
            previous_prompts[prompt] = split
            if query_key is not None:
                seen_queries.add(query_key)
            counts["payload_bytes"] += len(orjson.dumps(payload)) + 1
            payload["provenance"] = {
                "source_row": number,
                "source_id": key,
                "language": "zh",
                "thinking": False,
                "thinking_origin": "native_direct",
                "trajectory_origin": origin,
                "license": "GPL-3.0" if source == "TableQA" else "Apache-2.0",
            }
            (train if split == "train" else val).write(orjson.dumps(payload) + b"\n")
            users = sum(m["role"] == "user" for m in msgs)
            rounds = sum(bool(m.get("tool_calls")) for m in msgs)
            counts[split] += 1
            counts["native_direct"] += 1
            counts["tool"] += 1
            counts["multi_user"] += users >= 2
            counts["multi_user_with_tools"] += users >= 2
            counts["multi_call_round"] += rounds >= 2
            counts["single_user_multi_call_round"] += users == 1 and rounds >= 2
    if not counts["train"] or not counts["validation"]:
        raise ValueError(f"empty {source} split: {rejects}")
    print(source, counts, rejects, flush=True)
    return {
        "output": str(rel),
        "counts": counts,
        "rejected": rejects,
        "languages": {"zh": counts["tool"]},
        "files": {s: {"bytes": p.stat().st_size, "sha256": checksum(p)} for s, p in files.items()},
    }


def extend_pool(base_dir, output, items, prepare, languages):
    if output.exists():
        raise FileExistsError(output)
    base = orjson.loads((base_dir / "report.json").read_bytes())
    with TemporaryDirectory(dir=output.parent, prefix=".zh-agent-") as tmp:
        stage = Path(tmp) / "pool"
        stage.mkdir()
        seen, prompts = set(), {}
        for src in base["sources"]:
            rel = src["output"]
            for split in ("train", "validation"):
                old, new = base_dir / split / rel, stage / split / rel
                new.parent.mkdir(parents=True, exist_ok=True)
                os.link(old, new)
                with old.open("rb") as f:
                    for line in f:
                        r = orjson.loads(line)
                        prompts[prompt_key(r["messages"])] = split
                        if r["provenance"]["language"] in languages:
                            seen.add(hashlib.sha256(encode(r["messages"])).digest())
        extras = []
        for item in items:
            shard = prepare(item, stage, seen, prompts)
            shard["upstream"] = item
            extras.append(shard)
        sources = [*base["sources"], *extras]
        totals = {
            k: sum((Counter(r[k]) for r in sources), Counter()) for k in ("counts", "languages", "rejected")
        }
        report = dict(sources=sources, parent_sha256=checksum(base_dir / "report.json"), **totals)
        (stage / "report.json").write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "raw", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = orjson.loads(args.manifest.read_bytes())
    for item in manifest:
        for f, expected in item["sha256"].items():
            if checksum(args.raw / f) != expected:
                raise ValueError(f"source checksum mismatch for {f}")

    def prepare(item, stage, seen, prompts):
        return write_source(args.raw, stage, item["source"], seen, prompts)

    extend_pool(args.base, args.output, manifest, prepare, {"zh"})


if __name__ == "__main__":
    main()
