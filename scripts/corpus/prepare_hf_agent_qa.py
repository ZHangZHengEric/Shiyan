"""Add original Hugging Face train releases to the agent and tool-free QA pool."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import orjson
import pyarrow.parquet as pq

from audit_agent_sft import prompt_key
from curate_agent_sft import LEAK, identity_reason, partition
from prepare_agent_sft import checksum, conversation, encode
from prepare_zh_agent import extend_pool, invocation, tool


def normal_schema(spec):
    if not isinstance(spec, dict):
        return spec
    result = dict(spec)
    aliases = {
        "dict": "object",
        "str": "string",
        "int": "integer",
        "float": "number",
        "bool": "boolean",
        "list": "array",
    }
    if isinstance(result.get("type"), str):
        result["type"] = aliases.get(result["type"], result["type"])
    if "properties" in result:
        result["properties"] = {k: normal_schema(v) for k, v in result["properties"].items()}
    if "items" in result:
        result["items"] = normal_schema(result["items"])
    return result


def toolace(row):
    system = row["system"]
    definitions, _ = json.JSONDecoder().raw_decode(system[system.index("[") :])
    tools, names = [], {}
    for d in definitions:
        original = d["name"]
        name = re.sub("[^A-Za-z0-9_]+", "_", original).strip("_")
        if not name or name in names.values():
            raise ValueError("ambiguous_tool_name")
        names[original] = name
        schema = normal_schema(d["parameters"])
        tools.append(tool(name, d["description"], schema))
    messages, turns = [], row["conversations"]
    turns_kept = len(turns)
    for i, m in enumerate(turns):
        role, content = m["from"], m["value"].strip()
        if role == "tool":
            if i < 1 or turns[i - 1]["from"] != "assistant":
                raise ValueError("orphan_result")
            continue
        if role != "assistant" or i + 1 == len(turns) or turns[i + 1]["from"] != "tool":
            if role == "assistant" and content.startswith("[") and content.endswith(")]"):
                if (
                    i >= 2
                    and turns[i - 1]["from"] == "user"
                    and messages[-2]["role"] == "assistant"
                    and messages[-2]["content"].strip()
                    and any(v["role"] == "tool" for v in messages)
                ):
                    messages.pop()
                    turns_kept = i - 1
                    break
                raise ValueError("unanswered_call")
            messages.append(dict(role=role, content=content))
            continue
        observations = orjson.loads(turns[i + 1]["value"])
        if not isinstance(observations, list) or len(observations) != 1:
            raise ValueError("ambiguous_parallel_call")
        observation = observations[0]
        original = observation["name"]
        prefix = "[" + original + "("
        if not content.startswith(prefix) or not content.endswith(")]") or original not in names:
            raise ValueError("call_result_mismatch")
        # Parse literal keyword arguments without evaluating the source expression.
        node = ast.parse("f(" + content[len(prefix) : -2] + ")", mode="eval").body
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Name)
            or node.func.id != "f"
            or node.args
        ):
            raise ValueError("nonliteral_call")
        args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        if None in args or len(args) != len(node.keywords) or observation["results"] in ({}, [], None, ""):
            raise ValueError("empty_or_ambiguous_call")
        messages.extend(invocation(names[original], args, observation["results"]))
    return messages, tools, {"upstream_turns_kept": turns_kept, "upstream_turns": len(turns)}


def oasst_rows(path):
    rows = pq.read_table(path).to_pylist()
    valid, children = {}, defaultdict(list)
    for number, r in enumerate(rows, 1):
        if (
            r["lang"] not in ("en", "zh")
            or not r["review_result"]
            or r["review_count"] < 2
            or r["deleted"]
            or r["synthetic"]
        ):
            continue
        labels = dict(zip(r["labels"]["name"], r["labels"]["value"]))
        if any(labels.get(k, 0) > 0 for k in ("pii", "spam", "lang_mismatch", "not_appropriate")):
            continue
        if r["role"] == "assistant" and (r["rank"] != 0 or labels.get("quality", 0) < 0.75):
            continue
        valid[r["message_id"]] = number, r
        children[r["parent_id"]].append(r["message_id"])

    def paths(node, chain, lang):
        _, r = valid[node]
        if r["lang"] != lang:
            return
        branch = chain + [{"role": "user" if r["role"] == "prompter" else r["role"], "content": r["text"]}]
        if r["role"] == "assistant":
            yield branch
        for child in children[node]:
            yield from paths(child, branch, lang)

    for root in children[None]:
        number, r = valid[root]
        # One complete, longest reviewed branch per tree avoids repeating its prefixes.
        branch = max(paths(root, [], r["lang"]), key=len, default=[])
        if branch:
            yield number, root, r["lang"], root, branch, [], {}


def source_rows(path, name):
    if name == "OASST1":
        yield from oasst_rows(path)
    elif name == "CMRC2018":
        for i, r in enumerate(pq.read_table(path).to_pylist(), 1):
            context, q = r["context"], r["question"]
            answers = [
                a
                for a, pos in zip(r["answers"]["text"], r["answers"]["answer_start"], strict=True)
                if a.strip() and pos >= 0 and context[pos : pos + len(a)] == a
            ]
            if answers:
                msgs = [
                    {"role": "user", "content": f"请根据下面的材料回答问题。\n\n{context}\n\n问题：{q}"},
                    {"role": "assistant", "content": answers[0]},
                ]
                yield i, r["id"], "zh", context, msgs, [], {}
    elif name == "ToolACE":
        for i, r in enumerate(orjson.loads(path.read_bytes()), 1):
            try:
                msgs, tools, details = toolace(r)
            except (KeyError, ValueError, SyntaxError, TypeError, AttributeError):
                continue
            yield i, str(i), "en", None, msgs, tools, details
    else:
        raise ValueError(name)


def write_source(item, stage, raw, seen, prompts):
    name = item["source"]
    path = raw / name
    if checksum(path) != item["sha256"]:
        raise ValueError(f"source checksum mismatch: {name}")
    directory = "hf-agent" if name == "ToolACE" else "hf-qa"
    rel = Path(directory) / (name + ".jsonl")
    files = {s: stage / s / rel for s in ("train", "validation")}
    for out in files.values():
        out.parent.mkdir(parents=True, exist_ok=True)
    counts, rejected, langs = Counter(), Counter(), Counter()
    with files["train"].open("wb") as train, files["validation"].open("wb") as val:
        for number, key, lang, group, msgs, tools, details in source_rows(path, name):
            try:
                if identity_reason(msgs) or any(
                    LEAK.search(m["content"]) for m in msgs if m["role"] == "assistant"
                ):
                    raise ValueError("identity_or_analysis")
                if name == "OASST1" and any(
                    re.search(r"open.?assistant|LAION|我是.{0,8}(?:AI助手|语言模型)", m["content"], re.I)
                    for m in msgs
                ):
                    raise ValueError("source_identity")
                payload, thinking, calls = conversation(dict(messages=msgs, tools=tools))
                if bool(calls) != (name == "ToolACE") or thinking:
                    raise ValueError("outside_target_type")
                digest = hashlib.sha256(encode(payload["messages"])).digest()
                if digest in seen:
                    raise ValueError("duplicate")
                split = partition([dict(role="user", content=group)]) if group else partition(msgs)
                first = prompt_key(msgs)
                if first in prompts and prompts[first] != split:
                    raise ValueError("cross_split_prompt")
            except (ValueError, KeyError, TypeError) as e:
                rejected[str(e) if re.fullmatch("[a-z_]+", str(e)) else type(e).__name__] += 1
                continue
            seen.add(digest)
            prompts[first] = split
            counts["payload_bytes"] += len(orjson.dumps(payload)) + 1
            payload["provenance"] = dict(
                source_row=number,
                source_id=key,
                language=lang,
                thinking=False,
                thinking_origin="native_direct",
                license=item["license"],
            )
            payload["provenance"].update(details)
            if details and details["upstream_turns_kept"] < details["upstream_turns"]:
                counts["completed_prefix"] += 1
            (train if split == "train" else val).write(orjson.dumps(payload) + b"\n")
            counts[split] += 1
            counts["native_direct"] += 1
            counts["tool"] += bool(calls)
            users = sum(m["role"] == "user" for m in msgs)
            rounds = sum(bool(m.get("tool_calls")) for m in msgs)
            counts["multi_user"] += users >= 2
            counts["multi_user_with_tools"] += users >= 2 and bool(calls)
            counts["multi_call_round"] += rounds >= 2
            counts["single_user_multi_call_round"] += users == 1 and rounds >= 2
            langs[lang] += 1
    if not all(counts[s] for s in files):
        raise ValueError(f"empty {name} split: {counts}")
    n_input = (
        len(orjson.loads(path.read_bytes())) if name == "ToolACE" else pq.ParquetFile(path).metadata.num_rows
    )
    rejected["source_selection_or_noncanonical_format"] = (
        n_input - counts["train"] - counts["validation"] - sum(rejected.values())
    )
    print(name, dict(counts), dict(langs), flush=True)
    return dict(
        output=str(rel),
        counts=counts,
        rejected=rejected,
        languages=langs,
        files={s: dict(bytes=p.stat().st_size, sha256=checksum(p)) for s, p in files.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "raw", "manifest", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()

    def write(item, stage, seen, prompts):
        return write_source(item, stage, a.raw, seen, prompts)

    extend_pool(a.base, a.output, orjson.loads(a.manifest.read_bytes()), write, {"en", "zh"})


if __name__ == "__main__":
    main()
