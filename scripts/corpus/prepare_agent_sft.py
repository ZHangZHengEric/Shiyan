"""Prepare a verified, source-traceable pool of chat and tool-use SFT conversations."""

import argparse
import csv
import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

JSON_TYPES = {str: "string", dict: "object", list: "array", type(None): "null",
              bool: "boolean", int: "integer", float: "number"}


def encode(value):
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def answer_key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def primary_language(row, entry):
    if entry["repository"] == "CohereLabs/aya_dataset":
        return "zh"
    if entry["repository"] == "nvidia/Nemotron-SFT-Safety-v2":
        direction = row.get("translation_languages")
        if direction is None:
            return "en"
        source, target = direction.split("_")
        if source != "en" or target not in entry["language"].split(","):
            raise ValueError(f"Unknown translation direction: {direction}")
        return target
    return row.get("language") or entry["language"]


def read_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as reader:
            columns = (["messages"] if "messages" in reader.schema_arrow.names else
                       ["inputs", "targets", "language", "language_code", "annotation_type"])
            for batch in reader.iter_batches(batch_size=256, columns=columns):
                yield from batch.to_pylist()
    elif path.suffix == ".json":
        yield from orjson.loads(path.read_bytes())
    else:
        with path.open("rb") as stream:
            for line in stream:
                yield orjson.loads(line)


def glaive(row):
    tools = [{"type": "function", "function": item} for item in orjson.loads(row["tools"])]
    messages = []
    for turn in row["conversations"]:
        role, value = turn["from"], turn["value"]
        if role == "function_call":
            messages.append({"role": "assistant", "tool_calls": [{"function": orjson.loads(value)}]})
        else:
            role = {"human": "user", "gpt": "assistant", "observation": "tool"}[role]
            messages.append({"role": role, "content": value})
    if not any(m.get("tool_calls") for m in messages) or not any(
        re.search(r"[\u3400-\u9fff]{2}", m["content"]) for m in messages if m["role"] == "user"
    ):
        raise ValueError("outside_chinese_tool_subset")
    return messages, tools


def valid_arguments(args, schema):
    if not isinstance(args, dict) or not set(schema.get("required") or []) <= args.keys():
        return False
    properties = schema.get("properties") or {}
    if schema.get("additionalProperties") is False and args.keys() - properties.keys():
        return False
    for key, value in args.items():
        spec = properties.get(key)
        if not isinstance(spec, dict):
            continue
        allowed = spec.get("type")
        if isinstance(allowed, str):
            allowed = [allowed]
        actual = JSON_TYPES[type(value)]
        matches_number = actual == "integer" and allowed and "number" in allowed
        matches_integer = actual == "number" and value.is_integer() and allowed and "integer" in allowed
        if allowed and actual not in allowed and not matches_number and not matches_integer:
            return False
        if "enum" in spec and value not in spec["enum"]:
            return False
    return True


def assistant_trainable(message):
    enabled = True
    for key in ("trainable", "weight", "loss", "loss_mask"):
        if key not in message:
            continue
        value = message[key]
        if isinstance(value, str):
            value = value.strip().lower()
        if value in (0, "0", "false"):
            enabled = False
        elif value not in (1, "1", "true"):
            raise ValueError("invalid_assistant_loss_flag")
    return enabled


def conversation(row, *, terminal_tools=()):
    if row.get("filter_reason"):
        raise ValueError("upstream_filter")
    if "annotation_type" in row:
        if row["language_code"] != "zho" or row["annotation_type"] != "original-annotations":
            raise ValueError("outside_chinese_original_annotations")
        if not re.search(r"[\u3400-\u9fff]", row["inputs"] + row["targets"]):
            raise ValueError("no_chinese_characters")
        messages = [{"role": "user", "content": row["inputs"]}, {"role": "assistant", "content": row["targets"]}]
        tools = []
    elif "conversations" in row:
        messages, tools = glaive(row)
    else:
        messages, tools = row["messages"], row.get("tools") or []
    definitions = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    if any(t.get("type") != "function" for t in tools) or any(
        not isinstance(name, str) or not name.strip() for name in definitions
    ):
        raise ValueError("invalid_tool_declaration")
    if len(definitions) != len(tools):
        raise ValueError("duplicate_tool_name")
    pending = {}
    result = []
    calls = 0
    thinking = False
    previous = None
    for msg in messages:
        role = msg["role"]
        content = msg.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("nontext_message")
        out = {"role": role, "content": content}
        if role not in {"tool", "system"} and pending:
            raise ValueError("missing_tool_result")
        if role == "system":
            if content.strip():
                result.append(out)
            continue
        elif role == "user":
            if previous not in {None, "system", "assistant"} or not content.strip():
                raise ValueError("invalid_user")
        elif role == "assistant":
            if not assistant_trainable(msg):
                out["trainable"] = False
            if previous not in {"user", "tool"}:
                raise ValueError("unexpected_assistant")
            if msg.get("function_call"):
                raise ValueError("legacy_function_call")
            if "reasoning_effort" in msg:
                out["reasoning_effort"] = msg["reasoning_effort"]
                if out["reasoning_effort"] not in {"off", "low", "medium", "high"}:
                    raise ValueError("unknown_assistant_effort")
            reasoning = msg.get("reasoning_content") or ""
            if reasoning.strip():
                if out.get("reasoning_effort") == "off":
                    raise ValueError("off_assistant_has_reasoning")
                out["reasoning_content"] = reasoning
                thinking = True
            if "<think>" in content or "</think>" in content:
                if not re.match(r"^\s*<think>.+?</think>\s*\S", content, flags=re.S):
                    raise ValueError("ambiguous_think_tags")
                thinking = True
            if not content.strip() and not msg.get("tool_calls"):
                raise ValueError("empty_assistant_target")
            for idx, call in enumerate(msg.get("tool_calls") or []):
                name = call["function"]["name"]
                if name not in definitions:
                    raise ValueError("undeclared_tool")
                args = call["function"]["arguments"]
                if isinstance(args, str):
                    try:
                        args = orjson.loads(args)
                    except orjson.JSONDecodeError as error:
                        raise ValueError("invalid_tool_json") from error
                if not valid_arguments(args, definitions[name]):
                    raise ValueError("invalid_tool_arguments")
                calls += 1
                stable_id = f"call_{calls}"
                source_id = call.get("id") or f"_missing_{idx}"
                if source_id in pending:
                    raise ValueError("duplicate_call_id")
                pending[source_id] = (stable_id, name)
                out.setdefault("tool_calls", []).append({
                    "type": "function", "id": stable_id,
                    "function": {"name": name, "arguments": encode(args).decode()},
                })
        elif role == "tool":
            key = msg.get("tool_call_id")
            if not key and len(pending) == 1:
                key = next(iter(pending))
            if key not in pending or not content.strip():
                raise ValueError("unmatched_or_empty_result")
            out["tool_call_id"], name = pending.pop(key)
            if msg.get("name") and msg["name"] != name:
                raise ValueError("tool_result_name_mismatch")
            out["name"] = name
        else:
            raise ValueError("unknown_role")
        previous = role
        result.append(out)
    final_calls = result[-1].get("tool_calls", []) if result else []
    terminal = (len(final_calls) == 1 and len(pending) == 1
                and final_calls[0]["function"]["name"] in terminal_tools)
    if (not result or result[-1]["role"] != "assistant"
            or (not terminal and (pending or not result[-1]["content"].strip()))):
        raise ValueError("missing_final_answer")
    if not any(m["role"] == "assistant" and m.get("trainable", True) for m in result):
        raise ValueError("no_supervised_assistant")
    meta = row.get("metadata") or {}
    if "ground_truth" in meta and "final_answer_entity" in meta:
        # Search trajectories may end with a fluent but incorrect entity.
        final_text = result[-1]["content"].strip()
        segments = re.split(r"\bfinal\s+answer\s*[*_:：\-]*\s*", final_text, flags=re.I)
        answer = segments[-1] if len(segments) > 1 else final_text.splitlines()[-1]
        reference = answer_key(meta["ground_truth"])
        if not reference or answer_key(answer) != reference:
            raise ValueError("unconfirmed_search_answer")
    payload = {"messages": result, "tools": tools}
    return payload, thinking, calls


def prepare(manifest, raw, output):
    if output.exists():
        raise FileExistsError(output)
    with manifest.open() as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    seen = set()
    reports = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".agent-sft-", dir=output.parent) as temporary:
        stage = Path(temporary) / "pool"
        stage.mkdir()
        for entry in sources:
            source = entry["local_path"]
            path = raw / source
            if path.stat().st_size != int(entry["bytes"]) or checksum(path) != entry["sha256"]:
                raise ValueError(f"Source integrity failure: {path}")
            counts, rejects, langs = Counter(), Counter(), Counter()
            target = stage / (source + ".sft.jsonl")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with target.open("wb") as writer:
                for number, row in enumerate(read_rows(path), 1):
                    counts["input_rows"] += 1
                    try:
                        payload, thinking, calls = conversation(row)
                    except (ValueError, TypeError, KeyError, AttributeError) as error:
                        reason = str(error) if type(error) is ValueError else type(error).__name__
                        rejects[reason] += 1
                        continue
                    data = encode(payload)
                    fingerprint = hashlib.sha256(data).digest()
                    if fingerprint in seen:
                        rejects["exact_duplicate"] += 1
                        continue
                    seen.add(fingerprint)
                    lang = primary_language(row, entry)
                    langs[lang] += 1
                    meta = {"source_row": number, "language": lang, "thinking": thinking}
                    if "annotation_type" in row:
                        meta["language_variant"] = row["language"]
                    if row.get("license"):
                        meta["license"] = row["license"]
                    line = data[:-1] + b',"provenance":' + encode(meta) + b'}\n'
                    writer.write(line)
                    digest.update(line)
                    counts["rows"] += 1
                    counts["payload_bytes"] += len(data) + 1
                    counts["thinking" if thinking else "no_thinking"] += 1
                    counts["tool_conversations"] += bool(calls)
                    counts["tool_calls"] += calls
                    if calls:
                        counts["tool_with_thinking" if thinking else "tool_without_thinking"] += 1
            if not counts["rows"]:
                raise ValueError(f"No accepted rows: {source} {rejects}")
            report = dict(source=entry, output=str(target.relative_to(stage)), sha256=digest.hexdigest(),
                          file_bytes=target.stat().st_size, counts=dict(counts),
                          rejected=dict(rejects), languages=dict(langs))
            reports.append(report)
            print(source, dict(counts), dict(rejects), flush=True)
        total = sum((Counter(r["counts"]) for r in reports), Counter())
        report = {"sources": reports, "total": dict(total),
                  "source_bytes": sum(int(row["bytes"]) for row in sources),
                  "file_bytes": sum(r["file_bytes"] for r in reports)}
        (stage / "report.json").write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.raw_dir, args.output_dir)
