"""Independently read a curated Agent pool, validate all rows and sample every split."""
import argparse
import gzip
import hashlib
import random
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from prepare_agent_sft import conversation


def prompt_key(messages):
    first = next(m["content"] for m in messages if m["role"] == "user")
    text = " ".join(unicodedata.normalize("NFKC", first).casefold().split())
    return hashlib.sha256(text.encode()).digest()


def verify(job):
    root, shard, split, held_out = job
    path = root / split / shard["output"]
    expected = shard["counts"].get(split, 0)
    selected = set(random.Random(528).sample(range(expected), min(32, expected)))
    checksum, keys, counts, samples = hashlib.sha256(), set(), Counter(), []
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            checksum.update(line)
            row = orjson.loads(line)
            messages = row["messages"]
            _, thinking, calls = conversation(row)
            meta = row["provenance"]
            if meta["thinking"] != thinking or thinking != (meta["thinking_origin"] == "native_thinking"):
                raise ValueError(f"thinking mismatch at {path}:{index + 1}")
            key = prompt_key(messages)
            if split == "validation":
                keys.add(key)
            elif key in held_out:
                raise ValueError(f"train/validation prompt overlap at {path}:{index + 1}")
            counts["rows"] += 1
            counts["tool_calls"] += calls
            counts["payload_bytes"] += len(orjson.dumps({"messages": messages, "tools": row["tools"]})) + 1
            if calls:
                counts[meta["language"] + "_tool"] += 1
                counts[meta["thinking_origin"] + "_tool"] += 1
            elif row["tools"]:
                counts["tools_declared_without_call"] += 1
            else:
                counts["tool_free"] += 1
                counts[meta["language"] + "_tool_free"] += 1
            if index in selected:
                samples.append(dict(source=shard["output"], split=split, **row))
    receipt = shard["files"][split]
    if counts["rows"] != expected or checksum.hexdigest() != receipt["sha256"] or path.stat().st_size != receipt["bytes"]:
        raise ValueError(f"row count, size or checksum mismatch: {path}")
    return keys, counts, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = orjson.loads((args.pool / "report.json").read_bytes())
    held_out, counts, previews = set(), Counter(), []
    for split in ("validation", "train"):
        jobs = [(args.pool, shard, split, held_out) for shard in report["sources"]]
        # Workers use a frozen validation inventory throughout the training pass.
        with ProcessPoolExecutor(args.workers) as executor:
            for keys, stat, rows in executor.map(verify, jobs):
                if split == "validation":
                    held_out.update(keys)
                counts.update(stat)
                previews.extend(rows)
    total = report["counts"]
    if counts["rows"] != total["train"] + total["validation"] or counts["payload_bytes"] != total["payload_bytes"]:
        raise ValueError("aggregate count or size mismatch")
    with TemporaryDirectory(dir=args.output.parent, prefix=".sft-audit-") as temp:
        stage = Path(temp) / "audit"
        stage.mkdir()
        with gzip.open(stage / "previews.jsonl.gz", "wb") as writer:
            for row in previews:
                writer.write(orjson.dumps(row) + b"\n")
        result = dict(verified_files=len(report["sources"])*2, counts=dict(counts),
                      distinct_validation_prompts=len(held_out), overlapping_train_prompts=0,
                      preview_rows=len(previews))
        (stage / "audit.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(args.output)
        print(result, flush=True)


if __name__ == "__main__":
    main()
