"""Re-read converted raw SFT shards and verify the exact native tool wire format."""
import argparse
import gzip
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from scripts.corpus.curate_agent_sft import partition
from shiyan.agent_tools import validate_tool_calls


def inspect(job):
    path, rel, split, expected = job
    sha, stats, previews = hashlib.sha256(), Counter(), {}
    with path.open("rb") as file:
        for line in file:
            sha.update(line)
            row = orjson.loads(line)
            messages, tools = row["messages"], row["tools"]
            validate_tool_calls(messages, tools, canonical=True)
            if partition(messages) != split:
                raise ValueError(f"Prompt in wrong split: {rel}")
            calls = sum(len(m.get("tool_calls", [])) for m in messages)
            last = messages[-1].get("tool_calls", [])
            terminal = (len(last) == 1 and last[0]["function"]["name"] == "finish"
                        and messages[-1]["role"] == "assistant")
            stats["terminal_finish_without_result"] += terminal
            if calls != sum(m["role"] == "tool" for m in messages) + terminal:
                raise ValueError(f"Missing tool result in {rel}")
            if any(not isinstance(c["function"]["arguments"], str)
                   for m in messages for c in m.get("tool_calls", [])):
                raise ValueError(f"Unserialized tool arguments in {rel}")
            stats["rows"] += 1
            stats["bytes"] += len(line)
            stats["calls"] += calls
            group = "tool" if calls else "declared_only" if tools else "chat"
            stats[group] += 1
            stats["multi_user"] += sum(m["role"] == "user" for m in messages) > 1
            stats["multi_call_round"] += sum(bool(m.get("tool_calls")) for m in messages) > 1
            stats["masked_assistant_turns"] += sum(m.get("trainable") is False for m in messages)
            # Keep compact real examples of each kind for template and label round-trips.
            if group not in previews or len(line) < previews[group][0]:
                previews[group] = (len(line), row)
    if stats["rows"] != expected:
        raise ValueError(f"Row count mismatch in {split}/{rel}")
    return dict(path=f"{split}/{rel}", counts=stats, sha256=sha.hexdigest()), [r for _, r in previews.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    records = orjson.loads((args.pool / "report.json").read_bytes())
    out = args.pool / "audit"
    if out.exists():
        raise FileExistsError(out)
    jobs = [(args.pool / split / r["shard"], r["shard"], split, r["counts"].get(split, 0))
            for r in records for split in ("train", "validation")]
    langs, totals, files = {"zh": Counter(), "en": Counter()}, Counter(), []
    with TemporaryDirectory(dir=args.pool, prefix=".audit-") as temporary:
        stage = Path(temporary) / "audit"
        stage.mkdir()
        with gzip.open(stage / "previews.jsonl.gz", "wb") as examples, ProcessPoolExecutor(args.workers) as workers:
            for file, previews in workers.map(inspect, jobs):
                lang = Path(file["path"]).parts[1]
                langs.setdefault(lang, Counter()).update(file["counts"])
                totals.update(file["counts"])
                files.append(file)
                for row in previews:
                    examples.write(orjson.dumps({"source": file["path"], "split": Path(file["path"]).parts[0], **row}) + b"\n")
        if totals["calls"] != sum(r["counts"].get("calls", 0) for r in records):
            raise ValueError("Verified call count differs from conversion receipt")
        result = dict(counts=totals, languages=langs, files=files)
        (stage / "receipt.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2) + b"\n")
        stage.rename(out)
    print(totals)


if __name__ == "__main__":
    main()
