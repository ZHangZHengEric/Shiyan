"""Materialize and verify reusable full-length Agent SFT Arrow shards."""
import argparse
import hashlib
import json
import os
import sys
import fcntl
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import AutoTokenizer

from shiyan.sft import sft_example
from shiyan.sft_cache import cache_identity

SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8())),
                    ("labels", pa.list_(pa.int32()))])


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def initialize(tokenizer_dir):
    global tok
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)


def encode(job):
    source, dest, record = job
    rel = Path(record["path"]).with_suffix(".arrow")
    path = dest / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_suffix(".receipt.json")
    if marker.is_file():
        item = json.loads(marker.read_bytes())
        if ("context_2048" in item and item["source_sha256"] == record["sha256"] and path.is_file()
                and checksum(path) == item["sha256"]):
            return rel.parts[0], item
    rows = positions = supervised = largest = over_256k = 0
    profile = Counter()
    source_hash = hashlib.sha256()
    pending = []
    batch_tokens = 0
    with (source / record["path"]).open("rb") as inp, pa.OSFile(str(path), "wb") as out, pa.ipc.new_stream(out, SCHEMA) as writer:
        for line in inp:
            source_hash.update(line)
            session = json.loads(line)
            row = sft_example(session, tok, sys.maxsize, "agent")
            length = len(row["input_ids"])
            positions += length
            largest = max(largest, length)
            over_256k += length > 262144
            targets = length - row["labels"].count(-100)
            supervised += targets
            if length <= 2048:
                messages = session["messages"]
                users = [m["content"] for m in messages if m["role"] == "user"]
                group = "agent" if any(m.get("tool_calls") for m in messages) else "declared_only" if session["tools"] else "chat"
                profile["rows"] += 1
                profile["assistant_tokens"] += targets
                profile[group + "_rows"] += 1
                profile[group + "_assistant_tokens"] += targets
                if users and len(users[0].strip()) <= 8:
                    profile["short_first_user_rows"] += 1
                    profile["short_first_user_assistant_tokens"] += targets
                if len(users) > 1:
                    profile["multi_user_rows"] += 1
            rows += 1
            pending.append(row)
            batch_tokens += length
            if batch_tokens >= 131072:
                writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=SCHEMA))
                pending.clear()
                batch_tokens = 0
        if pending:
            writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=SCHEMA))
    if source_hash.hexdigest() != record["sha256"] or rows != record["counts"]["rows"]:
        raise ValueError(f"Source changed: {rel}")
    verified_rows = verified_tokens = verified_labels = 0
    with pa.memory_map(str(path), "r") as mapped:
        for batch in pa.ipc.open_stream(mapped):
            ids, attention, labels = batch.columns
            if not (ids.offsets.equals(attention.offsets) and ids.offsets.equals(labels.offsets)):
                raise ValueError(f"Unequal sequence lengths: {rel}")
            i, a, v = (c.values.to_numpy() for c in batch.columns)
            trained = v != -100
            if not np.all(a == 1) or not np.array_equal(v[trained], i[trained]):
                raise ValueError(f"Invalid cached training labels: {rel}")
            verified_rows += batch.num_rows
            verified_tokens += len(i)
            verified_labels += int(np.count_nonzero(trained))
    if (verified_rows, verified_tokens, verified_labels) != (rows, positions, supervised):
        raise ValueError(f"Verification failed: {rel}")
    print(f"{rel} {rows} rows {positions} tokens", flush=True)
    item = dict(file=str(Path(*rel.parts[1:])), context_2048=dict(profile), rows=rows, positions=positions,
                              supervised=supervised, max_length=largest, over_256k=over_256k,
                              source_sha256=record["sha256"], bytes=path.stat().st_size, sha256=checksum(path))
    pending_marker = marker.with_suffix(".tmp")
    pending_marker.write_text(json.dumps(item) + "\n")
    pending_marker.replace(marker)
    return rel.parts[0], item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    receipt = json.loads((args.source / "audit" / "receipt.json").read_bytes())
    identity = cache_identity(AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True))
    work = args.output.with_name("." + args.output.name + ".building")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = work / "data"
        target = {"identity": identity, "input": checksum(args.source / "audit" / "receipt.json")}
        run = work / "identity.json"
        if run.exists() and json.loads(run.read_bytes()) != target:
            raise ValueError(f"Different tokenizer or source in unfinished cache: {work}")
        run.write_text(json.dumps(target))
        groups = {"train": [], "validation": []}
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(str(args.tokenizer),)) as pool:
            jobs = [(args.source, stage, row) for row in receipt["files"]]
            for split, shard in pool.map(encode, jobs):
                groups[split].append(shard)
        for split, shards in groups.items():
            summary = {k: sum(s[k] for s in shards) for k in ("rows", "positions", "supervised", "over_256k", "bytes")}
            by_language = {}
            for shard in shards:
                lang = Path(shard["file"]).parts[0]
                by_language.setdefault(lang, Counter()).update(shard["context_2048"])
            summary.update(context_2048=by_language, identity=identity, max_length=max(s["max_length"] for s in shards), shards=shards)
            (stage / split / "sft-cache.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
