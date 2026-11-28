"""Cache verified Parquet shards as document-level Arrow token lists."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
from pyarrow import parquet
from transformers import AutoTokenizer

if __package__:
    from .prepare_pretrain import clean
else:
    from prepare_pretrain import clean


SCHEMA = pa.schema([
    ("source_row", pa.int64()),
    ("document_id", pa.string()),
    ("url", pa.string()),
    ("sha256", pa.binary(32)),
    ("input_ids", pa.list_(pa.uint16())),
])


def file_state(path: Path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_shard(source, raw_dir, output_dir, tokenizer_dir, tokenizer_checksum):
    raw_path = raw_dir / source["local_path"]
    output_path = output_dir / Path(source["local_path"]).with_suffix(".arrow")
    report = output_path.with_suffix(".json")
    starting_state = file_state(raw_path)
    if starting_state[0] != int(source["bytes"]) or file_sha256(raw_path) != source["sha256"]:
        raise ValueError(f"raw shard failed integrity check: {raw_path}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if max(tokenizer.get_vocab().values()) > 65535:
        raise ValueError("token IDs exceed uint16")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(scanned=0, filtered=0, exact_duplicates=0, documents=0, body_tokens=0)
    seen = set()
    with TemporaryDirectory(prefix=".cache-", dir=output_path.parent) as temporary:
        staged = Path(temporary) / output_path.name
        with parquet.ParquetFile(raw_path) as reader, pa.ipc.new_file(staged, SCHEMA) as writer:
            for batch in reader.iter_batches(batch_size=128, columns=["id", "url", "text"]):
                rows, texts = [], []
                for row in batch.to_pylist():
                    raw_index = counts["scanned"]
                    counts["scanned"] += 1
                    result = clean(row, source["language"])
                    if result is None:
                        counts["filtered"] += 1
                        continue
                    doc, _ = result
                    digest = bytes.fromhex(doc["sha256"])
                    if digest in seen:
                        counts["exact_duplicates"] += 1
                        continue
                    seen.add(digest)
                    rows.append(dict(source_row=raw_index, document_id=str(doc["id"]), url=doc["url"], sha256=digest))
                    texts.append(doc["text"])
                if not rows:
                    continue
                encoded = tokenizer(texts, add_special_tokens=False, split_special_tokens=True, verbose=False)
                for row, ids in zip(rows, encoded["input_ids"], strict=True):
                    row["input_ids"] = ids
                    counts["body_tokens"] += len(ids)
                counts["documents"] += len(rows)
                writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
        if file_state(raw_path) != starting_state:
            raise ValueError(f"raw shard changed during tokenization: {raw_path}")
        metadata = dict(source=source, tokenizer_sha256=tokenizer_checksum, **counts)
        staged_report = Path(temporary) / report.name
        staged_report.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        staged.replace(output_path)
        staged_report.replace(report)
    return counts


def run(args):
    with args.manifest.open() as stream:
        sources = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda row: int(row["bytes"]))
    checksum = file_sha256(args.tokenizer / "tokenizer.json")
    output = args.output_dir
    fingerprint = output / ".tokenizer-sha256"
    legacy = output / checksum
    if fingerprint.is_file():
        if fingerprint.read_text().strip() != checksum:
            raise ValueError(f"Choose a separate cache directory for this tokenizer: {output}")
    elif legacy.is_dir():
        output = legacy
    else:
        fingerprint.write_text(checksum + "\n")
    remaining = {}
    for source in sources:
        name = source["local_path"]
        data = output / Path(name).with_suffix(".arrow")
        report = data.with_suffix(".json")
        if data.is_file() and report.is_file():
            cached = json.loads(report.read_text())
            if cached["source"] == source and cached["tokenizer_sha256"] == checksum:
                continue
        remaining[name] = source
    print(f"{len(sources) - len(remaining)}/{len(sources)} shards cached, {args.workers} workers, {output}", flush=True)
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    active = {}
    failed = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while remaining or active:
            for name, source in list(remaining.items()):
                if len(active) == args.workers:
                    break
                raw_file = args.raw_dir / name
                try:
                    state = file_state(raw_file)
                except FileNotFoundError:
                    continue
                if state[0] != int(source["bytes"]) or failed.get(name) == state:
                    continue
                future = pool.submit(cache_shard, source, args.raw_dir, output, args.tokenizer, checksum)
                active[future] = (source, state)
                del remaining[name]
                print(f"START {name}", flush=True)
            if not active:
                if args.once or not remaining:
                    break
                time.sleep(args.poll_seconds)
                continue
            ready, _ = wait(active, timeout=args.poll_seconds, return_when=FIRST_COMPLETED)
            for future in ready:
                source, state = active.pop(future)
                name = source["local_path"]
                try:
                    stats = future.result()
                except Exception as error:
                    remaining[name] = source
                    failed[name] = state
                    print(f"FAILED {name}: {error}", flush=True)
                    continue
                failed.pop(name, None)
                print(f"DONE {name} {json.dumps(stats)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} shards failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw-dir", "tokenizer", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--once", action="store_true", help="stop after processing the available shards")
    args = parser.parse_args()
    if args.workers < 1 or args.poll_seconds < 1:
        parser.error("workers and poll-seconds must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".cache.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
