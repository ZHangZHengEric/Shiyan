"""Prepare document-level Arrow streams for supplementary code and text."""

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

if __package__:
    from .cache_pretrain_shards import file_sha256
    from .prepare_pretrain import EMAIL, clean
else:
    from cache_pretrain_shards import file_sha256
    from prepare_pretrain import EMAIL, clean


SCHEMA = pa.schema([
    ("source_row", pa.uint64()), ("id", pa.string()), ("url", pa.string()),
    ("language", pa.string()), ("license", pa.string()),
    ("sha256", pa.binary()), ("input_ids", pa.list_(pa.uint16())),
])
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "unlicense"}
SKIP_PATHS = {"vendor", "node_modules", "dist", "build", "third_party", "third-party"}


def raw_batches(path):
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            while lines := list(islice(stream, 128)):
                yield [json.loads(line) for line in lines]
    else:
        fields = {
            "text", "url", "id", "code", "content", "repo_name", "path", "license", "language",
            "repository_name", "func_path_in_repository", "func_name", "func_code_url",
            "func_documentation_string", "whole_func_string",
        }
        with pq.ParquetFile(path) as reader:
            columns = [name for name in reader.schema_arrow.names if name in fields]
            for batch in reader.iter_batches(batch_size=128, columns=columns):
                yield batch.to_pylist()


def document(source, row, index):
    group = source["group"]
    if group in {"open-web-math", "industry-finance", "industry-law"}:
        text, url = row.get("text"), row.get("url") or source["url"]
        if not isinstance(text, str):
            return None
        result = clean(dict(text=text, id=str(row.get("id", index)), url=url), source["language"])
        if not result:
            return None
        doc, _ = result
        license_name = "ODC-By-1.0" if group == "open-web-math" else None
        return doc["id"], doc["url"], source["language"], license_name, doc["text"], bytes.fromhex(doc["sha256"])

    if group == "code-search-net":
        if not row.get("func_documentation_string") or not row.get("func_code_url"):
            return None
        path = row["func_path_in_repository"]
        identifier = f"{row['repository_name']}:{path}:{row['func_name']}"
        text, url, license_name = row["whole_func_string"], row["func_code_url"], None
    else:
        path = row.get("path")
        license_name = (row.get("license") or "").lower()
        if license_name not in PERMISSIVE:
            return None
        repository = row["repo_name"]
        identifier = f"{repository}:{path}"
        text, url = row.get("code") or row.get("content"), f"https://github.com/{repository}"
    if not text or not path or not 60 <= len(text) <= 64_000 or "\x00" in text:
        return None
    if SKIP_PATHS.intersection(path.split("/")) or path.endswith(".min.js"):
        return None
    text = EMAIL.sub("[email]", text)
    digest = hashlib.sha256(text.replace("\r\n", "\n").strip("\n").encode()).digest()
    language = row.get("language") or Path(path).suffix.removeprefix(".")
    return identifier, url, language, license_name, text, digest


def cache_path(output, row):
    if row["group"].startswith("industry-"):
        prior = output / "industry-corpus" / f"{row['group']}.arrow"
        prior_report = prior.with_suffix(".json")
        if prior_report.is_file():
            if json.loads(prior_report.read_text())["source"]["path"] == row["path"]:
                return prior
    return output / Path(row["path"]).with_suffix(".arrow")


def prepare(row, raw, output, tokenizer_path, checksum):
    source = raw / row["path"]
    destination = cache_path(output, row)
    report = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if max(tokenizer.get_vocab().values()) > 65535:
        raise ValueError("token IDs exceed uint16")
    rows = kept = total = 0
    seen = set()
    with TemporaryDirectory(prefix=".cache-", dir=destination.parent) as directory:
        temporary = Path(directory)
        staged = temporary / destination.name
        with pa.ipc.new_stream(staged, SCHEMA) as writer:
            for batch in raw_batches(source):
                records, texts = [], []
                for entry in batch:
                    result = document(row, entry, rows)
                    rows += 1
                    if result is None or result[-1] in seen:
                        continue
                    identity, url, language, license_name, text, digest = result
                    seen.add(digest)
                    records.append(dict(
                        source_row=rows-1, id=identity, url=url, language=language,
                        license=license_name, sha256=digest,
                    ))
                    texts.append(text)
                if records:
                    ids = tokenizer(texts, add_special_tokens=False, split_special_tokens=True, verbose=False)["input_ids"]
                    for record, values in zip(records, ids, strict=True):
                        record["input_ids"] = values
                        total += len(values)
                    kept += len(records)
                    writer.write_batch(pa.RecordBatch.from_pylist(records, schema=SCHEMA))
        receipt = temporary / report.name
        receipt.write_text(json.dumps(dict(
            source=row, tokenizer_sha256=checksum, rows=rows, kept=kept, tokens=total,
        ), indent=2) + "\n")
        staged.replace(destination)
        receipt.replace(report)
    return kept, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "raw-dir", "output-dir", "tokenizer"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checksum = file_sha256(args.tokenizer / "tokenizer.json")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    with args.manifest.open(encoding="utf-8") as stream:
        rows = [entry for entry in csv.DictReader(stream, delimiter="\t") if
                entry["path"].endswith((".parquet", ".jsonl.gz"))]
    remaining = {}
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid local path: {relative}")
        cache = cache_path(args.output_dir, row)
        receipt = cache.with_suffix(".json")
        if cache.is_file() and receipt.is_file():
            previous = json.loads(receipt.read_text())
            if previous.get("tokenizer_sha256") == checksum:
                continue
            raise ValueError(f"Different tokenizer for {cache}")
        remaining[row["path"]] = row
    failures = []
    with (args.output_dir / ".supplement-cache.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            active = {}
            while remaining or active:
                for name, row in list(remaining.items()):
                    if len(active) >= args.workers:
                        break
                    path = args.raw_dir / name
                    if path.is_file() and path.stat().st_size == int(row["bytes"]):
                        future = pool.submit(prepare, row, args.raw_dir, args.output_dir, args.tokenizer, checksum)
                        active[future] = name
                        del remaining[name]
                if not active:
                    if args.once or not remaining:
                        break
                    time.sleep(10)
                    continue
                done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    name = active.pop(future)
                    try:
                        print("READY", name, future.result(), flush=True)
                    except Exception as error:
                        failures.append(name)
                        print("FAILED", name, error, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} shards failed")


if __name__ == "__main__":
    main()
