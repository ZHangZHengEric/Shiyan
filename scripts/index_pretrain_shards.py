"""Build a cross-shard exact-dedup index over existing document token caches."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


RECORD = np.dtype([
    ("sha256", "S32"), ("shard", "u4"), ("cache_row", "u4"),
    ("source_row", "u8"), ("body_tokens", "u4"),
])
INDEX_SCHEMA = pa.schema([
    ("sha256", pa.binary()), ("shard", pa.uint32()), ("cache_row", pa.uint32()),
    ("source_row", pa.uint64()), ("body_tokens", pa.uint32()),
])
BATCH_SIZE = 131_072


def find_shards(cache: Path, manifest: Path) -> list[dict]:
    with manifest.open(encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    expected = {source["local_path"] for source in sources}
    notes = {}
    for report in cache.rglob("*.json"):
        if any(component.startswith(".cache-") for component in report.parts):
            continue
        item = json.loads(report.read_text())
        location = (item.get("source") or {}).get("local_path")
        if location not in expected:
            continue
        if location in notes:
            raise ValueError(f"Multiple cached copies of {location}; select one tokenizer root")
        notes[location] = report, item
    shards = []
    # First occurrence is the representative. Prefer reference articles over web copies.
    for source in sorted(sources, key=lambda row: (
        row["repository"] != "wikimedia/wikipedia", row["local_path"],
    )):
        path = source["local_path"]
        if path not in notes:
            raise FileNotFoundError(f"Missing cache report for {path}")
        report, item = notes[path]
        for key in ("sha256", "revision", "repository", "source_path", "language"):
            if source[key] != item["source"][key]:
                raise ValueError(f"Cached source metadata differs for {path}, key {key}")
        arrow = report.with_suffix(".arrow")
        if not arrow.is_file():
            raise FileNotFoundError(arrow)
        shards.append(dict(item, arrow_file=str(arrow.resolve())))
    if not shards or len({row["tokenizer_sha256"] for row in shards}) != 1:
        raise ValueError("All shards must use the same tokenizer")
    return shards


def index_rows(shards: list[dict]) -> np.ndarray:
    records = np.empty(sum(row["documents"] for row in shards), dtype=RECORD)
    cursor = 0
    for index, shard in enumerate(shards):
        local = 0
        with pa.memory_map(shard["arrow_file"], "r") as file:
            reader = pa.ipc.open_file(file, options=pa.ipc.IpcReadOptions(included_fields=[0, 3, 4]))
            for n in range(reader.num_record_batches):
                batch = reader.get_batch(n)
                count = batch.num_rows
                destination = records[cursor:cursor + count]
                digests = batch.column("sha256")
                if digests.null_count or digests.type != pa.binary(32):
                    raise ValueError(f"Invalid SHA-256 column in {shard['arrow_file']}")
                destination["sha256"] = np.frombuffer(
                    digests.buffers()[1], dtype="S32", count=count, offset=digests.offset * 32,
                )
                destination["shard"] = index
                destination["cache_row"] = np.arange(local, local + count, dtype=np.uint32)
                destination["source_row"] = batch.column("source_row").to_numpy()
                offsets = batch.column("input_ids").offsets.to_numpy()
                destination["body_tokens"] = np.diff(offsets)
                local += count
                cursor += count
        if local != shard["documents"]:
            raise ValueError(f"Cache row count mismatch in {shard['arrow_file']}")
    if cursor != len(records):
        raise ValueError("Cache row count changed while indexing")
    return records


def write_splits(folder, records, selected, protected, shards):
    counts = {"train": Counter(), "validation": Counter()}
    path = lambda split: folder / f"{split}.parquet"
    with pq.ParquetWriter(path("train"), INDEX_SCHEMA, compression="zstd") as train, (
        pq.ParquetWriter(path("validation"), INDEX_SCHEMA, compression="zstd")
    ) as validation:
        for start in range(0, len(selected), BATCH_SIZE):
            rows = records[selected[start:start + BATCH_SIZE]]
            digests = np.ascontiguousarray(rows["sha256"])
            prefixes = digests.view(np.uint8).reshape(-1, 32)
            scores = np.ascontiguousarray(prefixes[:, :4]).view(">u4").ravel()
            in_protected = np.isin(digests, protected)
            in_validation = (scores % 100 < 2) | in_protected
            for split, writer, keep in (
                ("train", train, ~in_validation), ("validation", validation, in_validation),
            ):
                part = rows[keep]
                if not len(part):
                    continue
                keys = part["sha256"].tobytes()
                data = [pa.array([keys[i:i + 32] for i in range(0, len(keys), 32)], type=pa.binary())]
                data.extend(pa.array(part[col]) for col in RECORD.names[1:])
                writer.write_batch(pa.RecordBatch.from_arrays(data, schema=INDEX_SCHEMA))
                stats = counts[split]
                stats["documents"] += len(part)
                stats["body_tokens"] += int(part["body_tokens"].sum())
                stats["protected_documents"] += int((in_protected & keep).sum())
                for index in np.unique(part["shard"]):
                    selected_part = part[part["shard"] == index]
                    lang = shards[index]["source"]["language"]
                    stats[f"{lang}_documents"] += len(selected_part)
                    stats[f"{lang}_body_tokens"] += int(selected_part["body_tokens"].sum())
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "manifest", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--protected-validation", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    shards = find_shards(args.cache, args.manifest)
    protected = set()
    for path in args.protected_validation:
        with path.open(encoding="utf-8") as stream:
            protected.update(bytes.fromhex(json.loads(line)["sha256"]) for line in stream)
    protected = np.frombuffer(b"".join(sorted(protected)), dtype="S32")
    print("INDEX",len(shards),"shards",flush=True)
    records = index_rows(shards)
    print("SORT",len(records),"documents",flush=True)
    order = np.argsort(records["sha256"], kind="stable")
    ordered_digest = records["sha256"][order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = ordered_digest[:-1] != ordered_digest[1:]
    selected = np.sort(order[first])
    print("EXACT_DEDUP",len(records)-len(selected),"duplicate documents",flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pretrain-index-", dir=args.output.parent) as temporary:
        staging = Path(temporary) / "index"
        staging.mkdir()
        counts = write_splits(staging, records, selected, protected, shards)
        metadata = {
            "status": "draft_pending_near_duplicate_review",
            "tokenizer_sha256": shards[0]["tokenizer_sha256"],
            "document_input": len(records),
            "body_token_input": int(records["body_tokens"].sum()),
            "exact_duplicates_removed": len(records)-len(selected),
            "splits": counts,
            "protected_validation_sha256_count": len(protected),
            "source_shards": shards,
        }
        (staging/"manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
        staging.rename(args.output)
    print("DRAFT_READY",dict(counts),flush=True)


if __name__ == "__main__":
    main()
