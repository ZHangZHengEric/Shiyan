"""Build a reusable training stream from the audited exact-dedup index."""

import argparse
import ctypes
import hashlib
import json
import struct
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfileobj, copytree, disk_usage
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def select(index, shards, thresholds):
    result = defaultdict(list)
    for part in pq.ParquetFile(index).iter_batches(batch_size=131_072, columns=["sha256", "shard", "cache_row"]):
        shard_ids = part.column("shard").to_numpy()
        row_ids = part.column("cache_row").to_numpy()
        digest = part.column("sha256").cast(pa.binary(32))
        values = np.frombuffer(digest.buffers()[1], dtype=np.uint8, count=len(digest)*32,
                               offset=digest.offset*32).reshape(-1, 32)
        uniform = np.ascontiguousarray(values[:, 4:8]).view(">u4").ravel()
        for shard in np.unique(shard_ids):
            lang = shards[shard]["source"]["language"]
            if lang not in thresholds:
                continue
            mask = (shard_ids == shard) & (uniform < thresholds[lang])
            if mask.any():
                result[int(shard)].append(row_ids[mask])
    return {shard: np.concatenate(chunks) for shard, chunks in result.items()}


def documents(selection, shards):
    for index, rows in selection.items():
        spec = shards[index]
        with pa.memory_map(spec["arrow_file"], "r") as file:
            reader = pa.ipc.open_file(file, options=pa.ipc.IpcReadOptions(included_fields=[4]))
            cursor = 0
            for number in range(reader.num_record_batches):
                batch = reader.get_batch(number).column("input_ids")
                low, high = rows.searchsorted((cursor, cursor + len(batch)))
                if low != high:
                    offsets = batch.offsets.to_numpy()
                    values = batch.values.to_numpy()
                    for row in rows[low:high] - cursor:
                        yield spec["source"]["language"], values[offsets[row]:offsets[row + 1]]
                cursor += len(batch)
            if int(rows[-1]) >= cursor:
                raise ValueError(f"Indexed row outside {spec['arrow_file']}")


def write_stream(path, docs, controls, checksum, overlap, validation):
    counts = Counter()
    path.mkdir()
    bos, eos = (struct.pack("<H", token) for token in controls)
    with (path/"tokens.bin").open("wb", buffering=8<<20) as token_file, (
        path/"starts.bin"
    ).open("wb", buffering=1<<20) as start_file:
        for language, ids in docs:
            pointer = ids.ctypes.data
            if validation:
                overlap.add_validation(pointer, len(ids))
            elif overlap.overlaps_validation(pointer, len(ids)):
                counts["near_validation_documents_removed"] += 1
                counts["near_validation_tokens_removed"] += len(ids)
                continue
            start_file.write(struct.pack("<Q", counts["positions"]))
            token_file.write(bos)
            token_file.write(memoryview(ids))
            token_file.write(eos)
            counts["positions"] += len(ids) + 2
            counts["documents"] += 1
            counts[f"{language}_body_tokens"] += len(ids)
    (path/"manifest.json").write_text(json.dumps(dict(counts, tokenizer_sha256=checksum), indent=2)+"\n")
    return dict(counts)


def register_validation(path, checksum, overlap):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["tokenizer_sha256"] != checksum:
        raise ValueError("Fixed validation set uses a different tokenizer")
    tokens = np.memmap(path / "tokens.bin", dtype="<u2", mode="r")
    starts = np.memmap(path / "starts.bin", dtype="<u8", mode="r")
    if len(tokens) != manifest["positions"] or len(starts) != manifest["documents"]:
        raise ValueError("Incomplete fixed validation stream")
    for start, stop in zip(starts, [*starts[1:], len(tokens)], strict=True):
        body = tokens[int(start) + 1:int(stop) - 1]
        overlap.add_validation(body.ctypes.data, len(body))
    return manifest


def load_overlap(path):
    overlap = ctypes.CDLL(str(path.resolve()))
    overlap.add_validation.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    overlap.add_validation.restype = None
    overlap.overlaps_validation.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    overlap.overlaps_validation.restype = ctypes.c_bool
    return overlap


_worker_overlap = None


def init_worker(library, validation, checksum):
    global _worker_overlap
    _worker_overlap = load_overlap(library)
    register_validation(validation, checksum, _worker_overlap)


def write_part(path, rows, shard, controls, checksum):
    counts = write_stream(path, documents({0: rows}, [shard]), controls, checksum, _worker_overlap, False)
    print("PACKED", path.name, counts.get("positions", 0), flush=True)
    return counts


def write_parallel(path, selection, shards, controls, checksum, args, train):
    required = 2 * train["body_tokens"] + 12 * train["documents"]
    if disk_usage(args.part_staging).free < required:
        raise ValueError("Insufficient temporary space for packed shards")
    with TemporaryDirectory(prefix="shiyan-packed-parts-", dir=args.part_staging) as tmp:
        parts = [(Path(tmp) / str(index), rows, shards[index]) for index, rows in selection.items()]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn"), initializer=init_worker,
            initargs=(args.overlap_library, path.parent / "validation", checksum),
        ) as pool:
            futures = [pool.submit(write_part, dest, rows, shard, controls, checksum)
                       for dest, rows, shard in parts]
            counts = Counter()
            path.mkdir()
            with (path / "tokens.bin").open("wb", buffering=8 << 20) as tokens, (
                path / "starts.bin"
            ).open("wb", buffering=1 << 20) as starts:
                for (part, _, _), future in zip(parts, futures, strict=True):
                    part_counts = future.result()
                    with (part / "tokens.bin").open("rb") as source:
                        copyfileobj(source, tokens, length=8 << 20)
                    offsets = np.fromfile(part / "starts.bin", dtype="<u8")
                    (offsets + np.uint64(counts["positions"])).tofile(starts)
                    counts.update(part_counts)
            (path / "manifest.json").write_text(json.dumps(dict(counts, tokenizer_sha256=checksum), indent=2) + "\n")
    return dict(counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("index","tokenizer","output","overlap-library"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    parser.add_argument("--all-indexed", action="store_true", help="Keep every indexed training language")
    parser.add_argument("--fixed-validation", type=Path, help="Reuse an existing binary validation stream")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--part-staging", type=Path, help="Temporary directory for parallel packed shards")
    args=parser.parse_args()
    if args.workers < 1 or (args.workers > 1 and not args.part_staging):
        parser.error("parallel packing requires a temporary directory and at least one worker")
    if args.output.exists():
        parser.error("output already exists")
    index=json.loads((args.index/"manifest.json").read_text())
    checksum=hashlib.sha256((args.tokenizer/"tokenizer.json").read_bytes()).hexdigest()
    if checksum!=index["tokenizer_sha256"]:
        raise ValueError("Index and tokenizer differ")
    if not all(Path(shard["arrow_file"]).is_file() for shard in index["source_shards"]):
        raise ValueError("Index references missing cache shards")
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    controls = tokenizer.bos_token_id, tokenizer.eos_token_id
    overlap = load_overlap(args.overlap_library)
    train=index["splits"]["train"]
    val=index["splits"]["validation"]
    if args.all_indexed:
        train_thresholds = {shard["source"]["language"]: 1 << 32 for shard in index["source_shards"]}
        selection = "all languages from the exact-dedup training index"
    else:
        train_thresholds={"zh":1<<32,"en":int((1<<32)*train["zh_body_tokens"]/3/train["en_body_tokens"])}
        selection = "all Chinese and deterministic English sample targeting 75:25 body tokens"
    val_thresholds={k:int((1<<32)*n/val[f"{k}_body_tokens"])
                    for k,n in (("zh",750_000),("en",250_000))}
    shards=index["source_shards"]
    with TemporaryDirectory(prefix=".packed-bilingual-",dir=args.output.parent) as tmp:
        stage=Path(tmp)/"output"
        stage.mkdir()
        if args.fixed_validation:
            copytree(args.fixed_validation, stage / "validation")
            valid = register_validation(stage / "validation", checksum, overlap)
        else:
            validation=select(args.index/"validation.parquet",shards,val_thresholds)
            valid=write_stream(stage/"validation", documents(validation,shards),controls,checksum,overlap,True)
        print("VALIDATION",valid,flush=True)
        training=select(args.index/"train.parquet",shards,train_thresholds)
        selected = sum(map(len, training.values()))
        if args.all_indexed and selected != train["documents"]:
            raise ValueError("Full selection does not match the exact-dedup index")
        print("SELECTED",selected,"training documents before overlap check",flush=True)
        if args.workers > 1:
            tr = write_parallel(stage / "train", training, shards, controls, checksum, args, train)
        else:
            tr=write_stream(stage/"train",documents(training,shards),controls,checksum,overlap,False)
        assert tr["positions"]>valid["positions"]>=2048
        if not args.all_indexed:
            mix=tr["zh_body_tokens"]/(tr["zh_body_tokens"]+tr["en_body_tokens"])
            assert 0.74<=mix<=0.76,mix
        (stage/"manifest.json").write_text(json.dumps(dict(
            source_index=str(args.index.resolve()),tokenizer_sha256=checksum,
            selection=selection,
            overlap_review="training vs sampled validation: 24 low-hash anchors, 5-token shingles, Jaccard >= 0.9",
            train=tr,validation=valid,
        ),indent=2)+"\n")
        stage.rename(args.output)
    print("READY",args.output,tr,flush=True)


if __name__=="__main__":
    main()
