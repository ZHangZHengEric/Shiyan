"""Build a bilingual, reusable training stream from the audited exact-dedup index."""

import argparse
import ctypes
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path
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


def write_stream(path, docs, tokenizer, checksum, overlap, validation):
    counts = Counter()
    path.mkdir()
    bos = struct.pack("<H", tokenizer.bos_token_id)
    eos = struct.pack("<H", tokenizer.eos_token_id)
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("index","tokenizer","output","overlap-library"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    index=json.loads((args.index/"manifest.json").read_text())
    checksum=hashlib.sha256((args.tokenizer/"tokenizer.json").read_bytes()).hexdigest()
    if checksum!=index["tokenizer_sha256"]:
        raise ValueError("Index and tokenizer differ")
    if not all(Path(shard["arrow_file"]).is_file() for shard in index["source_shards"]):
        raise ValueError("Index references missing cache shards")
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    overlap=ctypes.CDLL(str(args.overlap_library.resolve()))
    overlap.add_validation.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    overlap.add_validation.restype=None
    overlap.overlaps_validation.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    overlap.overlaps_validation.restype=ctypes.c_bool
    train=index["splits"]["train"]
    val=index["splits"]["validation"]
    train_thresholds={"zh":1<<32,"en":int((1<<32)*train["zh_body_tokens"]/3/train["en_body_tokens"])}
    val_thresholds={k:int((1<<32)*n/val[f"{k}_body_tokens"])
                    for k,n in (("zh",750_000),("en",250_000))}
    shards=index["source_shards"]
    with TemporaryDirectory(prefix=".packed-bilingual-",dir=args.output.parent) as tmp:
        stage=Path(tmp)/"output"
        stage.mkdir()
        validation=select(args.index/"validation.parquet",shards,val_thresholds)
        valid=write_stream(stage/"validation", documents(validation,shards),tokenizer,checksum,overlap,True)
        print("VALIDATION",valid,flush=True)
        training=select(args.index/"train.parquet",shards,train_thresholds)
        print("SELECTED",sum(map(len,training.values())),"training documents before overlap check",flush=True)
        tr=write_stream(stage/"train",documents(training,shards),tokenizer,checksum,overlap,False)
        assert tr["positions"]>valid["positions"]>=2048
        mix=tr["zh_body_tokens"]/(tr["zh_body_tokens"]+tr["en_body_tokens"])
        assert 0.74<=mix<=0.76,mix
        (stage/"manifest.json").write_text(json.dumps(dict(
            source_index=str(args.index.resolve()),tokenizer_sha256=checksum,
            selection="all Chinese and deterministic English sample targeting 75:25 body tokens",
            overlap_review="training vs sampled validation: 24 low-hash anchors, 5-token shingles, Jaccard >= 0.9",
            train=tr,validation=valid,
        ),indent=2)+"\n")
        stage.rename(args.output)
    print("READY",args.output,tr,flush=True)


if __name__=="__main__":
    main()
