import argparse
import json
import random
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urlunsplit

from pyarrow import parquet


SOURCES = {
    "zh": {
        "repo": "epfml/FineWeb2-HQ",
        "revision": "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
        "path": "cmn_Hani/000_00000.parquet",
        "file": "fineweb2-hq-cmn-00000.parquet",
        "share": 75,
    },
    "en": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "path": "sample/100BT/000_00000.parquet",
        "file": "fineweb-edu-en-00000.parquet",
        "share": 25,
    },
}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
LATIN = re.compile(r"[a-zA-Z]")


def source_rows(path):
    with parquet.ParquetFile(path) as file:
        row_groups = list(range(file.num_row_groups))
        random.Random(44).shuffle(row_groups)
        for batch in file.iter_batches(batch_size=256, row_groups=row_groups, columns=["id", "url", "text"]):
            yield from batch.to_pylist()


def clean(row, language):
    text = row["text"]
    if not text or not 96 <= len(text.strip()) <= 128_000 or CONTROL.search(text):
        return None
    han_count = len(HAN.findall(text))
    latin_count = len(LATIN.findall(text))
    if language == "zh" and (han_count < 30 or han_count * 3 < latin_count):
        return None
    if language == "en" and (latin_count < 60 or han_count * 5 > latin_count):
        return None
    try:
        url = urlsplit(row["url"] or "")
        host = url.hostname
    except ValueError:
        return None
    if not host or url.scheme not in ("http", "https"):
        return None
    safe_url = urlunsplit((url.scheme, host, url.path, "", ""))
    text = EMAIL.sub("[email]", text)
    digest = sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
    return {"text": text, "id": row["id"], "url": safe_url, "language": language, "sha256": digest}, host


def prepare_source(raw_file, language, file_handles, targets, measure, seen):
    stats = Counter()
    sizes = Counter()
    domains = Counter()
    for source_row in source_rows(raw_file):
        stats["scanned"] += 1
        prepared = clean(source_row, language)
        if prepared is None:
            stats["filtered"] += 1
            continue
        row, host = prepared
        digest = row["sha256"]
        split = "validation" if int(digest[:8], 16) % 100 < 2 else "train"
        if sizes[split] >= targets[split]:
            continue
        if digest in seen:
            stats["duplicates"] += 1
            continue
        count = measure(row["text"])
        if domains[split, host] + count > targets[split] * 3 // 100:
            stats["domain_limit"] += 1
            continue
        file_handles[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        seen.add(digest)
        domains[split, host] += count
        sizes[split] += count
        stats[f"{split}_documents"] += 1
        if all(sizes[name] >= target for name, target in targets.items()):
            break
    if any(sizes[name] < target for name, target in targets.items()):
        raise ValueError(f"{language}: shard exhausted before reaching {targets}; got {dict(sizes)}")
    return {**stats, "size_by_split": dict(sizes), "budget_by_split": targets}


def main():
    parser = argparse.ArgumentParser(description="Prepare a bilingual Shiyan pretraining pilot from fixed shards.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--train-tokens", type=int, help="Training body token target (default: 30,000,000).")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists")
    if args.train_tokens is not None and (not args.tokenizer or args.train_tokens <= 0):
        parser.error("--train-tokens must be positive and requires --tokenizer")
    if args.tokenizer:
        from transformers import AutoTokenizer

        from shiyan.tokenizer import encode_text

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

        def measure(text):
            return len(encode_text(tokenizer, text))

        budget = args.train_tokens if args.train_tokens is not None else 30_000_000
        unit = "shiyan_tokens"
    else:
        def measure(text):
            return len(text.encode("utf-8"))

        budget = 8 * 1024**2
        unit = "utf8_text_bytes"

    targets = {}
    for language, source in SOURCES.items():
        train_target = budget * source["share"] // 100
        validation_target = train_target // 50
        if validation_target * 3 // 100 < 1:
            parser.error("the token budget is too small for the validation split and 3% hostname limit")
        targets[language] = {"train": train_target, "validation": validation_target}

    manifest = {"unit": unit, "tokenizer": str(args.tokenizer) if args.tokenizer else None, "sources": {}}
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent, prefix=".pretrain-") as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        seen = set()
        with (staging / "train.jsonl").open("w", encoding="utf-8") as train, (
            staging / "validation.jsonl"
        ).open("w", encoding="utf-8") as validation:
            file_handles = {"train": train, "validation": validation}
            for language, source in SOURCES.items():
                raw_file = args.raw_dir / source["file"]
                stats = prepare_source(
                    raw_file, language, file_handles, targets[language], measure, seen,
                )
                manifest["sources"][language] = {
                    **source, "license": "ODC-By-1.0", "parquet_bytes": raw_file.stat().st_size, **stats,
                }
                print(language, stats, flush=True)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output_dir)


if __name__ == "__main__":
    main()
