"""Pair each thinking session with its direct-answer variant in the same split."""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import orjson
import pyarrow as pa
from transformers import AutoTokenizer

from scripts.corpus import cache_agent_sft
from scripts.corpus.check_agent_previews import expected_target
from shiyan.data import build_dataset
from shiyan.sft_cache import cache_identity


def direct_variant(row):
    messages = []
    thinking = False
    for message in row["messages"]:
        if message["role"] == "assistant":
            effort = message.get("reasoning_effort")
            if effort is None and message.get("trainable", True):
                effort = row.get("reasoning_effort")
            thinking |= bool(
                (message.get("reasoning_content") or "").strip()
                or effort in ("low", "medium", "high")
            )
            message = dict(message, reasoning_effort="off")
            message.pop("reasoning_content", None)
        messages.append(message)
    if thinking:
        provenance = dict(row["provenance"], variant="derived_direct")
        if "thinking" in provenance:
            provenance["thinking"] = False
        return dict(
            row, messages=messages, reasoning_effort="off", provenance=provenance
        )
    return None


def profile(row, thinking):
    pure = not row["tools"] and not any(
        m.get("tool_calls") or m["role"] == "tool" for m in row["messages"]
    )
    multi = sum(m["role"] == "user" for m in row["messages"]) >= 2
    return {
        "rows": 1,
        "thinking": int(thinking),
        "pure_chat": int(pure),
        "pure_chat_direct": int(pure and not thinking),
        "pure_chat_multi_user": int(pure and multi),
        "pure_chat_multi_user_direct": int(pure and multi and not thinking),
    }


def link_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.hardlink_to(src)


def make_json(job):
    ready, cache, root, record, shard = job
    rel = Path(record["path"])
    orig = ready / rel
    arrow = cache / rel.with_suffix(".arrow")
    if (
        record["sha256"] != shard["source_sha256"]
        or arrow.stat().st_size != shard["bytes"]
    ):
        raise ValueError(f"Cache/source mismatch at {rel}")
    link_file(orig, root / "ready" / rel)
    link_file(arrow, root / "tokens" / rel.with_suffix(".arrow"))
    derived = rel.with_name(rel.stem + "-direct.jsonl")
    stats, short = Counter(), Counter()
    src_hash, dst_hash = hashlib.sha256(), hashlib.sha256()
    dest = root / "ready" / derived
    with (
        pa.memory_map(str(arrow)) as mapped,
        orig.open("rb") as src,
        dest.open("xb") as out,
    ):
        for batch in pa.ipc.open_stream(mapped):
            for length in np.diff(batch.column("input_ids").offsets.to_numpy()):
                line = next(src)
                src_hash.update(line)
                row = orjson.loads(line)
                direct = direct_variant(row)
                counts = profile(row, direct is not None)
                stats.update(counts)
                if length <= 2048:
                    short.update(counts)
                if direct is not None:
                    encoded = orjson.dumps(direct) + b"\n"
                    out.write(encoded)
                    dst_hash.update(encoded)
        if (
            src.read(1)
            or stats["rows"] != shard["rows"]
            or src_hash.hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Source row or hash mismatch at {rel}")
    extra = None
    if stats["thinking"]:
        extra = dict(
            path=str(derived),
            sha256=dst_hash.hexdigest(),
            counts={"rows": stats["thinking"]},
        )
    else:
        dest.unlink()
    return dict(record=record, shard=shard, extra=extra, all=stats, short=short)


def check_direct(job):
    root, record = job
    _, shard = cache_agent_sft.encode((root / "ready", root / "tokens", record))
    rel = Path(record["path"])
    tok = cache_agent_sft.tok
    end = tok.convert_tokens_to_ids("<|im_end|>")
    think_end = tok.convert_tokens_to_ids("<|think_end|>")
    n = 0
    src = root / "ready" / rel
    with (
        src.open("rb") as stream,
        pa.memory_map(str(root / "tokens" / rel.with_suffix(".arrow"))) as mapped,
    ):
        for b in pa.ipc.open_stream(mapped):
            col = b.column("labels")
            labels = col.values.to_numpy()
            if np.any(labels == think_end):
                raise ValueError(f"Supervised thinking delimiter in {rel}")
            counts = np.add.reduceat(
                (labels == end).astype(np.int16),
                col.offsets.to_numpy()[:-1],
                dtype=np.int64,
            )
            for j, count in enumerate(counts):
                row = orjson.loads(next(stream))
                assistants = [m for m in row["messages"] if m["role"] == "assistant"]
                if any(
                    "reasoning_content" in m or m["reasoning_effort"] != "off"
                    for m in assistants
                ):
                    raise ValueError(f"Unexpected thinking history in {rel}:{n}")
                if count != sum(m.get("trainable", True) for m in assistants):
                    raise ValueError(f"Wrong supervised turn count in {rel}:{n}")
                if n in (0, shard["rows"] // 2, shard["rows"] - 1):
                    actual = tok.decode(
                        [v for v in col[j].as_py() if v != -100],
                        clean_up_tokenization_spaces=False,
                    )
                    if actual != expected_target(row, "off", tok):
                        raise ValueError(
                            f"Wrong direct answer or tool target in {rel}:{n}"
                        )
                n += 1
        if n != shard["rows"] or stream.read(1):
            raise ValueError(f"Incomplete direct cache for {rel}")
    return shard


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def cache_manifest(shards, identity):
    totals = {
        k: sum(s[k] for s in shards)
        for k in ("rows", "positions", "supervised", "over_256k", "bytes")
    }
    groups = {}
    for shard in shards:
        lang = Path(shard["file"]).parts[0]
        groups.setdefault(lang, Counter()).update(shard["context_2048"])
    return dict(
        **totals,
        max_length=max(s["max_length"] for s in shards),
        context_2048=groups,
        identity=identity,
        shards=shards,
    )


def write_direct_view(root, tokenizer):
    """Expose only the newly derived rows without storing their Arrow data twice."""
    with TemporaryDirectory(dir=root, prefix=".direct-view-") as tmp:
        view = Path(tmp) / "tokens"
        for split in ("train", "validation"):
            source = root / "tokens" / split
            merged = json.loads((source / "sft-cache.json").read_bytes())
            shards = [
                s for s in merged["shards"] if s["file"].endswith("-direct.arrow")
            ]
            if not shards:
                continue
            for shard in shards:
                link_file(source / shard["file"], view / split / shard["file"])
            manifest = cache_manifest(shards, merged["identity"])
            write(view / split / "sft-cache.json", manifest)
            count = len(
                build_dataset(str(view / split), "sft", tokenizer, 2048, "agent")
            )
            if count != sum(v["rows"] for v in manifest["context_2048"].values()):
                raise ValueError(f"Direct-only cache count differs in {split}")
        if view.exists():
            view.rename(root / "derived-tokens")


def build(ready, cache, tokenizer, output, workers):
    if output.exists():
        raise FileExistsError(output)
    source_receipt = ready / "audit/receipt.json"
    records = json.loads(source_receipt.read_bytes())["files"]
    upstream = {
        s: json.loads((cache / s / "sft-cache.json").read_bytes())
        for s in ("train", "validation")
    }
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    identity = cache_identity(tok)
    if any(v["identity"] != identity for v in upstream.values()):
        raise ValueError("Tokenizer or template differs from the source cache")
    shards = {
        str(Path(s) / Path(m["file"]).with_suffix(".jsonl")): m
        for s, v in upstream.items()
        for m in v["shards"]
    }
    if set(shards) != {r["path"] for r in records} or len(shards) != len(records):
        raise ValueError("Ready/cache shard inventory differs")
    if any(path.endswith("-direct.jsonl") for path in shards):
        raise ValueError(
            "Use the original SFT pool as input; this source already contains direct variants"
        )
    with TemporaryDirectory(dir=output.parent, prefix="." + output.name + "-") as tmp:
        root = Path(tmp) / "release"
        with ProcessPoolExecutor(workers) as pool:
            sessions = list(
                pool.map(
                    make_json,
                    [(ready, cache, root, r, shards[r["path"]]) for r in records],
                )
            )
        census = {}
        for session in sessions:
            split, lang = Path(session["record"]["path"]).parts[:2]
            groups = census.setdefault(split, {}).setdefault(
                lang, {"all": Counter(), "short": Counter()}
            )
            for k in groups:
                groups[k].update(session[k])
        write(root / "census.json", census)
        print("Completed source census", flush=True)
        extras = [s["extra"] for s in sessions if s["extra"]]
        with ProcessPoolExecutor(
            workers, initializer=cache_agent_sft.initialize, initargs=(str(tokenizer),)
        ) as pool:
            extra_cache = list(pool.map(check_direct, [(root, r) for r in extras]))
        write(
            root / "ready/audit/receipt.json",
            {
                "files": records + extras,
                "base_receipt_sha256": cache_agent_sft.checksum(source_receipt),
            },
        )
        results = {}
        for split, original in upstream.items():
            new = [
                v
                for r, v in zip(extras, extra_cache, strict=True)
                if Path(r["path"]).parts[0] == split
            ]
            joined = original["shards"] + new
            manifest = cache_manifest(joined, identity)
            counts = {
                k: manifest[k]
                for k in ("rows", "positions", "supervised", "over_256k", "bytes")
            }
            groups = manifest["context_2048"]
            write(root / "tokens" / split / "sft-cache.json", manifest)
            expected = sum(g["all"]["thinking"] for g in census[split].values())
            if counts["rows"] != original["rows"] + expected:
                raise ValueError(f"Missing or duplicate derived sessions in {split}")
            loaded = {}
            for window, expected_rows in (
                (2048, sum(v["rows"] for v in groups.values())),
                (262144, counts["rows"] - counts["over_256k"]),
            ):
                actual = len(
                    build_dataset(
                        str(root / "tokens" / split), "sft", tok, window, "agent"
                    )
                )
                if actual != expected_rows:
                    raise ValueError(f"Loader count differs at {window}")
                loaded[str(window)] = actual
            results[split] = dict(
                original=original["rows"],
                derived=expected,
                **counts,
                context_2048=groups,
                loader=loaded,
            )
        write(
            root / "report.json",
            dict(
                base_ready=str(ready),
                base_cache=str(cache),
                output=str(output),
                original=census,
                augmented=results,
            ),
        )
        write_direct_view(root, tok)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ready", "cache", "tokenizer", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    build(args.ready, args.cache, args.tokenizer, args.output, args.workers)
