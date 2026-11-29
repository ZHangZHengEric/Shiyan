"""Build a new SFT raw pool from the pinned, local source inventory on GFS."""

import argparse
import collections
import hashlib
import json
import time
from tempfile import TemporaryDirectory
from pathlib import Path

if __package__:
    from .sft_selection import classify, training_key
else:
    from sft_selection import classify, training_key


def build(base, pool, target_bytes=20_000_000_000):
    if pool.exists():
        raise FileExistsError(pool)
    if target_bytes < 1:
        raise ValueError("target_bytes must be positive")
    with TemporaryDirectory(prefix="." + pool.name + "-", dir=pool.parent) as tmp:
        stage = Path(tmp) / "pool"
        stage.mkdir()
        build_stage(base, stage, target_bytes)
        if pool.exists():
            raise FileExistsError(pool)
        stage.rename(pool)


def build_stage(base, stage, target_bytes):
    source_manifest = json.loads((base / "manifest.json").read_bytes())
    config = json.loads((base / "budget-20gb-selection.json").read_bytes())
    chinese_bytes = (target_bytes * 35 + 99) // 100
    cut = {"zh": chinese_bytes, "en": target_bytes - chinese_bytes}
    counters = {lang: collections.Counter() for lang in ("zh", "en", "und")}

    def remaining(lang):
        return (
            cut[lang]
            - counters[lang]["bytes"]
            - (counters["und"]["bytes"] if lang == "en" else 0)
        )

    buckets = {}
    shards = []
    sources = []
    seen = set()

    def publish_json(path, obj):
        p = path.with_suffix(".tmp")
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        p.replace(path)

    def close_bucket(lang):
        if lang not in buckets:
            return
        f, h, rec = buckets.pop(lang)
        f.close()
        rec["sha256"] = h.hexdigest()
        shards.append(rec)

    def write(lang, line):
        n = len(line)
        if lang not in buckets or buckets[lang][2]["bytes"] + n > 256_000_000:
            close_bucket(lang)
            name = "%s/shard-%04d.jsonl" % (
                lang,
                1 + sum(x["language"] == lang for x in shards),
            )
            p = stage / name
            p.parent.mkdir(exist_ok=True)
            buckets[lang] = (
                p.open("wb"),
                hashlib.sha256(),
                dict(path=name, language=lang, bytes=0, rows=0),
            )
        f, h, rec = buckets[lang]
        f.write(line)
        h.update(line)
        rec["bytes"] += n
        rec["rows"] += 1
        counters[lang].update(bytes=n, rows=1)

    def array(src):
        dec = json.JSONDecoder()
        with src.open("r", encoding="utf8") as fp:
            s = ""
            first = True
            ended = False
            while not ended:
                part = fp.read(1 << 20)
                s += part
                while True:
                    s = s.lstrip()
                    if first and s.startswith("["):
                        s = s[1:]
                        first = False
                        continue
                    if s.startswith(","):
                        s = s[1:]
                        continue
                    if s.startswith("]"):
                        assert not s[1:].strip() and not fp.read().strip()
                        ended = True
                        break
                    if not s:
                        break
                    try:
                        r, n = dec.raw_decode(s)
                    except ValueError:
                        if not part:
                            raise
                        break
                    s = s[n:]
                    yield (
                        r,
                        json.dumps(
                            r, ensure_ascii=False, separators=(",", ":")
                        ).encode()
                        + b"\n",
                    )
                if not part and not ended:
                    raise ValueError("Incomplete JSON array: " + str(src))

    def rows(src):
        if src.name.removesuffix(".partial").endswith(".json"):
            yield from array(src)
        else:
            with src.open("rb") as f:
                for line in f:
                    if line.strip():
                        yield (
                            json.loads(line),
                            line if line.endswith(b"\n") else line + b"\n",
                        )

    runs = {}
    for r in source_manifest:
        for f in r["files"]:
            k = r["repo"] + "/" + f["path"]
            runs[k] = (
                base / r["repo"] / r["revision"] / f["path"],
                f["digest"],
                r["revision"],
            )
    for item in config["gfs_existing"]:
        runs[item["key"]] = (
            Path(item["file"]),
            item["sha256"],
            item.get("revision", ""),
        )

    def add(k, langs):
        p, sha, rev = runs[k]
        if all(remaining(lang) <= 0 for lang in langs):
            sources.append(
                dict(
                    source=k,
                    revision=rev,
                    source_hash=sha,
                    accepted={},
                    skipped_source="byte_budget",
                    first_output_row_zero_based={
                        lang: counters[lang]["rows"] for lang in counters
                    },
                )
            )
            return
        if not p.is_file():
            partial = p.with_suffix(p.suffix + ".partial")
            if not partial.is_file():
                raise FileNotFoundError(f"Missing pinned source {k}: {p}")
            p = partial
        # Selection can stop before EOF. Verify the entire source before using a prefix,
        # including a completed .partial file left behind by the download process.
        with p.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != sha:
            raise ValueError(f"Incomplete or changed source: {p}")
        stat = collections.Counter()
        skipped = collections.Counter()
        st = time.monotonic()
        begin = {lang: counters[lang]["rows"] for lang in counters}
        for r, line in rows(p):
            lang, reason = classify(r)
            if reason:
                skipped[reason] += 1
                continue
            budget_lang = "en" if lang == "und" else lang
            if lang != "und" and lang not in langs:
                skipped["source_language_quota"] += 1
                continue
            if remaining(budget_lang) <= 0:
                skipped["byte_budget"] += 1
                continue
            key = training_key(r)
            if key in seen:
                skipped["duplicate_training_payload"] += 1
                continue
            seen.add(key)
            write(lang, line)
            stat[lang + "_rows"] += 1
            stat[lang + "_bytes"] += len(line)
            if all(remaining(lang) <= 0 for lang in langs):
                break
        sources.append(
            dict(
                source=k,
                revision=rev,
                source_hash=sha,
                accepted=dict(stat),
                skipped=dict(skipped),
                first_output_row_zero_based=begin,
            )
        )
        print(k, dict(stat), round(time.monotonic() - st, 1), flush=True)
        publish_json(
            stage / "progress.json", dict(counts=counters, sources=len(sources))
        )

    for item in config["primary"]:
        add(item, ("zh", "en"))
    for item in config["supplement"]:
        add(item["key"], item["use"])
    for lang in counters:
        close_bucket(lang)
    total_bytes = sum(c["bytes"] for c in counters.values())
    total_rows = sum(c["rows"] for c in counters.values())
    if total_bytes < target_bytes or any(remaining(lang) > 0 for lang in cut):
        raise ValueError(
            f"Pinned inputs did not fill the requested language budgets: {counters}"
        )
    if (
        3 * counters["zh"]["bytes"] < total_bytes
        or 3 * counters["zh"]["rows"] < total_rows
    ):
        raise ValueError(f"Chinese share below one third: {counters}")
    # Verify delivered shard digests and row boundaries independently.
    for s in shards:
        h = hashlib.sha256()
        n = b = 0
        with (stage / s["path"]).open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
                n += block.count(b"\n")
                b += len(block)
        assert (n, b, h.hexdigest()) == (s["rows"], s["bytes"], s["sha256"]), s
    receipt = dict(
        source_kind="original SFT records; JSONL lines preserved, JSON-array elements serialized as single JSONL records",
        byte_unit="decimal GB",
        language_method="User text first, then assistant text. Mixed-language answers are accepted. Other or uncertain rows stay in und and share the non-Chinese byte budget.",
        counts={k: dict(v) for k, v in counters.items()},
        sources=sources,
        shards=shards,
    )
    publish_json(stage / "manifest.json", receipt)
    (stage / "progress.json").unlink()
    print("DONE", receipt["counts"], flush=True)


if __name__ == "__main__":
    base = Path("/gfs/zhangzheng/shiyan/official-sft-20261128")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=base)
    parser.add_argument(
        "--output", type=Path, default=base.parent / "sft-raw-20gb-selection-20261129"
    )
    parser.add_argument("--target-bytes", type=int, default=20_000_000_000)
    args = parser.parse_args()
    build(args.source_dir, args.output, args.target_bytes)
