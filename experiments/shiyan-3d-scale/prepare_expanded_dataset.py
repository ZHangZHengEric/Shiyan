"""Prepare only new meshes and retain the original rendered train/dev caches."""

import argparse
import json
import os
from pathlib import Path

from augment_view_elevations import augment_dataset
from shiyan.three_d.data import (
    atomic_write,
    file_digest,
    prepare_dataset,
    read_sources,
    write_json,
)


def attach_file(source, destination):
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if destination.resolve() != source:
            raise ValueError(f"{destination} points at a different prepared asset")
        return
    destination.symlink_to(os.path.relpath(source, destination.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1 or args.base.resolve() == args.output.resolve():
        parser.error("use a separate output and positive number of workers")
    base_path = args.base / "manifest.json"
    base = json.loads(base_path.read_text())
    base_plan = json.loads((args.base / "preparation.json").read_text())
    source = read_sources(args.source, 0, base_plan["seed"])
    by_digest = {row["digest"]: row for row in source}
    base_digests = {row["digest"] for row in base["assets"]}
    groups = {row["group"] for row in base["assets"]}
    for row in base["assets"]:
        existing = by_digest.get(row["digest"])
        if existing is None or any(
            existing[key] != row[key] for key in ("group", "split", "captions")
        ):
            raise ValueError(f"existing split or metadata changed for {row['digest']}")
    new = [row for row in source if row["digest"] not in base_digests]
    if not new or any(row["split"] != "train" or row["group"] in groups for row in new):
        raise ValueError("only disjoint training groups may be appended")
    if len({row["group"] for row in new}) != len(new):
        raise ValueError("added assets must have distinct geometry groups")
    args.output.mkdir(parents=True, exist_ok=True)
    stage = args.output / "additions"
    stage.mkdir(exist_ok=True)
    source_path = stage / "source.jsonl"
    payload = "".join(
        json.dumps(
            {
                "glb": row["path"],
                "group": row["group"],
                "split": "train",
                "captions": row["captions"],
            }
        )
        + "\n"
        for row in new
    ).encode()
    if source_path.is_file() and source_path.read_bytes() != payload:
        raise ValueError("existing expansion contains a different list of new assets")
    atomic_write(source_path, payload)
    extra = base.get("extra_views", 0)
    raw = stage / "base-views"
    count, rejected = prepare_dataset(
        source_path,
        raw,
        base["image_size"],
        base["views"] - extra,
        base["points"],
        0,
        base_plan["seed"],
        args.workers,
        False,
        render_min_size=base.get("render_min_size", base["image_size"]),
        vary_camera=base.get("vary_camera", False),
        vary_aspect=base.get("vary_aspect", False),
    )
    if count != len(new) or rejected:
        raise ValueError("failed to prepare all additional training assets")
    added = raw
    if extra:
        added = stage / "full-views"
        augment_dataset(raw, added, extra, args.workers)
    new_manifest = json.loads((added / "manifest.json").read_text())
    for folder, entries in (
        (args.base, base["assets"]),
        (added, new_manifest["assets"]),
    ):
        for row in entries:
            attach_file(folder / row["file"], args.output / row["file"])
    provenance = {
        "expanded_from_manifest_sha256": file_digest(base_path),
        "new_train_assets": len(new),
    }
    plan = {**base_plan, **provenance, "sources": source}
    write_json(args.output / "preparation.json", plan)
    write_json(
        args.output / "manifest.json",
        {**base, **provenance, "assets": [*base["assets"], *new_manifest["assets"]]},
    )
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
