"""Append elevated and low-angle views while preserving each asset's shape labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, render_views, write_json


def augment(job):
    dataset, output, row, source, settings, seed = job
    destination = output / row["file"]
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as cache:
            count = len(cache["view_cameras"])
        if count != settings["views"]:
            raise ValueError(f"{destination} has an unexpected view count")
        return
    with np.load(dataset / row["file"], allow_pickle=False) as cache:
        original = dict(cache)
    views = render_views(
        Asset(source),
        np.random.default_rng([seed, int(row["digest"][:8], 16)]),
        settings["image_size"],
        settings["extra_views"],
        settings["render_min_size"],
        settings["vary_camera"],
        settings["vary_aspect"],
        elevation_range=settings["extra_elevation_radians"],
    )
    for name, extra in zip(
        ("images", "view_sizes", "view_dimensions", "view_cameras"), views, strict=True
    ):
        original[name] = np.concatenate((original[name], extra))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **original)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def augment_dataset(
    dataset, output, extra_views, workers, *, seed=58943, preserve_fixed_views=False
):
    if min(extra_views, workers) < 1 or dataset.resolve() == output.resolve():
        raise ValueError("use a separate output and positive view and worker counts")
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    plan = json.loads((dataset / "preparation.json").read_text())
    settings = {
        "image_size": manifest["image_size"],
        "views": manifest["views"] + extra_views,
        "extra_views": extra_views,
        "render_min_size": manifest.get("render_min_size", manifest["image_size"]),
        "vary_camera": manifest.get("vary_camera", False),
        "vary_aspect": manifest.get("vary_aspect", False),
        "extra_elevation_radians": [-1.15, 1.15],
        "augmented_from_manifest_sha256": file_digest(manifest_path),
    }
    if preserve_fixed_views:
        settings["fixed_training_view_pool"] = manifest.get(
            "fixed_training_view_pool", manifest["views"]
        )
    plan.update(settings, augmentation_seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "preparation.json"
    if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("existing output has different view settings")
    write_json(plan_path, plan)
    sources = {row["digest"]: Path(row["path"]) for row in plan["sources"]}
    jobs = [
        (dataset, output, row, sources[row["digest"]], settings, seed)
        for row in manifest["assets"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(augment, jobs), start=1):
            if index % 25 == 0 or index == len(jobs):
                print(json.dumps({"augmented": index, "total": len(jobs)}), flush=True)
    write_json(output / "manifest.json", {**manifest, **settings})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-views", type=int, default=12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=58943)
    parser.add_argument("--preserve-fixed-views", action="store_true")
    args = parser.parse_args()
    augment_dataset(
        args.dataset,
        args.output,
        args.extra_views,
        args.workers,
        seed=args.seed,
        preserve_fixed_views=args.preserve_fixed_views,
    )


if __name__ == "__main__":
    main()
