"""Prepare independent RGB view pools for each seen training asset."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import fit_image


def render_pool(asset, count, size, rng):
    azimuths = (np.arange(count) + rng.random(count)) * 2 * np.pi / count
    rng.shuffle(azimuths)
    ratios = ((1, 1), (4, 3), (3, 4), (16, 9), (9, 16))
    result = []
    for yaw in azimuths:
        ratio = ratios[rng.integers(len(ratios))]
        long_edge = rng.integers(size, size + 17)
        width, height = [round(long_edge * side / max(ratio)) for side in ratio]
        rgb = asset.render(
            width,
            yaw,
            rng.uniform(-0.12, 0.72),
            rng,
            distance=rng.uniform(2.45, 3.2),
            target=rng.uniform(-0.07, 0.07, 3),
            height=height,
        )
        result.append(np.asarray(fit_image(Image.fromarray(rgb), size)))
    return np.stack(result)


def prepare_asset(job):
    source, cache, digest, output, size, seed, counts = job
    target = output / f"{digest}.npz"
    asset = Asset(source)
    rngs = [
        np.random.default_rng([seed, int(digest[:8], 16), split]) for split in range(3)
    ]
    train, dev, test = [
        render_pool(asset, count, size, rng) for count, rng in zip(counts, rngs)
    ]
    with np.load(cache, allow_pickle=False) as prepared:
        cached = np.stack(
            [
                np.asarray(fit_image(Image.fromarray(rgb), size))
                for rgb in prepared["images"]
            ]
        )
    with target.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(
            handle, train=np.concatenate([cached, train]), dev=dev, test=test
        )
    target.with_suffix(".tmp").replace(target)
    return source.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--fresh-train", type=int, default=36)
    parser.add_argument("--dev", type=int, default=8)
    parser.add_argument("--test", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=71529)
    args = parser.parse_args()
    if args.dev < 4 or args.dev % 4 or args.test < 8 or args.test % 4:
        parser.error(
            "development and test pools need complete four-view groups, with at least eight test views"
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    assets = sorted(
        (row for row in manifest["assets"] if row["split"] == "train"),
        key=lambda row: sources[row["digest"]].stem,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            sources[row["digest"]],
            args.dataset / row["file"],
            row["digest"],
            args.output,
            args.size,
            args.seed,
            (args.fresh_train, args.dev, args.test),
        )
        for row in assets
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(prepare_asset, jobs):
            print(name, flush=True)
    report = [
        {
            "name": sources[row["digest"]].stem,
            "digest": row["digest"],
            "source": str(sources[row["digest"]]),
        }
        for row in assets
    ]
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
