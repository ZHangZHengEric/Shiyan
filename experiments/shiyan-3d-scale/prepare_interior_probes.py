"""Draw uniform occupied points from each training mesh for stratified sampling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset
from shiyan.three_d.data import file_digest


def sample_interior(job):
    source, digest, seed, count = job
    asset = Asset(source)
    lower, upper = np.clip(asset.solid.bounds, -1, 1)
    if not np.isfinite((lower, upper)).all() or (upper <= lower).any():
        raise ValueError(f"cannot sample the interior of {source}")
    rng = np.random.default_rng([seed, int(digest[:8], 16)])
    remaining = count
    points = []
    while remaining:
        xyz = rng.uniform(
            lower, upper, (min(65536, max(4096, 2 * remaining)), 3)
        ).astype(np.float32)
        accepted = xyz[asset.contains(xyz)][:remaining]
        if not len(accepted) and not points:
            # A source with no measurable interior cannot provide these labels.
            xyz = rng.uniform(lower, upper, (65536, 3)).astype(np.float32)
            accepted = xyz[asset.contains(xyz)][:remaining]
            if not len(accepted):
                raise ValueError(f"no occupied points found in {source}")
        points.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=32768)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.points, args.workers) < 1 or args.seed < 0 or args.output.exists():
        parser.error(
            "use positive point and worker counts, a nonnegative seed and a new output"
        )
    manifest = args.dataset / "manifest.json"
    rows = [
        row
        for row in json.loads(manifest.read_text())["assets"]
        if row["split"] == "train"
    ]
    if not rows:
        parser.error("the manifest needs training assets")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    keys = [row["digest"] for row in rows]
    jobs = ((sources[key], key, args.seed, args.points) for key in keys)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        samples = []
        for key, points in zip(keys, workers.map(sample_interior, jobs), strict=True):
            samples.append(points)
            print(f"{sources[key].stem} {len(points)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            points=np.stack(samples),
            digests=keys,
            manifest_sha256=file_digest(manifest),
            reference_containment=CONTAINMENT_METHOD,
            sampling="uniform-interior",
            probe_seed=args.seed,
        )


if __name__ == "__main__":
    main()
