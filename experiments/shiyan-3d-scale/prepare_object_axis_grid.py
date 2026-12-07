"""Prepare geometry targets on per-object axes for a matched codec experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from shiyan.three_d.assets import Asset, CONTAINMENT_METHOD
from shiyan.three_d.data import file_digest


def object_grid(job):
    source, side = job
    asset = Asset(source)
    lo, hi = asset.solid.bounds.astype(np.float32)
    span = hi - lo
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError(f"invalid closed-object bounds: {source}")
    bounds = np.stack((lo - 0.05 * span, hi + 0.05 * span))
    center = bounds.mean(axis=0)
    half_span = (bounds[1] - bounds[0]) / 2
    axis = np.linspace(-1, 1, side, dtype=np.float32)
    x, y, z = [
        axis * scale + offset for scale, offset in zip(half_span, center, strict=True)
    ]
    occupied = np.zeros((side, side, side), dtype=bool)
    valid_y = np.flatnonzero((y >= lo[1]) & (y <= hi[1]))
    valid_z = np.flatnonzero((z >= lo[2]) & (z <= hi[2]))
    slab_size = max(1, 65536 // max(1, len(valid_y) * len(valid_z)))
    for start in range(0, side, slab_size):
        end = min(start + slab_size, side)
        valid_x = (
            np.flatnonzero((x[start:end] >= lo[0]) & (x[start:end] <= hi[0])) + start
        )
        if len(valid_x) and len(valid_y) and len(valid_z):
            indices = np.ix_(valid_x, valid_y, valid_z)
            xyz = np.stack(
                np.meshgrid(x[valid_x], y[valid_y], z[valid_z], indexing="ij"), axis=-1
            )
            occupied[indices] = asset.contains(xyz.reshape(-1, 3)).reshape(
                xyz.shape[:3]
            )
    if not occupied.any() or occupied.all():
        raise ValueError(f"canonical grid has no surface: {source}")
    return bounds, np.packbits(occupied.reshape(-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.side < 8 or args.workers < 1:
        parser.error(
            "use a new output, a lattice side of at least eight, and positive workers"
        )
    manifest = args.dataset / "manifest.json"
    entries = json.loads(manifest.read_text())["assets"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    digests = [row["digest"] for row in entries if row["split"] == "train"]
    if not digests or len(set(digests)) != len(digests):
        parser.error("expected a nonempty training split with unique assets")
    jobs = [(sources[digest], args.side) for digest in digests]
    bounds, occupancy = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for box, bits in workers.map(object_grid, jobs):
            bounds.append(box)
            occupancy.append(bits)
            if len(bounds) % 10 == 0 or len(bounds) == len(digests):
                print(
                    json.dumps({"prepared": len(bounds), "total": len(digests)}),
                    flush=True,
                )
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            coordinate_frame="object_axes",
            grid_size=args.side,
            manifest_sha256=file_digest(manifest),
            reference_containment=CONTAINMENT_METHOD,
            digests=np.asarray(digests),
            packed_occupied=np.stack(occupancy),
            world_bounds=np.stack(bounds),
        )


if __name__ == "__main__":
    main()
