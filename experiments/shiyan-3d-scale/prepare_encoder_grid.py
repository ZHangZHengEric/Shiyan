"""Keep exact signed distances near the surface in shape-encoder inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from prepare_grid_boundary_targets import signed_site_distances
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def encode_boundary(job):
    source, occupied, side = job
    lattice = occupied.reshape((side,) * 3)
    # Every corner of a mixed-sign cell needs its true distance for interpolation.
    mixed_neighbors = maximum_filter(lattice, size=3) & ~minimum_filter(lattice, size=3)
    sites = np.flatnonzero(mixed_neighbors)
    distance = signed_site_distances(Asset(source).solid, lattice, sites, side)
    limit = sqrt(3) * 2 / (side - 1)
    encoded = occupied.astype(np.float16)
    encoded[sites] = np.clip(0.5 - distance / (2 * limit), 0, 1)
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("use positive workers and a new output path")
    manifest_path = args.dataset / "manifest.json"
    digest = file_digest(manifest_path)
    rows = json.loads(manifest_path.read_text())["assets"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    with np.load(args.anchors, allow_pickle=False) as data:
        if data["manifest_sha256"].item() != digest:
            parser.error("the anchor archive must match this dataset")
        digests = data["digests"].tolist()
        labels = data["occupied"]
        points = data["points"]
    side = round(len(points) ** (1 / 3))
    axis = np.linspace(-1, 1, side)
    if (
        side < 2
        or points.shape != (side**3, 3)
        or labels.shape != (len(digests), side**3)
        or labels.dtype != bool
        or len(set(digests)) != len(digests)
        or set(digests) != {row["digest"] for row in rows}
    ):
        parser.error("expected one complete XYZ occupancy grid per dataset asset")
    coordinates = points.reshape(side, side, side, 3)
    if not all(
        np.allclose(coordinates[..., axis_index], axis.reshape(shape))
        for axis_index, shape in enumerate(((-1, 1, 1), (1, -1, 1), (1, 1, -1)))
    ):
        parser.error("expected regular XYZ anchor coordinates")
    encoded = np.empty(labels.shape, dtype=np.float16)
    jobs = (
        (sources[key], occupancy, side)
        for key, occupancy in zip(digests, labels, strict=True)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, values in enumerate(pool.map(encode_boundary, jobs)):
            encoded[index] = values
            if (index + 1) % 10 == 0 or index + 1 == len(encoded):
                print(
                    json.dumps({"encoded": index + 1, "total": len(encoded)}),
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            inputs=encoded,
            digests=np.array(digests),
            manifest_sha256=digest,
            grid_size=side,
        )


if __name__ == "__main__":
    main()
