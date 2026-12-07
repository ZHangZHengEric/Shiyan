"""Measure true surface distances at existing training-only mesh replay probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from mesh_error_replay import MeshErrorReplay
from shiyan.three_d.assets import Asset


def label_distances(job):
    source, points, sizes = job
    valid = np.arange(points.shape[2]) < sizes[..., None]
    query = points[valid]
    reference = Asset(source)
    expected = np.broadcast_to(np.arange(2)[None, :, None] == 0, valid.shape)[valid]
    unsigned = np.concatenate(
        [
            reference.solid.nearest.on_surface(query[i : i + 128])[1]
            for i in range(0, len(query), 128)
        ]
    )
    if not np.isfinite(unsigned).all() or not np.all(
        (reference.contains(query) == expected) | (unsigned < 1e-6)
    ):
        raise ValueError(f"replay signs disagree with the training mesh {source.stem}")
    distances = np.zeros(valid.shape, dtype=np.float32)
    distances[valid] = unsigned
    histogram = [
        {
            "points": int(side.sum()),
            "within_005": int((side & (unsigned <= 0.005)).sum()),
            "within_020": int((side & (unsigned <= 0.020)).sum()),
        }
        for side in (expected, ~expected)
    ]
    return distances, histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output path and a positive worker count")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = [(r, None) for r in manifest["assets"] if r["split"] == "train"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    MeshErrorReplay(args.replay, manifest_path, args.checkpoint, records, "cpu")
    with np.load(args.replay, allow_pickle=False) as archive:
        payload = dict(archive)
    points, sizes = payload["points"], payload["sizes"]
    digests = payload["digests"].tolist()
    selected = np.flatnonzero(sizes.any(axis=(1, 2)))
    distances = np.zeros(points.shape[:-1], dtype=np.float32)
    jobs = [(sources[digests[i]], points[i], sizes[i]) for i in selected]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (values, (inside, outside)) in zip(
            selected, pool.map(label_distances, jobs), strict=True
        ):
            distances[i] = values
            print(
                json.dumps(
                    {
                        "asset": sources[digests[i]].stem,
                        "points": inside["points"] + outside["points"],
                        "within_005": inside["within_005"] + outside["within_005"],
                        "missed": inside,
                        "excess": outside,
                    }
                ),
                flush=True,
            )
    payload["distances"] = distances
    temp = args.output.with_suffix(".tmp")
    with temp.open("xb") as output:
        np.savez_compressed(output, **payload)
    temp.replace(args.output)


if __name__ == "__main__":
    main()
