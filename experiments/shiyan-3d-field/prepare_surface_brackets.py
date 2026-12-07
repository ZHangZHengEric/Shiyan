"""Sample exact surface points and close probes on both sides of the mesh."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import trimesh

from shiyan.three_d.assets import Asset


def brackets(job):
    source, digest, count, min_offset, max_offset = job
    asset = Asset(source)
    mesh = asset.solid
    rng = np.random.default_rng([726, int(digest[:8], 16)])
    centers, faces = trimesh.sample.sample_surface(mesh, count, seed=rng)
    scale = np.exp(rng.uniform(np.log(min_offset), np.log(max_offset), count))
    offset = mesh.face_normals[faces] * scale[:, None]
    sides = np.stack((centers - offset, centers + offset), axis=1)
    points = sides.reshape(-1, 3)
    inside = asset.contains(points)
    unsigned = np.concatenate(
        [
            trimesh.proximity.closest_point(mesh, points[start : start + 256])[1]
            for start in range(0, len(points), 256)
        ]
    )
    signed = np.where(inside, -unsigned, unsigned).reshape(count, 2)
    if not np.isfinite(signed).all():
        raise ValueError(f"nonfinite signed distance for {source}")
    triples = np.concatenate((centers[:, None], sides), axis=1)
    labels = np.column_stack((np.zeros(count), signed))
    return triples.astype(np.float32), labels.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=1536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-offset", type=float, default=0.0015)
    parser.add_argument("--max-offset", type=float, default=0.025)
    args = parser.parse_args()
    if min(args.points, args.workers) < 1 or args.output.exists():
        parser.error("use a new output and positive point and worker counts")
    if not (0 < args.min_offset < args.max_offset and np.isfinite(args.max_offset)):
        parser.error("offsets must be finite, positive and increasing")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    jobs = [
        (
            sources[row["digest"]],
            row["digest"],
            args.points,
            args.min_offset,
            args.max_offset,
        )
        for row in rows
    ]
    points = np.empty((len(rows), args.points, 3, 3), dtype=np.float32)
    sdf = np.empty((len(rows), args.points, 3), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (triples, distance) in enumerate(pool.map(brackets, jobs)):
            points[index], sdf[index] = triples, distance
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(
                    json.dumps({"prepared": index + 1, "total": len(rows)}), flush=True
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            digests=np.array([row["digest"] for row in rows]),
            points=points,
            sdf=sdf,
        )


if __name__ == "__main__":
    main()
