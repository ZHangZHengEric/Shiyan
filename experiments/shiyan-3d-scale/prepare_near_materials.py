"""Sample material from the closest source face at near-surface query points."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import trimesh

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def targets(job):
    root, row, source, count = job
    with np.load(root / row["file"], allow_pickle=False) as prepared:
        points = prepared["points"]
        distance = np.abs(prepared["sdf"])
    candidates = points[distance <= 0.025]
    if not len(candidates):
        raise ValueError(f"{source} has no near-surface training points")
    rng = np.random.default_rng([901, int(row["digest"][:8], 16)])
    selected = rng.choice(len(candidates), count, replace=len(candidates) < count)
    queries = candidates[selected]
    asset = Asset(source)
    values = []
    for points in np.array_split(queries, (count + 127) // 128):
        closest, _, faces = asset.mesh.nearest.on_surface(points)
        weights = trimesh.triangles.points_to_barycentric(
            asset.mesh.triangles[faces], closest
        )
        values.append(asset.materials_at(faces, weights))
    return queries, np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=1536)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.points, args.workers) < 1 or args.output.exists():
        parser.error("use a new output with positive point and worker counts")
    manifest_path = args.dataset / "manifest.json"
    assets = json.loads(manifest_path.read_text())["assets"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs = [(args.dataset, row, sources[row["digest"]], args.points) for row in assets]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = []
        for index, result in enumerate(pool.map(targets, jobs), start=1):
            outputs.append(result)
            if index % 50 == 0 or index == len(jobs):
                print(json.dumps({"prepared": index, "total": len(jobs)}), flush=True)
    points, materials = zip(*outputs, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            manifest_sha256=file_digest(manifest_path),
            digests=np.array([row["digest"] for row in assets]),
            points=np.stack(points),
            materials=np.stack(materials),
        )


if __name__ == "__main__":
    main()
