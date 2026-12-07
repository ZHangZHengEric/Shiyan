"""Compare exported OBJ vertex color with the original GLB base color."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import trimesh

from shiyan.three_d.assets import Asset, linear_to_srgb, srgb_to_linear


def surface_rgb(reference, prediction, count, seed):
    points, faces = trimesh.sample.sample_surface(reference.mesh, count, seed=seed)
    barycentric = trimesh.triangles.points_to_barycentric(
        reference.mesh.triangles[faces], points
    )
    expected = reference.materials_at(faces, barycentric)[:, :3]
    vertex_colors = srgb_to_linear(
        prediction.visual.vertex_colors[:, :3].astype(np.float32) / 255
    )
    actual = np.empty_like(expected)
    offsets = []
    for start in range(0, len(points), 256):
        end = min(start + 256, len(points))
        projected, distance, hit_faces = prediction.nearest.on_surface(
            points[start:end]
        )
        weights = trimesh.triangles.points_to_barycentric(
            prediction.triangles[hit_faces], projected
        )
        actual[start:end] = np.einsum(
            "ni,nij->nj", weights, vertex_colors[prediction.faces[hit_faces]]
        )
        offsets.append(distance)
    return expected, actual, np.concatenate(offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--objs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=8192)
    args = parser.parse_args()
    manifest = json.loads((args.views / "manifest.json").read_text())
    rows = []
    for index, record in enumerate(manifest):
        source = Asset(Path(record["source"]))
        prediction = trimesh.load_mesh(
            args.objs / f"{record['name']}.obj", process=False
        )
        if prediction.visual.kind != "vertex":
            raise ValueError(f"missing OBJ vertex colors: {record['name']}")
        expected, actual, offsets = surface_rgb(
            source, prediction, args.points, 8273 + index
        )
        error = np.abs(
            linear_to_srgb(expected.clip(0, 1)) - linear_to_srgb(actual.clip(0, 1))
        )
        rows.append(
            {
                "asset": record["name"],
                "surface_samples": args.points,
                "linear_rgb_mae": float(np.abs(expected - actual).mean()),
                "srgb_mae_255": float(255 * error.mean()),
                "srgb_surface_point_p95_255": float(
                    255 * np.quantile(error.mean(axis=1), 0.95)
                ),
                "mean_surface_offset": float(offsets.mean()),
            }
        )
    report = {
        "protocol": "Area-weighted samples on reference GLB. Interpolate exported OBJ vertex RGB at closest triangle after sRGB decoding.",
        "objs": args.objs.name,
        "assets": rows,
        "mean_linear_rgb_mae": mean(row["linear_rgb_mae"] for row in rows),
        "mean_srgb_mae_255": mean(row["srgb_mae_255"] for row in rows),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
