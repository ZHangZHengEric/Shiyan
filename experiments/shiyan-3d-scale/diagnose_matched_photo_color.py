"""Compare baked color with paired photo color using known render cameras and lighting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import trimesh

from diagnose_photo_color import photo_samples
from evaluate import baked_surface_samples
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import render_views, write_json


def measure(arguments):
    index, digest, source, directory, settings, orders = arguments
    asset = Asset(source)
    points, faces = trimesh.sample.sample_surface(asset.mesh, 4096, seed=28104 + index)
    barycentric = trimesh.triangles.points_to_barycentric(
        asset.mesh.triangles[faces], points
    )
    material = asset.materials_at(faces, barycentric)
    normals = asset.mesh.face_normals[faces]
    truth = linear_to_srgb(material[:, :3])
    label = f"{source.stem}-{digest[:8]}"
    images, _, dimensions, cameras, lights = render_views(
        asset,
        np.random.default_rng([38624, int(digest[:8], 16)]),
        *settings,
        include_lights=True,
    )
    observations = [
        photo_samples(
            asset,
            points,
            normals,
            images[i],
            dimensions[i],
            cameras[i],
            lights[i],
            material,
        )
        for i in orders[8]
    ]
    result = {"asset": label}
    for count, variant in ((1, "equal-base-color-blend"), (8, "calibration-eight")):
        if orders[count] != orders[8][:count]:
            raise ValueError("evaluation photos must share view prefixes")
        path = directory / f"views-{count}" / variant / f"{label}.glb"
        (baked,), distances, _ = baked_surface_samples(
            [path], points.astype(np.float32)
        )
        baked = linear_to_srgb(baked)
        matched = distances <= 0.025
        coverage = np.zeros(len(points))
        raw = np.zeros_like(truth)
        delit = np.zeros_like(truth)
        for observed, _, restored, weight in observations[:count]:
            coverage += weight
            raw += observed * weight[:, None]
            delit += restored * weight[:, None]
        visible = matched & (coverage > 0)
        if not matched.any():
            raise ValueError(f"no matching baked surface for {label}")

        def metric(rgb, support):
            return (
                float(255 * np.abs(rgb[support] - truth[support]).mean())
                if support.any()
                else None
            )

        recovered = baked.copy()
        recovered[visible] = delit[visible] / coverage[visible, None]
        projected = baked.copy()
        projected[visible] = raw[visible] / coverage[visible, None]
        result[str(count)] = {
            "matched_fraction": float(matched.mean()),
            "matched_opaque_visible_fraction": float(visible.mean()),
            "baked_mae_on_matches": metric(baked, matched),
            "baked_mae_on_visible_matches": metric(baked, visible),
            "photo_mae_on_visible_matches": metric(projected, visible),
            "delit_mae_on_visible_matches": metric(recovered, visible),
            "delit_with_baked_fallback_mae_on_matches": metric(recovered, matched),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bakes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest_file = args.dataset / "manifest.json"
    digest = sha256(manifest_file.read_bytes()).hexdigest()
    manifest = json.loads(manifest_file.read_text())
    preparation = json.loads((args.dataset / "preparation.json").read_text())
    sources = {row["digest"]: Path(row["path"]) for row in preparation["sources"]}
    reports = {
        i: json.loads((args.bakes / f"views-{i}" / "metrics.json").read_text())
        for i in (1, 8)
    }
    entries = [
        (i, row["digest"])
        for i, row in enumerate(manifest["assets"])
        if row["split"] == "val"
    ]
    for count, report in reports.items():
        assert report["manifest_sha256"] == digest and report["split"] == "val"
        assert report["views"] == count and report["view_source"] == "held-out"
        assert report["assets"] == report["scored"] == len(entries) == 50
    settings = (
        manifest["image_size"],
        reports[8]["render_views"],
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    orders = {count: report["render_order"] for count, report in reports.items()}
    jobs = [(i, key, sources[key], args.bakes, settings, orders) for i, key in entries]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = []
        for result in pool.map(measure, jobs):
            rows.append(result)
            if len(rows) % 5 == 0:
                print(json.dumps({"scored": len(rows), "total": len(jobs)}), flush=True)
    summary = {}
    for count, variant in ((1, "equal-base-color-blend"), (8, "calibration-eight")):
        key = str(count)
        pairs = [row[key] for row in rows]
        common = [
            row for row in pairs if row["baked_mae_on_visible_matches"] is not None
        ]
        summary[key] = {
            metric: mean(
                r[metric]
                for r in (common if metric.endswith("on_visible_matches") else pairs)
            )
            for metric in pairs[0]
        }
        summary[key]["assets_with_visible_matches"] = len(common)
        expected = reports[count]["summary"][variant]["baked_srgb_mae_255_on_matches"]
        if abs(summary[key]["baked_mae_on_matches"] - expected) > 2e-4:
            raise ValueError(
                f"baseline baked color does not reproduce for {count} views"
            )
    write_json(
        args.output,
        {
            "manifest_sha256": digest,
            "assets": len(rows),
            "oracle_inputs": [
                "reference surface and materials",
                "render cameras and lights",
            ],
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
