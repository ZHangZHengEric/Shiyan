"""Measure color transfer when the reference geometry and render cameras are known."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
import trimesh

from shiyan.three_d.assets import Asset, linear_to_srgb, srgb_to_linear
from shiyan.three_d.data import render_views


def pose(camera):
    yaw, elevation, radius, *target = camera
    origin = radius * np.array(
        [
            np.cos(yaw) * np.cos(elevation),
            np.sin(elevation),
            np.sin(yaw) * np.cos(elevation),
        ]
    )
    forward = np.asarray(target) - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return origin, forward, right, up


def lighting_terms(normals, direction, material, light):
    halfway = light - direction
    halfway /= np.linalg.norm(halfway, axis=1, keepdims=True).clip(1e-8)
    roughness, metallic = material[:, 3:5].T
    diffuse = 0.35 + np.clip(normals @ light, 0, 1) * (0.75 - 0.35 * metallic)
    gloss = np.clip(np.einsum("ij,ij->i", normals, halfway), 0, 1) ** (
        2 + 62 * (1 - roughness)
    )
    return diffuse[:, None], (gloss * (0.05 + 0.30 * metallic))[:, None]


def view_light(camera, offsets):
    _, forward, right, up = pose(camera)
    light = -forward + offsets[0] * right + offsets[1] * up
    return light / np.linalg.norm(light)


def estimate_reference_lighting(
    camera, points, normals, material, observed, weight, fit
):
    origin, forward, right, up = pose(camera)
    offset = points - origin
    direction = offset / (offset @ forward)[:, None]
    active = fit & (weight > 0.1)
    if active.sum() < 32:
        return None
    rgb = srgb_to_linear(observed[active])
    light_normals, light_direction, light_material = (
        normals[active],
        direction[active],
        material[active],
    )

    def orientation(angles):
        light = -forward + angles[0] * right + angles[1] * up
        return light / np.linalg.norm(light)

    def residual(angles):
        diffuse, specular = lighting_terms(
            light_normals, light_direction, light_material, orientation(angles)
        )
        predicted = np.clip(light_material[:, :3] * diffuse + specular, 0, 1)
        return ((predicted - rgb) * weight[active, None] ** 0.5).ravel()

    fitted = least_squares(
        residual,
        (0, 0.45),
        bounds=((-0.65, 0.10), (0.65, 0.80)),
        loss="soft_l1",
        f_scale=0.03,
        max_nfev=24,
    )
    diffuse, specular = lighting_terms(
        normals, direction, material, orientation(fitted.x)
    )
    return linear_to_srgb((srgb_to_linear(observed) - specular) / diffuse), fitted.x


def photo_samples(asset, points, normals, image, dimensions, camera, light, material):
    origin, forward, right, up = pose(camera)
    delta = points - origin
    depth = delta @ forward
    size = len(image)
    width, height = [max(1, round(int(n) * size / max(dimensions))) for n in dimensions]
    pitch = 0.9 / min(width, height)
    x = (delta @ right) / (pitch * depth) + width * 0.5 - 0.5
    y = -(delta @ up) / (pitch * depth) + height * 0.5 - 0.5
    inside = (depth > 0) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    ray_ids = np.flatnonzero(inside)
    seen = np.zeros(len(points), dtype=bool)
    for start in range(0, len(ray_ids), 512):
        selected = ray_ids[start : start + 512]
        rays = delta[selected]
        hit, local, _ = asset.mesh.ray.intersects_location(
            np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
        )
        seen[selected[local]] = (
            np.linalg.norm(hit - points[selected[local]], axis=1) <= 0.003
        )
    coords = (y + (size - height) // 2, x + (size - width) // 2)
    observed = (
        np.column_stack(
            [
                map_coordinates(image[:, :, c].astype(np.float32), coords, order=1)
                for c in range(3)
            ]
        )
        / 255
    )
    angle = np.abs(
        np.einsum("ij,ij->i", -delta, normals) / np.linalg.norm(delta, axis=1)
    )
    weight = seen * np.maximum(angle, 0.05) ** 2
    solid = (material[:, 5] * (1 - 0.75 * material[:, 6])) >= 0.95
    if light is None:
        return observed, weight, None, weight * solid
    direction = delta / depth[:, None]
    diffuse, specular = lighting_terms(normals, direction, material, light)
    restored = linear_to_srgb((srgb_to_linear(observed) - specular) / diffuse)
    return observed, weight, restored, weight * solid


def score(job):
    index, row, source, settings, fixed, estimate_lights, predicted_offsets = job
    asset = Asset(source)
    points, face_ids = trimesh.sample.sample_surface(
        asset.mesh, 4096, seed=28104 + index
    )
    normals = asset.mesh.face_normals[face_ids]
    barycentric = trimesh.triangles.points_to_barycentric(
        asset.mesh.triangles[face_ids], points
    )
    material = asset.materials_at(face_ids, barycentric)
    truth = linear_to_srgb(material[:, :3])
    if fixed is None:
        images, _, dimensions, cameras, lights = render_views(
            asset,
            np.random.default_rng([38624, int(row["digest"][:8], 16)]),
            *settings,
            include_lights=True,
        )
        order = np.random.default_rng(114).permutation(len(images))
    else:
        cache, order = fixed
        with np.load(cache, allow_pickle=False) as content:
            images = content["images"][order]
            dimensions = content["view_dimensions"][order]
            cameras = content["view_cameras"][order]
        lights = [None] * len(images)
        order = range(len(images))
        if predicted_offsets is not None:
            lights = [
                view_light(camera, offset)
                for camera, offset in zip(cameras, predicted_offsets, strict=True)
            ]
    color = np.zeros_like(truth)
    total = np.zeros(len(points))
    solid_total = np.zeros(len(points))
    solid_observed = np.zeros_like(color)
    solid_restored = np.zeros_like(color)
    pairs = []
    denominator = len(points)
    fitted_count = 0
    light_offsets = []
    if estimate_lights or predicted_offsets is not None:
        evaluation = np.arange(len(points)) % 2 == 1
        denominator = int(evaluation.sum())
    for index, view in enumerate(order, start=1):
        observed, weight, restored, solid_weight = photo_samples(
            asset,
            points,
            normals,
            images[view],
            dimensions[view],
            cameras[view],
            lights[view],
            material,
        )
        if estimate_lights:
            fit_result = estimate_reference_lighting(
                cameras[view],
                points,
                normals,
                material,
                observed,
                solid_weight,
                ~evaluation,
            )
            if fit_result is None:
                restored = observed
                light_offsets.append(None)
            else:
                restored, offsets = fit_result
                light_offsets.append(offsets.tolist())
                fitted_count += 1
        if estimate_lights or predicted_offsets is not None:
            weight *= evaluation
            solid_weight *= evaluation
        color += observed * weight[:, None]
        total += weight
        solid_total += solid_weight
        solid_observed += observed * solid_weight[:, None]
        if restored is not None:
            solid_restored += restored * solid_weight[:, None]
        if index in (1, 2, 4, 8):
            visible = total > 0
            estimate = color[visible] / total[visible, None]
            error = 255 * np.abs(estimate - truth[visible]).mean(axis=1)
            solid_visible = solid_total > 0
            uncorrected = (
                solid_observed[solid_visible] / solid_total[solid_visible, None]
            )
            corrected = solid_restored[solid_visible] / solid_total[solid_visible, None]
            solid_truth = truth[solid_visible]
            pairs.append(
                {
                    "views": index,
                    "visible_fraction": float(visible.sum() / denominator),
                    "srgb_mae_255": float(error.mean()) if len(error) else None,
                    "fraction_srgb_mae_16": float((error <= 16).sum() / denominator),
                    "fraction_srgb_mae_32": float((error <= 32).sum() / denominator),
                    "opaque_visible_fraction": float(solid_visible.sum() / denominator),
                    "reference_lights_fitted": fitted_count
                    if estimate_lights
                    else None,
                    "opaque_raw_mae": float(
                        255 * np.abs(uncorrected - solid_truth).mean()
                    )
                    if len(solid_truth)
                    else None,
                    "opaque_delit_mae": float(
                        255 * np.abs(corrected - solid_truth).mean()
                    )
                    if restored is not None and len(solid_truth)
                    else None,
                }
            )
    result = {"asset": source.stem, "measurements": pairs}
    if estimate_lights:
        result.update(
            digest=row["digest"],
            prepared_view_indices=fixed[1],
            reference_light_offsets=light_offsets,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fixed-training-audit", type=Path)
    parser.add_argument("--estimate-reference-lights", action="store_true")
    parser.add_argument("--predicted-light-offsets", type=Path)
    args = parser.parse_args()
    if args.predicted_light_offsets and (
        not args.fixed_training_audit or args.estimate_reference_lights
    ):
        parser.error(
            "predicted lights need a fixed audit without refitting during scoring"
        )
    if args.estimate_reference_lights and not args.fixed_training_audit:
        parser.error(
            "estimating missing lights is only available for fixed training photos"
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    fixed = None
    if args.fixed_training_audit:
        audit = json.loads(args.fixed_training_audit.read_text())
        if audit["view_source"] != "fixed-training" or audit["split"] != "train":
            parser.error("use a fixed-photo training geometry audit")
        fixed = {row["asset"]: row["prepared_view_indices"] for row in audit["rows"]}
    split = "val" if fixed is None else "train"
    predictions = {}
    if args.predicted_light_offsets:
        prediction_rows = json.loads(args.predicted_light_offsets.read_text())["rows"]
        predictions = {
            r["asset"]: r["predicted_light_offsets"] for r in prediction_rows
        }
        if (
            set(predictions) != set(fixed)
            or len(prediction_rows) != len(fixed)
            or any(
                r["prepared_view_indices"] != fixed[r["asset"]] for r in prediction_rows
            )
            or any(
                np.asarray(x).shape != (8, 2) or not np.isfinite(x).all()
                for x in predictions.values()
            )
        ):
            parser.error(
                "predicted lights must cover all eight fixed photographs of each asset"
            )
    entries = [
        (index, row, sources[row["digest"]])
        for index, row in enumerate(manifest["assets"])
        if row["split"] == split
    ]
    if not entries or (
        fixed is not None
        and (
            set(fixed) != {source.stem for _, _, source in entries}
            or any(
                len(set(order)) != 8 or len(order) != 8 or min(order) < 0
                for order in fixed.values()
            )
        )
    ):
        parser.error(
            "the training audit and dataset must cover the same assets and eight photos per asset"
        )
    jobs = [
        (
            index,
            row,
            source,
            settings,
            None if fixed is None else (args.dataset / row["file"], fixed[source.stem]),
            args.estimate_reference_lights,
            predictions.get(source.stem),
        )
        for index, row, source in entries
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(score, jobs), start=1):
            rows.append(row)
            if index % 10 == 0:
                print(json.dumps({"scored": index, "total": len(jobs)}), flush=True)
    summary = {}
    for position, views in enumerate((1, 2, 4, 8)):
        scores = [row["measurements"][position] for row in rows]
        summary[views] = {
            key: mean(row[key] for row in scores if row[key] is not None)
            for key in (
                "visible_fraction",
                "srgb_mae_255",
                "fraction_srgb_mae_16",
                "fraction_srgb_mae_32",
                "opaque_visible_fraction",
                "opaque_raw_mae",
                "opaque_delit_mae",
                "reference_lights_fitted",
            )
            if any(row[key] is not None for row in scores)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as target:
        json.dump(
            {
                "assets": len(rows),
                "split": split,
                "reference_lights_on_disjoint_points": args.estimate_reference_lights,
                "predicted_light_offsets": bool(args.predicted_light_offsets),
                "summary": summary,
                "rows": rows,
            },
            target,
            indent=2,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
