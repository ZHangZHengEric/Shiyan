"""Evaluate unseen-image continuous reconstruction with asset-disjoint dev results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from inspect import getfile
import json
import multiprocessing
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import trimesh
from PIL import __version__ as pillow_version

from reconstruct_with_codec import CodecReconstruction
from shiyan.three_d.assets import (
    CONTAINMENT_METHOD,
    Asset,
    linear_to_srgb,
    stable_mesh_contains,
    weld_solid,
)
from shiyan.three_d.camera import camera_targets
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, render_views, write_json
from shiyan.three_d.export import export_asset, sample_material
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens
from shiyan.three_d import ASSET_RADIUS


def reference_material_surface(asset, seed):
    surface, face_ids = trimesh.sample.sample_surface(asset.mesh, 4096, seed=seed)
    barycentric = trimesh.triangles.points_to_barycentric(
        asset.mesh.triangles[face_ids], surface
    )
    return surface, asset.materials_at(face_ids, barycentric)


REFERENCE_UNIFORM_POINT_COUNT = 16384


def reference_uniform_points(rng, count=REFERENCE_UNIFORM_POINT_COUNT):
    return rng.uniform(-1, 1, (count, 3)).astype(np.float32)


def reference(job):
    source_path, seed, view_seed, render_settings, *extra = job
    asset = Asset(source_path)
    rng = np.random.default_rng(seed)
    uniform = reference_uniform_points(rng)
    surface, material = reference_material_surface(asset, seed)
    near = (surface + rng.normal(0, 0.018, size=surface.shape)).astype(np.float32)
    samples = np.concatenate((uniform, near))
    return (
        samples,
        asset.contains(samples),
        len(uniform),
        surface.astype(np.float32),
        material[:, :3],
        render_views(
            asset,
            np.random.default_rng(view_seed),
            *render_settings,
            **(extra[0] if extra else {}),
        )
        if render_settings
        else None,
    )


def reference_cache_path(folder, job, digest, implementation):
    _, point_seed, view_seed, settings, options = job
    recipe = (digest, point_seed, view_seed, settings, options, implementation)
    key = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    return folder / f"{key}.npz"


def read_reference(path):
    with np.load(path, allow_pickle=False) as data:
        return (
            data["points"],
            data["inside"],
            int(data["uniform_count"]),
            data["surface"],
            data["truth_rgb"],
            (data["images"], data["sizes"], data["dimensions"], data["cameras"]),
        )


def cached_reference(task):
    job, path = task
    if path.is_file():
        return read_reference(path)

    result = reference(job)
    points, inside, uniform_count, surface, truth_rgb, rendered = result
    images, sizes, dimensions, cameras = rendered
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
            temporary = Path(tmp.name)
            np.savez(
                tmp,
                points=points,
                inside=inside,
                uniform_count=uniform_count,
                surface=surface,
                truth_rgb=truth_rgb,
                images=images,
                sizes=sizes,
                dimensions=dimensions,
                cameras=cameras,
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


def prepare_cached_reference(task):
    cached_reference(task)


def occupancy_iou(predicted, expected):
    union = np.count_nonzero(predicted | expected)
    return float(np.count_nonzero(predicted & expected) / union) if union else None


def projection_pose_audit(projected_views, reference_cameras):
    metrics = {
        "projection_pose_error_degrees": [],
        "best_shortlisted_pose_error_degrees": [],
        "best_eligible_pose_error_degrees": [],
        "projected_view_indices": [],
    }
    for view in projected_views:
        expected_yaw, expected_elevation = reference_cameras[view.source_index, :2]

        def best_angle(cameras):
            poses = cameras.detach().cpu().numpy()
            yaw = np.arctan2(poses[:, 1], poses[:, 0])
            elevation = poses[:, 2]
            dot = (
                np.cos(elevation)
                * np.cos(expected_elevation)
                * np.cos(yaw - expected_yaw)
            )
            dot += np.sin(elevation) * np.sin(expected_elevation)
            return float(np.rad2deg(np.arccos(np.clip(dot.max(), -1, 1))))

        metrics["projection_pose_error_degrees"].append(best_angle(view.camera))
        metrics["best_shortlisted_pose_error_degrees"].append(
            best_angle(view.pose_shortlist)
        )
        metrics["best_eligible_pose_error_degrees"].append(
            best_angle(view.eligible_poses)
        )
        metrics["projected_view_indices"].append(view.source_index)
    return metrics


def baked_color_score(path, surface, expected):
    return baked_variant_scores((path,), surface, expected)[0]


def baked_variant_scores(paths, surface, expected):
    predictions, distances, _ = baked_surface_samples(
        paths, surface, all_material_channels=expected.shape[-1] == 7
    )
    return [
        baked_sample_scores(predicted, expected, distances) for predicted in predictions
    ]


def baked_surface_samples(paths, surface, *, all_material_channels=False):
    assets = [Asset(path) for path in paths]
    baked = assets[0]
    raw = trimesh.load_scene(paths[0], process=False).to_geometry()
    scale = raw.extents.max() / (2 * ASSET_RADIUS)
    center = raw.bounds.mean(axis=0)
    for asset in assets:
        if not np.array_equal(asset.mesh.faces, baked.mesh.faces):
            raise ValueError("baked variants do not share their triangle indices")
    for asset in assets[1:]:
        if not np.array_equal(asset.mesh.vertices, baked.mesh.vertices):
            raise ValueError("baked variants do not share their surface vertices")
    baked.mesh.vertices = baked.mesh.vertices * scale + center
    predictions = [[] for _ in assets]
    distances = []
    positions = []
    for start in range(0, len(surface), 128):
        points = surface[start : start + 128]
        closest, distance, faces = baked.mesh.nearest.on_surface(points)
        weights = trimesh.triangles.points_to_barycentric(
            baked.mesh.triangles[faces], closest
        )
        for parts, asset in zip(predictions, assets, strict=True):
            material = asset.materials_at(faces, weights)
            parts.append(material if all_material_channels else material[:, :3])
        distances.append(distance)
        positions.append(closest.astype(np.float32))
    return (
        [np.concatenate(parts) for parts in predictions],
        np.concatenate(distances),
        np.concatenate(positions),
    )


def baked_geometry_score(path, points, expected):
    """Score an exported GLB in its saved coordinates after welding UV seams."""
    mesh = weld_solid(trimesh.load_scene(path, process=False).to_geometry())
    closed = bool(mesh.is_watertight)
    result = {
        "faces": len(mesh.faces),
        "watertight": closed,
        "uniform_iou": None,
        "uniform_precision": None,
        "uniform_recall": None,
    }
    if closed:
        predicted = stable_mesh_contains(mesh, points)
        overlap = int(np.count_nonzero(predicted & expected))
        result.update(
            uniform_iou=occupancy_iou(predicted, expected),
            uniform_precision=overlap / max(1, np.count_nonzero(predicted)),
            uniform_recall=overlap / max(1, np.count_nonzero(expected)),
        )
    return result


def baked_sample_scores(predicted, expected, distances):
    matched = distances <= 0.025
    color_delta = np.abs(predicted[:, :3] - expected[:, :3])
    srgb_mae = 255 * np.abs(
        linear_to_srgb(predicted[:, :3]) - linear_to_srgb(expected[:, :3])
    ).mean(axis=-1)
    scores = {
        "surface_samples": len(expected),
        "matched_fraction_within_0_025": float(matched.mean()),
        "baked_linear_rgb_mae_on_matches": (
            float(color_delta[matched].mean()) if matched.any() else None
        ),
        "baked_srgb_mae_255_on_matches": (
            float(srgb_mae[matched].mean()) if matched.any() else None
        ),
        "matched_fraction_with_srgb_mae_16": float((matched & (srgb_mae <= 16)).mean()),
        "matched_fraction_with_srgb_mae_32": float((matched & (srgb_mae <= 32)).mean()),
    }
    if expected.shape[-1] == 7:
        for channel, name in enumerate(
            ("roughness", "metallic", "opacity", "transmission"), start=3
        ):
            error = np.abs(predicted[:, channel] - expected[:, channel])
            scores[f"baked_{name}_mae_on_matches"] = (
                float(error[matched].mean()) if matched.any() else None
            )
    return scores


def export_baked_preview(
    model, field, output, split, name, surface, rgb, points, inside
):
    try:
        obj = output / f"{split}-{name}.obj"
        export_asset(model, field, obj, resolution=128)
        mesh = trimesh.load_mesh(obj, process=False)
        glb = output / f"{split}-{name}-pbr.glb"
        export_asset(model, field, glb, resolution=128, texture_size=512)
        return {
            "split": split,
            "asset": name,
            "mesh_faces": len(mesh.faces),
            "mesh_watertight": bool(mesh.is_watertight),
            "mesh_uniform_iou": occupancy_iou(
                stable_mesh_contains(mesh, points), inside
            )
            if mesh.is_watertight
            else None,
            **baked_color_score(glb, surface, rgb),
        }
    except ValueError as error:
        print(json.dumps({"preview_asset": name, "error": str(error)}), flush=True)
        return {"split": split, "asset": name, "error": str(error)}


def occupancy_correction_bounds(occupancies, view_count):
    target = 7 if view_count == 1 else 9
    add_only = remove_only = requires_both = 0
    corrections, relative = [], []
    for row in occupancies:
        reference = row["reference"]
        if reference == 0:
            continue
        overlap = row["intersection"]
        union = reference + row["predicted"] - overlap
        can_add = 10 * reference >= target * union
        can_remove = 10 * overlap >= target * reference
        add_only += can_add
        remove_only += can_remove
        requires_both += not (can_add or can_remove)
        deficit = max(0, target * union - 10 * overlap)
        # Filling a missing probe gains ten units while removing an extra one gains target.
        add = min(reference - overlap, (deficit + 9) // 10)
        remaining = max(0, deficit - 10 * add)
        remove = (remaining + target - 1) // target
        corrections.append(add + remove)
        relative.append((add + remove) / reference)
    return {
        "assets_with_reference_occupancy": len(corrections),
        "could_pass_by_only_filling_missing": add_only,
        "could_pass_by_only_removing_excess": remove_only,
        "requires_both_types_of_correction": requires_both,
        "median_minimum_probe_corrections": median(corrections)
        if corrections
        else None,
        "median_minimum_corrections_per_occupied_probe": median(relative)
        if relative
        else None,
    }


def rows_summary(rows, views):
    metrics = []
    for split in ("train", "val"):
        for count in views:
            subset = [
                result
                for row in rows
                if row["split"] == split
                for result in row["results"]
                if result["views"] == count
            ]
            if not subset:
                continue
            scores = [
                row["uniform_iou"] for row in subset if row["uniform_iou"] is not None
            ]
            target = 0.7 if count == 1 else 0.9
            occupied = [row["uniform_occupancy"] for row in subset]
            metrics.append(
                {
                    "split": split,
                    "views": count,
                    "assets": len(subset),
                    "scored_assets": len(scores),
                    "uniform_iou_mean": mean(scores) if scores else None,
                    "uniform_iou_min": min(scores) if scores else None,
                    "target_iou": target,
                    "meeting_iou": sum(score >= target for score in scores),
                    "uniform_precision": mean(
                        row["intersection"] / max(1, row["predicted"])
                        for row in occupied
                    ),
                    "uniform_recall": mean(
                        row["intersection"] / max(1, row["reference"])
                        for row in occupied
                    ),
                    "occupancy_correction_bounds": occupancy_correction_bounds(
                        occupied, count
                    ),
                    "base_color_linear_mae": mean(
                        row["base_color_linear_mae"] for row in subset
                    ),
                    "base_color_srgb_mae_255": mean(
                        row["base_color_srgb_mae_255"] for row in subset
                    ),
                }
            )
    return metrics


def joint_iou_summary(rows):
    metrics = {}
    for split in ("train", "val"):
        subset = [row for row in rows if row["split"] == split]
        if not subset:
            continue
        passes = 0
        for row in subset:
            by_count = {
                value["views"]: value["uniform_iou"] for value in row["results"]
            }
            passes += all(
                by_count.get(count) is not None
                and by_count[count] >= (0.7 if count == 1 else 0.9)
                for count in range(1, 9)
            )
        metrics[split] = {"assets": len(subset), "passing_all_view_counts": passes}
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--geometry-codec", type=Path)
    parser.add_argument("--uncached-geometry", action="store_true")
    parser.add_argument("--color-calibration", type=Path)
    projections = parser.add_mutually_exclusive_group()
    projections.add_argument("--project-colors", action="store_true")
    projections.add_argument("--photo-surface-checkpoint", type=Path)
    parser.add_argument("--projection-pose-checkpoint", type=Path)
    parser.add_argument("--view-relations-checkpoint", type=Path)
    parser.add_argument("--project-delight", action="store_true")
    parser.add_argument("--audit-projection-pose", action="store_true")
    parser.add_argument("--reference-projection-directions", action="store_true")
    parser.add_argument("--geometry-calibration", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--prepare-reference-only", action="store_true")
    parser.add_argument("--view-counts", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument(
        "--view-source", choices=("held-out", "prepared"), default="held-out"
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--baked-samples-per-split", type=int, default=1)
    parser.add_argument("--reference-cameras", action="store_true")
    parser.add_argument(
        "--held-out-elevation-degrees", type=float, nargs=2, metavar=("LOW", "HIGH")
    )
    args = parser.parse_args()
    projected_colors = args.project_colors or args.photo_surface_checkpoint is not None
    if args.reference_cache and args.view_source != "held-out":
        parser.error("--reference-cache requires held-out views")
    if args.prepare_reference_only:
        if args.reference_cache is None:
            parser.error("--prepare-reference-only requires --reference-cache")
    elif args.checkpoint is None or args.output is None:
        parser.error("evaluation requires --checkpoint and --output")
    if args.project_delight and not args.project_colors:
        parser.error("--project-delight requires --project-colors")
    if args.projection_pose_checkpoint and not projected_colors:
        parser.error("--projection-pose-checkpoint requires a photo projection mode")
    if args.audit_projection_pose and (
        not projected_colors or args.view_source != "held-out"
    ):
        parser.error(
            "--audit-projection-pose requires projected colors and held-out views"
        )
    if args.reference_projection_directions and not args.audit_projection_pose:
        parser.error(
            "--reference-projection-directions requires --audit-projection-pose"
        )
    if (
        args.color_calibration or args.geometry_calibration or projected_colors
    ) and not args.geometry_codec:
        parser.error("calibration and photo projection require --geometry-codec")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if min(args.view_counts) < 1 or max(args.view_counts) > manifest["views"]:
        parser.error("view counts must be within the prepared view pool")
    if len(set(args.view_counts)) != len(args.view_counts):
        parser.error("view counts must be unique")
    if args.held_out_elevation_degrees is not None:
        low, high = args.held_out_elevation_degrees
        if not -85 <= low < high <= 85 or args.view_source != "held-out":
            parser.error(
                "use an increasing elevation range within ±85° on held-out views"
            )
    if args.baked_samples_per_split < 1 or (
        args.baked_samples_per_split > 1 and not args.preview
    ):
        parser.error("multiple baked samples require --preview")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    indexed_assets = [
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if args.split == "all" or row["split"] == args.split
    ]
    assets = [row for _, row in indexed_assets]
    if not assets:
        parser.error("the requested split has no assets")
    render_settings = (
        manifest["image_size"],
        max(args.view_counts),
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    camera_options = {}
    if args.held_out_elevation_degrees is not None:
        camera_options["elevation_range"] = tuple(
            np.deg2rad(args.held_out_elevation_degrees)
        )
    jobs = [
        (
            sources[row["digest"]],
            28104 + index,
            [38624, int(row["digest"][:8], 16)],
            render_settings if args.view_source == "held-out" else None,
            camera_options,
        )
        for index, row in indexed_assets
    ]
    reference_worker, tasks = reference, jobs
    if args.reference_cache is not None:
        args.reference_cache.mkdir(parents=True, exist_ok=True)
        implementation = (
            CONTAINMENT_METHOD,
            np.__version__,
            trimesh.__version__,
            pillow_version,
            file_digest(Path(__file__)),
            file_digest(Path(getfile(Asset))),
            file_digest(Path(getfile(render_views))),
        )
        tasks = [
            (
                job,
                reference_cache_path(
                    args.reference_cache, job, asset["digest"], implementation
                ),
            )
            for job, asset in zip(jobs, assets, strict=True)
        ]
        if args.prepare_reference_only:
            # Cache only missing assets and keep the rendered arrays in the workers.
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = [task for task in tasks if not task[1].is_file()]
                for _ in pool.map(prepare_cached_reference, pending):
                    pass
            print(json.dumps({"cached": len(tasks), "prepared": len(pending)}))
            return
        reference_worker = cached_reference
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["config"])
    if args.reference_cameras and (
        not config.local_image_channels or args.geometry_codec
    ):
        parser.error(
            "reference cameras require a pixel-conditioned geometry checkpoint"
        )
    torch.cuda.set_per_process_memory_fraction(0.32)
    if args.geometry_codec:
        model = CodecReconstruction(
            args.geometry_codec,
            args.checkpoint,
            args.color_calibration,
            args.geometry_calibration,
            args.project_colors,
            project_delight=args.project_delight,
            projection_pose_checkpoint=args.projection_pose_checkpoint,
            photo_surface_checkpoint=args.photo_surface_checkpoint,
            view_relations_checkpoint=args.view_relations_checkpoint,
        )
    else:
        model = Shiyan3D(config)
        model.load_state_dict(checkpoint["model"])
    model_parameters = sum(parameter.numel() for parameter in model.parameters())
    model.cuda().eval()
    epoch = checkpoint["epoch"]
    del checkpoint
    tokens = text_tokens("", config.text_bytes)[None].cuda()
    absent = torch.zeros(1, dtype=torch.bool, device="cuda")
    preview_assets = {}
    baked_assets = set()
    preview_inputs = {}
    preview_views = min(args.view_counts, key=lambda count: abs(count - 4))
    if args.preview:
        for split in ("train", "val"):
            subset = [entry for entry in assets if entry["split"] == split]
            if subset:
                preview_assets[split] = subset[len(subset) // 2]["digest"]
                count = min(args.baked_samples_per_split, len(subset))
                baked_assets.update(
                    subset[(2 * index + 1) * len(subset) // (2 * count)]["digest"]
                    for index in range(count)
                )
                baked_assets.add(preview_assets[split])
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for index, (entry, gt) in enumerate(
            zip(assets, pool.map(reference_worker, tasks), strict=True)
        ):
            points, inside, uniform_count, surface, truth_rgb, rendered = gt
            source = sources[entry["digest"]]
            if rendered is None:
                with np.load(args.dataset / entry["file"], allow_pickle=False) as cache:
                    indices = np.random.default_rng(114).choice(
                        manifest["views"], max(args.view_counts), replace=False
                    )
                    view_images = cache["images"][indices]
                    if args.reference_cameras:
                        dimensions = cache["view_dimensions"][indices]
                        cameras = cache["view_cameras"][indices]
            else:
                view_images, _, dimensions, cameras = rendered
            image_order = np.random.default_rng(114).permutation(len(view_images))
            images = torch.stack([image_tensor(view_images[i]) for i in image_order])[
                None
            ].cuda()
            projection_directions = None
            if args.reference_projection_directions:
                angles = torch.as_tensor(
                    cameras[image_order, :2], dtype=torch.float32, device="cuda"
                )
                yaw, elevation = angles.unbind(dim=-1)
                projection_directions = angles.new_zeros((len(angles), 8))
                projection_directions[:, :3] = torch.stack(
                    (yaw.cos(), yaw.sin(), elevation), dim=-1
                )
            if args.reference_cameras:
                observed = camera_targets(
                    torch.as_tensor(
                        cameras[image_order], dtype=torch.float32, device="cuda"
                    ),
                    torch.as_tensor(dimensions[image_order], device="cuda"),
                )[None]
            queries = torch.as_tensor(points, device="cuda")[None]
            geometry_codes = (
                model.geometry_prefix_codes(images, args.view_counts)
                if args.geometry_codec and not args.uncached_geometry
                else None
            )
            predictions = []
            for count in args.view_counts:
                present = torch.ones(1, count, dtype=torch.bool, device="cuda")
                kwargs = {}
                if geometry_codes is not None:
                    kwargs["geometry_code"] = geometry_codes[count]
                if projection_directions is not None:
                    kwargs["projection_directions"] = projection_directions[:count]
                field = model.encode(
                    images[:, :count], present, tokens, absent, **kwargs
                )
                if args.reference_cameras:
                    field = replace(field, cameras=observed[:, :count])
                sdf = torch.cat(
                    [model.sdf(field, chunk)[0] for chunk in queries.split(8192, dim=1)]
                )
                occupied = (sdf < 0).cpu().numpy()
                uniform_prediction = occupied[:uniform_count]
                uniform_reference = inside[:uniform_count]
                rgb = sample_material(model, field, surface, 8192)[:, :3]
                predictions.append(
                    {
                        "views": count,
                        "uniform_iou": occupancy_iou(
                            uniform_prediction, uniform_reference
                        ),
                        "uniform_occupancy": {
                            "predicted": int(np.count_nonzero(uniform_prediction)),
                            "reference": int(np.count_nonzero(uniform_reference)),
                            "intersection": int(
                                np.count_nonzero(uniform_prediction & uniform_reference)
                            ),
                        },
                        "near_surface_iou": occupancy_iou(
                            occupied[uniform_count:], inside[uniform_count:]
                        ),
                        "base_color_linear_mae": float(np.abs(rgb - truth_rgb).mean()),
                        "base_color_srgb_mae_255": float(
                            255
                            * np.abs(
                                linear_to_srgb(rgb) - linear_to_srgb(truth_rgb)
                            ).mean()
                        ),
                        **(
                            {"projected_color_views": len(field.projected_views)}
                            if projected_colors
                            else {}
                        ),
                        **(
                            {
                                "delighted_views": sum(
                                    view.lighting is not None
                                    for view in field.projected_views
                                )
                            }
                            if args.project_delight
                            else {}
                        ),
                        **(
                            projection_pose_audit(
                                field.projected_views, cameras[image_order]
                            )
                            if args.audit_projection_pose
                            else {}
                        ),
                    }
                )
                if count == preview_views and entry["digest"] in baked_assets:
                    preview_inputs[entry["digest"]] = (
                        entry["split"],
                        source.stem,
                        images[:, :count].cpu(),
                        observed[:, :count].cpu() if args.reference_cameras else None,
                        surface,
                        truth_rgb,
                        points[:uniform_count],
                        inside[:uniform_count],
                        projection_directions[:count].cpu()
                        if projection_directions is not None
                        else None,
                    )
            rows.append(
                {"asset": source.stem, "split": entry["split"], "results": predictions}
            )
            if (index + 1) % 50 == 0 or index + 1 == len(assets):
                print(
                    json.dumps({"evaluated": index + 1, "total": len(assets)}),
                    flush=True,
                )
    report = {
        "epoch": epoch,
        "view_source": args.view_source,
        "reference_containment": CONTAINMENT_METHOD,
        "shared_geometry_encoding": bool(
            args.geometry_codec and not args.uncached_geometry
        ),
        "held_out_elevation_degrees": args.held_out_elevation_degrees,
        "reference_cameras": args.reference_cameras,
        "geometry_checkpoint": args.geometry_codec.name
        if args.geometry_codec
        else args.checkpoint.name,
        "geometry_checkpoint_path": str(args.geometry_codec or args.checkpoint),
        "appearance_checkpoint": str(args.checkpoint),
        "project_colors": projected_colors,
        "photo_surface_checkpoint": (
            str(args.photo_surface_checkpoint)
            if args.photo_surface_checkpoint
            else None
        ),
        "projection_pose_checkpoint": (
            str(args.projection_pose_checkpoint)
            if args.projection_pose_checkpoint
            else None
        ),
        "view_relations_checkpoint": (
            str(args.view_relations_checkpoint)
            if args.view_relations_checkpoint
            else None
        ),
        "model_parameters": model_parameters,
        "project_delight": args.project_delight,
        "audit_projection_pose": args.audit_projection_pose,
        "reference_projection_directions": args.reference_projection_directions,
        "geometry": "SDF occupancy at independent uniform and near-surface probes",
        "appearance": "Base color on independent reference surface samples, before UV baking",
        "color_calibration": args.color_calibration.name
        if args.color_calibration
        else None,
        "geometry_calibration": args.geometry_calibration.name
        if args.geometry_calibration
        else None,
        "summary": rows_summary(rows, args.view_counts),
        "joint_iou_1_through_8": (
            joint_iou_summary(rows)
            if set(args.view_counts) == set(range(1, 9))
            else None
        ),
        "assets": rows,
    }
    write_json(args.output / "metrics.json", report)
    print(json.dumps(report["summary"], indent=2), flush=True)
    if args.preview:
        baked_reports = {}
        present = torch.ones(1, preview_views, dtype=torch.bool, device="cuda")
        for index, (digest, inputs) in enumerate(preview_inputs.items(), start=1):
            split, name, images, cameras, surface, rgb, points, inside, directions = (
                inputs
            )
            kwargs = (
                {}
                if directions is None
                else {"projection_directions": directions.cuda()}
            )
            field = model.encode(images.cuda(), present, tokens, absent, **kwargs)
            if cameras is not None:
                field = replace(field, cameras=cameras.cuda())
            baked_reports[digest] = export_baked_preview(
                model, field, args.output, split, name, surface, rgb, points, inside
            )
            print(
                json.dumps({"baked": index, "total": len(preview_inputs)}), flush=True
            )
        (args.output / "baked-appearance.json").write_text(
            json.dumps(
                {
                    split: baked_reports[digest]
                    for split, digest in preview_assets.items()
                },
                indent=2,
            )
            + "\n"
        )
        if args.baked_samples_per_split > 1:
            (args.output / "baked-appearance-sample.json").write_text(
                json.dumps(
                    {
                        "views": preview_views,
                        "geometry_checkpoint": str(
                            args.geometry_codec or args.checkpoint
                        ),
                        "appearance_checkpoint": str(args.checkpoint),
                        "color_calibration": str(args.color_calibration)
                        if args.color_calibration
                        else None,
                        "assets": list(baked_reports.values()),
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
