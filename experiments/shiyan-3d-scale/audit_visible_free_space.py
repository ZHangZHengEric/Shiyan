"""Measure which mesh errors calibrated input views can rule out as free space."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from audit_exported_geometry import lattice_occupancy, probe_score
from diagnose_view_spread import cached_assets
from evaluate import read_reference
from native_codec import decode_geometry
from object_frame import frame_objects
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from silhouette_refinement import (
    camera_pool,
    exclusion,
    fit_silhouette_poses,
    observed_masks,
    rank_local_pose_prior,
    refine_silhouette_candidates,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import (
    camera_frame,
    camera_origins,
    camera_targets,
    project_points_with_depth,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


VIEWS = (1, 2, 8)
CLEARANCE = 0.006


def trace_view(mesh, points, origin, available):
    indices = np.flatnonzero(available)
    background = available.copy()
    before_surface = np.zeros(len(points), dtype=bool)
    if not len(indices):
        return background, before_surface
    direction = points[indices] - origin
    query_distance = np.linalg.norm(direction, axis=-1)
    origins = np.broadcast_to(origin, direction.shape).copy()
    hits, ray_indices, _ = mesh.ray.intersects_location(
        origins, direction, multiple_hits=False
    )
    distance = np.linalg.norm(hits - origin, axis=-1)
    background[indices[ray_indices]] = False
    before_surface[indices[ray_indices]] = (
        query_distance[ray_indices] + CLEARANCE < distance
    )
    return background, before_surface


def load_asset(job):
    asset, path, cache = job
    points, labels, uniform, _, _, (photos, _, dimensions, cameras) = read_reference(
        cache
    )
    points, labels = points[:uniform], labels[:uniform]
    order = np.random.default_rng(114).permutation(8)
    photos, dimensions, cameras = photos[order], dimensions[order], cameras[order]
    dims = torch.as_tensor(dimensions, dtype=torch.float32)
    camera = camera_targets(torch.as_tensor(cameras, dtype=torch.float32), dims)
    origins = camera_origins(camera).numpy()
    xy, depth = project_points_with_depth(torch.as_tensor(points)[None], camera[None])
    viewport = dims / dims.amax(dim=-1, keepdim=True)
    valid = ((xy[0].abs() < viewport[:, None]).all(dim=-1) & (depth[0] > 0)).numpy()
    mesh = Asset(path).solid
    evidence = [
        trace_view(mesh, points, origin, usable)
        for origin, usable in zip(origins, valid, strict=True)
    ]
    background, before_surface = map(np.stack, zip(*evidence, strict=True))
    return (
        asset,
        photos,
        points,
        labels,
        background,
        before_surface,
        camera,
        xy[0],
        depth[0],
        valid,
        viewport,
    )


def score_free(predicted, truth, empty):
    removed = predicted & empty
    return {
        **probe_score(predicted & ~empty, truth),
        "removed_excess": int((removed & ~truth).sum()),
        "removed_true": int((removed & truth).sum()),
        "label_conflicts": int((empty & truth).sum()),
    }


def rotated_camera(camera, degrees):
    """Rotate each viewing direction by an exact angle, keeping framing fixed."""
    origin, _, right, _ = camera_frame(camera)
    direction = F.normalize(origin, dim=-1)
    tangent_y = F.normalize(torch.linalg.cross(direction, right), dim=-1)
    angles = torch.arange(len(camera), device=camera.device) * (torch.pi * 0.618)
    tangent = right * angles.cos()[:, None] + tangent_y * angles.sin()[:, None]
    step = camera.new_tensor(degrees * torch.pi / 180)
    rotated = direction * step.cos() + tangent * step.sin()
    shifted = camera.clone()
    shifted[:, :2] = F.normalize(rotated[:, [0, 2]], dim=-1)
    shifted[:, 2] = rotated[:, 1].clamp(-1, 1).asin()
    return shifted


def silhouette_tolerance(points, images, cameras, viewport):
    masks, enabled = observed_masks(images[0], side=64)
    rasters = {
        "": F.max_pool2d(masks[:, None].float(), 5, stride=1, padding=2),
        "_halo1": F.max_pool2d(masks[:, None].float(), 3, stride=1, padding=1),
        "_halo0": masks[:, None].float(),
    }
    estimates = {}
    for degrees in (0, 5, 10, 20, 35):
        altered = rotated_camera(cameras, degrees) if degrees else cameras
        xy, depth = project_points_with_depth(points, altered[None])
        inside = (xy[0].abs() < viewport[:, None] - 0.04).all(-1) & (depth[0] > 0)
        for suffix, raster in rasters.items():
            foreground = F.grid_sample(
                raster, xy[0, :, :, None], mode="nearest", align_corners=False
            )
            empty = inside & enabled[:, None] & (foreground[:, 0, :, 0] < 0.5)
            estimates[f"rgb_silhouette_{degrees}deg{suffix}"] = empty.cpu().numpy()
    return estimates, masks, enabled


def pose_angles(candidate, reference):
    prediction = F.normalize(camera_origins(candidate), dim=-1)
    truth = F.normalize(camera_origins(reference), dim=-1)
    return (prediction * truth).sum(dim=-1).clamp(-1, 1).acos().rad2deg()


def inferred_silhouette_votes(
    points, volume, masks, enabled, reference_cameras=None, prior=None, logits=None
):
    device = points.device
    axis = torch.linspace(-1, 1, 22, device=device)
    anchors = torch.cartesian_prod(axis, axis, axis)
    support = anchors[sample_volume_logits(volume, anchors[None])[0] > 0]
    cameras = camera_pool(device)
    votes = torch.zeros(points.shape[1], dtype=torch.long, device=device)
    refined = torch.zeros_like(votes)
    with_prior = torch.zeros_like(votes)
    comparisons = []
    used = 0
    for index in enabled.nonzero().flatten().tolist():
        camera, scale, shift, _ = fit_silhouette_poses(support, masks[index], cameras)
        if len(camera):
            votes += exclusion(points[0], camera, scale, shift, masks[index])
            used += 1
            if reference_cameras is not None:
                updated, resize, translate, neighborhood = refine_silhouette_candidates(
                    support, masks[index], camera
                )
                refined += exclusion(
                    points[0], updated, resize, translate, masks[index]
                )
                reference = reference_cameras[index : index + 1]
                coarse_angles = pose_angles(camera, reference)
                record = {
                    "index": index,
                    "coarse_top": float(coarse_angles[0]),
                    "coarse_oracle": float(coarse_angles.min()),
                    "refined_top": float(pose_angles(updated, reference)[0]),
                    "refined_oracle": float(pose_angles(updated, reference).min()),
                    "neighborhood_oracle": float(
                        pose_angles(neighborhood, reference).min()
                    ),
                }
                if prior is not None:
                    pose, size, offset = rank_local_pose_prior(
                        support,
                        masks[index],
                        neighborhood,
                        prior.directions,
                        logits[index],
                    )
                    with_prior += exclusion(points[0], pose, size, offset, masks[index])
                    angles = pose_angles(pose, reference)
                    record.update(
                        prior_top=float(angles[0]), prior_oracle=float(angles.min())
                    )
                comparisons.append(record)
    return (
        votes.cpu().numpy(),
        used,
        refined.cpu().numpy(),
        with_prior.cpu().numpy(),
        comparisons,
    )


@torch.inference_mode()
def predicted_free_space(
    encoder, images, state, camera, xy, depth, valid, device, lower
):
    present = torch.ones(images.shape[:2], device=device, dtype=torch.bool)
    xy, depth, camera = xy.to(device), depth.to(device), camera.to(device)
    if state.get("object_frame", False):
        images, crop = frame_objects(images, present, return_context=True)
        xy = (xy - crop[:, None, :2]) / crop[:, None, 2:3].exp()
    features, _, intervals = encoder.encode_views(
        images, present, return_ray_intervals=True
    )
    if intervals is None:
        raise ValueError("the checkpoint has no photo ray interval head")
    near, _, _, hits = F.grid_sample(intervals, xy[:, :, None], align_corners=False)[
        ..., 0
    ].unbind(dim=1)
    origin, forward, _, _ = camera_frame(camera)
    target_depth = ((camera[:, 4:7].clamp(-0.3, 0.3) - origin) * forward).sum(-1)
    remaining = target_depth[:, None] + near - depth
    inside = torch.as_tensor(valid, device=device) & (xy.abs() < 1).all(-1)
    foreground = hits.sigmoid() >= 0.8
    estimates = {
        "learned_front_06": (inside & foreground & (remaining > 0.06)).cpu().numpy(),
        "learned_front_18": (inside & foreground & (remaining > 0.18)).cpu().numpy(),
        "learned_background": (inside & (hits.sigmoid() <= 0.2)).cpu().numpy(),
    }
    if lower is not None:
        head, calibration = lower
        predicted = F.grid_sample(
            head(features, intervals)[:, None], xy[:, :, None], align_corners=False
        )[:, 0, :, 0]
        offsets = {
            "uniform_calibrated_front": remaining - calibration["baseline_margin"],
            "quantile_calibrated_front": target_depth[:, None]
            + predicted
            - depth
            - calibration["learned_margin"],
        }
        for name, offset in offsets.items():
            estimates[name] = (inside & foreground & (offset > 0.02)).cpu().numpy()
    return estimates


@torch.inference_mode()
def geometry_scores(
    data,
    codec,
    encoder,
    mesh,
    state,
    normalization,
    device,
    resolution,
    use_prediction,
    lower,
    use_tolerance,
    refine_pose,
    pose_prior,
):
    (
        asset,
        photos,
        xyz,
        truth,
        background,
        front,
        cameras,
        xy,
        depth,
        valid,
        viewport,
    ) = data
    images = torch.stack([image_tensor(photo) for photo in photos])[None].to(device)
    points = torch.as_tensor(xyz, device=device)[None]
    center, scale = normalization
    codes = encode_view_prefixes(
        encoder, images, VIEWS, state.get("object_frame", False)
    )
    learned = (
        predicted_free_space(
            encoder, images, state, cameras, xy, depth, valid, device, lower
        )
        if use_prediction
        else {}
    )
    if use_tolerance:
        altered, masks, enabled = silhouette_tolerance(
            points, images, cameras.to(device), viewport.to(device)
        )
        learned.update(altered)
    pose_logits = pose_prior(images[0]) if pose_prior is not None else None
    results = {}
    poses = {}
    for count, code in codes.items():
        volume, detail = decode_geometry(codec, code * scale + center)
        bounds = (
            mesh.mesh_bounds(volume)
            if state.get("mesh_compact_bounds", False)
            else None
        )
        lattice = mesh.refined_lattice(volume, resolution, detail=detail, bounds=bounds)
        if bounds is not None:
            lattice = (*lattice, bounds)
        predicted = lattice_occupancy(lattice, points)
        background_votes = background[:count].sum(axis=0)
        all_votes = (background[:count] | front[:count]).sum(axis=0)
        results[str(count)] = {
            "base": probe_score(predicted, truth),
            "background": score_free(predicted, truth, background_votes >= 1),
            "visible": score_free(predicted, truth, all_votes >= 1),
        }
        if count > 1:
            results[str(count)]["visible_twice"] = score_free(
                predicted, truth, all_votes >= 2
            )
        for name, votes in learned.items():
            votes = votes[:count].sum(axis=0)
            results[str(count)][name] = score_free(
                predicted, truth, votes >= min(count, 2)
            )
            if name.startswith("rgb_silhouette_") and count > 1:
                results[str(count)][f"{name}_one_vote"] = score_free(
                    predicted, truth, votes >= 1
                )
        if use_tolerance:
            votes, used, refined_votes, prior_votes, comparisons = (
                inferred_silhouette_votes(
                    points,
                    volume,
                    masks[:count],
                    enabled[:count],
                    cameras[:count].to(device) if refine_pose else None,
                    pose_prior,
                    pose_logits,
                )
            )
            result = score_free(predicted, truth, votes >= min(count, 2))
            result["fitted_views"] = used
            results[str(count)]["inferred_silhouette"] = result
            if count > 1:
                results[str(count)]["inferred_silhouette_one_vote"] = score_free(
                    predicted, truth, votes >= 1
                )
            if refine_pose:
                results[str(count)]["refined_silhouette"] = score_free(
                    predicted, truth, refined_votes >= min(count, 2)
                )
                poses[str(count)] = comparisons
                if pose_prior is not None:
                    results[str(count)]["prior_silhouette"] = score_free(
                        predicted, truth, prior_votes >= min(count, 2)
                    )
    return {"asset": asset, "views": results, "poses": poses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--obj-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--predicted-rays", action="store_true")
    parser.add_argument("--clearance-checkpoint", type=Path)
    parser.add_argument("--pose-tolerance", action="store_true")
    parser.add_argument("--refine-pose", action="store_true")
    parser.add_argument("--pose-prior", type=Path)
    args = parser.parse_args()
    if args.pose_prior and not args.refine_pose:
        parser.error("pose prior ranking requires local refinement")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.16)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    mesh = mesh_head_from_checkpoint(state).to(device).eval()
    pose_prior = None
    if args.pose_prior:
        from train_projection_pose import ProjectionPose

        pose_prior = ProjectionPose().to(device).eval()
        prior_state = torch.load(args.pose_prior, map_location="cpu", weights_only=True)
        pose_prior.load_state_dict(prior_state["model"])
    lower = None
    if args.clearance_checkpoint:
        from train_photo_free_depth import PhotoFreeDepth

        calibration = torch.load(
            args.clearance_checkpoint, map_location="cpu", weights_only=True
        )
        if calibration["geometry_sha256"] != file_digest(args.checkpoint):
            parser.error("the clearance head requires its training geometry checkpoint")
        head = PhotoFreeDepth().to(device).eval()
        head.load_state_dict(calibration["model"])
        lower = head, calibration["calibration"]
    normalization = [
        x.to(device)
        for x in (state.get("normalization") or (torch.zeros(1), torch.ones(1)))
    ]
    audit = json.loads(args.obj_audit.read_text())
    if (
        audit["view_source"] != "held-out"
        or Path(audit["geometry_checkpoint"]) != args.checkpoint
    ):
        parser.error("provide the matching held-out OBJ audit")
    obj = {row["asset"]: row["results"] for row in audit["rows"]}
    source = {
        Path(row["path"]).stem: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs = [
        (asset, source[asset], cache)
        for asset, cache in cached_assets(args.dataset, "val", args.cache)
    ]
    if {asset for asset, *_ in jobs} != set(obj):
        parser.error("asset roster differs from the OBJ audit")
    rows = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as work:
        for result in work.map(load_asset, jobs[: args.limit]):
            row = geometry_scores(
                result,
                codec,
                encoder,
                mesh,
                state,
                normalization,
                device,
                audit["resolution"],
                args.predicted_rays or lower is not None,
                lower,
                args.pose_tolerance or args.refine_pose,
                args.refine_pose,
                pose_prior,
            )
            for count, views in row["views"].items():
                previous = obj[row["asset"]][int(count) - 1]["mesh_occupancy"]
                actual = views["base"]["occupancy"]
                if previous["reference"] != actual["reference"]:
                    raise ValueError("reference probes differ from the OBJ audit")
                views["reproduced_obj_counts"] = previous == actual
            rows.append(row)
            print(json.dumps({"scored": len(rows)}), flush=True)
    report = {
        "assets": len(rows),
        "reference_cameras": True,
        "pose_tolerance": args.pose_tolerance or args.refine_pose,
        "refine_pose": args.refine_pose,
        "pose_prior": str(args.pose_prior) if pose_prior is not None else None,
        "predicted_rays": args.predicted_rays or lower is not None,
        "clearance_checkpoint": str(args.clearance_checkpoint) if lower else None,
        "clearance": CLEARANCE,
        "summary": {},
        "rows": rows,
    }
    for n in VIEWS:
        selected = [row["views"][str(n)] for row in rows]
        summary = {
            key: {"iou": mean(r[key]["iou"] for r in selected)}
            for key in selected[0]
            if key != "reproduced_obj_counts"
        }
        for key in summary.keys() - {"base"}:
            for metric in ("removed_excess", "removed_true", "label_conflicts"):
                summary[key][metric] = sum(r[key][metric] for r in selected)
            if key == "inferred_silhouette":
                summary[key]["fitted_views"] = sum(
                    r[key]["fitted_views"] for r in selected
                )
        summary["reproduced_obj_counts"] = sum(
            r["reproduced_obj_counts"] for r in selected
        )
        report["summary"][str(n)] = summary
    if args.refine_pose:
        report["pose_summary"] = {}
        for n in VIEWS:
            comparisons = [view for row in rows for view in row["poses"][str(n)]]
            report["pose_summary"][str(n)] = {"fitted_views": len(comparisons)}
            if comparisons:
                for method in comparisons[0].keys() - {"index"}:
                    angles = [item[method] for item in comparisons]
                    report["pose_summary"][str(n)][method] = {
                        "mean_degrees": mean(angles),
                        "within_10_degrees": sum(value <= 10 for value in angles),
                        "within_20_degrees": sum(value <= 20 for value in angles),
                    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
