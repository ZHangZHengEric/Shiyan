"""Test whether learned geometry-to-photo links can rank real projection cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import evaluate
from diagnose_view_spread import cached_assets
from object_frame import frame_objects
from projected_color import surface_cloud, texture_visibility
from reconstruct_with_codec import CodecReconstruction
from shiyan.three_d.camera import (
    camera_origins,
    camera_targets,
    project_points_with_depth,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.model import text_tokens
from silhouette_refinement import mask_coordinates


METHODS = ("retained", "attention", "combined_ranks", "shortlist_oracle")


def spatial_log_lift(attention, query_indices, token_indices, visible):
    """Score query-specific image matches relative to a patch's shared salience."""
    attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-8)
    marginal = attention.mean(dim=0)
    lift = attention.clamp_min(1e-8).log() - marginal.clamp_min(1e-8).log()
    gathered = lift[query_indices[None], token_indices]
    # A broad surface patch must not outvote all other latent queries by point count.
    by_query = gathered.new_zeros(len(visible), len(attention))
    counts = torch.zeros_like(by_query)
    query_indices = query_indices.expand_as(token_indices)
    counts.scatter_add_(1, query_indices, visible.to(gathered.dtype))
    by_query.scatter_add_(1, query_indices, gathered.masked_fill(~visible, 0))
    supported = counts > 0
    score = (by_query / counts.clamp_min(1)).sum(-1) / supported.sum(-1).clamp_min(1)
    return score.masked_fill(supported.sum(-1) < 12, -torch.inf), supported.sum(-1)


def camera_ranks(group, attention, points, crop, grid_side, patch_side):
    views = [view for view, _ in group]
    cameras = torch.cat([view.camera for view in views])
    positions = ((points + 1) * (grid_side / 2)).floor().long().clamp(0, grid_side - 1)
    x, y, z = positions.unbind(-1)
    query_indices = (x * grid_side + y) * grid_side + z
    uv, visible, _ = texture_visibility(
        points,
        cameras,
        torch.cat([view.scale for view in views]),
        torch.cat([view.shift for view in views]),
        views[0].foreground,
        torch.cat([view.depth for view in views]),
    )
    uv = (uv - crop[:2]) / crop[2].exp()
    token_indices, in_crop = mask_coordinates(uv, patch_side)
    spatial, count = spatial_log_lift(
        attention, query_indices, token_indices, visible & in_crop
    )
    if not spatial.isfinite().any():
        return cameras, [0, 0, 0], count, spatial
    rank = torch.argsort(
        torch.argsort(spatial, descending=True, stable=True), stable=True
    )
    original = torch.arange(len(cameras), device=cameras.device)
    combined = (rank + original).masked_fill(~spatial.isfinite(), len(cameras) * 2)
    return cameras, [0, int(spatial.argmax()), int(combined.argmin())], count, spatial


def reprojection_errors(group, points, camera, dimensions):
    reference, depth = project_points_with_depth(points[None], camera[None, None])
    reference = reference[0, 0]
    extent = dimensions / dimensions.max().clamp_min(1)
    valid = (depth[0, 0] > 0.1) & (reference.abs() <= extent).all(dim=-1)
    if not valid.any():
        return None
    views = [item[0] for item in group]
    projected, _ = project_points_with_depth(
        points[None], torch.cat([view.camera for view in views])[None]
    )
    fitted = (
        projected[0] * torch.cat([view.scale for view in views])[:, None]
        + torch.cat([view.shift for view in views])[:, None]
    )
    return (fitted[:, valid] - reference[valid]).norm(dim=-1).clamp_max(2).mean(dim=-1)


def save_candidates(path, rows):
    features = np.zeros((len(rows), 4, 12), dtype=np.float32)
    angles = np.full((len(rows), 4), np.inf, dtype=np.float32)
    reprojection = np.full_like(angles, np.inf)
    for index, (values, degrees, errors) in enumerate(rows):
        count = len(values)
        features[index, :count] = values
        angles[index, :count] = degrees
        reprojection[index, :count] = errors
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, features=features, angles=angles, reprojection=reprojection
        )
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "cache",
        "geometry",
        "appearance",
        "calibration",
        "photo-surface",
        "pose-checkpoint",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--candidate-directory", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new report path")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.16)
    model = (
        CodecReconstruction(
            args.geometry,
            args.appearance,
            args.calibration,
            photo_surface_checkpoint=args.photo_surface,
            projection_pose_checkpoint=args.pose_checkpoint,
        )
        .to(device)
        .eval()
    )
    patch = model.image_to_shape.patch_refinement
    if patch is None or not model.object_frame:
        raise ValueError(
            "expected a framed shape checkpoint with learned geometry attention"
        )
    attention = []

    def request_weights(_module, inputs, keywords):
        return inputs, {**keywords, "need_weights": True}

    def capture_weights(_module, _inputs, output):
        attention.append(output[1][0])

    for read in (patch.read, *patch.repeated_reads):
        read.attention.register_forward_pre_hook(request_weights, with_kwargs=True)
        read.attention.register_forward_hook(capture_weights)

    manifest_path = args.dataset / "manifest.json"
    if args.split == "train":
        records = json.loads(manifest_path.read_text())["assets"]
        train = sorted(
            (row for row in records if row["split"] == "train"),
            key=lambda row: row["digest"],
        )
        if (
            len(train) < 500
            or not args.candidate_directory
            or (args.limit is not None and args.limit < 1)
        ):
            parser.error(
                "training collection requires the prepared training split and an output directory"
            )
        inputs = [
            (row["digest"], args.dataset / row["file"]) for row in train[: args.limit]
        ]
    else:
        inputs = list(cached_assets(args.dataset, "val", args.cache))
        if (
            len(inputs) != len({name for name, _ in inputs})
            or len(inputs) != 50
            or args.limit is not None
        ):
            raise ValueError("expected all 50 independent objects")
    if args.candidate_directory:
        args.candidate_directory.mkdir(parents=True, exist_ok=True)
        metadata = args.candidate_directory / "metadata.json"
        signature = {
            key: file_digest(getattr(args, key))
            for key in (
                "geometry",
                "appearance",
                "calibration",
                "photo_surface",
                "pose_checkpoint",
            )
        }
        signature.update(
            manifest=file_digest(manifest_path),
            split=args.split,
            feature_extractor=file_digest(Path(__file__)),
        )
        if metadata.exists():
            if json.loads(metadata.read_text()) != signature:
                raise ValueError(
                    "cached ranking candidates belong to a different experiment"
                )
        else:
            write_json(metadata, signature)
    validation = []
    tokens = text_tokens("", model.config.text_bytes)[None].to(device)
    present = torch.ones(1, 8, dtype=torch.bool, device=device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    patch_area = patch.patch_side**2
    for name, cache in inputs:
        path = (
            args.candidate_directory / f"{name}.npz"
            if args.candidate_directory
            else None
        )
        if args.split == "train" and path.is_file():
            continue
        if args.split == "train":
            with np.load(cache, allow_pickle=False) as sample:
                order = np.random.default_rng([37212, int(name[:8], 16)]).choice(
                    len(sample["images"]), 8, replace=False
                )
                photos, sizes, cameras = (
                    sample[key] for key in ("images", "view_dimensions", "view_cameras")
                )
        else:
            _, _, _, _, _, (photos, _, sizes, cameras) = evaluate.read_reference(cache)
            order = np.random.default_rng(114).permutation(len(photos))
        images = torch.stack([image_tensor(photos[i]) for i in order])[None].to(device)
        dimensions = torch.as_tensor(sizes[order], device=device)
        reference_cameras = camera_targets(
            torch.as_tensor(cameras[order], dtype=torch.float32, device=device),
            dimensions,
        )
        truth = F.normalize(camera_origins(reference_cameras), dim=-1)
        _, crop = frame_objects(images, present, return_context=True)
        attention.clear()
        shortlist = []
        field = model.encode(
            images, present, tokens, absent, projection_observer=shortlist.extend
        )
        expected_shape = (patch.latent_size**3, 8 * patch_area)
        if len(attention) != 1 + len(patch.repeated_reads) or any(
            value.shape != expected_shape for value in attention
        ):
            raise ValueError("did not capture attention over the same eight photos")
        weights = (
            torch.stack(attention).mean(0).reshape(expected_shape[0], 8, patch_area)
        )
        points = surface_cloud(field.volume)
        rows = []
        features = []
        for group in shortlist:
            index = group[0][0].source_index
            group_cameras, choices, counts, spatial = camera_ranks(
                group,
                weights[:, index],
                points,
                crop[index],
                patch.latent_size,
                patch.patch_side,
            )
            headings = F.normalize(camera_origins(group_cameras), dim=-1)
            errors = (headings @ truth[index]).clamp(-1, 1).acos().rad2deg()
            if path is not None:
                reprojection = reprojection_errors(
                    group, points, reference_cameras[index], dimensions[index]
                )
                if reprojection is not None:
                    core = torch.stack([view.ranking_features for view, _ in group])
                    costs = torch.stack([cost for _, cost in group])
                    extra = torch.stack(
                        (
                            costs,
                            spatial.nan_to_num(neginf=0),
                            counts / expected_shape[0],
                            spatial.isfinite().float(),
                        ),
                        -1,
                    )
                    features.append(
                        (
                            torch.cat((core, extra), -1).cpu().numpy(),
                            errors.cpu().numpy(),
                            reprojection.cpu().numpy(),
                        )
                    )
            rows.append(
                {
                    "photo_index": index,
                    "candidates": len(group),
                    "scored_candidates": int((counts >= 12).sum()),
                    "degrees": [float(errors[c]) for c in choices]
                    + [float(errors.min())],
                }
            )
        validation.append({"asset": name, "photos": rows})
        if path is not None:
            save_candidates(path, features)
        if len(validation) % 5 == 0:
            print(
                json.dumps({"new_assets": len(validation), "expected": len(inputs)}),
                flush=True,
            )

    if args.split == "train":
        write_json(
            args.output,
            {
                "new_assets": len(validation),
                "expected_assets": len(inputs),
                "split": "train",
            },
        )
        return

    errors = np.asarray([r["degrees"] for row in validation for r in row["photos"]])
    if not len(errors):
        raise ValueError("no usable candidate sets")
    groups = [
        np.asarray([r["degrees"] for r in row["photos"]])
        for row in validation
        if row["photos"]
    ]
    means = np.stack([group.mean(axis=0) for group in groups])
    rng = np.random.default_rng(47255)
    idx = rng.integers(len(means), size=(4000, len(means)))
    delta = means - means[:, :1]
    ci = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975], axis=0)
    report = {
        "assets": len(validation),
        "assets_with_shortlists": len(groups),
        "accepted_photos": len(errors),
        "total_photos": 8 * len(validation),
        "geometry_sha256": file_digest(args.geometry),
        "methods": {
            method: {
                "mean_degrees": float(means[:, i].mean()),
                "photos_within_30_degrees": int((errors[:, i] <= 30).sum()),
                "paired_delta_ci95": ci[:, i].tolist(),
            }
            for i, method in enumerate(METHODS)
        },
        "rows": validation,
    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
