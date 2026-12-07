"""Compare coarse color visibility with first hits on the exported mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from compare_baked_material_reports import COVERAGE, read_report
from diagnose_baked_color_correspondence import color_error
from evaluate import baked_surface_samples, reference_material_surface
from projected_color import blend_projected_colors
from reconstruct_with_codec import CodecReconstruction
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.camera import camera_origins, camera_targets
from shiyan.three_d.data import image_tensor, render_views, write_json
from shiyan.three_d.model import text_tokens


METHODS = ("baked", "prior", "coarse_visibility", "mesh_visibility")


def first_hit_mask(mesh, points, origin, tolerance=0.005):
    mask = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 1024):
        segment = points[start : start + 1024]
        rays = segment - origin
        locations, indices, _ = mesh.ray.intersects_location(
            np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
        )
        mask[start + indices] = (
            np.linalg.norm(locations - segment[indices], axis=-1) <= tolerance
        )
    return mask


def observation_headroom(observed, support, cameras, exact, truth):
    """Measure photo colors that the prior-dependent weighting can suppress."""
    expected = torch.as_tensor(linear_to_srgb(truth), device=observed.device)
    projected = torch.as_tensor(linear_to_srgb(exact), device=observed.device)
    fallback = (projected - expected).abs().mean(dim=-1) * 255
    weight_sum = support.sum(dim=0)
    average = (observed * support).sum(dim=0) / weight_sum.clamp_min(1e-6)
    valid = weight_sum[:, 0] > 0
    average_error = (average - expected).abs().mean(dim=-1) * 255
    available = (observed - expected).abs().mean(dim=-1) * 255
    best = torch.cat(
        (fallback[None], available.masked_fill(support[..., 0] <= 0, torch.inf)), dim=0
    ).amin(dim=0)

    pair_color = projected
    pair_weight = support.new_zeros((len(projected), 1))
    if len(cameras) >= 2:
        directions = torch.nn.functional.normalize(camera_origins(cameras), dim=-1)
        pairs = torch.triu(directions @ directions.T < 0.94, diagonal=1).nonzero()
        for left, right in pairs.tolist():
            weights = torch.minimum(support[left], support[right])
            difference = (
                (observed[left] - observed[right]).abs().mean(dim=-1, keepdim=True)
            )
            confidence = (
                weights * (weights >= 0.10) * (1 - difference / 0.08).clamp_min(0)
            )
            estimate = (
                observed[left] * support[left] + observed[right] * support[right]
            ) / (support[left] + support[right]).clamp_min(1e-6)
            pair_color = torch.where(confidence > pair_weight, estimate, pair_color)
            pair_weight = torch.maximum(pair_weight, confidence)
    pair_error = (pair_color - expected).abs().mean(dim=-1) * 255
    return {
        "supported_points": int(valid.sum()),
        "agreeing_pair_points": int((pair_weight > 0).sum()),
        "base_mae": float(fallback.mean()),
        "raw_average_mae": float(torch.where(valid, average_error, fallback).mean()),
        "agreeing_pair_mae": float(pair_error.mean()),
        "oracle_available_mae": float(best.mean()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "bakes", "calibration", "albedo", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-cameras", action="store_true")
    parser.add_argument("--photo-evidence-headroom", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not trimesh.ray.has_embree:
        parser.error("use a fresh report path and the Embree-backed intersector")
    report, archived, names = read_report(args.bakes / "metrics.json")
    variant = "projected-base-color"
    manifest_bytes = (args.dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    preparation = json.loads((args.dataset / "preparation.json").read_text())
    sources = {row["digest"]: Path(row["path"]) for row in preparation["sources"]}
    entries = [
        (index, row["digest"])
        for index, row in enumerate(manifest["assets"])
        if row["split"] == "val"
    ]
    if (
        len(entries) != 50
        or variant not in names
        or report["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
        or report["views"] != 8
    ):
        raise ValueError("Expected the same 50 baked validation meshes")
    settings = (
        manifest["image_size"],
        report["render_views"],
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    order = report["render_order"]
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.12)
    model = (
        CodecReconstruction(
            Path(report["geometry"]),
            Path(report["appearance"]),
            args.calibration,
            native_albedo_checkpoint=args.albedo,
        )
        .to(device)
        .eval()
    )
    tokens = text_tokens("", model.config.text_bytes)[None].to(device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    present = torch.ones((1, 8), dtype=torch.bool, device=device)
    rows = []
    for index, digest in entries:
        source = sources[digest]
        asset = Asset(source)
        label = f"{source.stem}-{digest[:8]}"
        path = args.bakes / variant / f"{label}.glb"
        reference, material = reference_material_surface(asset, 28104 + index)
        (baked,), distance, projected = baked_surface_samples(
            [path], reference.astype(np.float32)
        )
        matched = distance <= 0.025
        truth = material[matched, :3]
        measured_bake = color_error(baked[matched], truth).mean()
        expected = archived[label][variant]
        if (
            abs(measured_bake - expected["baked_srgb_mae_255_on_matches"]) > 1e-4
            or abs(matched.mean() - expected[COVERAGE]) > 1e-12
        ):
            raise ValueError(f"Could not reproduce archived texture for {label}")
        images, _, dim, cameras = render_views(
            asset, np.random.default_rng([38624, int(digest[:8], 16)]), *settings
        )
        images = torch.stack([image_tensor(images[i]) for i in order])[None].to(device)
        encoded_cameras = None
        if args.reference_cameras:
            encoded_cameras = camera_targets(
                torch.as_tensor(cameras[order], dtype=torch.float32),
                torch.from_numpy(dim[order]),
            ).to(device)
        field = model.encode(
            images, present, tokens, absent, projection_directions=encoded_cameras
        )
        query = torch.from_numpy(projected[matched]).to(device)[None]
        prior = model.material_prior(field, query)
        views = field.projected_views
        mesh = trimesh.load_scene(path, process=False).to_geometry()
        actual = torch.as_tensor(
            np.asarray(
                [
                    first_hit_mask(
                        mesh,
                        projected[matched],
                        camera_origins(view.camera)[0].cpu().numpy(),
                    )
                    for view in views
                ],
                dtype=bool,
            ).reshape(len(views), len(truth)),
            device=device,
        )
        coarse = blend_projected_colors(prior, query, views, field.volume)
        exact = blend_projected_colors(
            prior, query, views, field.volume, surface_visibility=actual
        )
        values = [float(measured_bake)] + [
            float(color_error(prediction[0, :, :3].cpu().numpy(), truth).mean())
            for prediction in (prior, coarse, exact)
        ]
        rows.append(
            {
                "asset": label,
                "matched_points": int(matched.sum()),
                "matched_coverage": float(matched.mean()),
                "mesh_visible_coverage": float(actual.any(0).float().mean().item()),
                "views_with_projection": len(views),
                "srgb_mae_on_matches": values,
            }
        )
        if args.photo_evidence_headroom:
            observed, support = blend_projected_colors(
                prior,
                query,
                views,
                field.volume,
                surface_visibility=actual,
                return_raw_observations=True,
            )
            cameras = (
                torch.cat([view.camera for view in views])
                if views
                else query.new_empty((0, 7))
            )
            rows[-1]["photo_evidence"] = observation_headroom(
                observed, support, cameras, exact[0, :, :3].cpu().numpy(), truth
            )
        if len(rows) % 5 == 0:
            print(json.dumps({"assets": len(rows)}), flush=True)
    scores = np.array([row["srgb_mae_on_matches"] for row in rows])
    delta = scores[:, -1] - scores[:, -2]
    sample = np.random.default_rng(6834).integers(len(rows), size=(4000, len(rows)))
    output = {
        "assets": len(rows),
        "existing_bakes": str(args.bakes),
        "reference_cameras_for_projection": args.reference_cameras,
        "score_names": METHODS,
        "mean_srgb_mae": dict(zip(METHODS, scores.mean(0).tolist(), strict=True)),
        "mesh_minus_coarse_paired_ci95": np.quantile(
            delta[sample].mean(1), (0.025, 0.975)
        ).tolist(),
        "improved_assets": int((delta < 0).sum()),
        "rows": rows,
    }
    if args.photo_evidence_headroom:
        evidence = [row["photo_evidence"] for row in rows]
        baseline = np.array([row["base_mae"] for row in evidence])
        output["photo_evidence"] = {
            "supported_points": sum(row["supported_points"] for row in evidence),
            "agreeing_pair_points": sum(
                row["agreeing_pair_points"] for row in evidence
            ),
            "metrics": {},
        }
        for name in ("raw_average_mae", "agreeing_pair_mae", "oracle_available_mae"):
            estimates = np.array([row[name] for row in evidence])
            delta = estimates - baseline
            output["photo_evidence"]["metrics"][name] = {
                "paired_mae": [float(baseline.mean()), float(estimates.mean())],
                "paired_delta_ci95": np.quantile(
                    delta[sample].mean(1), (0.025, 0.975)
                ).tolist(),
            }
    write_json(args.output, output)


if __name__ == "__main__":
    main()
