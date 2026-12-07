"""Measure OBJ mesh occupancy on the exact photo and probe split of a field report."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import StringIO
import json
import multiprocessing
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from fixed_view_rerenders import render_fixed_views

from evaluate import (
    REFERENCE_UNIFORM_POINT_COUNT,
    occupancy_iou,
    reference_uniform_points,
)
from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from reconstruct_with_codec import load_geometry_thresholds
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
    sample_volume_logits,
)
from shiyan.three_d.assets import (
    Asset,
    CONTAINMENT_METHOD,
    stable_mesh_contains,
    weld_solid,
)
from shiyan.three_d.data import (
    file_digest,
    image_tensor,
    render_views,
    write_json,
)
from shiyan.three_d.export import extract_mesh, extract_refined_marching_mesh
from shiyan.three_d.mesh_head import (
    deformed_tetrahedral_coordinates,
    extract_learned_mesh,
    mesh_head_from_checkpoint,
    resize_lattice,
)
from native_codec import decode_geometry


def contains_in_batches(mesh, points):
    if len(points) <= REFERENCE_UNIFORM_POINT_COUNT:
        return stable_mesh_contains(mesh, points)
    return np.concatenate(
        [
            stable_mesh_contains(
                mesh, points[start : start + REFERENCE_UNIFORM_POINT_COUNT]
            )
            for start in range(0, len(points), REFERENCE_UNIFORM_POINT_COUNT)
        ]
    )


DEFAULT_UNIFORM_PROBE_SEED = 28104


def input_and_truth(
    job, *, probe_seed=DEFAULT_UNIFORM_PROBE_SEED, score_ray_gaps=False
):
    (
        index,
        digest,
        source,
        settings,
        camera_options,
        measure_normals,
        probe_count,
        fixed_views,
    ) = job
    reference = Asset(source)
    points = reference_uniform_points(
        np.random.default_rng(probe_seed + index), probe_count
    )
    if fixed_views is None:
        images, _, dimensions, cameras = render_views(
            reference,
            np.random.default_rng([38624, int(digest[:8], 16)]),
            *settings,
            **camera_options,
        )
        order = np.random.default_rng(114).permutation(8)
        images, dimensions, cameras = images[order], dimensions[order], cameras[order]
    else:
        prepared, indices, rerender = fixed_views
        with np.load(prepared, allow_pickle=False) as cache:
            if rerender or score_ray_gaps:
                cameras = cache["view_cameras"][indices]
                dimensions = cache["view_dimensions"][indices]
            if not rerender:
                images = cache["images"][indices]
        if rerender:
            rng = np.random.default_rng([95370, int(digest[:8], 16)])
            images = render_fixed_views(
                reference, cameras, dimensions, settings[0], rng
            )
    surface = None
    if measure_normals:
        sampled, faces = trimesh.sample.sample_surface(
            reference.solid, 4096, seed=57214 + index
        )
        surface = (sampled, reference.solid.face_normals[faces])
    result = images, points, contains_in_batches(reference.solid, points), surface
    if score_ray_gaps:
        from prepare_photo_ray_gaps import label_view

        rng = np.random.default_rng([19274, int(digest[:8], 16)])
        gap_rows = []
        for dim, camera in zip(dimensions, cameras, strict=True):
            gaps, pixels, _ = label_view(
                reference.solid, dim, camera, settings[0], 16, 32, rng
            )
            gap_rows.append(gaps[pixels >= 0].astype(np.float32))
        result += (np.concatenate(gap_rows),)
    return result


def audit_inputs(job, *, probe_seed, compare_original_probes, score_ray_gaps=False):
    inputs = input_and_truth(job, probe_seed=probe_seed, score_ray_gaps=score_ray_gaps)
    if not score_ray_gaps:
        inputs += (None,)
    if not compare_original_probes:
        return (*inputs, ())
    index, _, source, *_ = job
    points = reference_uniform_points(
        np.random.default_rng(DEFAULT_UNIFORM_PROBE_SEED + index), 262144
    )
    labels = contains_in_batches(Asset(source).solid, points)
    return (
        *inputs,
        (
            ("original-262144", points, labels),
            ("original-65536", points[:65536], labels[:65536]),
        ),
    )


class GridField:
    def __init__(self, mesh_head=None, lattice_control=None, *, compact=False):
        self.mesh_head = mesh_head
        self.lattice_control = lattice_control
        self.compact = compact

    def sdf(self, field, points):
        return -0.02 * sample_volume_logits(field.volume, points)

    def surface_mesh(self, field, resolution):
        if self.mesh_head is not None:
            return extract_learned_mesh(
                self.mesh_head,
                field.volume,
                resolution,
                lattice_control=self.lattice_control,
                compact=self.compact,
                detail=getattr(field, "mesh_detail", None),
            )
        return None


def surface_alignment(mesh, sampled, reference_normals):
    angles, matched = [], []
    for start in range(0, len(sampled), 128):
        _, distance, faces = mesh.nearest.on_surface(sampled[start : start + 128])
        expected = reference_normals[start : start + len(faces)]
        cosine = (mesh.face_normals[faces] * expected).sum(axis=-1)
        angles.append(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
        matched.append(distance <= 0.025)
    angles, matched = np.concatenate(angles), np.concatenate(matched)
    return {
        "surface_normal_matched_fraction": float(matched.mean()),
        "surface_normal_mean_degrees": float(angles[matched].mean())
        if matched.any()
        else None,
        "surface_fraction_within_0_025_and_15_degrees": float(
            (matched & (angles <= 15)).mean()
        ),
    }


def occupancy_counts(predicted, expected):
    return {
        "predicted": int(predicted.sum()),
        "reference": int(expected.sum()),
        "intersection": int((predicted & expected).sum()),
    }


def lattice_occupancy(lattice, points):
    return (
        torch.cat(
            [
                sample_mesh_lattice(lattice, group) > 0
                for group in points.split(32768, dim=1)
            ],
            dim=1,
        )[0]
        .cpu()
        .numpy()
    )


def probe_score(predicted, truth):
    return {
        "iou": occupancy_iou(predicted, truth),
        "occupancy": occupancy_counts(predicted, truth),
    }


@torch.no_grad()
def metric_offset_ceiling(head, volume, lattice, detail, points, truth):
    """Allow every probe its best sign within the exact corner value ranges."""
    scalars, displacement = lattice
    corners, weights = deformed_tetrahedral_coordinates(
        displacement, points, shape=scalars.shape[-3:]
    )
    endpoints = []
    try:
        for sign in (-1, 1):
            # With zero kernels this saturates every bounded correction at once.
            head.metric_offset.bias.fill_(100 * sign)
            ends, offsets = head.refined_lattice(
                volume, scalars.shape[-3:], detail=detail
            )
            if not torch.equal(offsets, displacement):
                raise ValueError("Scalar offset changed the tetrahedron coordinates")
            endpoints.append(ends.flatten(1).gather(1, corners.flatten(1)))
            del ends, offsets
    finally:
        head.metric_offset.bias.zero_()
    lower, upper = (end.reshape_as(weights) * weights for end in endpoints)
    # The deformed sampler can use negative weights near a tetrahedron boundary.
    minimum = torch.minimum(lower, upper).sum(-1)[0].cpu().numpy()
    maximum = torch.maximum(lower, upper).sum(-1)[0].cpu().numpy()
    if not (np.isfinite(minimum).all() and np.isfinite(maximum).all()):
        raise ValueError("Nonfinite tetrahedron occupancy interval")
    optimistic = np.where(truth, maximum >= -1e-6, minimum > 1e-6)
    return {
        **probe_score(optimistic, truth),
        "ambiguous_probes": int(((minimum <= 1e-6) & (maximum >= -1e-6)).sum()),
        "probes": len(truth),
    }


def lattice_stage_scores(mesh_head, volume, resolution, lattice, coordinates, truth):
    bounds = lattice[2] if len(lattice) == 3 else None
    refine, offsets = lattice[:2]
    raw = mesh_head.close_lattice(
        resize_lattice(volume, resolution, bounds=bounds)[:, 0], bounds=bounds
    )
    fixed = torch.zeros_like(offsets)
    return {
        name: probe_score(
            lattice_occupancy((values, fixed, bounds), coordinates), truth
        )
        for name, values in (("raw_lattice", raw), ("refined_scalar", refine))
    }


def load_probe_controls(paths, count, manifest_digest, train_digests):
    controls = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            seed = str(archive["probe_seed"].item())
            points, occupied = archive["points"], archive["occupied"]
            digests = archive["digests"].tolist()
            if (
                seed in controls
                or archive["manifest_sha256"].item() != manifest_digest
                or archive["reference_containment"].item() != CONTAINMENT_METHOD
                or not archive["uniform_only"].item()
                or points.ndim != 2
                or points.shape[1] != 3
                or len(points) < count
                or occupied.dtype != np.bool_
                or occupied.shape != (len(digests), len(points))
                or len(digests) != len(train_digests)
                or set(digests) != train_digests
            ):
                raise ValueError(f"incompatible training probe archive: {path}")
            selected = points[-count:].copy()
            if not np.isfinite(selected).all() or (np.abs(selected) > 1).any():
                raise ValueError(f"invalid training probe coordinates: {path}")
            labels = dict(zip(digests, occupied[:, -count:].copy(), strict=True))
            controls[seed] = (path, selected, labels)
    return controls


def occupancy_error_bands(reference, points, occupied, expected, widths):
    missing = expected & ~occupied
    extra = occupied & ~expected
    wrong = missing | extra
    incorrect = points[wrong]
    distances = np.empty(len(incorrect))
    for start in range(0, len(incorrect), 128):
        stop = start + 128
        distances[start:stop] = reference.nearest.on_surface(incorrect[start:stop])[1]
    real = int(expected.sum())
    false_negative = int(missing.sum())
    false_positive = int(extra.sum())
    bands = []
    for width in widths:
        close = distances <= width
        inside_missed = int((close & missing[wrong]).sum())
        outside_added = int((close & extra[wrong]).sum())
        remaining_extra = false_positive - outside_added
        corrected_intersection = real - false_negative + inside_missed
        bands.append(
            {
                "width": width,
                "missing_inside_band": inside_missed,
                "extra_inside_band": outside_added,
                "iou_if_band_corrected": corrected_intersection
                / (real + remaining_extra)
                if real + remaining_extra
                else None,
            }
        )
    return {"missing": false_negative, "extra": false_positive, "bands": bands}


def measure_obj(
    vertices,
    faces,
    points,
    expected,
    surface=None,
    output=None,
    bands=None,
    paired_probe_count=None,
    probe_controls=(),
    gap_points=None,
):
    source = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    # In-memory audits derive normals from the reloaded faces when needed.
    obj = trimesh.exchange.obj.export_obj(
        source, include_normals=output is not None, include_texture=False
    )
    mesh = weld_solid(trimesh.load_mesh(StringIO(obj), file_type="obj", process=False))
    occupied = contains_in_batches(mesh, points) if mesh.is_watertight else None
    standard = slice(REFERENCE_UNIFORM_POINT_COUNT)
    result = {
        "triangles": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "mesh_iou": occupancy_iou(occupied[standard], expected[standard])
        if occupied is not None
        else None,
        "mesh_occupancy": occupancy_counts(occupied[standard], expected[standard])
        if occupied is not None
        else None,
    }
    if len(points) > REFERENCE_UNIFORM_POINT_COUNT:
        result["dense_mesh_iou"] = (
            occupancy_iou(occupied, expected) if occupied is not None else None
        )
        result["dense_mesh_occupancy"] = (
            occupancy_counts(occupied, expected) if occupied is not None else None
        )
    if paired_probe_count is not None:
        subset = slice(paired_probe_count)
        result["paired_mesh_iou"] = (
            occupancy_iou(occupied[subset], expected[subset])
            if occupied is not None
            else None
        )
        result["paired_mesh_occupancy"] = (
            occupancy_counts(occupied[subset], expected[subset])
            if occupied is not None
            else None
        )
    if probe_controls and occupied is not None:
        result["probe_control_scores"] = {}
        for seed, xyz, labels in probe_controls:
            predicted = contains_in_batches(mesh, xyz)
            result["probe_control_scores"][seed] = {
                "iou": occupancy_iou(predicted, labels),
                "occupancy": occupancy_counts(predicted, labels),
            }
    if output is not None:
        output.write_text(obj, encoding="utf-8")
        result["obj_path"] = str(output)
    if surface is not None:
        result.update(surface_alignment(mesh, *surface))
    if bands is not None and occupied is not None:
        source, widths = bands
        result["occupancy_error_bands"] = occupancy_error_bands(
            Asset(source).solid, points, occupied, expected, widths
        )
    if gap_points is not None and occupied is not None:
        signed = gap_points[:, (0, 2, 3, 4, 6), :]
        gap_inside = contains_in_batches(mesh, signed.reshape(-1, 3)).reshape(-1, 5)
        retained = gap_inside[:, (0, 4)]
        free = ~gap_inside[:, 1:4]
        result["photo_ray_gaps"] = {
            "gaps": len(gap_points),
            "interior_empty_correct": int(free.sum()),
            "adjacent_solid_correct": int(retained.sum()),
            "whole_gap_correct": int((free.all(axis=1) & retained.all(axis=1)).sum()),
        }
    return result


def passes_all_views(results, score_key):
    return all(
        value.get(score_key) is not None
        and value[score_key] >= (0.7 if value["views"] == 1 else 0.9)
        for value in results
    )


def summarize(rows, counts, measure_mesh):
    summary = {}
    for position, count in enumerate(counts):
        all_results = [row["results"][position] for row in rows]
        valid = [entry for entry in all_results if entry["mesh_iou"] is not None]
        target = 0.7 if count == 1 else 0.9
        differences = [abs(entry["field_iou"] - entry["mesh_iou"]) for entry in valid]
        summary[str(count)] = {
            "mesh_scored": len(valid),
            "mean_mesh_iou_invalid_as_zero": sum(entry["mesh_iou"] for entry in valid)
            / len(all_results)
            if measure_mesh
            else None,
            "mean_field_iou": sum(entry["field_iou"] or 0 for entry in all_results)
            / len(all_results),
            "mean_absolute_iou_delta": mean(differences) if differences else None,
            "max_absolute_iou_delta": max(differences, default=None),
            "max_replayed_field_delta": max(
                (
                    abs(entry["field_iou"] - entry["replayed_field_iou"])
                    for entry in valid
                    if entry["field_iou"] is not None
                    and entry["replayed_field_iou"] is not None
                ),
                default=None,
            ),
            "mesh_meeting_target": sum(entry["mesh_iou"] >= target for entry in valid),
            "field_mesh_threshold_disagreements": sum(
                (entry["field_iou"] >= target) != (entry["mesh_iou"] >= target)
                for entry in valid
            ),
        }
        if any("surface_normal_mean_degrees" in row for row in valid):
            for key in (
                "surface_normal_matched_fraction",
                "surface_normal_mean_degrees",
                "surface_fraction_within_0_025_and_15_degrees",
            ):
                values = [row[key] for row in valid if row.get(key) is not None]
                summary[str(count)][key] = mean(values) if values else None
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--report", type=Path)
    source_group.add_argument("--fixed-training-checkpoint", type=Path)
    parser.add_argument("--geometry-calibration", type=Path)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-output", type=Path)
    parser.add_argument("--mesh-directory", type=Path)
    mesh_sizes = parser.add_mutually_exclusive_group()
    mesh_sizes.add_argument("--resolution", type=int, default=128)
    mesh_sizes.add_argument("--resolution-xyz", type=int, nargs=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.24)
    parser.add_argument("--mesh-coarse-displacement", action="store_true", default=None)
    parser.add_argument(
        "--mesh-refinement-resolution",
        type=int,
        help="Run the learned mesh refinement at this resolution before sampling its corrections on the export lattice",
    )
    parser.add_argument("--dense-probe-count", type=int)
    parser.add_argument(
        "--uniform-probe-seed", type=int, default=DEFAULT_UNIFORM_PROBE_SEED
    )
    parser.add_argument("--paired-probe-count", type=int)
    parser.add_argument("--compare-original-probes", action="store_true")
    parser.add_argument(
        "--probe-control",
        type=Path,
        action="append",
        default=[],
        help="Also score the last dense-probe-count points of this training archive",
    )
    parser.add_argument("--error-band-widths", type=float, nargs="+")
    parser.add_argument("--only-field-passes", action="store_true")
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--surface-normals", action="store_true")
    parser.add_argument("--score-ray-gaps", action="store_true")
    parser.add_argument("--view-counts", type=int, nargs="+", choices=range(1, 9))
    parser.add_argument("--field-only", action="store_true")
    parser.add_argument(
        "--lattice-only",
        action="store_true",
        help="Diagnose deformed tetrahedral occupancy without exporting a mesh",
    )
    parser.add_argument("--lattice-stage-breakdown", action="store_true")
    parser.add_argument("--metric-offset-ceiling", action="store_true")
    patch_ablation = parser.add_mutually_exclusive_group()
    patch_ablation.add_argument("--ablate-patch-residual", action="store_true")
    patch_ablation.add_argument(
        "--ablate-patch-field",
        action="store_true",
        help="Disable only the direct patch occupancy field after encoding",
    )
    parser.add_argument(
        "--patch-field-scales",
        type=float,
        nargs="+",
        help="Compare strengths of the learned direct correction on the same probes",
    )
    parser.add_argument("--lattice-head-checkpoint", type=Path)
    mesh_controls = parser.add_mutually_exclusive_group()
    mesh_controls.add_argument(
        "--marching-cubes-control",
        action="store_true",
        help="Extract the same checkpoint's unrefined occupancy grid with Marching Cubes",
    )
    mesh_controls.add_argument(
        "--tetrahedra-control",
        choices=("raw", "refined-field"),
        help="Use a fixed lattice with either raw or refined scalar values",
    )
    mesh_controls.add_argument("--marching-refined-field", action="store_true")
    parser.add_argument("--rerender-fixed-cameras", action="store_true")
    args = parser.parse_args()
    sizes = args.resolution_xyz or (args.resolution,) * 3
    resolution = tuple(sizes) if args.resolution_xyz else args.resolution
    if args.workers < 1 or min(sizes) < 8 or args.output.exists():
        parser.error(
            "choose positive workers, a valid mesh resolution, and a new output"
        )
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("GPU memory fraction must be in (0, 1]")
    if args.mesh_refinement_resolution is not None and (
        args.mesh_refinement_resolution < 8
        or args.marching_cubes_control
        or args.tetrahedra_control == "raw"
        or args.field_only
    ):
        parser.error(
            "mesh refinement requires a learned mesh field and resolution of at least eight"
        )
    if args.lattice_only and (
        args.field_only
        or args.mesh_directory
        or args.surface_normals
        or args.error_band_widths
        or args.marching_cubes_control
        or args.marching_refined_field
        or args.tetrahedra_control is not None
    ):
        parser.error(
            "lattice diagnostics require learned tetrahedra and compatible scoring options"
        )
    if args.progress_output and (
        args.progress_output.exists()
        or args.progress_output.resolve() == args.output.resolve()
    ):
        parser.error("use a new progress file separate from the final report")

    counts = tuple(sorted(set(args.view_counts or range(1, 9))))
    fixed = args.fixed_training_checkpoint is not None
    if args.uniform_probe_seed != DEFAULT_UNIFORM_PROBE_SEED and (
        not fixed or args.uniform_probe_seed < 0
    ):
        parser.error(
            "an alternate uniform probe seed needs a fixed checkpoint and a nonnegative seed"
        )
    if args.compare_original_probes and (
        args.uniform_probe_seed == DEFAULT_UNIFORM_PROBE_SEED or args.field_only
    ):
        parser.error(
            "comparing the original probes requires a different seed and a mesh field"
        )
    if (
        args.dense_probe_count is not None
        and args.dense_probe_count <= REFERENCE_UNIFORM_POINT_COUNT
    ):
        parser.error("dense probes must extend the standard uniform probe set")
    if args.paired_probe_count is not None and not (
        not args.field_only
        and args.dense_probe_count is not None
        and REFERENCE_UNIFORM_POINT_COUNT
        < args.paired_probe_count
        < args.dense_probe_count
    ):
        parser.error(
            "paired probes need a count between standard and dense geometry probes"
        )
    if args.probe_control and (
        not fixed or args.field_only or args.dense_probe_count is None
    ):
        parser.error(
            "probe controls require a fixed-training OBJ audit with dense probes"
        )
    if args.field_only and (not fixed or args.surface_normals):
        parser.error(
            "--field-only requires fixed training inputs without surface normals"
        )
    if args.score_ray_gaps and (args.field_only or args.lattice_only):
        parser.error("photo ray gap scoring requires exported meshes")
    if args.lattice_stage_breakdown and not args.lattice_only:
        parser.error("lattice stage breakdown requires --lattice-only")
    if args.metric_offset_ceiling and (
        not args.lattice_only or args.lattice_head_checkpoint
    ):
        parser.error("offset ceiling requires --lattice-only and the original head")
    ablate_patch = args.ablate_patch_residual or args.ablate_patch_field
    if ablate_patch and not (args.field_only or args.lattice_only):
        parser.error("patch ablation requires a field or lattice audit")
    if args.patch_field_scales and (
        not args.ablate_patch_field
        or any(not np.isfinite(s) or s < 0 for s in args.patch_field_scales)
        or len(set(args.patch_field_scales)) != len(args.patch_field_scales)
    ):
        parser.error(
            "patch scale scoring requires direct ablation and distinct nonnegative scales"
        )
    if args.lattice_head_checkpoint and not args.lattice_only:
        parser.error("alternate mesh head checkpoints are for lattice diagnostics")
    if args.error_band_widths and (
        args.field_only
        or any(not np.isfinite(width) or width <= 0 for width in args.error_band_widths)
        or args.error_band_widths != sorted(set(args.error_band_widths))
    ):
        parser.error(
            "error bands require mesh output and strictly increasing positive widths"
        )
    if args.mesh_directory is not None and (
        args.field_only or args.mesh_directory.exists()
    ):
        parser.error("--mesh-directory requires mesh output and a new directory")
    if args.rerender_fixed_cameras and not args.field_only:
        parser.error(
            "--rerender-fixed-cameras requires the fixed-input field diagnostic"
        )
    mesh_control = (
        args.marching_cubes_control
        or args.tetrahedra_control is not None
        or args.marching_refined_field
    )
    if args.mesh_coarse_displacement and (mesh_control or args.field_only):
        parser.error("coarse displacement requires learned tetrahedral mesh output")
    if mesh_control and args.field_only:
        parser.error("mesh controls require mesh output")
    if args.resolution_xyz and (
        args.marching_cubes_control or args.marching_refined_field or args.field_only
    ):
        parser.error("rectangular resolution requires tetrahedral mesh output")
    if fixed:
        if args.split != "train" or args.only_field_passes:
            parser.error(
                "fixed training audit measures the train split before score filtering"
            )
        baseline = {}
        by_asset = None
    else:
        baseline = json.loads(args.report.read_text())
        if (
            baseline["view_source"] != "held-out"
            or baseline["reference_containment"] != CONTAINMENT_METHOD
            or baseline.get("reference_cameras")
        ):
            parser.error("use a held-out codec report on the current probes")
        by_asset = {
            row["asset"]: row["results"]
            for row in baseline["assets"]
            if row["split"] == args.split
        }
        if not by_asset or any(
            [entry["views"] for entry in results] != list(range(1, 9))
            for results in by_asset.values()
        ):
            parser.error("the split needs a complete 1–8 view report")
    expected_calibration = (
        args.geometry_calibration.name if args.geometry_calibration else None
    )
    if not fixed and baseline.get("geometry_calibration") != expected_calibration:
        parser.error("provide the same geometry calibration used by the field report")
    requested = set(args.asset)
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    controls = (
        load_probe_controls(
            args.probe_control,
            args.dense_probe_count,
            file_digest(manifest_path),
            {row["digest"] for row in manifest["assets"] if row["split"] == "train"},
        )
        if args.probe_control
        else {}
    )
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
    camera_options = {}
    if baseline.get("held_out_elevation_degrees") is not None:
        camera_options["elevation_range"] = np.deg2rad(
            baseline["held_out_elevation_degrees"]
        )
    selected = []
    matched = set()
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != args.split:
            continue
        source = sources[row["digest"]]
        if source.stem in matched or (
            by_asset is not None and source.stem not in by_asset
        ):
            parser.error("the asset report and dataset split must map one to one")
        fixed_views = (
            (
                args.dataset / row["file"],
                fixed_training_view_indices(
                    len(matched), fixed_training_view_pool(manifest)
                ),
                args.rerender_fixed_cameras,
            )
            if fixed
            else None
        )
        matched.add(source.stem)
        expected = by_asset[source.stem] if by_asset is not None else None
        if (not requested or source.stem in requested) and (
            not args.only_field_passes or passes_all_views(expected, "uniform_iou")
        ):
            job = (
                index,
                row["digest"],
                source,
                settings,
                camera_options,
                args.surface_normals,
                args.dense_probe_count or REFERENCE_UNIFORM_POINT_COUNT,
                fixed_views,
            )
            selected.append((job, expected))
    if (
        (by_asset is not None and matched != set(by_asset))
        or not selected
        or requested - matched
    ):
        parser.error("no eligible assets or report assets missing from the dataset")

    checkpoint = args.fixed_training_checkpoint or Path(
        baseline["geometry_checkpoint_path"]
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        mesh_control
        or args.resolution_xyz
        or args.mesh_coarse_displacement
        or args.mesh_refinement_resolution is not None
        or args.lattice_only
    ) and state.get("mesh_head") is None:
        parser.error("mesh controls and rectangular resolution require a mesh head")
    training_manifest = state.get("fixed_training_examples")
    if (
        fixed
        and training_manifest is not None
        and training_manifest != file_digest(manifest_path)
    ):
        parser.error("the fixed checkpoint training manifest must match this dataset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    thresholds = load_geometry_thresholds(args.geometry_calibration, checkpoint)
    if thresholds is not None:
        thresholds = thresholds.to(device)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    fusion = occupancy_fusion_from_checkpoint(state)
    if fusion is not None:
        if ablate_patch:
            parser.error("patch ablation requires an unfused decoder")
        fusion.to(device).eval()
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    if args.ablate_patch_residual and not state.get("patch_photo_context", False):
        parser.error("patch ablation requires a checkpoint with photo patch context")
    if args.ablate_patch_field and not state.get("patch_field_residual", False):
        parser.error("direct patch field ablation requires a direct patch field")
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    mesh_options = {"coarse_displacement": args.mesh_coarse_displacement}
    if args.mesh_refinement_resolution is not None:
        mesh_options["refinement_resolution"] = args.mesh_refinement_resolution
    mesh_state = state
    if args.lattice_head_checkpoint is not None:
        mesh_state = torch.load(
            args.lattice_head_checkpoint, map_location="cpu", weights_only=True
        )
        if (
            mesh_state.get("mesh_head") is None
            or mesh_state["mesh_head"].keys() != state["mesh_head"].keys()
            or any(
                value.shape != mesh_state["mesh_head"][name].shape
                for name, value in state["mesh_head"].items()
            )
            or any(
                mesh_state.get(option) != state.get(option)
                for option in (
                    "mesh_compact_bounds",
                    "mesh_coarse_displacement",
                    "mesh_thin_axis_bounds",
                    "mesh_surface_normal_offset",
                    "mesh_surface_offset_groups",
                    "mesh_world_logit_z_extent",
                    "mesh_world_logit_surface_band",
                )
            )
        ):
            parser.error(
                "lattice head checkpoint must retain the same mesh head structure and settings"
            )
    mesh_head = (
        None
        if args.marching_cubes_control
        else mesh_head_from_checkpoint(mesh_state, **mesh_options)
    )
    if mesh_head is not None:
        mesh_head.to(device).eval()
    compact = state.get("mesh_compact_bounds", False)
    if args.metric_offset_ceiling:
        if (
            compact
            or mesh_head.metric_offset is not None
            or mesh_head.surface_normal_offset
            or mesh_head.surface_offset_basis is not None
            or mesh_head.world_logit_surface_band is not None
        ):
            parser.error("offset ceiling requires an unshifted original scalar head")
        offset_head = (
            mesh_head_from_checkpoint(mesh_state, metric_offset=True, **mesh_options)
            .to(device)
            .eval()
        )
    grid = GridField(mesh_head, args.tetrahedra_control, compact=compact)
    if args.mesh_directory is not None:
        args.mesh_directory.mkdir(parents=True)
    mp = multiprocessing.get_context("spawn")
    pending = deque()
    rows = []

    def write_progress():
        if args.progress_output is None:
            return
        completed = [
            row
            for row in rows
            if all("mesh_iou" in result for result in row["results"])
        ]
        write_json(
            args.progress_output,
            {
                "geometry_checkpoint": str(checkpoint),
                "manifest_sha256": file_digest(manifest_path),
                "resolution": resolution,
                "view_counts": counts,
                "dense_probe_count": args.dense_probe_count,
                "paired_probe_count": args.paired_probe_count,
                "uniform_probe_seed": args.uniform_probe_seed,
                "compare_original_probes": args.compare_original_probes,
                "expected_assets": len(selected),
                "completed_assets": len(completed),
                "rows": completed,
            },
        )

    with (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=mp) as inputs,
        ProcessPoolExecutor(max_workers=args.workers, mp_context=mp) as measures,
    ):
        read_input = partial(
            audit_inputs,
            probe_seed=args.uniform_probe_seed,
            compare_original_probes=args.compare_original_probes,
            score_ray_gaps=args.score_ray_gaps,
        )
        rendered = inputs.map(read_input, (job for job, _ in selected))
        for (job, expected), (
            photos,
            points,
            truth,
            surface,
            gap_points,
            original_probes,
        ) in zip(selected, rendered, strict=True):
            asset_controls = original_probes + tuple(
                (seed, xyz, labels[job[1]])
                for seed, (_, xyz, labels) in controls.items()
            )
            images = torch.stack([image_tensor(photo) for photo in photos])[None].to(
                device
            )
            coordinates = torch.as_tensor(points, device=device)[None]
            codes = encode_view_prefixes(
                encoder, images, counts, state.get("object_frame", False)
            )
            if args.ablate_patch_residual:
                patch = encoder.patch_refinement
                encoder.patch_refinement = None
                try:
                    ablated = encode_view_prefixes(
                        encoder, images, counts, state.get("object_frame", False)
                    )
                finally:
                    encoder.patch_refinement = patch
            if fusion is not None:
                present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
                singles = decode_single_views(
                    encoder,
                    codec,
                    images,
                    present,
                    center,
                    scale,
                    state.get("object_frame", False),
                )
            results = []
            for count, code in codes.items():
                before = None if expected is None else expected[count - 1]
                standard = slice(REFERENCE_UNIFORM_POINT_COUNT)
                if before is not None and before["uniform_occupancy"][
                    "reference"
                ] != int(truth[standard].sum()):
                    raise ValueError(f"reference geometry mismatch for {job[2].stem}")
                decoded_code = code * scale + center
                volume, mesh_detail = decode_geometry(codec, decoded_code)
                if fusion is not None and count > 1:
                    volume = fusion(volume, singles[:, :count], present[:, :count])
                if thresholds is not None:
                    volume = volume - thresholds[count - 1]
                selected_logits = sample_volume_logits(volume, coordinates)[0]
                selected_sign = selected_logits.cpu().numpy() > 0
                recorded = occupancy_iou(selected_sign[standard], truth[standard])
                record = {
                    "views": count,
                    "field_iou": recorded if before is None else before["uniform_iou"],
                    "replayed_field_iou": recorded,
                    "replayed_field_occupancy": occupancy_counts(
                        selected_sign[standard], truth[standard]
                    ),
                }
                if args.dense_probe_count is not None:
                    record["dense_field_iou"] = occupancy_iou(selected_sign, truth)
                if ablate_patch:
                    if args.ablate_patch_field:
                        ablated_code = decoded_code[:, :32]
                        removed_code = decoded_code[:, 32:]
                    else:
                        ablated_code = ablated[count] * scale + center
                        removed_code = code - ablated[count]
                    ablated_volume, _ = decode_geometry(codec, ablated_code)
                    if thresholds is not None:
                        ablated_volume = ablated_volume - thresholds[count - 1]
                    ablated_logits = sample_volume_logits(ablated_volume, coordinates)[
                        0
                    ]
                    ablated_sign = ablated_logits.cpu().numpy() > 0
                    active, inactive, reference = (
                        selected_sign[standard],
                        ablated_sign[standard],
                        truth[standard],
                    )
                    changed = active != inactive
                    record["patch_ablated_field"] = {
                        **probe_score(inactive, reference),
                        "changed_probes": int(changed.sum()),
                        "latent_rms": float(removed_code.square().mean().sqrt()),
                    }
                    if args.ablate_patch_field:
                        corrected = changed & (active == reference)
                        regressed = changed & ~corrected
                        record["patch_ablated_field"]["transitions"] = {
                            "fixed_missed": int((corrected & reference).sum()),
                            "fixed_excess": int((corrected & ~reference).sum()),
                            "new_missed": int((regressed & reference).sum()),
                            "new_excess": int((regressed & ~reference).sum()),
                        }
                    if args.patch_field_scales:
                        delta = selected_logits[standard] - ablated_logits[standard]
                        record["scaled_patch_fields"] = {}
                        for gain in args.patch_field_scales:
                            if gain == 0:
                                scaled = inactive
                            elif gain == 1:
                                scaled = active
                            else:
                                value = ablated_logits[standard] + gain * delta
                                scaled = value.cpu().numpy() > 0
                            record["scaled_patch_fields"][str(gain)] = probe_score(
                                scaled, reference
                            )
                results.append(record)
                if args.field_only:
                    record["mesh_iou"] = None
                    continue
                if args.lattice_only:
                    bounds = mesh_head.mesh_bounds(volume) if compact else None
                    lattice = mesh_head.refined_lattice(
                        volume, resolution, bounds=bounds, detail=mesh_detail
                    )
                    if bounds is not None:
                        lattice = (*lattice, bounds)
                    occupied = lattice_occupancy(lattice, coordinates)
                    record.update(
                        mesh_iou=None,
                        lattice_score=probe_score(occupied, truth),
                    )
                    if args.lattice_stage_breakdown:
                        record["lattice_stage_scores"] = lattice_stage_scores(
                            mesh_head, volume, resolution, lattice, coordinates, truth
                        )
                    if args.metric_offset_ceiling:
                        record["metric_offset_ceiling"] = metric_offset_ceiling(
                            offset_head,
                            volume,
                            lattice,
                            mesh_detail,
                            coordinates,
                            truth,
                        )
                        if (
                            record["metric_offset_ceiling"]["iou"]
                            < record["lattice_score"]["iou"]
                        ):
                            raise ValueError("Offset ceiling fell below the baseline")
                    if args.paired_probe_count is not None:
                        subset = slice(args.paired_probe_count)
                        record["paired_lattice_score"] = probe_score(
                            occupied[subset], truth[subset]
                        )
                    if asset_controls:
                        record["lattice_probe_control_scores"] = {
                            seed: probe_score(
                                lattice_occupancy(
                                    lattice, torch.as_tensor(xyz, device=device)[None]
                                ),
                                labels,
                            )
                            for seed, xyz, labels in asset_controls
                        }
                    del lattice
                    continue
                try:
                    if args.marching_refined_field:
                        verts, faces = extract_refined_marching_mesh(
                            mesh_head,
                            volume,
                            resolution,
                            compact=compact,
                            detail=mesh_detail,
                        )
                    else:
                        verts, faces = extract_mesh(
                            grid,
                            SimpleNamespace(
                                volume=volume, device=device, mesh_detail=mesh_detail
                            ),
                            resolution,
                            32768,
                        )
                except ValueError as error:
                    record.update(mesh_iou=None, watertight=False, error=str(error))
                    continue
                output = (
                    args.mesh_directory / f"{job[2].stem}-views-{count}.obj"
                    if args.mesh_directory is not None
                    else None
                )
                pending.append(
                    (
                        record,
                        measures.submit(
                            measure_obj,
                            verts,
                            faces,
                            points,
                            truth,
                            surface,
                            output,
                            (job[2], args.error_band_widths)
                            if args.error_band_widths
                            else None,
                            args.paired_probe_count,
                            asset_controls,
                            gap_points,
                        ),
                    )
                )
                if len(pending) >= 2 * args.workers:
                    entry, task = pending.popleft()
                    entry.update(task.result())
            entry = {"asset": job[2].stem, "results": results}
            if fixed:
                entry["prepared_view_indices"] = job[-1][1].tolist()
            rows.append(entry)
            if len(rows) % 5 == 0 or len(rows) == len(selected):
                write_progress()
                print(
                    json.dumps({"extracted": len(rows), "expected": len(selected)}),
                    flush=True,
                )
        for entry, task in pending:
            entry.update(task.result())
    write_progress()

    mesh_extraction = "marching-cubes" if mesh_head is None else "learned-tetrahedra"
    if args.tetrahedra_control:
        mesh_extraction = f"tetrahedra-{args.tetrahedra_control}"
    elif args.marching_refined_field:
        mesh_extraction = "refined-marching-cubes"
    if args.lattice_only:
        mesh_extraction = None
    report = {
        "source_report": str(args.report) if args.report else None,
        "geometry_checkpoint": str(checkpoint),
        "mesh_extraction": mesh_extraction,
        "mesh_compact_bounds": compact,
        "mesh_coarse_displacement": (
            mesh_head.coarse_displacement if mesh_head is not None else False
        ),
        "view_source": "fixed-training" if fixed else "held-out",
        "view_counts": counts,
        "checkpoint_trained_with_fixed_examples": bool(training_manifest),
        "field_only": args.field_only,
        "lattice_only": args.lattice_only,
        "rerendered_fixed_cameras": args.rerender_fixed_cameras,
        "split": args.split,
        "only_field_passes": args.only_field_passes,
        "split_assets": len(matched),
        "audited_assets": len(rows),
        "requested_assets": sorted(requested),
        "surface_normals": args.surface_normals,
        "resolution": resolution,
        "dense_probe_count": args.dense_probe_count,
        "uniform_probe_seed": args.uniform_probe_seed,
        "compare_original_probes": args.compare_original_probes,
        "field_joint": sum(
            passes_all_views(row["results"], "field_iou") for row in rows
        ),
        "mesh_joint": sum(passes_all_views(row["results"], "mesh_iou") for row in rows)
        if not (args.field_only or args.lattice_only)
        else None,
        "summary": summarize(rows, counts, not (args.field_only or args.lattice_only)),
        "rows": rows,
    }
    if args.error_band_widths:
        report["error_band_widths"] = args.error_band_widths
    if args.score_ray_gaps:
        report["photo_ray_gap_grid"] = 16
        report["photo_ray_gap_uses_all_reference_views"] = True
    if controls:
        report["probe_control_archives"] = {
            seed: str(path) for seed, (path, _, _) in controls.items()
        }
    if args.mesh_refinement_resolution is not None:
        report["mesh_refinement_resolution"] = args.mesh_refinement_resolution
    if args.paired_probe_count is not None:
        report["paired_probe_count"] = args.paired_probe_count
    if args.lattice_only:
        report["lattice_mean_iou"] = {
            str(count): mean(row["results"][i]["lattice_score"]["iou"] for row in rows)
            for i, count in enumerate(counts)
        }
        report["lattice_joint"] = sum(
            all(
                (entry["lattice_score"]["iou"] or 0)
                >= (0.7 if entry["views"] == 1 else 0.9)
                for entry in row["results"]
            )
            for row in rows
        )
    if args.lattice_stage_breakdown:
        report["lattice_stage_breakdown"] = True
    if args.lattice_head_checkpoint:
        report["lattice_head_checkpoint"] = str(args.lattice_head_checkpoint)
    if args.metric_offset_ceiling:
        report["metric_offset_ceiling_mean_iou"] = {
            str(count): mean(
                row["results"][i]["metric_offset_ceiling"]["iou"] for row in rows
            )
            for i, count in enumerate(counts)
        }
    if ablate_patch:
        report["patch_ablation"] = {
            str(count): {
                "mean_field_iou": {
                    "ablated": mean(
                        row["results"][i]["patch_ablated_field"]["iou"] for row in rows
                    ),
                    "active": mean(
                        row["results"][i]["replayed_field_iou"] for row in rows
                    ),
                },
                "changed_probes": sum(
                    row["results"][i]["patch_ablated_field"]["changed_probes"]
                    for row in rows
                ),
                "mean_latent_rms": mean(
                    row["results"][i]["patch_ablated_field"]["latent_rms"]
                    for row in rows
                ),
            }
            for i, count in enumerate(counts)
        }
    if args.ablate_patch_field:
        report["patch_ablation_target"] = "direct_occupancy_field"
        for i, count in enumerate(counts):
            samples = [
                row["results"][i]["patch_ablated_field"]["transitions"] for row in rows
            ]
            report["patch_ablation"][str(count)]["transitions"] = {
                key: sum(sample[key] for sample in samples) for key in samples[0]
            }
    if args.patch_field_scales:
        report["patch_field_scale_mean_iou"] = {
            str(count): {
                str(gain): mean(
                    row["results"][index]["scaled_patch_fields"][str(gain)]["iou"]
                    for row in rows
                )
                for gain in args.patch_field_scales
            }
            for index, count in enumerate(counts)
        }
    if not (args.field_only or args.lattice_only):
        for name, probe_count in (
            ("paired_mesh", args.paired_probe_count),
            ("dense_mesh", args.dense_probe_count),
        ):
            if probe_count is None:
                continue
            score_key = f"{name}_iou"
            report[f"{name}_joint"] = sum(
                passes_all_views(row["results"], score_key) for row in rows
            )
            by_view = {}
            for position, count in enumerate(counts):
                values = [row["results"][position].get(score_key) for row in rows]
                valid = [value for value in values if value is not None]
                target = 0.7 if count == 1 else 0.9
                by_view[str(count)] = {
                    "mesh_scored": len(valid),
                    "mean_mesh_iou_invalid_as_zero": sum(valid) / len(values),
                    "mesh_meeting_target": sum(value >= target for value in valid),
                }
            report[f"{name}_summary"] = by_view
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
