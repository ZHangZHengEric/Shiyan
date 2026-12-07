"""Evaluate distinct color calibrations on exactly the same GLB geometry and UVs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import trimesh

from color_calibration import ColorCalibration, material_and_context, observed_color
from evaluate import baked_variant_scores, reference_material_surface
from reconstruct_with_codec import CodecReconstruction, with_reference_pbr
from shape_codec import fixed_training_view_indices, fixed_training_view_pool
from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import camera_targets
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, render_views, write_json
from shiyan.three_d.export import (
    export_glb_variants,
    extract_mesh,
    extract_refined_marching_mesh,
    rebake_glb_variants,
)
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


@dataclass(frozen=True)
class SharedAppearance:
    field: object
    colors: tuple

    @property
    def device(self):
        return self.field.device


class MaterialVariants:
    def __init__(self, pbr, appearance, variants, device):
        digest = file_digest(appearance)
        self.pbr = pbr
        self.calibrations = []
        for path in variants:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["appearance_sha256"] != digest:
                raise ValueError(f"{path} requires a different appearance checkpoint")
            calibration = ColorCalibration.from_checkpoint(checkpoint).to(device).eval()
            self.calibrations.append(calibration)

    def encode(self, field, images, present):
        colors = tuple(
            observed_color(
                images, present, calibration.palette_bins, calibration.patch_grid
            )
            for calibration in self.calibrations
        )
        return SharedAppearance(field, colors)

    def material(self, planes, points):
        material, context = material_and_context(
            self.pbr,
            planes.field.appearance,
            points,
            any(calibration.spatial_context for calibration in self.calibrations),
        )
        return torch.cat(
            [
                calibration(material, points, colors, context)
                for calibration, colors in zip(
                    self.calibrations, planes.colors, strict=True
                )
            ],
            dim=-1,
        )


@dataclass(frozen=True)
class CheckpointFields:
    device: torch.device
    values: tuple
    colors: tuple


class CheckpointVariants:
    def __init__(
        self,
        first,
        checkpoints,
        calibration_paths,
        device,
        *,
        reference_pbr=False,
        blend_base_color=False,
    ):
        self.reference_pbr = reference_pbr
        self.blend_base_color = blend_base_color
        self.models = [first]
        for path in checkpoints[1:]:
            state = load_checkpoint(path)
            config = ModelConfig(**state["config"])
            if config.image_size != first.config.image_size:
                raise ValueError("appearance variants must share the input image size")
            model = Shiyan3D(config).to(device).eval()
            model.load_state_dict(state["model"])
            self.models.append(model)
        self.calibrations = []
        if calibration_paths:
            for appearance, path in zip(checkpoints, calibration_paths, strict=True):
                state = torch.load(path, map_location="cpu", weights_only=True)
                if state["appearance_sha256"] != file_digest(appearance):
                    raise ValueError(
                        f"{path} requires a different appearance checkpoint"
                    )
                self.calibrations.append(
                    ColorCalibration.from_checkpoint(state).to(device).eval()
                )
        self.tokens = [
            text_tokens("", model.config.text_bytes)[None].to(device)
            for model in self.models[1:]
        ]
        self.absent = torch.zeros(1, dtype=torch.bool, device=device)

    def encode(self, field, images, present):
        values = [field.appearance]
        values.extend(
            model.encode(images, present, tokens, self.absent)
            for model, tokens in zip(self.models[1:], self.tokens, strict=True)
        )
        colors = tuple(
            observed_color(
                images, present, calibration.palette_bins, calibration.patch_grid
            )
            for calibration in self.calibrations
        )
        return CheckpointFields(field.device, tuple(values), colors)

    def material(self, field, points):
        if self.calibrations:
            result = []
            for model, encoded, calibration, colors in zip(
                self.models, field.values, self.calibrations, field.colors, strict=True
            ):
                material, context = material_and_context(
                    model, encoded, points, calibration.spatial_context
                )
                result.append(calibration(material, points, colors, context))
        else:
            result = [
                model.material(encoded, points)
                for model, encoded in zip(self.models, field.values, strict=True)
            ]
        if self.reference_pbr:
            result[1:] = [with_reference_pbr(value, result[0]) for value in result[1:]]
        if self.blend_base_color:
            result.append(
                with_reference_pbr(result[1], result[0], blend_base_color=True)
            )
        return torch.cat(result, dim=-1)


@dataclass(frozen=True)
class ProjectedResidualField:
    field: object
    grid: torch.Tensor | None

    @property
    def device(self):
        return self.field.device


class ProjectedAlbedoVariants:
    def __init__(
        self, model, *, include_prior=True, propagate_residual=False, selector=None
    ):
        self.model = model
        self.include_prior = include_prior
        self.propagate_residual = propagate_residual
        self.selector = selector

    def encode(self, field, images, present):
        if self.propagate_residual:
            from photo_color_residual import photo_color_residual

            return ProjectedResidualField(
                field, photo_color_residual(self.model, field)
            )
        return field

    def material(self, field, points):
        if self.selector is not None:
            prior = self.model.material_prior(field, points)
            baseline = self.model.material(field, points)
            chosen = self.selector.material(field, points, prior, baseline)
            return torch.cat((prior, baseline, chosen), dim=-1)
        if isinstance(field, ProjectedResidualField):
            from photo_color_residual import apply_photo_color_residual

            prior = self.model.material_prior(field.field, points)
            projected = self.model.material(field.field, points)
            propagated = apply_photo_color_residual(
                prior, projected, points, field.grid
            )
            variants = (
                (prior, projected, propagated)
                if self.include_prior
                else (projected, propagated)
            )
            return torch.cat(variants, dim=-1)
        if not self.include_prior:
            return self.model.material(field, points)
        return torch.cat(
            (
                self.model.material_prior(field, points),
                self.model.material(field, points),
            ),
            dim=-1,
        )


def render_material_reference(job):
    path, seed, view_seed, settings, fixed_views, use_cameras = job
    asset = Asset(path)
    surface, material = reference_material_surface(asset, seed)
    if settings is None:
        return surface.astype(np.float32), material, None, None
    camera_input = None
    if fixed_views is None:
        images, _, dimensions, cameras = render_views(
            asset, np.random.default_rng(view_seed), *settings
        )
        if use_cameras:
            camera_input = camera_targets(
                torch.from_numpy(cameras), torch.from_numpy(dimensions)
            ).numpy()
    else:
        file, selection = fixed_views
        with np.load(file, allow_pickle=False) as cache:
            images = cache["images"][selection]
            if use_cameras:
                camera_input = camera_targets(
                    torch.from_numpy(cache["view_cameras"][selection]),
                    torch.from_numpy(cache["view_dimensions"][selection]),
                ).numpy()
    return surface.astype(np.float32), material, images, camera_input


def score_export(job):
    asset, paths, points, rgb = job
    try:
        return {"asset": asset, "scores": baked_variant_scores(paths, points, rgb)}
    except ValueError as error:
        return {"asset": asset, "error": str(error)}


def summarize(rows, names):
    completed = [row["scores"] for row in rows if "scores" in row]
    matched = [
        scores
        for scores in completed
        if scores[0]["baked_srgb_mae_255_on_matches"] is not None
    ]
    coverage_fields = (
        "matched_fraction_within_0_025",
        "matched_fraction_with_srgb_mae_16",
        "matched_fraction_with_srgb_mae_32",
    )
    color_field = "baked_srgb_mae_255_on_matches"
    summary = {}
    for index, name in enumerate(names):
        summary[name] = {
            key: mean(row[index][key] for row in completed) if completed else None
            for key in coverage_fields
        }
        summary[name][color_field] = (
            mean(row[index][color_field] for row in matched) if matched else None
        )
        for channel in ("roughness", "metallic", "opacity", "transmission"):
            field = f"baked_{channel}_mae_on_matches"
            pairs = [
                (row[0][field], row[index][field])
                for row in matched
                if field in row[index]
            ]
            summary[name][field] = mean(value for _, value in pairs) if pairs else None
            summary[name][f"improved_{channel}_over_first"] = sum(
                value < baseline for baseline, value in pairs
            )
        summary[name]["improved_over_first"] = sum(
            scores[index][color_field] < scores[0][color_field] for scores in matched
        )
    return {"scored": len(completed), "matched": len(matched), "summary": summary}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--appearance", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--calibration", type=Path, action="append")
    modes.add_argument("--appearance-variant", type=Path, action="append")
    modes.add_argument("--projected-albedo-calibration", type=Path)
    modes.add_argument("--renderer-light-calibration", type=Path)
    modes.add_argument("--photo-surface-calibration", type=Path)
    parser.add_argument("--photo-surface-checkpoint", type=Path)
    parser.add_argument("--native-albedo-checkpoint", type=Path)
    parser.add_argument("--photo-color-choice-checkpoint", type=Path)
    parser.add_argument("--native-albedo-consensus", action="store_true")
    parser.add_argument(
        "--reference-projection-cameras",
        action="store_true",
        help="Diagnostic only. Supply render cameras to color projection",
    )
    parser.add_argument("--propagate-photo-residual", action="store_true")
    parser.add_argument("--projection-pose-checkpoint", type=Path)
    parser.add_argument("--view-relations-checkpoint", type=Path)
    parser.add_argument("--projection-ranker-checkpoint", type=Path)
    parser.add_argument("--appearance-calibration", type=Path, action="append")
    parser.add_argument("--reference-pbr", action="store_true")
    parser.add_argument("--blend-base-color", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-first-bakes", type=Path)
    reuse.add_argument("--reuse-geometry-bakes", type=Path)
    reuse.add_argument(
        "--score-existing-bakes",
        type=Path,
        help="Only score GLBs from a matching prior run",
    )
    parser.add_argument("--views", type=int, nargs="+", default=[4])
    parser.add_argument("--render-views", type=int, default=8)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument(
        "--view-source", choices=("held-out", "fixed-training"), default="held-out"
    )
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--texture-size", type=int, default=512)
    parser.add_argument("--atlas-face-group-size", type=int)
    parser.add_argument("--marching-refined-field", action="store_true")
    parser.add_argument("--marching-field-shift", type=float, default=0.0)
    parser.add_argument("--asset-start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.atlas_face_group_size is not None and args.atlas_face_group_size < 1:
        parser.error("UV face group size must be positive")
    if not np.isfinite(args.marching_field_shift) or (
        args.marching_field_shift
        and not (
            args.marching_refined_field
            and not (
                args.reuse_first_bakes
                or args.reuse_geometry_bakes
                or args.score_existing_bakes
            )
        )
    ):
        parser.error(
            "a finite field shift requires a fresh refined marching cubes bake"
        )
    appearance_paths = (
        [args.appearance, *args.appearance_variant] if args.appearance_variant else None
    )
    projected_albedo = args.projected_albedo_calibration is not None
    if args.photo_color_choice_checkpoint and not (
        projected_albedo
        and args.native_albedo_checkpoint
        and not args.native_albedo_consensus
    ):
        parser.error(
            "photo color selection requires the native projected albedo baseline"
        )
    if args.native_albedo_checkpoint and not projected_albedo:
        parser.error(
            "--native-albedo-checkpoint requires --projected-albedo-calibration"
        )
    renderer_light = args.renderer_light_calibration is not None
    if args.native_albedo_consensus and not args.native_albedo_checkpoint:
        parser.error("--native-albedo-consensus requires --native-albedo-checkpoint")
    photo_surface = args.photo_surface_calibration is not None
    projected_colors = projected_albedo or renderer_light or photo_surface
    if args.reference_projection_cameras and (
        not projected_colors or args.score_existing_bakes
    ):
        parser.error(
            "reference projection cameras require a fresh projected-color bake"
        )
    if photo_surface != (args.photo_surface_checkpoint is not None):
        parser.error(
            "provide both the photo-surface calibration and evidence checkpoint"
        )
    if (
        args.projection_pose_checkpoint or args.view_relations_checkpoint
    ) and not photo_surface:
        parser.error("the direction prior requires photo-surface projection")
    if photo_surface:
        names = [args.photo_surface_calibration.stem, "photo-surface-projection"]
        if args.propagate_photo_residual:
            names.append("photo-residual-propagation")
    elif projected_colors:
        names = ["field-base-color", "projected-base-color"]
        if args.photo_color_choice_checkpoint:
            names.append("selected-photo-color")
    else:
        names = [path.stem for path in (appearance_paths or args.calibration)]
    if args.propagate_photo_residual and not photo_surface:
        parser.error("--propagate-photo-residual requires photo-surface projection")
    if args.reference_pbr:
        if not appearance_paths:
            parser.error("--reference-pbr needs paired appearance checkpoints")
        names[1:] = [f"{name}-with-reference-pbr" for name in names[1:]]
    if args.blend_base_color:
        if not args.reference_pbr or len(names) != 2:
            parser.error(
                "base-color blending requires two appearances and --reference-pbr"
            )
        names.append("equal-base-color-blend")
    if not names or len(set(names)) != len(names):
        parser.error("use at least one appearance setting with distinct names")
    if args.reuse_first_bakes and (
        appearance_paths or (projected_colors and not photo_surface) or len(names) < 2
    ):
        parser.error("--reuse-first-bakes requires at least two calibration variants")
    if args.appearance_calibration and len(args.appearance_calibration) != len(
        appearance_paths or ()
    ):
        parser.error("provide one --appearance-calibration per appearance checkpoint")
    if len(set(args.views)) != len(args.views) or not all(
        1 <= count <= min(args.render_views, 8) for count in args.views
    ):
        parser.error("choose distinct input view counts from the render pool (1 to 8)")
    fixed = args.view_source == "fixed-training"
    if fixed and (args.split != "train" or args.render_views != 8):
        parser.error(
            "fixed training inputs require --split train and eight render views"
        )
    if (
        args.workers < 1
        or args.resolution < 8
        or args.texture_size < 32
        or args.asset_start < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("invalid workers, resolution, texture size or limit")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_digest = file_digest(manifest_path)
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        args.render_views,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    split_entries = [
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == args.split
    ]
    stop = None if args.limit is None else args.asset_start + args.limit
    entries = split_entries[args.asset_start : stop]
    if not entries:
        parser.error("no assets in the selected split")
    pool = fixed_training_view_pool(manifest) if fixed else None
    fixed_indices = (
        [
            fixed_training_view_indices(index, pool)
            for index in range(args.asset_start, args.asset_start + len(entries))
        ]
        if fixed
        else [None] * len(entries)
    )
    jobs = [
        (
            sources[row["digest"]],
            28104 + index,
            [38624, int(row["digest"][:8], 16)],
            None if args.score_existing_bakes else settings,
            (args.dataset / row["file"], indices) if fixed else None,
            args.reference_projection_cameras,
        )
        for (index, row), indices in zip(entries, fixed_indices, strict=True)
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.27)
    model = (
        CodecReconstruction(
            args.geometry,
            args.appearance,
            args.projected_albedo_calibration
            or args.renderer_light_calibration
            or args.photo_surface_calibration,
            project_albedo=projected_albedo and args.native_albedo_checkpoint is None,
            project_renderer_light=renderer_light,
            photo_surface_checkpoint=args.photo_surface_checkpoint,
            projection_pose_checkpoint=args.projection_pose_checkpoint,
            view_relations_checkpoint=args.view_relations_checkpoint,
            projection_ranker_checkpoint=args.projection_ranker_checkpoint,
            native_albedo_checkpoint=args.native_albedo_checkpoint,
            native_albedo_consensus=args.native_albedo_consensus,
        )
        .to(device)
        .eval()
    )
    if args.marching_refined_field and model.mesh_head is None:
        parser.error("--marching-refined-field requires a trained mesh head")
    mesh_extraction = (
        "refined-marching-cubes" if args.marching_refined_field else "checkpoint"
    )
    if projected_colors:
        selector = None
        if args.photo_color_choice_checkpoint:
            from photo_color_choice import PhotoChoiceMaterial

            selector = PhotoChoiceMaterial(
                args.photo_color_choice_checkpoint,
                device,
                {
                    "geometry": args.geometry,
                    "appearance": args.appearance,
                    "calibration": args.projected_albedo_calibration,
                    "albedo": args.native_albedo_checkpoint,
                },
            )
        variants = ProjectedAlbedoVariants(
            model,
            include_prior=not args.reuse_first_bakes,
            propagate_residual=args.propagate_photo_residual,
            selector=selector,
        )
    elif appearance_paths:
        variants = CheckpointVariants(
            model.pbr,
            appearance_paths,
            args.appearance_calibration,
            device,
            reference_pbr=args.reference_pbr,
            blend_base_color=args.blend_base_color,
        )
    else:
        variants = MaterialVariants(
            model.pbr, args.appearance, args.calibration, device
        )
    tokens = text_tokens("", model.config.text_bytes)[None].to(device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    presence = {
        count: torch.ones((1, count), dtype=torch.bool, device=device)
        for count in args.views
    }
    order = (
        np.arange(8)
        if fixed
        else np.random.default_rng(114).permutation(args.render_views)
    )[: max(args.views)]
    view_outputs = {
        count: args.output if len(args.views) == 1 else args.output / f"views-{count}"
        for count in args.views
    }
    reference_outputs = {}
    reference_texture_sizes = {}
    bake_root = args.reuse_first_bakes or args.reuse_geometry_bakes
    if args.score_existing_bakes and args.marching_refined_field:
        for count in args.views:
            archive = args.score_existing_bakes
            if len(args.views) > 1:
                archive = archive / f"views-{count}"
            metadata = archive / "metrics.json"
            if (
                not metadata.is_file()
                or json.loads(metadata.read_text()).get("mesh_extraction")
                != mesh_extraction
            ):
                parser.error(f"no matching refined marching cubes report at {archive}")
    if bake_root:
        for count in args.views:
            path = bake_root / f"views-{count}"
            if not (path / "metrics.json").is_file():
                path = bake_root
            report = json.loads((path / "metrics.json").read_text())
            expected = {
                "views": count,
                "geometry": str(args.geometry),
                "resolution": args.resolution,
                "render_views": args.render_views,
                "render_order": order[:count].tolist(),
            }
            archived_variants = report.get("calibrations") or report.get(
                "variant_names"
            )
            if args.reuse_first_bakes:
                expected["appearance"] = str(args.appearance)
                expected["texture_size"] = args.texture_size
            if (
                any(report.get(key) != value for key, value in expected.items())
                or not isinstance(report.get("texture_size"), int)
                or report["texture_size"] < 32
                or report.get("mesh_extraction", "checkpoint") != mesh_extraction
                or report.get("atlas_face_group_size") != args.atlas_face_group_size
                or not archived_variants
                or (args.reuse_first_bakes and names[0] not in archived_variants)
                or report.get("manifest_sha256", manifest_digest) != manifest_digest
                or report.get("split", "val") != args.split
                or report.get("view_source", "held-out") != args.view_source
            ):
                parser.error(
                    f"reference bakes do not match the evaluation settings at {path}"
                )
            archive_name = (
                names[0]
                if args.reuse_first_bakes
                else next(
                    (name for name in archived_variants if (path / name).is_dir()), None
                )
            )
            if archive_name is None or not (path / archive_name).is_dir():
                parser.error(f"no archived GLB directory at {path}")
            reference_outputs[count] = path / archive_name
            reference_texture_sizes[count] = report["texture_size"]
    if args.reuse_first_bakes and not photo_surface:
        variants.calibrations = variants.calibrations[1:]
    mp = multiprocessing.get_context("spawn")
    pending = []
    rows = {count: [] for count in args.views}
    projected_view_counts = {count: [] for count in args.views}
    prepared_views = {}
    for out in view_outputs.values():
        out.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=mp) as render_pool,
        ProcessPoolExecutor(
            max_workers=min(4, args.workers), mp_context=mp
        ) as score_pool,
    ):
        for index, ((_, entry), (surface, material, rendered, cameras)) in enumerate(
            zip(entries, render_pool.map(render_material_reference, jobs), strict=True),
            start=1,
        ):
            label = f"{sources[entry['digest']].stem}-{entry['digest'][:8]}"
            if fixed:
                prepared_views[label] = fixed_indices[index - 1].tolist()
            if not args.score_existing_bakes:
                all_images = torch.stack(
                    [image_tensor(rendered[view]) for view in order]
                )[None].to(device)
            for count, present in presence.items():
                if args.score_existing_bakes:
                    archived = args.score_existing_bakes
                    if len(args.views) > 1:
                        archived = archived / f"views-{count}"
                    outputs = tuple(archived / name / f"{label}.glb" for name in names)
                    if not all(path.is_file() for path in outputs):
                        raise ValueError(
                            f"missing input GLB for {label}, {count} views"
                        )
                    pending.append(
                        (
                            count,
                            score_pool.submit(
                                score_export, (label, outputs, surface, material)
                            ),
                        )
                    )
                    if len(pending) >= 8:
                        ready_count, ready_task = pending.pop(0)
                        rows[ready_count].append(ready_task.result())
                    continue
                images = all_images[:, :count]
                directions = (
                    torch.as_tensor(
                        cameras[order[:count]], dtype=torch.float32, device=device
                    )
                    if cameras is not None
                    else None
                )
                field = model.encode(
                    images, present, tokens, absent, projection_directions=directions
                )
                if projected_colors:
                    projected_view_counts[count].append(len(field.projected_views))
                outputs = tuple(
                    view_outputs[count] / name / f"{label}.glb" for name in names
                )
                try:
                    shared = variants.encode(field, images, present)
                    if count in reference_outputs:
                        existing = reference_outputs[count] / f"{label}.glb"
                        if not existing.is_file():
                            raise ValueError(f"reference GLB is missing: {existing}")
                        if args.reuse_first_bakes:
                            outputs = (existing, *outputs[1:])
                        rebake_glb_variants(
                            variants,
                            shared,
                            existing,
                            outputs[1:] if args.reuse_first_bakes else outputs,
                            args.texture_size,
                        )
                    else:
                        if args.marching_refined_field:
                            vertices, faces = extract_refined_marching_mesh(
                                model.mesh_head,
                                field.volume,
                                args.resolution,
                                compact=model.mesh_compact_bounds,
                                detail=field.mesh_detail,
                                field_shift=args.marching_field_shift,
                            )
                        else:
                            vertices, faces = extract_mesh(
                                model, field, args.resolution, 32768
                            )
                        mesh = trimesh.Trimesh(
                            vertices=vertices, faces=faces, process=False
                        )
                        export_glb_variants(
                            variants,
                            shared,
                            mesh,
                            outputs,
                            args.texture_size,
                            require_closed_surface=bool(
                                args.marching_field_shift or args.atlas_face_group_size
                            ),
                            atlas_face_group_size=args.atlas_face_group_size,
                        )
                except ValueError as error:
                    rows[count].append({"asset": label, "error": str(error)})
                    continue
                task = score_pool.submit(
                    score_export, (label, outputs, surface, material)
                )
                pending.append((count, task))
                if len(pending) >= 8:
                    ready_count, ready_task = pending.pop(0)
                    rows[ready_count].append(ready_task.result())
            if index % 5 == 0 or index == len(entries):
                print(
                    json.dumps({"processed_assets": index, "total": len(entries)}),
                    flush=True,
                )
        for count, task in pending:
            rows[count].append(task.result())
    common = {
        "geometry": str(args.geometry),
        "appearance": str(args.appearance),
        "manifest_sha256": manifest_digest,
        "assets": len(entries),
        "asset_start": args.asset_start,
        "split_assets": len(split_entries),
        "resolution": args.resolution,
        "mesh_extraction": mesh_extraction,
        "marching_field_shift": args.marching_field_shift,
        "texture_size": args.texture_size,
        "atlas_face_group_size": args.atlas_face_group_size,
        "reference_pbr": args.reference_pbr,
        "blend_base_color": args.blend_base_color,
        "render_views": args.render_views,
        "split": args.split,
        "view_source": args.view_source,
    }
    if args.score_existing_bakes:
        common["scored_glb_root"] = str(args.score_existing_bakes)
    if projected_colors:
        common["reference_projection_cameras"] = args.reference_projection_cameras
        common["variant_names"] = names
        if args.propagate_photo_residual:
            common["propagate_photo_residual"] = True
        if photo_surface:
            common["photo_surface_calibration"] = str(args.photo_surface_calibration)
            common["photo_surface_checkpoint"] = str(args.photo_surface_checkpoint)
            if args.projection_pose_checkpoint:
                common["projection_pose_checkpoint"] = str(
                    args.projection_pose_checkpoint
                )
            if args.view_relations_checkpoint:
                common["view_relations_checkpoint"] = str(
                    args.view_relations_checkpoint
                )
            if args.projection_ranker_checkpoint:
                common["projection_ranker_checkpoint"] = str(
                    args.projection_ranker_checkpoint
                )
        elif renderer_light:
            common["renderer_light_calibration"] = str(args.renderer_light_calibration)
        else:
            common["projected_albedo_calibration"] = str(
                args.projected_albedo_calibration
            )
            if args.native_albedo_checkpoint:
                common["native_albedo_checkpoint"] = str(args.native_albedo_checkpoint)
                common["native_albedo_consensus"] = args.native_albedo_consensus
                if args.photo_color_choice_checkpoint:
                    common["photo_color_choice_checkpoint"] = str(
                        args.photo_color_choice_checkpoint
                    )
    elif appearance_paths:
        common["appearance_variants"] = [str(path) for path in appearance_paths]
        common["variant_names"] = names
        if args.appearance_calibration:
            common["appearance_calibrations"] = [
                str(path) for path in args.appearance_calibration
            ]
    else:
        common["calibrations"] = names
    summaries = {}
    for count, view_rows in rows.items():
        if fixed:
            for row in view_rows:
                row["prepared_view_indices"] = prepared_views[row["asset"]][:count]
        summaries[count] = summarize(view_rows, names)
        report = {
            **common,
            "views": count,
            "render_order": order[:count].tolist(),
            **summaries[count],
            "rows": view_rows,
        }
        if count in reference_outputs:
            report["atlas_reference"] = str(reference_outputs[count])
            report["atlas_reference_texture_size"] = reference_texture_sizes[count]
        if projected_colors:
            accepted = projected_view_counts[count]
            report["objects_with_projected_views"] = sum(
                total > 0 for total in accepted
            )
            report["accepted_projected_views"] = sum(accepted)
        write_json(view_outputs[count] / "metrics.json", report)
    if len(args.views) > 1:
        write_json(args.output / "metrics.json", {**common, "by_views": summaries})
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
