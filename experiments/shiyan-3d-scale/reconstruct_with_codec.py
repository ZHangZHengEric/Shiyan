"""Generate a mesh using continuous geometry codes and the learned PBR field."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch
from torch import nn

from color_calibration import ColorCalibration, material_and_context, observed_color
from object_frame import frame_objects
from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from projected_color import (
    PhotoProjectionEvidence,
    blend_projected_colors,
    prepare_projected_colors,
)
from refine_appearance import make_visible_albedo_head
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import file_digest, read_image
from shiyan.three_d.export import export_asset
from shiyan.three_d.model import ModelConfig, Shiyan3D, device_for, text_tokens
from shiyan.three_d.mesh_head import (
    MeshDetail,
    extract_learned_mesh,
    mesh_head_from_checkpoint,
)
from native_codec import decode_geometry


@dataclass(frozen=True)
class ReconstructionField:
    volume: torch.Tensor
    appearance: object
    color_observations: torch.Tensor | None = None
    projected_views: tuple = ()
    mesh_detail: torch.Tensor | MeshDetail | None = None
    reference_appearance: object | None = None
    reference_color_observations: torch.Tensor | None = None

    @property
    def device(self):
        return self.volume.device


def load_geometry_thresholds(calibration, geometry_checkpoint):
    if calibration is None:
        return None
    values = json.loads(calibration.read_text())
    if values["geometry_sha256"] != file_digest(geometry_checkpoint):
        raise ValueError("geometry calibration and codec checkpoint do not match")
    thresholds = torch.tensor(values["view_logit_thresholds"], dtype=torch.float32)
    if thresholds.shape != (8,) or not thresholds.isfinite().all():
        raise ValueError("geometry calibration requires eight finite thresholds")
    return thresholds


def load_color_calibration(path, appearance_checkpoint):
    if path is None:
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["appearance_sha256"] != file_digest(appearance_checkpoint):
        raise ValueError("color calibration and appearance checkpoint do not match")
    return ColorCalibration.from_checkpoint(state)


def calibration_observations(calibration, images, present):
    if calibration is None:
        return None
    return observed_color(
        images, present, calibration.palette_bins, calibration.patch_grid
    )


def calibrated_material(model, appearance, points, calibration, observations):
    if calibration is None:
        return model.material(appearance, points)
    material, context = material_and_context(
        model, appearance, points, calibration.spatial_context
    )
    return calibration(material, points, observations, context)


def with_reference_pbr(material, reference, *, blend_base_color=False):
    color = material[..., :3]
    if blend_base_color:
        color = torch.lerp(color, reference[..., :3], 0.5)
    return torch.cat((color, reference[..., 3:]), dim=-1)


class CodecReconstruction(nn.Module):
    def __init__(
        self,
        geometry_checkpoint,
        appearance_checkpoint,
        calibration_checkpoint=None,
        geometry_calibration=None,
        project_colors=False,
        project_delight=False,
        project_albedo=False,
        projection_pose_checkpoint=None,
        *,
        project_renderer_light=False,
        pbr_reference_checkpoint=None,
        pbr_reference_calibration=None,
        blend_reference_base_color=False,
        photo_surface_checkpoint=None,
        view_relations_checkpoint=None,
        projection_ranker_checkpoint=None,
        native_albedo_checkpoint=None,
        native_albedo_consensus=False,
    ):
        super().__init__()
        if project_renderer_light and (project_albedo or project_delight):
            raise ValueError(
                "renderer light projection must use the original RGB photo"
            )
        if photo_surface_checkpoint is not None and (
            project_colors
            or project_albedo
            or project_delight
            or project_renderer_light
        ):
            raise ValueError("select one photo color projection method")
        if native_albedo_checkpoint is not None and (
            project_colors
            or project_albedo
            or project_delight
            or project_renderer_light
            or photo_surface_checkpoint is not None
        ):
            raise ValueError("select one photo color projection method")
        if view_relations_checkpoint is not None and (
            photo_surface_checkpoint is None or projection_pose_checkpoint is not None
        ):
            raise ValueError(
                "view relations require photo-surface evidence and include their own pose prior"
            )
        if projection_ranker_checkpoint is not None and (
            photo_surface_checkpoint is None
            or projection_pose_checkpoint is None
            or view_relations_checkpoint is not None
        ):
            raise ValueError(
                "camera candidate ranking requires photo-surface evidence and the direction prior"
            )
        if native_albedo_consensus and native_albedo_checkpoint is None:
            raise ValueError("native albedo consensus requires its albedo checkpoint")
        self.project_colors = (
            project_colors
            or project_albedo
            or project_delight
            or project_renderer_light
            or photo_surface_checkpoint is not None
            or native_albedo_checkpoint is not None
        )
        self.project_delight = project_delight
        self.native_albedo_consensus = native_albedo_consensus
        self.project_renderer_light = project_renderer_light
        self.projection_pose = None
        self.view_relations = None
        self.projection_ranker = None
        if projection_ranker_checkpoint is not None:
            from train_camera_candidate_ranker import CameraCandidateRanker

            ranker = torch.load(
                projection_ranker_checkpoint, map_location="cpu", weights_only=True
            )
            self.projection_ranker = CameraCandidateRanker()
            self.projection_ranker.load_state_dict(ranker["model"])
        if projection_pose_checkpoint is not None:
            if not self.project_colors:
                raise ValueError("pose proposals require photo projection")
            from train_projection_pose import ProjectionPose

            self.projection_pose = ProjectionPose()
            pose_state = torch.load(
                projection_pose_checkpoint, map_location="cpu", weights_only=True
            )
            self.projection_pose.load_state_dict(pose_state["model"])
        if view_relations_checkpoint is not None:
            from train_view_relations import PhotoViewRelations

            self.view_relations = PhotoViewRelations()
            relations = torch.load(
                view_relations_checkpoint, map_location="cpu", weights_only=True
            )
            self.view_relations.load_state_dict(relations["model"])
        geometry = torch.load(
            geometry_checkpoint, map_location="cpu", weights_only=True
        )
        appearance = load_checkpoint(appearance_checkpoint)
        self.config = ModelConfig(**appearance["config"])
        self.pbr = Shiyan3D(self.config)
        self.pbr.load_state_dict(appearance["model"])
        self.albedo_head = None
        self.native_albedo = None
        self.photo_surface = None
        if native_albedo_checkpoint is not None:
            from native_photo_albedo import NativePhotoAlbedo

            self.native_albedo = NativePhotoAlbedo.from_checkpoint(
                native_albedo_checkpoint
            )
        if photo_surface_checkpoint is not None:
            from train_photo_surface_evidence import PhotoSurfaceEvidence

            photo = torch.load(
                photo_surface_checkpoint, map_location="cpu", weights_only=True
            )
            if photo.get("location_frame") != "camera":
                raise ValueError(
                    "photo projection requires a camera-relative evidence checkpoint"
                )
            self.photo_surface = PhotoSurfaceEvidence(
                photo["patch_grid"], color_context=photo.get("color_context", False)
            )
            self.photo_surface.load_state_dict(photo["model"])
        if project_albedo:
            if (
                not self.config.local_image_channels
                or appearance.get("photo_albedo_head") is None
            ):
                raise ValueError(
                    "albedo projection requires a trained visible base-color head"
                )
            self.albedo_head = make_visible_albedo_head(
                self.config.local_image_channels
            )
            self.albedo_head.load_state_dict(appearance["photo_albedo_head"])
        self.calibration = load_color_calibration(
            calibration_checkpoint, appearance_checkpoint
        )
        self.reference_pbr = None
        self.blend_reference_base_color = blend_reference_base_color
        if blend_reference_base_color and pbr_reference_checkpoint is None:
            raise ValueError("base-color blending requires a PBR reference checkpoint")
        if pbr_reference_checkpoint is not None:
            reference = load_checkpoint(pbr_reference_checkpoint)
            config = ModelConfig(**reference["config"])
            if (config.image_size, config.text_bytes) != (
                self.config.image_size,
                self.config.text_bytes,
            ):
                raise ValueError(
                    "appearance checkpoints must share image and text input sizes"
                )
            self.reference_pbr = Shiyan3D(config)
            self.reference_pbr.load_state_dict(reference["model"])
        elif pbr_reference_calibration is not None:
            raise ValueError(
                "reference calibration requires a PBR reference checkpoint"
            )
        self.reference_calibration = load_color_calibration(
            pbr_reference_calibration, pbr_reference_checkpoint
        )
        self.codec = codec_from_checkpoint(geometry)
        self.codec.load_state_dict(geometry["codec"])
        self.mesh_head = mesh_head_from_checkpoint(geometry)
        self.mesh_resolution = geometry.get("mesh_training_resolution") or 128
        self.mesh_compact_bounds = geometry.get("mesh_compact_bounds", False)
        self.occupancy_fusion = occupancy_fusion_from_checkpoint(geometry)
        self.image_to_shape = image_encoder_from_checkpoint(geometry)
        self.image_to_shape.load_state_dict(geometry["encoder"])
        self.object_frame = geometry.get("object_frame", False)
        norm = geometry.get("normalization")
        center, scale = norm if norm is not None else (torch.zeros(1), torch.ones(1))
        self.register_buffer("code_center", center, persistent=False)
        self.register_buffer("code_scale", scale, persistent=False)
        self.register_buffer(
            "geometry_thresholds",
            load_geometry_thresholds(geometry_calibration, geometry_checkpoint),
            persistent=False,
        )

    def geometry_prefix_codes(self, images, counts):
        return encode_view_prefixes(
            self.image_to_shape, images, counts, self.object_frame
        )

    def encode(
        self,
        images,
        present,
        tokens,
        text_present,
        *,
        projection_directions=None,
        geometry_code=None,
        projection_observer=None,
    ):
        code = geometry_code
        if code is None:
            geometry_images = (
                frame_objects(images, present) if self.object_frame else images
            )
            code = self.image_to_shape(geometry_images, present)
        geometry, mesh_detail = decode_geometry(
            self.codec, code * self.code_scale + self.code_center
        )
        if self.occupancy_fusion is not None and images.shape[1] > 1:
            singles = decode_single_views(
                self.image_to_shape,
                self.codec,
                images,
                present,
                self.code_center,
                self.code_scale,
                self.object_frame,
            )
            geometry = self.occupancy_fusion(geometry, singles, present)
        if self.geometry_thresholds is not None:
            offset = self.geometry_thresholds[present.sum(dim=1) - 1]
            geometry = geometry - offset[:, None, None, None, None]
        appearance = self.pbr.encode(images, present, tokens, text_present)
        field = ReconstructionField(
            geometry,
            appearance,
            calibration_observations(self.calibration, images, present),
            mesh_detail=mesh_detail,
        )
        if self.reference_pbr is not None:
            field = replace(
                field,
                reference_appearance=self.reference_pbr.encode(
                    images, present, tokens, text_present
                ),
                reference_color_observations=calibration_observations(
                    self.reference_calibration, images, present
                ),
            )
        if self.project_colors:
            proposals = None
            directions = None
            relation_probabilities = None
            if self.projection_pose is not None and projection_directions is None:
                logits = self.projection_pose(images[0])
                proposals = self.projection_pose.cameras[logits.topk(5).indices]
                if self.photo_surface is not None:
                    directions = (
                        self.projection_pose.directions,
                        logits.softmax(dim=-1),
                    )
            if self.view_relations is not None and projection_directions is None:
                selected = torch.where(present[0])[0]
                related, absolute, left, right = self.view_relations(
                    images[:, selected]
                )
                pose = self.view_relations.pose
                probabilities = absolute.new_zeros(images.shape[1], absolute.shape[-1])
                probabilities[selected] = absolute[0].softmax(dim=-1)
                proposals = pose.cameras[probabilities.topk(5).indices]
                directions = (pose.directions, probabilities)
                relation_probabilities = dict(
                    zip(
                        zip(
                            selected[left].tolist(),
                            selected[right].tolist(),
                            strict=True,
                        ),
                        related[0].softmax(dim=-1),
                        strict=True,
                    )
                )
            albedo = (
                self.albedo_head(
                    nn.functional.adaptive_avg_pool2d(appearance.maps[present], 16)
                ).sigmoid()
                if self.albedo_head is not None
                else None
            )
            if self.native_albedo is not None:
                albedo = self.native_albedo(images, present)
            evidence = None
            if self.photo_surface is not None:
                xyz, visible, opaque, rgb = self.photo_surface(images[present])
                confidence = torch.minimum(visible.sigmoid(), opaque.sigmoid())
                evidence = tuple(
                    PhotoProjectionEvidence(color, depth, confidence_map)
                    for color, depth, confidence_map in zip(
                        rgb, xyz[:, 2:3], confidence, strict=True
                    )
                )
            field = replace(
                field,
                projected_views=prepare_projected_colors(
                    self,
                    field,
                    images,
                    present,
                    delight=self.project_delight,
                    directions=projection_directions,
                    albedo=albedo,
                    direction_proposals=proposals,
                    renderer_light=self.project_renderer_light,
                    photo_evidence=evidence,
                    direction_distribution=directions,
                    relation_probabilities=relation_probabilities,
                    candidate_observer=projection_observer,
                    candidate_ranker=self.projection_ranker,
                ),
            )
        return field

    def sdf(self, field, points):
        return -0.02 * sample_volume_logits(field.volume, points)

    def surface_mesh(self, field, resolution):
        if self.mesh_head is not None:
            return extract_learned_mesh(
                self.mesh_head,
                field.volume,
                resolution,
                compact=self.mesh_compact_bounds,
                detail=field.mesh_detail,
            )
        return None

    def material_prior(self, field, points):
        material = calibrated_material(
            self.pbr,
            field.appearance,
            points,
            self.calibration,
            field.color_observations,
        )
        if self.reference_pbr is not None:
            reference = calibrated_material(
                self.reference_pbr,
                field.reference_appearance,
                points,
                self.reference_calibration,
                field.reference_color_observations,
            )
            material = with_reference_pbr(
                material, reference, blend_base_color=self.blend_reference_base_color
            )
        return material

    def material(self, field, points):
        return blend_projected_colors(
            self.material_prior(field, points),
            points,
            field.projected_views,
            field.volume,
            use_photo_consensus=self.native_albedo_consensus,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-checkpoint", required=True, type=Path)
    parser.add_argument("--appearance-checkpoint", required=True, type=Path)
    parser.add_argument(
        "--single-view-appearance-checkpoint",
        type=Path,
        help="Use these appearance weights when exactly one image is supplied",
    )
    parser.add_argument("--color-calibration", type=Path)
    parser.add_argument(
        "--single-view-color-calibration",
        type=Path,
        help="Use these material weights when exactly one image is supplied",
    )
    parser.add_argument("--geometry-calibration", type=Path)
    parser.add_argument(
        "--single-view-pbr-reference",
        type=Path,
        help="Use this checkpoint for non-color material channels on one input image",
    )
    parser.add_argument("--single-view-pbr-reference-calibration", type=Path)
    parser.add_argument("--single-view-blend-base-color", action="store_true")
    projections = parser.add_mutually_exclusive_group()
    projections.add_argument("--project-colors", action="store_true")
    projections.add_argument("--project-albedo", action="store_true")
    parser.add_argument("--project-delight", action="store_true")
    projections.add_argument("--project-renderer-light", action="store_true")
    projections.add_argument("--photo-surface-checkpoint", type=Path)
    projections.add_argument("--native-albedo-checkpoint", type=Path)
    parser.add_argument("--native-albedo-consensus", action="store_true")
    parser.add_argument("--projection-pose-checkpoint", type=Path)
    parser.add_argument("--view-relations-checkpoint", type=Path)
    parser.add_argument("--projection-ranker-checkpoint", type=Path)
    parser.add_argument("--image", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mesh_sizes = parser.add_mutually_exclusive_group()
    mesh_sizes.add_argument("--resolution", type=int)
    mesh_sizes.add_argument("--resolution-xyz", type=int, nargs=3)
    parser.add_argument("--texture-size", type=int, default=512)
    parser.add_argument("--atlas-face-group-size", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.projection_pose_checkpoint and not (
        args.project_colors
        or args.project_albedo
        or args.project_delight
        or args.project_renderer_light
        or args.photo_surface_checkpoint is not None
        or args.native_albedo_checkpoint is not None
    ):
        parser.error("--projection-pose-checkpoint requires photo projection")
    if not 1 <= len(args.image) <= 8:
        parser.error("provide between one and eight images")
    if (
        args.single_view_pbr_reference_calibration
        and not args.single_view_pbr_reference
    ):
        parser.error("reference calibration requires --single-view-pbr-reference")
    if args.single_view_blend_base_color and not args.single_view_pbr_reference:
        parser.error("base-color blending requires --single-view-pbr-reference")
    appearance = args.appearance_checkpoint
    calibration = args.color_calibration
    if len(args.image) == 1:
        if args.single_view_appearance_checkpoint is not None:
            appearance = args.single_view_appearance_checkpoint
            calibration = args.single_view_color_calibration
        elif args.single_view_color_calibration is not None:
            calibration = args.single_view_color_calibration
    device = device_for(args.device)
    model = CodecReconstruction(
        args.geometry_checkpoint,
        appearance,
        calibration,
        args.geometry_calibration,
        args.project_colors,
        project_delight=args.project_delight,
        project_albedo=args.project_albedo,
        projection_pose_checkpoint=args.projection_pose_checkpoint,
        project_renderer_light=args.project_renderer_light,
        photo_surface_checkpoint=args.photo_surface_checkpoint,
        view_relations_checkpoint=args.view_relations_checkpoint,
        projection_ranker_checkpoint=args.projection_ranker_checkpoint,
        native_albedo_checkpoint=args.native_albedo_checkpoint,
        native_albedo_consensus=args.native_albedo_consensus,
        pbr_reference_checkpoint=args.single_view_pbr_reference
        if len(args.image) == 1
        else None,
        pbr_reference_calibration=(
            args.single_view_pbr_reference_calibration if len(args.image) == 1 else None
        ),
        blend_reference_base_color=args.single_view_blend_base_color
        and len(args.image) == 1,
    )
    model.to(device).eval()
    images = torch.stack(
        [read_image(path, model.config.image_size) for path in args.image]
    )
    field = model.encode(
        images[None].to(device),
        torch.ones(1, len(images), dtype=torch.bool, device=device),
        text_tokens("", model.config.text_bytes)[None].to(device),
        torch.zeros(1, dtype=torch.bool, device=device),
    )
    resolution = model.mesh_resolution if args.resolution is None else args.resolution
    if args.resolution_xyz is not None:
        resolution = tuple(args.resolution_xyz)
    export_asset(
        model,
        field,
        args.output,
        resolution=resolution,
        texture_size=args.texture_size,
        atlas_face_group_size=args.atlas_face_group_size,
    )


if __name__ == "__main__":
    main()
