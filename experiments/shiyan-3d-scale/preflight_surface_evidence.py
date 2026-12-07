"""Check dense visible-surface lifting before the paired shape training run."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from object_frame import frame_objects
from shape_codec import (
    codec_from_checkpoint,
    decode_geometry,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.camera import camera_targets
from shiyan.three_d.data import image_tensor
from surface_lift import camera_surface_loss, surface_map_loss


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "surface-maps", "roster"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--camera-coordinates", action="store_true")
    args = parser.parse_args()
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.16)
    directory = args.dataset
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    lifted_state = {
        **state,
        "surface_lift": True,
        "surface_lift_view_context": True,
        "surface_lift_evidence_factor": 2,
        "surface_lift_camera_coordinates": args.camera_coordinates,
    }
    baseline = image_encoder_from_checkpoint(state).to(device).eval()
    baseline.load_state_dict(state["encoder"])
    candidate = image_encoder_from_checkpoint(lifted_state).to(device).eval()
    keys = candidate.load_state_dict(state["encoder"], strict=False)
    assert not keys.unexpected_keys
    assert set(keys.missing_keys) == {
        "surface_lift." + name for name in candidate.surface_lift.state_dict()
    }
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    center, scale = (tensor.to(device) for tensor in state["normalization"])
    manifest = json.loads((directory / "manifest.json").read_text())
    data = [r for r in manifest["assets"] if r["split"] == "train"]
    sources = {
        r["digest"]: Path(r["path"]).stem
        for r in json.loads((directory / "preparation.json").read_text())["sources"]
    }
    positions = {sources[r["digest"]]: i for i, r in enumerate(data)}
    roster = args.roster.read_text().split()
    pool = fixed_training_view_pool(manifest)
    results = []
    with np.load(args.surface_maps, allow_pickle=False) as archive:
        assert archive["digests"].tolist() == [r["digest"] for r in data]
        all_maps = archive["maps"]
    for name in (roster[6], roster[18]):
        index = positions[name]
        row = data[index]
        selected = fixed_training_view_indices(index, pool)
        with np.load(directory / row["file"], allow_pickle=False) as cache:
            photos = torch.stack(
                [image_tensor(photo) for photo in cache["images"][selected]]
            )
            xyz = torch.as_tensor(cache["points"][:512], device=device)[None]
            occupied = torch.as_tensor(cache["sdf"][:512] < 0, device=device)[None]
            recorded_cameras = camera_targets(
                torch.as_tensor(
                    cache["view_cameras"][selected], dtype=torch.float32, device=device
                ),
                torch.as_tensor(
                    cache["view_dimensions"][selected],
                    dtype=torch.float32,
                    device=device,
                ),
            )

        maps = torch.as_tensor(
            all_maps[index, selected], dtype=torch.float32, device=device
        )[None]
        images = photos[None].to(device)
        for count in (1, 8):
            present = torch.ones((1, count), device=device, dtype=torch.bool)
            rgb, visible = frame_objects(
                images[:, :count], present, surface_maps=maps[:, :count]
            )
            original = baseline(rgb, present)
            if args.teacher:
                features, encoded = candidate.encode_views(rgb, present)
                flags = torch.ones(count, dtype=torch.bool, device=device)
                code, predicted = candidate.fuse_views(
                    features,
                    encoded,
                    present,
                    return_surface=True,
                    surface_teacher=(visible[present], flags),
                )
            else:
                code, predicted = candidate(rgb, present, return_surface=True)
            torch.testing.assert_close(code, original, atol=0, rtol=0)
            if args.camera_coordinates:
                local_cost, pose_cost = camera_surface_loss(
                    predicted, visible[present], recorded_cameras[:count]
                )
                pos, mask = surface_map_loss(predicted.world, visible[present])
                pos = 0.5 * (local_cost + pos)
            else:
                pos, mask = surface_map_loss(predicted, visible[present])
            volume, _ = decode_geometry(codec, code * scale + center)
            logits = sample_volume_logits(volume, xyz)
            occupancy_loss = F.binary_cross_entropy_with_logits(
                logits, occupied.float()
            )
            (correction,) = torch.autograd.grad(
                occupancy_loss,
                candidate.surface_lift.refine[-1].weight,
                retain_graph=True,
            )
            (xyz_gradient,) = torch.autograd.grad(
                pos + 0.25 * mask,
                candidate.surface_lift.coordinates[-1].weight,
                retain_graph=args.camera_coordinates,
            )
            assert all(
                t.isfinite().all() and t.count_nonzero()
                for t in (correction, xyz_gradient)
            )
            pose_gradient = None
            if args.camera_coordinates:
                (pose_gradient,) = torch.autograd.grad(
                    pose_cost, candidate.surface_lift.camera_pose[-1].weight
                )
                assert pose_gradient.isfinite().all() and pose_gradient.count_nonzero()
            results.append(
                {
                    "asset": name,
                    "views": count,
                    "valid_visible_points": int(visible[..., 3, :, :].sum()),
                    "lift_geometry_gradient": correction.norm().item(),
                    "visible_xyz_gradient": xyz_gradient.norm().item(),
                    "pose_gradient": None
                    if pose_gradient is None
                    else pose_gradient.norm().item(),
                }
            )
    print(
        json.dumps(
            {
                "latent_side": candidate.surface_lift.side,
                "evidence_side": candidate.surface_lift.evidence_side,
                "added_trainable_parameters": sum(
                    p.numel() for p in candidate.surface_lift.parameters()
                ),
                "zero_initial_geometry_delta": True,
                "reference_xyz_guidance_checked": args.teacher,
                "camera_coordinates_checked": args.camera_coordinates,
                "checks": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
