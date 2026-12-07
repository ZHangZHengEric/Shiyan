"""Validate paired ray labels and the end-to-end geometry gradient."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from mesh_ray_intervals import (
    FullRayBoundaryTargets,
    axis_crossings,
    paired_profile_loss,
)
from shape_codec import (
    codec_from_checkpoint,
    decode_geometry,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    mesh_paired_ray_profile_loss,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


def check_analytic(*, balance_sides=False):
    boxes = [
        trimesh.creation.box(
            extents=(0.05, 0.8, 0.8),
            transform=trimesh.transformations.translation_matrix([x, 0, 0]),
        )
        for x in (-0.2, 0.2)
    ]
    probes, width, _ = axis_crossings(
        trimesh.util.concatenate(boxes),
        0,
        4,
        np.random.default_rng(724),
        paired_profiles=True,
    )
    np.testing.assert_allclose(width, 0.05)
    assert len(probes) == 32
    expected = np.where(probes[:, 2, 0] < 0, -0.2, 0.2)
    np.testing.assert_allclose(probes[:, 2, 0], expected)
    points = torch.zeros(1, 1, 5, 3)
    points[0, 0, :, 0] = torch.tensor([-0.3, -0.2, 0.0, 0.2, 0.3])
    logits = torch.tensor([[[-2.0, 0.0, 2.0, 0.0, -2.0]]])
    target = paired_profile_loss(logits, points, balance_sides=balance_sides)
    gradients = {}
    for bias in (-0.5, 0.5, -3.0, 3.0):
        shift = torch.tensor(bias, requires_grad=True)
        loss = paired_profile_loss(logits + shift, points, balance_sides=balance_sides)
        (derivative,) = torch.autograd.grad(loss, shift)
        assert torch.isfinite(derivative) and (derivative * bias).item() > 0
        assert loss > target
        gradients[str(bias)] = derivative.item()
    narrow = points.clone()
    narrow[0, 0, (0, 4), 0] = torch.tensor([-0.201, 0.201])
    wide_loss = paired_profile_loss(logits + 0.5, points, balance_sides=balance_sides)
    narrow_loss = paired_profile_loss(logits + 0.5, narrow, balance_sides=balance_sides)
    if balance_sides:
        torch.testing.assert_close(wide_loss, narrow_loss)
    else:
        assert wide_loss > narrow_loss
    return {
        "ray_intervals": len(probes),
        "expected_width": 0.05,
        "wide_and_narrow_exterior_error": [wide_loss.item(), narrow_loss.item()],
        "bias_gradients": gradients,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "targets", "roster"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--balance-sides", action="store_true")
    args = parser.parse_args()
    analytic = check_analytic(balance_sides=args.balance_sides)
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.15)
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    row_by_asset = {sources[row["digest"]].stem: i for i, row in enumerate(rows)}
    roster = args.roster.read_text().split()
    assert len(roster) == len(set(roster)) == 36
    targets = FullRayBoundaryTargets(
        args.targets,
        manifest_path,
        [row["digest"] for row in rows],
        device,
        paired_profiles=True,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    mesh = mesh_head_from_checkpoint(state).to(device).eval().requires_grad_(False)
    center, scale = (tensor.to(device) for tensor in state["normalization"])
    assert not state.get("mesh_compact_bounds")
    resolution = state.get("mesh_training_resolution") or 128
    pool = fixed_training_view_pool(manifest)
    report = []
    for name in (roster[6], roster[18]):
        index = row_by_asset[name]
        row = rows[index]
        points = targets.draw_boundaries(torch.tensor([index], device=device))
        xyz = points[0][:, [0, 2, 4], :].detach().cpu().numpy()
        labels = (
            Asset(sources[row["digest"]]).contains(xyz.reshape(-1, 3)).reshape(-1, 3)
        )
        expected = np.broadcast_to([False, True, False], labels.shape)
        np.testing.assert_array_equal(labels, expected)
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            photos = cache["images"][fixed_training_view_indices(index, pool)]
        images = torch.stack([image_tensor(photo) for photo in photos])[None].to(device)
        for views in (1, 8):
            prefix = encode_view_prefixes(
                encoder, images, (views,), state["object_frame"]
            )[views]
            volume, detail = decode_geometry(codec, prefix * scale + center)
            fields, offsets = mesh.refined_lattice(volume, resolution, detail=detail)
            loss = mesh_paired_ray_profile_loss(
                (fields, offsets), points, balance_sides=args.balance_sides
            )
            gradients = torch.autograd.grad(
                loss, (encoder.encoder[0].weight, fields, offsets)
            )
            assert all(
                value.isfinite().all() and value.count_nonzero() for value in gradients
            )
            report.append(
                {
                    "asset": name,
                    "views": views,
                    "verified_occupancy_points": int(labels.size),
                    "loss": float(loss.detach()),
                    "image_stem_gradient_norm": float(gradients[0].norm()),
                    "field_gradient_norm": float(gradients[1].norm()),
                    "displacement_gradient_norm": float(gradients[2].norm()),
                }
            )
    print(
        json.dumps(
            {"analytic": analytic, "assets": len(rows), "checks": report}, indent=2
        )
    )


if __name__ == "__main__":
    main()
