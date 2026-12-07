"""Verify local tangent-plane distances on real, photo-conditioned mesh fields."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from shape_codec import (
    codec_from_checkpoint,
    decode_geometry,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    match_surface_normals,
    refine_training_lattice,
)
from shiyan.three_d.data import image_tensor
from shiyan.three_d.mesh_head import (
    local_plane_distance,
    mesh_head_from_checkpoint,
    mesh_surface_loss,
)


def check_direction():
    delta = torch.tensor([[0.02, 0.0, 0.01]], requires_grad=True)
    normal = torch.tensor([[0.0, 0.0, 1.0]])
    exact = delta.square().sum(dim=-1)
    result = local_plane_distance(delta, normal, normal, exact)
    (gradient,) = torch.autograd.grad(result.sum(), delta)
    direction_scale = gradient / (2 * delta.detach()).clamp_min(1e-8)
    assert torch.allclose(direction_scale[:, 2], torch.ones(1))
    assert 0 < direction_scale[0, 0] < 0.5
    orthogonal = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(
        local_plane_distance(delta, orthogonal, normal, exact), exact
    )
    return {"tangent_gradient_ratio": direction_scale[0, 0].item()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "brackets", "roster"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    analytic = check_direction()
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.16)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"]).stem
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [row for row in manifest["assets"] if row["split"] == "train"]
    indexes = {sources[row["digest"]]: index for index, row in enumerate(train)}
    pool = fixed_training_view_pool(manifest)
    encoder = (
        image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    head = mesh_head_from_checkpoint(state).to(device).eval().requires_grad_(False)
    center, scale = (tensor.to(device) for tensor in state["normalization"])
    roster = args.roster.read_text().split()
    assert len(roster) == len(set(roster)) == 36
    checks = []
    with np.load(args.brackets, allow_pickle=False) as archive:
        labels = dict(
            zip(
                archive["digests"],
                zip(archive["points"], archive["sdf"], strict=True),
                strict=True,
            )
        )
    for name in (roster[6], roster[18]):
        index = indexes[name]
        row = train[index]
        photos = fixed_training_view_indices(index, pool)
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack([image_tensor(im) for im in cache["images"][photos]])[
                None
            ].to(device)
            ref = torch.from_numpy(cache["surface"][:384])[None].to(device)
        points, sdf = (
            torch.from_numpy(v[:512])[None].to(device) for v in labels[row["digest"]]
        )
        normals = match_surface_normals(ref, points, sdf)
        assert normals.count_nonzero()
        with torch.no_grad():
            prefixes = encode_view_prefixes(
                encoder, images, (1, 8), state["object_frame"]
            )
        for views, prefix in prefixes.items():
            latent = prefix.detach().requires_grad_()
            volume, detail = decode_geometry(codec, latent * scale + center)
            field = refine_training_lattice(head, volume, 128, detail=detail)
            torch.manual_seed(61279)
            baseline = mesh_surface_loss(head, volume, ref, 384, lattice=field)
            torch.manual_seed(61279)
            replacement = mesh_surface_loss(
                head, volume, ref, 384, lattice=field, target_normals=normals
            )
            assert replacement < baseline
            gradients = torch.autograd.grad(replacement, (latent, *field[:2]))
            assert all(g.isfinite().all() and g.count_nonzero() for g in gradients)
            checks.append(
                {
                    "asset": name,
                    "views": views,
                    "matched_normals": int(normals.norm(dim=-1).count_nonzero()),
                    "original_surface_loss": baseline.item(),
                    "local_plane_loss": replacement.item(),
                    "latent_gradient_norm": gradients[0].norm().item(),
                }
            )
    print(json.dumps({"analytic": analytic, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
