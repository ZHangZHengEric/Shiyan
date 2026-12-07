"""Find persistent sign errors on a training-only lattice corner archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grid_boundary_supervision import GridBoundaryTargets
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
)
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = file_digest(manifest_path)
    audit = json.loads(args.audit.read_text())
    reference = {r["asset"]: r["prepared_view_indices"] for r in audit["rows"]}
    sources = {
        row["digest"]: Path(row["path"]).stem
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    training = [row for row in manifest["assets"] if row["split"] == "train"]
    digests = [row["digest"] for row in training]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        args.output.exists()
        or audit["split"] != "train"
        or audit["view_source"] != "fixed-training"
        or audit["resolution"] != args.resolution
        or state.get("fixed_training_examples") != digest
        or state.get("mesh_head") is None
        or {sources[k] for k in digests} != reference.keys()
    ):
        parser.error("use matching training assets, fixed photos, and a new output")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    archive = GridBoundaryTargets(
        args.targets, manifest_path, digests, args.resolution, device
    )
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    head = mesh_head_from_checkpoint(state, coarse_displacement=True).to(device).eval()
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    errors, masks = [], []
    for i, row in enumerate(training):
        name = sources[row["digest"]]
        fixed = fixed_training_view_indices(i, fixed_training_view_pool(manifest))
        if fixed.tolist() != reference[name]:
            raise ValueError(f"fixed-photo order differs for {name}")
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            photos = torch.stack(
                [image_tensor(photo) for photo in cache["images"][fixed]]
            )[None].to(device)
        points, sdf = archive.world_points(torch.tensor([i], device=device))
        truth = sdf < 0
        valid = sdf.abs() > 1e-7
        score = torch.zeros_like(sdf, dtype=torch.uint8)
        mask = torch.zeros_like(score)
        for views, code in encode_view_prefixes(
            encoder, photos, range(1, 9), state.get("object_frame", False)
        ).items():
            volume, detail = decode_geometry(codec, code * scale + center)
            bounds = (
                head.mesh_bounds(volume) if state.get("mesh_compact_bounds") else None
            )
            fields, offsets = head.refined_lattice(
                volume, args.resolution, bounds=bounds, detail=detail
            )
            lattice = (fields, offsets) if bounds is None else (fields, offsets, bounds)
            logits = torch.cat(
                [
                    sample_mesh_lattice(lattice, chunk)
                    for chunk in points.split(32768, dim=1)
                ],
                dim=1,
            )
            wrong = (((logits > 0) != truth) & valid).to(torch.uint8)
            score += wrong
            mask |= wrong << (views - 1)
        errors.append(score[0].cpu().numpy())
        masks.append(mask[0].cpu().numpy())
        print(
            json.dumps(
                {
                    "asset": name,
                    "persistent_errors": int((score >= 4).sum()),
                    "total_sites": score.numel(),
                }
            ),
            flush=True,
        )
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            digests=np.asarray(digests),
            manifest_sha256=digest,
            targets_sha256=file_digest(args.targets),
            error_count=np.stack(errors),
            error_views=np.stack(masks),
            view_count=8,
            geometry_checkpoint_sha256=file_digest(args.checkpoint),
        )


if __name__ == "__main__":
    main()
