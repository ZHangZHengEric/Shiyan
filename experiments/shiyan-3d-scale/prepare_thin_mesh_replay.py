"""Build geometric error supervision for the lowest occupied-volume training quartile."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_codec import decode_geometry
from prepare_mesh_error_replay import sample_errors
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
)
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint
from uniform_geometry_probes import UniformGeometryProbes, load_interior_probes


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "uniform", "interior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--points-per-side", type=int, default=128)
    args = parser.parse_args()
    if args.points_per_side < 1 or args.output.exists():
        parser.error("use a positive point count and a new output path")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = file_digest(manifest_path)
    records = [(r, "image") for r in manifest["assets"] if r["split"] == "train"]
    keys = [r["digest"] for r, _ in records]
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if model["fixed_training_examples"] != digest or len(set(keys)) != len(keys):
        parser.error("training split and fixed photos must match the checkpoint")
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.14)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uniform = UniformGeometryProbes(args.uniform, manifest_path, records, 1, device)
    interior = load_interior_probes(args.interior, manifest_path, keys, device)
    codec = codec_from_checkpoint(model).to(device).eval()
    codec.load_state_dict(model["codec"], strict=True)
    encoder = image_encoder_from_checkpoint(model).to(device).eval()
    encoder.load_state_dict(model["encoder"], strict=True)
    head = mesh_head_from_checkpoint(model).to(device).eval()
    center, scale = [v.to(device) for v in model["normalization"]]
    rng = torch.Generator(device=device).manual_seed(30917)
    points = np.zeros((len(keys), 8, 2, args.points_per_side, 3), dtype=np.float32)
    sizes = np.zeros(points.shape[:3], dtype=np.int32)
    pool = fixed_training_view_pool(manifest)
    volume_counts = uniform.occupied.sum(1).cpu().tolist()
    roster = sorted(
        range(len(keys)), key=lambda index: (volume_counts[index], keys[index])
    )[: len(keys) // 4]
    assert roster and volume_counts[roster[0]] > 0
    resolution = model["mesh_training_resolution"]
    for done, index in enumerate(roster, 1):
        row, _ = records[index]
        views = fixed_training_view_indices(index, pool)
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [image_tensor(photo) for photo in cache["images"][views]]
            )[None].to(device)
        outside = uniform.points[~uniform.occupied[index]]
        for view, code in encode_view_prefixes(
            encoder, images, tuple(range(1, 9)), model["object_frame"]
        ).items():
            volume, detail = decode_geometry(codec, code * scale + center)
            bounds = (
                head.mesh_bounds(volume)
                if model.get("mesh_compact_bounds", False)
                else None
            )
            lattice = head.refined_lattice(
                volume, resolution, bounds=bounds, detail=detail
            )
            if bounds is not None:
                lattice = (*lattice, bounds)
            for side, candidates in enumerate((interior[index], outside)):
                selected = sample_errors(
                    lattice, candidates, side == 0, args.points_per_side, rng
                )
                points[index, view - 1, side, : len(selected)] = selected
                sizes[index, view - 1, side] = len(selected)
        if done % 25 == 0 or done == len(roster):
            print(
                json.dumps({"assets_labeled": done, "assets_selected": len(roster)}),
                flush=True,
            )
    if not sizes.any(axis=(0, 1)).all():
        raise ValueError(
            "both missed and excess occupancy must exist in the selected cohort"
        )
    temp = args.output.with_suffix(".tmp")
    with temp.open("xb") as out:
        np.savez_compressed(
            out,
            points=points,
            sizes=sizes,
            digests=keys,
            manifest_sha256=digest,
            checkpoint_sha256=file_digest(args.checkpoint),
        )
    temp.replace(args.output)
    print(
        json.dumps(
            {
                "training_assets": len(keys),
                "selected_assets": len(roster),
                "selected_with_errors": int((sizes.sum(axis=(1, 2)) > 0).sum()),
                "reference_probe_count_range": [
                    volume_counts[roster[0]],
                    volume_counts[roster[-1]],
                ],
                "replayed_missed_points": int(sizes[:, :, 0].sum()),
                "replayed_excess_points": int(sizes[:, :, 1].sum()),
                "training_resolution": resolution,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
