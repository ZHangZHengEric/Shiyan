"""Find missed and excess material in labeled training probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
)
from uniform_geometry_probes import UniformGeometryProbes, load_interior_probes
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


def sample_errors(lattice, points, occupied, limit, rng):
    def wrong(chunk):
        predicted = sample_mesh_lattice(lattice, chunk[None])[0] > 0
        return predicted != occupied

    matched = points[torch.cat([wrong(chunk) for chunk in points.split(32768)])]
    if len(matched) > limit:
        draw = torch.randperm(len(matched), device=matched.device, generator=rng)[
            :limit
        ]
        matched = matched[draw]
    return matched.cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "checkpoint", "audit", "uniform", "interior", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--points-per-side", type=int, default=512)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = file_digest(manifest_path)
    inventory = [row for row in manifest["assets"] if row["split"] == "train"]
    keys = [row["digest"] for row in inventory]
    names = {
        row["digest"]: Path(row["path"]).stem
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    audit = json.loads(args.audit.read_text())
    rows = {row["asset"]: row for row in audit["rows"]}
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    counts = list(range(1, 9))
    if (
        args.output.exists()
        or args.points_per_side < 1
        or audit["split"] != "train"
        or audit["view_source"] != "fixed-training"
        or audit["view_counts"] != counts
        or Path(audit["geometry_checkpoint"]).resolve() != args.checkpoint.resolve()
        or audit["resolution"] != state["mesh_training_resolution"]
        or state["fixed_training_examples"] != digest
        or {names[k] for k in keys} != rows.keys()
        or len(rows) != len(keys)
        or not audit["mesh_coarse_displacement"]
    ):
        parser.error(
            "use a complete two-density OBJ audit from the starting checkpoint"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    uniform = UniformGeometryProbes(
        args.uniform, manifest_path, [(row, None) for row in inventory], 1, device
    )
    interior = load_interior_probes(args.interior, manifest_path, keys, device)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    head = mesh_head_from_checkpoint(state, coarse_displacement=True).to(device).eval()
    center, scale = (tensor.to(device) for tensor in state["normalization"])
    rng = torch.Generator(device=device).manual_seed(55291)
    points = np.zeros((len(keys), 8, 2, args.points_per_side, 3), dtype=np.float32)
    sizes = np.zeros(points.shape[:3], dtype=np.int32)
    pool = fixed_training_view_pool(manifest)
    for i, row in enumerate(inventory):
        name = names[row["digest"]]
        baseline = rows[name]
        fixed = fixed_training_view_indices(i, pool)
        scores = baseline["results"]
        if (
            fixed.tolist() != baseline["prepared_view_indices"]
            or [x["views"] for x in scores] != counts
        ):
            raise ValueError(f"fixed-photo order differs for {name}")
        if all(
            min(x["dense_mesh_iou"], x["paired_mesh_iou"])
            >= (0.7 if x["views"] == 1 else 0.9)
            for x in scores
        ):
            continue
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            photos = torch.stack(
                [image_tensor(photo) for photo in cache["images"][fixed]]
            )[None].to(device)
        outside = uniform.points[~uniform.occupied[i]]
        for views, code in encode_view_prefixes(
            encoder, photos, counts, state["object_frame"]
        ).items():
            volume, detail = decode_geometry(codec, code * scale + center)
            bounds = head.mesh_bounds(volume) if state["mesh_compact_bounds"] else None
            lattice = head.refined_lattice(
                volume, audit["resolution"], bounds=bounds, detail=detail
            )
            if bounds is not None:
                lattice = (*lattice, bounds)
            for side, candidates in enumerate((interior[i], outside)):
                bad = sample_errors(
                    lattice, candidates, side == 0, args.points_per_side, rng
                )
                points[i, views - 1, side, : len(bad)] = bad
                sizes[i, views - 1, side] = len(bad)
        print(
            json.dumps({"asset": name, "by_view_inside_outside": sizes[i].tolist()}),
            flush=True,
        )
    if not sizes.any():
        raise ValueError("no mesh errors were found in the training probes")
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            points=points,
            sizes=sizes,
            digests=keys,
            manifest_sha256=digest,
            checkpoint_sha256=file_digest(args.checkpoint),
        )


if __name__ == "__main__":
    main()
