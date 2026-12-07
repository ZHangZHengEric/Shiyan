"""Compare fixed-photo subsets through the full learned OBJ reconstruction."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from audit_exported_geometry import (
    DEFAULT_UNIFORM_PROBE_SEED,
    contains_in_batches,
    measure_obj,
)
from evaluate import reference_uniform_points
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--count", type=int, default=4, choices=range(2, 8))
    parser.add_argument("--swap-z-bounds", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["fixed_training_examples"] != file_digest(manifest_path):
        parser.error("checkpoint must use the same fixed training views")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    records = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "train"
    ]
    case, (index, row) = next(
        (case, (index, row))
        for case, (index, row) in enumerate(records)
        if sources[row["digest"]].stem == args.asset
    )
    indices = fixed_training_view_indices(case, fixed_training_view_pool(manifest))
    solid = Asset(sources[row["digest"]]).solid
    probes = reference_uniform_points(
        np.random.default_rng(DEFAULT_UNIFORM_PROBE_SEED + index), 262144
    )
    truth = contains_in_batches(solid, probes)
    independent = reference_uniform_points(
        np.random.default_rng([3947128, index]), 262144
    )
    independent_truth = contains_in_batches(solid, independent)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    encoder = image_encoder_from_checkpoint(checkpoint).to(device).eval()
    encoder.load_state_dict(checkpoint["encoder"])
    codec = codec_from_checkpoint(checkpoint).to(device).eval()
    codec.load_state_dict(checkpoint["codec"])
    mesh_head = mesh_head_from_checkpoint(checkpoint).to(device).eval()
    center, scale = [value.to(device) for value in checkpoint["normalization"]]
    with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
        images = torch.stack(
            [image_tensor(photo) for photo in cache["images"][indices]]
        )[None].to(device)

    def encode_subset(subset):
        code = encode_view_prefixes(
            encoder, images[:, list(subset)], (len(subset),), checkpoint["object_frame"]
        )[len(subset)]
        return decode_geometry(codec, code * scale + center)

    original = tuple(range(args.count))
    subsets = [(original, "original", None)]
    if args.swap_z_bounds:
        for n in (args.count - 1, args.count + 1, 8):
            volume, _ = encode_subset(tuple(range(n)))
            subsets.append(
                (original, f"z_from_{n}", mesh_head.mesh_bounds(volume)[..., 2])
            )
    else:
        drop = list(itertools.combinations(range(args.count), args.count - 1))
        subsets.extend((subset, "drop", None) for subset in drop)
        subsets.extend(((*subset, args.count), "replace", None) for subset in drop)
    report = {
        "asset": args.asset,
        "checkpoint": str(args.checkpoint),
        "fixed_indices": indices.tolist(),
        "results": [],
    }
    for subset, mode, z_bounds in subsets:
        volume, detail = encode_subset(subset)
        bounds = mesh_head.mesh_bounds(volume)
        if z_bounds is not None:
            bounds[..., 2] = z_bounds
        field = mesh_head.refined_lattice(
            volume, checkpoint["mesh_training_resolution"], bounds=bounds, detail=detail
        )
        vertices, faces = mesh_head.triangulate_lattice(*field, bounds=bounds)[0]
        result = measure_obj(
            vertices.cpu().numpy(),
            faces.cpu().numpy(),
            probes,
            truth,
            paired_probe_count=65536,
            probe_controls=[(3947128, independent, independent_truth)],
        )
        outside = (
            (probes < bounds[0, 0].cpu().numpy())
            | (probes > bounds[0, 1].cpu().numpy())
        ).any(1)
        result.update(
            mode=mode,
            photo_slots=[i + 1 for i in subset],
            bounds=bounds[0].tolist(),
            true_probes_outside_bounds=int((truth & outside).sum()),
        )
        report["results"].append(result)
        write_json(args.output, report)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
