"""Check a single global residual amplitude on actual fixed-photo OBJ meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_exported_geometry import (
    DEFAULT_UNIFORM_PROBE_SEED,
    contains_in_batches,
    measure_obj,
)
from diagnose_surface_correction import field_scores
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
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["fixed_training_examples"] != file_digest(manifest_path):
        parser.error("use the checkpoint's fixed training views")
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
    photos = fixed_training_view_indices(case, fixed_training_view_pool(manifest))
    solid = Asset(sources[row["digest"]]).solid
    points = reference_uniform_points(
        np.random.default_rng(DEFAULT_UNIFORM_PROBE_SEED + index), 262144
    )
    truth = contains_in_batches(solid, points)
    independent = reference_uniform_points(
        np.random.default_rng([3401137, index]), 262144
    )
    independent_truth = contains_in_batches(solid, independent)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.27)
    x, y = torch.from_numpy(points).to(device)[None], torch.from_numpy(truth).to(device)
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    head = mesh_head_from_checkpoint(state).to(device).eval()
    if head.world_logit_basis is None:
        parser.error("checkpoint has no world logit residual")
    original = head.world_logit_basis.basis.detach().clone()
    center, scale = [value.to(device) for value in state["normalization"]]
    with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
        images = torch.stack(
            [image_tensor(image) for image in cache["images"][photos]]
        )[None].to(device)
    decoded = {
        count: decode_geometry(codec, code * scale + center)
        for count, code in encode_view_prefixes(
            encoder, images, range(1, 9), state["object_frame"]
        ).items()
    }

    def lattice(count):
        volume, detail = decoded[count]
        bounds = head.mesh_bounds(volume)
        field = head.refined_lattice(
            volume, state["mesh_training_resolution"], bounds=bounds, detail=detail
        )
        return (*field, bounds)

    trials = []
    for amplitude in (0.94, 0.97, 0.99, 1.0, 1.01, 1.03, 1.06):
        for bias in (-0.18, -0.09, 0.0, 0.09, 0.18):
            head.world_logit_basis.basis.copy_(original * amplitude + bias)
            scores = [min(field_scores(lattice(count), x, y)) for count in range(2, 9)]
            trials.append((min(scores), amplitude, bias, scores))
    args.output.mkdir(parents=True)
    report = {
        "asset": args.asset,
        "source": str(args.checkpoint),
        "fixed_indices": photos.tolist(),
        "trials": [],
    }
    for _, amplitude, bias, approximate in sorted(trials, reverse=True)[:5]:
        head.world_logit_basis.basis.copy_(original * amplitude + bias)
        outputs = []
        for count in range(1, 9):
            fields, offsets, bounds = lattice(count)
            verts, faces = head.triangulate_lattice(fields, offsets, bounds=bounds)[0]
            result = measure_obj(
                verts.cpu().numpy(),
                faces.cpu().numpy(),
                points,
                truth,
                paired_probe_count=65536,
                probe_controls=[(3401137, independent, independent_truth)],
            )
            outputs.append({"views": count, **result})
        passed = all(
            row["watertight"]
            and min(row["dense_mesh_iou"], row["paired_mesh_iou"])
            >= (0.70 if row["views"] == 1 else 0.90)
            for row in outputs
        )
        report["trials"].append(
            {
                "amplitude": amplitude,
                "bias": bias,
                "approximate": approximate,
                "all_passed": passed,
                "results": outputs,
            }
        )
        write_json(args.output / "diagnostic.json", report)
        print(
            json.dumps({"amplitude": amplitude, "bias": bias, "all_passed": passed}),
            flush=True,
        )
        if passed:
            state["mesh_head"]["world_logit_basis.basis"] = (
                head.world_logit_basis.basis.cpu()
            )
            save_checkpoint(args.output / "model.pt", state)
            break


if __name__ == "__main__":
    main()
