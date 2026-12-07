"""Find physically small continuation adjustments on fixed training views."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    sample_mesh_lattice,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


class FixedSurfaceGrid(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.grid = grid

    def forward(self, volume, shape):
        return F.interpolate(
            self.grid[None, None], size=shape, mode="trilinear", align_corners=True
        )[:, 0]


def field_scores(lattice, points, truth):
    predicted = torch.cat(
        [
            sample_mesh_lattice(lattice, part)[0] > 0
            for part in points.split(32768, dim=1)
        ]
    )
    return [
        ((predicted[:n] & truth[:n]).sum() / (predicted[:n] | truth[:n]).sum()).item()
        for n in (len(truth), 65536)
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "teacher", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--views", type=int, nargs="+", default=list(range(2, 9)))
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not set(args.views) <= set(range(1, 9)):
        parser.error("use a new output with one to eight views")
    states = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (args.checkpoint, args.teacher)
    ]
    base, teacher = states
    manifest_path = args.dataset / "manifest.json"
    if any(s["fixed_training_examples"] != file_digest(manifest_path) for s in states):
        parser.error("checkpoints must use this fixed-photo dataset")
    manifest = json.loads(manifest_path.read_text())
    records = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "train"
    ]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    position, (index, row) = next(
        (j, (i, row))
        for j, (i, row) in enumerate(records)
        if sources[row["digest"]].stem == args.asset
    )
    indices = fixed_training_view_indices(position, fixed_training_view_pool(manifest))
    solid = Asset(sources[row["digest"]]).solid
    points = reference_uniform_points(
        np.random.default_rng(DEFAULT_UNIFORM_PROBE_SEED + index), 262144
    )
    truth = contains_in_batches(solid, points)
    independent = reference_uniform_points(
        np.random.default_rng([72105369, index]), 262144
    )
    independent_truth = contains_in_batches(solid, independent)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.27)
    x, y = torch.from_numpy(points).to(device)[None], torch.from_numpy(truth).to(device)
    x2 = torch.from_numpy(independent).to(device)[None]
    y2 = torch.from_numpy(independent_truth).to(device)
    encoder = image_encoder_from_checkpoint(base).to(device).eval()
    encoder.load_state_dict(base["encoder"])
    codec = codec_from_checkpoint(base).to(device).eval()
    codec.load_state_dict(base["codec"])
    base_head, teacher_head = [
        mesh_head_from_checkpoint(state).to(device).eval() for state in states
    ]
    baseline, trial = base_head.surface_offset_basis, teacher_head.surface_offset_basis
    rank = len(teacher["mesh_head"]["surface_offset_basis.basis"]) // 2
    if not torch.equal(baseline.basis[:rank], trial.basis[:rank]):
        parser.error(
            "teacher and deployment checkpoints must share the original offset grids"
        )
    center, scale = [value.to(device) for value in base["normalization"]]
    with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
        images = torch.stack(
            [image_tensor(image) for image in cache["images"][indices]]
        )[None].to(device)
    report = {
        "asset": args.asset,
        "checkpoint": str(args.checkpoint),
        "teacher": str(args.teacher),
        "prepared_view_indices": indices.tolist(),
        "results": [],
    }
    for count, code in encode_view_prefixes(
        encoder, images, args.views, base["object_frame"]
    ).items():
        volume, detail = decode_geometry(codec, code * scale + center)
        bounds = base_head.mesh_bounds(volume)
        descriptor = baseline.descriptor(volume)
        reference = (
            baseline.coefficients(descriptor) @ baseline.basis.flatten(1)
        ).reshape(baseline.basis.shape[1:])
        coefficients = trial.coefficients(descriptor)[:, rank:]
        delta = (coefficients @ trial.basis[rank:].flatten(1)).reshape(reference.shape)
        axis = torch.linspace(-1, 1, len(reference), device=device)
        ramps = [axis[:, None, None], axis[None, :, None], axis[None, None, :]]

        def corrected_field(factor, bias, direction, tilt):
            grid = reference + factor * delta + bias
            if direction is not None:
                grid = grid + tilt * ramps[direction]
            base_head.surface_offset_basis = FixedSurfaceGrid(grid)
            return base_head.refined_lattice(
                volume, base["mesh_training_resolution"], bounds=bounds, detail=detail
            )

        options = []
        factors = (
            np.linspace(1.025, 1.225, 9).tolist()
            if args.fine
            else (0.70, 0.85, 1.0, 1.15, 1.30)
        )
        biases = (
            np.linspace(-0.04, 0.04, 17).tolist()
            if args.fine
            else (-0.16, -0.08, -0.04, 0.0, 0.04, 0.08, 0.16)
        )
        for factor in factors:
            for bias in biases:
                scores = field_scores(
                    (*corrected_field(factor, bias, None, 0.0), bounds), x, y
                )
                options.append((min(scores), factor, bias, None, 0.0, scores))
        if args.fine:
            for _, factor, bias, _, _, _ in sorted(options, key=lambda item: -item[0])[
                :3
            ]:
                for direction in range(3):
                    for tilt in (-0.06, -0.03, 0.03, 0.06):
                        field = corrected_field(factor, bias, direction, tilt)
                        scores = field_scores((*field, bounds), x, y)
                        options.append(
                            (min(scores), factor, bias, direction, tilt, scores)
                        )
        shortlisted = sorted(options, key=lambda item: -item[0])[:5]
        verified = []
        for _, factor, bias, direction, tilt, estimated in shortlisted:
            field = corrected_field(factor, bias, direction, tilt)
            independent_iou = field_scores((*field, bounds), x2, y2)[0]
            vertices, faces = base_head.triangulate_lattice(*field, bounds=bounds)[0]
            actual = measure_obj(
                vertices.cpu().numpy(),
                faces.cpu().numpy(),
                points,
                truth,
                paired_probe_count=65536,
            )
            verified.append(
                {
                    "factor": factor,
                    "bias": bias,
                    "direction": direction,
                    "tilt": tilt,
                    "estimated_iou": estimated,
                    "independent_iou": independent_iou,
                    **actual,
                }
            )
            threshold = 0.70 if count == 1 else 0.90
            if (
                actual["watertight"]
                and min(actual["dense_mesh_iou"], actual["paired_mesh_iou"])
                >= threshold
            ):
                break
        best = max(
            verified,
            key=lambda result: min(result["dense_mesh_iou"], result["paired_mesh_iou"])
            if result["watertight"]
            else -1,
        )
        result = {"views": count, "best": best, "tested_obj": verified}
        report["results"].append(result)
        write_json(args.output, report)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
