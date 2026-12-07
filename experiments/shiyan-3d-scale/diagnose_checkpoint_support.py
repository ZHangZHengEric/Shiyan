"""Measure whether two RGB-to-mesh checkpoints make complementary geometry errors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from audit_exported_geometry import input_and_truth, occupancy_counts
from evaluate import occupancy_iou
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint, predicted_mesh_bounds


class ShapeModel:
    def __init__(self, path, manifest_digest, device):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state.get("fixed_training_examples") != manifest_digest
            or state.get("mesh_compact_bounds")
            or state.get("occupancy_fusion")
            or state.get("mesh_head") is None
        ):
            raise ValueError(f"expected a fixed-photo world-lattice checkpoint: {path}")
        self.encoder = image_encoder_from_checkpoint(state).to(device).eval()
        self.encoder.load_state_dict(state["encoder"])
        self.codec = codec_from_checkpoint(state).to(device).eval()
        self.codec.load_state_dict(state["codec"])
        self.mesh_head = mesh_head_from_checkpoint(state, coarse_displacement=True)
        self.mesh_head.to(device).eval()
        center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
        self.center, self.scale = center.to(device), scale.to(device)
        self.object_frame = state.get("object_frame", False)

    def codes(self, photos, counts):
        return encode_view_prefixes(self.encoder, photos, counts, self.object_frame)

    def logits(self, code, points, resolution):
        volume, detail = decode_geometry(self.codec, code * self.scale + self.center)
        bounds = predicted_mesh_bounds(volume)[0]
        lattice = self.mesh_head.refined_lattice(volume, resolution, detail=detail)
        logits = np.concatenate(
            [
                sample_mesh_lattice(lattice, chunk)[0].cpu().numpy()
                for chunk in points.split(32768, dim=1)
            ]
        )
        covered = ((points[0] >= bounds[0]) & (points[0] <= bounds[1])).all(dim=1)
        return logits, bounds.cpu().tolist(), covered.cpu().numpy()


def compare_logits(first, second, truth):
    first_inside, second_inside = first > 0, second > 0
    either, both = first_inside | second_inside, first_inside & second_inside
    scores = {
        "first": first_inside,
        "second": second_inside,
        "union": either,
        "intersection": both,
        "truth_selected": np.where(truth, either, both),
    }
    for weight in (0.25, 0.5, 0.75):
        scores[f"field_blend_{weight}"] = first * (1 - weight) + second * weight > 0
    return {
        name: {
            "iou": occupancy_iou(mask, truth),
            "occupancy": occupancy_counts(mask, truth),
        }
        for name, mask in scores.items()
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--views", type=int, nargs="+", choices=range(1, 9), default=(1, 8)
    )
    parser.add_argument("--asset", action="append", required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.audit.read_text())
    if (
        report["view_source"] != "fixed-training"
        or report["split"] != "train"
        or args.output.exists()
    ):
        parser.error("use a fixed-training OBJ report and a new output file")
    probes, resolution = report["dense_probe_count"], report["resolution"]
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    reference = {row["asset"]: row for row in report["rows"]}
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        False,
        False,
    )
    jobs = []
    train_rows = (
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == "train"
    )
    for rank, (index, row) in enumerate(train_rows):
        source = sources[row["digest"]]
        if source.stem not in args.asset:
            continue
        views = fixed_training_view_indices(rank, fixed_training_view_pool(manifest))
        if views.tolist() != reference[source.stem]["prepared_view_indices"]:
            raise ValueError(f"fixed photo indices differ for {source.stem}")
        fixed = (args.dataset / row["file"], views, False)
        jobs.append((index, row["digest"], source, settings, {}, False, probes, fixed))
    if {job[2].stem for job in jobs} != set(args.asset):
        parser.error("every requested asset must be in the fixed training report")
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    models = [
        ShapeModel(path, file_digest(manifest_path), device)
        for path in args.checkpoints
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as worker:
        for job, (photos, points, truth, _) in zip(
            jobs, worker.map(input_and_truth, jobs), strict=True
        ):
            name = job[2].stem
            expected = {
                v["views"]: v["dense_mesh_occupancy"]["reference"]
                for v in reference[name]["results"]
            }
            if any(expected[count] != int(truth.sum()) for count in args.views):
                raise ValueError(f"probe truth differs for {name}")
            photos = torch.stack([image_tensor(photo) for photo in photos])[None].to(
                device
            )
            points = torch.as_tensor(points, device=device)[None]
            codes = [model.codes(photos, args.views) for model in models]
            views = {}
            boxes = {}
            for count in args.views:
                first, second = [
                    model.logits(code[count], points, resolution)
                    for model, code in zip(models, codes, strict=True)
                ]
                views[count] = compare_logits(first[0], second[0], truth)
                boxes[count] = [
                    {
                        "bounds": bounds,
                        "excluded_reference": int((truth & ~covered).sum()),
                    }
                    for _, bounds, covered in (first, second)
                ]
            rows.append({"asset": name, "views": views, "predicted_bounds": boxes})
            print(
                json.dumps({"asset": name, "completed": len(rows), "total": len(jobs)}),
                flush=True,
            )
    write_json(
        args.output,
        {
            "checkpoints": [str(path) for path in args.checkpoints],
            "audit": str(args.audit),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
