"""Check how predicted mesh bounds trade sampling density for retained geometry."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

import evaluate
from diagnose_view_spread import cached_assets, geometry_modules
from native_codec import decode_geometry
from shape_codec import encode_view_prefixes, sample_volume_logits
from shiyan.three_d.data import image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint, predicted_mesh_bounds


COUNTS = (1, 2, 3, 8)


def measure(volume, points, labels, head, expected):
    prediction = sample_volume_logits(volume, points[None])[0] > 0
    reference = points[labels]
    observed = {
        "predicted": int(prediction.sum()),
        "reference": len(reference),
        "intersection": int((prediction & labels).sum()),
    }
    if any(
        abs(expected[key] - observed[key]) > 1 for key in ("predicted", "intersection")
    ):
        raise ValueError("RGB prediction differs from the official replay")
    if observed["reference"] != expected["reference"]:
        raise ValueError("The supplied probes differ from the official reference")
    scores = {}
    for name, bounds in (
        ("padded_box", predicted_mesh_bounds(volume)),
        ("thin_axes", head.mesh_bounds(volume)),
    ):
        low, high = bounds[0]
        span_ratio = (high - low) / 2
        retained = int(((reference >= low) & (reference <= high)).all(dim=1).sum())
        scores[name] = {
            "retained_reference_probes": retained,
            "reference_fraction_in_box": retained / len(reference),
            "span_ratio_per_axis": span_ratio.tolist(),
        }
    return scores


def summarize(rows):
    summary = {}
    for count in map(str, COUNTS):
        gate = 0.7 if count == "1" else 0.9
        summary[count] = {}
        for mode in ("padded_box", "thin_axes"):
            observations = [row["views"][count][mode] for row in rows]
            recall = [item["reference_fraction_in_box"] for item in observations]
            narrowed = [
                min(item["span_ratio_per_axis"])
                for item in observations
                if min(item["span_ratio_per_axis"]) < 0.98
            ]
            summary[count][mode] = {
                "mean_reference_fraction_in_box": mean(recall),
                "assets_with_narrower_axis": len(narrowed),
                "median_narrowest_axis_ratio_when_narrowed": median(narrowed)
                if narrowed
                else None,
                "cannot_reach_iou_gate_inside_box": sum(
                    value < gate for value in recall
                ),
            }
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reference-cache", "audit", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    expected = {row["asset"]: row["results"] for row in audit["rows"]}
    assets = list(cached_assets(args.dataset, audit["split"], args.reference_cache))
    if (
        args.output.exists()
        or audit["view_source"] != "held-out"
        or args.checkpoint.resolve() != Path(audit["geometry_checkpoint"]).resolve()
        or not assets
        or len(assets) != len(expected)
        or len(expected) != len(audit["rows"])
        or {name for name, _ in assets} != expected.keys()
    ):
        parser.error(
            "use a new output and the checkpoint and full split from a held-out audit"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    encoder, codec, center, scale, framed = geometry_modules(args.checkpoint, device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    head = mesh_head_from_checkpoint(state, thin_axis_bounds=True).to(device).eval()
    order = np.random.default_rng(114).permutation(8)
    rows = []
    for name, cache in assets:
        points, truth, count, _, _, (rgb, *_) = evaluate.read_reference(cache)
        probes = torch.as_tensor(points[:count], device=device)
        labels = torch.as_tensor(truth[:count], device=device, dtype=torch.bool)
        reference_count = int(labels.sum())
        if reference_count == 0:
            raise ValueError(f"Reference occupancy is empty for {name}")
        images = torch.stack([image_tensor(rgb[index]) for index in order])[None].to(
            device
        )
        codes = encode_view_prefixes(encoder, images, COUNTS, framed)
        scores = {}
        for views, code in codes.items():
            volume, _ = decode_geometry(codec, code * scale + center)
            entry = expected[name][views - 1]["replayed_field_occupancy"]
            scores[str(views)] = measure(volume, probes, labels, head, entry)
        rows.append(
            {"asset": name, "reference_probes": reference_count, "views": scores}
        )
        if len(rows) % 10 == 0:
            print(
                json.dumps({"processed": len(rows), "total": len(assets)}), flush=True
            )
    ordered = sorted(rows, key=lambda row: (row["reference_probes"], row["asset"]))
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "assets": len(rows),
            "all": summarize(rows),
            "lowest_volume_quartile": summarize(ordered[: max(1, len(ordered) // 4)]),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
