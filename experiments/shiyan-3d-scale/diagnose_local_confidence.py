"""Disable only the learned photo weights and compare reconstruction on identical probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import evaluate
from diagnose_view_spread import cached_assets, geometry_modules
from native_codec import decode_geometry
from object_frame import frame_objects
from shape_codec import sample_volume_logits
from shiyan.three_d.data import image_tensor, write_json


COUNTS = (1, 2, 3, 8)


def measure(modules, images, probes, truth, official):
    encoder, codec, center, scale, framed = modules
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    if framed:
        images = frame_objects(images, present)
    features, codes = encoder.encode_views(images, present)
    reference = int(truth.sum())
    if reference == 0:
        raise ValueError("Expected a nonempty reference volume")
    scores = {}
    for count in COUNTS:
        active = present[:, :count]
        codes_for_count = codes[:count]
        learned = encoder.fuse_views(features[:count], codes_for_count, active)
        uniform = codes_for_count.mean(dim=0).reshape_as(learned)
        if count == 1 and not torch.equal(learned, uniform):
            raise ValueError("Single-photo output must not depend on fusion")
        latents = torch.cat((learned, uniform))
        volumes, _ = decode_geometry(codec, latents * scale + center)
        predicted = sample_volume_logits(volumes, probes[None].expand(2, -1, -1)) > 0
        overlap = (predicted & truth).sum(dim=1).tolist()
        totals = predicted.sum(dim=1).tolist()
        before = official[count - 1]["replayed_field_occupancy"]
        if (
            before["reference"] != reference
            or abs(before["intersection"] - overlap[0]) > 1
            or abs(before["predicted"] - totals[0]) > 1
        ):
            raise ValueError(f"The {count}-photo field differs from the official audit")
        scores[str(count)] = {
            "learned_and_uniform_iou": [
                intersection / (reference + total - intersection)
                for intersection, total in zip(overlap, totals, strict=True)
            ],
            "different_probe_signs": int((predicted[0] != predicted[1]).sum()),
        }
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reference-cache", "audit", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    rows = {row["asset"]: row["results"] for row in audit["rows"]}
    assets = list(cached_assets(args.dataset, audit["split"], args.reference_cache))
    if (
        args.output.exists()
        or audit["view_source"] != "held-out"
        or args.checkpoint.resolve() != Path(audit["geometry_checkpoint"]).resolve()
        or not assets
        or len(assets) != len(rows)
        or len(rows) != len(audit["rows"])
        or {name for name, _ in assets} != rows.keys()
    ):
        parser.error("use a new output and the matching full held-out OBJ audit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    modules = geometry_modules(args.checkpoint, device)
    encoder = modules[0]
    if encoder.confidence is None or any(
        getattr(encoder, name, None) is not None
        for name in (
            "fusion",
            "patch_refinement",
            "surface_lift",
            "ray_fusion",
            "latent_adapter",
            "single_view_context",
            "fine_image",
        )
    ):
        parser.error("expected mean pooling with only a learned confidence correction")
    order = np.random.default_rng(114).permutation(8)
    measured = []
    for name, cache in assets:
        points, truth, count, _, _, (rgb, *_) = evaluate.read_reference(cache)
        probes = torch.as_tensor(points[:count], device=device)
        labels = torch.as_tensor(truth[:count], device=device, dtype=torch.bool)
        images = torch.stack([image_tensor(rgb[index]) for index in order])[None].to(
            device
        )
        measured.append(
            {
                "asset": name,
                "views": measure(modules, images, probes, labels, rows[name]),
            }
        )
        if len(measured) % 10 == 0:
            print(
                json.dumps({"processed": len(measured), "total": len(assets)}),
                flush=True,
            )

    summary = {}
    bootstrap = np.random.default_rng(9021).integers(
        len(measured), size=(4000, len(measured))
    )
    for count in map(str, COUNTS):
        cases = [row["views"][count] for row in measured]
        values = np.array([item["learned_and_uniform_iou"] for item in cases])
        changes = values[:, 0] - values[:, 1]
        summary[count] = {
            "learned_and_uniform_mean_iou": values.mean(axis=0).tolist(),
            "paired_change_ci95": np.quantile(
                changes[bootstrap].mean(axis=1), (0.025, 0.975)
            ).tolist(),
            "mean_changed_probe_signs": float(
                np.mean([item["different_probe_signs"] for item in cases])
            ),
        }
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": audit["split"],
            "assets": len(measured),
            "summary": summary,
            "rows": measured,
        },
    )


if __name__ == "__main__":
    main()
