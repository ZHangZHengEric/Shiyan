"""Measure how changing photo weights affects an existing mean-pooled checkpoint."""

import argparse
from itertools import combinations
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


PAIRS = tuple(combinations(range(3), 2))


def measure(modules, images, probes, truth, expected, device):
    encoder, codec, center, scale, framed = modules
    present = torch.ones(images.shape[:2], device=device, dtype=torch.bool)
    if framed:
        images = frame_objects(images, present)
    features, codes = encoder.encode_views(images, present)
    triple = encoder.fuse_views(features, codes, present)
    if not torch.allclose(
        triple.flatten(1), codes.mean(dim=0, keepdim=True), atol=1e-6, rtol=1e-6
    ):
        raise ValueError("Expected direct mean pooling without other fusion")

    pair_latents = torch.stack([codes[list(pair)].mean(dim=0) for pair in PAIRS])
    distances = torch.stack([(codes[i] - codes[j]).square().mean() for i, j in PAIRS])
    closest = int(distances.argmin())
    extra = 3 - sum(PAIRS[closest])
    damped = torch.lerp(pair_latents[closest], codes[extra], 1 / 6)
    latents = [*pair_latents, triple.flatten(), damped]
    predictions = []
    for start in range(0, len(latents), 2):
        code = torch.stack(latents[start : start + 2]).reshape(-1, *triple.shape[1:])
        field, _ = decode_geometry(codec, code * scale + center)
        predictions.extend(
            sample_volume_logits(field, probes[None].expand(len(code), -1, -1)) > 0
        )

    reference = int(truth.sum())
    if reference == 0:
        raise ValueError("The held-out reference has no occupied probes")
    counts = [
        (int(prediction.sum()), int((prediction & truth).sum()))
        for prediction in predictions
    ]
    scores = [
        overlap / (reference + predicted - overlap) for predicted, overlap in counts
    ]
    for pred_index, before in zip((0, 3), expected, strict=True):
        if before["reference"] != reference or any(
            abs(observed - before[key]) > 1
            for key, observed in zip(
                ("predicted", "intersection"), counts[pred_index], strict=True
            )
        ):
            raise ValueError("Official two- or three-photo field did not replay")

    return {
        "original_pair": scores[0],
        "mean_triplet": scores[3],
        "closest_latent_pair": scores[closest],
        "damp_distant_photo": scores[4],
        "best_pair_with_reference": max(scores[:3]),
    }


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
        or len(rows) != len(audit["rows"])
        or set(rows) != {name for name, _ in assets}
    ):
        parser.error(
            "use a new output and the checkpoint and full split from a held-out audit"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    modules = geometry_modules(args.checkpoint, device)
    order = np.random.default_rng(114).permutation(8)[:3]
    measured = []
    for name, cache in assets:
        points, inside, count, _, _, (rgb, *_) = evaluate.read_reference(cache)
        probes = torch.as_tensor(points[:count], device=device)
        truth = torch.as_tensor(inside[:count], device=device, dtype=torch.bool)
        images = torch.stack([image_tensor(rgb[index]) for index in order])[None].to(
            device
        )
        expected = [rows[name][index]["replayed_field_occupancy"] for index in (1, 2)]
        scores = measure(modules, images, probes, truth, expected, device)
        measured.append({"asset": name, **scores})
        if len(measured) % 10 == 0:
            print(
                json.dumps({"processed": len(measured), "total": len(assets)}),
                flush=True,
            )

    baseline = np.array([row["mean_triplet"] for row in measured])
    bootstrap = np.random.default_rng(1807).integers(
        len(measured), size=(4000, len(measured))
    )
    summary = {}
    for variant in scores:
        scores_array = np.array([row[variant] for row in measured])
        changes = scores_array - baseline
        summary[variant] = {
            "mean_iou": float(scores_array.mean()),
            "passing_090": int((scores_array >= 0.9).sum()),
            "change_vs_mean_triplet_ci95": np.quantile(
                changes[bootstrap].mean(axis=1), (0.025, 0.975)
            ).tolist(),
        }
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": audit["split"],
            "score": "occupancy field on the held-out audit probes",
            "reference_selected_variant": "best_pair_with_reference",
            "summary": summary,
            "rows": measured,
        },
    )


if __name__ == "__main__":
    main()
