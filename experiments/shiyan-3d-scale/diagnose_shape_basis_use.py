"""Measure the new shape directions on fixed RGB, with and without reference assistance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import isfinite
import multiprocessing
from pathlib import Path
from statistics import mean

import torch

from audit_exported_geometry import input_and_truth
from diagnose_view_spread import geometry_modules
from evaluate import REFERENCE_UNIFORM_POINT_COUNT
from native_codec import decode_geometry
from shape_codec import (
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    load_optimized_latents,
    sample_volume_logits,
    shape_basis_cohort_weights,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json


VIEW_COUNTS = (1, 2, 8)
VARIANTS = ("rgb", "without_new_directions", "reference_new_directions")


@torch.inference_mode()
def score(modules, inputs, teacher, retained, scales=()):
    encoder, codec, center, scale, framed = modules
    photos, xyz, truth, _ = inputs
    device = center.device
    images = torch.stack([image_tensor(photo) for photo in photos])[None].to(device)
    xyz = torch.from_numpy(xyz)[None].to(device)
    truth = torch.from_numpy(truth).to(device)
    rgb = encode_view_prefixes(encoder, images, VIEW_COUNTS, framed)
    coefficients = encoder.shape_basis.coefficients
    # Zero only the additional rows; the old pooled projection and basis stay intact.
    added_weights = coefficients.weight[retained:].clone()
    added_bias = coefficients.bias[retained:].clone()
    coefficients.weight[retained:].zero_()
    coefficients.bias[retained:].zero_()
    try:
        without = encode_view_prefixes(encoder, images, VIEW_COUNTS, framed)
    finally:
        coefficients.weight[retained:].copy_(added_weights)
        coefficients.bias[retained:].copy_(added_bias)
    new_directions = encoder.shape_basis.basis[retained:]
    result = {}
    for count in VIEW_COUNTS:
        missing = (teacher - without[count]).flatten(1)
        teacher_coefficients = missing @ new_directions.T
        actual_residual = rgb[count] - without[count]
        actual_coefficients = actual_residual.flatten(1) @ new_directions.T
        projected = without[count] + (teacher_coefficients @ new_directions).reshape_as(
            teacher
        )
        ious, occupancy = {}, {}
        codes = dict(
            zip(VARIANTS, (rgb[count], without[count], projected), strict=True)
        )
        codes.update(
            {
                f"predicted_x{factor:g}": without[count] + factor * actual_residual
                for factor in scales
            }
        )
        for variant, code in codes.items():
            volume, _ = decode_geometry(codec, code * scale + center)
            occupied = sample_volume_logits(volume, xyz)[0] > 0
            counts = (
                int(occupied.sum()),
                int(truth.sum()),
                int((occupied & truth).sum()),
            )
            predicted, reference, intersection = counts
            occupancy[variant] = dict(
                zip(("predicted", "reference", "intersection"), counts, strict=True)
            )
            ious[variant] = intersection / max(1, predicted + reference - intersection)
        result[str(count)] = {
            "iou": ious,
            "rgb_occupancy": occupancy["rgb"],
            "predicted_new_coefficients_rms": float(
                actual_coefficients.square().mean().sqrt()
            ),
            "teacher_new_coefficients_rms": float(
                teacher_coefficients.square().mean().sqrt()
            ),
            "new_coefficients_cosine": float(
                torch.nn.functional.cosine_similarity(
                    actual_coefficients, teacher_coefficients
                )[0]
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "dataset",
        "checkpoint",
        "teacher-checkpoint",
        "teacher-targets",
        "additions",
        "original-assets",
        "baseline-field",
        "output",
    ):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--retained-rank", type=int, default=384)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--scales", nargs="+", type=float, default=[])
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output path and a positive worker count")
    if any(
        not isfinite(factor) or factor <= 0 or factor == 1 for factor in args.scales
    ) or len(set(args.scales)) != len(args.scales):
        parser.error(
            "scales must be distinct, positive, and different from the default 1"
        )

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if row["split"] == "train"
    ]
    records = [(row, "image") for _, row in train]
    _, priority = shape_basis_cohort_weights(args.additions, records)
    original_subset = set(args.original_assets.read_text().splitlines())
    report = json.loads(args.baseline_field.read_text())
    if (
        report["view_source"] != "fixed-training"
        or not report["field_only"]
        or Path(report["geometry_checkpoint"]).resolve() != args.checkpoint.resolve()
    ):
        parser.error("use the fixed-photo field report from the same checkpoint")
    expected = {row["asset"]: row for row in report["rows"]}
    pool = fixed_training_view_pool(manifest)
    selected = []
    jobs = []
    for position, (index, row) in enumerate(train):
        source = sources[row["digest"]]
        if not priority[position] and source.stem not in original_subset:
            continue
        views = fixed_training_view_indices(position, pool)
        if list(views) != expected[source.stem]["prepared_view_indices"]:
            raise ValueError(f"photo order differs for {source.stem}")
        fixed = (args.dataset / row["file"], views, False)
        selected.append((position, source.stem))
        jobs.append(
            (
                index,
                row["digest"],
                source,
                None,
                {},
                False,
                REFERENCE_UNIFORM_POINT_COUNT,
                fixed,
            )
        )
    if len(jobs) != len(original_subset) + int(priority.sum()):
        parser.error("original and new asset sets must be disjoint subsets of training")

    torch.cuda.set_per_process_memory_fraction(0.17)
    device = torch.device("cuda")
    modules = geometry_modules(args.checkpoint, device)
    encoder, _, center, scale, _ = modules
    if encoder.shape_basis is None or not 0 < args.retained_rank < len(
        encoder.shape_basis.basis
    ):
        parser.error("checkpoint must contain both retained and additional directions")
    targets = load_optimized_latents(
        args.teacher_targets,
        manifest_path,
        args.teacher_checkpoint,
        records,
        encoder.latent_size,
        device,
    )
    targets = (targets - center) / scale
    check = partial(input_and_truth, probe_seed=report["uniform_probe_seed"])
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        for (position, name), inputs in zip(
            selected, workers.map(check, jobs), strict=True
        ):
            scores = score(
                modules,
                inputs,
                targets[position : position + 1],
                args.retained_rank,
                args.scales,
            )
            for count in VIEW_COUNTS:
                baseline = expected[name]["results"][count - 1]
                if (
                    baseline["replayed_field_occupancy"]
                    != scores[str(count)]["rgb_occupancy"]
                ):
                    raise ValueError(
                        f"cannot replay the occupancy audit for {name}, {count} views"
                    )
            rows.append(
                {"asset": name, "added": bool(priority[position]), "views": scores}
            )
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"audited": len(rows), "expected": len(jobs)}),
                    flush=True,
                )
    summary = {}
    for label, is_added in (("original", False), ("added", True)):
        cohort = [row for row in rows if row["added"] == is_added]
        if not cohort:
            continue
        summary[label] = {
            str(count): {
                variant: mean(
                    row["views"][str(count)]["iou"][variant] for row in cohort
                )
                for variant in rows[0]["views"][str(count)]["iou"]
            }
            for count in VIEW_COUNTS
        }
    write_json(
        args.output,
        {
            "checkpoint_sha256": file_digest(args.checkpoint),
            "reference_variant": VARIANTS[-1],
            "rows": rows,
            "summary": summary,
        },
    )


if __name__ == "__main__":
    main()
