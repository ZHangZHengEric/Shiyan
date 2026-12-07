"""Separate spatial gap corrections from the model's global loss of solid volume."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import evaluate
from audit_exported_geometry import input_and_truth
from diagnose_view_spread import cached_assets, geometry_modules
from native_codec import decode_geometry
from shape_codec import (
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    sample_volume_logits,
)
from shiyan.three_d.data import image_tensor, write_json


VIEWS = (1, 2, 8)
METHODS = (
    "control",
    "direct_gap",
    "gap_at_control_volume",
    "weighted_field",
    "weighted_at_control_volume",
    "oracle_remove_disagreeing_excess",
    "oracle_choose_per_probe",
)


def matching_volume(logits, inside):
    count = int(inside.sum())
    selected = torch.zeros_like(inside)
    selected[logits.topk(count).indices] = True
    return selected


def score_pair(control, gap, truth):
    old, new = control > 0, gap > 0
    mixed = 0.75 * control + 0.25 * gap
    predictions = torch.stack(
        (
            old,
            new,
            matching_volume(gap, old),
            mixed > 0,
            matching_volume(mixed, old),
            old & (new | truth),
            torch.where(old == new, old, truth),
        )
    )
    hit = (predictions & truth).sum(1)
    extra = (predictions & ~truth).sum(1)
    missing = (~predictions & truth).sum(1)
    totals = torch.stack((hit, extra, missing), dim=1)
    return totals.cpu().numpy()


def fields(modules, photos, points):
    encoder, codec, center, scale, framed = modules
    outputs = encode_view_prefixes(encoder, photos, VIEWS, framed)
    return {
        view: sample_volume_logits(
            decode_geometry(codec, code * scale + center)[0], points
        )[0]
        for view, code in outputs.items()
    }


def fixed_jobs(dataset, roster):
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    pool = fixed_training_view_pool(manifest)
    keys = set(roster)
    jobs = []
    training_index = 0
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != "train":
            continue
        source = sources[row["digest"]]
        if source.stem in keys:
            indices = fixed_training_view_indices(training_index, pool)
            jobs.append(
                (
                    index,
                    row["digest"],
                    source,
                    (manifest["image_size"],),
                    {},
                    False,
                    evaluate.REFERENCE_UNIFORM_POINT_COUNT,
                    (dataset / row["file"], indices, False),
                )
            )
        training_index += 1
    if len(jobs) != len(keys) or {job[2].stem for job in jobs} != keys:
        raise ValueError("Fixed training roster must resolve to distinct assets")
    return jobs


def read_job(job):
    if len(job) == 2:
        asset, path = job
        points, truth, count, _, _, (photos, *_) = evaluate.read_reference(path)
        return (
            asset,
            photos[np.random.default_rng(114).permutation(8)],
            points[:count],
            truth[:count],
        )
    photos, points, truth, _ = input_and_truth(job)
    return job[2].stem, photos, points, truth


def report_rows(results):
    count = np.asarray([row["counts"] for row in results], dtype=np.float64)
    hit, extra, missing = np.moveaxis(count, -1, 0)
    reference = hit + missing
    values = np.stack(
        (hit / (reference + extra), extra / reference, missing / reference), axis=-1
    )
    bands = np.asarray((0.7, 0.9, 0.9))
    scores = values[..., 0]
    deltas = scores - scores[:, :, :1]
    samples = np.random.default_rng(406).integers(
        len(results), size=(3000, len(results))
    )
    ci = np.quantile(deltas[samples].mean(axis=1), (0.025, 0.975), axis=0)
    averages = values.mean(axis=0)
    passes = (scores >= bands[None, :, None]).sum(axis=0)
    return {
        str(view): {
            name: {
                "mean_iou": float(averages[i, m, 0]),
                "mean_extra_over_reference": float(averages[i, m, 1]),
                "mean_missing_over_reference": float(averages[i, m, 2]),
                "passing_assets": int(passes[i, m]),
                "paired_iou_delta_ci95": ci[:, i, m].tolist(),
            }
            for m, name in enumerate(METHODS)
        }
        for i, view in enumerate(VIEWS)
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "control",
        "gap",
        "fixed-roster",
        "reference-cache",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output and positive workers")
    roster = json.loads(args.fixed_roster.read_text())["groups"]
    jobs = {
        "fixed_train": fixed_jobs(
            args.dataset, [item for group in roster for item in group]
        ),
        "dev": list(cached_assets(args.dataset, "val", args.reference_cache)),
    }
    if len(jobs["dev"]) != 50 or not all(path.is_file() for _, path in jobs["dev"]):
        raise ValueError("Expected the complete held-out reference cache")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.19)
    control, gap = (geometry_modules(path, device) for path in (args.control, args.gap))
    all_rows = {}
    for split, inputs in jobs.items():
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for asset, photos, coords, truth in pool.map(read_job, inputs):
                photos = torch.stack([image_tensor(photo) for photo in photos])[
                    None
                ].to(device)
                points = torch.as_tensor(coords, device=device)[None]
                truth = torch.as_tensor(truth, device=device)
                if not truth.any():
                    raise ValueError(f"Empty reference probes for {asset}")
                before, after = (
                    fields(model, photos, points) for model in (control, gap)
                )
                counts = [
                    score_pair(before[v], after[v], truth).tolist() for v in VIEWS
                ]
                rows.append({"asset": asset, "counts": counts})
                if len(rows) % 10 == 0:
                    print(json.dumps({"split": split, "assets": len(rows)}), flush=True)
        all_rows[split] = {
            "assets": len(rows),
            "results": report_rows(rows),
            "rows": rows,
        }
    write_json(
        args.output,
        {
            "control": str(args.control),
            "direct_gap": str(args.gap),
            "views": VIEWS,
            "methods": METHODS,
            "counts_order": ["true_positive", "false_positive", "false_negative"],
            "only_oracle_methods_use_reference_for_selection": True,
            **all_rows,
        },
    )


if __name__ == "__main__":
    main()
