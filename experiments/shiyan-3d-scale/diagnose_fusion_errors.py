"""Measure occupancy errors shared by single views or introduced during fusion."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

import evaluate
from diagnose_view_spread import cached_assets, geometry_modules, group_logits
from shiyan.three_d.data import image_tensor, write_json


def score_fusion(singles, joint, truth):
    any_inside = (singles > 0).any(axis=0)
    all_inside = (singles > 0).all(axis=0)
    fused = joint > 0
    split = any_inside != all_inside
    agreement_correct = ~split & (all_inside == truth)
    agreement_wrong = ~split & (all_inside != truth)
    fused_correct = fused == truth
    masks = {
        "shared_error_retained": agreement_wrong & ~fused_correct,
        "shared_error_fixed": agreement_wrong & fused_correct,
        "agreement_broken": agreement_correct & ~fused_correct,
        "disagreement_resolved": split & fused_correct,
        "disagreement_unresolved": split & ~fused_correct,
    }
    score = {
        label: {
            "inside": int((mask & truth).sum()),
            "outside": int((mask & ~truth).sum()),
        }
        for label, mask in masks.items()
    }
    for name, prediction in {
        "fused": fused,
        "guarded": np.where(split, fused, all_inside),
        "mean_logits": singles.mean(axis=0) > 0,
        "truth_assisted_ceiling": np.where(
            masks["shared_error_retained"], fused, truth
        ),
    }.items():
        score[name + "_iou"] = evaluate.occupancy_iou(prediction, truth)
    return score


def summarize(rows, count):
    scores = [row["counts"][str(count)] for row in rows]
    result = {}
    for key, value in scores[0].items():
        if isinstance(value, dict):
            result[key] = {
                cls: sum(score[key][cls] for score in scores) for cls in value
            }
        else:
            result[key] = mean(score[key] for score in scores)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output filename")
    assets = dict(cached_assets(args.dataset, args.split, args.reference_cache))
    cohorts = (
        {path.stem: path.read_text().splitlines() for path in args.roster}
        if args.roster
        else {}
    )
    if args.roster and (
        len(cohorts) != len(args.roster)
        or any(not cohort for cohort in cohorts.values())
    ):
        parser.error("use nonempty roster files with distinct names")
    names = (
        [name for cohort in cohorts.values() for name in cohort]
        if cohorts
        else list(assets)
    )
    if not names or len(names) != len(set(names)) or not set(names) <= assets.keys():
        parser.error("use distinct assets from the selected split")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    modules = geometry_modules(args.checkpoint, device)
    order = tuple(np.random.default_rng(114).permutation(8).tolist())
    counts = (2, 8)
    rows = []
    for name in names:
        points, inside, count, _, _, (rgb, _, _, _) = evaluate.read_reference(
            assets[name]
        )
        probes = torch.as_tensor(points[:count], device=device)
        truth = np.asarray(inside[:count], dtype=bool)
        images = torch.stack([image_tensor(rgb[index]) for index in order])[None]
        images = images.to(device)
        singles = group_logits(modules, images, [(i,) for i in range(8)], probes)
        singles = singles.cpu().numpy()
        scores = {}
        for views in counts:
            joint = group_logits(modules, images, [tuple(range(views))], probes)
            scores[str(views)] = score_fusion(
                singles[:views], joint[0].cpu().numpy(), truth
            )
        rows.append(
            {
                "asset": name,
                "probes": count,
                "reference_inside": int(truth.sum()),
                "first_photo_iou": evaluate.occupancy_iou(singles[0] > 0, truth),
                "counts": scores,
            }
        )
        if len(rows) % 25 == 0 or len(rows) == len(names):
            print(json.dumps({"processed": len(rows), "total": len(names)}), flush=True)
    by_asset = {row["asset"]: row for row in rows}
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "photo_order": order,
            "summary": {str(count): summarize(rows, count) for count in counts},
            "cohorts": {
                label: {
                    str(count): summarize([by_asset[name] for name in cohort], count)
                    for count in counts
                }
                for label, cohort in cohorts.items()
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
