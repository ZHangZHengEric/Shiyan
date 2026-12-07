"""Compare fixed and new photos for every training asset on shared occupancy probes."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


VIEWS = tuple(range(1, 9))


def field_scores(rows, score_key, occupancy_key):
    result = {}
    for row in rows:
        asset = row["asset"]
        entries = row["results"]
        if asset in result or tuple(entry["views"] for entry in entries) != VIEWS:
            raise ValueError(
                f"Expected one report per asset and view count for {asset}"
            )
        scores = []
        references = set()
        for entry in entries:
            counts = entry[occupancy_key]
            predicted, reference, overlap = (
                counts[k] for k in ("predicted", "reference", "intersection")
            )
            if not (reference > 0 and 0 <= overlap <= min(predicted, reference)):
                raise ValueError(f"Invalid occupancy for {asset}")
            score = overlap / (predicted + reference - overlap)
            if not math.isclose(score, entry[score_key]):
                raise ValueError(
                    f"Field score does not match occupancy counts for {asset}"
                )
            scores.append(score)
            references.add(reference)
        if len(references) != 1:
            raise ValueError(f"Different probes across inputs for {asset}")
        result[asset] = (references.pop(), scores)
    return result


def summarize(assets, fixed, held):
    both = [fixed, held]
    passed = [
        sum(side[key][1][0] >= 0.7 and min(side[key][1][1:]) >= 0.9 for key in assets)
        for side in both
    ]
    views = {}
    for index, count in enumerate(VIEWS):
        threshold = 0.7 if count == 1 else 0.9
        x, y = ([side[key][1][index] for key in assets] for side in both)
        views[count] = {
            "mean_iou": [mean(x), mean(y)],
            "passing": [
                sum(score >= threshold for score in values) for values in (x, y)
            ],
            "pass_to_fail": sum(a >= threshold > b for a, b in zip(x, y, strict=True)),
        }
    return {"assets": len(assets), "passing_all": passed, "views": views}


def compare(fixed_report, new_report, count):
    if (
        fixed_report["view_source"] != "fixed-training"
        or fixed_report["split"] != "train"
        or fixed_report["uniform_probe_seed"] != 28104
        or new_report["view_source"] != "held-out"
        or new_report["reference_cameras"]
        or fixed_report["geometry_checkpoint"] != new_report["geometry_checkpoint_path"]
    ):
        raise ValueError(
            "Expected the same photo-only geometry model across both reports"
        )
    fixed = field_scores(
        fixed_report["rows"], "replayed_field_iou", "replayed_field_occupancy"
    )
    held = field_scores(new_report["assets"], "uniform_iou", "uniform_occupancy")
    if (
        any(row["split"] != "train" for row in new_report["assets"])
        or len(fixed) != count
        or fixed.keys() != held.keys()
        or any(fixed[k][0] != held[k][0] for k in fixed)
    ):
        raise ValueError(
            "Expected the full train roster and matching reference occupancies"
        )
    ordered = sorted(fixed, key=lambda key: (fixed[key][0], key))
    quartiles = [ordered[count * q // 4 : count * (q + 1) // 4] for q in range(4)]
    return {
        "geometry_checkpoint": fixed_report["geometry_checkpoint"],
        "variants": ["fixed_training_photos", "held_out_photos"],
        "overall": summarize(ordered, fixed, held),
        "reference_volume_quartiles": [summarize(q, fixed, held) for q in quartiles],
        "assets_by_reference_volume": quartiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", required=True, type=Path)
    parser.add_argument("--held-out", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=int)
    args = parser.parse_args()
    if args.assets < 4:
        parser.error("use at least four assets to form volume quartiles")
    fixed, held = [json.loads(path.read_text()) for path in (args.fixed, args.held_out)]
    print(json.dumps(compare(fixed, held, args.assets), indent=2))


if __name__ == "__main__":
    main()
