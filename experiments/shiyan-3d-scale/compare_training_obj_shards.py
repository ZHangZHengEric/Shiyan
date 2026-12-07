"""Compare matching fixed-photo cohorts from two exported OBJ audits."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from verify_training_obj_shards import VIEW_COUNTS, verify


def compare(
    baseline,
    candidate,
    baseline_shards,
    candidate_shards,
    roster,
    *,
    allow_one_field_difference=False,
):
    def references(reports):
        return {
            row["asset"]: (
                row["prepared_view_indices"],
                [item["dense_mesh_occupancy"]["reference"] for item in row["results"]],
            )
            for report in reports
            for row in report["rows"]
        }

    cases = [
        verify(
            field, shards, roster, allow_one_field_difference=allow_one_field_difference
        )
        for field, shards in (
            (baseline, baseline_shards),
            (candidate, candidate_shards),
        )
    ]
    if baseline["uniform_probe_seed"] != candidate["uniform_probe_seed"] or references(
        baseline_shards
    ) != references(candidate_shards):
        raise ValueError(
            "Both checkpoints must use the same photos and reference probes"
        )
    summaries = {}
    for index, count in enumerate(VIEW_COUNTS):
        values = [
            [case["scores_per_asset"][asset][index] or 0 for asset in roster]
            for case in cases
        ]
        changes = [right - left for left, right in zip(*values, strict=True)]
        rng = Random(3031)
        bounds = quantiles(
            [mean(rng.choices(changes, k=len(roster))) for _ in range(5000)],
            n=40,
            method="inclusive",
        )
        summaries[str(count)] = {
            "mean_iou": [mean(side) for side in values],
            "paired_delta_95pct": [bounds[0], bounds[-1]],
            "passing": [case["views"][str(count)]["passing"] for case in cases],
        }
    result = {
        "checkpoints": [case["checkpoint"] for case in cases],
        "assets": len(roster),
        "training_assets": cases[0]["training_assets"],
        "probes_per_asset": cases[0]["probes_per_asset"],
        "closed_objs": [case["closed_objs"] for case in cases],
        "passing_all": [case["passing_all"] for case in cases],
        "views": summaries,
    }
    if allow_one_field_difference:
        result["field_replay_differences"] = [
            case["field_replay_differences"] for case in cases
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline-shards", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate-shards", type=Path, nargs="+", required=True)
    parser.add_argument("--rosters", type=Path, nargs="+", required=True)
    parser.add_argument("--allow-one-field-difference", action="store_true")
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text())

    result = compare(
        load(args.baseline),
        load(args.candidate),
        list(map(load, args.baseline_shards)),
        list(map(load, args.candidate_shards)),
        [asset for path in args.rosters for asset in path.read_text().splitlines()],
        allow_one_field_difference=args.allow_one_field_difference,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
