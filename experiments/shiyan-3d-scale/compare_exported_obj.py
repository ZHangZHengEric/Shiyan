"""Pair complete OBJ audits by asset and photo count."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, quantiles


def read_audit(path, asset_count):
    report = json.loads(path.read_text())
    if (
        report["field_only"]
        or report["lattice_only"]
        or report["view_counts"] != list(range(1, 9))
        or report["audited_assets"] != asset_count
    ):
        raise ValueError(f"Incomplete eight-view OBJ audit: {path}")

    assets = {}
    for row in report["rows"]:
        asset = row["asset"]
        pairs = {item["views"]: item for item in row["results"]}
        if (
            asset in assets
            or len(row["results"]) != 8
            or set(pairs) != set(range(1, 9))
        ):
            raise ValueError(f"Invalid asset or view list for {asset} in {path}")
        assets[asset] = pairs
    if len(assets) != asset_count:
        raise ValueError(f"Expected {asset_count} distinct assets in {path}")
    return report, assets


def paired_audits(baseline_path, candidate_path, asset_count):
    baseline, old = read_audit(baseline_path, asset_count)
    candidate, new = read_audit(candidate_path, asset_count)
    settings = (
        "view_source",
        "split",
        "resolution",
        "dense_probe_count",
        "uniform_probe_seed",
        "rerendered_fixed_cameras",
    )
    if old.keys() != new.keys() or any(baseline[k] != candidate[k] for k in settings):
        raise ValueError(
            "Audits must use the same assets, view source, and probe settings"
        )
    if {row["asset"]: row.get("prepared_view_indices") for row in baseline["rows"]} != {
        row["asset"]: row.get("prepared_view_indices") for row in candidate["rows"]
    }:
        raise ValueError("Audits must use the same prepared views for each asset")
    return baseline, candidate, old, new


def compare(baseline_path, candidate_path, asset_count):
    baseline, candidate, old, new = paired_audits(
        baseline_path, candidate_path, asset_count
    )
    views = {}
    for count in range(1, 9):
        pairs = [(old[key][count], new[key][count]) for key in sorted(old)]
        for left, right in pairs:
            if any(
                not row["watertight"]
                or row["triangles"] <= 0
                or row["mesh_iou"] is None
                for row in (left, right)
            ):
                raise ValueError(f"Missing or open OBJ in view count {count}")
            if (
                left["mesh_occupancy"]["reference"]
                != right["mesh_occupancy"]["reference"]
            ):
                raise ValueError(
                    f"Mismatched reference occupancy in view count {count}"
                )
        threshold = 0.7 if count == 1 else 0.9
        scores = [[pair[index]["mesh_iou"] for pair in pairs] for index in (0, 1)]
        deltas = [right - left for left, right in zip(*scores, strict=True)]
        rng = random.Random(76)
        bounds = quantiles(
            [mean(rng.choices(deltas, k=asset_count)) for _ in range(5000)],
            n=40,
            method="inclusive",
        )
        views[str(count)] = {
            "obj_iou": [mean(side) for side in scores],
            "passing": [sum(score >= threshold for score in side) for side in scores],
            "paired_delta_95pct": [bounds[0], bounds[-1]],
        }

    passing_all = [
        sum(
            all(
                item["mesh_iou"] >= (0.7 if count == 1 else 0.9)
                for count, item in asset.items()
            )
            for asset in assets.values()
        )
        for assets in (old, new)
    ]
    if passing_all != [baseline["mesh_joint"], candidate["mesh_joint"]]:
        raise ValueError("Reported eight-view pass counts disagree with mesh scores")

    return {
        "assets": asset_count,
        "view_source": baseline["view_source"],
        "resolution": baseline["resolution"],
        "checkpoints": [
            report["geometry_checkpoint"] for report in (baseline, candidate)
        ],
        "closed_obj_count": [asset_count * 8] * 2,
        "passing_all": passing_all,
        "views": views,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--assets", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.assets), indent=2))


if __name__ == "__main__":
    main()
