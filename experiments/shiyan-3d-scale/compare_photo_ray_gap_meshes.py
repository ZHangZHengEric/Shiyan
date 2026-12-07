"""Pair gap preservation measurements on closed meshes from identical photos."""

import argparse
import json
from pathlib import Path

import numpy as np


KEYS = ("interior_empty_correct", "adjacent_solid_correct", "whole_gap_correct")


def paired_scores(baseline, candidate):
    compatible = (
        "view_source",
        "view_counts",
        "resolution",
        "split",
        "mesh_extraction",
        "photo_ray_gap_grid",
        "photo_ray_gap_uses_all_reference_views",
    )
    if (
        any(baseline[key] != candidate[key] for key in compatible)
        or baseline["view_counts"] != [1, 8]
        or baseline["view_source"] != "held-out"
        or baseline["split"] != "val"
        or not baseline["photo_ray_gap_uses_all_reference_views"]
        or any(
            report["audited_assets"] != 50 or len(report["rows"]) != 50
            for report in (baseline, candidate)
        )
    ):
        raise ValueError(
            "Expected complete one- and eight-photo OBJ audits on the same dev split"
        )
    left, right = (
        {row["asset"]: row["results"] for row in report["rows"]}
        for report in (baseline, candidate)
    )
    if len(left) != 50 or left.keys() != right.keys():
        raise ValueError("Matched audits must cover 50 unique assets")
    paired = {1: [], 8: []}
    for asset in sorted(left):
        if any(
            [entry["views"] for entry in collection[asset]] != [1, 8]
            for collection in (left, right)
        ):
            raise ValueError(f"Expected one- and eight-photo results for {asset}")
        for a, b in zip(left[asset], right[asset], strict=True):
            view = a["views"]
            if (
                b["views"] != view
                or not a["watertight"]
                or not b["watertight"]
                or a["triangles"] <= 0
                or b["triangles"] <= 0
                or a["mesh_occupancy"]["reference"] != b["mesh_occupancy"]["reference"]
            ):
                raise ValueError(
                    f"Missing closed mesh or inconsistent probes for {asset}"
                )
            a, b = a["photo_ray_gaps"], b["photo_ray_gaps"]
            if a["gaps"] != b["gaps"]:
                raise ValueError(f"Different reference gap rosters for {asset}")
            gaps = a["gaps"]
            if gaps < 0 or any(
                not 0 <= stat[key] <= scale * gaps
                for stat in (a, b)
                for key, scale in zip(KEYS, (3, 2, 1), strict=True)
            ):
                raise ValueError(f"Invalid gap measurements for {asset}")
            if gaps:
                paired[view].append(
                    (asset, gaps, [[stat[key] for key in KEYS] for stat in (a, b)])
                )
    if [item[:2] for item in paired[1]] != [item[:2] for item in paired[8]]:
        raise ValueError("Both photo counts must be scored on the same reference gaps")
    return paired


def summarize(rows):
    if not rows:
        raise ValueError("No reference gaps scored")
    gaps = np.asarray([row[1] for row in rows])
    scores = np.asarray([row[2] for row in rows]) / (gaps[:, None, None] * [3, 2, 1])
    delta = scores[:, 1] - scores[:, 0]
    sample = np.random.default_rng(55217).integers(len(rows), size=(4000, len(rows)))
    ci = np.quantile(delta[sample].mean(1), [0.025, 0.975], axis=0)
    means = scores.mean(0)
    return {
        "assets_with_reference_gaps": len(rows),
        "reference_gaps": int(gaps.sum()),
        "metrics": {
            key: {
                "paired_means": means[:, i].tolist(),
                "paired_delta_ci95": ci[:, i].tolist(),
                "assets_improved": int((delta[:, i] > 0).sum()),
            }
            for i, key in enumerate(KEYS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
    paired = paired_scores(*reports)
    print(
        json.dumps(
            {
                "checkpoints": [report["geometry_checkpoint"] for report in reports],
                "views": {str(view): summarize(rows) for view, rows in paired.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
