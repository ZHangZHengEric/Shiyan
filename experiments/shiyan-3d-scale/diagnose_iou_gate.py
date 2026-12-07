"""Audit which assets and view counts need the largest occupancy corrections."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


def gate_correction(occupancy, threshold):
    reference = occupancy["reference"]
    predicted = occupancy["predicted"]
    intersection = occupancy["intersection"]
    if not 0 <= intersection <= min(reference, predicted):
        raise ValueError("invalid intersection and occupancy counts")
    missing = reference - intersection
    extra = predicted - intersection
    union = reference + extra
    if reference <= 0:
        raise ValueError("gate diagnosis requires at least one reference hit")
    # With a denominator of ten, adding a missing hit helps by ten and removing
    # an extra hit helps by threshold. Correct the more effective errors first.
    deficit = max(0, threshold * union - 10 * intersection)
    add = min(missing, (deficit + 9) // 10)
    remainder = max(0, deficit - 10 * add)
    remove = (remainder + threshold - 1) // threshold
    if remove > extra:
        raise ValueError("the ground truth must be able to meet its own gate")
    return intersection / union, missing, extra, add, remove


def read_report(path):
    data = json.loads(path.read_text())
    if data["view_counts"] != list(range(1, 9)):
        raise ValueError(f"{path} must have every view count")
    mesh = not data["field_only"]
    score_name = "mesh_iou" if mesh else "field_iou"
    occupancy_name = "mesh_occupancy" if mesh else "replayed_field_occupancy"
    assets = {}
    for row in data["rows"]:
        name = row["asset"]
        if name in assets or len(row["results"]) != 8:
            raise ValueError(f"duplicate or incomplete asset {name}")
        views = []
        for number, entry in enumerate(row["results"], 1):
            if number != entry["views"] or (mesh and not entry["watertight"]):
                raise ValueError(f"invalid actual mesh or misordered view for {name}")
            counts = entry[occupancy_name]
            iou, missing, extra, add, remove = gate_correction(
                counts, threshold=7 if number == 1 else 9
            )
            if abs(iou - entry[score_name]) > 1e-12:
                raise ValueError(f"could not reproduce IoU for {name} ({number} views)")
            views.append(
                {
                    "views": number,
                    "iou": iou,
                    "missing": missing,
                    "extra": extra,
                    "minimum_fixes": add + remove,
                    "minimum_fixes_per_reference": (add + remove) / counts["reference"],
                    "reference_positive": counts["reference"],
                }
            )
        if len({entry["reference_positive"] for entry in views}) != 1:
            raise ValueError(f"reference volume varies by photo count for {name}")
        assets[name] = views
    if len(assets) != data["audited_assets"]:
        raise ValueError(f"{path} has unexpected asset count")
    actual = sum(
        all(v["minimum_fixes"] == 0 for v in views) for views in assets.values()
    )
    if actual != data["mesh_joint" if mesh else "field_joint"]:
        raise ValueError(f"{path} has inconsistent joint pass count")
    return data, assets


def summarize(assets):
    groups = list(assets.values())
    failures = Counter(sum(v["minimum_fixes"] > 0 for v in views) for views in groups)
    weakest = Counter()
    for views in groups:
        worst = max(v["minimum_fixes_per_reference"] for v in views)
        if worst:
            ties = [
                v["views"] for v in views if v["minimum_fixes_per_reference"] == worst
            ]
            for n in ties:
                weakest[n] += 1 / len(ties)
    result = {
        "assets": len(assets),
        "failure_histogram": {n: failures[n] for n in range(9)},
        "largest_relative_correction_by_view_count": dict(sorted(weakest.items())),
        "passes_eight_but_fails_earlier": sum(
            not views[-1]["minimum_fixes"]
            and any(v["minimum_fixes"] for v in views[:-1])
            for views in groups
        ),
        "median_worst_fixes_per_reference_among_failed_assets": median(
            [
                max(v["minimum_fixes_per_reference"] for v in views)
                for views in groups
                if any(v["minimum_fixes"] for v in views)
            ]
            or [0]
        ),
        "views": {},
    }
    for n in range(8):
        values = [views[n] for views in groups]
        result["views"][n + 1] = {
            "mean_iou": mean(v["iou"] for v in values),
            "passed": sum(v["minimum_fixes"] == 0 for v in values),
            "median_minimum_fixes_per_reference": median(
                v["minimum_fixes_per_reference"] for v in values
            ),
        }
    return result


def analyze(path):
    report, rows = read_report(path)
    ordered = sorted(
        rows, key=lambda asset: (rows[asset][0]["reference_positive"], asset)
    )
    quartiles = []
    for q in range(4):
        names = ordered[q * len(ordered) // 4 : (q + 1) * len(ordered) // 4]
        quartiles.append(
            summarize({name: rows[name] for name in names}) if names else None
        )
    return {
        "source_report": str(path),
        "same_photos_as_training": report["view_source"] == "fixed-training",
        "actual_obj": not report["field_only"],
        "summary": summarize(rows),
        "reference_volume_quartiles_ascending": quartiles,
        "assets": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({path.stem for path in args.reports}) != len(args.reports):
        parser.error("input reports must have distinct filenames")
    summary = {p.stem: analyze(p) for p in args.reports}
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
