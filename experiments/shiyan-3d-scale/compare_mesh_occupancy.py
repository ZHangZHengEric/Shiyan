"""Compare paired OBJ occupancy errors overall and within predefined volume groups."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_exported_obj import paired_audits


METRICS = ("iou", "false_positive_over_reference", "false_negative_over_reference")


def mesh_metrics(result, prefix, sample_count):
    counts = result[f"{prefix}mesh_occupancy"]
    reference = counts["reference"]
    predicted = counts["predicted"]
    overlap = counts["intersection"]
    if not (
        result["watertight"]
        and result["triangles"] > 0
        and 0 < reference <= sample_count
        and 0 <= predicted <= sample_count
        and 0 <= overlap <= min(reference, predicted)
        and reference + predicted - overlap <= sample_count
    ):
        raise ValueError(
            "Expected valid closed-mesh counts on nonempty reference probes"
        )
    extra, missing = predicted - overlap, reference - overlap
    iou = overlap / (reference + extra)
    if not math.isclose(iou, result[f"{prefix}mesh_iou"], abs_tol=1e-10):
        raise ValueError("Scored mesh IoU disagrees with occupancy counts")
    return reference, (iou, extra / reference, missing / reference)


def cohort_report(values):
    assets = len(values)
    rng = np.random.default_rng(8426)
    draws = rng.multinomial(assets, np.full(assets, 1 / assets), size=4000)
    gates = np.asarray([0.7] + [0.9] * 7)
    scores = values[..., 0]
    passing = scores >= gates[None, :, None]
    average = values.mean(axis=0)
    change = np.diff(values, axis=2).squeeze(2)
    delta = change.mean(axis=0)
    sampled = (draws @ change.reshape(assets, -1) / assets).reshape(-1, 8, len(METRICS))
    low, high = np.quantile(sampled, (0.025, 0.975), axis=0)
    return {
        "assets": assets,
        "all_views_pass": passing.all(axis=1).sum(axis=0).tolist(),
        "views": {
            str(i + 1): {
                "passing": passing[:, i].sum(axis=0).tolist(),
                **{
                    name: {
                        "baseline": float(average[i, 0, j]),
                        "candidate": float(average[i, 1, j]),
                        "candidate_minus_baseline": float(delta[i, j]),
                        "paired_ci95": [float(low[i, j]), float(high[i, j])],
                    }
                    for j, name in enumerate(METRICS)
                },
            }
            for i in range(8)
        },
    }


def compare(baseline_path, candidate_path, roster_path):
    definition = json.loads(roster_path.read_text())
    roster = definition["groups"]
    labels = definition.get("labels", [f"volume_quartile_{i}" for i in range(1, 5)])
    names = [name for group in roster for name in group]
    if (
        len(roster) != 4
        or len(labels) != 4
        or len(set(labels)) != 4
        or not all(roster)
        or len(names) != len(set(names))
    ):
        raise ValueError("Expected four nonempty groups of distinct assets")
    baseline, candidate, old, new = paired_audits(
        baseline_path, candidate_path, len(names)
    )
    if set(names) != old.keys() or baseline["view_source"] != "fixed-training":
        raise ValueError("Expected exactly the preregistered fixed training roster")
    sample_count = baseline["dense_probe_count"]
    if sample_count is None or sample_count < 65536:
        raise ValueError("Expected dense OBJ measurements with at least 65,536 probes")
    values = []
    for asset in names:
        paired = []
        references = set()
        for view in range(1, 9):
            left, right = (
                mesh_metrics(group[asset][view], "dense_", sample_count)
                for group in (old, new)
            )
            references.update((left[0], right[0]))
            paired.append((left[1], right[1]))
        if len(references) != 1:
            raise ValueError(
                f"Reference occupancy changes across measurements for {asset}"
            )
        values.append(paired)
    values = np.asarray(values)
    overall = cohort_report(values)
    if overall["all_views_pass"] != [
        report["dense_mesh_joint"] for report in (baseline, candidate)
    ]:
        raise ValueError("Reported dense pass counts disagree with mesh counts")
    cohorts = np.split(values, np.cumsum([len(group) for group in roster[:-1]]))
    return {
        "checkpoints": [
            report["geometry_checkpoint"] for report in (baseline, candidate)
        ],
        "resolution": baseline["resolution"],
        "probes_per_asset": sample_count,
        "roster": str(roster_path),
        "overall": overall,
        "groups": {
            label: cohort_report(group)
            for label, group in zip(labels, cohorts, strict=True)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "roster"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.roster), indent=2))


if __name__ == "__main__":
    main()
