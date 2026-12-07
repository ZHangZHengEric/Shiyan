"""Measure net changes in true solids and excess occupancy after mesh extraction."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_exported_obj import paired_audits


def measure(entry):
    raw = entry["replayed_field_occupancy"]
    mesh = entry["mesh_occupancy"]
    reference = raw["reference"]
    if not (
        entry["watertight"]
        and entry["triangles"] > 0
        and reference > 0
        and reference == mesh["reference"]
    ):
        raise ValueError("Expected closed OBJ and field predictions on the same probes")
    scores = []
    for counts, key in ((raw, "replayed_field_iou"), (mesh, "mesh_iou")):
        correct = counts["intersection"]
        expected = counts["predicted"]
        if not 0 <= correct <= min(reference, expected):
            raise ValueError("Invalid occupied and intersection counts")
        excess = expected - correct
        iou = correct / (reference + excess)
        if not math.isclose(iou, entry[key], abs_tol=1e-10):
            raise ValueError("Stored IoU does not match the recorded counts")
        scores.append((iou, correct / reference, excess / reference))
    return scores


def summarize(assets):
    values = np.asarray(assets)
    means = values.mean(axis=0)
    changed = values[:, :, :, 1] - values[:, :, :, 0]
    paired = values[:, :, 1] - values[:, :, 0]
    names = ("iou", "true_solids_over_reference", "excess_over_reference")
    summary = {}
    draws = np.random.default_rng(3874).multinomial(
        len(values), np.full(len(values), 1 / len(values)), size=4000
    )

    def paired_interval(differences):
        samples = draws @ differences.reshape(len(values), -1) / len(values)
        return np.quantile(samples, (0.025, 0.975), axis=0).reshape(
            2, *differences.shape[1:]
        )

    intervals = paired_interval(changed)
    paired_intervals = paired_interval(paired)
    paired_mean = paired.mean(axis=0)
    for i, view in enumerate((1, 2, 8)):
        summary[str(view)] = {
            method: {
                name: {
                    "field": float(means[i, j, 0, k]),
                    "mesh": float(means[i, j, 1, k]),
                    "mesh_minus_field_ci95": intervals[:, i, j, k].tolist(),
                }
                for k, name in enumerate(names)
            }
            for j, method in enumerate(("baseline", "candidate"))
        }
        summary[str(view)]["candidate_minus_baseline"] = {
            name: {
                stage: {
                    "mean": float(paired_mean[i, j, k]),
                    "ci95": paired_intervals[:, i, j, k].tolist(),
                }
                for j, stage in enumerate(("field", "mesh"))
            }
            for k, name in enumerate(names)
        }
    return summary


def compare(baseline_path, candidate_path, count):
    baseline, candidate, left, right = paired_audits(
        baseline_path, candidate_path, count
    )
    scores = []
    for name in sorted(left):
        row = []
        for view in (1, 2, 8):
            a, b = left[name][view], right[name][view]
            if a["mesh_occupancy"]["reference"] != b["mesh_occupancy"]["reference"]:
                raise ValueError(f"Different reference probes for {name}")
            row.append((measure(a), measure(b)))
        scores.append(row)
    return {
        "assets": count,
        "view_source": baseline["view_source"],
        "checkpoints": [
            report["geometry_checkpoint"] for report in (baseline, candidate)
        ],
        "method": "net counts on identical untransformed uniform probes",
        "views": summarize(scores),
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
