"""Compare fixed-photo field scores by reference volume and interior gap prevalence."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_mesh_occupancy import cohort_report


def field_measures(entries):
    if [item["views"] for item in entries] != list(range(1, 9)):
        raise ValueError("Expected the full sequence of eight photo counts")
    measured = []
    references = set()
    for entry in entries:
        probes = entry["replayed_field_occupancy"]
        reference, predicted, overlap = (
            probes[name] for name in ("reference", "predicted", "intersection")
        )
        if not (0 < reference and 0 <= overlap <= min(reference, predicted)):
            raise ValueError("Invalid reference or prediction probe count")
        extra, missed = predicted - overlap, reference - overlap
        iou = overlap / (reference + extra)
        if not math.isclose(iou, entry["replayed_field_iou"], abs_tol=1e-10):
            raise ValueError("Field score disagrees with the probe counts")
        references.add(reference)
        measured.append((iou, extra / reference, missed / reference))
    if len(references) != 1:
        raise ValueError("Expected the same probe targets for all eight photo counts")
    return references.pop(), measured


def compare(baseline, candidate, gap_reference):
    if (
        any(
            not report["field_only"]
            or report["view_source"] != "fixed-training"
            or report["split"] != "train"
            or report["audited_assets"] != 1100
            or len(report["rows"]) != 1100
            or report["rerendered_fixed_cameras"]
            for report in (baseline, candidate)
        )
        or baseline["uniform_probe_seed"] != candidate["uniform_probe_seed"]
    ):
        raise ValueError(
            "Expected the complete fixed-photo training audits on identical probes"
        )
    left, right = (
        {row["asset"]: row for row in report["rows"]}
        for report in (baseline, candidate)
    )
    gaps = {row["asset"]: row["fraction_with_gap"] for row in gap_reference["rows"]}
    if (
        len(left) != 1100
        or len(gap_reference["rows"]) != 1100
        or left.keys() != right.keys()
        or left.keys() != gaps.keys()
    ):
        raise ValueError("Expected exactly the same 1,100 unique training assets")
    records = {}
    for name, a in left.items():
        b = right[name]
        if (
            len(a["prepared_view_indices"]) != 8
            or a["prepared_view_indices"] != b["prepared_view_indices"]
        ):
            raise ValueError(f"Different fixed photo roster for {name}")
        n1, old = field_measures(a["results"])
        n2, new = field_measures(b["results"])
        if n1 != n2:
            raise ValueError(f"Different reference probe count for {name}")
        records[name] = n1, np.stack((old, new), axis=1)

    def score(names):
        return cohort_report(np.stack([records[name][1] for name in names]))

    ordered = sorted(records, key=lambda name: (records[name][0], name))
    groups = {}
    for index, volume in enumerate(np.array_split(ordered, 4), 1):
        by_gap = sorted(volume, key=lambda name: (gaps[name], name))
        middle = len(by_gap) // 2
        groups[f"volume_quartile_{index}"] = {
            "all": score(volume),
            "less_gapped": score(by_gap[:middle]),
            "more_gapped": score(by_gap[middle:]),
        }
    return {
        "scoring": "occupancy field on fixed training photos",
        "checkpoints": [
            report["geometry_checkpoint"] for report in (baseline, candidate)
        ],
        "overall": score(ordered),
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("gap_reference", type=Path)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text())
        for path in (args.baseline, args.candidate, args.gap_reference)
    ]
    print(json.dumps(compare(*reports), indent=2))


if __name__ == "__main__":
    main()
