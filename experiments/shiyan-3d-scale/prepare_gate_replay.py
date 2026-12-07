"""Prepare equal-budget replay schedules from a fixed-photo training audit."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from shiyan.three_d.data import file_digest, write_json


def gate_margin(results):
    thresholds = (0.70,) + (0.90,) * 7
    if [row["views"] for row in results] != list(range(1, 9)):
        raise ValueError("each asset needs all eight fixed-photo measurements")
    return min(
        row["field_iou"] / limit - 1
        for row, limit in zip(results, thresholds, strict=True)
    )


def difficulty(results):
    return max(0, -gate_margin(results))


def select_group(rows, count, rng, prioritized):
    if not prioritized:
        return [rows[j] for j in rng.choice(len(rows), count, replace=False)]
    # Give extra visits to assets near the gate and to assets with large gaps.
    # Reserve uniform visits in each cell to keep already accurate shapes represented.
    subset = []
    failing = sorted(
        (row for row in rows if row["gap"] > 0), key=lambda row: row["gap"]
    )
    if failing:
        split = len(failing) // 2
        for population, quota in ((failing[:split], 3), (failing[split:], 4)):
            subset.extend(
                population[i]
                for i in rng.choice(
                    len(population), min(quota, len(population)), replace=False
                )
            )
    used = {row["digest"] for row in subset}
    remaining = [row for row in rows if row["digest"] not in used]
    subset.extend(
        remaining[i]
        for i in rng.choice(len(remaining), count - len(subset), replace=False)
    )
    return subset


def retain_near_gate(cell, sampled, rng):
    """Reserve half the original-asset replay slots for narrow pass margins."""
    passing = sorted(
        (row for row in cell if row["margin"] >= 0), key=lambda row: row["margin"]
    )
    candidates = passing[: (len(passing) + 1) // 2]
    reserved_count = min(len(sampled) // 2, len(candidates))
    reserved = [
        candidates[index]
        for index in rng.choice(len(candidates), reserved_count, replace=False)
    ]
    reserved_ids = {row["digest"] for row in reserved}
    remaining = [row for row in sampled if row["digest"] not in reserved_ids]
    return [*reserved, *remaining[: len(sampled) - reserved_count]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset", "fixed-report", "additions", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=73041)
    parser.add_argument("--include-retention", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or args.output.exists():
        parser.error(
            "use a new output directory, positive epoch count and nonnegative seed"
        )
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    training = {row["digest"] for row in manifest["assets"] if row["split"] == "train"}
    sources = {
        Path(row["path"]).stem: row["digest"]
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
        if row["digest"] in training
    }
    priority = {
        row["digest"] for row in json.loads(args.additions.read_text())["sources"]
    }
    report = json.loads(args.fixed_report.read_text())
    if (
        report["view_source"] != "fixed-training"
        or report["split"] != "train"
        or not report["field_only"]
        or len(report["rows"]) != len(training)
        or {row["asset"] for row in report["rows"]} != sources.keys()
        or len(sources) != len(training)
        or not priority < training
    ):
        parser.error("the audit must cover all and only fixed-photo training assets")
    assets = []
    for row in report["rows"]:
        digest = sources[row["asset"]]
        measured = row["results"]
        reference = {view["replayed_field_occupancy"]["reference"] for view in measured}
        if len(reference) != 1:
            raise ValueError("all input counts must share the same reference probes")
        margin = gate_margin(measured)
        assets.append(
            {
                "digest": digest,
                "added": digest in priority,
                "volume": reference.pop(),
                "gap": max(0, -margin),
                "margin": margin,
            }
        )
    cohorts = [
        sorted(
            (r for r in assets if r["added"] == status),
            key=lambda r: (r["volume"], r["digest"]),
        )
        for status in (False, True)
    ]
    cells = [
        list(cell)
        for group, bins in zip(cohorts, (16, 8), strict=True)
        for cell in np.array_split(group, bins)
    ]
    per_cell = 10
    if any(len(c) < per_cell for c in cells):
        parser.error("insufficient training assets in one of the replay strata")
    args.output.mkdir(parents=True)
    summary = {}
    modes = [("uniform", False), ("by-gap", True)]
    if args.include_retention:
        modes.append(("retain-near-gate", False))
    for label, prioritized in modes:
        rng = np.random.default_rng(args.seed)
        chosen = []
        for epoch in range(args.epochs):
            sample = []
            for index, cell in enumerate(cells):
                selected = select_group(cell, per_cell, rng, prioritized)
                if label == "retain-near-gate" and not cell[0]["added"]:
                    selected = retain_near_gate(
                        cell, selected, np.random.default_rng([args.seed, epoch, index])
                    )
                sample.extend(selected)
            chosen.append(sample)
        epochs = [[r["digest"] for r in rows] for rows in chosen]
        if any(len(set(row)) != 240 or not set(row) <= training for row in epochs):
            raise ValueError(
                "replay visits must be distinct and train-only within an epoch"
            )
        write_json(
            args.output / f"{label}.json",
            {"manifest_sha256": file_digest(manifest_path), "epochs": epochs},
        )
        repeated = [r for rows in chosen for r in rows]
        summary[label] = {
            "mean_maximum_normalized_gate_gap": mean(r["gap"] for r in repeated),
            "mean_reference_occupied_count": mean(r["volume"] for r in repeated),
            "already_passing_fraction": mean(r["gap"] == 0 for r in repeated),
            "original_passing_within_2pct_per_epoch": sum(
                not r["added"] and 0 <= r["margin"] <= 0.02 for r in repeated
            )
            / args.epochs,
            "added_replay_per_epoch": sum(r["added"] for r in repeated) // args.epochs,
        }
    report_path = file_digest(args.fixed_report)
    write_json(
        args.output / "verified-schedules.json",
        {
            "training_assets": len(training),
            "replay_size": 240,
            "epochs": args.epochs,
            "seed": args.seed,
            "source_field_sha256": report_path,
            "source_checkpoint": report["geometry_checkpoint"],
            **summary,
        },
    )


if __name__ == "__main__":
    main()
