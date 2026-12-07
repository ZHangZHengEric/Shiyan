"""Build equal-budget geometry training schedules from train-only shape coverage."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def schedules(coverage, epochs, per_quartile, seed):
    rng = np.random.default_rng(seed)
    ordered = sorted(
        coverage, key=lambda row: (row["reference_occupancy"], row["digest"])
    )
    groups = np.array_split(np.arange(len(ordered)), 4)
    if not 0 < per_quartile <= min(map(len, groups)) or epochs < 1:
        raise ValueError("replay requires nonempty, equally sized epoch budgets")
    strata_per_quartile = min(10, per_quartile)
    per_stratum, remainder = divmod(per_quartile, strata_per_quartile)
    strata = [
        (stratum, per_stratum + (i < remainder))
        for group in groups
        for i, stratum in enumerate(np.array_split(group, strata_per_quartile))
    ]
    names = np.array([row["digest"] for row in ordered])
    iou = np.array([row["best_reference_iou"] for row in ordered])
    volume = np.array([row["reference_occupancy"] for row in ordered])
    if (
        not np.isfinite(iou).all()
        or not ((0 <= iou) & (iou <= 1)).all()
        or not (volume > 0).all()
    ):
        raise ValueError("invalid geometry coverage values")

    draws = {"uniform": [], "undercovered": []}
    for _ in range(epochs):
        noise = rng.gumbel(size=len(ordered))
        for mode, scores in (("uniform", noise), ("undercovered", noise - 5 * iou)):
            selected = np.concatenate(
                [
                    rows[np.argsort(-scores[rows], kind="stable")[:needed]]
                    for rows, needed in strata
                ]
            )
            draws[mode].append(selected)
    report = {}
    result = {}
    for mode, entries in draws.items():
        ix = np.concatenate(entries)
        report[mode] = {
            "mean_best_reference_iou": float(iou[ix].mean()),
            "mean_reference_occupancy": float(volume[ix].mean()),
            "distinct_assets_replayed": len(np.unique(ix)),
            "mean_coverage_by_volume_quartile": [
                float(iou[ix[np.isin(ix, g)]].mean()) for g in groups
            ],
        }
        result[mode] = [names[indices].tolist() for indices in entries]
    report["epochs"] = epochs
    report["extra_per_epoch"] = 4 * per_quartile
    report["volume_strata"] = len(strata)
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--per-quartile", type=int, default=40)
    parser.add_argument("--seed", type=int, default=24841)
    args = parser.parse_args()
    digest = sha256(args.manifest.read_bytes()).hexdigest()
    manifest = json.loads(args.manifest.read_text())
    coverage = json.loads(args.coverage.read_text())
    training = {row["digest"] for row in manifest["assets"] if row["split"] == "train"}
    rows = coverage["train"]["rows"]
    if (
        coverage["manifest_sha256"] != digest
        or len(rows) != len(training)
        or {row["digest"] for row in rows} != training
    ):
        raise ValueError(
            "coverage must contain every training asset in the supplied manifest"
        )
    result, summary = schedules(rows, args.epochs, args.per_quartile, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, indices in result.items():
        with (args.output / f"{mode}.json").open("x") as stream:
            json.dump({"manifest_sha256": digest, "epochs": indices}, stream, indent=2)
            stream.write("\n")
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
