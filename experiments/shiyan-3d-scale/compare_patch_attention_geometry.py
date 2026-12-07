"""Pair supervised and control attention on the same held-out surface queries."""

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "local_mass_given_foreground",
    "local_attention_mass",
    "local_top1",
    "foreground_attention_mass",
)


def compare(control, candidate):
    if (
        any(
            control[key] != candidate[key]
            for key in ("manifest_sha256", "patch_side", "query_side")
        )
        or control["checkpoint_sha256"] == candidate["checkpoint_sha256"]
        or any(
            report["assets"] != 50 or len(report["rows"]) != 50
            for report in (control, candidate)
        )
    ):
        raise ValueError(
            "Expected different checkpoints on the same complete held-out split"
        )
    left, right = (
        {row["asset"]: row["views"] for row in report["rows"]}
        for report in (control, candidate)
    )
    if len(left) != 50 or left.keys() != right.keys():
        raise ValueError("Expected exactly the same 50 assets")
    structural_keys = (
        "supported_queries",
        "local_uniform_foreground_mass",
        "local_uniform_image_mass",
    )
    draws = np.random.default_rng(83244).integers(len(left), size=(5000, len(left)))
    scores = {}
    for view in ("1", "2", "8"):
        pairs = []
        for asset in sorted(left):
            before, after = left[asset][view], right[asset][view]
            if (
                len(before) != 2
                or len(after) != 2
                or any(
                    a[key] != b[key]
                    for a, b in zip(before, after, strict=True)
                    for key in structural_keys
                )
            ):
                raise ValueError(
                    f"Reference patch support differs for {asset}, {view} views"
                )
            pairs.append(
                [
                    [[block[key] for key in METRICS] for block in rows]
                    for rows in (before, after)
                ]
            )
        values = np.asarray(pairs)
        if not (
            np.isfinite(values).all() and ((values >= 0) & (values <= 1.000001)).all()
        ):
            raise ValueError("Expected finite attention probabilities")
        changes = values[:, 1] - values[:, 0]
        intervals = np.quantile(changes[draws].mean(axis=1), (0.025, 0.975), axis=0)
        means = values.mean(axis=0)
        scores[view] = [
            {
                key: {
                    "paired_means": means[:, block, i].tolist(),
                    "paired_delta_ci95": intervals[:, block, i].tolist(),
                    "assets_improved": int((changes[:, block, i] > 0).sum()),
                }
                for i, key in enumerate(METRICS)
            }
            for block in range(2)
        ]
    return {
        "assets": len(left),
        "manifest_sha256": control["manifest_sha256"],
        "checkpoints_sha256": [
            control["checkpoint_sha256"],
            candidate["checkpoint_sha256"],
        ],
        "views": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    before, after = (
        json.loads(path.read_text()) for path in (args.control, args.candidate)
    )
    print(json.dumps(compare(before, after), indent=2))


if __name__ == "__main__":
    main()
