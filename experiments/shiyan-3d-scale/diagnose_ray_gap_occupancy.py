"""Relate measured interior ray gaps to actual fixed-photo OBJ errors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_mesh_occupancy import METRICS, mesh_metrics


def load_audits(paths):
    settings = (
        "geometry_checkpoint",
        "dense_probe_count",
        "resolution",
        "view_source",
        "uniform_probe_seed",
        "mesh_extraction",
    )
    loaded = [json.loads(path.read_text()) for path in paths]
    initial = loaded[0]
    if not initial["dense_probe_count"] or initial["view_source"] != "fixed-training":
        raise ValueError("Expected dense mesh reports on fixed training photos")
    rows = {}
    for report in loaded:
        if (
            any(report[key] != initial[key] for key in settings)
            or report["split"] != "train"
            or report["field_only"]
            or report["lattice_only"]
            or report["rerendered_fixed_cameras"]
            or len(report["rows"]) != report["audited_assets"]
        ):
            raise ValueError("Incomplete or incompatible mesh shards")
        for row in report["rows"]:
            if row["asset"] in rows:
                raise ValueError(f"Duplicate mesh audit for {row['asset']}")
            rows[row["asset"]] = row
    return rows, {key: initial[key] for key in settings}


def ray_gap_measures(labels):
    front, back, thickness, hit = labels.astype(np.float32).transpose(1, 0, 2, 3)
    span = back - front
    eligible = (hit > 0.5) & (span > 0.003) & (thickness > 0)
    # Ignore differences smaller than the float16 label precision or trivial gaps.
    gap = np.maximum(0, span - thickness)
    separated = eligible & (gap >= 0.01) & (gap >= 0.025 * span)
    seen = np.count_nonzero(eligible)
    if not seen:
        raise ValueError("No valid reference rays in the fixed photos")
    return {
        "labeled_rays": seen,
        "fraction_with_gap": np.count_nonzero(separated) / seen,
        "fraction_thin": np.count_nonzero(eligible & (span < 0.06)) / seen,
    }


def analyze(dataset, targets, audit_paths):
    rows, settings = load_audits(audit_paths)
    manifest = (dataset / "manifest.json").read_bytes()
    preparation = json.loads((dataset / "preparation.json").read_text())
    sources = {r["digest"]: Path(r["path"]).stem for r in preparation["sources"]}
    train = [
        r["digest"] for r in json.loads(manifest)["assets"] if r["split"] == "train"
    ]
    if (
        len(rows) != len(train)
        or len(set(train)) != len(train)
        or set(rows) != {sources[d] for d in train}
    ):
        raise ValueError("Audits must cover the complete training manifest")
    with np.load(targets, allow_pickle=False) as archive:
        digests = archive["digests"].tolist()
        if (
            archive["manifest_sha256"].item() != hashlib.sha256(manifest).hexdigest()
            or archive["target_format"].item() != "camera-ray-intervals-v1"
            or len(set(digests)) != len(train)
            or set(digests) != set(train)
        ):
            raise ValueError("Ray labels must match the training manifest")
        grid = archive["maps"]
    points = settings["dense_probe_count"]
    evidence = []
    for digest, labels in zip(digests, grid, strict=True):
        row = rows[sources[digest]]
        indices = row["prepared_view_indices"]
        entries = row["results"]
        if (
            len(indices) != 8
            or len(set(indices)) != 8
            or min(indices) < 0
            or max(indices) >= len(labels)
            or [entry["views"] for entry in entries] != list(range(1, 9))
        ):
            raise ValueError("Expected the eight distinct prepared photos")
        reference, measurements = mesh_metrics(entries[-1], "dense_", points)
        evidence.append(
            {
                "asset": row["asset"],
                "reference_probes": reference,
                **ray_gap_measures(labels[indices]),
                **dict(zip(METRICS, measurements, strict=True)),
            }
        )
    groups = []
    by_volume = sorted(evidence, key=lambda r: (r["reference_probes"], r["asset"]))

    def describe(group):
        return {
            "assets": len(group),
            **{
                key: float(np.mean([r[key] for r in group]))
                for key in ("fraction_with_gap", "fraction_thin", *METRICS)
            },
        }

    for volume in np.array_split(np.asarray(by_volume, dtype=object), 4):
        by_gap = sorted(volume, key=lambda r: (r["fraction_with_gap"], r["asset"]))
        split = len(by_gap) // 2
        groups.append(
            {
                "all": describe(by_gap),
                "fewer_gapped_rays": describe(by_gap[:split]),
                "more_gapped_rays": describe(by_gap[split:]),
            }
        )
    return {
        **settings,
        "photos_per_asset": 8,
        "overall": describe(evidence),
        "volume_groups": groups,
        "rows": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--audits", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.dataset, args.targets, args.audits), indent=2))


if __name__ == "__main__":
    main()
