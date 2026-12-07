"""Measure reference-shape coverage in the training split without using it for inference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from numpy.lib import format
from scipy.stats import rankdata


def read_geometry(path, manifest_path, rows):
    with np.load(path, allow_pickle=False) as data:
        digests = data["digests"].tolist()
        if (
            len(set(digests)) != len(rows)
            or set(digests) != set(rows)
            or data["manifest_sha256"].item()
            != sha256(manifest_path.read_bytes()).hexdigest()
        ):
            raise ValueError("anchor labels must match every asset in the manifest")
        points = data["points"]
    side = round(len(points) ** (1 / 3))
    if side % 32 or len(points) != side**3:
        raise ValueError("expected a regular grid divisible into 32 cells per axis")
    axis = np.linspace(-1, 1, side)
    grid = points.reshape(side, side, side, 3)
    for n in range(3):
        shape = [1, 1, 1]
        shape[n] = side
        if not np.allclose(grid[..., n], axis.reshape(shape)):
            raise ValueError("anchor order differs from the XYZ lattice")

    block = side // 32
    pooled = np.empty((len(digests), 32**3), dtype=np.uint16)
    packed = np.empty((len(digests), side**3 // 8), dtype=np.uint8)
    positive = np.empty(len(digests), dtype=np.int64)
    with ZipFile(path) as archive, archive.open("occupied.npy") as stream:
        version = format.read_magic(stream)
        read_header = {
            (1, 0): format.read_array_header_1_0,
            (2, 0): format.read_array_header_2_0,
        }.get(version)
        if read_header is None:
            raise ValueError("unsupported NumPy occupancy file version")
        shape, fortran, dtype = read_header(stream)
        if shape != (len(digests), side**3) or fortran or dtype != np.bool_:
            raise ValueError("expected fixed-order boolean geometry labels")
        for n in range(len(digests)):
            row = np.frombuffer(stream.read(side**3), dtype=np.bool_)
            pooled[n] = (
                row.reshape(32, block, 32, block, 32, block)
                .sum(axis=(1, 3, 5), dtype=np.uint16)
                .ravel()
            )
            packed[n] = np.packbits(row)
            positive[n] = int(row.sum())
    if not np.all(positive > 0):
        raise ValueError("empty reference shape")
    return digests, pooled, packed, positive


def pairwise_reference_coverage(pooled, packed, positive, train, groups, queries):
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    bank = pooled[train]
    coverages = {}
    for index in queries:
        eligible = np.array([groups[i] != groups[index] for i in train])
        intersections = np.minimum(bank, pooled[index]).sum(axis=1)
        iou32 = intersections / (positive[train] + positive[index] - intersections)
        rank = np.argsort(-iou32, kind="stable")
        rank = rank[eligible[rank]]
        if not len(rank):
            raise ValueError("no training shape outside the query geometry group")
        # Within each block min(counts) bounds the exact intersection above.
        # Once this upper bound reaches the best exact IoU, no later row can win.
        best = 0.0
        examined = 0
        for start in range(0, len(rank), 8):
            if iou32[rank[start]] <= best:
                break
            batch = train[rank[start : start + 8]]
            overlap = lookup[np.bitwise_and(packed[batch], packed[index])].sum(axis=1)
            exact = overlap / (positive[batch] + positive[index] - overlap)
            best = max(best, float(exact.max()))
            examined += len(batch)
        coverages[index] = {
            "max_coarse_iou": float(iou32[rank[0]]),
            "best_reference_iou": best,
            "exact_comparisons": examined,
        }
        if len(coverages) % 100 == 0:
            print(
                f"reference shapes scored {len(coverages)}/{len(queries)}", flush=True
            )
    return coverages


def correlations(rows, key):
    score = rankdata([r["reconstruction_iou"] for r in rows])
    volume = rankdata([r["reference_occupancy"] for r in rows])
    coverage = rankdata([r[key] for r in rows])
    adjustment = np.stack([np.ones(len(rows)), volume], axis=1)
    residuals = [
        v - adjustment @ np.linalg.lstsq(adjustment, v, rcond=None)[0]
        for v in (coverage, score)
    ]
    return {
        "spearman": float(np.corrcoef(coverage, score)[0, 1]),
        "partial_rank_correlation_controlling_for_occupancy": float(
            np.corrcoef(*residuals)[0, 1]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--held-out-report", type=Path, required=True)
    parser.add_argument(
        "--train-assets", type=Path, help="Optional training subset to audit"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    rows = {row["digest"]: row for row in manifest["assets"]}
    sources = {
        row["digest"]: Path(row["path"]).stem
        for row in json.loads(args.preparation.read_text())["sources"]
    }
    counts = {
        split: sum(row["split"] == split for row in rows.values())
        for split in ("train", "val")
    }
    if (
        len(set(sources.values())) != len(rows)
        or set(sources) != set(rows)
        or counts != {"train": 1000, "val": 50}
    ):
        raise ValueError("require the complete, disjoint 1000/50 split")
    training_names = {sources[d] for d, row in rows.items() if row["split"] == "train"}
    validation_names = {sources[d] for d, row in rows.items() if row["split"] == "val"}
    training = (
        set(args.train_assets.read_text().splitlines())
        if args.train_assets
        else training_names
    )
    if len(training) < 3 or not training <= training_names:
        raise ValueError("select at least three assets from the training split")
    report = json.loads(args.held_out_report.read_text())
    if report.get("view_source") != "held-out":
        raise ValueError("use reconstruction results on held-out photos")
    reconstruction = {
        r["asset"]: r
        for r in report["assets"]
        if r["split"] == "val" or r["asset"] in training
    }
    if set(reconstruction) != training | validation_names:
        raise ValueError(
            "the reference reconstruction must cover the selected training assets and full dev"
        )

    digests, pooled, packed, positive = read_geometry(args.anchors, args.manifest, rows)
    groups = [rows[d]["group"] for d in digests]
    splits = [rows[d]["split"] for d in digests]
    if {g for g, s in zip(groups, splits, strict=True) if s == "val"} & {
        g for g, s in zip(groups, splits, strict=True) if s == "train"
    }:
        raise ValueError("geometry group leaks across the split")
    train = np.flatnonzero(np.array(splits) == "train")
    queries = [i for i, d in enumerate(digests) if sources[d] in reconstruction]
    coverages = pairwise_reference_coverage(
        pooled, packed, positive, train, groups, queries
    )
    output = {"manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest()}
    for split in counts:
        same_split = []
        for i, v in coverages.items():
            if splits[i] != split:
                continue
            name = sources[digests[i]]
            ref = reconstruction[name]
            result = next(value for value in ref["results"] if value["views"] == 8)
            if ref["split"] != split:
                raise ValueError("reconstruction split does not match the manifest")
            same_split.append(
                {
                    "asset": name,
                    "digest": digests[i],
                    **v,
                    "reference_occupancy": int(positive[i]),
                    "reconstruction_iou": result["uniform_iou"],
                }
            )
        output[split] = {
            "assets": len(same_split),
            "median_best_reference_iou": median(
                row["best_reference_iou"] for row in same_split
            ),
            "correlations": correlations(same_split, "best_reference_iou"),
            "rows": same_split,
        }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(
        {
            split: {k: v for k, v in output[split].items() if k != "rows"}
            for split in counts
        }
    )


if __name__ == "__main__":
    main()
