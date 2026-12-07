"""Reuse independent interior probes and sample the added meshes in an expanded dataset."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from prepare_interior_probes import sample_interior
from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset
from shiyan.three_d.data import file_digest


def inventory(dataset):
    manifest = dataset / "manifest.json"
    rows = json.loads(manifest.read_text())["assets"]
    keys = [item["digest"] for item in rows if item["split"] == "train"]
    validation = {item["digest"] for item in rows if item["split"] == "val"}
    if len(set(keys)) != len(keys) or set(keys) & validation:
        raise ValueError("expected distinct training assets separate from validation")
    return manifest, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original-dataset", "dataset", "original-probes", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or min(args.seed, args.workers) < 1:
        parser.error("use a new output, a positive seed and a positive worker count")
    original_manifest, original_keys = inventory(args.original_dataset)
    manifest, keys = inventory(args.dataset)
    sources = {
        item["digest"]: Path(item["path"])
        for item in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    original_sources = {
        item["digest"]: Path(item["path"])
        for item in json.loads(
            (args.original_dataset / "preparation.json").read_text()
        )["sources"]
    }
    if not set(original_keys) < set(keys) or any(
        sources[key].resolve() != original_sources[key].resolve()
        and file_digest(sources[key]) != file_digest(original_sources[key])
        for key in original_keys
    ):
        raise ValueError(
            "expanded data must preserve original source meshes and add training assets"
        )
    with np.load(args.original_probes, allow_pickle=False) as archive:
        old, old_keys = archive["points"], archive["digests"].tolist()
        old_seed = int(archive["probe_seed"].item())
        if (
            archive["manifest_sha256"].item() != file_digest(original_manifest)
            or archive["reference_containment"].item() != CONTAINMENT_METHOD
            or archive["sampling"].item() != "uniform-interior"
            or len(old_keys) != len(original_keys)
            or set(old_keys) != set(original_keys)
            or len(set(old_keys)) != len(old_keys)
            or old.ndim != 3
            or old.shape[0] != len(old_keys)
            or old.shape[2] != 3
            or old.dtype != np.float32
            or not np.isfinite(old).all()
            or (np.abs(old) > 1).any()
        ):
            raise ValueError("invalid archive for the original training split")
    known = dict(zip(old_keys, old, strict=True))
    missing = [key for key in keys if key not in known]
    if args.seed == old_seed:
        parser.error("use a different seed for added probes")
    jobs = [(sources[key], key, args.seed, old.shape[1]) for key in missing]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, (key, points) in enumerate(
            zip(missing, pool.map(sample_interior, jobs), strict=True), 1
        ):
            known[key] = points
            if count % 10 == 0 or count == len(missing):
                print(
                    json.dumps(
                        {"added_assets_sampled": count, "added_assets": len(missing)}
                    ),
                    flush=True,
                )
    rng = np.random.default_rng(30193)
    checked = 0
    for cohort in (original_keys, missing):
        for key in rng.choice(
            cohort, size=min(16, len(cohort)), replace=False
        ).tolist():
            points = known[key]
            coordinates = points[
                rng.choice(len(points), size=min(256, len(points)), replace=False)
            ]
            if not Asset(sources[key]).contains(coordinates).all():
                raise ValueError(f"interior coordinate verification failed for {key}")
            checked += len(coordinates)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(
            stream,
            points=np.stack([known[key] for key in keys]),
            digests=keys,
            manifest_sha256=file_digest(manifest),
            reference_containment=CONTAINMENT_METHOD,
            sampling="uniform-interior",
            probe_seed=args.seed,
            original_probe_seed=old_seed,
            original_probe_sha256=file_digest(args.original_probes),
        )
    tmp.replace(output)
    print(
        json.dumps(
            {
                "training_assets": len(keys),
                "reused": len(original_keys),
                "sampled": len(missing),
                "probes_per_asset": old.shape[1],
                "independent_containment_checks": checked,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
