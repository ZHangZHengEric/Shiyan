"""Reuse view-independent geometry labels after appending rendered views."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from shiyan.three_d.data import file_digest


def rebind(source, destination, source_digest, target_digest, expected, fields):
    with np.load(source, allow_pickle=False) as archive:
        digests = archive["digests"].tolist()
        if (
            archive["manifest_sha256"].item() != source_digest
            or len(digests) != len(expected)
            or set(digests) != expected
        ):
            raise ValueError(f"{source} does not match the original geometry split")
        arrays = {name: archive[name] for name in fields}
        arrays["digests"] = archive["digests"]
    if destination.exists():
        with np.load(destination, allow_pickle=False) as existing:
            if existing["manifest_sha256"].item() != target_digest or any(
                not np.array_equal(existing[name], value)
                for name, value in arrays.items()
            ):
                raise ValueError(f"{destination} has different targets")
        return
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays, manifest_sha256=target_digest)
            stream.flush()
            destination.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--augmented", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--uniform", type=Path, required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_manifest = args.dataset / "manifest.json"
    target_manifest = args.augmented / "manifest.json"
    original = json.loads(source_manifest.read_text())
    augmented = json.loads(target_manifest.read_text())
    source_digest, target_digest = map(file_digest, (source_manifest, target_manifest))
    if (
        source_digest != augmented.get("augmented_from_manifest_sha256")
        or original["assets"] != augmented["assets"]
        or augmented["views"] <= original["views"]
        or augmented.get("fixed_training_view_pool")
        != original.get("fixed_training_view_pool", original["views"])
    ):
        raise ValueError("expected a view-only augmentation preserving the fixed views")

    all_assets = {row["digest"] for row in original["assets"]}
    train = {row["digest"] for row in original["assets"] if row["split"] == "train"}
    if len(all_assets) != len(original["assets"]):
        raise ValueError("original manifest contains duplicate assets")
    args.output.mkdir(parents=True, exist_ok=True)
    occupancy = ("points", "occupied")
    for name, source, expected, fields in (
        ("anchors", args.anchors, all_assets, occupancy),
        (
            "uniform",
            args.uniform,
            train,
            (*occupancy, "reference_containment", "uniform_only"),
        ),
        ("boundary", args.boundary, train, ("indices", "sdf", "grid_size")),
    ):
        rebind(
            source,
            args.output / f"{name}.npz",
            source_digest,
            target_digest,
            expected,
            fields,
        )


if __name__ == "__main__":
    main()
