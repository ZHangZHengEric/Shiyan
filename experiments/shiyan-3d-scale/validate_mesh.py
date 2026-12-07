"""Bounded worker for screening one downloaded GLB."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from shiyan.three_d.assets import Asset


def main():
    path = Path(sys.argv[1])
    try:
        asset = Asset(path)
        vertices = np.unique(
            np.rint(asset.solid.vertices * 10000).astype("<i4"), axis=0
        )
        signature = hashlib.sha256(vertices.tobytes()).hexdigest()
        axis = np.linspace(-0.77, 0.77, 14)
        probes = np.stack(
            np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        occupancy = asset.contains(probes)
        print(
            json.dumps(
                {
                    "group": signature,
                    "faces": len(asset.mesh.faces),
                    "fingerprint": np.packbits(occupancy).tobytes().hex(),
                    "has_base_texture": any(
                        material.color_map is not None for material in asset.materials
                    ),
                }
            )
        )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        RuntimeError,
        AssertionError,
    ) as error:
        print(json.dumps({"error": str(error)}))


if __name__ == "__main__":
    main()
