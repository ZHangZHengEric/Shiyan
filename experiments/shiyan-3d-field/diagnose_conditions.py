"""Compare checkpoint conditioning on fixed images, query points and source meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shiyan.three_d.assets import Asset
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import image_tensor
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 0.0


def probes():
    points = np.random.default_rng(1729).uniform(-1, 1, (65536, 3)).astype(np.float32)
    rotations = []
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        cos, sin = np.cos(angle), np.sin(angle)
        transform = np.asarray([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]], np.float32)
        rotations.append(torch.from_numpy(points @ transform)[None].cuda())
    return points, rotations


def describe(masks, reference, probes_by_angle):
    matrix = [[iou(pred, truth) for truth in reference] for pred in masks]
    return [
        {
            "occupancy": float(pred.mean()),
            "iou_correct": matrix[index][index],
            "iou_swapped_mean": float(
                np.mean(
                    [
                        matrix[wrong][index]
                        for wrong in range(len(masks))
                        if wrong != index
                    ]
                )
            ),
            "best_yaw_iou": max(
                iou(mask, reference[index]) for mask in probes_by_angle[index]
            ),
            "iou_to_all_sources": matrix[index],
        }
        for index, pred in enumerate(masks)
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", nargs=2, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.22)
    dataset = args.dataset
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    selected = np.random.default_rng(955).choice(manifest["views"], 4, replace=False)
    xyz, queries = probes()
    conditions = []
    reference = []
    assets = []
    for row in manifest["assets"]:
        path = sources[row["digest"]]
        truth = Asset(path)
        reference.append(truth.contains(xyz))
        with np.load(dataset / row["file"], allow_pickle=False) as cache:
            conditions.append(
                torch.stack([image_tensor(im) for im in cache["images"][selected]])[
                    None
                ].cuda()
            )
        assets.append({"asset": path.stem, "split": row["split"]})
    results = {}
    for name, path in args.checkpoint:
        saved = load_checkpoint(Path(path))
        config = ModelConfig(**saved["config"])
        model = Shiyan3D(config)
        model.load_state_dict(saved["model"])
        del saved
        model.cuda().eval()
        occupancy = []
        use_image = torch.ones(1, 4, dtype=torch.bool, device="cuda")
        tokens = text_tokens("", config.text_bytes)[None].cuda()
        use_text = torch.zeros(1, dtype=torch.bool, device="cuda")
        for image in conditions:
            planes = model.encode(image, use_image, tokens, use_text)
            occupancy.append(
                [(model.sdf(planes, coords)[0] < 0).cpu().numpy() for coords in queries]
            )
        predictions = [masks[0] for masks in occupancy]
        results[name] = describe(predictions, reference, occupancy)
        del model
    payload = json.dumps(
        {
            "assets": assets,
            "views": selected.tolist(),
            "models": results,
            "reference_iou": [
                [iou(first, second) for second in reference] for first in reference
            ],
        },
        indent=2,
    )
    args.output.write_text(payload + "\n")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
