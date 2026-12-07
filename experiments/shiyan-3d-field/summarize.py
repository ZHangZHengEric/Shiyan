"""Summarize a pilot run and time the two field architectures on one workload."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import read_image
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def summarize_losses(path, checkpoint_epoch):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    epochs = [row for row in rows if "epoch" in row]
    best = min(epochs, key=lambda row: row["validation"]["image"]["loss"])
    if checkpoint_epoch != best["epoch"]:
        raise ValueError(
            "selected checkpoint does not match the lowest validation loss"
        )

    def loss_row(row):
        return {
            "epoch": row["epoch"],
            "train_loss": row["train_loss"],
            "train_base_loss": row["train_base_loss"],
            "val_loss": row["validation"]["image"]["loss"],
            "val_base_loss": row["validation"]["image"].get(
                "base_loss", row["validation"]["image"]["loss"]
            ),
        }

    return {
        "parameters": rows[0]["parameters"],
        "train_records_per_epoch": rows[0]["train_examples"],
        "validation_records_per_epoch": rows[0]["validation_examples"],
        "best_train": loss_row(min(epochs, key=lambda row: row["train_loss"])),
        "best_validation": loss_row(best),
        "last": loss_row(epochs[-1]),
    }


def time_cuda(operation):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = operation()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end)


def benchmark(checkpoint, image_paths, geometry, materials):
    config = ModelConfig(**checkpoint["config"])
    model = Shiyan3D(config)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()
    images = torch.stack([read_image(path, config.image_size) for path in image_paths])
    images = images[None].cuda()
    available = torch.ones(images.shape[:2], dtype=torch.bool, device="cuda")
    tokens = text_tokens("", config.text_bytes)[None].cuda()
    use_text = torch.zeros(1, dtype=torch.bool, device="cuda")
    rows = []
    for iteration in range(9):
        planes, encode = time_cuda(
            lambda: model.encode(images, available, tokens, use_text)
        )
        _, sdf = time_cuda(
            lambda: [model.sdf(planes, batch[None]) for batch in geometry]
        )
        _, material = time_cuda(
            lambda: [model.material(planes, batch[None]) for batch in materials]
        )
        if iteration >= 2:
            rows.append((encode, sdf, material, encode + sdf + material))
    return dict(
        zip(
            ("encode_ms", "sdf_ms", "material_ms", "total_ms"),
            (round(median(timings), 2) for timings in zip(*rows)),
        )
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--image", type=Path, nargs=4, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    axis = torch.linspace(-1, 1, 128, device="cuda")
    points = torch.cartesian_prod(axis, axis, axis)
    geometry = points.split(32768)
    materials = points[::8].contiguous().split(32768)
    checkpoint = load_checkpoint(args.checkpoint)
    report = summarize_losses(args.log, checkpoint["epoch"])
    report["forward"] = {
        "device": torch.cuda.get_device_name(),
        "views": len(args.image),
        "sdf_points": len(points),
        "material_points": sum(len(batch) for batch in materials),
        "shared": benchmark(checkpoint, args.image, geometry, materials),
        "original": benchmark(
            load_checkpoint(args.baseline), args.image, geometry, materials
        ),
    }
    payload = json.dumps(report, indent=2) + "\n"
    args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
