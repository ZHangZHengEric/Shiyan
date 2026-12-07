"""Probe whether instance identity survives the image, plane, and SDF representations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import image_tensor
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def retrieval(gallery, queries, split):
    reference = F.normalize(torch.stack(gallery), dim=1)
    samples = F.normalize(torch.stack(queries), dim=1)
    distances = samples @ reference.T
    match = distances.argmax(dim=1)
    target = torch.arange(len(gallery), device=distances.device)
    mask = torch.tensor(split, device=distances.device)
    best_other = distances.masked_fill(
        torch.eye(len(gallery), device=distances.device, dtype=torch.bool), -torch.inf
    ).amax(dim=1)
    margin = distances.diagonal() - best_other
    return {
        name: {
            "matches": int(((match == target) & selected).sum().item()),
            "queries": int(selected.sum().item()),
            "mean_margin": float(margin[selected].mean().item()),
        }
        for name, selected in (("train", mask), ("val", ~mask))
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", nargs=2, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.2)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if manifest["views"] < 8:
        raise ValueError("probe requires disjoint groups of four views")
    gallery_views = [0, 2, 4, 6]
    probe_views = [1, 3, 5, 7]
    groups = []
    for row in manifest["assets"]:
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            views = cache["images"][gallery_views + probe_views]
        values = torch.stack([image_tensor(image) for image in views]).cuda()
        groups.append(values.reshape(2, 4, *values.shape[1:]))
    points = torch.from_numpy(
        np.random.default_rng(1729).uniform(-0.8, 0.8, (16384, 3)).astype(np.float32)
    )[None].cuda()
    report = {}
    split = [row["split"] == "train" for row in manifest["assets"]]
    for name, path in args.checkpoint:
        saved = load_checkpoint(Path(path))
        config = ModelConfig(**saved["config"])
        model = Shiyan3D(config)
        model.load_state_dict(saved["model"])
        del saved
        model.cuda().eval()
        use_image = torch.ones(2, 4, dtype=torch.bool, device="cuda")
        tokens = text_tokens("", config.text_bytes)[None].expand(2, -1).cuda()
        use_text = torch.zeros(2, dtype=torch.bool, device="cuda")
        features = {stage: ([], []) for stage in ("image_mean", "planes", "sdf")}
        captured = []
        encoder = (
            model.input_encoder
            if config.architecture == "shared"
            else model.image_encoder
        )

        def read_image_tokens(_module, _args, output):
            captured.append(
                output.reshape(2, 4, output.shape[1], output.shape[-1]).mean(dim=(1, 2))
            )

        with encoder.register_forward_hook(read_image_tokens):
            for images in groups:
                planes = model.encode(images, use_image, tokens, use_text)
                sdf = model.sdf(planes, points.expand(2, -1, -1))
                vectors = {
                    "image_mean": captured.pop(),
                    "planes": planes.flatten(1),
                    "sdf": sdf.clamp(-0.1, 0.1),
                }
                for stage, values in vectors.items():
                    for index, value in enumerate(values):
                        features[stage][index].append(value)
        report[name] = {
            stage: retrieval(gallery, probes, split)
            for stage, (gallery, probes) in features.items()
        }
        del model
    payload = json.dumps(
        {"view_groups": [gallery_views, probe_views], "models": report}, indent=2
    )
    args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
