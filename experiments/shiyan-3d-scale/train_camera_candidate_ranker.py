"""Learn to rank geometry-supported projection cameras from training render poses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import camera_origins, camera_targets
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, render_views, write_json
from shiyan.three_d.model import text_tokens


class CameraCandidateRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(8))
        self.register_buffer("scale", torch.ones(8))
        self.layers = nn.Sequential(
            nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1)
        )

    def forward(self, features):
        return self.layers((features - self.mean) / self.scale).squeeze(-1)


def load_reference(job):
    entry, source, cached, settings = job
    key = int(entry["digest"][:8], 16)
    if entry["split"] == "train":
        with np.load(cached, allow_pickle=False) as data:
            indices = np.random.default_rng([37212, key]).choice(
                len(data["view_cameras"]), 8, replace=False
            )
            pictures, sizes, cameras = (
                data[name][indices]
                for name in ("images", "view_dimensions", "view_cameras")
            )
    else:
        pictures, _, sizes, cameras = render_views(
            Asset(source), np.random.default_rng([38624, key]), *settings
        )
        order = np.random.default_rng(114).permutation(8)
        pictures, sizes, cameras = pictures[order], sizes[order], cameras[order]
    return pictures, sizes, cameras


def collect(args, data, manifest, device):
    from reconstruct_with_codec import CodecReconstruction

    source_paths = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    model = (
        CodecReconstruction(
            args.geometry,
            args.appearance,
            args.calibration,
            photo_surface_checkpoint=args.photo_surface,
            projection_pose_checkpoint=args.pose_checkpoint,
        )
        .to(device)
        .eval()
    )
    tokens = text_tokens("", model.config.text_bytes)[None].to(device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    present = torch.ones((1, 8), dtype=torch.bool, device=device)
    parts = args.output / "candidates"
    parts.mkdir(parents=True, exist_ok=True)
    spec = {
        name: file_digest(getattr(args, name))
        for name in (
            "geometry",
            "appearance",
            "calibration",
            "photo_surface",
            "pose_checkpoint",
        )
    }
    spec["manifest"] = file_digest(args.dataset / "manifest.json")
    for source in (Path(__file__), Path(__file__).with_name("projected_color.py")):
        spec[source.name] = file_digest(source)
    metadata = parts / "configuration.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != spec:
            raise ValueError(
                "cached candidate features were created with different weights or logic"
            )
    else:
        write_json(metadata, spec)
    pending = [
        entry for entry in data if not (parts / f"{entry['digest']}.npz").is_file()
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for offset in range(0, len(pending), 24):
            entries = pending[offset : offset + 24]
            jobs = [
                (
                    entry,
                    source_paths[entry["digest"]],
                    args.dataset / entry["file"],
                    settings,
                )
                for entry in entries
            ]
            for entry, (pictures, sizes, cameras) in zip(
                entries, pool.map(load_reference, jobs), strict=True
            ):
                images = torch.stack([image_tensor(pic) for pic in pictures])[None].to(
                    device
                )
                truth = F.normalize(
                    camera_origins(
                        camera_targets(
                            torch.as_tensor(cameras, dtype=torch.float32),
                            torch.from_numpy(sizes),
                        ).to(device)
                    ),
                    dim=-1,
                )
                rows = []

                def observe(groups):
                    for group in groups:
                        source_index = group[0][0].source_index
                        views = torch.cat([view.camera for view, _ in group])
                        heading = F.normalize(camera_origins(views), dim=-1)
                        angle = (
                            (heading @ truth[source_index])
                            .clamp(-1, 1)
                            .acos()
                            .rad2deg()
                        )
                        values = torch.stack(
                            [view.ranking_features for view, _ in group]
                        )
                        prior = torch.stack([cost for _, cost in group])
                        rows.append(
                            (
                                values.cpu().numpy(),
                                angle.cpu().numpy(),
                                prior.cpu().numpy(),
                            )
                        )

                with torch.inference_mode():
                    model.encode(
                        images, present, tokens, absent, projection_observer=observe
                    )
                features = np.zeros((len(rows), 4, 8), dtype=np.float32)
                angles = np.full((len(rows), 4), np.inf, dtype=np.float32)
                costs = np.full_like(angles, np.inf)
                for i, (values, angle, prior) in enumerate(rows):
                    count = len(values)
                    features[i, :count], angles[i, :count], costs[i, :count] = (
                        values,
                        angle,
                        prior,
                    )
                temporary = parts / f"{entry['digest']}.pending"
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream, features=features, angles=angles, costs=costs
                    )
                temporary.replace(parts / f"{entry['digest']}.npz")
            print(
                json.dumps(
                    {
                        "prepared": len(data) - len(pending) + offset + len(entries),
                        "assets": len(data),
                    }
                ),
                flush=True,
            )
    return parts, spec


def load_rows(parts, rows, device):
    data = []
    for row in rows:
        with np.load(parts / f"{row['digest']}.npz", allow_pickle=False) as sample:
            data.append(tuple(sample[key] for key in ("features", "angles", "costs")))
    return tuple(
        torch.from_numpy(np.concatenate(values)).to(device)
        for values in zip(*data, strict=True)
    )


@torch.inference_mode()
def assess(model, values):
    x, angle, prior = values
    scores = model(x).masked_fill(~angle.isfinite(), -torch.inf)
    indices = torch.stack((prior.argmin(dim=1), scores.argmax(dim=1)), dim=-1)
    selected = angle.gather(1, indices)
    return {
        "views": len(x),
        "mean_angle_degrees": selected.mean(dim=0).tolist(),
        "within_30_degrees": (selected <= 30).sum(dim=0).tolist(),
        "nearest_candidate_mean": float(angle.amin(dim=1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "geometry",
        "appearance",
        "calibration",
        "photo-surface",
        "pose-checkpoint",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1 or (args.output / "model.pt").exists():
        parser.error("use positive training settings and a new output")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    rows = manifest["assets"]
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "val"]
    assert len(train) >= 500 and len(dev) == 50
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.manual_seed(885)
    parts, spec = collect(args, train + dev, manifest, device)
    data = load_rows(parts, train, device)
    dev_data = load_rows(parts, dev, device)
    ranker = CameraCandidateRanker().to(device)
    supported = data[0][data[1].isfinite()]
    ranker.mean.copy_(supported.mean(dim=0))
    ranker.scale.copy_(supported.std(dim=0).clamp_min(0.03))
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(*data), batch_size=128, shuffle=True)
    results = []
    for epoch in range(args.epochs):
        for features, truth, _ in loader:
            label = (-truth / 22).softmax(dim=1)
            scores = ranker(features).masked_fill(~truth.isfinite(), -100)
            loss = -(label * scores.log_softmax(dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        values = {"epoch": epoch + 1, **assess(ranker, dev_data)}
        results.append(values)
        print(json.dumps(values), flush=True)
    save_checkpoint(
        args.output / "model.pt",
        {"model": ranker.state_dict(), "training_source": spec, "epochs": args.epochs},
    )
    write_json(
        args.output / "metrics.json",
        {
            "train_assets": len(train),
            "dev_assets": len(dev),
            "train_candidates": len(data[0]),
            "epochs": results,
        },
    )


if __name__ == "__main__":
    main()
