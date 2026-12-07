"""Refine a geometry codec against exact mesh probes before image training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_dataset,
    image_encoder_from_checkpoint,
    occupancy_mass_loss,
    sample_volume_logits,
    surface_bracket_loss,
    uniform_probe_loss,
    volume_loss,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest
from shiyan.three_d.model import ModelConfig
from uniform_geometry_probes import UniformGeometryProbes


def anchor_targets(path, manifest, keys, selected):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["digests"].tolist()
        if (
            archive["manifest_sha256"].item() != file_digest(manifest)
            or len(names) != len(set(names))
            or not set(keys) <= set(names)
            or len(archive["points"]) != 128**3
        ):
            raise ValueError(
                "expected 128-cubed anchors for the prepared training split"
            )
        lookup = {name: i for i, name in enumerate(names)}
        targets = archive["occupied"][[lookup[key] for key in selected]]
    if targets.dtype != np.bool_ or targets.shape != (len(selected), 128**3):
        raise ValueError("invalid occupancy lattice")
    return torch.from_numpy(targets).reshape(-1, 1, 128, 128, 128)


def bracket_targets(path, keys, device):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["digests"].tolist()
        points, distance = archive["points"], archive["sdf"]
    if (
        set(names) != set(keys)
        or len(names) != len(set(names))
        or points.ndim != 4
        or points.shape[0] != len(names)
        or points.shape[-2:] != (3, 3)
        or points.shape[:-1] != distance.shape
        or not np.isfinite(points).all()
        or not np.isfinite(distance).all()
    ):
        raise ValueError("surface brackets must match the prepared training split")
    lookup = {name: i for i, name in enumerate(names)}
    indices = [lookup[name] for name in keys]
    return (
        torch.as_tensor(values[indices], device=device) for values in (points, distance)
    )


@torch.no_grad()
def photo_codes(path, source, manifest, keys, count, device):
    encoder = image_encoder_from_checkpoint(source).to(device).eval()
    encoder.load_state_dict(source["encoder"])
    config = ModelConfig(image_size=manifest["image_size"])
    dataset = fixed_training_dataset(
        TrainingDataset(
            path, "train", config, 8, 8, ("image",), 42, view_count_cycle=(8,)
        )
    )
    if [row["digest"] for row, _ in dataset.records] != keys:
        raise ValueError("photo and geometry targets must share their training order")
    samples = Subset(dataset, list(range(len(keys) - count, len(keys))))
    loader = DataLoader(samples, batch_size=4, num_workers=4)
    center, scale = source.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    codes = []
    for sample in loader:
        prefix = encode_view_prefixes(
            encoder,
            sample["images"].to(device),
            (1, 8),
            source.get("object_frame", False),
        )
        codes.append(torch.stack([prefix[n] * scale + center for n in (1, 8)], dim=1))
    return torch.cat(codes)


def photo_geometry_loss(codec, teacher, code, points, occupied):
    with torch.no_grad():
        expected = sample_volume_logits(teacher.decode(code), points)
        agreed = ((expected > 0) == occupied) & (expected.abs() <= 6)
    estimate = sample_volume_logits(codec.decode(code), points)
    agreement = F.smooth_l1_loss(estimate, expected, reduction="none")
    preservation = (agreement * agreed).sum() / agreed.sum().clamp_min(1)
    return uniform_probe_loss(estimate, occupied) + 0.10 * preservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "anchors", "uniform", "brackets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--asset-limit", type=int)
    parser.add_argument("--photo-weight", type=float, default=0.0)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or (args.asset_limit is not None and args.asset_limit < 1)
        or not np.isfinite(args.photo_weight)
        or args.photo_weight < 0
        or args.output.exists()
    ):
        parser.error("use a new output and positive training counts")
    torch.manual_seed(3617)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    manifest = args.dataset / "manifest.json"
    contents = json.loads(manifest.read_text())
    records = [row for row in contents["assets"] if row["split"] == "train"]
    keys = [row["digest"] for row in records]
    count = len(keys) if args.asset_limit is None else args.asset_limit
    if not 0 < count <= len(keys) or len(keys) != len(set(keys)):
        raise ValueError("training inputs must have unique mesh digests")
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        original.get("fixed_training_examples") != file_digest(manifest)
        or not original.get("fine_encoder")
        or not original.get("super_grid")
    ):
        raise ValueError(
            "the checkpoint must use this fixed training split and a fine codec"
        )
    codec = codec_from_checkpoint(original).to(device)
    codec.load_state_dict(original["codec"])
    codec.requires_grad_(False)
    for module in (
        codec.fine_encoder,
        codec.detail,
        codec.high_input,
        codec.high_detail,
    ):
        module.requires_grad_(True)
    tuned = [parameter for parameter in codec.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(tuned, lr=0.00025)
    probes = UniformGeometryProbes(
        args.uniform,
        manifest,
        [(row, "image") for row in records],
        4096,
        device,
        reserve=16384,
    )
    bracket_xyz, bracket_sdf = bracket_targets(args.brackets, keys, device)
    targets = anchor_targets(args.anchors, manifest, keys, keys[-count:])
    data = DataLoader(
        TensorDataset(torch.arange(len(keys) - count, len(keys)), targets),
        batch_size=2,
        shuffle=True,
    )
    photo_teacher, frozen_codes = None, None
    if args.photo_weight:
        photo_teacher = (
            codec_from_checkpoint(original).to(device).eval().requires_grad_(False)
        )
        photo_teacher.load_state_dict(original["codec"])
        frozen_codes = photo_codes(
            args.dataset, original, contents, keys, count, device
        )
        print(
            json.dumps({"cached_photo_assets": count, "prefixes": [1, 8]}), flush=True
        )
    for epoch in range(args.epochs):
        metrics = []
        for batch, (indices, truth) in enumerate(data):
            indices = indices.to(device)
            truth = truth.to(device, dtype=torch.float32)
            with torch.no_grad():
                coarse = codec.encode_coarse(truth)
            detail = codec.encode_detail(truth)
            field = codec.decode(coarse + detail)
            points, occupied = probes.draw(indices)
            uniform = uniform_probe_loss(sample_volume_logits(field, points), occupied)
            bracket_ids = torch.randperm(bracket_xyz.shape[1], device=device)[:384]
            surface = surface_bracket_loss(
                field,
                bracket_xyz[indices[:, None], bracket_ids],
                bracket_sdf[indices[:, None], bracket_ids],
            )
            loss = (
                volume_loss(field, truth)
                + 0.10 * occupancy_mass_loss(field, truth)
                + 0.02 * detail.square().mean()
                + 0.35 * uniform
                + 0.20 * surface
            )
            photo = field.new_zeros(())
            if frozen_codes is not None:
                code = frozen_codes[indices - (len(keys) - count), (epoch + batch) % 2]
                photo = photo_geometry_loss(
                    codec, photo_teacher, code, points, occupied
                )
                loss = loss + args.photo_weight * photo
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tuned, 1, error_if_nonfinite=True)
            optimizer.step()
            metrics.append(
                torch.stack(
                    (loss.detach(), uniform.detach(), surface.detach(), photo.detach())
                )
            )
        loss, uniform, surface, photo = torch.stack(metrics).mean(dim=0).tolist()
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "assets": count,
                    "loss": loss,
                    "uniform": uniform,
                    "brackets": surface,
                    "photo": photo,
                }
            ),
            flush=True,
        )
    weights = codec.state_dict()
    updated = {
        name
        for name, value in weights.items()
        if not torch.equal(value.cpu(), original["codec"][name])
    }
    if not updated or any(
        not name.startswith(("fine_encoder.", "detail.", "high_input.", "high_detail."))
        for name in updated
    ):
        raise ValueError(
            "codec adaptation unexpectedly changed frozen tensors or made no change"
        )
    save_checkpoint(
        args.output,
        {
            **original,
            "codec": weights,
            "exact_codec_adaptation": {
                "source": str(args.checkpoint),
                "manifest_sha256": file_digest(manifest),
                "assets": count,
                "epochs": args.epochs,
                "photo_weight": args.photo_weight,
                "updated_tensors": len(updated),
            },
        },
    )


if __name__ == "__main__":
    main()
