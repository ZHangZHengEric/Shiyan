"""Train a spatial occupancy fusion head using independent mesh probes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from object_frame import frame_objects
from occupancy_fusion import (
    BoundedEvidenceFusion,
    OccupancyFusion,
    decode_single_views,
    occupancy_evidence_bounds,
)
from shape_codec import (
    IndexedTrainingDataset,
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
    surface_bracket_loss,
    uniform_probe_loss,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.model import ModelConfig
from uniform_geometry_probes import UniformGeometryProbes


def mean_geometry_iou(logits, truth):
    predicted = logits > 0
    overlap = (predicted & truth).sum(dim=-1)
    union = (predicted | truth).sum(dim=-1)
    return (overlap / union.clamp_min(1)).mean()


def supported_repair_loss(logits, original, lower, upper, truth):
    missed = truth & (original <= 0) & (upper > 0)
    extra = ~truth & (original > 0) & (lower <= 0)
    recover = (F.softplus(-logits) * missed).sum(dim=1) / missed.sum(dim=1).clamp_min(1)
    remove = (F.softplus(logits) * extra).sum(dim=1) / extra.sum(dim=1).clamp_min(1)
    return 0.5 * (recover + remove).mean()


def correct_state_retention_loss(logits, original, truth):
    correct = (original > 0) == truth
    occupied = correct & truth
    empty = correct & ~truth
    signed = torch.where(truth, logits, -logits)
    original_margin = torch.where(truth, original, -original).clamp(0, 0.25)
    deficit = (original_margin - signed).relu()
    occupied_error = (deficit * occupied).sum(dim=1) / occupied.sum(dim=1).clamp_min(1)
    empty_error = (deficit * empty).sum(dim=1) / empty.sum(dim=1).clamp_min(1)
    return 0.5 * (occupied_error + empty_error).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--uniform-probes", type=Path, required=True)
    parser.add_argument("--surface-brackets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--probe-count", type=int, default=16384)
    parser.add_argument("--lattice-side", type=int)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--view-residual", action="store_true")
    method.add_argument("--bounded-evidence", action="store_true")
    parser.add_argument("--hard-selection-loss", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.probe_count) < 1 or args.workers < 0:
        parser.error("use positive training settings")
    if args.output.exists():
        parser.error("use a new output checkpoint")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    manifest = args.dataset / "manifest.json"
    cfg = ModelConfig(image_size=json.loads(manifest.read_text())["image_size"])
    state = torch.load(args.geometry, map_location="cpu", weights_only=True)
    previous_lattice = state.get("occupancy_fusion_lattice")
    lattice_side = (
        args.lattice_side if args.lattice_side is not None else previous_lattice
    )
    if lattice_side is not None and not 2 <= lattice_side <= state["grid_size"]:
        parser.error("--lattice-side must be between 2 and the output grid size")
    if args.view_residual and lattice_side != previous_lattice:
        parser.error("the per-view residual must retain the pretrained fusion lattice")
    if args.view_residual and "occupancy_fusion" not in state:
        parser.error("--view-residual requires a pretrained fusion checkpoint")
    if args.bounded_evidence and lattice_side is None:
        parser.error("--bounded-evidence requires --lattice-side")
    if args.hard_selection_loss and not args.bounded_evidence:
        parser.error("--hard-selection-loss requires --bounded-evidence")
    if not args.view_residual and "occupancy_fusion" in state:
        parser.error("use an unfused source checkpoint or add --view-residual")
    if state.get("occupancy_fusion_view_residual", False):
        parser.error("use a fusion checkpoint before adding a per-view residual")
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    encoder = (
        image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(state["encoder"])
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    frame = state.get("object_frame", False)
    data = IndexedTrainingDataset(
        args.dataset,
        "train",
        cfg,
        8,
        1024,
        ("image",),
        42,
        view_count_cycle=(8,),
        surface_bracket_targets=args.surface_brackets,
    )
    probes = UniformGeometryProbes(
        args.uniform_probes, manifest, data.records, args.probe_count, device
    )
    if args.bounded_evidence:
        fusion = BoundedEvidenceFusion(lattice_side).to(device)
    else:
        fusion = OccupancyFusion(lattice_side, args.view_residual).to(device)
    if args.view_residual:
        restored = fusion.load_state_dict(state["occupancy_fusion"], strict=False)
        added = {f"view_residual.{key}" for key in fusion.view_residual.state_dict()}
        if set(restored.missing_keys) != added or restored.unexpected_keys:
            raise ValueError("source fusion must match all existing fusion layers")
        fusion.requires_grad_(False)
        fusion.view_residual.requires_grad_(True)
    parameters = [value for value in fusion.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.0006)
    step = 0
    for epoch in range(args.epochs):
        data.epoch = epoch
        loader = DataLoader(
            data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
        )
        totals = torch.zeros(3, device=device)
        for batch in loader:
            count = 2 + step % 7
            step += 1
            images = batch["images"][:, :count].to(device)
            present = batch["image_present"][:, :count].to(device)
            indices = batch["training_index"].to(device)
            with torch.no_grad():
                geometry_input = frame_objects(images, present) if frame else images
                code = encoder(geometry_input, present)
                baseline = codec.decode(code * scale + center)
                singles = decode_single_views(
                    encoder, codec, images, present, center, scale, frame
                )
            bounds = None
            if args.bounded_evidence:
                bounds = occupancy_evidence_bounds(baseline, singles, present)
                fused = fusion(baseline, singles, present, bounds=bounds)
            elif args.view_residual:
                fused, baseline = fusion(
                    baseline, singles, present, return_baseline=True
                )
            else:
                fused = fusion(baseline, singles, present)
            xyz, occupied = probes.draw(indices)
            scored = sample_volume_logits(fused, xyz)
            boundary = surface_bracket_loss(
                fused,
                batch["bracket_points"].to(device),
                batch["bracket_sdf"].to(device),
            )
            loss = (
                uniform_probe_loss(scored, occupied, hard=args.hard_selection_loss)
                + 0.35 * boundary
                + 0.008 * (fused - baseline).abs().mean()
            )
            original = sample_volume_logits(baseline, xyz)
            if args.hard_selection_loss:
                loss = loss + 0.35 * correct_state_retention_loss(
                    scored, original, occupied
                )
            elif bounds is not None:
                lower, upper = [sample_volume_logits(volume, xyz) for volume in bounds]
                loss = loss + 0.35 * supported_repair_loss(
                    scored, original, lower, upper, occupied
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                fusion.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                before = mean_geometry_iou(original, occupied)
                after = mean_geometry_iou(scored, occupied)
                totals += len(images) * torch.stack((loss, before, after))
        loss, before, after = (totals / len(data)).tolist()
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_assets": len(data),
                    "loss": loss,
                    "baseline_iou": before,
                    "fused_iou": after,
                }
            ),
            flush=True,
        )
    save_checkpoint(
        args.output,
        {
            **state,
            "occupancy_fusion": fusion.state_dict(),
            "occupancy_fusion_lattice": lattice_side,
            "occupancy_fusion_view_residual": args.view_residual,
            "occupancy_fusion_bounded_evidence": args.bounded_evidence,
            "occupancy_fusion_hard_selection_loss": args.hard_selection_loss,
        },
    )


if __name__ == "__main__":
    main()
