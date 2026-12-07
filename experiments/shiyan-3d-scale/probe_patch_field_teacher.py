"""Compare direct reference-field supervision with probe loss for frozen RGB features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from audit_exported_geometry import probe_score
from audit_patch_field_capacity import (
    UNIFORM_COUNT,
    VIEWS,
    fit_residual,
    make_jobs,
    prepare,
)
from native_codec import decode_geometry, unpack_mesh_phases
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    patch_field_correction_loss,
    sample_volume_logits,
    uniform_probe_loss,
)
from shiyan.three_d.data import image_tensor, write_json


PHASE_SIDE = 8


class PatchNeighborhoodHead(torch.nn.Module):
    """Decode local image evidence together with the existing occupancy field."""

    def __init__(self, include_base):
        super().__init__()
        self.include_base = include_base
        self.project = torch.nn.Linear(96, 8)
        self.input = torch.nn.Conv3d(9, 12, 1)
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Conv3d(12, 12, 3, padding=1, groups=12),
                torch.nn.GELU(),
                torch.nn.Conv3d(12, 12, 1),
            )
            for _ in range(2)
        )
        self.output = torch.nn.Conv3d(12, 1, 1)
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, features, base):
        local = self.project(features).transpose(1, 2).reshape(-1, 8, 8, 8, 8)
        size = (8 * PHASE_SIDE,) * 3
        local = F.interpolate(local, size=size, mode="trilinear", align_corners=True)
        geometry = (
            F.interpolate(base, size=size, mode="trilinear", align_corners=True).tanh()
            if self.include_base
            else torch.zeros_like(local[:, :1])
        )
        local = self.input(torch.cat((local, geometry), dim=1))
        for block in self.blocks:
            local = local + block(local)
        return self.output(local)


@dataclass
class Example:
    group: str
    asset: str
    views: int
    features: torch.Tensor
    base: torch.Tensor
    fit_points: torch.Tensor
    fit_truth: torch.Tensor
    score_points: torch.Tensor
    score_truth: np.ndarray
    teacher: torch.Tensor | None


def cases(item, encoder, codec, state, normal, device, fit_steps):
    group, asset, images, points, labels, score, truth = item
    patches = []

    def capture(_head, inputs):
        patches.append(inputs[0])

    layer = encoder.patch_refinement.field_residual
    handle = layer.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            images = torch.stack([image_tensor(photo) for photo in images])[None].to(
                device
            )
            codes = encode_view_prefixes(encoder, images, VIEWS, state["object_frame"])
    finally:
        handle.remove()
    assert len(patches) == len(VIEWS)
    points = torch.from_numpy(points)[None]
    labels = torch.from_numpy(labels)[None]
    score = torch.from_numpy(score)[None]
    for count, features in zip(VIEWS, patches, strict=True):
        with torch.no_grad():
            volume, _ = decode_geometry(
                codec, codes[count][:, :32] * normal[1] + normal[0]
            )
        teacher = None
        if group != "val" and fit_steps:
            fit = points.to(device)
            base = sample_volume_logits(volume, fit)
            teacher = fit_residual(
                base, fit, labels.to(device).float(), 8 * PHASE_SIDE, fit_steps
            ).cpu()
        yield Example(
            group,
            asset,
            count,
            features.cpu(),
            volume.cpu(),
            points,
            labels,
            score,
            truth,
            teacher,
        )


def predict(head, features, base):
    if isinstance(head, PatchNeighborhoodHead):
        return head(features, base)
    phases = head(features).transpose(1, 2).reshape(-1, PHASE_SIDE**3, 8, 8, 8)
    return unpack_mesh_phases(phases, PHASE_SIDE, PHASE_SIDE)


def upsample(field, volume):
    return F.interpolate(
        field, size=volume.shape[-3:], mode="trilinear", align_corners=True
    )


def useful_teacher_loss(base, patch, teacher, points, occupied):
    """Distill only corrections that fix a reference probe's occupancy sign."""
    prediction = sample_volume_logits(patch, points)
    with torch.no_grad():
        before = sample_volume_logits(base, points)
        after = before + sample_volume_logits(teacher, points)
        useful = ((before > 0) != occupied) & ((after > 0) == occupied)
        target = torch.where(occupied, 0.25, -0.25) - before
    error = F.smooth_l1_loss(prediction, target.clamp(-2, 2), reduction="none")
    # Balance added and removed material so a background-heavy image cannot dominate.
    masks = torch.stack((useful & occupied, useful & ~occupied), dim=1)
    counts = masks.sum(dim=-1)
    averages = (error[:, None] * masks).sum(dim=-1) / counts.clamp_min(1)
    return averages.sum() / counts.gt(0).sum().clamp_min(1)


def train(heads, training, device, epochs, probe_count):
    rng = np.random.default_rng(72907)
    torch_rng = torch.Generator().manual_seed(3341)
    optimizers = {
        name: torch.optim.AdamW(head.parameters(), lr=0.002)
        for name, head in heads.items()
    }
    for epoch in range(epochs):
        losses = {name: [] for name in heads}
        for index in rng.permutation(len(training)):
            case = training[index]
            features = case.features.to(device)
            base = case.base.to(device)
            teacher = None if case.teacher is None else case.teacher.to(device)
            sample = (
                slice(UNIFORM_COUNT)
                if probe_count == UNIFORM_COUNT
                else torch.randint(UNIFORM_COUNT, (probe_count,), generator=torch_rng)
            )
            points = case.fit_points[:, sample].to(device)
            labels = case.fit_truth[:, sample].to(device)
            for name, head in heads.items():
                field = predict(head, features, base)
                if name == "teacher":
                    weight = 0.25 + teacher.abs().clamp(max=3)
                    cost = (
                        F.smooth_l1_loss(field, teacher, reduction="none") * weight
                    ).mean()
                else:
                    patch = upsample(field, base)
                    if name == "geometry_iou":
                        logits = sample_volume_logits(base + patch, points)
                        cost = uniform_probe_loss(logits * 0.25, labels, hard=True)
                    else:
                        cost = patch_field_correction_loss(
                            base + patch, patch, points, labels
                        )
                    if name == "teacher_gated":
                        cost = cost + 0.5 * useful_teacher_loss(
                            base, patch, upsample(teacher, base), points, labels
                        )
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                optimizer.step()
                losses[name].append(cost.item())
        print(
            json.dumps(
                {"epoch": epoch + 1, "losses": {k: mean(v) for k, v in losses.items()}}
            ),
            flush=True,
        )


@torch.no_grad()
def score_cases(heads, cases, device):
    for case in cases:
        points = case.score_points.to(device)
        base = case.base.to(device)
        features = case.features.to(device)
        volumes = {"base": base}
        for name, head in heads.items():
            volumes[name] = base + upsample(predict(head, features, base), base)
        if case.teacher is not None:
            volumes["teacher_fit"] = base + upsample(case.teacher.to(device), base)
        scores = {
            name: probe_score(
                sample_volume_logits(volume, points)[0].cpu().numpy() > 0,
                case.score_truth,
            )
            for name, volume in volumes.items()
        }
        yield {
            "group": case.group,
            "asset": case.asset,
            "views": case.views,
            "scores": scores,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixed-field-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--probe-count", type=int, default=8192)
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--include-gated", action="store_true")
    diagnostic.add_argument("--neighborhood", action="store_true")
    diagnostic.add_argument("--neighborhood-iou", action="store_true")
    diagnostic.add_argument("--geometry-iou-only", action="store_true")
    args = parser.parse_args()
    if min(args.per_group, args.epochs, args.fit_steps) < 1 or args.per_group > 50:
        parser.error("invalid asset count or step budget")
    if not 1 <= args.probe_count <= UNIFORM_COUNT:
        parser.error("probe count exceeds the uniform training probe set")
    neighborhood = args.neighborhood or args.neighborhood_iou or args.geometry_iou_only
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18 if neighborhood else 0.14)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    with_field = dict(
        state, patch_field_residual=True, patch_field_phase_side=PHASE_SIDE
    )
    encoder = (
        image_encoder_from_checkpoint(with_field)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    missing, unexpected = encoder.load_state_dict(state["encoder"], strict=False)
    assert not unexpected and set(missing) == {
        "patch_refinement.field_residual.weight",
        "patch_refinement.field_residual.bias",
    }
    normal = [
        x.to(device)
        for x in (state.get("normalization") or (torch.zeros(1), torch.ones(1)))
    ]
    examples = []
    with ProcessPoolExecutor(
        max_workers=3, mp_context=mp.get_context("spawn")
    ) as workers:
        for serial, item in enumerate(
            workers.map(
                prepare,
                make_jobs(args.dataset, args.fixed_field_report, args.per_group),
            ),
            1,
        ):
            examples.extend(
                cases(
                    item,
                    encoder,
                    codec,
                    state,
                    normal,
                    device,
                    0 if neighborhood else args.fit_steps,
                )
            )
            print(json.dumps({"prepared_assets": serial}), flush=True)
    training = [case for case in examples if case.group != "val"]
    assert len(training) == args.per_group * 2 * len(VIEWS)
    if neighborhood:
        torch.manual_seed(43991)
        heads = {
            "image_only": PatchNeighborhoodHead(False).to(device),
            "image_and_geometry": PatchNeighborhoodHead(True).to(device),
        }
        if args.neighborhood_iou:
            heads["geometry_iou"] = PatchNeighborhoodHead(True).to(device)
        for head in heads.values():
            head.load_state_dict(heads["image_only"].state_dict())
        if args.geometry_iou_only:
            heads = {"geometry_iou": heads["image_and_geometry"]}
    else:
        names = (
            ("probes", "teacher", "teacher_gated")
            if args.include_gated
            else ("probes", "teacher")
        )
        heads = {name: torch.nn.Linear(96, PHASE_SIDE**3).to(device) for name in names}
        for head in heads.values():
            head.load_state_dict(encoder.patch_refinement.field_residual.state_dict())
    train(heads, training, device, args.epochs, args.probe_count)
    rows = list(score_cases(heads, examples, device))
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "head_parameters": sum(
                p.numel() for p in next(iter(heads.values())).parameters()
            ),
            "per_group": args.per_group,
            "fit_steps": 0 if neighborhood else args.fit_steps,
            "epochs": args.epochs,
            "probe_count": args.probe_count,
            "trained_on_val": False,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
