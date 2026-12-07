"""Interpolate compatible geometry checkpoints with a frozen DINOv2 extension."""

import argparse
import json
from pathlib import Path

import torch


FROZEN_PREFIX = "pretrained_rgb.backbone."
PROJECTION = "pretrained_rgb.projection.weight"
PARAMETER_KEYS = ("encoder", "codec", "mesh_head")


def check_normalization(baseline, pretrained):
    a, b = (model.get("normalization") for model in (baseline, pretrained))
    if a is None and b is None:
        return
    if (
        a is None
        or b is None
        or not all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    ):
        raise ValueError("geometry checkpoints must share latent normalization")


def interpolate(baseline, pretrained, factor):
    if not 0 <= factor <= 1:
        raise ValueError("the interpolation factor must be between zero and one")
    for key in (
        "grid_size",
        "shape_basis_rank",
        "image_projection_width",
        "mesh_compact_bounds",
        "object_frame",
        "photo_ray_context_high_res",
        "fixed_training_examples",
    ):
        if baseline.get(key) != pretrained.get(key):
            raise ValueError(f"the geometry checkpoints disagree at {key}")
    if baseline.get("pretrained_rgb_config") or not pretrained.get(
        "pretrained_rgb_config"
    ):
        raise ValueError(
            "only the second checkpoint should contain pretrained RGB features"
        )
    check_normalization(baseline, pretrained)
    output = dict(pretrained)
    for name in PARAMETER_KEYS:
        first, second = baseline[name], pretrained[name]
        if not first.keys() <= second.keys():
            raise ValueError(f"the pretrained checkpoint is missing {name} parameters")
        extra = second.keys() - first.keys()
        expected = {key for key in extra if key.startswith(FROZEN_PREFIX)}
        if name == "encoder":
            expected.add(PROJECTION)
        if extra != expected or (name != "encoder" and extra):
            raise ValueError(f"unexpected parameters added in {name}")
        weights = dict(second)
        for key, old in first.items():
            newer = second[key]
            if newer.shape != old.shape or newer.dtype != old.dtype:
                raise ValueError(f"shape or dtype changed at {name}.{key}")
            if old.is_floating_point():
                weights[key] = torch.lerp(old, newer, factor)
            elif not torch.equal(old, newer):
                raise ValueError(f"non-floating state changed at {name}.{key}")
        if name == "encoder":
            weights[PROJECTION] = weights[PROJECTION] * factor
        output[name] = weights
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "pretrained", "output", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--factor", type=float, default=0.5)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error("use new checkpoint and report paths")
    baseline, pretrained = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (args.baseline, args.pretrained)
    ]
    state = interpolate(baseline, pretrained, args.factor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(args.output)
    args.report.write_text(
        json.dumps(
            {
                "baseline": str(args.baseline),
                "pretrained": str(args.pretrained),
                "factor": args.factor,
                "output": str(args.output),
                "geometry_parameters": state["geometry_parameters"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
