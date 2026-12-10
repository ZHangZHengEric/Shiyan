"""Score a fixed training-shot hand crop against the decoded source recording."""

import json
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from pretrain_visual import read_frames


def score_hand(spec, source, first_frame, frames, destination):
    if Path(source).name != spec["file"] or first_frame != spec["first_frame"]:
        raise ValueError(
            "preview frame range does not match the configured native hand crop"
        )
    x0, y0, x1, y1 = spec["source_box"]
    native = read_frames(source, first_frame, len(frames[0]), native=True)
    truth = (
        torch.from_numpy(native[:, y0:y1, x0:x1].copy()).permute(0, 3, 1, 2).float()
        / 255
    )
    panels = [truth]
    metrics = {}
    differences = truth.mean(1).diff(dim=0)
    active = differences.abs() >= 5 / 255
    boundary = ((torch.arange(1, len(truth)) + first_frame) % 4 == 0)[:, None, None]
    motion_masks = {"motion": active & ~boundary, "boundary": active & boundary}
    for part, mask in motion_masks.items():
        metrics[part + "_pixels"] = int(mask.sum())
    for label, seq in zip(("input", "codec", "compressed"), frames, strict=True):
        ih, iw = seq.shape[-2:]
        # Fractions preserve half-pixel ROI boundaries across all resolution variants.
        xa, ya, xb, yb = spec["relative_box"]
        crop = seq[
            :, :, round(ya * ih) : round(yb * ih), round(xa * iw) : round(xb * iw)
        ]
        restored = F.interpolate(
            crop.float().clamp(0, 1),
            truth.shape[-2:],
            mode="bicubic",
            align_corners=False,
        ).clamp(0, 1)
        rgb_mse = (restored - truth).square().mean(dim=1)
        metrics[label + "_native_db"] = float(-10 * torch.log10(rgb_mse.mean().clamp_min(1e-12)))
        changes = restored.mean(1).diff(dim=0)
        for part, mask in motion_masks.items():
            predicted = changes[mask]
            actual = differences[mask]
            energy = actual.abs().sum().clamp_min(1e-9)
            prefix = f"{label}_{part}"
            metrics[prefix + "_amplitude"] = float(predicted.abs().sum() / energy)
            metrics[prefix + "_cosine"] = float(
                F.cosine_similarity(predicted, actual, dim=0)
            )
            if actual.numel():
                metrics[prefix + "_native_db"] = float(
                    -10 * torch.log10(rgb_mse[1:][mask].mean().clamp_min(1e-12))
                )
                # A held frame scores 1. Perfectly matched signed changes score 0.
                metrics[prefix + "_relative_error"] = float(
                    (predicted - actual).abs().sum() / energy
                )
        if label != "input":
            panels.append(restored)
    data = (
        (torch.cat(panels, dim=-1).permute(0, 2, 3, 1) * 255)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(data[5]).save(destination.with_suffix(".png"))
    with av.open(str(destination.with_suffix(".mp4")), "w") as media:
        stream = media.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = (
            data.shape[2],
            data.shape[1],
            "yuv420p",
        )
        for image in data:
            media.mux(
                stream.encode(
                    av.VideoFrame.from_ndarray(
                        np.ascontiguousarray(image), format="rgb24"
                    )
                )
            )
        media.mux(stream.encode())
    destination.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    return metrics
