"""Prepare 2048-component motion and residual packets for fixed training-hand reconstruction panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pretrain_visual import read_frames
from shiyan_video.adaptive_packet import (
    PACKET_WIDTH,
    REGION_SIZES,
    decode_motion,
    interpolate_knots,
    warp_previous_frame,
)
from shiyan_video.spatial_codec import FrameSpatialCodec


def read_rgb(path, start, count):
    frames = read_frames(path, start, count, native=True, max_edge=1024)
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255


def fit_residual_basis(codec, manifest, excluded):
    covariance = torch.zeros(1024, 1024)
    rng = torch.Generator().manual_seed(1410)
    count = 0
    for row in json.loads(manifest.read_text())["train"]:
        path = manifest.parent / row["file"]
        if path.name in excluded or row["used_frames"] < 8:
            continue
        for fraction in (0.15, 0.45, 0.75):
            start = int(fraction * (row["used_frames"] - 8))
            grids = codec.encode_blocks(read_rgb(path, start, 8)[None])[0][0]
            residual = (grids[1] - grids[0, ..., -256:].repeat(1, 1, 4)).flatten(0, 1)
            sample = residual[torch.randperm(len(residual), generator=rng)[:512]]
            covariance.addmm_(sample.T, sample)
            count += len(sample)
    if count < 32:
        raise ValueError(
            "not enough samples to fit the residual basis after excluding panel recordings"
        )
    return (
        torch.linalg.eigh(covariance / count).eigenvectors[:, -32:].flip(1).contiguous()
    )


def estimate_flow(previous, pixels):
    import cv2

    def gray(images):
        weights = images.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
        return (images * weights).sum(1).clamp(0, 1).mul(255).round().byte().numpy()

    reference = gray(previous)[0]
    height, width = reference.shape
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fields = []
    pixels = F.pad(
        pixels,
        (0, width - pixels.shape[-1], 0, height - pixels.shape[-2]),
        mode="replicate",
    )
    for current in gray(pixels):
        field = estimator.calc(current, reference, None)
        reduced = cv2.resize(
            field, (width // 4, height // 4), interpolation=cv2.INTER_AREA
        )
        fields.append(np.rint(reduced * 16).clip(-32767, 32767).astype(np.int16))
    return torch.from_numpy(np.stack(fields)).permute(0, 3, 1, 2).float() / 16


def motion_candidates(previous, pixels, dense):
    height, width = pixels.shape[-2:]
    pad = (0, -width % REGION_SIZES[-1], 0, -height % REGION_SIZES[-1])
    dense = F.interpolate(dense, (height, width), mode="bilinear", align_corners=False)
    weight = F.pad(
        (pixels - previous).abs().mean(1, keepdim=True).clamp_max(0.25) + 0.005, pad
    )
    weighted_flow = F.pad(dense, pad) * weight
    still_error = (pixels - previous).square().mean((0, 1))
    time_weights = dense.new_tensor([[0.5, 0], [1, 0], [0.5, 0.5], [0, 1]])
    scores, knots = [], []
    for side in REGION_SIZES:
        weights = F.avg_pool2d(weight, side)
        values = F.avg_pool2d(weighted_flow, side)
        matrix = torch.einsum("ta,tb,tihw->hwab", time_weights, time_weights, weights)
        rhs = torch.einsum("ta,tchw->hwac", time_weights, values)
        fitted = (
            torch.linalg.solve(matrix + torch.eye(2) * 1e-6, rhs)
            .permute(2, 3, 0, 1)
            .bfloat16()
            .float()
        )
        motion = (
            interpolate_knots(fitted)
            .repeat_interleave(side, -2)
            .repeat_interleave(side, -1)
        )
        prediction = warp_previous_frame(previous, motion[:, :, :height, :width])
        gain = still_error - (pixels - prediction).square().mean((0, 1))
        scores.append(
            (F.avg_pool2d(F.pad(gain[None, None], pad), side)[0, 0] * side**2).numpy()
        )
        knots.append(fitted)
    return scores, knots


def select_regions(scores, limit=96):
    def choose(price):
        decisions = []
        value = None
        count = None
        for gain in scores:
            h, w = gain.shape
            if value is not None:
                child_value = value.reshape(h, 2, w, 2).sum((1, 3))
                child_count = count.reshape(h, 2, w, 2).sum((1, 3))
            else:
                child_value = np.zeros_like(gain)
                child_count = np.zeros(gain.shape, np.int32)
            take = gain - price > child_value
            value = np.where(take, gain - price, child_value)
            count = np.where(take, 1, child_count)
            decisions.append(take)
        return count.sum(), decisions

    low, high = 0.0, max(gain.max() for gain in scores) + 1.0
    for _ in range(28):
        price = (low + high) / 2
        if choose(price)[0] > limit:
            low = price
        else:
            high = price
    _, decisions = choose(high)
    available = np.ones_like(scores[-1], dtype=bool)
    regions = []
    for level in reversed(range(len(scores))):
        take = decisions[level] & available
        regions.extend((level, int(y), int(x)) for y, x in np.argwhere(take))
        available = np.repeat(np.repeat(available & ~take, 2, 0), 2, 1)
    return regions


def local_records(residual, basis, budget):
    coefficients = residual.reshape(-1, 1024) @ basis
    widths = torch.tensor([4, 12, 24])
    energy = coefficients.square().cumsum(1)[:, widths - 1]

    def choose(price):
        utility, index = (energy - (widths + 3) * price).max(1)
        sites = (utility > 0).nonzero().flatten()
        return sites, widths[index[sites]]

    low, high = 0.0, float(energy.max()) + 1.0
    for _ in range(26):
        price = (low + high) / 2
        sites, ranks = choose(price)
        # The BF16 record count and all addresses must remain exactly representable.
        if int((ranks + 3).sum()) + 1 > budget or len(sites) > 256:
            low = price
        else:
            high = price
    sites, ranks = choose(high)
    parts = [coefficients.new_tensor([len(sites)])]
    for index, rank in zip(sites.tolist(), ranks.tolist(), strict=True):
        y, x = divmod(index, residual.shape[2])
        parts.extend(
            [coefficients.new_tensor([y, x, rank]), coefficients[index, :rank]]
        )
    records = torch.cat(parts).bfloat16()
    return F.pad(records, (0, budget - len(records)))


def encode_block(previous_grid, current_grid, pixels, codec, basis, dense):
    previous = codec.decode_blocks(previous_grid[:, None])[0][:, -1]
    pixels = F.pad(
        pixels,
        (
            0,
            previous.shape[-1] - pixels.shape[-1],
            0,
            previous.shape[-2] - pixels.shape[-2],
        ),
        mode="replicate",
    )
    scores, knots = motion_candidates(previous, pixels, dense)
    regions = select_regions(scores)
    header = [len(regions)]
    for level, y, x in regions:
        header.extend([level, y, x, *knots[level][:, :, y, x].reshape(4).tolist()])
    header = torch.tensor(header, dtype=torch.bfloat16)
    anchor = decode_motion(header, previous, codec)
    detail = local_records(current_grid - anchor, basis, PACKET_WIDTH - len(header))
    return torch.cat((header, detail))


@torch.inference_mode()
def main(args):
    torch.set_num_threads(3)
    codec = FrameSpatialCodec(
        torch.load(args.frame_basis, weights_only=True, map_location="cpu")
    )
    panels = json.loads(args.panels.read_text())
    sources = {
        Path(r["file"]).name: args.manifest.parent / r["file"]
        for r in json.loads(args.manifest.read_text())["train"]
    }
    names = {s["file"] for s in panels}
    basis = (
        torch.load(args.residual_basis, weights_only=True, map_location="cpu")
        if args.residual_basis
        else fit_residual_basis(codec, args.manifest, names)
    )
    packets = {}
    for spec in panels:
        name, start = spec["file"], spec["first_frame"]
        if start < 8 or start % 4:
            raise ValueError(
                "the panel must start on a four-frame boundary and have two prior blocks"
            )
        frames = read_rgb(sources[name], start - 8, 80)
        grids = codec.encode_blocks(frames[None])[0][0]
        cached = None
        if args.flow_directory:
            with np.load(args.flow_directory / f"p{spec['pack']}.npz") as store:
                cached = (
                    torch.from_numpy(store["flow"]).permute(0, 3, 1, 2).float() / 16
                )
        for j in range(18):
            prev = grids[j + 1 : j + 2]
            rgb = frames[8 + j * 4 : 12 + j * 4]
            if cached is None:
                previous = codec.decode_blocks(prev[:, None])[0][:, -1]
                dense = estimate_flow(previous, rgb)
            else:
                dense = cached[j * 4 : j * 4 + 4]
            packets.setdefault(name, {})[start + j * 4] = encode_block(
                prev, grids[j + 2 : j + 3], rgb, codec, basis, dense
            )
    torch.save(dict(basis=basis, packets=packets), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "panels", "frame_basis", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--residual-basis",
        type=Path,
        help="reuse a residual PCA fit from other training recordings",
    )
    parser.add_argument(
        "--flow-directory",
        type=Path,
        help="reuse DIS fields in p<pack>.npz at quarter resolution and 1/16 pixel units",
    )
    main(parser.parse_args())
