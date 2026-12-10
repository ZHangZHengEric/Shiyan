"""Fit a spatial frame basis without using the recordings reserved for hand comparisons."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from pretrain_visual import read_frames
from shiyan_video.model import Config, DetailVideoCodec


def align_to(reference, fitted):
    # Orthogonal Procrustes preserves reconstructed pixels and aligns latent channel order.
    u, _, vh = torch.linalg.svd(reference.reshape(256, -1) @ fitted.T)
    return (u @ vh @ fitted).reshape(256, 3, 16, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "codec", "panels", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = json.loads(args.manifest.read_text())["train"]
    excluded = {p["file"] for p in json.loads(args.panels.read_text())}
    gen = torch.Generator().manual_seed(9137)
    covariance = torch.zeros((768, 768))
    count = 0
    for row in rows:
        path = args.manifest.parent / row["file"]
        if path.name in excluded or row["used_frames"] < 8:
            continue
        for fraction in (0.15, 0.45, 0.75):
            start = int(fraction * (row["used_frames"] - 8))
            raw = read_frames(path, start, 8, native=True, max_edge=1024)
            frames = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255
            patches = F.unfold(frames - 0.5, 16, stride=16).transpose(1, 2)
            amplitude = patches.diff(dim=0).abs().mean(-1).flatten()
            candidates = patches[1:].reshape(-1, 768)
            ids = torch.randperm(len(candidates), generator=gen)[:1024]
            sample = candidates[ids]
            weight = 0.5 + 0.5 * (
                amplitude[ids] / amplitude.mean().clamp_min(0.002)
            ).clamp_max(24)
            covariance.addmm_(sample.T, sample * weight[:, None])
            count += len(ids)
    if count < 256:
        raise ValueError(
            "insufficient training patches after excluding evaluation recordings"
        )
    basis = torch.linalg.eigh(covariance / count).eigenvectors[:, -256:].T.contiguous()
    checkpoint = torch.load(
        args.codec, mmap=True, weights_only=True, map_location="cpu"
    )
    old = DetailVideoCodec(Config.from_checkpoint(checkpoint["config"])).basis
    torch.save(align_to(old, basis), args.output)
    print(json.dumps(dict(patches=count, excluded=sorted(excluded))), flush=True)


if __name__ == "__main__":
    main()
