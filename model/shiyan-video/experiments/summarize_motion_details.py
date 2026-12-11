"""Score all fixed panels on identical source pixels and 8- and 16-pixel lattice phases."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from score_grid_edges import scores
from score_sharp_packet import DisplayCodec, rgba


def frequency_ratio(source, output):
    raw = source.astype("f")
    edges = np.abs(np.diff(raw.mean(-1), axis=0)) >= 5
    edges[np.arange(1, len(raw)) % 4 == 0] = False

    def energy(im):
        im = im.astype("f")
        d = (
            np.abs(im[:, 1:, 1:] - im[:, 1:, :-1])
            + np.abs(im[:, 1:, 1:] - im[:, :-1, 1:])
        ).mean(-1)
        return d[1:][edges[:, 1:, 1:]].sum(dtype=np.float64)

    return energy(output) / energy(source)


def summarize(root, experiment, dest):
    dc = DisplayCodec(root.parent / "cache/decoder.pt", "cuda")
    rows = []
    for split, cache, indices in [
        ("train", root.parent / "cache", range(3)),
        ("dev", root / "eval-cache", range(3, 7)),
    ]:
        for i in indices:
            c = torch.load(
                cache / f"clip-{i}.pt", map_location="cpu", weights_only=True
            )
            x, y, r, b = c["spec"]["relative_box"]
            h, w = c["target"].shape[-2:]
            sx = slice(round(x * w), round(r * w))
            sy = slice(round(y * h), round(b * h))
            gt = c["target"][4:, :, sy, sx].permute(0, 2, 3, 1).numpy()
            tag = f"{split}-{i}"
            methods = {}
            for k in ("pred", "truth"):
                methods[k] = np.concatenate(
                    [rgba(dc.decode(v[None].cuda()))[:, sy, sx] for v in c[k][1:]]
                )
            for k in ("uniform", "wide", "mass"):
                with np.load(experiment / f"fit-{k}/{tag}-{k}.npz") as f:
                    methods[k] = f["compressed"]
            with np.load(experiment / f"patch-{tag}/paired.npz") as f:
                methods["patch"] = f["direct"]
            with np.load(experiment / f"refine-{tag}/frames.npz") as f:
                methods["fitted"] = f["after"]
            with np.load(experiment / f"lap-{tag}/frames.npz") as f:
                for k in ("unchanged", "deblock", "lap2", "lap4"):
                    methods[k] = f[k]
            for k, pixels in methods.items():
                # Rounded display values can differ slightly from the floating point PSNR logs.
                truth = (
                    c["target"][4:, :, sy, sx].float().cuda().unflatten(0, (-1, 4))
                    / 255
                )
                pix = (
                    torch.from_numpy(pixels)
                    .cuda()
                    .permute(0, 3, 1, 2)
                    .unflatten(0, (-1, 4))
                    .float()
                    / 255
                )
                mask = truth.mean(2).diff(dim=1).abs() >= 5 / 255
                sse = (pix - truth).square().mean(2)[:, 1:][mask].double().sum().item()
                n = int(mask.sum())
                row = dict(
                    split=split,
                    panel=i,
                    method=k,
                    moving_pixels=n,
                    sse=sse,
                    display_psnr=-10 * np.log10(sse / n),
                    gradient_ratio=frequency_ratio(gt, pixels),
                )
                for p in (8, 16):
                    z = scores(gt, pixels, (sx.start, sy.start), p)
                    row[f"boundary_{p}"] = z["on_boundary"]
                    row[f"off_{p}"] = z["off_boundary"]
                rows.append(row)
    with dest.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "experiment", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        summarize(a.root, a.experiment, a.out)
