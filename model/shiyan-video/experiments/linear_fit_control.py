"""Capacity diagnostic: a supervised ridge readout over observed 2048-dimensional packets."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from score_sharp_packet import DisplayCodec, rgba


def load_data(cache, inputs, i):
    c = torch.load(cache / f"clip-{i}.pt", weights_only=True, map_location="cpu")
    code = torch.as_tensor(np.load(inputs / f"train{i}/code.npy")).bfloat16().float()
    return c, code.cuda()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    a.out.mkdir()
    dc = DisplayCodec(root.parent / "cache/decoder.pt", "cuda")
    torch.set_num_threads(2)
    train = [load_data(root.parent / "cache", root, i) for i in range(3)]
    blind = [load_data(root / "eval-cache", root / "blind-inputs", i) for i in range(7)]
    codes = torch.cat([v for _, v in train])
    scale = codes.square().mean(0).clamp_min(1e-4).sqrt()

    def features(x):
        return torch.nn.functional.normalize(x / scale, dim=1)

    x = features(codes)
    k = x @ x.T
    # Reverse-fitted coefficient map is linear. Neither timestamps nor source identity enter inference.
    den = torch.linalg.solve(
        k.double() + torch.eye(len(k), device="cuda") * 1e-5, x.double()
    ).float()
    delta = (
        torch.cat([(v["truth"][1:].float() - v["pred"][1:].float()) for v, _ in train])
        .flatten(1)
        .cuda()
    )
    gram = (delta @ delta.T).double()
    _, vec = torch.linalg.eigh(gram)
    out = {}
    for rank in (8, 24, 51):
        proj = vec[:, -rank:].float()
        weights = (proj.T @ den).contiguous()
        atlas = (proj.T @ delta).half()
        torch.save(
            {"map": weights.cpu(), "dictionary": atlas.cpu(), "scale": scale.cpu()},
            a.out / f"rank-{rank}.pt",
        )
        for label, items in [("train", train), ("blind", blind)]:
            for i, (v, code) in enumerate(items):
                co = features(code) @ weights.T
                spec = v["spec"]
                gt = v["target"].unflatten(0, (-1, 4))
                h, w = gt.shape[-2:]
                x0, y0, r, b = spec["relative_box"]
                sy = slice(round(y0 * h), round(b * h))
                sx = slice(round(x0 * w), round(r * w))
                sq = 0.0
                n = 0
                allerr = 0.0
                full = 0.0
                ns = 0
                frames = []
                for j in range(17):
                    res = (co[j : j + 1] @ atlas.float()).reshape_as(
                        v["pred"][j + 1 : j + 2]
                    )
                    pred = dc.decode(v["pred"][j + 1 : j + 2].cuda().float() + res)
                    t = gt[j + 1].float().cuda() / 255
                    e = (pred - t).square().mean(1)
                    m = t.mean(1).diff(dim=0).abs() >= 5 / 255
                    rm = m[:, sy, sx]
                    sq += e[1:, sy, sx][rm].double().sum().item()
                    n += rm.sum().item()
                    allerr += e[1:][m].double().sum().item()
                    ns += m.sum().item()
                    full += e.mean().item()
                    frames.append(rgba(pred)[:, sy, sx])

                def d(x):
                    return -10 * math.log10(x)

                out[f"{rank}/{label}/{i}"] = dict(
                    roi=d(sq / n),
                    scene_motion=d(allerr / ns),
                    full=d(full / 17),
                    parameters=atlas.numel() + weights.numel(),
                )
                if i == 0:
                    print(rank, label, out[f"{rank}/{label}/{i}"], flush=True)
                if label == "train":
                    np.savez_compressed(
                        a.out / f"{rank}-train{i}.npz", frames=np.concatenate(frames)
                    )
        (a.out / "scores.json").write_text(json.dumps(out))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
