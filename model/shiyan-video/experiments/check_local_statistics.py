"""Control for normalization vs crop boundaries on the identical readout and input."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from train_sharp_readout import Clip, Readout, frame
from score_sharp_packet import DisplayCodec, rgba


class SpatialStats(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.mode = "normal"
        self.base_h = 576
        self.side = 128
        self.stats = None

    def forward(self, x):
        if self.mode == "normal":
            return self.layer(x)
        z = x.float().unflatten(1, (self.layer.num_groups, -1))
        if self.mode == "capture":
            var, mean = torch.var_mean(z, dim=(2, 3, 4), unbiased=False, keepdim=True)
            self.stats = (mean, var)
            return self.layer(x)
        if self.mode == "global":
            mean, var = self.stats
        elif self.mode == "local":
            h, w = x.shape[-2:]
            side = max(1, round(h * self.side / self.base_h))
            wh, ww = min(side, h), min(side, w)
            yy = (torch.arange(h, device=x.device) - wh // 2).clamp(0, h - wh)
            xx = (torch.arange(w, device=x.device) - ww // 2).clamp(0, w - ww)
            moments = torch.cat((z.mean(2), z.square().mean(2)), dim=1)
            integral = torch.nn.functional.pad(
                moments.cumsum(2).cumsum(3), (1, 0, 1, 0)
            )
            strips = integral.index_select(2, yy + wh) - integral.index_select(2, yy)
            value = (strips.index_select(3, xx + ww) - strips.index_select(3, xx)) / (
                wh * ww
            )
            mean, squared = value.chunk(2, dim=1)
            mean = mean.unsqueeze(2)
            var = (squared.unsqueeze(2) - mean.square()).clamp_min(0)
        else:
            raise ValueError(self.mode)
        y = ((z - mean) * torch.rsqrt(var + self.layer.eps)).flatten(
            1, 2
        ) * self.layer.weight[None, :, None, None] + self.layer.bias[
            None, :, None, None
        ]
        return y.to(x.dtype)


def wrap(net):
    wrappers = []

    def visit(m):
        for k, layer in list(m.named_children()):
            if isinstance(layer, nn.GroupNorm):
                wrapped = SpatialStats(layer)
                setattr(m, k, wrapped)
                wrappers.append(wrapped)
            else:
                visit(layer)

    for name, child in net.named_children():
        if name != "global_context":
            visit(child)
    return wrappers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--side", type=int, default=128)
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(2)
    net = Readout().cuda().eval()
    net.load_state_dict(torch.load(a.weights, weights_only=True))
    layers = wrap(net)
    dc = DisplayCodec(a.root.resolve().parent / "cache/decoder.pt", "cuda")
    paths = sorted((a.extra or a.root).glob("train[0-9]*"))
    results = {}
    with torch.no_grad():
        for i, path in enumerate(paths):
            c = Clip(path)
            sy, sx = c.box()
            modes = (
                ["local"] if a.local_only else ["capture", "global", "normal", "local"]
            )
            errors = {k: np.zeros(5) for k in modes}
            samples = {k: [] for k in modes}
            for j in range(c.n):
                gt = c.target[j].float() / 255
                mask = (gt.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
                for mode in modes:
                    for layer in layers:
                        layer.mode = mode
                        layer.base_h = c.h
                        layer.side = a.side
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    rgb = frame(
                        net, c, j, a.side if mode in ("global", "normal") else 0
                    )
                    torch.cuda.synchronize()
                    sec = time.perf_counter() - t
                    z = dc.codec.encode_blocks(rgb[None])[0][0]
                    im = dc.decode(z)
                    err = (im - gt).square().mean(1)
                    errors[mode] += np.array(
                        [
                            err[1:, sy, sx][mask].double().sum().item(),
                            mask.sum().item(),
                            err.mean().item(),
                            sec,
                            1,
                        ]
                    )
                    samples[mode].append(rgba(im)[:, sy, sx])
            for k in modes:
                sq, n, full, sec, count = errors[k]
                scores = dict(
                    hand_motion=-10 * math.log10(sq / n),
                    full=-10 * math.log10(full / count),
                    ms=1000 * sec / count,
                )
                results[f"{i}/{k}"] = scores
                print(i, k, scores, flush=True)
                np.savez_compressed(
                    a.out / f"clip{i}-{k}.npz", frames=np.concatenate(samples[k])
                )
    (a.out / "scores.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
