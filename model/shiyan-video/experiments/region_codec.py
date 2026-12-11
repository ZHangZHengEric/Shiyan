"""A current-block visual encoder with a single fixed-width BF16 condition and causal history."""

import torch
from torch import nn
from torch.nn import functional as F

SHAPE = (240, 272)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.35 * self.net(x)


class Encoder(nn.Module):
    def __init__(self, w, aligned=False):
        super().__init__()
        self.aligned = aligned
        layers = [nn.Conv2d(24, w, 5, 2, 2), Residual(w)]
        for before, after in [(w, w * 2), (w * 2, w * 3), (w * 3, w * 4)]:
            layers.extend([nn.Conv2d(before, after, 3, 2, 1), Residual(after)])
        self.encode = nn.Sequential(
            *layers, Residual(w * 4), nn.Conv2d(w * 4, 8, 3, padding=1)
        )
        nn.init.zeros_(self.encode[-1].weight)
        nn.init.zeros_(self.encode[-1].bias)

    def forward(self, prev, cur):
        diff = cur - (prev if self.aligned else prev[:, -3:].repeat(1, 4, 1, 1))
        rgb = diff.unflatten(1, (4, 3))
        lum = rgb.mean(2)
        color = (rgb[:, :, 0] - rgb[:, :, 1]).mean(1, keepdim=True)
        blue = (rgb[:, :, 2] - rgb[:, :, 1]).mean(1, keepdim=True)
        prior = torch.cat((lum, color, blue, torch.zeros_like(lum[:, :2])), 1)
        prior = F.avg_pool2d(prior, 16)
        return prior + self.encode(torch.cat([prev - 0.5, diff], 1))


class RegionCodec(nn.Module):
    def __init__(self, w=32, aligned=False):
        super().__init__()
        self.aligned = aligned
        self.encoder = Encoder(w, aligned)
        self.hist0 = nn.Sequential(nn.Conv2d(12, w, 5, 2, 2), Residual(w))
        self.hist1 = nn.Sequential(nn.Conv2d(w, w * 2, 3, 2, 1), Residual(w * 2))
        self.hist2 = nn.Sequential(nn.Conv2d(w * 2, w * 3, 3, 2, 1), Residual(w * 3))
        self.hist3 = nn.Sequential(nn.Conv2d(w * 3, w * 4, 3, 2, 1), Residual(w * 4))
        self.code = nn.Sequential(nn.Conv2d(8, w * 4, 3, padding=1), Residual(w * 4))
        self.mix = nn.Sequential(
            nn.Conv2d(w * 8, w * 4, 1), Residual(w * 4), Residual(w * 4)
        )
        self.up2 = nn.Sequential(nn.Conv2d(w * 7, w * 3, 3, padding=1), Residual(w * 3))
        self.up1 = nn.Sequential(nn.Conv2d(w * 5, w * 2, 3, padding=1), Residual(w * 2))
        self.up0 = nn.Sequential(nn.Conv2d(w * 3, w, 3, padding=1), Residual(w))
        self.final = nn.Sequential(
            nn.Conv2d(w + 12 + 8, w, 3, padding=1),
            Residual(w),
            nn.Conv2d(w, 12, 3, padding=1),
        )
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)

    def decode(self, prev, latent):
        if latent.shape[1:] != (8, 15, 17):
            raise ValueError("expected 2040 continuous visual features")

        def up(x, skip):
            return torch.cat(
                (
                    F.interpolate(
                        x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    skip,
                ),
                1,
            )

        a = self.hist0(prev - 0.5)
        b = self.hist1(a)
        c = self.hist2(b)
        d = self.hist3(c)
        f = self.mix(torch.cat((d, self.code(latent)), 1))
        f = self.up0(up(self.up1(up(self.up2(up(f, c)), b)), a))
        fast = F.interpolate(
            latent.float(), size=SHAPE, mode="bilinear", align_corners=False
        )
        lum = fast[:, :4, None]
        rg = fast[:, 4:5, None]
        bg = fast[:, 5:6, None]
        g = lum - (rg + bg) / 3
        low = torch.cat((g + rg, g, g + bg), 2).flatten(1, 2)
        return (
            (prev if self.aligned else prev[:, -3:].repeat(1, 4, 1, 1))
            + low
            + self.final(torch.cat((up(f, prev - 0.5), fast), 1)).float()
        )

    def forward(self, prev, cur):
        code = self.encoder(prev, cur).bfloat16()
        return self.decode(prev, code.float()), code
