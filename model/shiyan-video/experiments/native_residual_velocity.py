"""Conditional four-frame velocity field for texture innovations under a frozen 2048-value packet."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from native_detail_synthesis import Residual


class ResidualVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(256))
        self.history = nn.Sequential(
            nn.Conv2d(512, 128, 1),
            nn.SiLU(),
            nn.Conv2d(128, 48 * 16, 1),
            nn.PixelShuffle(4),
        )
        self.noisy = nn.Sequential(nn.Conv2d(256, 48 * 16, 1), nn.PixelShuffle(4))
        self.packet = nn.Sequential(
            nn.LayerNorm(2048), nn.Linear(2048, 192), nn.SiLU(), nn.Linear(192, 96)
        )
        self.scene = nn.Sequential(
            nn.Conv2d(8, 48, 3, 2, 1), nn.SiLU(), nn.Conv2d(48, 96, 1)
        )
        self.query = nn.Linear(258, 48)
        self.phase = nn.Embedding(4, 48)
        self.time = nn.Sequential(nn.Linear(32, 96), nn.SiLU(), nn.Linear(96, 96))
        self.local = nn.Sequential(Residual(48), Residual(48))
        self.down = nn.Sequential(
            nn.Conv2d(48, 96, 3, 2, 1), nn.SiLU(), Residual(96), Residual(96)
        )
        self.across = nn.Conv3d(96, 96, (3, 1, 1), padding=(1, 0, 0))
        self.merge = nn.Sequential(
            nn.Conv2d(144, 64, 3, padding=1), nn.SiLU(), Residual(64)
        )
        self.out = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.PixelUnshuffle(4),
            nn.Conv2d(512, 256, 1),
        )
        self.skip = nn.Linear(96, 256)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    @staticmethod
    def planes(z):
        b, h, w, _ = z.shape
        return (
            z.unflatten(-1, (4, 256)).permute(0, 3, 4, 1, 2).reshape(b * 4, 256, h, w)
        )

    @staticmethod
    def coords(h, w, device):
        y, x = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        return torch.stack((x, y), 0)[None].float() + 0.5

    @staticmethod
    def activity(now, ref):
        return ((now - ref).float().square().mean(1, keepdim=True).sqrt() / 0.15).clamp(
            0.15, 3.0
        )

    def condition(self, z, history, packet, scene, origin):
        b, h, w, _ = z.shape
        now = self.planes(z)
        ref = (
            history.permute(0, 3, 1, 2)[:, None]
            .expand(-1, 4, -1, -1, -1)
            .reshape_as(now)
        )
        local = self.history(torch.cat((now, ref), 1))
        gh, gw = scene.shape[-2:]
        xy = (
            self.coords(gh, gw, z.device)
            / z.new_tensor([gw, gh])[None, :, None, None]
            * 2
            - 1
        )
        keys = (
            self.scene(
                torch.cat((scene.flatten(0, 1), xy.expand(b * 4, -1, -1, -1)), 1)
            )
            .flatten(2)
            .transpose(1, 2)
        )
        k, v = keys.chunk(2, -1)
        uv = (self.coords(h, w, z.device) + origin[:, :, None, None]) / z.new_tensor(
            [2 * gw, 2 * gh]
        )[None, :, None, None] * 2 - 1
        uv = uv[:, None].expand(-1, 4, -1, -1, -1).flatten(0, 1)
        q = self.query(torch.cat((now - ref, uv), 1).flatten(2).transpose(1, 2))
        g = (
            F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
            .transpose(1, 2)
            .reshape(b * 4, 48, h, w)
        )
        local = local + F.interpolate(
            g, scale_factor=4, mode="bilinear", align_corners=False
        )
        return dict(
            local=local,
            phase=self.packet(packet),
            gate=self.activity(now, ref),
            shape=(b, h, w),
        )

    def field(self, state, t, cond):
        b, h, w = cond["shape"]
        freq = 2 ** torch.linspace(0, 6, 16, device=t.device)
        angle = t[:, None].float() * freq * math.pi
        time = self.time(torch.cat((angle.sin(), angle.cos()), 1))
        amp, bias = (time + cond["phase"]).chunk(2, -1)
        local = self.noisy(state) + cond["local"]
        local = local * (
            1 + 0.3 * amp.tanh().repeat_interleave(4, 0)[:, :, None, None]
        ) + (bias[:, None] + self.phase.weight[None]).reshape(b * 4, 48, 1, 1)
        fine = self.local(local)
        mid = self.down(fine)
        across = self.across(mid.reshape(b, 4, 96, 2 * h, 2 * w).transpose(1, 2))
        mid = mid + 0.3 * across.transpose(1, 2).reshape_as(mid)
        out = self.out(
            self.merge(
                torch.cat(
                    (
                        fine,
                        F.interpolate(
                            mid,
                            size=fine.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                    ),
                    1,
                )
            )
        )
        return (
            out.float()
            + self.skip(time).repeat_interleave(4, 0)[:, :, None, None].float() * state
        )

    def sample(self, z, cond, seed, steps, temperature=1.0):
        b, h, w = cond["shape"]
        rng = torch.Generator(device=z.device).manual_seed(seed)
        x = self.noise(b, h, w, z.device, rng) * temperature
        for s in range(steps, 0, -1):
            t = s / steps
            u = (s - 1) / steps
            v = self.field(x, z.new_full((b,), t), cond)
            # Exact rotation from a velocity parameterization to the next DDIM state.
            angle = (t - u) * math.pi / 2
            x = x * math.cos(angle) - v * math.sin(angle)
        delta = x * cond["gate"] * self.scale[None, :, None, None]
        return z + delta.reshape(b, 4 * 256, h, w).permute(0, 2, 3, 1)

    @staticmethod
    def noise(b, h, w, device, rng):
        shared = torch.randn(b, 1, 256, h, w, device=device, generator=rng)
        independent = torch.randn(b, 4, 256, h, w, device=device, generator=rng)
        return (math.sqrt(0.5) * shared + math.sqrt(0.5) * independent).flatten(0, 1)
