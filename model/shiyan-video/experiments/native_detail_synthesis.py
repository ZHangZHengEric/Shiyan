"""A conditional native texture generator with shared block noise and a training-only video discriminator."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.3 * self.conv(x)


class ChannelNormalizedSiLU(nn.Module):
    """Center and scale channels at each pixel without depending on crop size."""

    def forward(self, x):
        channels_last = x.permute(0, 2, 3, 1)
        normalized = F.layer_norm(channels_last.float(), (x.shape[1],))
        return F.silu(normalized).permute(0, 3, 1, 2).to(x.dtype)


class NativeDetailHead(nn.Module):
    def __init__(self, packet_read="raw", normalize_output=False):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(9 * 16, 80, 1), Residual(80))
        self.middle = nn.Sequential(nn.Conv2d(80, 112, 3, 2, 1), Residual(112))
        self.coarse = nn.Sequential(nn.Conv2d(112, 144, 3, 2, 1), Residual(144))
        self.prompt = nn.Sequential(
            nn.LayerNorm(2048), nn.Linear(2048, 256), nn.SiLU(), nn.Linear(256, 144)
        )
        self.style = nn.Linear(32, 144, bias=False)
        self.frame = nn.Embedding(4, 144)
        self.context = nn.Sequential(
            nn.Conv2d(8, 72, 3, 2, 1), nn.SiLU(), nn.Conv2d(72, 288, 3, padding=1)
        )
        self.query = nn.Linear(146, 144)
        self.fuse = nn.Sequential(nn.Conv2d(144, 144, 1), Residual(144))
        self.mid_up = nn.Sequential(nn.Conv2d(256, 112, 3, padding=1), Residual(112))
        self.fine_up = nn.Sequential(
            nn.Conv2d(192, 80, 3, padding=1), Residual(80), nn.Conv2d(80, 20, 1)
        )
        self.native = nn.Sequential(
            nn.Conv2d(29, 24, 3, padding=1),
            ChannelNormalizedSiLU() if normalize_output else nn.SiLU(),
            nn.Conv2d(24, 3, 3, padding=1),
        )
        nn.init.zeros_(self.native[-1].weight)
        nn.init.zeros_(self.native[-1].bias)
        self.packet_read = packet_read
        if packet_read != "raw":
            self.register_buffer("packet_mean", torch.zeros(2048))
            self.register_buffer("packet_std", torch.ones(2048))
        if packet_read == "spatial":
            self.packet_map = nn.Sequential(
                nn.Conv2d(8, 64, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1),
            )
            self.packet_to_frames = nn.Conv2d(68, 4 * 80, 1)

    def sampled_condition(self, packet, standard, origin, h, w):
        box = packet[:, :4].float() * 8
        query = (
            self.coords(h * 4, w * 4, packet.device) * 4 + origin[:, :, None, None] * 16
        )
        uv = (query - box[:, :2, None, None]) / (box[:, 2:] - box[:, :2]).clamp_min(1)[
            :, :, None, None
        ]
        field = self.packet_map(standard[:, 8:].reshape(-1, 8, 15, 17))
        local = F.grid_sample(
            field.float(),
            (uv * 2 - 1).permute(0, 2, 3, 1),
            align_corners=False,
            padding_mode="border",
        )
        phase = (uv * uv.new_tensor([17, 15])[None, :, None, None]).remainder(1) - 0.5
        spatial = self.packet_to_frames(torch.cat((local, uv.clamp(-1, 2), phase), 1))
        inside = ((uv >= 0) & (uv <= 1)).all(1, keepdim=True)
        return (spatial * inside).reshape(-1, 80, 4 * h, 4 * w)

    @staticmethod
    def scene_tokens(z, history, basis):
        # Mean native RGB per cell, computed solely from the causal reference and transmitted hint.
        b, h, w, _ = z.shape
        means = basis.float().mean((2, 3)).T.contiguous()
        now = F.linear(z.float().reshape(b, h, w, 4, 256), means).permute(0, 3, 4, 1, 2)
        past = (
            F.linear(history.float(), means).permute(0, 3, 1, 2)[:, None].expand_as(now)
        )
        return F.avg_pool2d(torch.cat((now, past), 2).flatten(0, 1), 2).reshape(
            b, 4, 6, h // 2, w // 2
        )

    @staticmethod
    def coords(h, w, device):
        y, x = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        return torch.stack((x, y), 0).float()[None] + 0.5

    def forward(self, z, history, basis, packet, scene, origin, noise):
        b, h, w, _ = z.shape
        grid = (
            z.unflatten(-1, (4, 256)).permute(0, 3, 4, 1, 2).reshape(b * 4, 256, h, w)
        )
        hint = F.conv_transpose2d(grid, basis, stride=16).float()
        past = F.conv_transpose2d(history.permute(0, 3, 1, 2), basis, stride=16).float()
        past = past[:, None].expand(-1, 4, -1, -1, -1).reshape_as(hint)
        source = torch.cat((hint, past, hint - past), 1)
        standard = (
            (packet - self.packet_mean) / self.packet_std
            if self.packet_read != "raw"
            else packet
        )
        fine = self.fine(F.pixel_unshuffle(source, 4))
        if self.packet_read == "spatial":
            fine = fine + self.sampled_condition(packet, standard, origin, h, w)
        mid = self.middle(fine)
        low = self.coarse(mid)
        prompt = self.prompt(standard) + self.style(noise)
        phase = self.frame.weight[None].expand(b, -1, -1) + prompt[:, None]
        low = low + phase.reshape(b * 4, -1, 1, 1)
        gh, gw = scene.shape[-2:]
        xy = (
            self.coords(gh, gw, z.device)
            / z.new_tensor([gw, gh])[None, :, None, None]
            * 2
            - 1
        )
        glob = self.context(
            torch.cat((scene.flatten(0, 1), xy.expand(b * 4, -1, -1, -1)), 1)
        )
        k, v = glob.flatten(2).transpose(1, 2).chunk(2, -1)
        local = (self.coords(h, w, z.device) + origin[:, :, None, None]) / z.new_tensor(
            [gw * 2, gh * 2]
        )[None, :, None, None] * 2 - 1
        local = local[:, None].expand(-1, 4, -1, -1, -1).flatten(0, 1)
        q = self.query(torch.cat((low, local), 1).flatten(2).transpose(1, 2))

        def heads(x):
            return x.reshape(b * 4, -1, 4, 36).transpose(1, 2)

        context = (
            F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
            .transpose(1, 2)
            .reshape(b * 4, h * w, 144)
        )
        low = low + self.fuse(context.transpose(1, 2).reshape_as(low))
        up = self.mid_up(
            torch.cat(
                (
                    mid,
                    F.interpolate(
                        low, size=mid.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )
        up = self.fine_up(
            torch.cat(
                (
                    fine,
                    F.interpolate(
                        up, size=fine.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )
        delta = (
            0.45
            * self.native(
                torch.cat(
                    (
                        source,
                        F.interpolate(
                            up,
                            size=hint.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                    ),
                    1,
                )
            )
            .float()
            .tanh()
        )
        return (
            z
            + F.conv2d(delta, basis, stride=16)
            .reshape(b, 4 * 256, h, w)
            .permute(0, 2, 3, 1)
            .float()
        )


class VideoPatchCritic(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(12, 32), (32, 64), (64, 96), (96, 128)]:
            layers.extend([spectral_norm(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)])
        self.layers = nn.Sequential(
            *layers, spectral_norm(nn.Conv2d(128, 1, 3, padding=1))
        )

    def forward(self, video):
        # A real/fake decision depends on absolute appearance and all three signed temporal differences.
        x = torch.cat(((video[:, :1] - 0.5) * 2, video.diff(dim=1) * 4), 1).flatten(
            1, 2
        )
        return self.layers(x).float()
