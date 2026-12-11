"""Generate native grid innovations using correspondence between a decoded hint and causal texture."""

import torch
from torch import nn
from torch.nn import functional as F


class NativeTextureHead(nn.Module):
    def __init__(self, matching=True):
        super().__init__()
        self.matching = matching
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 12, 3, padding=1)
        )
        self.flow = nn.Sequential(
            nn.Conv2d(12 * 2 + 3 * 3 + 2, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 18, 3, padding=1),
        )
        self.synthesis = nn.Sequential(
            nn.Conv2d(3 * 3 + 16, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 4, 3, padding=1),
        )
        nn.init.zeros_(self.flow[-1].weight[:2])
        nn.init.zeros_(self.flow[-1].bias[:2])
        nn.init.zeros_(self.synthesis[-1].weight)
        nn.init.zeros_(self.synthesis[-1].bias)
        yy, xx = torch.meshgrid(torch.arange(-4, 5), torch.arange(-4, 5), indexing="ij")
        self.register_buffer(
            "offsets", torch.stack((xx, yy), 0).flatten(1).float() * 8, persistent=False
        )

    def displacement(self, a, b):
        n, c, h, w = a.shape
        # Compare features from the available hint to candidate locations in the real previous frame.
        window = F.unfold(F.pad(b, (4, 4, 4, 4), mode="replicate"), 9).reshape(
            n, c, 81, h, w
        )
        distance = (window.float() - a.float()[:, :, None]).square().mean(1)
        distance = F.avg_pool2d(distance, 3, 1, 1, count_include_pad=False)
        penalty = self.offsets.square().sum(0).reshape(1, -1, 1, 1) * 0.00004
        probs = torch.softmax(-distance * 100 - penalty, 1)
        return torch.einsum("nkhw,ck->nchw", probs, self.offsets)

    @staticmethod
    def warp(x, offset):
        h, w = x.shape[-2:]
        y, xx = torch.meshgrid(
            torch.arange(h, device=x.device),
            torch.arange(w, device=x.device),
            indexing="ij",
        )
        xy = torch.stack((xx, y), 0)[None] + offset.float() + 0.5
        uv = xy * xy.new_tensor([2 / w, 2 / h])[None, :, None, None] - 1
        return F.grid_sample(
            x.float(),
            uv.permute(0, 2, 3, 1),
            align_corners=False,
            padding_mode="border",
        )

    def forward(self, coarse, history, basis):
        # Inputs are B,H,W,4*256 and B,H,W,256. The output is in the original codec coordinates.
        n, h, w, _ = coarse.shape
        ref = (
            F.conv_transpose2d(history.permute(0, 3, 1, 2), basis, stride=16).float()
            + 0.5
        )
        hint = (
            F.conv_transpose2d(
                coarse.reshape(n, h, w, 4, 256)
                .permute(0, 3, 4, 1, 2)
                .reshape(n * 4, 256, h, w),
                basis,
                stride=16,
            ).float()
            + 0.5
        )
        ref = ref[:, None].expand(-1, 4, -1, -1, -1).reshape_as(hint)
        a = F.avg_pool2d(hint, 8)
        b = F.avg_pool2d(ref, 8)
        fa, fb = self.features(a), self.features(b)
        if self.matching:
            coarse_flow = self.displacement(
                torch.cat((a * 5, fa), 1), torch.cat((b * 5, fb), 1)
            )
        else:
            coarse_flow = fa.new_zeros(len(a), 2, *a.shape[-2:])
        inp = torch.cat((a, b, a - b, fa, fb, coarse_flow / 32), 1)
        features = self.flow(
            F.interpolate(inp, scale_factor=2, mode="bilinear", align_corners=False)
        )
        size = hint.shape[-2:]
        flow = (
            F.interpolate(coarse_flow, size, mode="bilinear", align_corners=False)
            + 48
            * F.interpolate(
                features[:, :2].float(), size, mode="bilinear", align_corners=False
            ).tanh()
        )
        warped = self.warp(ref, flow.clamp(-48, 48))
        hidden = F.interpolate(
            features[:, 2:], size, mode="bilinear", align_corners=False
        )
        residual = self.synthesis(
            torch.cat((hint, warped, warped - hint, hidden), 1)
        ).float()
        change = (
            residual[:, 3:].tanh() * (warped - hint) + 0.25 * residual[:, :3].tanh()
        )
        native = (
            F.conv2d(change, basis, stride=16)
            .reshape(n, 4 * 256, h, w)
            .permute(0, 2, 3, 1)
        )
        return coarse + native.float()
