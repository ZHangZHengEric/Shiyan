"""Native-resolution RGB and transport updates conditioned on the block's predicted first frame."""

import torch
from torch import nn


class FrameAnchorReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Sequential(nn.Conv2d(54, 24, 3, padding=1), nn.SiLU())
        self.anchor_color = nn.Conv2d(24, 3, 3, padding=1)
        self.frame = nn.Sequential(nn.Conv2d(79, 24, 3, padding=1), nn.SiLU())
        self.output = nn.Conv2d(24, 10, 3, padding=1)
        for layer in (self.anchor_color, self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        # Same shared features, history, and four coarse predictions as NativeHead.out.
        shared, history, relative = inputs.split((48, 12, 12), dim=1)
        batch, _, h, w = shared.shape
        last = history[:, -3:]
        relative = relative.reshape(batch, 4, 3, h, w)
        anchor = self.anchor(torch.cat((shared, last, relative[:, 0]), 1))
        change = relative - relative[:, :1]
        phase = torch.arange(4, device=inputs.device, dtype=inputs.dtype) / 3
        common = torch.cat((shared, anchor), 1)[:, None].expand(-1, 4, -1, -1, -1)
        frame = torch.cat(
            (
                common,
                relative,
                change,
                phase[None, :, None, None, None].expand(batch, 4, 1, h, w),
            ),
            dim=2,
        )
        updates = self.output(self.frame(frame.flatten(0, 1))).reshape(
            batch, 4, 10, h, w
        )
        # Output is added to each frame's own coarse prediction by the caller. The
        # gate can replace its inherited change using a learned pixelwise correction.
        rgb = (
            self.anchor_color(anchor)[:, None]
            + updates[:, :, :3]
            - updates[:, :1, :3]
            - updates[:, :, 3:4].tanh() * change / 5
        )
        return torch.cat((rgb, updates[:, :, 4:]), dim=2).flatten(1, 2)
