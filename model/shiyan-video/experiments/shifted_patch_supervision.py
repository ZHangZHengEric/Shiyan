"""Train against sharp moving edges after allowing a small shared spatial shift for four frames."""

import torch
from torch.nn import functional as F


def derivatives(video):
    y = (
        video * video.new_tensor([0.299, 0.587, 0.114])[None, None, :, None, None]
    ).sum(2)
    return torch.stack(
        (
            F.pad(y[:, :, :, 1:] - y[:, :, :, :-1], (0, 1)),
            F.pad(y[:, :, 1:] - y[:, :, :-1], (0, 0, 0, 1)),
        ),
        2,
    )


def edge_loss(pred, target, radius, margin=48, tile=12):
    b, frames, _, h, w = pred.shape
    n = h - 2 * margin
    m = w - 2 * margin
    if n % tile or m % tile:
        raise ValueError("central supervision window must contain complete tiles")
    rg = target[:, :, :, margin : h - margin, margin : w - margin]
    grad = derivatives(pred)
    true_grad = derivatives(target)[:, :, :, margin : h - margin, margin : w - margin]
    amp = true_grad.square().sum(2).sqrt()
    motion = rg.mean(2).diff(dim=1).abs() >= 5 / 255
    motion = torch.cat((motion[:, :1], motion), 1)
    edge = motion & (amp >= 0.045)
    with torch.no_grad():
        # One offset describes all four frames of a tile. Selection is used only to form the training label.
        offsets = [
            (dy, dx)
            for dy in range(-radius, radius + 1, 2)
            for dx in range(-radius, radius + 1, 2)
        ]
        best = rg.new_full((b, n // tile, m // tile), float("inf"))
        indices = torch.zeros_like(best, dtype=torch.long)
        for i, (dy, dx) in enumerate(offsets):
            yp = margin + dy
            xp = margin + dx
            q = pred.detach()[:, :, :, yp : yp + n, xp : xp + m]
            g = grad.detach()[:, :, :, yp : yp + n, xp : xp + m]
            mis = (q - rg).abs().mean(2) + 0.45 * (g - true_grad).abs().mean(2)
            cost = F.avg_pool2d((mis * (1 + 2 * motion)).mean(1, keepdim=True), tile)[
                :, 0
            ] + 0.00007 * (dx * dx + dy * dy)
            improve = cost < best
            indices = torch.where(improve, i, indices)
            best = torch.minimum(best, cost)
        choice = indices.repeat_interleave(tile, 1).repeat_interleave(tile, 2)
        dy, dx = torch.tensor(offsets, device=pred.device)[choice].unbind(-1)
        yy, xx = torch.meshgrid(
            torch.arange(n, device=pred.device),
            torch.arange(m, device=pred.device),
            indexing="ij",
        )
        address = ((yy + margin + dy) * w + (xx + margin + dx)).flatten(1)

    def read(v):
        return torch.gather(
            v.flatten(-2),
            -1,
            address[:, None, None, :].expand(-1, frames, v.shape[2], -1),
        ).reshape(b, frames, v.shape[2], n, m)

    aligned = (read(pred) - rg).square().mean(2)
    signed = (read(grad) - true_grad).square().sum(2)
    moved = (aligned * motion).sum() / motion.sum().clamp_min(1)
    edges = (signed * edge).sum() / edge.sum().clamp_min(1)
    return moved, edges
