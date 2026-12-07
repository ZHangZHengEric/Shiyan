"""Transfer a local sRGB residual between disjoint reconstructed surface samples."""

import torch


@torch.no_grad()
def crossfit_spatial_color_target(points, base_rgb, truth_rgb, supported):
    target = base_rgb.clone()
    valid = torch.zeros_like(supported, dtype=torch.bool)
    batch = torch.arange(len(points), device=points.device)[:, None, None]
    for side in (0, 1):
        query = slice(side, None, 2)
        support = slice(1 - side, None, 2)
        anchors = points[:, support]
        if not anchors.shape[1]:
            continue
        distances = torch.cdist(points[:, query].float(), anchors.float())
        distances.masked_fill_(~supported[:, None, support].bool(), torch.inf)
        distance, index = distances.topk(min(8, anchors.shape[1]), largest=False)
        anchor_rgb = base_rgb[:, support][batch, index]
        residual = (truth_rgb[:, support] - base_rgb[:, support])[batch, index]
        color_delta = anchor_rgb - base_rgb[:, query, None]
        exponent = (distance / 0.025).square() + color_delta.square().mean(-1) / 0.16**2
        weight = torch.exp(-0.5 * exponent).masked_fill(distance > 0.075, 0)
        total = weight.sum(-1)
        correction = (residual * weight[..., None]).sum(-2) / total.clamp_min(1e-8)[
            ..., None
        ]
        target[:, query] = (base_rgb[:, query] + correction).clamp(0, 1)
        valid[:, query] = supported[:, query].bool() & (total > 1e-8)
    return target, valid


def spatial_color_loss(predicted, target, valid):
    error = (predicted - target).abs().mean(dim=-1)
    return (error * valid).sum() / valid.sum().clamp_min(1)
