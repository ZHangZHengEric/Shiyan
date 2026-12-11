"""Choose between moving a visible surface and drawing newly exposed content."""

import torch
from torch.nn import functional as F


def render_surface(out, earlier, coarse, hard):
    _, times, _, height, width = coarse.shape
    synth = coarse + out[:, :, :3]
    flow = 32 * out[:, :, 3:5].tanh().permute(0, 1, 3, 4, 2)
    y, x = torch.meshgrid(
        torch.arange(height, device=out.device),
        torch.arange(width, device=out.device),
        indexing="ij",
    )
    pos = (torch.stack((x, y), -1) + flow + 0.5) * flow.new_tensor(
        (2 / width, 2 / height)
    ) - 1
    previous = earlier[:, -1:].expand(-1, times, -1, -1, -1)
    copy = (
        F.grid_sample(
            previous.flatten(0, 1).float(),
            pos.flatten(0, 1),
            padding_mode="border",
            align_corners=False,
        ).reshape_as(coarse)
        + 0.05 * out[:, :, 6:9].tanh()
    )
    logits = out[:, :, 5:6] + 0.5
    probability = logits.sigmoid()
    gate = probability
    if hard:
        gate = (probability >= 0.5).to(out.dtype) + (probability - probability.detach())
    return torch.lerp(synth, copy, gate) - coarse, (logits, copy, synth)


def surface_training_loss(candidates, truth, center):
    logits, copy, synth = candidates
    copy_error = (copy - truth).abs().mean(dim=2, keepdim=True)
    synth_error = (synth - truth).abs().mean(dim=2, keepdim=True)
    with torch.no_grad():
        local_advantage = F.avg_pool2d(
            (synth_error - copy_error).flatten(0, 1), 7, stride=1, padding=3
        ).reshape_as(logits)
        teacher = (local_advantage / 0.01).sigmoid()[center]
    choice_loss = F.binary_cross_entropy_with_logits(logits[center], teacher)
    branch_loss = torch.lerp(synth_error[center], copy_error[center], teacher).mean()
    return 0.01 * choice_loss + 0.15 * branch_loss
