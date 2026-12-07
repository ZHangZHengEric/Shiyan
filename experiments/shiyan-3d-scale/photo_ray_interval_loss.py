"""Supervise what a pixel ray reveals about an object's depth and solid thickness."""

from torch.nn import functional as F

from shiyan.three_d.train import balanced_side_mean


def photo_ray_interval_loss(prediction, target):
    if (
        prediction.shape != target.shape
        or prediction.ndim != 4
        or prediction.shape[1] != 4
    ):
        raise ValueError("paired ray interval prediction and target must be Nx4xHxW")
    predicted_near, predicted_span, predicted_fill, predicted_hit = prediction.unbind(1)
    near, far, thickness, valid = target.unbind(1)
    hit = valid > 0.5
    visibility_loss = F.binary_cross_entropy_with_logits(
        predicted_hit, hit.to(prediction.dtype), reduction="none"
    ).flatten(1)
    visibility = balanced_side_mean(
        visibility_loss, hit.flatten(1), ~hit.flatten(1)
    ).mean()
    span = (far - near).clamp_min(0)
    fill = (thickness / span.clamp_min(1e-4)).clamp(0, 1)
    front_loss = F.smooth_l1_loss(predicted_near, near, beta=0.10, reduction="none")
    span_loss = F.smooth_l1_loss(
        F.softplus(predicted_span).log1p(), span.log1p(), beta=0.05, reduction="none"
    )
    fill_loss = F.binary_cross_entropy_with_logits(
        predicted_fill, fill, reduction="none"
    )
    hit_count = hit.sum(dim=(1, 2)).clamp_min(1)
    geometry = ((front_loss + 0.6 * span_loss + 0.15 * fill_loss) * hit).sum(dim=(1, 2))
    return (geometry / hit_count).mean() + 0.35 * visibility
