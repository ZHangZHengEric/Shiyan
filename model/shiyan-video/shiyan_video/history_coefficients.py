"""A reconstruction reference using 2048 continuous amplitudes and causal support."""

import math

import torch
from torch import Tensor


def _haar_axis(x: Tensor, axis: int, inverse: bool) -> Tensor:
    data = x.transpose(-1, axis).clone()
    sizes = []
    n = data.shape[-1]
    while n >= 2 and n % 2 == 0:
        sizes.append(n)
        n //= 2
    for size in reversed(sizes) if inverse else sizes:
        source = data[..., :size].clone()
        if inverse:
            a, b = source.chunk(2, dim=-1)
            data[..., :size:2] = (a + b) * math.sqrt(0.5)
            data[..., 1:size:2] = (a - b) * math.sqrt(0.5)
        else:
            a, b = source[..., ::2], source[..., 1::2]
            data[..., :size] = torch.cat((a + b, a - b), dim=-1) * math.sqrt(0.5)
    return data.transpose(-1, axis)


def _transform(grid: Tensor, inverse=False) -> Tensor:
    frames = grid.float().unflatten(-1, (4, 256))
    for axis in (2, 1, 3) if inverse else (3, 1, 2):
        frames = _haar_axis(frames, axis, inverse)
    return frames.flatten(-2)


def _anchor(previous: Tensor) -> Tensor:
    return previous[..., -256:].repeat(1, 1, 1, 4)


def _history_support(previous: Tensor, older: Tensor, limit: int = 2048) -> Tensor:
    activity = _transform(previous - _anchor(older)).flatten(1).abs()
    count = min(limit, activity.shape[1])
    if count == activity.shape[1]:
        return torch.arange(count, device=previous.device).expand(len(previous), -1)
    # Each row keeps the largest magnitudes. Resolve cutoff ties by spatial index
    # and transmit values in index order so that equal scores cause no ambiguity.
    threshold = activity.topk(count, sorted=False).values.amin(dim=1, keepdim=True)
    above = activity > threshold
    tied = activity == threshold
    required = count - above.sum(dim=1, keepdim=True)
    selected = above | (tied & (tied.cumsum(dim=1, dtype=torch.int32) <= required))
    return selected.nonzero(as_tuple=True)[1].reshape(len(previous), count)


def encode(current: Tensor, previous: Tensor, older: Tensor) -> Tensor:
    """Encode a block. The decoder independently derives locations from past grids."""
    support = _history_support(previous, older)
    residual = _transform(current - _anchor(previous)).flatten(1)
    return torch.nn.functional.pad(
        residual.gather(1, support), (0, 2048 - support.shape[1])
    )


def decode(token: Tensor, previous: Tensor, older: Tensor) -> Tensor:
    """Decode using just the token and the same two prior grids available at encode."""
    return ObservedGrid(token, previous, older).proxy


class ObservedGrid:
    """Fixed per-block measurements, reusable through the whole flow trajectory."""

    def __init__(self, token: Tensor, previous: Tensor, older: Tensor):
        if token.shape != (len(previous), 2048):
            raise ValueError("expected one 2048-component token per block")
        self.support = _history_support(previous, older)
        residual = previous.new_zeros(previous.shape, dtype=torch.float32).flatten(1)
        residual.scatter_(1, self.support, token[:, : self.support.shape[1]].float())
        self.proxy = _anchor(previous) + _transform(
            residual.reshape_as(previous), inverse=True
        )

    def velocity(self, proposed: Tensor, initial_noise: Tensor, gain: Tensor) -> Tensor:
        base = self.proxy - initial_noise
        # The measured coefficients travel linearly from noise to observed values.
        # The learned velocity supplies only changes on unmeasured coefficients.
        coeff = _transform((proposed - base) * gain).flatten(1)
        missing = coeff.scatter(1, self.support, 0.0)
        return base + _transform(missing.reshape_as(base), inverse=True)
