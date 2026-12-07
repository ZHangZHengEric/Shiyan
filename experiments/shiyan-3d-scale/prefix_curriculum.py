"""Sample difficult input counts from recent train-only occupancy scores."""

from hashlib import sha256
import json
from math import ceil

import torch
from torch.utils.data import BatchSampler


def load_training_replay(path, manifest_path, records, epochs):
    schedule = json.loads(path.read_text())
    if schedule["manifest_sha256"] != sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError("training replay schedule does not match the manifest")
    order = {row["digest"]: i for i, (row, _) in enumerate(records)}
    samples = schedule["epochs"]
    if (
        len(samples) != epochs
        or not samples
        or not samples[0]
        or any(
            len(epoch) != len(samples[0])
            or len(epoch) != len(set(epoch))
            or not set(epoch) <= order.keys()
            for epoch in samples
        )
    ):
        raise ValueError("training replay needs equally sized, train-only epoch lists")
    return [[order[digest] for digest in epoch] for epoch in samples]


def interleaved_training_batches(asset_count, replay, batch_size, epoch):
    visits = [*range(asset_count), *replay]
    generator = torch.Generator().manual_seed(76541 + epoch)
    order = torch.randperm(len(visits), generator=generator).tolist()
    return list(BatchSampler([visits[index] for index in order], batch_size, False))


class PrefixCurriculum:
    def __init__(
        self, assets, device, short_share=0.0, temperature=0.13, short_counts=(1, 2)
    ):
        self.scores = torch.full((assets, 7), -1.0, device=device)
        self.full_scores = torch.full((assets,), -1.0, device=device)
        self.thresholds = torch.tensor([0.7] + [0.9] * 6, device=device)
        self.exposures = torch.zeros(7, dtype=torch.int64, device=device)
        self.short_share = short_share
        self.short_counts = torch.as_tensor(
            short_counts, dtype=torch.long, device=device
        )
        self.temperature = temperature
        self.short_generator = torch.Generator(device=device).manual_seed(73011)

    def choose(self, indices, epoch):
        if epoch < self.scores.shape[1]:
            return (indices + epoch) % self.scores.shape[1] + 1
        seen = self.scores[indices]
        progress = (seen / self.thresholds).clamp(0, 1)
        observed = seen >= 0
        estimated = (progress * observed).sum(dim=1, keepdim=True)
        estimated /= observed.sum(dim=1, keepdim=True).clamp_min(1)
        progress = torch.where(observed, progress, estimated)
        weights = ((1 - progress) / self.temperature).softmax(dim=1)
        weights = 0.75 * weights + 0.25 / self.scores.shape[1]
        counts = torch.multinomial(weights, 1).flatten() + 1
        if self.short_share:
            draw = torch.rand(
                indices.shape, device=indices.device, generator=self.short_generator
            )
            partitions = torch.arange(
                1, len(self.short_counts), device=draw.device, dtype=draw.dtype
            ) * (self.short_share / len(self.short_counts))
            reserved = self.short_counts[torch.bucketize(draw, partitions, right=True)]
            counts = torch.where(draw < self.short_share, reserved, counts)
        return counts

    @torch.no_grad()
    def observe(self, indices, counts, values):
        columns = counts - 1
        old = self.scores[indices, columns]
        self.scores[indices, columns] = torch.where(
            old >= 0, 0.65 * old + 0.35 * values, values
        )
        self.exposures += torch.bincount(columns, minlength=self.scores.shape[1])

    @torch.no_grad()
    def observe_full(self, indices, values):
        old = self.full_scores[indices]
        self.full_scores[indices] = torch.where(
            old >= 0, 0.65 * old + 0.35 * values, values
        )

    def replay_indices(self, share):
        if (self.scores < 0).any():
            return []
        prefix_gap = (1 - self.scores / self.thresholds).amax(dim=1)
        full_gap = torch.where(self.full_scores >= 0, 1 - self.full_scores / 0.9, 0)
        gap = torch.maximum(prefix_gap, full_gap)
        limit = ceil(share * len(gap))
        ordered = gap.argsort(descending=True, stable=True)[:limit]
        return ordered[gap[ordered] > 0].cpu().tolist()
