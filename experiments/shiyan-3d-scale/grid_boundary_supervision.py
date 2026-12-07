"""Load signed-distance targets for sampled sites in the output lattice."""

from math import prod, sqrt

import numpy as np
import torch
from torch.nn import functional as F

from shiyan.three_d.data import file_digest


class GridBoundaryTargets:
    def __init__(
        self,
        path,
        manifest,
        train_digests,
        resolution,
        device,
        *,
        samples=0,
        spatial_bins=0,
        hard_sites=None,
        hard_by_view=False,
    ):
        shape = (resolution,) * 3 if isinstance(resolution, int) else tuple(resolution)
        with np.load(path, allow_pickle=False) as archive:
            sites, distances = archive["indices"], archive["sdf"]
            keys = archive["digests"].tolist()
            bounds = archive["bounds"] if "bounds" in archive else None
            stored_shape = (
                tuple(archive["grid_shape"].tolist())
                if "grid_shape" in archive
                else (archive["grid_size"].item(),) * 3
            )
            if (
                archive["manifest_sha256"].item() != file_digest(manifest)
                or stored_shape != shape
                or len(set(keys)) != len(keys)
                or set(keys) != set(train_digests)
                or sites.shape != distances.shape
                or sites.ndim != 2
                or len(sites) != len(keys)
                or not np.issubdtype(sites.dtype, np.integer)
                or not sites.size
                or sites.min() < 0
                or sites.max() >= prod(shape)
                or not 0 <= samples <= sites.shape[1]
                or not np.isfinite(distances).all()
                or spatial_bins < 0
                or (spatial_bins and (not samples or spatial_bins > min(shape)))
            ):
                raise ValueError(
                    "grid boundary targets must match the training split and lattice"
                )
            if bounds is not None and (
                bounds.shape != (len(keys), 2, 3)
                or not np.isfinite(bounds).all()
                or (np.abs(bounds) > 1).any()
                or (bounds[:, 0] >= bounds[:, 1]).any()
            ):
                raise ValueError("grid boundary bounds must be nonempty world boxes")
        positions = {digest: index for index, digest in enumerate(keys)}
        order = [positions[digest] for digest in train_digests]
        self.shape = shape
        self.sites = torch.as_tensor(sites[order], dtype=torch.long, device=device)
        self.sdf = torch.as_tensor(distances[order], dtype=torch.float32, device=device)
        self.bounds = (
            torch.as_tensor(bounds[order], dtype=torch.float32, device=device)
            if bounds is not None
            else None
        )
        self.spacing = 2 / (self.sdf.new_tensor(shape) - 1)
        self.samples = samples
        self.generator = (
            torch.Generator(device=device).manual_seed(62021) if samples else None
        )
        self.weights = (
            self.spatial_weights(self.sites, self.sdf, spatial_bins)
            if spatial_bins and samples < sites.shape[1]
            else None
        )
        self.view_weights = None
        if hard_by_view and hard_sites is None:
            raise ValueError("view-specific sampling requires a hard-site archive")
        if hard_sites is not None:
            if not 0 < samples < sites.shape[1]:
                raise ValueError("hard-site sampling requires subsampling grid corners")
            with np.load(hard_sites, allow_pickle=False) as archive:
                hard_keys = archive["digests"].tolist()
                counts = archive["error_count"]
                if (
                    archive["manifest_sha256"].item() != file_digest(manifest)
                    or archive["targets_sha256"].item() != file_digest(path)
                    or archive["view_count"].item() != 8
                    or hard_keys != train_digests
                    or counts.shape != sites.shape
                    or not np.issubdtype(counts.dtype, np.integer)
                    or counts.min() < 0
                    or counts.max() > 8
                ):
                    raise ValueError(
                        "hard sites must match the exact training corner archive"
                    )
                if hard_by_view:
                    bits = archive["error_views"]
                    popcount = np.asarray([value.bit_count() for value in range(256)])
                    if (
                        bits.shape != sites.shape
                        or bits.dtype != np.uint8
                        or not np.array_equal(popcount[bits], counts)
                    ):
                        raise ValueError(
                            "the hard-site view masks must match the stored error counts"
                        )
            frequencies = torch.as_tensor(counts, dtype=self.sdf.dtype, device=device)
            base = self.weights
            self.weights = hard_site_weights(self.sdf, frequencies, base)
            if hard_by_view:
                mask = torch.as_tensor(bits, device=device)
                self.view_weights = torch.stack(
                    [
                        hard_site_weights(
                            self.sdf, ((mask >> i) & 1) * 2 + frequencies / 8, base
                        )
                        for i in range(8)
                    ]
                )

    def spatial_weights(self, sites, sdf, bins):
        xyz = self.coordinates(sites)
        cells = xyz * bins // xyz.new_tensor(self.shape)
        x, y, z = cells.unbind(dim=-1)
        # Balance coverage within each sign without changing its total weight.
        group = ((x * bins + y) * bins + z) * 2 + (sdf < 0).long()
        frequencies = sdf.new_zeros((len(sites), 2 * bins**3))
        frequencies.scatter_add_(1, group, torch.ones_like(sdf))
        weights = frequencies.gather(1, group).rsqrt()
        sign = (sdf < 0).long()
        by_sign = frequencies.reshape(len(sites), -1, 2)
        counts = by_sign.sum(dim=1)
        totals = by_sign.sqrt().sum(dim=1)
        return weights * (counts / totals.clamp_min(1)).gather(1, sign)

    def coordinates(self, sites):
        _, y, z = self.shape
        xy = sites // z
        return torch.stack((xy // y, xy % y, sites % z), dim=-1)

    def __getitem__(self, indices):
        if self.bounds is not None:
            raise ValueError("bounded grid targets require world-coordinate sampling")
        return self.sites[indices], self.sdf[indices]

    def world_points(self, indices, views=None):
        sites, sdf = self.sites[indices], self.sdf[indices]
        if self.samples and self.samples < sites.shape[1]:
            if self.weights is None:
                selected = torch.randperm(
                    sites.shape[1], device=sites.device, generator=self.generator
                )[: self.samples]
                sites, sdf = sites[:, selected], sdf[:, selected]
            else:
                if self.view_weights is None:
                    weights = self.weights[indices]
                else:
                    if views is None:
                        raise ValueError(
                            "view-specific hard-site sampling requires each input view count"
                        )
                    weights = self.view_weights[views - 1, indices]
                selected = torch.multinomial(
                    weights,
                    self.samples,
                    replacement=False,
                    generator=self.generator,
                )
                sites, sdf = sites.gather(1, selected), sdf.gather(1, selected)
        points = self.coordinates(sites).to(sdf.dtype) * self.spacing - 1
        if self.bounds is not None:
            lower, upper = self.bounds[indices].unbind(dim=-2)
            mapped = lower[..., None, :] + (points + 1) * (
                (upper - lower)[..., None, :] / 2
            )
            regular = ((lower == -1) & (upper == 1)).all(dim=-1)
            points = torch.where(regular[..., None, None], points, mapped)
        return points, sdf


def hard_site_weights(sdf, frequencies, base=None):
    if base is None:
        base = torch.ones_like(sdf)
    weights = base * 0.5
    # For the extra draws, emphasize persistent errors nearest the true surface.
    importance = frequencies / (1 + (sdf / 0.005).square())
    for sign in (sdf < 0, sdf >= 0):
        uniform = base * sign
        hard = uniform * importance
        total = hard.sum(dim=1, keepdim=True)
        divisor = torch.where(total > 0, total, 1)
        normalized = hard * (uniform.sum(dim=1, keepdim=True) / divisor)
        weights += 0.5 * torch.where(total > 0, normalized, uniform)
    return weights


def boundary_grid_loss(volume, indices, sdf):
    predicted = -0.02 * volume.flatten(1).gather(1, indices)
    # An opposite-sign neighbor is at most one cell diagonal away.
    limit = 2 * sqrt(3) / (volume.shape[-1] - 1) + 0.0002
    valid = sdf.abs() <= limit
    error = F.smooth_l1_loss(predicted, sdf, beta=0.008, reduction="none")
    per_asset = (error * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return 50 * per_asset.mean()
