"""Draw independently sampled train-only occupancies from reference triangle meshes."""

import numpy as np
import torch

from shiyan.three_d.assets import CONTAINMENT_METHOD
from shiyan.three_d.data import file_digest


def load_interior_probes(path, manifest, keys, device):
    with np.load(path, allow_pickle=False) as archive:
        points, digests = archive["points"], archive["digests"].tolist()
        if (
            archive["manifest_sha256"].item() != file_digest(manifest)
            or archive["reference_containment"].item() != CONTAINMENT_METHOD
            or archive["sampling"].item() != "uniform-interior"
            or set(digests) != set(keys)
            or len(set(digests)) != len(digests)
            or points.ndim != 3
            or points.shape[0] != len(digests)
            or points.shape[1] < 1
            or points.shape[2] != 3
            or not np.isfinite(points).all()
            or (np.abs(points) > 1).any()
        ):
            raise ValueError("interior probes must match the current training split")
        indices = {key: index for index, key in enumerate(digests)}
        return torch.as_tensor(
            points[[indices[key] for key in keys]], dtype=torch.float32, device=device
        )


class UniformGeometryProbes:
    def __init__(
        self,
        path,
        manifest,
        rows,
        size,
        device,
        *,
        reserve=0,
        local_occupancy=False,
        stratify=False,
        interior_path=None,
    ):
        with np.load(path, allow_pickle=False) as archive:
            points, occupied = archive["points"], archive["occupied"]
            digests = archive["digests"].tolist()
            if (
                archive["manifest_sha256"].item() != file_digest(manifest)
                or not archive["uniform_only"].item()
                or points.ndim != 2
                or points.shape[1] != 3
                or reserve < 0
                or len(points) < size + reserve
                or not np.isfinite(points).all()
                or (np.abs(points) > 1).any()
                or occupied.dtype != bool
                or occupied.shape != (len(digests), len(points))
                or len(set(digests)) != len(digests)
                or set(digests) != {row["digest"] for row, _ in rows}
            ):
                raise ValueError("uniform probes must match the current training split")
        lookup = {value: index for index, value in enumerate(digests)}
        order = [lookup[row["digest"]] for row, _ in rows]
        self.points = torch.as_tensor(points, dtype=torch.float32, device=device)
        self.occupied = torch.from_numpy(occupied[order]).to(device)
        self.size = size
        self.draw_count = len(points) - reserve
        self.generator = torch.Generator(device=device).manual_seed(31771)
        self.interior = (
            load_interior_probes(
                interior_path, manifest, [row["digest"] for row, _ in rows], device
            )
            if interior_path is not None
            else None
        )
        if local_occupancy:
            self.local = LocalOccupancy(
                points[: self.draw_count], occupied[order, : self.draw_count], device
            )
        if stratify:
            labels = occupied[order, : self.draw_count]
            self.stratified_groups = []
            for members in (labels, ~labels):
                # Store each asset's occupied and empty indices in contiguous ranges.
                # Empty ranges have a dummy slot, with zero mass in the loss.
                groups = [np.flatnonzero(row).astype(np.int32) for row in members]
                counts = np.array([len(group) for group in groups])
                offsets = np.concatenate(([0], np.maximum(counts, 1).cumsum()))
                sites = np.concatenate(
                    [group if len(group) else np.zeros(1, np.int32) for group in groups]
                )
                self.stratified_groups.append(
                    tuple(
                        torch.as_tensor(array, device=device)
                        for array in (sites, offsets, counts)
                    )
                )
            self.stratified_generator = torch.Generator(device=device).manual_seed(
                46077
            )

    def draw(self, indices):
        sample = torch.randperm(
            self.draw_count, device=self.points.device, generator=self.generator
        )[: self.size]
        points = self.points[sample].expand(len(indices), -1, -1)
        return points, self.occupied[indices[:, None], sample]

    def selection(self, indices):
        return (
            self.points[self.draw_count :].expand(len(indices), -1, -1),
            self.occupied[indices, self.draw_count :],
        )

    def draw_local_occupied(self, indices):
        sites, valid = self.local.draw(indices)
        return self.points[sites], valid

    def draw_stratified(self, indices, positive_count):
        selected = []
        for group, size in enumerate((positive_count, self.size - positive_count)):
            sites, offsets, counts = self.stratified_groups[group]
            draw = torch.rand(
                len(indices),
                size,
                device=self.points.device,
                generator=self.stratified_generator,
            )
            if group == 0 and self.interior is not None:
                locations = (draw * self.interior.shape[1]).long()
                selected.append(self.interior[indices[:, None], locations])
            else:
                locations = (draw * counts[indices, None]).long() + offsets[
                    indices, None
                ]
                selected.append(self.points[sites[locations]])
        fraction = self.stratified_groups[0][2][indices] / self.draw_count
        return torch.cat(selected, dim=1), fraction


class LocalOccupancy:
    """Sample positive probes uniformly across an asset's occupied spatial cells."""

    def __init__(self, points, occupied, device):
        axes = np.clip(((points + 1) * 4).astype(np.int64), 0, 7)
        cell_ids = np.ravel_multi_index(axes.T, (8, 8, 8))
        sites = []
        cell_sizes = []
        asset_sizes = []
        nonempty = []
        for labels in occupied:
            positive = np.flatnonzero(labels)
            nonempty.append(len(positive) > 0)
            if not len(positive):
                positive = np.zeros(1, dtype=np.int64)
            cells = cell_ids[positive]
            order = np.argsort(cells, kind="stable")
            counts = np.unique(cells, return_counts=True)[1]
            sites.append(positive[order])
            cell_sizes.append(counts)
            asset_sizes.append(len(counts))
        self.sites = torch.as_tensor(np.concatenate(sites), device=device)
        self.cell_offsets = torch.as_tensor(
            np.concatenate(([0], np.cumsum(np.concatenate(cell_sizes)))), device=device
        )
        self.asset_offsets = torch.as_tensor(
            np.concatenate(([0], np.cumsum(asset_sizes))), device=device
        )
        self.nonempty = torch.as_tensor(nonempty, device=device)
        self.generator = torch.Generator(device=device).manual_seed(20272)

    def draw(self, indices, size=256):
        draws = torch.rand(
            2, len(indices), size, device=indices.device, generator=self.generator
        )
        begin = self.asset_offsets[indices, None]
        end = self.asset_offsets[indices + 1, None]
        cells = begin + (draws[0] * (end - begin)).long()
        begin, end = self.cell_offsets[cells], self.cell_offsets[cells + 1]
        locations = begin + (draws[1] * (end - begin)).long()
        return self.sites[locations], self.nonempty[indices]
