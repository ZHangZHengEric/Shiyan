"""Learned deformation and differentiable tetrahedral isosurface extraction."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import ASSET_RADIUS


class MeshDetail(NamedTuple):
    field: torch.Tensor
    features: torch.Tensor


def mesh_detail_field(detail):
    return detail.field if isinstance(detail, MeshDetail) else detail


def resize_mesh_detail(detail, resolution):
    field = resize_lattice(mesh_detail_field(detail), resolution)
    return (
        MeshDetail(field, detail.features) if isinstance(detail, MeshDetail) else field
    )


class CompactMeshCorrection(nn.Module):
    """Predict vertex scalar residuals after placing the fields in the mesh box."""

    def __init__(self, use_decoder_features=False, decoder_feature_channels=24):
        super().__init__()
        channels = 32
        self.input = nn.Conv3d(2, channels, 3, padding=1)
        self.feature_projection = None
        if use_decoder_features:
            with torch.random.fork_rng(devices=[]):
                self.feature_projection = nn.Conv3d(
                    decoder_feature_channels, channels, 1, bias=False
                )
        self.extent = nn.Linear(3, channels, bias=False)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv3d(channels, channels, 3, padding=1), nn.GELU())
            for _ in range(2)
        )
        self.output = nn.Conv3d(channels, 4**3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, volume, detail, shape, bounds, sampling_bounds, context=None):
        coarse_shape = tuple(min(64, (side + 3) // 4) for side in shape)
        coarse = resize_lattice(volume, coarse_shape, bounds=sampling_bounds)
        fine = (
            resize_lattice(detail, coarse_shape, bounds=sampling_bounds)
            if detail is not None
            else torch.zeros_like(coarse)
        )
        extent = (
            (bounds[:, 1] - bounds[:, 0]) / 2
            if bounds is not None
            else coarse.new_ones((coarse.shape[0], 3))
        )
        features = F.gelu(self.input(torch.cat((coarse, fine), dim=1)))
        if self.feature_projection is not None and context is not None:
            features = features + self.feature_projection(
                resize_lattice(context, coarse_shape, bounds=sampling_bounds)
            )
        features = features + self.extent(extent)[..., None, None, None]
        for block in self.blocks:
            features = features + block(features)
        correction = interleave_subvoxel_values(self.output(features), scale=4)
        return resize_lattice(correction[:, None], shape)[:, 0]


class SpatialMeshBasis(nn.Module):
    """Blend learned scalar grids from the continuous image-predicted volume."""

    def __init__(self, rank, side, width=128):
        super().__init__()
        shape = (side,) * 3 if isinstance(side, int) else tuple(side)
        self.basis = nn.Parameter(torch.zeros(rank, *shape))
        self.condition = nn.Sequential(
            nn.Linear(8**3, width), nn.GELU(), nn.Linear(width, rank)
        )

    def descriptor(self, volume):
        pooled = F.adaptive_avg_pool3d(volume, (8, 8, 8))
        return (pooled / 4).tanh().flatten(1)

    def coefficients(self, descriptor):
        return self.condition(descriptor).tanh()

    def forward(self, volume, shape):
        coefficients = self.coefficients(self.descriptor(volume))
        return self.grid_output(coefficients, self.basis, shape)

    @staticmethod
    def grid_output(coefficients, basis, shape, *, bounds=None, padding_mode="border"):
        grid = (coefficients @ basis.flatten(1)).reshape(
            len(coefficients), 1, *basis.shape[1:]
        )
        return resize_lattice(grid, shape, bounds=bounds, padding_mode=padding_mode)[
            :, 0
        ]

    def grouped(self, volume, shape, sizes):
        coefficients = self.coefficients(self.descriptor(volume))
        return [
            self.grid_output(values, grid, shape)
            for values, grid in zip(
                coefficients.split(sizes, dim=1), self.basis.split(sizes), strict=True
            )
        ]


@torch.no_grad()
def mesh_field_slope(fields, bounds):
    span = fields.new_full((len(fields), 3), 2)
    if bounds is not None:
        span = bounds[:, 1] - bounds[:, 0]
    intervals = fields.new_tensor(fields.shape[-3:]) - 1
    scale = intervals / span
    slope_squared = torch.zeros_like(fields)
    for axis in range(3):
        derivative = torch.gradient(fields, dim=axis + 1)[0]
        slope_squared.add_((derivative * scale[:, axis, None, None, None]).square())
    return slope_squared.clamp_min_(25**2).sqrt_()


def shift_mesh_surface(fields, offset, bounds):
    """Subtract a world-distance offset from the lattice's occupied region."""
    return fields - offset * mesh_field_slope(fields, bounds)


class TetrahedralMeshHead(nn.Module):
    """Predict a local field correction and shared lattice displacements."""

    def __init__(
        self,
        subvoxel_correction=False,
        *,
        coarse_displacement=False,
        refinement_resolution=None,
        thin_axis_bounds=False,
        metric_offset=False,
        compact_correction=False,
        compact_features=False,
        compact_feature_channels=24,
        spatial_basis=None,
        surface_normal_offset=0.0,
        surface_offset_basis=None,
        surface_offset_groups=(),
        world_logit_basis=None,
        world_logit_z_extent=1.0,
        world_logit_surface_band=None,
    ):
        super().__init__()
        self.coarse_displacement = coarse_displacement
        self.refinement_resolution = refinement_resolution
        self.thin_axis_bounds = thin_axis_bounds
        self.surface_normal_offset = surface_normal_offset
        self.surface_offset_groups = tuple(surface_offset_groups)
        self.world_logit_z_extent = world_logit_z_extent
        if (
            world_logit_surface_band is not None
            and not 0 < world_logit_surface_band <= 1
        ):
            raise ValueError("the world correction surface band must be in (0, 1]")
        self.world_logit_surface_band = world_logit_surface_band
        self.world_logit_basis = None
        if world_logit_basis is not None:
            if not 0 < world_logit_z_extent <= 1:
                raise ValueError(
                    "world logit support must lie inside the normalized volume"
                )
            with torch.random.fork_rng(devices=[]):
                self.world_logit_basis = SpatialMeshBasis(*world_logit_basis)
        if self.surface_offset_groups and (
            surface_offset_basis is None
            or sum(size for size, _ in self.surface_offset_groups)
            != surface_offset_basis[0]
            or any(
                size <= 0 or limit <= 0 for size, limit in self.surface_offset_groups
            )
        ):
            raise ValueError("surface offset groups must match the learned grids")
        self.refine = nn.Sequential(
            nn.Conv3d(1, 12, 3, padding=1), nn.GELU(), nn.Conv3d(12, 4, 3, padding=1)
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.subvoxel = None
        if subvoxel_correction:
            with torch.random.fork_rng(devices=[]):
                self.subvoxel = nn.Conv3d(12, 8, 3, padding=1)
            nn.init.zeros_(self.subvoxel.weight)
            nn.init.zeros_(self.subvoxel.bias)
        self.metric_offset = None
        if metric_offset:
            with torch.random.fork_rng(devices=[]):
                self.metric_offset = nn.Conv3d(12, 8, 3, padding=1)
            nn.init.zeros_(self.metric_offset.weight)
            nn.init.zeros_(self.metric_offset.bias)
        self.compact_correction = None
        if compact_correction or compact_features:
            with torch.random.fork_rng(devices=[]):
                self.compact_correction = CompactMeshCorrection(
                    compact_features, compact_feature_channels
                )
        self.spatial_basis = None
        if spatial_basis is not None:
            with torch.random.fork_rng(devices=[]):
                self.spatial_basis = SpatialMeshBasis(*spatial_basis)
        self.surface_offset_basis = None
        if surface_offset_basis is not None:
            with torch.random.fork_rng(devices=[]):
                self.surface_offset_basis = SpatialMeshBasis(*surface_offset_basis)
        # Positively oriented tetrahedra sharing the cube's 0–7 diagonal.
        self.register_buffer(
            "tetrahedra",
            torch.tensor(
                (
                    (0, 4, 6, 7),
                    (0, 6, 2, 7),
                    (0, 2, 3, 7),
                    (0, 3, 1, 7),
                    (0, 1, 5, 7),
                    (0, 5, 4, 7),
                )
            ),
            persistent=False,
        )
        self.register_buffer(
            "edge_vertices",
            torch.tensor(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))),
            persistent=False,
        )
        # Outward winding for each four-bit occupancy mask in edge order above.
        self.register_buffer(
            "faces_by_case",
            torch.tensor(
                (
                    (-1, -1, -1, -1, -1, -1),
                    (2, 0, 1, -1, -1, -1),
                    (3, 0, 4, -1, -1, -1),
                    (3, 1, 2, 3, 2, 4),
                    (5, 1, 3, -1, -1, -1),
                    (2, 0, 3, 2, 3, 5),
                    (1, 0, 4, 1, 4, 5),
                    (5, 2, 4, -1, -1, -1),
                    (4, 2, 5, -1, -1, -1),
                    (4, 0, 1, 4, 1, 5),
                    (3, 0, 2, 3, 2, 5),
                    (3, 1, 5, -1, -1, -1),
                    (2, 1, 3, 2, 3, 4),
                    (4, 0, 3, -1, -1, -1),
                    (1, 0, 2, -1, -1, -1),
                    (-1, -1, -1, -1, -1, -1),
                )
            ).reshape(16, 2, 3),
            persistent=False,
        )
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8]), persistent=False)

    def forward(self, volume):
        return self.triangulate_lattice(*self.refined_lattice(volume))

    def mesh_bounds(self, volume):
        bounds = predicted_mesh_bounds(volume)
        if not self.thin_axis_bounds:
            return bounds
        # Restrict only axes that occupy fewer than four intervals of the 16³
        # latent grid. Blend into the original grid to avoid a hard switch.
        intervals = (bounds[:, 1] - bounds[:, 0]) * (15 / 2)
        strength = ((4 - intervals) / 2).clamp(0, 1)
        full = volume.new_tensor([-1, 1]).reshape(1, 2, 1)
        return torch.lerp(full, bounds, strength[:, None])

    def refined_lattice(
        self,
        volume,
        resolution=None,
        *,
        bounds=None,
        detail=None,
        input_in_bounds=False,
    ):
        source = volume
        sampling_bounds = None if input_in_bounds else bounds
        context = detail.features if isinstance(detail, MeshDetail) else None
        detail = mesh_detail_field(detail)
        volume = resize_lattice(volume, resolution, bounds=sampling_bounds)
        if detail is not None:
            volume = volume + resize_lattice(
                detail, volume.shape[-3:], bounds=sampling_bounds
            )
        displacement_limit = volume.new_tensor(
            [0.15 * (2 / (side - 1)) for side in volume.shape[-3:]]
        ).reshape(1, 3, 1, 1, 1)
        refinement_input = volume
        if (
            self.refinement_resolution is not None
            and volume.shape[-3:] != (self.refinement_resolution,) * 3
        ):
            refinement_input = resize_lattice(
                source, self.refinement_resolution, bounds=sampling_bounds
            )
            if detail is not None:
                refinement_input = refinement_input + resize_lattice(
                    detail, self.refinement_resolution, bounds=sampling_bounds
                )
        pooled = F.avg_pool3d(refinement_input, kernel_size=2)
        if self.subvoxel is None and self.metric_offset is None:
            coarse = self.refine(pooled)
        else:
            features = self.refine[1](self.refine[0](pooled))
            coarse = self.refine[2](features)
        delta = F.interpolate(
            coarse[:, :1] if self.coarse_displacement else coarse,
            size=volume.shape[-3:],
            mode="trilinear",
            align_corners=True,
        ).tanh()
        fields = volume[:, 0] + 0.5 * delta[:, 0]
        if self.subvoxel is not None:
            correction = interleave_subvoxel_values(self.subvoxel(features))
            correction = resize_lattice(correction[:, None], volume.shape[-3:])[:, 0]
            fields = fields + correction.tanh()
        if self.metric_offset is not None:
            shift = interleave_subvoxel_values(self.metric_offset(features))
            shift = resize_lattice(shift[:, None], volume.shape[-3:])[:, 0]
            with torch.no_grad():
                intervals = pooled.new_tensor([size - 1 for size in pooled.shape[-3:]])
                box_span = 2 if bounds is None else bounds[:, 1] - bounds[:, 0]
                scale = (intervals / box_span).reshape(-1, 3, 1, 1, 1)
                derivatives = torch.cat(
                    [
                        torch.gradient(pooled, dim=axis)[0]
                        if pooled.shape[axis] > 1
                        else torch.zeros_like(pooled)
                        for axis in (-3, -2, -1)
                    ],
                    dim=1,
                )
                slope = (derivatives * scale).norm(dim=1, keepdim=True)
                slope = resize_lattice(slope, volume.shape[-3:])[:, 0].clamp(10, 1024)
                near = (1 - fields.abs() / (0.025 * slope)).clamp_min(0)
            fields = fields + 0.006 * shift.tanh() * slope * near
        if self.compact_correction is not None:
            fields = fields + self.compact_correction(
                source, detail, volume.shape[-3:], bounds, sampling_bounds, context
            )
        if self.spatial_basis is not None:
            fields = fields + self.spatial_basis(source, volume.shape[-3:])
        offset = self.surface_normal_offset
        if self.surface_offset_groups:
            sizes, limits = zip(*self.surface_offset_groups, strict=True)
            shifts = self.surface_offset_basis.grouped(
                volume=source, shape=volume.shape[-3:], sizes=sizes
            )
            offset = offset + sum(
                limit * shift.tanh()
                for limit, shift in zip(limits, shifts, strict=True)
            )
        elif self.surface_offset_basis is not None:
            offset = (
                offset
                + 0.004 * self.surface_offset_basis(source, volume.shape[-3:]).tanh()
            )
        if self.surface_offset_basis is not None or self.surface_normal_offset:
            fields = shift_mesh_surface(fields, offset, bounds)
        if self.world_logit_basis is not None:
            support = source.new_tensor([1.0, 1.0, self.world_logit_z_extent])
            sampling_box = (
                bounds
                if bounds is not None
                else source.new_tensor([-1.0, 1.0])
                .reshape(1, 2, 1)
                .expand(len(source), 2, 3)
            )
            residual = self.world_logit_basis.grid_output(
                self.world_logit_basis.coefficients(
                    self.world_logit_basis.descriptor(source)
                ).abs(),
                self.world_logit_basis.basis,
                volume.shape[-3:],
                bounds=sampling_box / support,
                padding_mode="zeros",
            )
            if self.world_logit_surface_band is not None:
                with torch.no_grad():
                    slope = mesh_field_slope(fields, bounds)
                    distance = fields.abs() / (slope * self.world_logit_surface_band)
                    weight = (2 - distance).clamp_(0, 1)
                residual = residual * weight
            fields = fields + residual
        fields = self.close_lattice(fields, bounds=bounds)
        if self.coarse_displacement:
            displacement = coarse[:, 1:]
            if displacement.shape[-3:] == volume.shape[-3:]:
                displacement = displacement.tanh() * displacement_limit
        else:
            displacement = delta[:, 1:] * displacement_limit
        return fields, displacement

    @staticmethod
    def close_lattice(fields, *, bounds=None):
        x, y, z = (
            torch.linspace(-1, 1, side, device=fields.device)
            for side in fields.shape[-3:]
        )
        local_radius = torch.maximum(
            torch.maximum(x.abs()[:, None, None], y.abs()[None, :, None]),
            z.abs()[None, None, :],
        )
        if bounds is None:
            return torch.minimum(fields, (ASSET_RADIUS + 0.05 - local_radius) / 0.02)
        low, high = bounds.unbind(dim=1)
        x, y, z = (
            torch.lerp(low[:, dim, None], high[:, dim, None], (axis + 1) / 2).abs()
            for dim, axis in enumerate((x, y, z))
        )
        world_radius = torch.maximum(
            torch.maximum(x[:, :, None, None], y[:, None, :, None]),
            z[:, None, None, :],
        )
        closed = torch.minimum(fields, (ASSET_RADIUS + 0.05 - world_radius) / 0.02)
        return torch.where(local_radius == 1, closed.clamp_max(-1e-4), closed)

    def triangulate_lattice(self, fields, offsets, *, bounds=None):
        meshes = [
            self.triangulate(field, displacement)
            for field, displacement in zip(fields, offsets, strict=True)
        ]
        if bounds is None:
            return meshes
        return [
            (box[0] + (vertices + 1) * ((box[1] - box[0]) / 2), faces)
            for (vertices, faces), box in zip(meshes, bounds, strict=True)
        ]

    def triangulate(self, field, displacement):
        _, size_y, size_z = field.shape
        spacing = field.new_tensor([2 / (side - 1) for side in field.shape])
        area = size_y * size_z
        with torch.no_grad():
            inside = (field > 0).float()[None, None]
            occupied = F.max_pool3d(inside, 2, stride=1)
            empty = F.max_pool3d(1 - inside, 2, stride=1)
            corners = (occupied * empty)[0, 0].nonzero()
            cube_x, cube_y, cube_z = corners.unbind(dim=1)
            origins = cube_x * area + cube_y * size_z + cube_z
            cube_vertices = origins[:, None] + corners.new_tensor(
                (
                    0,
                    1,
                    size_z,
                    size_z + 1,
                    area,
                    area + 1,
                    area + size_z,
                    area + size_z + 1,
                )
            )
            tets = cube_vertices[:, self.tetrahedra].reshape(-1, 4)
            field_flat = field.flatten()
            cases = ((field_flat[tets] > 0) * self.bits).sum(dim=-1)
            faces = self.faces_by_case[cases]
            valid = (faces[..., 0] >= 0).nonzero()
            indices = faces[valid[:, 0], valid[:, 1]]
            endpoints = tets[valid[:, 0, None, None], self.edge_vertices[indices]]
            shared_edges, unique_vertices = (
                endpoints.reshape(-1, 2)
                .sort(dim=1)
                .values.unique(dim=0, return_inverse=True)
            )
        # The active topology is discrete. Endpoints and their crossing positions
        # remain differentiable, including the score on either side of each edge.
        x = shared_edges // area
        y = (shared_edges // size_z) % size_y
        z = shared_edges % size_z
        points = torch.stack((x, y, z), dim=-1).to(field.dtype) * spacing - 1
        if displacement.shape[-3:] == field.shape:
            points = points + displacement.flatten(1).T[shared_edges]
        else:
            points = (
                points
                + tetrahedral_offsets(
                    displacement[None], shared_edges[None], field.shape
                )[0]
            )
        first, second = field.flatten()[shared_edges].unbind(dim=-1)
        fraction = first.abs() / (first.abs() + second.abs()).clamp_min(1e-8)
        # Keep crossings on distinct edges apart even when the surface almost
        # hits a lattice corner. Rounded coincident vertices can collapse faces.
        inset = 1e-4
        vertices = torch.lerp(
            points[:, 0], points[:, 1], fraction.clamp(inset, 1 - inset)[:, None]
        )
        return vertices, unique_vertices.reshape(-1, 3)


def local_plane_distance(delta, source_normal, target_normal, distance_squared):
    """Remove tangential sampling error only for close, aligned surface pairs."""
    with torch.no_grad():
        alignment = (source_normal * target_normal).sum(dim=-1).abs()
        reliability = ((alignment - 0.8) / 0.2).clamp(0, 1)
        proximity = (1 - distance_squared / 0.05**2).clamp(0, 1)
        blend = 0.85 * reliability * proximity
    normal_error = (delta * target_normal).sum(dim=-1).square()
    return torch.lerp(distance_squared, normal_error, blend)


def mesh_surface_loss(
    head, volume, targets, sample_count, *, lattice=None, target_normals=None
):
    if lattice is None:
        meshes = head(volume)
    else:
        bounds = lattice[2] if len(lattice) == 3 else None
        meshes = head.triangulate_lattice(*lattice[:2], bounds=bounds)
    losses = []
    normals = target_normals if target_normals is not None else [None] * len(targets)
    for (vertices, faces), reference, reference_normals in zip(
        meshes, targets, normals, strict=True
    ):
        if not len(faces):
            # Volumetric supervision handles empty predictions.
            losses.append(volume.sum() * 0)
            continue
        triangles = vertices[faces]
        vectors = triangles[:, 1:] - triangles[:, :1]
        cross = torch.linalg.cross(vectors[:, 0], vectors[:, 1])
        area = cross.norm(dim=-1)
        indices = torch.multinomial(
            area.detach().clamp_min(1e-12), sample_count, replacement=True
        )
        u, v = torch.rand(2, sample_count, 1, device=vertices.device).unbind(dim=0)
        root = u.sqrt()
        barycentric = torch.cat((1 - root, root * (1 - v), root * v), dim=-1)
        sampled = (triangles[indices] * barycentric[..., None]).sum(dim=1)
        target = reference[:sample_count]
        distances = torch.cdist(sampled, target).square()
        if reference_normals is None:
            loss = 0.5 * (distances.amin(dim=0).mean() + distances.amin(dim=1).mean())
        else:
            reference_normals = reference_normals[:sample_count]
            sample_normals = F.normalize(cross.detach()[indices], dim=-1, eps=1e-8)
            pred_distance, nearest_target = distances.min(dim=1)
            ref_distance, nearest_sample = distances.min(dim=0)
            pred_error = local_plane_distance(
                sampled - target[nearest_target],
                sample_normals,
                reference_normals[nearest_target],
                pred_distance,
            )
            ref_error = local_plane_distance(
                target - sampled[nearest_sample],
                reference_normals,
                sample_normals[nearest_sample],
                ref_distance,
            )
            loss = 0.5 * (pred_error.mean() + ref_error.mean())
        losses.append(loss)
    return torch.stack(losses).mean()


def mesh_basis_dimensions(weights, name, requested):
    basis_weight = weights.get(f"{name}.basis")
    if basis_weight is None:
        return requested
    rank, x, y, z = basis_weight.shape
    width = weights[f"{name}.condition.0.weight"].shape[0]
    stored = (rank, x if x == y == z else (x, y, z), width)
    if requested is not None and requested != stored[: len(requested)]:
        raise ValueError(f"incompatible {name} dimensions")
    return stored


def mesh_head_from_checkpoint(
    state,
    *,
    subvoxel_correction=False,
    coarse_displacement=None,
    refinement_resolution=None,
    thin_axis_bounds=None,
    metric_offset=False,
    compact_correction=False,
    compact_features=False,
    compact_feature_channels=None,
    spatial_basis=None,
    surface_offset_basis=None,
    world_logit_basis=None,
):
    weights = state.get("mesh_head")
    if weights is None:
        return None
    has_subvoxel = "subvoxel.weight" in weights
    has_metric = "metric_offset.weight" in weights
    has_compact = "compact_correction.output.weight" in weights
    has_features = "compact_correction.feature_projection.weight" in weights
    if has_features:
        saved_channels = weights["compact_correction.feature_projection.weight"].shape[
            1
        ]
        if compact_feature_channels not in (None, saved_channels):
            raise ValueError("Compact decoder features do not match the checkpoint")
        compact_feature_channels = saved_channels
    spatial_basis = mesh_basis_dimensions(weights, "spatial_basis", spatial_basis)
    surface_offset_basis = mesh_basis_dimensions(
        weights, "surface_offset_basis", surface_offset_basis
    )
    world_logit_basis = mesh_basis_dimensions(
        weights, "world_logit_basis", world_logit_basis
    )
    head = TetrahedralMeshHead(
        subvoxel_correction or has_subvoxel,
        coarse_displacement=(
            state.get("mesh_coarse_displacement", False)
            if coarse_displacement is None
            else coarse_displacement
        ),
        refinement_resolution=refinement_resolution,
        thin_axis_bounds=state.get("mesh_thin_axis_bounds", False)
        if thin_axis_bounds is None
        else thin_axis_bounds,
        metric_offset=metric_offset or has_metric,
        compact_correction=compact_correction or has_compact,
        compact_features=compact_features or has_features,
        compact_feature_channels=compact_feature_channels or 24,
        spatial_basis=spatial_basis,
        surface_normal_offset=state.get("mesh_surface_normal_offset", 0.0),
        surface_offset_basis=surface_offset_basis,
        surface_offset_groups=state.get("mesh_surface_offset_groups", ()),
        world_logit_basis=world_logit_basis,
        world_logit_z_extent=state.get("mesh_world_logit_z_extent", 1.0),
        world_logit_surface_band=state.get("mesh_world_logit_surface_band"),
    )
    expected_missing = set()
    if subvoxel_correction and not has_subvoxel:
        expected_missing.update(("subvoxel.weight", "subvoxel.bias"))
    if metric_offset and not has_metric:
        expected_missing.update(("metric_offset.weight", "metric_offset.bias"))
    if (compact_correction or compact_features) and not has_compact:
        expected_missing.update(
            f"compact_correction.{key}" for key in head.compact_correction.state_dict()
        )
    elif compact_features and not has_features:
        nn.init.zeros_(head.compact_correction.feature_projection.weight)
        expected_missing.add("compact_correction.feature_projection.weight")
    for name, basis in (
        ("spatial_basis", head.spatial_basis),
        ("surface_offset_basis", head.surface_offset_basis),
        ("world_logit_basis", head.world_logit_basis),
    ):
        if basis is not None and f"{name}.basis" not in weights:
            expected_missing.update(f"{name}.{key}" for key in basis.state_dict())
    if expected_missing:
        missing, unexpected = head.load_state_dict(weights, strict=False)
        if set(missing) != expected_missing or unexpected:
            raise ValueError("incompatible weights for mesh surface correction")
    else:
        head.load_state_dict(weights)
    return head


def interleave_subvoxel_values(values, scale=2):
    batch, _, x, y, z = values.shape
    return (
        values.reshape(batch, scale, scale, scale, x, y, z)
        .permute(0, 4, 1, 5, 2, 6, 3)
        .reshape(batch, scale * x, scale * y, scale * z)
    )


@torch.no_grad()
def predicted_mesh_bounds(volume):
    """Estimate a padded world-space box from the native occupancy field."""
    foreground = volume[:, 0] > 0
    lower, upper = [], []
    for dim, size in enumerate(volume.shape[-3:], start=1):
        present = foreground.any(dim=tuple(i for i in (1, 2, 3) if i != dim))
        coordinates = torch.linspace(
            -1, 1, size, device=volume.device, dtype=volume.dtype
        )
        lower.append(
            coordinates.expand_as(present).masked_fill(~present, 1).amin(dim=1)
        )
        upper.append(
            coordinates.expand_as(present).masked_fill(~present, -1).amax(dim=1)
        )
    low, high = torch.stack(lower, dim=1), torch.stack(upper, dim=1)
    padding = 0.035 + 0.08 * (high - low)
    bounds = torch.stack(
        ((low - padding).clamp_min(-1), (high + padding).clamp_max(1)), dim=1
    )
    valid = (low <= high).all(dim=1)[:, None, None]
    return torch.where(valid, bounds, volume.new_tensor([-1, 1]).reshape(1, 2, 1))


def resize_lattice(volume, resolution, *, bounds=None, padding_mode="border"):
    if resolution is None:
        shape = volume.shape[-3:]
    else:
        shape = (resolution,) * 3 if isinstance(resolution, int) else tuple(resolution)
    if bounds is not None:
        axes = [
            torch.linspace(0, 1, side, device=volume.device, dtype=volume.dtype)
            for side in shape
        ]
        unit = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        low, high = bounds.unbind(dim=1)
        grid = torch.lerp(low[:, None, None, None], high[:, None, None, None], unit)
        return F.grid_sample(
            volume, grid.flip(-1), align_corners=True, padding_mode=padding_mode
        )
    if volume.shape[-3:] == shape:
        return volume
    return F.interpolate(volume, size=shape, mode="trilinear", align_corners=True)


def tetrahedral_corners(points, shape):
    sizes = torch.as_tensor(shape, device=points.device)
    grid = (points.clamp(-1, 1) + 1) * ((sizes - 1) / 2)
    lower = grid.floor().long().minimum(sizes - 2)
    fraction, order = (grid - lower).sort(dim=-1, descending=True)
    _, size_y, size_z = shape
    stride = lower.new_tensor([size_y * size_z, size_z, 1])
    origin = (lower * stride).sum(dim=-1, keepdim=True)
    steps = stride[order].cumsum(dim=-1)
    corners = origin + F.pad(steps, (1, 0))
    largest, middle, smallest = fraction.unbind(dim=-1)
    weights = torch.stack(
        (1 - largest, largest - middle, middle - smallest, smallest), dim=-1
    )
    return corners, weights


def tetrahedral_offsets(offsets, corners, shape):
    indices = corners.flatten(1)
    if offsets.shape[-3:] == shape:
        values = (
            offsets.flatten(2)
            .gather(2, indices[:, None].expand(-1, 3, -1))
            .movedim(1, -1)
        )
    else:
        # Interpolate the pre-tanh displacement only at queried fine vertices.
        _, size_y, size_z = shape
        coordinates = torch.stack(
            (
                indices // (size_y * size_z),
                (indices // size_z) % size_y,
                indices % size_z,
            ),
            dim=-1,
        )
        spacing = offsets.new_tensor([2 / (side - 1) for side in shape])
        grid = coordinates.to(offsets.dtype) * spacing - 1
        values = F.grid_sample(
            offsets,
            grid.flip(-1)[:, :, None, None],
            align_corners=True,
            padding_mode="border",
        )[:, :, :, 0, 0].movedim(1, -1).tanh() * (0.15 * spacing)
    return values.reshape(*corners.shape, 3)


def deformed_tetrahedral_coordinates(
    offsets, points, *, shape=None, return_edges=False
):
    """Return the four lattice vertices and weights at each query position."""
    shape = offsets.shape[-3:] if shape is None else shape
    _, size_y, size_z = shape
    with torch.no_grad():
        # The warp is less than one cell and shared across adjacent tetrahedra.
        # Invert it to locate the active tetrahedron before solving barycentrics.
        estimate = points
        for _ in range(3):
            corners, weights = tetrahedral_corners(estimate, shape)
            delta = (
                tetrahedral_offsets(offsets, corners, shape) * weights[..., None]
            ).sum(-2)
            estimate = points - delta
        corners, _ = tetrahedral_corners(estimate, shape)
    sites = torch.stack(
        (corners // (size_y * size_z), (corners // size_z) % size_y, corners % size_z),
        dim=-1,
    )
    spacing = points.new_tensor([2 / (side - 1) for side in shape])
    vertices = sites.to(points.dtype) * spacing - 1
    vertices = vertices + tetrahedral_offsets(offsets, corners, shape)
    origin = vertices[..., 0, :]
    edges = vertices[..., 1:, :] - origin[..., None, :]
    tail = torch.linalg.solve(edges.transpose(-2, -1), (points - origin)[..., None])
    tail = tail.squeeze(-1)
    barycentric = torch.cat((1 - tail.sum(dim=-1, keepdim=True), tail), dim=-1)
    if return_edges:
        return corners, barycentric, edges
    return corners, barycentric


def sample_deformed_tetrahedra(
    fields, offsets, points, *, return_slope=False, return_gradient=False, bounds=None
):
    """Interpolate the scalar field on the tetrahedra used to extract the mesh."""
    if return_slope and return_gradient:
        raise ValueError("choose slope magnitude or differentiable gradient")
    if bounds is not None:
        low, high = bounds.unbind(dim=1)
        half_size = (high - low) / 2
        points = (points - low[:, None]) / half_size[:, None] - 1
    geometry = deformed_tetrahedral_coordinates(
        offsets,
        points,
        shape=fields.shape[-3:],
        return_edges=return_slope or return_gradient,
    )
    corners, barycentric = geometry[:2]
    values = fields.flatten(1).gather(1, corners.flatten(1)).reshape_as(corners)
    sampled = (values * barycentric).sum(dim=-1)
    if bounds is not None:
        sampled = sampled.masked_fill(points.abs().amax(dim=-1) > 1, -12)
    if return_slope or return_gradient:
        with torch.set_grad_enabled(torch.is_grad_enabled() and return_gradient):
            edges = geometry[2]
            delta = values[..., 1:] - values[..., :1]
            gradient = torch.linalg.solve(edges, delta[..., None]).squeeze(-1)
            if bounds is not None:
                gradient = gradient / half_size[:, None]
                if return_gradient:
                    gradient = gradient.masked_fill(
                        points.abs().amax(dim=-1, keepdim=True) > 1, 0
                    )
        return sampled, gradient if return_gradient else gradient.norm(dim=-1)
    return sampled


def extract_learned_mesh(
    head, volume, resolution, *, lattice_control=None, compact=False, detail=None
):
    bounds = head.mesh_bounds(volume) if compact else None
    if lattice_control is None:
        lattice = head.refined_lattice(volume, resolution, bounds=bounds, detail=detail)
        return head.triangulate_lattice(*lattice, bounds=bounds)[0]
    if lattice_control == "raw":
        fields = head.close_lattice(
            resize_lattice(volume, resolution, bounds=bounds)[:, 0], bounds=bounds
        )
    elif lattice_control == "refined-field":
        fields, _ = head.refined_lattice(
            volume, resolution, bounds=bounds, detail=detail
        )
    else:
        raise ValueError(f"unknown tetrahedral lattice control {lattice_control!r}")
    displacement = fields.new_zeros((1, 3, *fields.shape[-3:]))
    return head.triangulate_lattice(fields, displacement, bounds=bounds)[0]
