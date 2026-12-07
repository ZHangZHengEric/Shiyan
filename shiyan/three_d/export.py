"""Extract an isosurface, bake its material field and export a textured GLB."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.measure import marching_cubes
import torch
import trimesh
import xatlas

from .assets import TRANSMISSION, linear_to_srgb, weld_solid
from .data import atomic_write
from . import ASSET_RADIUS
from .mesh_head import tetrahedral_offsets


def extract_mesh(model, planes, resolution, chunk_size):
    surface = getattr(model, "surface_mesh", None)
    learned = surface(planes, resolution) if surface is not None else None
    if learned is not None:
        vertices, faces = learned
        if not len(faces) or not torch.isfinite(vertices).all():
            raise ValueError("the mesh head did not predict a valid surface")
        return vertices.detach().float().cpu().numpy(), faces.cpu().numpy()
    if not isinstance(resolution, int):
        raise ValueError("a rectangular lattice requires a learned mesh head")
    values = np.empty(resolution**3, dtype=np.float32)
    axis = torch.linspace(-1, 1, resolution, device=planes.device)
    for start in range(0, len(values), chunk_size):
        end = min(start + chunk_size, len(values))
        index = torch.arange(start, end, device=planes.device)
        xyz = torch.stack(
            (
                axis[index // resolution**2],
                axis[index // resolution % resolution],
                axis[index % resolution],
            ),
            dim=-1,
        )
        field = model.sdf(planes, xyz[None])[0]
        # The surface belongs to a normalized volume. Bound it before extraction so
        # stray negative predictions cannot cut the mesh at the sampling grid edges.
        lower_bound = xyz.abs().amax(dim=-1) - (ASSET_RADIUS + 0.05)
        values[start:end] = torch.maximum(field, lower_bound).float().cpu().numpy()
    return marching_field_mesh(values.reshape((resolution,) * 3))


def marching_field_mesh(values):
    if not np.isfinite(values).all() or not values.min() < 0 < values.max():
        raise ValueError(
            "the model did not predict a valid zero surface. Train longer or check the conditioning"
        )
    vertices, faces, _, _ = marching_cubes(
        values,
        level=0,
        spacing=tuple(2 / (side - 1) for side in values.shape),
        gradient_direction="descent",
        allow_degenerate=False,
    )
    return vertices.astype(np.float32) - 1, faces.astype(np.int64)


def extract_refined_marching_mesh(
    head, volume, resolution, *, compact=False, detail=None, field_shift=0.0
):
    """Extract the learned scalar field and apply its lattice displacement."""
    bounds = head.mesh_bounds(volume) if compact else None
    fields, offsets = head.refined_lattice(
        volume, resolution, bounds=bounds, detail=detail
    )
    # The tetrahedral head stores occupancies in XYZ order with positive inside.
    values = -fields[0].detach().float().cpu().numpy()
    vertices, faces = marching_field_mesh(
        values + field_shift if field_shift else values
    )
    points = torch.as_tensor(vertices, device=offsets.device, dtype=offsets.dtype)
    shape = fields.shape[-3:]
    if offsets.shape[-3:] == shape:
        grid = points.flip(-1)[None, :, None, None]
        displacement = torch.nn.functional.grid_sample(
            offsets[:1], grid, align_corners=True, padding_mode="border"
        )[0, :, :, 0, 0].T
    else:
        # Marching Cubes vertices lie on lattice edges. Interpolate between
        # bounded fine-grid offsets at the two endpoints of each edge.
        maximum = points.new_tensor(shape) - 1
        lattice = ((points + 1) * (maximum / 2)).clamp_min(0).minimum(maximum)
        nearest = lattice.round()
        edge_axis = (lattice - nearest).abs().argmax(dim=-1, keepdim=True)
        edge_position = lattice.gather(1, edge_axis)
        lower_position = edge_position.floor()
        fraction = edge_position - lower_position
        lower = nearest.scatter(1, edge_axis, lower_position).long()
        strides = lower.new_tensor([shape[1] * shape[2], shape[2], 1])
        first = (lower * strides).sum(dim=-1)
        can_step = lower_position[:, 0] < maximum[edge_axis[:, 0]]
        second = first + strides[edge_axis[:, 0]] * can_step
        edges = torch.stack((first, second), dim=-1)[None]
        ends = tetrahedral_offsets(offsets[:1], edges, shape)[0]
        displacement = torch.lerp(ends[:, 0], ends[:, 1], fraction)
    vertices = vertices + displacement.detach().float().cpu().numpy()
    if bounds is not None:
        low, high = bounds[0].float().cpu().numpy()
        vertices = low + (vertices + 1) * ((high - low) / 2)
    return vertices, faces


def atlas_face_groups(vertices, faces, group_size):
    centers = vertices[faces].mean(axis=1)
    pending = [np.arange(len(faces))]
    while pending:
        indices = pending.pop()
        if len(indices) <= group_size:
            yield faces[indices]
            continue
        positions = centers[indices]
        axis = np.ptp(positions, axis=0).argmax()
        mid = len(indices) // 2
        order = np.argpartition(positions[:, axis], mid)
        pending.extend((indices[order[mid:]], indices[order[:mid]]))


def atlas_coordinates(vertices, faces, size, *, face_group_size=None):
    if face_group_size is not None and face_group_size < 1:
        raise ValueError("UV face group size must be positive")
    atlas = xatlas.Atlas()
    groups = []
    if face_group_size is None or len(faces) <= face_group_size:
        atlas.add_mesh(vertices, faces.astype(np.uint32))
    else:
        for group in atlas_face_groups(vertices, faces, face_group_size):
            original, local_faces = np.unique(group.reshape(-1), return_inverse=True)
            atlas.add_mesh(
                vertices[original], local_faces.reshape(-1, 3).astype(np.uint32)
            )
            groups.append(original)
    options = xatlas.PackOptions()
    options.resolution = size
    options.padding = 4
    options.bilinear = True
    atlas.generate(pack_options=options)
    if atlas.atlas_count != 1:
        options.resolution = 0
        atlas.generate(pack_options=options)
    if atlas.atlas_count != 1:
        raise ValueError("UV unwrapping did not produce a single atlas")
    if not groups:
        return atlas[0]
    vertex_maps, uv_faces, uv_coordinates = [], [], []
    offset = 0
    for mesh_index, original in enumerate(groups):
        mapping, indices, uv = atlas[mesh_index]
        vertex_maps.append(original[mapping])
        uv_faces.append(indices.astype(np.int64) + offset)
        uv_coordinates.append(uv)
        offset += len(mapping)
    return tuple(
        np.concatenate(items) for items in (vertex_maps, uv_faces, uv_coordinates)
    )


def sample_material(model, planes, points, chunk_size):
    material = np.concatenate(
        [
            model.material(
                planes,
                torch.as_tensor(
                    points[start : start + chunk_size], device=planes.device
                )[None],
            )
            .float()
            .cpu()
            .numpy()[0]
            for start in range(0, len(points), chunk_size)
        ]
    )
    if not np.isfinite(material).all():
        raise ValueError("the model predicted nonfinite material values")
    return material


def bake_material(model, planes, vertices, faces, uv, size, chunk_size):
    # Trimesh expects v=0 at the bottom, while PNG stores the top row first.
    pixel_uv = uv.copy()
    pixel_uv[:, 1] = 1 - pixel_uv[:, 1]
    pixel_uv = pixel_uv * size - 0.5
    triangle_pixels = pixel_uv[faces]
    ids = Image.new("I", (size, size))
    draw = ImageDraw.Draw(ids)
    for index, triangle in enumerate(triangle_pixels, 1):
        draw.polygon([tuple(xy) for xy in triangle], fill=index)
    triangle_ids = np.asarray(ids)
    y, x = np.nonzero(triangle_ids)
    if not len(x):
        raise ValueError("UV rasterization produced no visible texels")
    face_index = triangle_ids[y, x] - 1
    corners = triangle_pixels[face_index]
    # ImageDraw conservatively covers triangle edges. Clamp barycentrics back
    # onto the triangle for texels whose centers land just past those edges.
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    sample = np.column_stack((x, y)) - corners[:, 0]
    denominator = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    valid = np.abs(denominator) > 1e-10
    weights = np.full((len(x), 3), 1 / 3)
    weights[valid, 1] = (sample[:, 0] * second[:, 1] - sample[:, 1] * second[:, 0])[
        valid
    ] / denominator[valid]
    weights[valid, 2] = (first[:, 0] * sample[:, 1] - first[:, 1] * sample[:, 0])[
        valid
    ] / denominator[valid]
    weights[valid, 0] = 1 - weights[valid, 1] - weights[valid, 2]
    weights = weights.clip(0, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    points = np.einsum("ni,nij->nj", weights, vertices[faces[face_index]]).astype(
        np.float32
    )
    material = sample_material(model, planes, points, chunk_size)
    covered = triangle_ids != 0
    maps = np.zeros((size, size, material.shape[-1]), dtype=np.float32)
    maps[covered] = material
    distance, nearest = distance_transform_edt(~covered, return_indices=True)
    border = (~covered) & (distance <= 4)
    maps[border] = maps[tuple(nearest[:, border])]
    return maps, covered


def byte_texture(values):
    return (np.clip(values, 0, 1) * 255).round().astype(np.uint8)


@torch.inference_mode()
def export_asset(
    model,
    planes,
    output: Path,
    resolution=128,
    texture_size=512,
    chunk_size=32768,
    *,
    atlas_face_group_size=None,
):
    suffix = output.suffix.lower()
    if suffix not in (".glb", ".obj"):
        raise ValueError("output file must end in .glb or .obj")
    sizes = (resolution,) * 3 if isinstance(resolution, int) else tuple(resolution)
    if len(sizes) != 3 or min(sizes) < 8 or chunk_size < 1:
        raise ValueError("all mesh sizes must be >= 8 and chunk size positive")
    if suffix == ".glb" and texture_size < 32:
        raise ValueError("GLB texture size must be >= 32")
    if atlas_face_group_size is not None and atlas_face_group_size < 1:
        raise ValueError("UV face group size must be positive")
    vertices, faces = extract_mesh(model, planes, resolution, chunk_size)
    source = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".obj":
        material = sample_material(model, planes, vertices, chunk_size)
        source.visual.vertex_colors = byte_texture(linear_to_srgb(material[:, :3]))
        content = trimesh.exchange.obj.export_obj(
            source, include_normals=True, include_texture=False
        )
        atomic_write(output, content.encode("utf-8"))
        return
    export_glb_variants(
        model,
        planes,
        source,
        (output,),
        texture_size=texture_size,
        chunk_size=chunk_size,
        atlas_face_group_size=atlas_face_group_size,
    )


@torch.inference_mode()
def export_glb_variants(
    model,
    planes,
    source,
    outputs,
    texture_size=512,
    chunk_size=32768,
    *,
    require_closed_surface=False,
    atlas_face_group_size=None,
):
    """Bake several seven-channel PBR fields on one shared UV atlas."""
    vertices, faces = source.vertices, source.faces
    # Compute smooth normals before splitting vertices along UV seams.
    vertex_map, uv_faces, uv = atlas_coordinates(
        vertices, faces, texture_size, face_group_size=atlas_face_group_size
    )
    atlas_vertices = vertices[vertex_map]
    if require_closed_surface:
        # Match the float32 GLB positions and normalized coordinates of Asset.
        saved = atlas_vertices.astype(np.float32).astype(np.float64)
        low, high = saved.min(axis=0), saved.max(axis=0)
        extent = (high - low).max()
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("UV atlas has invalid geometry bounds")
        normalized = (saved - (low + high) * 0.5) * (2 * ASSET_RADIUS / extent)
        surface = trimesh.Trimesh(vertices=normalized, faces=uv_faces, process=False)
        if not weld_solid(surface).is_watertight:
            raise ValueError("UV atlas does not retain a closed GLB surface")
    normals = source.vertex_normals[vertex_map]
    bake_glb_on_atlas(
        model,
        planes,
        atlas_vertices,
        uv_faces,
        uv,
        normals,
        outputs,
        texture_size,
        chunk_size,
    )


@torch.inference_mode()
def rebake_glb_variants(
    model, planes, reference, outputs, texture_size=512, chunk_size=32768
):
    scene = trimesh.load_scene(reference, process=False)
    nodes = scene.graph.nodes_geometry
    mesh = None
    if len(nodes) == 1:
        transform, geometry = scene.graph.get(nodes[0])
        if np.array_equal(transform, np.eye(4)):
            # Flattening drops the smooth normals saved across split UV vertices.
            mesh = scene.geometry[geometry]
    preserve_normals = mesh is not None
    if mesh is None:
        mesh = scene.to_geometry()
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or uv.shape != (len(mesh.vertices), 2):
        raise ValueError("reference GLB has no per-vertex UV coordinates")
    bake_glb_on_atlas(
        model,
        planes,
        mesh.vertices,
        mesh.faces,
        uv,
        mesh.vertex_normals,
        outputs,
        texture_size,
        chunk_size,
        preserve_normals=preserve_normals,
    )


def bake_glb_on_atlas(
    model,
    planes,
    vertices,
    faces,
    uv,
    normals,
    outputs,
    texture_size,
    chunk_size,
    *,
    preserve_normals=False,
):
    uv = uv.astype(np.float32)
    maps, covered = bake_material(
        model, planes, vertices, faces, uv, texture_size, chunk_size
    )
    if not outputs or maps.shape[-1] != 7 * len(outputs):
        raise ValueError("each GLB output requires seven material channels")
    for output, channels in zip(
        outputs, np.split(maps, len(outputs), axis=-1), strict=True
    ):
        write_glb(
            output,
            vertices,
            faces,
            uv,
            normals,
            channels,
            covered,
            preserve_normals=preserve_normals,
        )


def write_glb(
    output, vertices, faces, uv, normals, maps, covered, *, preserve_normals=False
):
    alpha = maps[..., 5].copy()
    transparent = bool((alpha[covered] < 0.95).any())
    if not transparent:
        alpha.fill(1)
    rgb = linear_to_srgb(maps[..., :3])
    base_color = Image.fromarray(byte_texture(np.dstack((rgb, alpha))))
    metallic_roughness = Image.fromarray(
        byte_texture(
            np.dstack(
                (
                    np.ones_like(alpha),
                    maps[..., 3],
                    maps[..., 4],
                )
            )
        )
    )
    transmission = None
    if (maps[..., 6][covered] > 0.02).any():
        transmission = Image.fromarray(byte_texture(maps[..., 6]))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=base_color,
        metallicRoughnessTexture=metallic_roughness,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="BLEND" if transparent else "OPAQUE",
        doubleSided=True,
        occlusionTexture=transmission,
    )
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=normals,
        visual=trimesh.visual.texture.TextureVisuals(uv=uv, material=material),
        process=False,
    )

    def attach_transmission(tree):
        if transmission is None:
            return
        definition = tree["materials"][0]
        # Trimesh writes the image and texture through the occlusion slot.
        # Move that texture reference into the transmission extension before export.
        definition["extensions"] = {
            TRANSMISSION: {
                "transmissionFactor": 1.0,
                "transmissionTexture": definition.pop("occlusionTexture"),
            }
        }
        tree.setdefault("extensionsUsed", []).append(TRANSMISSION)

    content = trimesh.exchange.gltf.export_glb(
        mesh,
        include_normals=True,
        unitize_normals=not preserve_normals,
        tree_postprocessor=attach_transmission,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, content)
