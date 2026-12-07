"""GLB material sampling and a small CPU renderer for training data."""

import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import trimesh

from . import ASSET_RADIUS


TRANSMISSION = "KHR_materials_transmission"
CONTAINMENT_METHOD = "deterministic-bidirectional-rays-v1"
CONTAINMENT_DIRECTIONS = (
    (0.4395064455, 0.617598629942, 0.652231566745),
    (0.372471, -0.514128, 0.772133),
    (-0.732843, 0.201481, 0.649837),
)


def stable_mesh_contains(mesh, points):
    """Use fixed fallback directions when forward and backward parity disagree."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("containment points must have shape (N, 3)")
    inside = np.zeros(len(points), dtype=bool)
    pending = np.flatnonzero(trimesh.bounds.contains(mesh.bounds, points))
    for direction in CONTAINMENT_DIRECTIONS:
        if not len(pending):
            break
        origins = points[pending]
        direction = np.asarray(direction)
        rays = np.broadcast_to(direction / np.linalg.norm(direction), origins.shape)
        _, rays_hit, _ = mesh.ray.intersects_location(
            np.concatenate((origins, origins)),
            np.concatenate((rays, -rays)),
            multiple_hits=True,
        )
        if not len(rays_hit):
            break
        counts = np.bincount(rays_hit, minlength=2 * len(pending)).reshape(2, -1)
        first, opposite = counts % 2 == 1
        agree = first == opposite
        inside[pending[agree]] = first[agree]
        pending = pending[~agree & (counts != 0).all(axis=0)]
    return inside


def weld_solid(mesh):
    solid = mesh.copy()
    solid.merge_vertices(merge_tex=True, merge_norm=True)
    unique = solid.unique_faces()
    keep = unique & solid.nondegenerate_faces()
    if keep.all():
        solid.remove_unreferenced_vertices()
        return solid
    cleaned = solid.copy()
    cleaned.update_faces(keep)
    cleaned.remove_unreferenced_vertices()
    if cleaned.is_watertight:
        return cleaned
    # Keep tiny nonzero-area triangles if their removal opens a closed surface.
    solid.update_faces(unique & (solid.area_faces > 0))
    solid.remove_unreferenced_vertices()
    return solid if solid.is_watertight else cleaned


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def read_glb(path: Path):
    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
        if magic != b"glTF" or version != 2 or length != path.stat().st_size:
            raise ValueError("expected a GLB 2.0 file")
        chunks = {}
        while stream.tell() < length:
            size, kind = struct.unpack("<I4s", stream.read(8))
            if stream.tell() + size > length:
                raise ValueError("GLB chunk exceeds file length")
            chunks[kind] = stream.read(size)
    return json.loads(chunks[b"JSON"]), chunks.get(b"BIN\0", b"")


def pack_glb(document, blob):
    header = json.dumps(document, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 4)
    chunks = struct.pack("<I4s", len(header), b"JSON") + header
    if blob:
        blob += b"\0" * (-len(blob) % 4)
        chunks += struct.pack("<I4s", len(blob), b"BIN\0") + blob
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


@dataclass(frozen=True)
class Texture:
    pixels: np.ndarray
    binding: dict
    wrap: tuple[int, int]

    def sample(self, mesh, vertex_ids, barycentric):
        transform = self.binding.get("extensions", {}).get("KHR_texture_transform", {})
        uv_set = transform.get("texCoord", self.binding.get("texCoord", 0))
        uv = mesh.vertex_attributes.get(f"_SHIYAN_UV_{uv_set}")
        if uv is None:
            raise ValueError(f"material references a missing TEXCOORD_{uv_set}")
        uv = unit_values(uv[vertex_ids])
        uv = np.einsum("ni,nij->nj", barycentric, uv)
        if transform:
            angle = transform.get("rotation", 0)
            cosine, sine = np.cos(angle), np.sin(angle)
            uv = (uv * transform.get("scale", [1, 1])) @ np.array(
                [[cosine, sine], [-sine, cosine]]
            )
            uv += transform.get("offset", [0, 0])
        height, width = self.pixels.shape[:2]
        xy = uv * [width, height] - 0.5
        x0, y0 = np.floor(xy).astype(np.int64).T
        fx, fy = (xy - np.floor(xy)).T[:, :, None]

        def wrap(index, size, mode):
            if mode == 33071:
                return np.clip(index, 0, size - 1)
            if mode == 33648:
                return np.minimum(
                    index % (2 * size), (2 * size - 1) - index % (2 * size)
                )
            return index % size

        x0, x1 = (wrap(x0 + step, width, self.wrap[0]) for step in (0, 1))
        y0, y1 = (wrap(y0 + step, height, self.wrap[1]) for step in (0, 1))
        top = self.pixels[y0, x0] * (1 - fx) + self.pixels[y0, x1] * fx
        bottom = self.pixels[y1, x0] * (1 - fx) + self.pixels[y1, x1] * fx
        return top * (1 - fy) + bottom * fy


def unit_values(values):
    if np.issubdtype(values.dtype, np.integer):
        return values.astype(np.float32) / np.iinfo(values.dtype).max
    return values.astype(np.float32)


class Material:
    def __init__(self, definition, texture):
        pbr = definition.get("pbrMetallicRoughness", {})
        transmission = definition.get("extensions", {}).get(TRANSMISSION, {})
        self.base = np.asarray(
            pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float32
        )
        self.roughness = pbr.get("roughnessFactor", 1.0)
        self.metallic = pbr.get("metallicFactor", 1.0)
        self.transmission = transmission.get("transmissionFactor", 0.0)
        self.alpha_mode = definition.get("alphaMode", "OPAQUE")
        self.alpha_cutoff = definition.get("alphaCutoff", 0.5)
        self.color_map = texture(pbr.get("baseColorTexture"), srgb=True)
        self.pbr_map = texture(pbr.get("metallicRoughnessTexture"))
        self.transmission_map = texture(transmission.get("transmissionTexture"))

    def sample(self, mesh, face_ids, barycentric):
        count = len(face_ids)
        vertices = mesh.faces[face_ids]
        rgba = np.tile(self.base, (count, 1))
        values = np.tile(
            [self.roughness, self.metallic, 1.0, self.transmission], (count, 1)
        )
        if self.color_map is not None:
            rgba *= self.color_map.sample(mesh, vertices, barycentric)
        if (color := mesh.vertex_attributes.get("_SHIYAN_COLOR")) is not None:
            vertex_color = np.einsum(
                "ni,nij->nj", barycentric, unit_values(color[vertices])
            )
            rgba[:, : vertex_color.shape[1]] *= vertex_color
        if self.pbr_map is not None:
            values[:, :2] *= self.pbr_map.sample(mesh, vertices, barycentric)[:, [1, 2]]
        if self.alpha_mode == "MASK":
            values[:, 2] = rgba[:, 3] >= self.alpha_cutoff
        elif self.alpha_mode == "BLEND":
            values[:, 2] = rgba[:, 3]
        if self.transmission_map is not None:
            values[:, 3] *= self.transmission_map.sample(mesh, vertices, barycentric)[
                :, 0
            ]
        return np.column_stack((rgba[:, :3], values)).astype(np.float32).clip(0, 1)


class Asset:
    def __init__(self, path: Path):
        document, blob = read_glb(path)
        material_defs = document.get("materials", [])
        material_cache = {}
        image_cache = {}

        def texture(binding, srgb=False):
            if binding is None:
                return None
            definition = document["textures"][binding["index"]]
            webp = definition.get("extensions", {}).get("EXT_texture_webp", {})
            source = definition.get("source", webp.get("source"))
            if source is None:
                raise ValueError("texture has no PNG, JPEG or WebP source")
            if (source, srgb) not in image_cache:
                image = document["images"][source]
                if "bufferView" in image:
                    view = document["bufferViews"][image["bufferView"]]
                    if view["buffer"] != 0 or document["buffers"][0].get("uri"):
                        raise ValueError("texture buffer must be embedded in the GLB")
                    start = view.get("byteOffset", 0)
                    raw = blob[start : start + view["byteLength"]]
                elif image.get("uri", "").startswith("data:"):
                    raw = base64.b64decode(image["uri"].split(",", 1)[1], validate=True)
                else:
                    raise ValueError("textures must be embedded in the GLB")
                with Image.open(io.BytesIO(raw)) as picture:
                    pixels = (
                        np.asarray(picture.convert("RGBA"), dtype=np.float32) / 255.0
                    )
                if srgb:
                    pixels[..., :3] = srgb_to_linear(pixels[..., :3])
                image_cache[source, srgb] = pixels
            sampler = {}
            if "sampler" in definition:
                sampler = document["samplers"][definition["sampler"]]
            return Texture(
                image_cache[source, srgb],
                binding,
                (sampler.get("wrapS", 10497), sampler.get("wrapT", 10497)),
            )

        # Use trimesh for transforms and accessors. Carry material IDs and UV sets through
        # its loader because some glTF material extensions are outside its visual model.
        geometry = dict(document)
        geometry["materials"] = [
            {"name": str(index)} for index in range(len(material_defs))
        ]
        geometry.pop("images", None)
        if any(buffer.get("uri") for buffer in geometry.get("buffers", [])):
            raise ValueError("geometry buffers must be embedded in the GLB")
        unsupported = {
            "KHR_draco_mesh_compression",
            "EXT_meshopt_compression",
            "KHR_mesh_quantization",
        }
        if unsupported.intersection(document.get("extensionsRequired", [])):
            raise ValueError(
                "compressed or quantized geometry must be converted before preparation"
            )
        if any("sparse" in accessor for accessor in geometry.get("accessors", [])):
            raise ValueError("sparse GLB accessors must be expanded before preparation")
        for gltf_mesh in geometry.get("meshes", []):
            for primitive in gltf_mesh["primitives"]:
                if unsupported.intersection(primitive.get("extensions", {})):
                    raise ValueError(
                        "compressed geometry must be converted before preparation"
                    )
                if primitive.get("mode", 4) not in (4, 5):
                    raise ValueError("only triangle primitives are supported")
                attributes = primitive["attributes"]
                for name, accessor in list(attributes.items()):
                    if name.startswith("TEXCOORD_"):
                        attributes["_SHIYAN_UV_" + name.split("_")[-1]] = accessor
                    elif name == "COLOR_0":
                        attributes["_SHIYAN_COLOR"] = accessor
        scene = trimesh.load_scene(
            io.BytesIO(pack_glb(geometry, blob)), file_type="glb", process=False
        )
        self.parts = []
        self.materials = []
        for node in scene.graph.nodes_geometry:
            transform, name = scene.graph[node]
            mesh = scene.geometry[name].copy()
            mesh.apply_transform(transform)
            if not len(mesh.faces):
                continue
            material_id = (
                int(mesh.visual.material.name) if mesh.visual.kind == "texture" else -1
            )
            if material_id not in material_cache:
                definition = material_defs[material_id] if material_id >= 0 else {}
                material_cache[material_id] = Material(definition, texture)
            self.parts.append(mesh)
            self.materials.append(material_cache[material_id])
        if not self.parts:
            raise ValueError("GLB has no triangle geometry")
        bounds = np.stack([mesh.bounds for mesh in self.parts])
        lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        extent = np.max(hi - lo)
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("geometry has invalid bounds")
        for mesh in self.parts:
            mesh.vertices = (mesh.vertices - (lo + hi) * 0.5) * (
                2 * ASSET_RADIUS / extent
            )
        vertices = np.concatenate([mesh.vertices for mesh in self.parts])
        vertex_offsets = np.cumsum(
            [0] + [len(mesh.vertices) for mesh in self.parts[:-1]]
        )
        faces = np.concatenate(
            [mesh.faces + offset for mesh, offset in zip(self.parts, vertex_offsets)]
        )
        self.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if not np.isfinite(vertices).all() or self.mesh.area <= 0:
            raise ValueError("geometry must have finite vertices and positive area")
        self.face_offsets = np.cumsum([0] + [len(mesh.faces) for mesh in self.parts])
        self.solid = weld_solid(self.mesh)
        if not self.solid.is_watertight:
            raise ValueError(
                "mesh has no closed boundary for signed-distance supervision"
            )

    def contains(self, points):
        return stable_mesh_contains(self.solid, points)

    def materials_at(self, faces, barycentric):
        output = np.empty((len(faces), 7), dtype=np.float32)
        part_ids = np.searchsorted(self.face_offsets[1:], faces, side="right")
        for part_id in np.unique(part_ids):
            select = part_ids == part_id
            output[select] = self.materials[part_id].sample(
                self.parts[part_id],
                faces[select] - self.face_offsets[part_id],
                barycentric[select],
            )
        return output

    def targets(self, count, rng):
        face_weights = self.mesh.area_faces / self.mesh.area
        faces = rng.choice(len(face_weights), size=count, p=face_weights)
        barycentric = rng.dirichlet([1, 1, 1], size=count)
        surface = np.einsum("ni,nij->nj", barycentric, self.mesh.triangles[faces])
        material = self.materials_at(faces, barycentric)
        near_count = count * 3 // 4
        near = surface[:near_count] + rng.normal(0, 0.035, size=(near_count, 3))
        points = np.concatenate(
            (near.clip(-1, 1), rng.uniform(-1, 1, size=(count - near_count, 3)))
        )
        distances = []
        for chunk in np.array_split(points, (count + 255) // 256):
            _, unsigned, _ = trimesh.proximity.closest_point(self.solid, chunk)
            # Use ray parity for the sign so the result does not depend on face winding.
            distances.append(np.where(self.contains(chunk), -unsigned, unsigned))
        sdf = np.concatenate(distances)
        if not np.isfinite(sdf).all():
            raise ValueError("signed-distance queries returned nonfinite values")
        return dict(
            points=points.astype(np.float32),
            sdf=sdf.astype(np.float32),
            surface=surface.astype(np.float32),
            material=material,
        )

    def render(
        self,
        size,
        azimuth,
        elevation,
        rng,
        *,
        distance=2.7,
        target=None,
        height=None,
        return_lighting=False,
        recolor_base=None,
    ):
        width = size
        height = width if height is None else height
        camera = (
            np.array(
                [
                    np.cos(azimuth) * np.cos(elevation),
                    np.sin(elevation),
                    np.sin(azimuth) * np.cos(elevation),
                ]
            )
            * distance
        )
        forward = -camera if target is None else np.asarray(target) - camera
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        pitch = 0.9 / min(width, height)
        x = (np.arange(width) + 0.5 - width / 2) * pitch
        y = (np.arange(height) + 0.5 - height / 2) * pitch
        x, y = np.meshgrid(x, -y)
        direction = forward + x.reshape(-1, 1) * right + y.reshape(-1, 1) * up
        origin = np.broadcast_to(camera, direction.shape)
        background = rng.uniform(0.08, 0.85, size=3)
        color = np.tile(background, (width * height, 1))
        recolored = color.copy() if recolor_base is not None else None
        light = -forward + rng.uniform(-0.65, 0.65) * right + rng.uniform(0.1, 0.8) * up
        light /= np.linalg.norm(light)
        for start in range(0, len(direction), 512):
            end = min(start + 512, len(direction))
            # Keep all hits so alpha masks can reveal surfaces behind them.
            hit, ray, face = self.mesh.ray.intersects_location(
                origin[start:end], direction[start:end]
            )
            if not len(face):
                continue
            barycentric = trimesh.triangles.points_to_barycentric(
                self.mesh.triangles[face], hit
            )
            material = self.materials_at(face, barycentric)
            normals = self.mesh.face_normals[face]
            direct = np.clip(normals @ light, 0, 1)
            halfway = light - direction[start + ray]
            halfway /= np.linalg.norm(halfway, axis=1, keepdims=True)
            gloss = np.clip((normals * halfway).sum(axis=1), 0, 1) ** (
                2 + 62 * (1 - material[:, 3])
            )
            diffuse = 0.35 + direct[:, None] * (0.75 - 0.35 * material[:, 4:5])
            specular = gloss[:, None] * (0.05 + 0.30 * material[:, 4:5])
            rgb = material[:, :3] * diffuse + specular
            if recolored is not None:
                channels, gain = recolor_base
                variant = np.clip(material[:, channels] * gain, 0, 1)
                variant = variant * diffuse + specular
            opacity = material[:, 5] * (1 - 0.75 * material[:, 6])
            hit_distances = np.linalg.norm(hit - origin[start + ray], axis=1)
            # Composite back to front. First assign one (farthest) hit per ray at a time.
            order = np.lexsort((-hit_distances, ray))
            ray, rgb, opacity = ray[order], rgb[order], opacity[order]
            if recolored is not None:
                variant = variant[order]
            while len(ray):
                unique = np.r_[True, ray[1:] != ray[:-1]]
                indices = start + ray[unique]
                weight = opacity[unique, None]
                color[indices] = rgb[unique] * weight + color[indices] * (1 - weight)
                if recolored is not None:
                    recolored[indices] = variant[unique] * weight + recolored[
                        indices
                    ] * (1 - weight)
                    variant = variant[~unique]
                ray, rgb, opacity = ray[~unique], rgb[~unique], opacity[~unique]

        def to_image(linear):
            return (
                (linear_to_srgb(linear).reshape(height, width, 3) * 255)
                .round()
                .astype(np.uint8)
            )

        image = to_image(color)
        if recolored is not None:
            variant_image = to_image(recolored)
            return (
                (image, variant_image, light)
                if return_lighting
                else (image, variant_image)
            )
        return (image, light) if return_lighting else image
