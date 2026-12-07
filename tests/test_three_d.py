import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

THREE_D_AVAILABLE = all(
    importlib.util.find_spec(package) is not None
    for package in (
        "PIL",
        "trimesh",
        "rtree",
        "scipy",
        "skimage",
        "xatlas",
    )
)


@unittest.skipUnless(THREE_D_AVAILABLE, "requires the three-d extra")
class Shiyan3DTest(unittest.TestCase):
    def test_color_queries_ignore_padded_views_and_support_text_only(self):
        from dataclasses import replace

        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens

        config = ModelConfig(
            image_size=16,
            patch_size=4,
            width=16,
            heads=4,
            image_layers=1,
            text_layers=1,
            fusion_layers=1,
            plane_tokens=2,
            plane_size=8,
            plane_channels=4,
            local_image_channels=4,
            material_rgb_residual_width=8,
            material_query_photo_width=4,
        )
        images = torch.randn(1, 2, 3, 16, 16)
        points = torch.linspace(-0.8, 0.8, 30).reshape(1, 10, 3)
        tokens = text_tokens("table", config.text_bytes)[None]
        text = torch.ones(1, dtype=torch.bool)
        for patch_albedo, patch_side in ((False, 8), (True, 8), (True, 16)):
            with self.subTest(patch_albedo=patch_albedo, patch_side=patch_side):
                model = Shiyan3D(
                    replace(
                        config,
                        material_query_patch_albedo=patch_albedo,
                        material_query_patch_side=patch_side,
                    )
                ).eval()
                with torch.inference_mode():
                    model.material_color_query.output.weight.fill_(0.25)
                    if model.material_color_query.albedo_mix is not None:
                        model.material_color_query.albedo_mix.bias.fill_(0.5)
                    present = torch.tensor([[True, False]])
                    field = model.encode(images, present, tokens, text)
                    modified = images.clone()
                    modified[:, 1].fill_(0.6)
                    changed = model.encode(modified, present, tokens, text)
                    torch.testing.assert_close(
                        model.material(field, points), model.material(changed, points)
                    )

                    empty = model.encode(images[:, :0], present[:, :0], tokens, text)
                    padded = model.encode(
                        images, torch.zeros_like(present), tokens, text
                    )
                    features = model.field_features(empty, points)
                    residual = model.material_color_query(
                        features,
                        points,
                        torch.zeros_like(points),
                        empty.material_color_memory,
                    )
                    self.assertEqual(int(residual.count_nonzero()), 0)
                    torch.testing.assert_close(
                        model.material(empty, points), model.material(padded, points)
                    )

    def test_material_residual_updates_rgb_without_changing_sdf_or_pbr(self):
        from dataclasses import replace

        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens

        config = ModelConfig(
            image_size=16,
            patch_size=4,
            width=16,
            heads=4,
            image_layers=1,
            text_layers=1,
            fusion_layers=1,
            plane_tokens=2,
            plane_size=8,
            plane_channels=4,
        )
        base = Shiyan3D(config).eval()
        images = torch.randn(1, 2, 3, 16, 16)
        present = torch.ones(1, 2, dtype=torch.bool)
        tokens = text_tokens("", config.text_bytes)[None]
        absent = torch.zeros(1, dtype=torch.bool)
        points = torch.linspace(-0.8, 0.8, 30).reshape(1, 10, 3)
        with torch.no_grad():
            original = base.encode(images, present, tokens, absent)
            material = base.material(original, points)
            sdf = base.sdf(original, points)

        variants = {
            "material_plane_residual": replace(config, material_residual_side=4),
            "material_rgb_residual": replace(config, material_rgb_residual_width=16),
        }
        for name, settings in variants.items():
            with self.subTest(residual=name):
                candidate = Shiyan3D(settings).eval().requires_grad_(False)
                residual = getattr(candidate, name).requires_grad_(True)
                missing, unexpected = candidate.load_state_dict(
                    base.state_dict(), strict=False
                )
                self.assertEqual(
                    set(missing), {f"{name}.{key}" for key in residual.state_dict()}
                )
                self.assertFalse(unexpected)
                with torch.no_grad():
                    field = candidate.encode(images, present, tokens, absent)
                    torch.testing.assert_close(
                        candidate.material(field, points), material, rtol=0, atol=0
                    )
                optimizer = torch.optim.SGD(residual.parameters(), lr=0.1)
                candidate.material(field, points)[..., :3].mean().backward()
                self.assertGreater(residual[-1].weight.grad.abs().max().item(), 0)
                optimizer.step()
                predicted = candidate.material(field, points)
                self.assertFalse(torch.equal(predicted[..., :3], material[..., :3]))
                torch.testing.assert_close(
                    predicted[..., 3:], material[..., 3:], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    candidate.sdf(field, points), sdf, rtol=0, atol=0
                )
                restored = Shiyan3D(settings).eval()
                restored.load_state_dict(candidate.state_dict(), strict=True)
                torch.testing.assert_close(
                    restored.material(field, points), predicted, rtol=0, atol=0
                )

    def test_rebake_retains_archived_vertex_normals(self):
        import numpy as np
        import torch
        import trimesh

        from shiyan.three_d.export import rebake_glb_variants, write_glb

        class MaterialField:
            def material(self, _planes, points):
                values = points.new_ones((*points.shape[:2], 7))
                values[..., :3] = 0.25
                values[..., 6] = 0
                return values

        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]])
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        normals = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        texture = np.ones((32, 32, 7), dtype=np.float32)
        texture[..., 6] = 0
        with tempfile.TemporaryDirectory() as tmp:
            original, rebaked = (Path(tmp) / name for name in ("source.glb", "new.glb"))
            write_glb(
                original,
                positions,
                faces,
                uv,
                normals,
                texture,
                np.ones((32, 32), bool),
            )
            rebake_glb_variants(
                MaterialField(), torch.empty(0), original, (rebaked,), texture_size=32
            )
            old, new = (
                next(iter(trimesh.load_scene(path, process=False).geometry.values()))
                for path in (original, rebaked)
            )
            np.testing.assert_array_equal(new.vertex_normals, old.vertex_normals)
            np.testing.assert_array_equal(new.vertices, old.vertices)
            np.testing.assert_array_equal(new.faces, old.faces)
            np.testing.assert_array_equal(new.visual.uv, old.visual.uv)
            self.assertNotEqual(
                old.visual.material.baseColorTexture.tobytes(),
                new.visual.material.baseColorTexture.tobytes(),
            )

    def test_closed_glb_export_rejects_an_open_uv_atlas(self):
        import numpy as np
        import trimesh

        from shiyan.three_d.export import export_glb_variants

        source = trimesh.creation.icosphere(subdivisions=0)
        self.assertTrue(source.is_watertight)
        atlas = (
            np.arange(len(source.vertices)),
            source.faces[:-1],
            np.zeros((len(source.vertices), 2)),
        )
        with (
            patch("shiyan.three_d.export.atlas_coordinates", return_value=atlas),
            patch("shiyan.three_d.export.bake_glb_on_atlas") as bake,
        ):
            with self.assertRaisesRegex(ValueError, "does not retain a closed GLB"):
                export_glb_variants(None, None, source, (), require_closed_surface=True)
            bake.assert_not_called()

    def test_learned_mesh_uses_decoder_detail_in_world_coordinates(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            sample_deformed_tetrahedra,
        )

        head = TetrahedralMeshHead()
        volume = torch.zeros(1, 1, 4, 4, 4)
        detail = torch.full((1, 1, 8, 8, 8), 0.15, requires_grad=True)
        point = torch.zeros(1, 1, 3)
        before = sample_deformed_tetrahedra(*head.refined_lattice(volume, 8), point)
        after = sample_deformed_tetrahedra(
            *head.refined_lattice(volume, 8, detail=detail), point
        )
        torch.testing.assert_close(after - before, torch.full_like(before, 0.15))
        after.sum().backward()
        self.assertIsNotNone(detail.grad)
        torch.testing.assert_close(detail.grad.sum(), torch.tensor(1.0))

    def test_tetrahedral_surface_survives_obj_roundtrip_at_lattice_corners(self):
        from io import StringIO

        import torch
        import trimesh

        from shiyan.three_d.assets import weld_solid
        from shiyan.three_d.mesh_head import TetrahedralMeshHead

        axis = torch.linspace(-1, 1, 9)
        coordinates = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
        volume = (0.5 - coordinates.norm(dim=-1))[None, None]
        with torch.inference_mode():
            vertices, faces = TetrahedralMeshHead()(volume)[0]
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        self.assertTrue((mesh.area_faces > 0).all())
        obj = trimesh.exchange.obj.export_obj(mesh, include_normals=True)
        readback = trimesh.load_mesh(StringIO(obj), file_type="obj", process=False)
        self.assertTrue(weld_solid(readback).is_watertight)

    def test_thin_axis_bounds_restore_world_coordinates_after_checkpoint_load(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            extract_learned_mesh,
            mesh_head_from_checkpoint,
            predicted_mesh_bounds,
        )

        axis = torch.linspace(-1, 1, 32)
        x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
        volume = (
            20
            * torch.minimum(
                torch.minimum(0.65 - x.abs(), 0.55 - y.abs()), 0.08 - (z - 0.25).abs()
            )[None, None]
        )
        weights = TetrahedralMeshHead().state_dict()
        legacy = mesh_head_from_checkpoint({"mesh_head": weights})
        head = mesh_head_from_checkpoint(
            {"mesh_head": weights, "mesh_thin_axis_bounds": True}
        )
        original_bounds = predicted_mesh_bounds(volume)
        torch.testing.assert_close(legacy.mesh_bounds(volume), original_bounds)
        bounds = head.mesh_bounds(volume)
        torch.testing.assert_close(
            bounds[0, :, :2], torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
        )
        self.assertLess(float(bounds[0, 1, 2] - bounds[0, 0, 2]), 0.7)
        self.assertLessEqual(float(bounds[0, 0, 2]), float(original_bounds[0, 0, 2]))
        self.assertGreaterEqual(float(bounds[0, 1, 2]), float(original_bounds[0, 1, 2]))
        with torch.inference_mode():
            vertices, faces = extract_learned_mesh(head, volume, 24, compact=True)
        self.assertGreater(len(faces), 0)
        self.assertGreater(float(vertices[:, 2].amin()), 0.12)
        self.assertLess(float(vertices[:, 2].amax()), 0.38)

    def test_mesh_reload_preserves_the_saved_displacement_resolution(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        volume = torch.zeros(1, 1, 12, 12, 12)
        weights = TetrahedralMeshHead().state_dict()
        old_style = {"mesh_head": weights}
        configured = {**old_style, "mesh_coarse_displacement": True}

        _, legacy = mesh_head_from_checkpoint(old_style).refined_lattice(volume)
        _, restored = mesh_head_from_checkpoint(configured).refined_lattice(volume)
        _, overridden = mesh_head_from_checkpoint(
            configured, coarse_displacement=False
        ).refined_lattice(volume)
        self.assertEqual(legacy.shape[-3:], (12, 12, 12))
        self.assertEqual(restored.shape[-3:], (6, 6, 6))
        torch.testing.assert_close(overridden, legacy, rtol=0, atol=0)

    def test_mesh_surface_offset_uses_world_distance_in_compact_bounds(self):
        import torch

        from shiyan.three_d.mesh_head import shift_mesh_surface

        bounds = torch.tensor([[[-0.2, -0.9, -0.9], [0.2, 0.9, 0.9]]])
        x = torch.linspace(-0.2, 0.2, 21)
        slopes = [100, 400]
        for slope in slopes:
            with self.subTest(slope=slope):
                field = (slope * x)[None, :, None, None].expand(1, 21, 3, 3)
                shifted = shift_mesh_surface(field, 0.002, bounds)
                torch.testing.assert_close(
                    shifted, field - slope * 0.002, atol=5e-5, rtol=0
                )

    def test_learned_surface_offset_starts_with_identical_lattice(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        torch.manual_seed(92)
        source = TetrahedralMeshHead()
        weights = {"mesh_head": source.state_dict()}
        head = mesh_head_from_checkpoint(weights, surface_offset_basis=(2, 8))
        volume = torch.randn(1, 1, 8, 8, 8)
        fields, displacement = head.refined_lattice(volume)
        original_fields, original_displacement = source.refined_lattice(volume)
        torch.testing.assert_close(fields, original_fields, atol=0, rtol=0)
        torch.testing.assert_close(displacement, original_displacement, atol=0, rtol=0)
        fields.mean().backward()
        self.assertGreater(head.surface_offset_basis.basis.grad.norm().item(), 0)
        reloaded = mesh_head_from_checkpoint({"mesh_head": head.state_dict()})
        self.assertEqual(reloaded.surface_offset_basis.basis.shape, (2, 8, 8, 8))

    def test_offset_groups_keep_existing_surface_when_new_grid_is_zero(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        original = TetrahedralMeshHead(surface_offset_basis=(2, 8))
        with torch.no_grad():
            original.surface_offset_basis.basis.fill_(0.2)
        weights = original.state_dict()
        key = "surface_offset_basis.basis"
        weights[key] = torch.cat((weights[key], torch.zeros_like(weights[key])))
        projection = "surface_offset_basis.condition.2.weight"
        bias = "surface_offset_basis.condition.2.bias"
        weights[projection] = torch.cat(
            (weights[projection], torch.zeros_like(weights[projection]))
        )
        weights[bias] = torch.cat((weights[bias], torch.zeros_like(weights[bias])))
        continued = mesh_head_from_checkpoint(
            {
                "mesh_head": weights,
                "mesh_surface_offset_groups": ((2, 0.004), (2, 0.010)),
            }
        )
        volume = torch.randn(1, 1, 12, 12, 12)
        actual, _ = continued.refined_lattice(volume)
        expected, _ = original.refined_lattice(volume)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)

    def test_offset_grid_division_along_one_axis_preserves_interpolation(self):
        import torch
        from torch.nn import functional as F

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        torch.manual_seed(614)
        original = TetrahedralMeshHead(surface_offset_basis=(2, 8))
        with torch.no_grad():
            original.surface_offset_basis.basis.normal_(std=0.15)
        weights = original.state_dict()
        key = "surface_offset_basis.basis"
        weights[key] = F.interpolate(
            weights[key][None], size=(8, 8, 15), mode="trilinear", align_corners=True
        )[0]
        continued = mesh_head_from_checkpoint({"mesh_head": weights})
        volume = torch.randn(1, 1, 12, 12, 12)
        actual, _ = continued.refined_lattice(volume)
        expected, _ = original.refined_lattice(volume)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)

    def test_world_logit_residual_zero_initialization_and_checkpoint(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        original = TetrahedralMeshHead()
        volume = torch.randn(2, 1, 8, 8, 8)
        checkpoint = {
            "mesh_head": original.state_dict(),
            "mesh_world_logit_z_extent": 0.36,
        }
        continued = mesh_head_from_checkpoint(checkpoint, world_logit_basis=(1, 10))
        actual, _ = continued.refined_lattice(volume)
        expected, _ = original.refined_lattice(volume)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.square().mean().backward()
        self.assertGreater(continued.world_logit_basis.basis.grad.norm().item(), 0)
        checkpoint["mesh_head"] = continued.state_dict()
        reloaded = mesh_head_from_checkpoint(checkpoint)
        self.assertEqual(reloaded.world_logit_z_extent, 0.36)
        self.assertEqual(reloaded.world_logit_basis.basis.shape, (1, 10, 10, 10))

    def test_world_logit_surface_band_preserves_distant_field_values(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        head = TetrahedralMeshHead(world_logit_basis=(1, 5))
        volume = (100 * torch.linspace(-1, 1, 17)).view(1, 1, 17, 1, 1)
        volume = volume.expand(1, 1, 17, 17, 17)
        with torch.no_grad():
            head.world_logit_basis.basis.fill_(2)
            head.world_logit_basis.condition[-1].weight.zero_()
            head.world_logit_basis.condition[-1].bias.fill_(2)
            checkpoint = {
                "mesh_head": head.state_dict(),
                "mesh_world_logit_surface_band": 0.07,
            }
            narrowed = mesh_head_from_checkpoint(checkpoint)
            self.assertEqual(narrowed.world_logit_surface_band, 0.07)
            unrestricted, _ = head.refined_lattice(volume)
            guarded, _ = narrowed.refined_lattice(volume)
            head.world_logit_basis.basis.zero_()
            original, _ = head.refined_lattice(volume)
        torch.testing.assert_close(guarded[0, 8, 8, 8], unrestricted[0, 8, 8, 8])
        torch.testing.assert_close(guarded[0, 5, 8, 8], original[0, 5, 8, 8])
        self.assertGreater(float(unrestricted[0, 5, 8, 8] - original[0, 5, 8, 8]), 1)
        self.assertGreater(float(guarded[0, 7, 8, 8] - original[0, 7, 8, 8]), 0)
        self.assertLess(float(guarded[0, 7, 8, 8] - unrestricted[0, 7, 8, 8]), 0)

    def test_resampled_prefix_coverage_cycles_primary_views_and_angle_bands(self):
        import numpy as np

        from shiyan.three_d.data import cover_view_prefixes

        angles = np.arange(12) * 0.51
        elevations = np.linspace(-0.15, 0.52, len(angles))
        cameras = np.column_stack((angles, elevations))
        rays = np.column_stack(
            (
                np.cos(angles) * np.cos(elevations),
                np.sin(angles) * np.cos(elevations),
                np.sin(elevations),
            )
        )
        for index in (0, 1):
            first_images = []
            for visit in range(len(cameras)):
                epoch = 2 * visit + (2 if index == 0 else 1)
                views = cover_view_prefixes(np.arange(8), cameras, 42, epoch, index)
                self.assertEqual(len(set(views)), 8)
                first, second = views[:2]
                first_images.append(first)
                one = cover_view_prefixes(np.arange(1), cameras, 42, epoch, index)
                self.assertEqual(one.tolist(), [first])
                order = np.argsort(-(rays @ rays[first]))
                ranked = order[order != first]
                self.assertIn(second, np.array_split(ranked, 3)[(visit + index) % 3])
            self.assertEqual(set(first_images), set(range(len(cameras))))

        pool = np.tile(cameras, (4, 1))
        groups = [
            cover_view_prefixes(
                np.arange(8), pool, 42, 253 + 2 * visit, 1, disjoint_groups=True
            )
            for visit in range(6)
        ]
        self.assertEqual(set(np.concatenate(groups)), set(range(48)))

    def test_weld_preserves_tiny_faces_that_close_the_mesh(self):
        import trimesh

        from shiyan.three_d.assets import weld_solid

        mesh = trimesh.Trimesh(
            vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 1e-10, 0)],
            faces=[(0, 2, 4), (2, 1, 4), (1, 0, 4), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
            process=False,
        )
        self.assertTrue(mesh.is_watertight)
        self.assertFalse(mesh.nondegenerate_faces().all())
        solid = weld_solid(mesh)
        self.assertTrue(solid.is_watertight)
        self.assertEqual(len(solid.faces), len(mesh.faces))
        mesh.update_faces(mesh.nondegenerate_faces())
        self.assertFalse(weld_solid(mesh).is_watertight)

    def test_mesh_metric_offset_ignores_logit_scale_for_same_plane(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            mesh_head_from_checkpoint,
        )

        axis = torch.linspace(-1, 1, 65)
        plane = axis.view(1, 1, 65, 1, 1).expand(2, 1, 65, 9, 9)
        steepness = torch.tensor([100.0, 400.0])
        volume = plane * steepness[:, None, None, None, None]
        original = TetrahedralMeshHead()
        weights = {"mesh_head": original.state_dict()}
        augmented = mesh_head_from_checkpoint(weights, metric_offset=True)
        ref, _ = original.refined_lattice(volume)
        initial, _ = augmented.refined_lattice(volume)
        torch.testing.assert_close(initial, ref, atol=0, rtol=0)
        with torch.no_grad():
            augmented.metric_offset.bias.fill_(0.5)
        current, _ = augmented.refined_lattice(volume)
        shift = (current[:, 32, 4, 4] - ref[:, 32, 4, 4]) / steepness
        torch.testing.assert_close(shift[0], shift[1], atol=1e-7, rtol=0)
        self.assertGreater(float(shift[0].detach()), 0.002)
        self.assertLess(float(shift[0].detach()), 0.004)
        current[:, 32, 4, 4].sum().backward()
        self.assertGreater(float(augmented.metric_offset.bias.grad.abs().sum()), 0)
        reloaded = mesh_head_from_checkpoint({"mesh_head": augmented.state_dict()})
        torch.testing.assert_close(reloaded.refined_lattice(volume)[0], current)

    def test_canonical_mesh_uses_predicted_bounds_without_resampling_input(self):
        import torch

        from shiyan.three_d.mesh_head import (
            TetrahedralMeshHead,
            sample_deformed_tetrahedra,
        )

        axis = torch.linspace(-1, 1, 20)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
        volume = (6 * (0.5 - xyz.norm(dim=-1)))[None, None]
        bounds = torch.tensor([[[-0.5, -0.6, 0.2], [0.5, 0.6, 0.6]]])
        with torch.inference_mode():
            head = TetrahedralMeshHead(coarse_displacement=True)
            fields, offsets = head.refined_lattice(
                volume, bounds=bounds, input_in_bounds=True
            )
            vertices, faces = head.triangulate_lattice(fields, offsets, bounds=bounds)[
                0
            ]
            probes = torch.tensor([[[0.0, 0.0, 0.4], [0.0, 0.0, 0.54]]])
            scores = sample_deformed_tetrahedra(fields, offsets, probes, bounds=bounds)
        self.assertGreater(len(faces), 0)
        self.assertGreater(float(scores[0, 0]), 0)
        self.assertLess(float(scores[0, 1]), 0)
        self.assertAlmostEqual(float(vertices[:, 2].amin()), 0.3, delta=0.01)
        self.assertAlmostEqual(float(vertices[:, 2].amax()), 0.5, delta=0.01)

    def test_refined_marching_mesh_bounds_coarse_displacements(self):
        from types import SimpleNamespace

        import numpy as np
        import torch
        from torch.nn import functional as F

        from shiyan.three_d.export import extract_refined_marching_mesh

        shape = (13, 17, 21)
        axes = [torch.linspace(-1, 1, side) for side in shape]
        xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"))
        fields = (0.61 - xyz.norm(dim=0))[None]
        coarse = torch.randn(1, 3, 4, 5, 6, generator=torch.Generator().manual_seed(2))
        spacing = torch.tensor([2 / (side - 1) for side in shape]).view(1, 3, 1, 1, 1)
        dense = F.interpolate(coarse, shape, mode="trilinear", align_corners=True)
        dense = dense.tanh() * (0.15 * spacing)

        def export(offsets):
            head = SimpleNamespace(
                refined_lattice=lambda *args, **kwargs: (fields, offsets)
            )
            return extract_refined_marching_mesh(head, None, shape)

        dense_vertices, dense_faces = export(dense)
        vertices, faces = export(coarse)
        np.testing.assert_array_equal(faces, dense_faces)
        np.testing.assert_allclose(vertices, dense_vertices, atol=2e-7, rtol=0)

    def test_ambiguous_containment_retries_use_the_same_directions(self):
        from types import SimpleNamespace

        import numpy as np

        from shiyan.three_d.assets import stable_mesh_contains

        calls = []

        def intersect(origins, directions, multiple_hits):
            self.assertTrue(multiple_hits)
            calls.append(directions.copy())
            hits = np.array([0, 1, 2, 3, 3] if len(origins) == 4 else [0, 1])
            return np.empty((len(hits), 3)), hits, np.zeros(len(hits), dtype=int)

        mesh = SimpleNamespace(
            bounds=np.array([[-1, -1, -1], [1, 1, 1]]),
            ray=SimpleNamespace(intersects_location=intersect),
        )
        points = np.array([[0, 0, 0], [0.1, 0.2, 0.3], [2, 0, 0]])
        for _ in range(2):
            np.testing.assert_array_equal(
                stable_mesh_contains(mesh, points), [True, True, False]
            )
        self.assertEqual([len(x) for x in calls], [4, 2, 4, 2])
        np.testing.assert_array_equal(calls[1], calls[3])
        self.assertFalse(np.allclose(calls[0][0], calls[1][0]))

    def test_local_image_features_use_the_renderer_camera_and_receive_gradients(self):
        from dataclasses import replace

        import torch

        from shiyan.three_d.camera import camera_targets, project_points
        from shiyan.three_d.model import ModelConfig, Shiyan3D
        from shiyan.three_d.train import batch_losses

        cameras = camera_targets(
            torch.tensor([[[0.0, 0.0, 2.7, 0.0, 0.0, 0.0]]]),
            torch.tensor([[[16.0, 16.0]]]),
        )
        points = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.27]]])
        xy, valid = project_points(points, cameras)
        torch.testing.assert_close(xy, torch.tensor([[[[0.0, 0.0], [-2 / 9, 0.0]]]]))
        self.assertTrue(valid.all().item())
        config = ModelConfig(
            image_size=16,
            width=16,
            heads=4,
            image_layers=1,
            text_layers=1,
            fusion_layers=1,
            plane_tokens=2,
            plane_size=8,
            plane_channels=4,
            local_image_channels=4,
        )
        model = Shiyan3D(config)
        batch = {
            "images": torch.randn(1, 1, 3, 16, 16),
            "image_present": torch.tensor([[True]]),
            "tokens": torch.zeros(1, config.text_bytes, dtype=torch.long),
            "text_present": torch.tensor([False]),
            "view_cameras": cameras,
            "points": points,
            "surface": points,
            "sdf": torch.tensor([[-0.05, 0.05]]),
            "material": torch.ones(1, 2, 7),
        }
        losses, _, _ = batch_losses(
            model, batch, torch.device("cpu"), camera_teacher_ratio=1
        )
        losses.mean().backward()
        self.assertGreater(model.pixel_encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.camera_head[-1].weight.grad.abs().sum().item(), 0)
        depth_model = Shiyan3D(replace(config, depth_conditioning=True))
        target_depth = torch.zeros(1, 1, 4, 4)
        target_depth[:, :, 1:3, 1:3] = 2.1
        batch["view_depths"] = target_depth
        losses, _, _ = batch_losses(
            depth_model, batch, torch.device("cpu"), camera_teacher_ratio=1
        )
        losses.mean().backward()
        self.assertGreater(
            depth_model.depth_decoder[-1].weight.grad.abs().sum().item(), 0
        )

    def test_image_grid_reaches_the_sdf_in_xyz_order_and_masks_missing_views(self):
        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D

        model = Shiyan3D(
            ModelConfig(
                image_size=16,
                width=16,
                heads=4,
                image_layers=1,
                text_layers=1,
                fusion_layers=1,
                plane_tokens=2,
                plane_size=8,
                plane_channels=4,
                view_shape_points=8,
                shape_lift_resolution=2,
            )
        )
        latent = torch.zeros(1, 3, 4, 8, 8)
        logits = torch.tensor([[[5.0] * 4 + [-5.0] * 4, [100.0] * 8]])
        field = model.lift_view_shapes(latent, logits, torch.tensor([[True, False]]))
        points = torch.tensor([[[-1.0, 0, 0], [1.0, 0, 0]]])
        torch.testing.assert_close(
            model.sdf(field, points), torch.tensor([[-0.1, 0.1]])
        )
        self.assertEqual(model.material(field, points).shape, (1, 2, 7))

    def test_view_shape_token_is_supervised_without_changing_inference_output(self):
        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D

        model = Shiyan3D(
            ModelConfig(
                image_size=16,
                width=16,
                heads=4,
                image_layers=1,
                text_layers=1,
                fusion_layers=1,
                plane_tokens=2,
                plane_size=8,
                plane_channels=4,
                view_shape_points=5,
            )
        )
        conditions = (
            torch.randn(1, 2, 3, 16, 16),
            torch.tensor([[True, False]]),
            torch.zeros(1, model.config.text_bytes, dtype=torch.long),
            torch.tensor([False]),
        )
        planes, logits = model.encode(*conditions, return_view_shape=True)
        self.assertEqual(logits.shape, (1, 2, 5))
        torch.testing.assert_close(planes, model.encode(*conditions))
        logits[:, 0].square().mean().backward()
        self.assertGreater(model.view_shape_query.grad.abs().sum().item(), 0)
        self.assertGreater(model.patch_embed.weight.grad.abs().sum().item(), 0)

    def test_silhouette_supervision_uses_the_matching_view_and_ignores_padding(self):
        import torch

        from shiyan.three_d.train import ray_silhouette_loss

        foreground = torch.tensor([[[True, False], [False, True]]])
        present = torch.tensor([[True, False]])
        correct = torch.tensor([[[[0.1, -0.1], [0.2, 0.1]], [[0.1, 0.1], [0.1, 0.1]]]])
        swapped = correct.flip(2)
        self.assertLess(
            ray_silhouette_loss(correct, foreground, present).item(),
            ray_silhouette_loss(swapped, foreground, present).item(),
        )
        correct[:, 1] = -4
        torch.testing.assert_close(
            ray_silhouette_loss(correct, foreground, present),
            ray_silhouette_loss(correct[:, :1], foreground[:, :1], present[:, :1]),
        )

    def test_anchor_occupancy_prefers_different_shapes_at_the_same_coordinates(self):
        import torch

        from shiyan.three_d.train import anchor_occupancy_loss, shape_contrast_loss

        occupied = torch.tensor([[True, False, False], [False, True, False]])
        correct = torch.where(occupied, -0.12, 0.12)
        shared = correct[:1].expand_as(correct)
        self.assertLess(
            anchor_occupancy_loss(correct, occupied).mean().item(),
            anchor_occupancy_loss(shared, occupied).mean().item(),
        )
        self.assertLess(
            shape_contrast_loss(correct, occupied).mean().item(),
            shape_contrast_loss(shared, occupied).mean().item(),
        )
        self.assertTrue((shape_contrast_loss(correct[:1], occupied[:1]) == 0).all())
        self.assertTrue(
            torch.isfinite(
                anchor_occupancy_loss(correct, torch.zeros_like(occupied))
            ).all()
        )

    def test_resize_convolution_preserves_a_spatially_constant_feature(self):
        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D

        model = Shiyan3D(
            ModelConfig(
                width=16,
                heads=4,
                image_layers=1,
                text_layers=1,
                fusion_layers=1,
                plane_tokens=2,
                plane_size=8,
                plane_channels=4,
                plane_upsampling="resize_conv",
            )
        )
        planes = model.plane_upsampler(torch.ones(1, 4, 2, 2))
        self.assertEqual(planes.shape, (1, 4, 8, 8))
        torch.testing.assert_close(planes, planes[:, :, :1, :1].expand_as(planes))
        planes.square().mean().backward()
        self.assertGreater(model.plane_upsampler[1].weight.grad.abs().sum().item(), 0)

    def test_surface_supervision_prefers_the_correct_signed_surface(self):
        import torch

        from shiyan.three_d.train import balanced_side_mean, batch_losses

        class SphereField:
            def __init__(self, radius):
                self.radius = radius

            def encode(self, *args):
                return None

            def sdf(self, planes, points):
                return points.norm(dim=-1) - self.radius

            def material(self, planes, points):
                return points.new_full((*points.shape[:-1], 7), 0.5)

        points = torch.tensor([[[0.25, 0, 0], [0.55, 0, 0], [0.60, 0, 0]]])
        batch = {
            "images": torch.empty(1),
            "image_present": torch.empty(1),
            "tokens": torch.empty(1),
            "text_present": torch.empty(1),
            "points": points,
            "surface": torch.tensor([[[0.5, 0, 0]]]),
            "sdf": points.norm(dim=-1) - 0.5,
            "material": torch.full((1, 1, 7), 0.5),
        }
        options = {"device": torch.device("cpu"), "surface_supervision": True}
        correct, *_ = batch_losses(SphereField(0.5), batch, **options)
        empty, *_ = batch_losses(SphereField(-0.1), batch, **options)
        self.assertLess(correct.item(), empty.item())
        values = torch.tensor([[4.0, 2.0, 2.0, 2.0]])
        inside = torch.tensor([[True, False, False, False]])
        self.assertEqual(balanced_side_mean(values, ~inside, inside).item(), 3.0)
        empty_mask = torch.zeros_like(inside)
        self.assertEqual(balanced_side_mean(values, ~inside, empty_mask).item(), 2.0)

    def test_inference_and_training_fit_small_rectangular_images_identically(self):
        import numpy as np
        import torch
        from PIL import Image

        from shiyan.three_d.camera import image_viewport
        from shiyan.three_d.data import fit_image, image_tensor, read_image

        source = Image.new("RGB", (32, 16), "red")
        fitting = np.asarray(fit_image(source, 64))
        self.assertTrue((fitting[16:48] == [255, 0, 0]).all())
        viewport = image_viewport(image_tensor(fitting)[None])[0, 0]
        self.assertEqual(viewport[:4].sum().item(), 0)
        self.assertEqual(viewport[4:12].sum().item(), 128)
        self.assertEqual(viewport[12:].sum().item(), 0)
        self.assertTrue((fitting[:16] == 150).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            source.save(path)
            torch.testing.assert_close(read_image(path, 64), image_tensor(fitting))

    def test_shared_architecture_accepts_padded_condition_tokens(self):
        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens

        model = Shiyan3D(
            ModelConfig(
                image_size=16,
                width=16,
                heads=4,
                image_layers=1,
                fusion_layers=2,
                plane_tokens=2,
                plane_size=8,
                plane_channels=4,
                architecture="shared",
                condition_reads=2,
            )
        )
        tokens = torch.randn(1, 3, 16, requires_grad=True)
        padding = torch.tensor([[False, False, True]])
        planes = model.decode_tokens(tokens, padding)
        self.assertEqual(planes.shape, (1, 3, 4, 8, 8))
        points = torch.zeros(1, 5, 3)
        outputs = (
            model.sdf(planes, points).mean() + model.material(planes, points).mean()
        )
        outputs.backward()
        self.assertGreater(tokens.grad[:, :2].abs().sum().item(), 0)
        self.assertEqual(tokens.grad[:, 2].abs().sum().item(), 0)
        self.assertGreater(model.field[0].weight.grad.abs().sum().item(), 0)

        model.zero_grad()
        conditioned = model.encode(
            torch.randn(2, 1, 3, 16, 16),
            torch.tensor([[True], [False]]),
            torch.stack(
                [text_tokens(text, model.config.text_bytes) for text in ("", "圆桌")]
            ),
            torch.tensor([False, True]),
        )
        conditioned.square().mean().backward()
        for adapter in (model.patch_embed, model.byte_embed):
            self.assertGreater(adapter.weight.grad.abs().sum().item(), 0)
        shared_weights = model.input_encoder.layers[0].self_attn.in_proj_weight
        self.assertGreater(shared_weights.grad.abs().sum().item(), 0)

    def test_conditioning_modes_receive_gradients_and_mask_unused_inputs(self):
        import torch

        from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens
        from shiyan.three_d.train import batch_losses

        torch.manual_seed(4)
        config = ModelConfig(
            image_size=16,
            patch_size=8,
            text_bytes=16,
            width=16,
            heads=4,
            image_layers=1,
            text_layers=1,
            fusion_layers=1,
            plane_tokens=2,
            plane_size=8,
            plane_channels=4,
        )
        model = Shiyan3D(config)
        batch = {
            "images": torch.randn(3, 2, 3, 16, 16),
            "image_present": torch.tensor(
                [[True, False], [False, False], [True, True]]
            ),
            "tokens": torch.stack(
                [
                    text_tokens("", 16),
                    text_tokens("红色盒子", 16),
                    text_tokens("绿色球体", 16),
                ]
            ),
            "text_present": torch.tensor([False, True, True]),
            "points": torch.randn(3, 12, 3).clamp(-1, 1),
            "sdf": torch.rand(3, 12) - 0.5,
            "surface": torch.randn(3, 12, 3).clamp(-1, 1),
            "material": torch.rand(3, 12, 7),
        }
        with patch(
            "shiyan.three_d.model.F.interpolate",
            side_effect=AssertionError("learned triplanes must skip fixed resizing"),
        ):
            losses, _, _ = batch_losses(
                model,
                batch,
                torch.device("cpu"),
                regularize_geometry=True,
                full_sdf_weight=0.75,
            )
        self.assertTrue(torch.isfinite(losses).all().item())
        losses.mean().backward()
        for weight in (
            model.patch_embed.weight,
            model.byte_embed.weight,
            model.plane_queries,
            model.plane_upsampler[0][0].weight,
            model.sdf_head[-1].weight,
            model.material_head[-1].weight,
        ):
            self.assertGreater(weight.grad.abs().sum().item(), 0)

        images = batch["images"].clone()
        images[~batch["image_present"]] = 100
        tokens = batch["tokens"].clone()
        tokens[0] = text_tokens("ignored", 16)
        with torch.no_grad():
            original = model.encode(
                batch["images"],
                batch["image_present"],
                batch["tokens"],
                batch["text_present"],
            )
            changed = model.encode(
                images, batch["image_present"], tokens, batch["text_present"]
            )
            self.assertTrue(torch.allclose(original, changed))
            tokens[1] = text_tokens("蓝色盒子", 16)
            changed = model.encode(
                images, batch["image_present"], tokens, batch["text_present"]
            )
            self.assertFalse(torch.allclose(original[1], changed[1]))
            self.assertTrue(torch.allclose(original[[0, 2]], changed[[0, 2]]))

    def test_legacy_checkpoint_keeps_its_bilinear_decoder(self):
        from dataclasses import asdict

        import torch

        from shiyan.three_d.checkpoint import load_checkpoint, save_checkpoint
        from shiyan.three_d.model import ModelConfig, Shiyan3D

        config = ModelConfig(
            image_size=16,
            patch_size=8,
            text_bytes=16,
            width=16,
            heads=4,
            image_layers=1,
            text_layers=1,
            fusion_layers=1,
            plane_tokens=2,
            plane_size=10,
            plane_channels=4,
            plane_upsampling="bilinear",
        )
        old_config = asdict(config)
        del old_config["plane_upsampling"]
        original = Shiyan3D(config).eval()
        sample = (
            torch.randn(1, 1, 3, 16, 16),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 16, dtype=torch.long),
            torch.zeros(1, dtype=torch.bool),
        )
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            path = Path(directory) / "checkpoint.pt"
            torch.save(
                {"version": 1, "config": old_config, "model": original.state_dict()},
                path,
            )
            loaded = load_checkpoint(path)
            self.assertEqual(loaded["config"]["plane_upsampling"], "bilinear")
            restored = Shiyan3D(ModelConfig(**loaded["config"])).eval()
            restored.load_state_dict(loaded["model"], strict=True)
            torch.testing.assert_close(
                restored.encode(*sample), original.encode(*sample)
            )
            save_checkpoint(path, loaded)
            self.assertEqual(load_checkpoint(path)["version"], 2)
            self.assertEqual(load_checkpoint(path)["config"], asdict(config))

    def test_render_pool_and_repeated_asset_sampling(self):
        import numpy as np
        import torch

        from shiyan.three_d.data import TrainingDataset, make_demo, prepare_dataset
        from shiyan.three_d.model import ModelConfig

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = make_demo(root / "source")
            prepare_dataset(
                source,
                root / "data",
                32,
                8,
                24,
                0.1,
                42,
                0,
                False,
                render_min_size=16,
                vary_camera=True,
                vary_aspect=True,
            )
            config = ModelConfig(image_size=32)
            args = (root / "data", "train", config, 8, 12, ("image",), 42)
            training = TrainingDataset(*args, samples_per_asset=12)
            validation = TrainingDataset(
                root / "data", "val", config, 8, 12, ("image",), 43
            )
            self.assertEqual(len(training), 36)
            self.assertEqual(len(validation), 1)
            row, _ = training.records[0]
            with np.load(training.path / row["file"], allow_pickle=False) as cached:
                self.assertEqual(cached["images"].shape, (8, 32, 32, 3))
                self.assertGreater(len(set(cached["view_sizes"])), 1)
                self.assertGreater(np.ptp(cached["view_cameras"][:, 2]), 0)
                dimensions = cached["view_dimensions"]
                self.assertTrue((dimensions[:, 0] > dimensions[:, 1]).any())
                self.assertTrue((dimensions[:, 0] < dimensions[:, 1]).any())
                self.assertTrue((dimensions[:, 0] == dimensions[:, 1]).any())
                portrait = np.flatnonzero(dimensions[:, 0] < dimensions[:, 1])[0]
                self.assertTrue((cached["images"][portrait, :, 0] == 150).all())
            items = [training[index] for index in range(12)]
            sizes = {int(item["image_present"].sum()) for item in items}
            self.assertGreater(len(sizes), 1)
            self.assertTrue(all(1 <= count <= 8 for count in sizes))
            self.assertFalse(torch.equal(items[0]["points"], items[1]["points"]))
            self.assertTrue(torch.equal(items[0]["images"], training[0]["images"]))

            training.fixed_view_epoch = 0
            training.epoch = 1
            fixed_views = training[0]
            self.assertTrue(torch.equal(items[0]["images"], fixed_views["images"]))
            self.assertTrue(
                torch.equal(items[0]["image_present"], fixed_views["image_present"])
            )
            self.assertFalse(torch.equal(items[0]["points"], fixed_views["points"]))

    def test_exported_glb_round_trips_geometry_and_pbr_textures(self):
        import numpy as np
        import torch
        import trimesh

        from shiyan.three_d.assets import Asset, TRANSMISSION, read_glb
        from shiyan.three_d.export import export_asset

        class Sphere:
            @staticmethod
            def sdf(planes, points):
                return points.norm(dim=-1) - 0.55

            @staticmethod
            def material(planes, points):
                rgba = points.new_tensor([0.7, 0.2, 0.1, 0.31, 0.65, 1.0, 0.42])
                return rgba.expand(*points.shape[:2], len(rgba)).clone()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.glb"
            export_asset(
                Sphere(),
                torch.empty(1),
                path,
                resolution=20,
                texture_size=128,
                chunk_size=1024,
            )
            raw, _ = read_glb(path)
            material = raw["materials"][0]
            self.assertIn("baseColorTexture", material["pbrMetallicRoughness"])
            self.assertIn("metallicRoughnessTexture", material["pbrMetallicRoughness"])
            self.assertIn("transmissionTexture", material["extensions"][TRANSMISSION])
            mesh = trimesh.load_scene(path).to_geometry()
            self.assertGreater(mesh.volume, 0)
            self.assertGreater(len(mesh.faces), 100)
            obj_path = path.with_suffix(".obj")
            export_asset(
                Sphere(), torch.empty(1), obj_path, resolution=20, chunk_size=1024
            )
            obj_mesh = trimesh.load_scene(obj_path).to_geometry()
            self.assertEqual(len(obj_mesh.faces), len(mesh.faces))
            self.assertTrue(obj_mesh.is_watertight)
            self.assertEqual(obj_mesh.visual.kind, "vertex")

            asset = Asset(path)
            rng = np.random.default_rng(42)
            targets = asset.targets(96, rng)
            measured = np.median(targets["material"], axis=0)
            np.testing.assert_allclose(
                measured, [0.7, 0.2, 0.1, 0.31, 0.65, 1.0, 0.42], atol=0.02
            )
            self.assertTrue((targets["sdf"] < 0).any() and (targets["sdf"] > 0).any())
            image = asset.render(24, 0.2, 0.2, rng)
            self.assertEqual(image.shape, (24, 24, 3))
            self.assertGreater(np.unique(image.reshape(-1, 3), axis=0).shape[0], 1)


if __name__ == "__main__":
    unittest.main()
