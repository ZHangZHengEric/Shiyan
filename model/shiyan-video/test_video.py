"""Regression checks for variable grids, causal caching and video loss gradients."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from shiyan_video.model import BASE_SIZES, FRAMES, SAMPLES, VIDEO_FORMATS, VIDEO_MARKERS, BasisMotion, Block, CodecState, Config, Layer, RegionalVisualHead, ShiyanVideo, VideoSpec
from shiyan_video.training import av_losses, motion_log_prob, rank_one_log_prob


class VideoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def setUp(self):
        torch.manual_seed(7)
        self.model = ShiyanVideo(Config.small())
        self.prompt = torch.tensor([[1, 2, 3]])

    def test_cached_backbone_matches_full_causal_sequence(self):
        with torch.inference_mode():
            prefix = self.model.prefix(self.prompt, "portrait")
            history = torch.randn(1, 9, self.model.config.width)
            full, _ = self.model.backbone(torch.cat((prefix, history), dim=1))
            prefill, cache = self.model.backbone(prefix)
            chunks = [prefill]
            for tokens in history.split((1, 6, 2), dim=1):
                hidden, cache = self.model.backbone(tokens, cache)
                chunks.append(hidden)
            self.assertEqual([entry[0].size(2) for entry in cache], [13, 3, 13, 3])
            torch.testing.assert_close(torch.cat(chunks, 1), full, atol=2e-5, rtol=2e-5)
            changed, _ = self.model.backbone(torch.cat((prefix, history + 5), dim=1))
            torch.testing.assert_close(changed[:, :prefix.size(1)], prefill)

    def test_regional_visual_head_outputs_native_grids_and_decodes(self):
        model = ShiyanVideo(replace(Config.small(), visual_head="regional"))
        hidden = torch.randn(1, model.config.width, requires_grad=True)
        for aspect, grid in (("landscape", (18, 32)), ("portrait", (32, 18)), ("square", (24, 24))):
            self.assertEqual(model.grid_for(aspect), grid)
            mean = model.heads.predict_video_mean(hidden, grid)
            self.assertEqual(mean.shape, (1, *grid, model.config.video_channels))
        mean = model.heads.predict_video_mean(hidden, model.grid_for("landscape"))
        frames, _ = model.video.decode(mean, None)
        self.assertEqual(frames.shape, (1, FRAMES, 3, 288, 512))
        frames.square().mean().backward()
        self.assertTrue(hidden.grad.count_nonzero())
        regions = model.heads.regional.regions.weight.grad.reshape(8, 256, -1)
        self.assertTrue(regions.ne(0).any(dim=(1, 2)).all())

    def test_regional_visual_head_with_coarse_attention(self):
        head = RegionalVisualHead(128, 32, coarse_attention_layers=2)
        hidden = torch.randn(2, 128)
        output = head(hidden, (18, 32))
        self.assertEqual(output.shape, (2, 18, 32, 32))
        output.square().mean().backward()
        for layer in head.coarse_attention:
            self.assertTrue(layer.self_attn.in_proj_weight.grad.count_nonzero())

    def test_adaptive_resolution_restores_exact_size_and_packs_different_grids(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16,
                         flow_depth=1, adaptive_resolution=True)
        model = ShiyanVideo(config).eval()
        sound = torch.zeros(1, SAMPLES)
        missing = torch.zeros(1, dtype=torch.bool)
        clips = []
        for spec in (VideoSpec(97, 65), VideoSpec(65, 97), VideoSpec(71, 71)):
            frames = torch.rand(1, FRAMES, 3, spec.height, spec.width)
            reference, state = model.encode(frames, sound, missing, CodecState(), audio_enabled=False)
            self.assertEqual(reference.spec, spec)
            self.assertEqual(reference.video.shape[1:3], spec.grid)
            following, _ = model.encode(frames, sound, missing, state, audio_enabled=False)
            reconstructed, _, _ = model.decode(following, CodecState(), True, audio_enabled=False)
            self.assertEqual(reconstructed.shape, frames.shape)
            rendered, _ = next(model.generate(self.prompt, None, 1, reference=reference,
                                              stochastic=False, audio_enabled=False))
            self.assertEqual(rendered.shape, frames.shape)
            clips.append(reference)
        embedded = model.blocks.sequence(clips)
        for index, block in enumerate(clips):
            torch.testing.assert_close(embedded[:, index], model.blocks(block))

    def test_model_can_select_and_condition_on_a_video_spec(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16,
                         flow_depth=1, adaptive_resolution=True)
        model = ShiyanVideo(config).eval()
        spec = VideoSpec(480, 854)
        with torch.no_grad():
            model.size_classifier.bias[spec.bucket()] = 1
            model.size_projection.weight.fill_(.1)
        self.assertEqual(model.select_video_spec(self.prompt), VIDEO_FORMATS[spec.bucket()])
        explicit = model.video_prefix(self.prompt, spec)
        nominal = model.video_prefix(self.prompt, "landscape")
        torch.testing.assert_close(explicit[:, :-1], nominal[:, :-1])
        self.assertGreater((explicit[:, -1] - nominal[:, -1]).abs().sum(), 0)

    def test_flow_head_trains_and_generates_with_and_without_reference(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=32, flow_depth=1)
        model = ShiyanVideo(config)
        grid = model.grid_for("landscape")
        hidden = torch.randn(1, config.width, requires_grad=True)
        reference = torch.randn(1, *grid, config.video_channels)
        target = torch.randn_like(reference)
        predicted = model.heads.flow.training_sample(hidden, target, reference, torch.tensor([True]))
        (predicted - target).square().mean().backward()
        self.assertTrue(hidden.grad.count_nonzero())
        self.assertTrue(model.heads.flow.known_image.weight.grad.count_nonzero())
        no_audio = torch.zeros(1, dtype=torch.bool)
        block = Block(reference, torch.zeros(1, 2, config.latent), no_audio)
        for known in (None, block):
            generator = torch.Generator().manual_seed(7)
            stream = list(model.generate(self.prompt, "landscape", 2, reference=known, high_resolution=True,
                                         generator=generator, flow_steps=2, audio_enabled=False))
            self.assertEqual(len(stream), 2)
            self.assertEqual(stream[0][0].shape, (1, FRAMES, 3, 288, 512))
            self.assertTrue(torch.isfinite(stream[1][0]).all())

    def test_flow_head_conditions_on_latest_grid(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=32,
                         flow_depth=1, adaptive_resolution=True, flow_previous_grid=True)
        model = ShiyanVideo(config).eval()
        spec = VideoSpec(64, 48)
        grid = spec.grid
        sample = model.heads.flow.sample
        with patch.object(model.heads.flow, "sample", wraps=sample) as head, \
             patch.object(model, "decode", wraps=model.decode) as decode:
            list(model.generate(self.prompt, spec, 3, stochastic=False, audio_enabled=False))
        self.assertIsNone(head.call_args_list[0].kwargs["previous"])
        for step in (1, 2):
            previous = head.call_args_list[step].kwargs["previous"]
            torch.testing.assert_close(previous, decode.call_args_list[step - 1].args[0].video)
        reference = [Block(torch.randn(1, *grid, config.video_channels),
                           torch.zeros(1, 2, config.latent), torch.zeros(1, dtype=torch.bool),
                           spec=spec) for _ in range(2)]
        with patch.object(model.heads.flow, "sample", wraps=sample) as head:
            list(model.generate(self.prompt, spec, 1, reference=reference,
                                stochastic=False, audio_enabled=False))
        self.assertIs(head.call_args.kwargs["reference"], reference[0].video)
        self.assertIs(head.call_args.kwargs["previous"], reference[-1].video)

    def test_independent_reference_images_are_cached_without_priming_decoder(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=1,
                         adaptive_resolution=True, flow_previous_grid=True, flow_spatial_attention=True)
        model = ShiyanVideo(config).eval()
        output = VideoSpec(64, 48)
        images = [Block(torch.randn(1, *size.grid, config.video_channels),
                        torch.zeros(1, 2, config.latent), torch.zeros(1, dtype=torch.bool),
                        spec=size) for size in (VideoSpec(32, 48), VideoSpec(80, 32), VideoSpec(48, 48),
                                               VideoSpec(48, 64), VideoSpec(64, 32))]
        flow = model.heads.flow
        attention = flow.condition.spatial_attention
        with patch.object(attention, "prepare", wraps=attention.prepare) as prepare, \
             patch.object(flow, "sample", wraps=flow.sample) as sample, \
             patch.object(model, "decode", wraps=model.decode) as decode:
            frames = list(model.generate(self.prompt, output, 2, reference_images=images, audio_enabled=False))
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(frames[0][0].shape, (1, FRAMES, 3, 48, 64))
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(len(prepare.call_args_list[0].args[0]), 5)
        self.assertEqual(prepare.call_args_list[1].kwargs["video_start"], 0)
        self.assertIsNone(sample.call_args_list[0].kwargs["previous"])
        memory = sample.call_args_list[0].kwargs["spatial_memory"]
        next_memory = sample.call_args_list[1].kwargs["spatial_memory"]
        cells = sum(block.video.shape[1] * block.video.shape[2] for block in images)
        self.assertEqual(memory.keys.shape, (1, 4, cells, 64))
        self.assertEqual(next_memory.keys.size(2), cells + math.prod(output.grid))
        torch.testing.assert_close(memory.keys, next_memory.keys[:, :, :cells])
        self.assertTrue((next_memory.positions[cells:] == 0).all())

    def test_spatial_attention_reads_second_image_and_masks_unavailable_images(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=1,
                         flow_spatial_attention=True)
        head = ShiyanVideo(config).heads.flow
        attention = head.condition.spatial_attention
        hidden = torch.randn(2, config.width)
        first = torch.randn(1, 2, 3, config.video_channels)
        second = torch.randn(1, 3, 2, config.video_channels)
        baseline = head.context(hidden, (2, 3), None)
        memory = attention.prepare((first, second))
        torch.testing.assert_close(head.context(hidden, (2, 3), None, spatial_memory=memory), baseline)
        with torch.no_grad():
            attention.output.weight.normal_(std=0.05)
        mask = torch.tensor([False, True])
        a = head.context(hidden, (2, 3), None, mask, spatial_memory=memory)
        other = attention.prepare((first, second + 1))
        b = head.context(hidden, (2, 3), None, mask, spatial_memory=other)
        torch.testing.assert_close(a[0], baseline[0])
        torch.testing.assert_close(b[0], baseline[0])
        self.assertGreater((a[1] - b[1]).abs().max(), 0)

    def test_spatial_history_masks_current_and_future_video_grids(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=1,
                         flow_spatial_attention=True)
        head = ShiyanVideo(config).heads.flow
        attention = head.condition.spatial_attention
        with torch.no_grad():
            attention.output.weight.normal_(std=0.05)
        hidden = torch.randn(3, config.width)
        grids = [torch.randn(1, 2, 3, config.video_channels) for _ in range(2)]
        memory = attention.prepare(grids, video_start=0)
        changed = attention.prepare((grids[0], grids[1] + 2), video_start=0)
        before = torch.arange(3)
        first = head.context(hidden, (2, 3), None, spatial_memory=memory, spatial_before=before)
        second = head.context(hidden, (2, 3), None, spatial_memory=changed, spatial_before=before)
        baseline = head.context(hidden, (2, 3), None)
        torch.testing.assert_close(first[0], baseline[0])
        torch.testing.assert_close(first[:2], second[:2])
        self.assertGreater((first[2] - second[2]).abs().max(), 0)

    def test_cnn_attention_reuses_spatial_memory_at_each_flow_step(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=2,
                         flow_spatial_attention=True, flow_cnn_spatial_layer=1)
        head = ShiyanVideo(config).heads.flow
        hidden = torch.randn(1, config.width)
        reference = torch.randn(1, 2, 3, config.video_channels)
        coarse = head.condition.spatial_attention
        cnn = head.cnn_spatial_attention
        with patch.object(coarse, "prepare", wraps=coarse.prepare) as prepare, \
             patch.object(coarse, "forward", wraps=coarse.forward) as coarse_read, \
             patch.object(cnn, "forward", wraps=cnn.forward) as cnn_read:
            head.sample(hidden, (2, 3), reference=reference, steps=2, temperature=0)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(coarse_read.call_count, 1)
        self.assertEqual(cnn_read.call_count, 2)
        for call in cnn_read.call_args_list:
            self.assertIs(call.args[1], coarse_read.call_args.args[1])
            self.assertEqual(call.args[0].shape, (1, 2, 3, config.flow_width))
        loss = head.training_sample(hidden, reference, reference, torch.tensor([True])).square().mean()
        loss.backward()
        self.assertGreater(cnn.output.weight.grad.abs().sum(), 0)

    def test_seed_velocity_receives_original_noise_and_decoder_gets_raw_euler_result(self):
        cfg = replace(Config.small(), visual_head="flow", flow_width=16, flow_depth=1, motion_dim=0)
        head = ShiyanVideo(cfg).heads.flow
        hidden = torch.randn(1, cfg.width)
        seed = 987
        generator = torch.Generator().manual_seed(seed)
        initial = torch.randn((1, 2, 3, cfg.video_channels), generator=generator) * head.noise_std
        states = []

        def capture(_, inputs, result):
            _, current, t, noise = inputs
            torch.testing.assert_close(noise, initial)
            states.append((current.clone(), t.clone(), result.clone()))

        hook = head.seed_velocity.register_forward_hook(capture)
        try:
            output = head.sample(hidden, (2, 3), steps=4, generator=torch.Generator().manual_seed(seed))
        finally:
            hook.remove()
        expected = initial
        for i, (current, t, velocity) in enumerate(states):
            torch.testing.assert_close(current, expected)
            torch.testing.assert_close(t, torch.tensor([i / 4]))
            expected = expected + velocity / 4
        self.assertEqual(len(states), 4)
        torch.testing.assert_close(output, expected)
        _, error = head.training_sample(hidden, initial, None, None, return_error=True)
        error.square().mean().backward()
        self.assertGreater(head.seed_velocity.seed_weights.grad.abs().sum().item(), 0)
        self.assertFalse(Config.from_checkpoint({}).flow_seed_velocity)

    def test_packed_flow_previous_grid_stays_causal_across_decode_chunks(self):
        from pretrain_packed import PackedInputs, score_packed

        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16,
                         flow_depth=1, flow_previous_grid=True)
        model = ShiyanVideo(config)
        hidden = torch.zeros(5, config.width)
        frames = torch.zeros(1, 5 * FRAMES, 3, 32, 48)
        grids = [torch.full((2, 3, config.video_channels), float(i)) for i in range(1, 6)]
        supervised = list(range(5))
        item = PackedInputs([(0, i) for i in supervised], 0, 5, torch.zeros(5, dtype=torch.long),
                            hidden, supervised, [(0, 0, frames, grids)], {}, hidden.new_zeros(()))
        with patch("pretrain_packed.batch_true_history_mse", return_value=0), \
             patch.object(model.heads.flow, "training_sample", side_effect=lambda h, target, *a, **kw: (target, torch.zeros_like(target))) as sample:
            score_packed(model, item, hidden, balance_video=False, pixel_only=False, output_chunk_blocks=2,
                         ensure_format_grad=False, cache_visual_convs=0)
        inputs = [call.kwargs["previous"][:, 0, 0, 0].tolist() for call in sample.call_args_list]
        self.assertEqual(inputs, [[0., 1.], [1., 2., 3.], [3., 4.]])

    def test_local_and_global_see_different_history(self):
        q = torch.zeros(1, 1, 1, 1)
        k = torch.zeros(1, 1, 6, 1)
        values = torch.tensor([[[[12.0], [0.0], [0.0], [0.0], [0.0], [0.0]]]])
        global_layer = Layer(Config.small())
        local_layer = Layer(Config.small(), window=4)
        torch.testing.assert_close(global_layer.attend(q, k, values, 5), q + 2)
        torch.testing.assert_close(local_layer.attend(q, k, values, 5), q)

    def test_batched_local_attention_matches_causal_tiles(self):
        layer = Layer(Config.small(), window=4)
        q, k, v = (torch.randn(2, 3, 11, 8) for _ in range(3))
        expected = layer.attend(q, k, v, 0)
        actual = Layer.attend_local_batches(q, k, v, 4)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_block_embedding_preserves_spatial_regions(self):
        config = self.model.config
        audio = torch.zeros(1, 2, config.latent)
        has_audio = torch.tensor([False])
        with torch.inference_mode():
            for aspect in BASE_SIZES:
                with self.subTest(aspect=aspect):
                    height, width = self.model.grid_for(aspect)
                    left = torch.zeros(1, height, width, config.video_channels)
                    left[:, :, :width // 2, 0] = 1
                    right = left.flip(2)
                    torch.testing.assert_close(left.mean(dim=(1, 2)), right.mean(dim=(1, 2)))
                    first = self.model.blocks(Block(left, audio, has_audio))
                    second = self.model.blocks(Block(right, audio, has_audio))
                    self.assertEqual(first.shape, (1, config.width))
                    self.assertGreater((first - second).abs().mean().item(), 0.1)

    def test_streamed_blocks_keep_exact_resolution_and_duration(self):
        for aspect, (height, width) in BASE_SIZES.items():
            for high in (False, True):
                scale = 2 if high else 1
                with self.subTest(aspect=aspect, high=high):
                    stream = self.model.generate(self.prompt, aspect, 2, high_resolution=high, stochastic=False)
                    first = next(stream)
                    second = next(stream)
                    self.assertEqual(first[0].shape, (1, FRAMES, 3, height * scale, width * scale))
                    self.assertEqual(first[1].shape, (1, SAMPLES))
                    self.assertEqual(second[0].shape, first[0].shape)
                    self.assertTrue(torch.isfinite(second[0]).all())
                    self.assertTrue(torch.isfinite(second[1]).all())
                    with self.assertRaises(StopIteration):
                        next(stream)

    def test_decoder_tail_matches_full_reference_warmup(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=1,
                         adaptive_resolution=True)
        model = ShiyanVideo(config).eval()
        spec = VideoSpec(47, 33)
        known = [Block(torch.randn(1, *spec.grid, config.video_channels),
                       torch.randn(1, 2, config.latent), torch.ones(1, dtype=torch.bool), spec=spec)
                 for _ in range(4)]
        state = CodecState()
        for block in known[:-1]:
            _, _, state = model.decode(block, state, True)
        tail = model._decoder_state_from_reference(known[-2], True, True)
        torch.testing.assert_close(tail.video, state.video, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(tail.audio, state.audio, atol=1e-5, rtol=1e-5)
        before = model.decode(known[-1], state, True)
        after = model.decode(known[-1], tail, True)
        for left, right in zip(before[:2], after[:2], strict=True):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)

    def test_reference_only_video_never_primes_decoder(self):
        config = replace(Config.small(), visual_head="flow", motion_dim=0, flow_width=16, flow_depth=1,
                         adaptive_resolution=True, flow_previous_grid=True, flow_spatial_attention=True)
        model = ShiyanVideo(config).eval()
        source, target = VideoSpec(64, 32), VideoSpec(32, 64)
        blocks = [Block(torch.randn(1, *source.grid, config.video_channels),
                        torch.zeros(1, 2, config.latent), torch.zeros(1, dtype=torch.bool), spec=source)
                  for _ in range(3)]
        flow = model.heads.flow
        with patch.object(model, "decode", wraps=model.decode) as decode, \
             patch.object(flow, "sample", wraps=flow.sample) as sample:
            video, _ = next(model.generate(self.prompt, target, 1, reference=blocks,
                                           continue_reference=False, audio_enabled=False))
        self.assertEqual(decode.call_count, 1)
        self.assertIsNone(decode.call_args.args[1].video)
        self.assertIsNone(sample.call_args.kwargs["previous"])
        self.assertEqual(sample.call_args.kwargs["spatial_memory"].positions.numel(), 3 * math.prod(source.grid))
        self.assertEqual(video.shape[-2:], (64, 32))

    def test_codec_state_conditions_the_next_block(self):
        with torch.inference_mode():
            height, width = BASE_SIZES["landscape"]
            self.model.video.decoder_out[-1].weight.normal_(0, 0.03)
            low = torch.rand(1, FRAMES, 3, height * 2, width * 2)
            audio = torch.rand(1, SAMPLES)
            block, _ = self.model.encode(low, audio, torch.tensor([True]), CodecState())
            (base, high), first_audio, state = self.model.decode(block, CodecState(), True, return_base=True)
            (base_next, high_next), next_audio, _ = self.model.decode(block, state, True, return_base=True)
            self.assertGreater((base - base_next).abs().max().item(), 0)
            self.assertGreater((high - high_next).abs().max().item(), 0)
            self.assertGreater((first_audio - next_audio).abs().max().item(), 0)
            torch.testing.assert_close(base[:, 2:], base_next[:, 2:])
            torch.testing.assert_close(first_audio[:, 4:], next_audio[:, 4:])

    def test_batched_video_encoding_matches_streaming(self):
        codec = self.model.video
        frames = torch.rand(2, 3 * FRAMES, 3, 48, 64)
        with torch.inference_mode():
            codec.encoder_filter.filter.weight.normal_(0, 0.01)
            batched, state = codec.encode_blocks(frames, None)
            ordered = []
            streaming_state = None
            for block in frames.split(FRAMES, dim=1):
                latent, streaming_state = codec.encode(block, streaming_state)
                ordered.append(latent)
            torch.testing.assert_close(batched, torch.stack(ordered, dim=1), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state, streaming_state)

    def test_batched_video_decoding_matches_streaming(self):
        codec = self.model.video
        grids = torch.randn(2, 3, 3, 4, self.model.config.video_channels)
        with torch.inference_mode():
            codec.decoder_out[-1].weight.normal_(0, 0.01)
            result, state = codec.decode_blocks(grids, None)
            previous = None
            pictures = []
            for grid in grids.unbind(dim=1):
                frame, previous = codec.decode(grid, previous)
                pictures.append(frame)
            torch.testing.assert_close(result, torch.cat(pictures, dim=1), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state, previous)

    def test_codec_and_joint_losses_backpropagate(self):
        height, width = BASE_SIZES["landscape"]
        frames = torch.rand(1, 2 * FRAMES, 3, height * 2, width * 2)
        audio = torch.rand(1, 2 * SAMPLES)
        frame_mask = torch.ones(1, 2 * FRAMES, dtype=torch.bool)
        sample_mask = torch.ones_like(audio, dtype=torch.bool)
        sample_mask[:, SAMPLES:] = False

        for stage in ("codec", "generator", "joint"):
            self.model.zero_grad(set_to_none=True)
            losses = av_losses(self.model, self.prompt, "landscape", frames, audio,
                               frame_mask, sample_mask, stage=stage)
            self.assertTrue(torch.isfinite(losses["total"]))
            losses["total"].backward()
            self.assertEqual(self.model.video.pack_frames.weight.grad is not None, stage == "codec")
            self.assertEqual(self.model.heads.basis.grad is not None, stage != "codec")
            self.assertEqual(self.model.video.decoder_out[-1].weight.grad is not None, stage != "generator")

        self.model.zero_grad(set_to_none=True)
        loss = av_losses(self.model, self.prompt, "landscape", frames, audio,
                         torch.zeros_like(frame_mask), sample_mask, stage="generator")["total"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(torch.count_nonzero(self.model.heads.basis.grad), 0)

        self.model.zero_grad(set_to_none=True)
        losses = av_losses(self.model, self.prompt, "landscape", frames, audio, frame_mask, sample_mask,
                           stage="generator", video_only=True)
        losses["total"].backward()
        self.assertGreater(torch.count_nonzero(self.model.heads.video_scales.weight.grad), 0)
        self.assertGreater(torch.count_nonzero(self.model.input_motion.project.weight.grad), 0)
        self.assertGreater(torch.count_nonzero(self.model.input_motion.gate.weight.grad), 0)
        self.assertGreater(torch.count_nonzero(self.model.input_motion.posterior[-1].weight.grad), 0)
        self.assertEqual(torch.count_nonzero(self.model.heads.audio[-1].weight.grad), 0)

    def test_rank_one_density_matches_multivariate_normal(self):
        direction = torch.tensor([0.6, 0.8]).view(1, 1, 2)
        target = torch.tensor([[[[0.3, -1.4]]]])
        mean = torch.zeros(1, 1, 1, 1, 2)
        diagonal = torch.tensor([[[[[0.7]]]]])
        shared = torch.tensor([[1.2]])
        covariance = 0.7 ** 2 * torch.eye(2) + 1.2 ** 2 * torch.outer(direction.flatten(), direction.flatten())
        expected = torch.distributions.MultivariateNormal(torch.zeros(2), covariance).log_prob(target.flatten())
        torch.testing.assert_close(rank_one_log_prob(target, mean, diagonal, direction, shared).squeeze(), expected)

    def test_early_motion_density_matches_multivariate_normal(self):
        basis = torch.tensor([[1., 0.5, 0.], [0.2, 0.8, -0.5]])
        transform = torch.tensor([[[[0.5, -0.4], [0.3, 0.8]]]])
        motion = BasisMotion(torch.zeros(1, 1, 2), transform, basis, torch.zeros(1, 1, 3))
        mean = motion.expand(motion.coefficients)
        target = torch.tensor([[[[1.2, -1.4, 0.2]]]])
        diagonal = torch.tensor([[[[[0.7]]]]])
        factors = (transform @ basis)[0, 0]
        covariance = 0.7 ** 2 * torch.eye(3) + factors.T @ factors
        expected = torch.distributions.MultivariateNormal(torch.zeros(3), covariance).log_prob(target.flatten())
        torch.testing.assert_close(motion_log_prob(target, mean, diagonal, motion).squeeze(), expected)

    def test_early_motion_can_be_ignored(self):
        heads = ShiyanVideo(replace(self.model.config, input_motion=False)).heads
        hidden = torch.randn(1, self.model.config.width)
        with torch.inference_mode():
            distribution = heads(hidden, self.model.grid_for("landscape"), materialize_mean=False)
            self.assertIsNone(distribution.video_mean)
            self.assertEqual(distribution.motion.noise_map.size(-2), self.model.config.motion_dim)
            indices = torch.zeros(1, dtype=torch.long)
            first = torch.Generator().manual_seed(3)
            second = torch.Generator().manual_seed(4)
            a = distribution.motion.draw(indices, indices, 1, first)
            b = distribution.motion.draw(indices, indices, 1, second)
            self.assertGreater((a - b).abs().max().item(), 0)

            heads.motion_map.weight.zero_()
            heads.motion_map.bias.zero_()
            disabled = heads(hidden, self.model.grid_for("landscape"), materialize_mean=False).motion
            torch.testing.assert_close(disabled.draw(indices, indices, 1, first),
                                       disabled.draw(indices, indices, 1, second), atol=0, rtol=0)

    def test_video_markers_and_input_motion_routing(self):
        start, video, end = [token_id for _, token_id in VIDEO_MARKERS]
        prefix = self.model.video_prefix(self.prompt, "square")
        torch.testing.assert_close(prefix[:, -2:], self.model.words(torch.tensor([[start, video]])))
        motion = self.model.input_motion
        current = torch.randn(1, 2, self.model.config.width)
        conditioned, kl = motion.teacher(current, torch.randn_like(current), torch.tensor([[True, False]]))
        torch.testing.assert_close(conditioned[:, 1], current[:, 1], atol=0, rtol=0)
        self.assertEqual(kl[0, 1].item(), 0)
        self.assertGreater((conditioned[:, 0] - current[:, 0]).abs().max().item(), 0)
        block = Block(torch.zeros(1, 1, 1, self.model.config.video_channels),
                      torch.zeros(1, 2, self.model.config.latent), torch.tensor([False]))
        states, _, loss = self.model.video_teacher_states(self.prompt, "square", [block],
                                                          complete_video=torch.tensor([True]))
        inputs = torch.cat((prefix, self.model.blocks(block).unsqueeze(1)), dim=1)
        expected, _ = self.model.backbone(inputs)
        torch.testing.assert_close(states, expected[:, -2:-1])
        torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(expected[:, -1], self.model.words.weight), torch.tensor([end])))
        self.model.text_loss(self.prompt).backward()
        self.assertIsNone(motion.project.weight.grad)

    def test_generation_seed_and_temperature(self):
        def first(seed, temperature):
            generator = torch.Generator().manual_seed(seed)
            return next(self.model.generate(self.prompt, "square", 1, high_resolution=True,
                                            temperature=temperature, generator=generator,
                                            audio_enabled=False))[0]

        torch.testing.assert_close(first(3, 0.6), first(3, 0.6), atol=0, rtol=0)
        self.assertGreater((first(3, 0.6) - first(4, 0.6)).abs().mean().item(), 1e-4)
        torch.testing.assert_close(first(3, 0), first(4, 0), atol=0, rtol=0)

    def test_unversioned_checkpoint_uses_legacy_architecture(self):
        config = Config.from_checkpoint({"latent": 32, "width": 128})
        self.assertFalse(config.detail_video)
        old_detail = Config.from_checkpoint({"architecture": "block_v2"})
        self.assertTrue(old_detail.detail_video)
        self.assertFalse(old_detail.spatial_pooling)
        self.assertEqual(old_detail.motion_dim, 0)
        legacy = ShiyanVideo(replace(Config.small(), architecture="legacy"))
        self.assertTrue(all(layer.window is None for layer in legacy.layers))
        with torch.inference_mode():
            picture, sound = next(legacy.generate(self.prompt, "landscape", 1, high_resolution=True))
        self.assertEqual(picture.shape, (1, FRAMES, 3, 288, 512))
        self.assertEqual(sound.shape, (1, SAMPLES))


if __name__ == "__main__":
    unittest.main()
