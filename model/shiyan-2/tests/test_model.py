import unittest

import torch
import torch.nn.functional as F

from shiyan2.final_readout import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.final_readout import window_attention
from shiyan2.readout import EvidenceAttention, select_positions


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(29)
        torch.set_num_threads(2)
        cls.model = Shiyan2ForCausalLM(Shiyan2Config(vocab_size=96, width=32, local_ffn=64, global_ffn=80))
        cls.ids = torch.randint(96, (2, 241))

    def test_default_budget(self):
        with torch.device("meta"):
            model = Shiyan2ForCausalLM()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 44_481_152)

    @torch.no_grad()
    def test_future_is_invisible_and_short_prefix_matches_full(self):
        ids = self.ids.clone()
        ids[:, 151:] = 0
        sparse = self.model(self.ids).logits
        torch.testing.assert_close(self.model(ids).logits[:, :151], sparse[:, :151])
        full = self.model(self.ids, full_readout=True).logits
        torch.testing.assert_close(full[:, :128], sparse[:, :128])


    @torch.no_grad()
    def test_long_readout_excludes_unselected_evidence(self):
        # Tied scores pick blocks 1–4. Only block 5 has nonzero V.
        read = EvidenceAttention(32, heads=8, mode="top4")
        read.q.weight.zero_()
        read.kv.weight.zero_()
        read.kv.weight[read.dim, 0] = 1
        read.out.weight.copy_(torch.eye(32))
        evidence = torch.zeros(1, 240, 32)
        evidence[:, 64:80, 0] = 1
        hidden = torch.zeros_like(evidence)
        sparse, _ = read(hidden, evidence, None, full=False, use_cache=False)
        dense, _ = read(hidden, evidence, None, full=True, use_cache=False)
        self.assertEqual(sparse[0, -1, 0].item(), 0)
        self.assertAlmostEqual(dense[0, -1, 0].item(), 16 / 240, places=6)

    @torch.no_grad()
    def test_cached_chunks_match_full_sequence(self):
        for full_readout in (False, True):
            expected = self.model(self.ids, full_readout=full_readout).logits
            past = None
            start = 0
            for stop in (1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 143, 144, 191, 239, 240, 241):
                out = self.model(self.ids[:, start:stop], past=past, use_cache=True, full_readout=full_readout)
                torch.testing.assert_close(out.logits, expected[:, start:stop], rtol=2e-4, atol=2e-6)
                past = out.cache
                self.assertEqual(len(past.units), 6)
                for unit in past.units:
                    k, v = unit.local
                    self.assertEqual(k.shape, (2, 4, min(stop, 63), 4))
                    self.assertEqual(v.shape, k.shape)
                    if stop < 16:
                        self.assertIsNone(unit.block)
                    else:
                        self.assertEqual(unit.block[0].shape, (2, 2, stop // 16, 4))
                self.assertEqual(past.evidence.block_keys.size(1), stop // 16)
                start = stop

    def test_router_selects_scored_blocks_deduplicates_and_masks(self):
        # Increasing block scores select the four latest eligible old blocks.
        positions = torch.tensor([128, 130, 191, 207])
        q = torch.ones(1, len(positions), 8, 4)
        blocks = torch.arange(16, dtype=torch.float32)[None, :, None].expand(1, -1, 4)
        ids, valid = select_positions(q, blocks, positions, mode="top4")
        for i, pos in enumerate(positions.tolist()):
            recent = pos + 1 - 64
            last_old_block = (recent - 1) // 16
            first = (last_old_block - 3) * 16
            kept = ids[0, i, valid[0, i]].tolist()
            self.assertEqual(sorted(kept), list(range(first, pos + 1)))

    def test_window_matches_dense_oracle_across_tiles(self):
        # Include a full prefill, a crossing of a 16-token block, and a cached chunk
        # longer than one tile after the absolute position has outgrown the cache.
        for offset, length in ((0, 161), (15, 3), (211, 87)):
            total = offset + length
            q, k, v = (torch.randn(2, 8, total, 4) for _ in range(3))
            pos = torch.arange(total)
            distance = pos[offset:, None] - pos
            allowed = (distance >= 0) & (distance <= 63)
            expected = F.scaled_dot_product_attention(q[:, :, offset:], k, v, attn_mask=allowed)
            left = max(0, offset - 63)
            actual = window_attention(q[:, :, offset:], k[:, :, left:], v[:, :, left:])
            torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_unit_execution_order_and_context_reuse(self):
        events = []
        handles = []
        def record(name):
            return lambda *_: events.append(name)
        for i, unit in enumerate(self.model.units):
            for name in ("local", "block"):
                handles.append(getattr(unit, name).register_forward_hook(record((i, name))))
        handles.append(self.model.readout.register_forward_hook(record("readout")))
        try:
            history = None
            start = 0
            for stop in (15, 16, 31, 32, 33):
                events.clear()
                cache = self.model(self.ids[:, start:stop], past=history, use_cache=True).cache
                expected = []
                boundary = stop % 16 == 0
                for i, unit in enumerate(cache.units):
                    expected.append((i, "local"))
                    if boundary:
                        expected.append((i, "block"))
                        self.assertGreater(unit.context.abs().max().item(), 0)
                    elif history is None:
                        self.assertTrue((unit.context == 0).all())
                    else:
                        self.assertIs(unit.context, history.units[i].context)
                self.assertEqual(events, [*expected, "readout"])
                start, history = stop, cache
        finally:
            for handle in handles:
                handle.remove()

    def test_next_token_loss_and_gradients(self):
        ids = self.ids
        labels = ids.clone()
        labels[:, :40] = -100
        out = self.model(ids, labels=labels)
        expected = F.cross_entropy(out.logits[:, :-1].reshape(-1, 96), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(out.loss, expected)
        out.loss.backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for layer in (self.model.units[-1].block.out, self.model.readout.kv):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertEqual(self.model(ids[:, :1], labels=labels[:, :1]).loss.item(), 0)
        with self.assertRaises(ValueError):
            self.model(torch.ones(1, 2049, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
