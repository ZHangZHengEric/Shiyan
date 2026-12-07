import unittest

import torch

from shiyan2.final_readout import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.readout import region_keys, select_blocks, select_positions


class NucleusTests(unittest.TestCase):
    def test_threshold_cap_and_stable_ties_at_256k(self):
        pos = torch.tensor([262143])
        q = torch.ones(1, 1, 8, 4)
        keys = torch.zeros(1, 16384, 4)
        for p, expected in ((0.01, 1), (0.5, 32), (0.9, 32), (1.0, 32)):
            selected, keep, probs = select_blocks(q, keys, pos, region_keys(keys), "top_p", p)
            self.assertEqual(selected[keep].tolist(), list(range(expected)))
            self.assertAlmostEqual(probs[keep].sum().item(), expected / 64)
            indices, valid = select_positions(q, keys, pos, p=p)
            self.assertEqual(len(set(indices[valid].tolist())), expected * 16 + 64)
        keys[:, 12001] = 100
        selected, keep, _ = select_blocks(q, keys, pos, region_keys(keys), "top_p", 0.9)
        self.assertEqual(selected[keep].tolist(), [12001])

    def test_partial_region_future_mask_and_batch(self):
        torch.manual_seed(413)
        keys = torch.randn(2, 112, 8)
        q = torch.randn(2, 3, 8, 8)
        positions = torch.tensor([1534, 1535, 1536])
        ids, valid = select_positions(q, keys, positions)
        for i, pos in enumerate(positions.tolist()):
            old = (pos + 1 - 64 + 15) // 16
            for b in range(2):
                scores = (keys[b, :old] * q[b, i].mean(0)).sum(1)
                groups = list(range(0, old, 16))
                groups.sort(key=lambda g: scores[g:g+16].mean().item(), reverse=True)
                fine = sorted(j for g in groups[:4] for j in range(g, min(g+16, old)))
                rank = sorted(fine, key=lambda j: scores[j].item(), reverse=True)
                probs = scores[rank].double().softmax(0)
                count = min(int((probs.cumsum(0) < 0.9).sum()) + 1, 32)
                expected = set(range(pos+1-64, pos+1))
                for block in rank[:count]:
                    expected.update(range(16*block, 16*block + 16))
                kept = ids[b, i, valid[b, i]].tolist()
                self.assertEqual(sorted(kept), sorted(expected))

    def test_cached_region_keys_and_mode_comparison(self):
        torch.manual_seed(44)
        torch.set_num_threads(2)
        ids = torch.randint(48, (1, 1313))
        for mode in ("top_p", "top4"):
            cfg = Shiyan2Config(vocab_size=48, width=16, local_ffn=16, global_ffn=16, readout_mode=mode)
            model = Shiyan2ForCausalLM(cfg).eval()
            with torch.no_grad():
                whole = model(ids).logits
                cache = None
                start = 0
                for stop in (255, 256, 257, 1027, 1311, 1312, 1313):
                    out = model(ids[:, start:stop], past=cache, use_cache=True)
                    torch.testing.assert_close(out.logits, whole[:, start:stop], atol=3e-6, rtol=2e-4)
                    cache = out.cache
                    if mode == "top_p":
                        torch.testing.assert_close(cache.evidence.group_keys, region_keys(cache.evidence.block_keys))
                    start = stop
