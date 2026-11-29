import unittest

import torch
import torch.nn.functional as F

from shiyan2 import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.model import HierarchicalLayer, Shiyan2Cache
from shiyan2.routing import extend_memory, hierarchical_attention, region_attention, opened_blocks, soft_attention


class HierarchicalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(234)
        torch.set_num_threads(2)
        self.cfg = Shiyan2Config(width=32, intermediate=48, vocab_size=61)
        self.model = Shiyan2ForCausalLM(self.cfg)

    def test_units_budget_and_training(self):
        with torch.device("meta"):
            self.assertEqual(sum(p.numel() for p in Shiyan2ForCausalLM().parameters()), 44_522_764)
        self.assertEqual([type(x) for x in self.model.layers], [HierarchicalLayer] * 6)
        self.assertEqual(len({x.out.weight.data_ptr() for x in self.model.layers}), 6)
        ids = torch.randint(61, (2, 353))
        labels = ids.clone()
        labels[:, :40] = -100
        out = self.model(ids, labels=labels)
        expected = F.cross_entropy(out.logits[:, :-1].reshape(-1, 61), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(out.lm_loss, expected)
        torch.testing.assert_close(out.loss, expected + self.cfg.router_loss_weight * out.router_loss)
        out.loss.backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(self.model(ids[:, :1], labels=labels[:, :1]).loss.item(), 0)

    @torch.no_grad()
    def test_dense_reference_per_query(self):
        # Build the visible hierarchy independently from raw prefix K/V, with
        # Python sets for deduplication and dense attention over permitted IDs.
        b, n, d = 2, 745, 4
        content, k, v = (torch.randn(b, n, d) for _ in range(3))
        mem = extend_memory(None, content, k, v)
        positions = torch.arange(n-36, n)
        q = torch.randn(b, len(positions), 8, d)
        actual = hierarchical_attention(q, q, mem, positions, torch.tensor([-1., -1.]), False)
        full = hierarchical_attention(q, q, mem, positions, torch.tensor([-1., -1.]), True)
        def weights(rows, query):
            s = F.cosine_similarity(torch.stack(rows), query[None]) * d**0.5
            p = s.softmax(0)
            keep = [j for j in range(len(rows)) if s[j] > 1]
            return p, keep
        for batch in range(b):
            for row, pos in enumerate(positions.tolist()):
                recent = pos+1-64
                starts = list(range(0, recent, 16))
                groups = [starts[i:i+16] for i in range(0, len(starts), 16)]
                query = q[batch, row].mean(0)
                coarse_k = [content[batch, g[0]:g[-1]+16].mean(0) for g in groups]
                coarse_v = [v[batch, g[0]:g[-1]+16].mean(0) for g in groups]
                p, opened = weights(coarse_k, query)
                context = p @ torch.stack(coarse_v)
                ids = set(range(recent, pos+1))
                for g in opened:
                    group = groups[g]
                    _, children = weights([content[batch, j:j+16].mean(0) for j in group], query)
                    for child in children:
                        ids.update(range(group[child], group[child]+16))
                for selected, result in [(sorted(ids), actual), (range(pos+1), full)]:
                    scores = q[batch, row] @ k[batch, selected].T / d**0.5
                    expected = scores.softmax(-1) @ v[batch, selected] + context
                    torch.testing.assert_close(result[batch, row], expected, atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_causal_prefill_chunked_and_cache_boundaries(self):
        ids = torch.randint(61, (2, 659))
        for full in (True, False):
            whole = self.model(ids, full_readout=full).logits
            changed = ids.clone()
            changed[:, 337:] = 0
            torch.testing.assert_close(self.model(changed, full_readout=full).logits[:, :337], whole[:, :337])
            cache, start = None, 0
            for stop in (1, 15, 16, 64, 65, 255, 256, 257, 319, 320, 321, 657, 658, 659):
                out = self.model(ids[:, start:stop], past=cache, use_cache=True, full_readout=full)
                torch.testing.assert_close(out.logits, whole[:, start:stop], atol=2e-6, rtol=2e-4)
                cache = out.cache
                for layer in cache.layers:
                    self.assertEqual(layer.unfinished_keys.size(1), stop % 16)
                    self.assertEqual(layer.block_keys.size(1), stop // 16)
                    self.assertEqual(layer.region_keys.size(1), stop // 256)
                start = stop

    def test_fully_open_closed_and_train_only_gradients(self):
        ids = torch.randint(61, (1, 322))
        for layer in self.model.layers:
            layer.gate_bias.data.fill_(80)
        self.model.eval()
        with torch.no_grad():
            opened = self.model(ids, trace_routing=True, labels=ids)
            dense = self.model(ids, full_readout=True)
            torch.testing.assert_close(opened.logits, dense.logits, atol=2e-6, rtol=2e-4)
            self.assertIsNone(opened.router_loss)
            for trace in opened.opened_blocks:
                self.assertEqual(trace[trace[:, 1] == 321, 2].numel(), 17)
            for layer in self.model.layers:
                layer.gate_bias.fill_(-80)
            closed = self.model(ids, trace_routing=True)
            self.assertTrue(all(trace.numel() == 0 for trace in closed.opened_blocks))

    def test_lm_loss_trains_both_gates_without_read_penalty_or_teacher(self):
        ids = torch.randint(61, (2, 642))
        out = self.model(ids, labels=ids)
        gates = [x.gate_bias for x in self.model.layers]
        grads = torch.autograd.grad(out.lm_loss, gates, retain_graph=True)
        self.assertTrue(all(g.abs().min() > 0 for g in grads))
        for g in torch.autograd.grad(out.router_loss, gates):
            self.assertTrue(torch.isfinite(g).all())
        masked = self.model(ids, labels=torch.full_like(ids, -100))
        self.assertEqual(masked.loss.item(), 0)
        changed = ids.clone()
        changed[:, 337:] = 0
        with torch.no_grad():
            torch.testing.assert_close(self.model(changed, soft_gates=True).logits[:, :337],
                                       out.logits[:, :337])

    def test_soft_weights_and_cost_match_independent_oracle(self):
        b, n, d = 2, 647, 4
        raw, k, v = (torch.randn(b,n,d) for _ in range(3))
        mem = extend_memory(None, raw, k, v)
        pos = torch.arange(605, 647)
        q = torch.randn(b, len(pos), 8, d)
        bias, temp = torch.tensor([-.8, .3]), .65
        mask = torch.ones(b, len(pos), dtype=torch.bool)
        mask[0, :20] = False
        actual, cost = soft_attention(q, q, mem, pos, bias, temp, mask)
        expected_cost = 0.
        for i in range(b):
            for j,t in enumerate(pos.tolist()):
                old = t + 1 - 64
                query = q[i,j].mean(0)
                fine = torch.stack([raw[i,x:x+16].mean(0) for x in range(0,old,16)])
                coarse = torch.stack([group.mean(0) for group in fine.split(16)])
                values = torch.stack([v[i,x:min(x+256,len(fine)*16)].mean(0) for x in range(0,old,256)])
                logits = F.cosine_similarity(coarse,query) * d**.5
                context = logits.softmax(0) @ values
                parent = ((logits+bias[0])/temp).sigmoid()
                child = ((F.cosine_similarity(fine,query)*d**.5+bias[1])/temp).sigmoid()
                parent = parent.repeat_interleave(16)[:len(fine)]
                gate = (parent*child).repeat_interleave(16)[:old]
                weights = torch.cat([gate,torch.ones(64)])
                scores = q[i,j] @ k[i,:t+1].T / d**.5
                expected = (scores+weights.log()).softmax(-1) @ v[i,:t+1] + context
                torch.testing.assert_close(actual[i,j], expected, atol=1e-6, rtol=1e-5)
                if mask[i,j]:
                    expected_cost += float(parent.sum() + gate.sum())
        self.assertAlmostEqual(cost.item()/expected_cost, 1., places=6)

    @torch.no_grad()
    def test_query_can_reopen_history_and_read_more_than_512(self):
        # Alternating sets of eight positive and eight negative regions / blocks.
        d, n = 4, 8192 + 64
        k = torch.zeros(1, n, d)
        sign = torch.tensor([1.]*8 + [-1.]*8)
        pattern = sign.repeat_interleave(256).repeat(2) + 0.75*sign.repeat_interleave(16).repeat(32)
        # Make child directions distinguishable within each region.
        k[0,:8192,0] = pattern
        k[0,:8192,1] = 1.
        v = torch.zeros_like(k)
        mem = extend_memory(None, k, k, v)
        for direction in (1., -1.):
            q = torch.tensor([[[direction, 0., 0., 0.]]])
            old = torch.tensor([512])
            _, s, visible, count = region_attention(q, mem, old, 32)
            _, _, ids = opened_blocks(q, mem, old, s, visible, count, torch.zeros(2))
            self.assertGreater(ids.numel()*16, 512)
            self.assertTrue(((k[0,ids*16,0] * direction) > 0).all())

    @torch.no_grad()
    def test_trace_and_bfloat16_decode(self):
        ids = torch.randint(61, (2, 611))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = self.model(ids, trace_routing=True)
            prefix = self.model(ids[:, :-1], use_cache=True)
            step = self.model(ids[:, -1:], past=prefix.cache, trace_routing=True)
        torch.testing.assert_close(out.logits[:, -1:], step.logits, atol=0.006, rtol=0.02)
        for whole, last in zip(out.opened_blocks, step.opened_blocks):
            torch.testing.assert_close(whole[whole[:, 1] == 610], last)
            self.assertTrue((whole[:, 2]*16 < whole[:, 1]+1-64).all())
        self.assertIsNone(prefix.opened_blocks)
        self.assertEqual(len(out.opened_blocks), 6)

    @torch.no_grad()
    def test_random_comparison_matches_each_hard_block_count(self):
        ids = torch.randint(61, (2, 601))
        traces = self.model.eval()(ids, trace_routing=True).opened_blocks
        def counts(trace):
            return torch.bincount(trace[:, 0]*601 + trace[:, 1], minlength=1202).reshape(2, 601)
        matched = [counts(trace) for trace in traces]
        out = self.model(ids, trace_routing=True, random_counts=matched,
                         generator=torch.Generator().manual_seed(44))
        for trace, count in zip(out.opened_blocks, matched):
            torch.testing.assert_close(counts(trace), count)
            self.assertEqual(trace.unique(dim=0).size(0), trace.size(0))
            self.assertTrue((trace[:, 2]*16 < trace[:, 1]+1-64).all())

    @torch.inference_mode()
    def test_generation_prefill_projects_one_position_and_preserves_cache(self):
        model = self.model.eval()
        ids = torch.randint(61, (2, 337))
        widths = []
        hook = model.final_norm.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
        try:
            reference = model(ids, use_cache=True, last_logit_only=False)
            prefill = model(ids, use_cache=True)
            self.assertEqual(widths, [ids.size(1), 1])
            self.assertEqual(prefill.logits.shape, (ids.size(0), 1, model.config.vocab_size))
            torch.testing.assert_close(prefill.logits, reference.logits[:, -1:])
            for a, b in zip(prefill.cache.layers, reference.cache.layers):
                for name, tensor in vars(a).items():
                    torch.testing.assert_close(tensor, getattr(b, name), rtol=0, atol=0)

            suffix = torch.randint(61, (2, 17))
            step = model(suffix, past=prefill.cache, use_cache=True)
            whole = model(torch.cat((ids, suffix), 1))
            torch.testing.assert_close(step.logits, whole.logits[:, -1:], atol=2e-6, rtol=2e-4)
            scored = model(ids, labels=ids, use_cache=True)
            self.assertEqual(scored.logits.shape, reference.logits.shape)
            torch.testing.assert_close(scored.loss, model(ids, labels=ids).loss)
            with self.assertRaises(ValueError):
                model(ids, labels=ids, last_logit_only=True)
        finally:
            hook.remove()

    @torch.no_grad()
    def test_256k_synthetic_cache_and_context_limit(self):
        n = 262143
        k, v = (torch.randn(1, n, 4) for _ in range(2))
        mem = extend_memory(None, k, k, v)
        ids = torch.tensor([[1]])
        out = self.model(ids, past=Shiyan2Cache((mem,)*6), use_cache=True)
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertEqual(out.cache.layers[-1].block_keys.size(1), 16384)
        self.assertEqual(out.cache.layers[-1].region_keys.size(1), 1024)
        with self.assertRaises(ValueError):
            self.model(ids, past=out.cache)
