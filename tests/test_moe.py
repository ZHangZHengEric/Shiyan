import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from shiyan.moe import ShiyanMoeConfig, register_moe, upcycle_dense


class ShiyanMoeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        config = Qwen3Config(
            vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=6, tie_word_embeddings=True,
            max_position_embeddings=64, use_sliding_window=True, sliding_window=4,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        )
        config._attn_implementation = "sdpa"
        self.dense = Qwen3ForCausalLM(config).eval()
        self.moe = upcycle_dense(self.dense, num_experts=4).eval()
        self.ids = torch.randint(0, config.vocab_size, (2, 16))

    def test_upcycling_preserves_logits_loss_and_cache(self):
        with torch.no_grad():
            dense = self.dense(self.ids, labels=self.ids)
            actual = self.moe(self.ids, labels=self.ids, output_router_logits=True)
            torch.testing.assert_close(actual.logits, dense.logits, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(actual.loss, dense.loss)
            self.assertEqual(len(actual.router_logits), 3)
            self.assertEqual(actual.router_logits[0].shape, (32, 4))
            self.assertIsNone(self.moe.take_route_counts())

            prefix = self.moe(self.ids[:, :-1], use_cache=True)
            next_token = self.moe(self.ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
            torch.testing.assert_close(next_token.logits[:, 0], actual.logits[:, -1], atol=2e-6, rtol=1e-5)

    def test_past_load_feedback_recovers_all_experts_from_a_collapsed_gate(self):
        grouped = upcycle_dense(self.dense, num_experts=8, num_expert_groups=2)
        for model in (self.moe, grouped):
            with self.subTest(groups=model.config.num_expert_groups):
                self.assert_expert_coverage(model.train())

    def assert_expert_coverage(self, model):
        for layer in model.model.layers:
            layer.mlp.gate.weight.detach().zero_()
        mask = torch.ones_like(self.ids)
        mask[:, -5:] = 0
        labels = self.ids.masked_fill(mask == 0, -100)
        supervised = torch.zeros(model.config.num_hidden_layers, model.config.num_experts, dtype=torch.long)
        groups = model.config.num_expert_groups
        for _ in range(model.config.num_experts // groups):
            result = model(self.ids, attention_mask=mask, labels=labels)
            counts = model.take_route_counts()
            self.assertTrue((counts[:, 0].count_nonzero(dim=-1) == groups).all())
            self.assertTrue((counts[:, :2].sum(dim=-1) == mask.sum() * groups).all())
            self.assertTrue((counts[:, 2].sum(dim=-1) == mask[:, 1:].sum() * groups).all())
            self.assertTrue((counts[:, 1].count_nonzero(dim=-1) == groups).all())
            result.loss.backward()
            supervised += counts[:, 2]
            model.update_expert_bias(counts[:, 1])
        self.assertTrue((supervised > 0).all())
        self.assertIsNone(model.take_route_counts())
        for layer in model.model.layers:
            for expert in layer.mlp.experts:
                self.assertGreater(expert.down_proj.weight.grad.abs().sum().item(), 0)

    def test_bias_is_used_in_eval_and_survives_save_load(self):
        model = self.moe.eval()
        layer = model.model.layers[0].mlp
        x = torch.zeros(1, 1, model.config.hidden_size)
        layer.expert_bias_steps[3] = 1
        self.assertEqual(layer(x)[1][2].item(), 3)
        before = layer.expert_bias_steps.clone()
        register_moe()
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            logits = model(self.ids).logits
            model.save_pretrained(folder)
            loaded = AutoModelForCausalLM.from_pretrained(folder).eval()
            self.assertIsInstance(loaded.config, ShiyanMoeConfig)
            self.assertEqual(loaded.parameter_counts(), model.parameter_counts())
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            torch.testing.assert_close(loaded.model.layers[0].mlp.expert_bias_steps, before)
            torch.testing.assert_close(loaded(self.ids).logits, logits)
            torch.testing.assert_close(layer.expert_bias_steps, before)

    def test_grouped_top2_preserves_dense_at_conversion(self):
        model = upcycle_dense(self.dense, num_experts=8, num_expert_groups=2)
        total, active = model.parameter_counts()
        router_delta = 4 * model.config.hidden_size * model.config.num_hidden_layers
        self.assertEqual(total, self.moe.parameter_counts()[0] + router_delta)
        self.assertEqual(active, self.moe.parameter_counts()[1] + router_delta)
        layer = model.model.layers[0].mlp
        self.assertEqual(layer.experts[0].gate_proj.out_features, model.config.intermediate_size // 2)
        with torch.no_grad():
            layer.expert_bias_steps[2] = 1000
            layer.expert_bias_steps[7] = 1000
            self.assertEqual(layer(torch.zeros(1, 1, model.config.hidden_size))[1][2].tolist(), [[2, 7]])
            expected = self.dense(self.ids, labels=self.ids)
        result = model.train()(self.ids, labels=self.ids)
        torch.testing.assert_close(result.logits, expected.logits, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(result.loss, expected.loss)
        natural, actual, supervised = model.take_route_counts().unbind(dim=1)
        for assignments in (natural, actual):
            self.assertTrue((assignments.reshape(3, 2, 4).sum(-1) == self.ids.numel()).all())
        self.assertTrue((supervised.reshape(3, 2, 4).sum(-1) == self.ids[:, 1:].numel()).all())
        result.loss.backward()
        for expert in (layer.experts[2], layer.experts[7]):
            self.assertGreater(expert.down_proj.weight.grad.abs().sum().item(), 0)

    def test_top1_weight_passes_task_gradients_to_the_router(self):
        model = self.moe.train()
        result = model(self.ids, labels=self.ids)
        result.loss.backward()
        self.assertGreater(model.model.layers[0].mlp.gate.weight.grad.abs().sum().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA BF16")
    def test_grouped_top2_matches_eager_with_empty_experts(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("requires CUDA BF16")
        from copy import deepcopy

        model = upcycle_dense(self.dense, num_experts=8, num_expert_groups=2)
        eager = model.model.layers[0].mlp.cuda()
        with torch.no_grad():
            eager.expert_bias_steps[[1, 7]] = 1000
        grouped = deepcopy(eager)
        grouped.expert_backend = "grouped"
        x = torch.randn(1, 101, model.config.hidden_size, device="cuda", requires_grad=True)
        y = x.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            left, (_, _, left_routes) = eager(x)
            right, (_, _, right_routes) = grouped(y)
        upstream = torch.randn_like(left)
        left.backward(upstream)
        right.backward(upstream)
        torch.testing.assert_close(left, right, atol=0.0001, rtol=0.02)
        torch.testing.assert_close(left_routes, right_routes)
        torch.testing.assert_close(x.grad, y.grad, atol=0.0001, rtol=0.02)
        for expected, actual in zip(eager.parameters(), grouped.parameters(), strict=True):
            if expected.grad is None:
                self.assertEqual(actual.grad.count_nonzero().item(), 0)
            else:
                torch.testing.assert_close(expected.grad, actual.grad, atol=0.0001, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
