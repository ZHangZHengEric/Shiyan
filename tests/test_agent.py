import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from shiyan.agent import AGENT_TEMPLATE, AgentThinkingBudget, agent_generation_inputs, assistant_efforts, training_effort
from shiyan.data import build_dataset, sft_example
from shiyan.tokenizer import CONTROL, TOKENIZER_SPECIAL_TOKENS


class AgentFormatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.train_from_iterator([""], trainers.BpeTrainer(
            vocab_size=350, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=list(TOKENIZER_SPECIAL_TOKENS),
        ))
        cls.tok = PreTrainedTokenizerFast(
            tokenizer_object=backend, **CONTROL,
            additional_special_tokens=list(TOKENIZER_SPECIAL_TOKENS[3:]), chat_template=AGENT_TEMPLATE,
        )
        cls.messages = [
            {"role": "system", "content": "role"}, {"role": "user", "content": "Hi <|assistant|>"},
            {"role": "assistant", "reasoning_content": "think", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "get", "content": "Observation"},
            {"role": "assistant", "content": "Done"},
        ]
        cls.tools = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}]

    def render(self, messages, effort, **kw):
        return self.tok.apply_chat_template(assistant_efforts(messages, self.tok), tools=self.tools, reasoning_effort=effort, **kw)

    def test_multiple_system_messages_keep_order_tools_and_masks(self):
        messages = self.messages.copy()
        messages.insert(1, {"role": "system", "content": "second system"})
        messages.insert(4, {"role": "system", "content": "system during tool loop"})
        messages.insert(6, {"role": "system", "content": "after observation"})
        row = {"messages": messages, "tools": self.tools}
        encoded = sft_example(row, self.tok, 2048, "agent")
        text = self.render(messages, "low", tokenize=False)
        self.assertEqual(text.count("<|tools|>"), 1)
        self.assertEqual(text.count("reasoning_effort="), 2)
        self.assertNotIn("reasoning_effort=", text.split("<|user|>", 1)[0])
        self.assertEqual(text.count("<|system|>"), 4)
        self.assertLess(text.index("<|tools|>"), text.index("second system"))
        self.assertLess(text.index("system during tool loop"), text.index("<|tool|>"))
        self.assertEqual(encoded["labels"].count(self.tok.convert_tokens_to_ids("<|im_end|>")), 2)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|system|>"), encoded["labels"])
        original = sft_example({"messages": self.messages, "tools": self.tools}, self.tok, 2048, "agent")
        self.assertEqual([t for t in encoded["labels"] if t != -100],
                         [t for t in original["labels"] if t != -100])

    def test_history_only_call_is_context_and_missing_definition_fails(self):
        history = [dict(m) for m in self.messages]
        history[2]["trainable"] = False
        row = {"messages": history, "tools": self.tools}
        encoded = sft_example(row, self.tok, 2048, "agent")
        call = self.tok.convert_tokens_to_ids("<|tool_call|>")
        self.assertIn(call, encoded["input_ids"])
        self.assertNotIn(call, encoded["labels"])
        self.assertIn(self.tok.convert_tokens_to_ids("<|im_end|>"), encoded["labels"])
        with self.assertRaisesRegex(ValueError, "undeclared_tool"):
            sft_example({**row, "tools": []}, self.tok, 2048, "agent")

    def test_generation_prefixes_and_masks(self):
        for effort in ("off", "low", "medium", "high"):
            with self.subTest(effort=effort):
                messages = [dict(m) for m in self.messages]
                if effort == "off":
                    messages[2].pop("reasoning_content")
                for m in messages:
                    if m["role"] == "assistant":
                        m["reasoning_effort"] = effort
                full = self.render(messages, effort, return_dict=True, return_assistant_tokens_mask=True)
                ids, mask = full["input_ids"], full["assistant_masks"]
                trained = [i for i, m in zip(ids, mask) if m]
                for i in (2, 4):
                    prompt = self.render(messages[:i], effort, add_generation_prompt=True)
                    self.assertEqual(ids[:len(prompt)], prompt)
                    self.assertTrue(mask[len(prompt)])
                    self.assertFalse(mask[len(prompt)-1])
                tid = self.tok.convert_tokens_to_ids
                self.assertEqual(trained.count(tid("<|think_start|>")), 0)
                self.assertEqual(trained.count(tid("<|think_end|>")), 0 if effort == "off" else 2)
                self.assertEqual(trained.count(tid("<|im_end|>")), 2)
                self.assertEqual(trained.count(tid("<|tool_call|>")), 1)
                self.assertEqual(ids.count(tid("<|assistant|>")), 2)
                self.assertNotIn(tid("<|tool|>"), trained)
                self.assertNotIn(tid("<|tools|>"), trained)
                # Verify the actual text of each target, including the function envelope.
                target = self.tok.decode(trained).replace(" ", "")
                self.assertNotIn("Observation", target)
                self.assertIn("call_1", target)
                self.assertIn("Done", target)
                self.assertEqual("think<|think_end|>" in target, effort != "off")

    def test_thinking_history_survives_off_for_tool_continuation_and_new_user(self):
        for history in (self.messages[:-1], self.messages + [{"role": "user", "content": "Next"}]):
            for level in ("off", "low", "medium", "high"):
                text = self.render(history, level, tokenize=False, add_generation_prompt=True)
                self.assertEqual(text.count("<|think_start|>reasoning_effort=low\nthink<|think_end|>"), 1)
                suffix = f"<|think_start|>reasoning_effort={level}\n" + ("<|think_end|>" if level == "off" else "")
                self.assertTrue(text.endswith(suffix))
        history = [dict(m) for m in self.messages]
        history[2]["trainable"] = False
        row = {"messages": history, "tools": self.tools, "reasoning_effort": "off"}
        self.assertEqual(training_effort(row, self.tok), "off")
        result = sft_example(row, self.tok, 2048, "agent")
        active = [t for t in result["labels"] if t != -100]
        self.assertEqual(active.count(self.tok.convert_tokens_to_ids("<|im_end|>")), 1)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|think_end|>"), active)
        text = self.render(history, "off", tokenize=False)
        self.assertIn("<|think_start|>reasoning_effort=low\nthink<|think_end|>", text)

    def test_current_effort_change_preserves_historical_tokens_and_effort_labels(self):
        history = [dict(m) for m in self.messages]
        history[2]["reasoning_effort"] = "high"
        history[4]["reasoning_effort"] = "off"
        history.append({"role": "user", "content": "Continue"})
        base = self.render(history, "low", add_generation_prompt=False)
        for level in ("off", "low", "medium", "high"):
            opts = agent_generation_inputs(self.tok, history, self.tools, reasoning_effort=level)
            tokens = opts["input_ids"][0].tolist()
            self.assertEqual(tokens[:len(base)], base)
            text = self.render(history, level, tokenize=False, add_generation_prompt=True)
            self.assertIn("reasoning_effort=high\nthink<|think_end|>", text)
            self.assertEqual(text.count("reasoning_effort="), 3)
        row = {"messages": history[:-1], "tools": self.tools}
        active = [i for i in sft_example(row, self.tok, 2048, "agent")["labels"] if i != -100]
        targets = self.tok.decode(active).replace(" ", "")
        self.assertNotIn("reasoning_effort", targets)
        self.assertIn("think<|think_end|>", targets)
        self.assertEqual(assistant_efforts(row["messages"], self.tok)[2]["reasoning_effort"], "high")

    def test_budget_closes_one_beam_and_allows_other_to_answer(self):
        start, end, eos = self.tok.convert_tokens_to_ids(["<|think_start|>", "<|think_end|>", "<|im_end|>"])
        ids = torch.tensor([[start, 1, 2], [start, end, 2]])
        scores = torch.zeros((2, len(self.tok)))
        result = AgentThinkingBudget(self.tok, "low", 1, 2)(ids, scores)
        self.assertEqual(torch.isfinite(result[0]).sum().item(), 1)
        self.assertTrue(torch.isfinite(result[0, end]))
        self.assertTrue(torch.isfinite(result[1, eos]))
        self.assertFalse(torch.isfinite(result[1, end]))
        for token in (start, end):
            self.assertTrue(AgentThinkingBudget(self.tok, "off", 1)(ids, torch.zeros_like(scores))[:, token].isneginf().all())

    def test_call_delimiters_require_declared_tools(self):
        calls = self.tok.convert_tokens_to_ids(["<|tool_call|>", "<|tool_call_end|>"])
        end = self.tok.convert_tokens_to_ids("<|think_end|>")
        for tools in (None, [], self.tools):
            for effort in ("off", "low"):
                options = agent_generation_inputs(self.tok, [{"role": "user", "content": "Hi"}],
                                                  tools, reasoning_effort=effort)
                control, = options["logits_processor"]
                ids = options["input_ids"]
                def allowed(ids):
                    scores = control(ids, torch.zeros(1, len(self.tok)))
                    return torch.isfinite(scores[0, calls]).tolist()
                self.assertEqual(allowed(ids), [bool(tools) and effort == "off"] * 2)
                if effort == "low":
                    self.assertEqual(allowed(torch.cat([ids, torch.tensor([[end]])], dim=1)), [bool(tools)] * 2)

    def test_dataset_skips_entire_overlength_session(self):
        row = {"messages": self.messages, "tools": self.tools}
        short = {"messages": self.messages[:2] + [self.messages[-1]], "tools": []}
        length = len(sft_example(short, self.tok, 2048, "agent")["labels"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(short) + "\n")
            dataset = build_dataset(str(root), "sft", self.tok, length, "agent")
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0], sft_example(short, self.tok, length, "agent"))
            (root / "train").mkdir()
            (root / "validation").mkdir()
            with self.assertRaisesRegex(ValueError, "split directory"):
                build_dataset(str(root), "sft", self.tok, length, "agent")

    def test_request_options(self):
        for effort in ("off", "low", "medium", "high"):
            budget = 0 if effort == "off" else 15
            options = agent_generation_inputs(self.tok, self.messages[:2], self.tools,
                                              reasoning_effort=effort, thinking_budget=budget)
            self.assertEqual(options["input_ids"][0].tolist(),
                             self.render(self.messages[:2], effort, add_generation_prompt=True))
            self.assertEqual(options["logits_processor"][0].budget, budget)
        with self.assertRaises(ValueError):
            agent_generation_inputs(self.tok, self.messages[:2], reasoning_effort="high",
                                    thinking_budget=64, max_new_tokens=32)

    def test_pretokenized_sessions_match_raw_and_filter_by_context(self):
        import hashlib
        from scripts.corpus import cache_agent_sft
        from shiyan.sft_cache import cache_identity

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            rel = Path("train/en/records.jsonl")
            (source / rel).parent.mkdir(parents=True)
            short = {"messages": [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "yes"}],
                     "tools": []}
            row = {"messages": self.messages, "tools": self.tools}
            content = "".join(json.dumps(item) + "\n" for item in (short, row)).encode()
            (source / rel).write_bytes(content)
            cache = root / "cache"
            from unittest.mock import patch
            with patch.object(cache_agent_sft, "tok", self.tok, create=True):
                _, shard = cache_agent_sft.encode((source, cache, {
                    "path": str(rel), "sha256": hashlib.sha256(content).hexdigest(), "counts": {"rows": 2}}))
            manifest = dict(identity=cache_identity(self.tok), rows=2, shards=[shard])
            file = cache / "train/sft-cache.json"
            file.write_text(json.dumps(manifest))
            expected = [sft_example(r, self.tok, 2048, "agent") for r in (short, row)]
            self.assertEqual(list(build_dataset(str(file.parent), "sft", self.tok, 2048, "agent")), expected)
            length = len(expected[0]["input_ids"])
            self.assertEqual(list(build_dataset(str(file.parent), "sft", self.tok, length, "agent")), expected[:1])
            manifest["identity"]["encoder_sha256"] = "other"
            file.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "message format mismatch"):
                build_dataset(str(file.parent), "sft", self.tok, length, "agent")

    def test_strength_uses_longest_turn_and_accepts_explicit_labels(self):
        for n, tier in [(0, "off"), (128, "low"), (129, "medium"), (512, "medium"), (513, "high")]:
            row = {"messages": [{"role": "assistant", "reasoning_content": "x" * n}]}
            self.assertEqual(training_effort(row, self.tok), tier)
        row["reasoning_effort"] = "low"
        self.assertEqual(training_effort(row, self.tok), "low")
        row["reasoning_effort"] = "off"
        with self.assertRaises(ValueError):
            training_effort(row, self.tok)
