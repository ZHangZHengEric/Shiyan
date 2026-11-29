import copy
import unittest

from scripts.corpus.derive_direct_sft import direct_variant


class DirectVariantTests(unittest.TestCase):
    def test_masked_reasoning_is_removed_while_tool_history_is_preserved(self):
        call = {"function": {"name": "lookup", "arguments": "{}"}, "id": "c1"}
        row = {
            "provenance": {"raw_row": 10},
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [
                {"role": "user", "content": "先查一下。"},
                {
                    "role": "assistant",
                    "content": "",
                    "trainable": False,
                    "reasoning_content": "历史推理",
                    "tool_calls": [call],
                },
                {"role": "tool", "content": "有记录。", "tool_call_id": "c1"},
                {"role": "assistant", "content": "查到了。"},
            ],
        }
        original = copy.deepcopy(row)
        off = direct_variant(row)
        self.assertEqual(row, original)
        self.assertEqual(off["tools"], row["tools"])
        self.assertEqual(off["messages"][0], row["messages"][0])
        self.assertEqual(off["messages"][2], row["messages"][2])
        self.assertEqual(
            off["messages"][1],
            {
                "role": "assistant",
                "content": "",
                "trainable": False,
                "reasoning_effort": "off",
                "tool_calls": [call],
            },
        )
        self.assertEqual(
            off["messages"][3], {**row["messages"][3], "reasoning_effort": "off"}
        )
        self.assertIsNone(direct_variant(off))

    def test_explicit_empty_thinking_and_native_direct(self):
        row = {
            "provenance": {"raw_row": 5},
            "tools": [],
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
            ],
        }
        self.assertIsNone(direct_variant(row))
        self.assertIsNone(direct_variant(dict(row, reasoning_effort="off")))
        off = direct_variant(dict(row, reasoning_effort="low"))
        self.assertEqual(off["messages"][-1]["reasoning_effort"], "off")
        self.assertEqual(off["provenance"], {"raw_row": 5, "variant": "derived_direct"})
