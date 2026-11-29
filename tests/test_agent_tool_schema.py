import copy
import json
import unittest

from scripts.corpus.prepare_raw_agent_shards import normalize
from shiyan.agent_tools import validate_tool_calls


class ToolSchemaTest(unittest.TestCase):
    def setUp(self):
        self.tool = {"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "required": ["ids"], "additionalProperties": False,
            "properties": {"ids": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/id"}}},
            "$defs": {"id": {"type": "integer", "minimum": 1}}}}}
        self.messages = [
            {"role": "user", "content": "请查询编号。", "tools": [self.tool]},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "source",
             "function": {"name": "lookup", "arguments": '{"ids":[1]}'}}], "loss_mask": 0},
            {"role": "tool", "content": "有记录", "tool_call_id": "source"},
            {"role": "assistant", "content": "查到了一条记录。"},
        ]

    def test_encoded_step_and_parallel_ids(self):
        self.messages[1]["tool_calls"].append({"type": "function", "id": "other", "function": {
            "name": "lookup", "arguments": {"ids": [2]}}})
        self.messages.insert(2, {"role": "tool", "content": "第二条", "tool_call_id": "other"})
        row, calls = normalize({"conversations": list(map(json.dumps, self.messages))})
        self.assertEqual(row["tools"], [self.tool])
        self.assertEqual(calls, 2)
        self.assertFalse(row["messages"][1]["trainable"])
        self.assertEqual([x["tool_call_id"] for x in row["messages"] if x["role"] == "tool"],
                         ["call_2", "call_1"])

    def test_explicit_historical_effort_survives_conversion(self):
        self.messages[1]["reasoning_content"] = "查找编号"
        self.messages[1]["reasoning_effort"] = "high"
        row, _ = normalize({"messages": self.messages})
        self.assertEqual(row["messages"][1]["reasoning_effort"], "high")
        self.assertEqual(row["messages"][1]["reasoning_content"], "查找编号")

    def test_stepfun_self_introduction_and_third_party_discussion(self):
        for text in ("你好！我是 **Step**，由 **阶跃星辰（StepFun）** 开发。",
                     "I’m **Step**, a large language model developed by StepFun."):
            with self.assertRaisesRegex(ValueError, "identity_claim_assistant"):
                normalize({"instruction": "介绍一下你的能力", "response": text})
        for text in ("Step 是阶跃星辰发布的模型。", "Step 1: download the StepFun model."):
            row, _ = normalize({"instruction": "介绍一下这个模型", "response": text})
            self.assertEqual(row["messages"][-1]["content"], text)

    def test_supervision_flags_and_instruction_payload(self):
        for key in ("trainable", "loss", "loss_mask", "weight"):
            with self.subTest(key=key):
                history = copy.deepcopy(self.messages)
                history[1]["loss_mask"] = 1
                history[1][key] = "0"
                result, _ = normalize({"messages": history})
                self.assertFalse(result["messages"][1]["trainable"])
                history[-1]["trainable"] = False
                with self.assertRaisesRegex(ValueError, "no_supervised_assistant"):
                    normalize({"messages": history})
        row, _ = normalize({"instruction": "求和", "input": "18, 7", "response": "25"})
        self.assertEqual(row["messages"][0]["content"], "求和\n\n18, 7")

    def test_no_invented_definitions_and_no_downgrade_to_chat(self):
        m = copy.deepcopy(self.messages)
        del m[0]["tools"]
        with self.assertRaisesRegex(ValueError, "undeclared"):
            normalize({"messages": m})
        m[1].pop("tool_calls")
        m[1]["content"] = '<tool_call>{"name":"lookup","arguments":{"ids":[1]}}</tool_call>'
        with self.assertRaisesRegex(ValueError, "undeclared"):
            normalize({"messages": m})
        m[1]["content"] = "<function=lookup>"
        with self.assertRaisesRegex(ValueError, "unparsed"):
            normalize({"messages": m})

    def test_schema_constraints_and_duplicate_arguments(self):
        f = self.messages[1]["tool_calls"][0]["function"]
        for bad in ['{"ids":[true]}', '{"ids":[0]}', '{"ids":[]}', '{"ids":[1],"extra":3}', '{}',
                    '{"ids":[],"ids":[1]}', '{"ids":[NaN]}']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                f["arguments"] = bad
                validate_tool_calls(self.messages, [self.tool])
        self.tool["function"]["parameters"]["$ref"] = "https://example.invalid/schema"
        with self.assertRaisesRegex(ValueError, "external_tool_schema_ref"):
            validate_tool_calls([], [self.tool])

    def test_system_updates_preserve_history_and_pending_ids(self):
        self.messages.insert(0, {"role": "system", "content": "规则一"})
        self.messages.insert(1, {"role": "system", "content": "规则二"})
        self.messages.insert(4, {"role": "system", "content": "稍后按订单编号回答。"})
        p, calls = normalize({"messages": self.messages})
        self.assertEqual(calls, 1)
        self.assertEqual([m["role"] for m in p["messages"]],
                         ["system", "system", "user", "assistant", "system", "tool", "assistant"])
        validate_tool_calls(p["messages"], p["tools"], canonical=True)

    def test_declared_terminal_finish_requires_no_synthetic_result(self):
        t = {"type": "function", "function": {"name": "finish", "description": "Signal task completion.",
             "parameters": {"type": "object", "properties": {}}}}
        m = [{"role": "user", "content": "完成工作"}, {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "finish", "arguments": {}}}]}]
        result, calls = normalize({"tools": [t], "messages": m})
        self.assertEqual(calls, 1)
        self.assertEqual([r["role"] for r in result["messages"]], ["user", "assistant"])
        validate_tool_calls(result["messages"], result["tools"], canonical=True)
        t["function"]["description"] = "Looks up the finish used on a surface."
        with self.assertRaisesRegex(ValueError, "missing_final_answer"):
            normalize({"tools": [t], "messages": m})

    def test_missing_schema_unmatched_result_and_chat(self):
        t = copy.deepcopy(self.tool)
        t["function"].pop("parameters")
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_tool_calls([], [t])
        self.messages[2]["tool_call_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unmatched"):
            normalize({"messages": self.messages})
        simple, n = normalize({"instruction": "你好", "response": "你好！"})
        self.assertEqual((simple["tools"], n), ([], 0))
