import unittest

from scripts.corpus.sft_selection import classify, training_key


def chat(user, assistant):
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


class SelectionTests(unittest.TestCase):
    def test_short_and_cross_language_turns(self):
        for user, reply, lang in [
            ("你好", "你好！", "zh"),
            ("您好", "可以帮您什么？", "zh"),
            ("谢谢", "不客气。", "zh"),
            ("Hi", "Hello!", "en"),
            ("请把早安译成英文", "Good morning.", "zh"),
            ("Translate this to Chinese: good night", "晚安。", "en"),
            ("2+2", "4", "und"),
            ("?", "请发给我原文。", "zh"),
        ]:
            with self.subTest(user=user):
                self.assertEqual(classify(chat(user, reply)), (lang, None))

    def test_no_visible_answer_required_for_tool_selection(self):
        row = chat("查下明天的天气", "")
        row["messages"][-1]["tool_calls"] = [
            {"function": {"name": "weather", "arguments": "{}"}}
        ]
        self.assertEqual(classify(row), ("zh", None))

    def test_key_preserves_training_semantics(self):
        instruction = {"instruction": "概括原文", "input": "春天到了。", "response": "春至。"}
        self.assertNotEqual(training_key(instruction), training_key(dict(instruction, input="另一段原文")))
        self.assertEqual(classify(instruction), ("zh", None))
        row = chat("请检查这段代码", "  return value")
        self.assertEqual(training_key(row), training_key(dict(row)))
        self.assertNotEqual(
            training_key(row), training_key(chat("请检查这段代码", "return value"))
        )
        for change in ({"tools": [{"name": "other"}]}, {"reasoning_effort": "high"}):
            self.assertNotEqual(training_key(row), training_key(dict(row, **change)))
        trace = chat("请检查这段代码", "  return value")
        trace["messages"][-1]["reasoning_content"] = "检查缩进"
        self.assertNotEqual(training_key(row), training_key(trace))

    def test_invalid_messages_have_a_reason(self):
        self.assertEqual(
            classify({"messages": ["not-json"]}), (None, "invalid_messages")
        )
        self.assertEqual(
            classify({"messages": []}), (None, "missing_user_or_assistant")
        )
