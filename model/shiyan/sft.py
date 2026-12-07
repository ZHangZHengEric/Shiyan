"""Render and label a complete supervised conversation."""
from shiyan.sft_protocol import AGENT_TEMPLATE, assistant_efforts
from shiyan.agent_tools import validate_tool_calls
from shiyan.chat import extraction_conversation


class SessionTooLong(ValueError):
    pass


def sft_example(row: dict, tokenizer, length: int, sft_format="extraction") -> dict:
    options = {}
    if sft_format == "agent":
        messages, tools = row["messages"], row["tools"]
        validate_tool_calls(messages, tools, canonical=True)
        turns = sum(m["role"] == "assistant" and m.get("trainable", True) for m in messages)
        if not turns:
            raise ValueError("expected at least one assistant target")
        messages = assistant_efforts(messages, tokenizer, row.get("reasoning_effort"))
        options = {"chat_template": AGENT_TEMPLATE}
    else:
        messages, tools = extraction_conversation(row)
        turns = len(row["turns"])
    encoded = tokenizer.apply_chat_template(
        messages, tools=tools, return_dict=True, return_assistant_tokens_mask=True, **options,
    )
    ids = encoded["input_ids"]
    if len(ids) > length:
        raise SessionTooLong(f"session requires {len(ids)} tokens, limit is {length}")
    labels = [token if trained else -100 for token, trained in zip(
        ids, encoded["assistant_masks"], strict=True,
    )]
    turn_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if labels.count(turn_end_id) != turns:
        raise ValueError("chat template must supervise the end of each trainable assistant turn")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
