"""Prompt and decoding controls for the general agent SFT format."""
from importlib.resources import files

from transformers import LogitsProcessor

from shiyan.tokenizer import TOKENIZER_SPECIAL_TOKENS

EFFORTS = ("off", "low", "medium", "high")
AGENT_TEMPLATE = files("shiyan").joinpath("agent_chat_template.jinja").read_text(encoding="utf-8")
# Only these reserved tokens can appear in an agent completion.
AGENT_OUTPUT_TOKENS = ("<|think_end|>", "<|tool_call_end|>")


def assistant_efforts(messages, tokenizer, legacy_effort=None):
    """Copy assistant messages and label each turn independently without changing the caller's history."""
    if legacy_effort is not None and legacy_effort not in EFFORTS:
        raise ValueError("invalid reasoning_effort")
    result, unlabeled = [], []
    for message in messages:
        if message["role"] != "assistant":
            result.append(message)
            continue
        m = dict(message)
        trace = m.get("reasoning_content") or ""
        level = m.get("reasoning_effort")
        if level is None and m.get("trainable", True):
            level = legacy_effort
        if level is not None:
            if level not in EFFORTS or (level == "off" and trace.strip()):
                raise ValueError("reasoning_effort conflicts with the assistant trace")
            m["reasoning_effort"] = level
        elif trace.strip():
            unlabeled.append(m)
        else:
            m["reasoning_effort"] = "off"
        result.append(m)
    if unlabeled:
        lengths = tokenizer([m["reasoning_content"] for m in unlabeled], add_special_tokens=False,
                            verbose=False, return_length=True)["length"]
        for m, length in zip(unlabeled, lengths, strict=True):
            m["reasoning_effort"] = "low" if length <= 128 else "medium" if length <= 512 else "high"
    return result


def training_effort(row, tokenizer):
    """Summarize the highest supervised turn for corpus reports."""
    messages = assistant_efforts(row["messages"], tokenizer, row.get("reasoning_effort"))
    levels = [m["reasoning_effort"] for m in messages if m["role"] == "assistant" and m.get("trainable", True)]
    return max(levels, key=EFFORTS.index, default="off")


class AgentThinkingBudget(LogitsProcessor):
    """For a fresh assistant turn, constrain only the generated thinking segment."""

    def __init__(self, tokenizer, effort, prompt_length, budget=None):
        if effort not in EFFORTS or (budget is not None and budget < 0):
            raise ValueError("invalid reasoning effort or thinking budget")
        self.effort = effort
        self.budget = budget
        self.prompt_length = prompt_length
        self.end, self.turn_end, self.call, self.call_end = tokenizer.convert_tokens_to_ids(
            ["<|think_end|>", "<|im_end|>", "<|tool_call|>", "<|tool_call_end|>"]
        )

        allowed = {self.end, self.turn_end, self.call, self.call_end}
        self.blocked = sorted(set(tokenizer.convert_tokens_to_ids(list(TOKENIZER_SPECIAL_TOKENS))) - allowed)

    def __call__(self, input_ids, scores):
        # Both modes are prefilled. Never generate another opening delimiter.
        scores[:, self.blocked] = -float("inf")
        if self.effort == "off":
            scores[:, self.end] = -float("inf")
            return scores
        suffix = input_ids[:, self.prompt_length:]
        closed = (suffix == self.end).any(dim=1)
        scores[closed, self.end] = -float("inf")
        scores[~closed, self.turn_end] = -float("inf")
        scores[~closed, self.call] = -float("inf")
        scores[~closed, self.call_end] = -float("inf")
        if self.budget is not None and suffix.shape[1] >= self.budget:
            scores[~closed] = -float("inf")
            scores[~closed, self.end] = 0
        return scores


def agent_generation_inputs(tokenizer, messages, tools=None, *, reasoning_effort="off",
                            thinking_budget=None, max_new_tokens=256, device=None):
    """Build kwargs for model.generate for one new assistant turn on an agent checkpoint."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if reasoning_effort == "off" and thinking_budget not in (None, 0):
        raise ValueError("off mode requires a zero or unspecified thinking_budget")
    if reasoning_effort != "off" and thinking_budget is not None and thinking_budget + 2 > max_new_tokens:
        raise ValueError("reserve generation space for the thinking delimiter and answer")
    encoded = tokenizer.apply_chat_template(
        assistant_efforts(messages, tokenizer), tools=tools, chat_template=AGENT_TEMPLATE, reasoning_effort=reasoning_effort,
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    if device is not None:
        encoded = encoded.to(device)
    control = AgentThinkingBudget(tokenizer, reasoning_effort, encoded["input_ids"].shape[1], thinking_budget)
    return {**encoded, "max_new_tokens": max_new_tokens, "logits_processor": [control],
            "eos_token_id": tokenizer.convert_tokens_to_ids("<|im_end|>")}
