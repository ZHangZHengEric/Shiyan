"""Canonical Agent prompt and per-turn effort labels shared by training and inference."""
from importlib.resources import files

EFFORTS = ("off", "low", "medium", "high")
AGENT_TEMPLATE = files("shiyan").joinpath("agent_chat_template.jinja").read_text(encoding="utf-8")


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
