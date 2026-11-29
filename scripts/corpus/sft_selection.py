"""Language routing and exact training-payload deduplication for raw SFT intake."""

import hashlib
import json
import re

import pycld2

if __package__:
    from .sft_messages import instruction_messages
else:
    from sft_messages import instruction_messages

HAN = re.compile(r"[\u3400-\u9fff]")
KANA_HANGUL = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
NON_PROSE = re.compile(
    r"```.*?(?:```|$)|<think>.*?(?:</think>|$)|\$\$.*?(?:\$\$|$)", re.S
)
ENGLISH_SHORT = re.compile(
    r"(?:hi|hey|hello|thanks|thank you|bye|good (?:morning|night))\b[\W]*", re.I
)
ENGLISH_WORD = re.compile(
    r"\b(?:the|what|why|how|you|please|given|which|compute|answer|write|translate|calculate)\b",
    re.I,
)


def language(text):
    if not isinstance(text, str):
        return "und"
    visible = NON_PROSE.sub(" ", text).strip()[:4096]
    if not visible:
        return "und"
    han = len(HAN.findall(visible))
    words = re.findall("[a-zA-Z]+", visible)
    if ENGLISH_SHORT.fullmatch(visible):
        return "en"
    if han and not KANA_HANGUL.search(visible) and han >= max(1, len(words) // 2):
        return "zh"
    try:
        reliable, _, parts = pycld2.detect(visible, bestEffort=False)
    except pycld2.error:
        reliable = False
    if reliable:
        tag = parts[0][1]
        return "zh" if tag in {"zh", "zh-Hant"} else tag
    if not han and len(words) >= 3 and ENGLISH_WORD.search(visible):
        return "en"
    return "und"


def classify(row):
    """Return a language and rejection reason. Uncertain language stays eligible."""
    if not isinstance(row, dict):
        return None, "invalid_record"
    messages = row.get("messages", row.get("conversations"))
    if messages is None and "instruction" in row and "response" in row:
        try:
            messages = instruction_messages(row)
        except ValueError as error:
            return None, str(error)
    if not isinstance(messages, list):
        return None, "invalid_messages"
    try:
        messages = [json.loads(m) if isinstance(m, str) else m for m in messages]
    except ValueError:
        return None, "invalid_messages"
    if not all(isinstance(m, dict) for m in messages):
        return None, "invalid_messages"
    roles = {m.get("role") for m in messages if isinstance(m.get("role"), str)}
    if not {"user", "assistant"} <= roles:
        return None, "missing_user_or_assistant"
    # Prefer the request language, even for translation. Use later user turns or the
    # answer when the first request is only a formula, a code block or punctuation.
    for role in ("user", "assistant"):
        for message in messages:
            if message.get("role") == role:
                tag = language(message.get("content"))
                if tag in {"zh", "en"}:
                    return tag, None
    return "und", None


def training_key(row):
    # Do not normalize whitespace in code, collapse different reasoning traces,
    # or merge tool invocations that were made against different declarations.
    fields = (
        "messages",
        "conversations",
        "instruction",
        "input",
        "response",
        "thinking",
        "tools",
        "functions",
        "reasoning_effort",
        "metadata",
        "filter_reason",
    )
    payload = {key: row[key] for key in fields if key in row}
    data = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode()).digest()
