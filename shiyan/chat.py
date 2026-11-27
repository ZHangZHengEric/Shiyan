import json

EXTRACTION_TOOL = "submit_extraction"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def extraction_conversation(row: dict) -> tuple[list[dict], list[dict]]:
    if not isinstance(row["prompt"], str) or not isinstance(row["schema"], dict):
        raise ValueError("expected a prompt string and a schema object")
    turns = row["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("expected a nonempty turns array")
    tools = [{
        "type": "function",
        "function": {
            "name": EXTRACTION_TOOL,
            "description": "提交截至当前轮的完整抽取结果。",
            "parameters": row["schema"],
        },
    }]
    messages = [{"role": "system", "content": row["prompt"]}]
    for turn in turns:
        if not isinstance(turn["source"], str) or not isinstance(turn["target_snapshot"], dict):
            raise ValueError("expected a turn source string and a target_snapshot object")
        user_data = {key: turn[key] for key in ("message_id", "speaker") if key in turn}
        user_data["text"] = turn["source"]
        _json(turn["target_snapshot"])  # Reject non-finite numbers before rendering JSON in Jinja.
        messages.append({"role": "user", "content": _json(user_data)})
        messages.append({
            "role": "assistant",
            "tool_calls": [{
                "type": "function",
                "function": {"name": EXTRACTION_TOOL, "arguments": turn["target_snapshot"]},
            }],
        })
    return messages, tools
