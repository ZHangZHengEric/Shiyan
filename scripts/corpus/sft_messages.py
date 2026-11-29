"""Adapt instruction-response records without losing the separate user input."""


def instruction_messages(row):
    instruction = row["instruction"]
    extra = row.get("input")
    if not isinstance(instruction, str) or (extra is not None and not isinstance(extra, str)):
        raise ValueError("nontext_instruction_input")
    if extra:
        instruction = instruction + "\n\n" + extra if instruction else extra
    return [{"role": "user", "content": instruction},
            {"role": "assistant", "content": row["response"], "reasoning_content": row.get("thinking", "")}]
