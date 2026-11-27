import json
from collections.abc import Iterator
from pathlib import Path

from datasets import Features, Sequence, Value, load_dataset

from shiyan.chat import extraction_conversation
from shiyan.tokenizer import encode_text

FEATURES = Features({
    "input_ids": Sequence(Value("int32")),
    "attention_mask": Sequence(Value("int8")),
    "labels": Sequence(Value("int32")),
})


def _example(ids: list[int], labels: list[int]) -> dict:
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def pretrain_examples(row: dict, tokenizer, length: int) -> Iterator[dict]:
    text = row["text"]
    if not isinstance(text, str) or not text:
        raise ValueError("expected a nonempty text field")
    tokens = [tokenizer.bos_token_id, *encode_text(tokenizer, text), tokenizer.eos_token_id]
    for start in range(0, len(tokens) - 1, length - 1):
        block = tokens[start:start + length]
        yield _example(block, [-100, *block[1:]])


def sft_example(row: dict, tokenizer, length: int) -> dict:
    messages, tools = extraction_conversation(row)
    encoded = tokenizer.apply_chat_template(
        messages, tools=tools, return_dict=True, return_assistant_tokens_mask=True,
    )
    ids = encoded["input_ids"]
    if len(ids) > length:
        raise ValueError(f"session requires {len(ids)} tokens, limit is {length}")
    labels = [token if trained else -100 for token, trained in zip(
        ids, encoded["assistant_masks"], strict=True,
    )]
    turn_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if labels.count(turn_end_id) != len(row["turns"]):
        raise ValueError("chat template must supervise the end of every assistant tool call")
    return _example(ids, labels)


def _encode_rows(batch, indices, *, path, stage, tokenizer, length):
    columns = {name: [] for name in FEATURES}
    for line, index in zip(batch["text"], indices):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            examples = (sft_example(row, tokenizer, length),) if stage == "sft" else (
                pretrain_examples(row, tokenizer, length)
            )
            for example in examples:
                for name, value in example.items():
                    columns[name].append(value)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{index + 1}: {error}") from error
    return columns


def build_dataset(path: str, stage: str, tokenizer, length: int):
    dataset = load_dataset("text", data_files=str(Path(path).resolve()), split="train")
    if not len(dataset):
        raise ValueError(f"No input rows in {path}")
    dataset = dataset.map(
        _encode_rows,
        batched=True,
        batch_size=128,
        with_indices=True,
        remove_columns=dataset.column_names,
        features=FEATURES,
        fn_kwargs={"path": path, "stage": stage, "tokenizer": tokenizer, "length": length},
        desc=f"Tokenizing {Path(path).name}",
    )
    if not len(dataset):
        raise ValueError(f"No usable training examples in {path}")
    return dataset
