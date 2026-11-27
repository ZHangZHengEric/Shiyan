import json
from collections.abc import Iterator
from copy import deepcopy
from itertools import islice
from pathlib import Path

from datasets import Dataset, Features, Sequence, Value, load_dataset

from shiyan.chat import extraction_conversation
from shiyan.tokenizer import read_documents

FEATURES = Features({
    "input_ids": Sequence(Value("int32")),
    "attention_mask": Sequence(Value("int8")),
    "labels": Sequence(Value("int32")),
})


def _example(ids: list[int], labels: list[int]) -> dict:
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def _file_version(path: str) -> tuple[int, int, int]:
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _packed_pretrain(path, tokenizer, length, file_version) -> Iterator[dict]:
    if _file_version(path) != file_version:
        raise ValueError(f"Training data changed before tokenization: {path}")
    tokenizer = deepcopy(tokenizer)
    documents = (text for (text,) in read_documents([path]))
    block = []
    labels = []
    emitted = False
    while texts := list(islice(documents, 128)):
        batch = tokenizer(texts, add_special_tokens=False, split_special_tokens=True, verbose=False)
        for text_ids in batch["input_ids"]:
            document = [tokenizer.bos_token_id, *text_ids, tokenizer.eos_token_id]
            cursor = 0
            while cursor < len(document):
                cursor_end = cursor + min(length - len(block), len(document) - cursor)
                chunk = document[cursor:cursor_end]
                mask_first = not block or cursor == 0
                block.extend(chunk)
                labels.extend([-100, *chunk[1:]] if mask_first else chunk)
                cursor = cursor_end
                if len(block) == length:
                    yield _example(block, labels)
                    block, labels = [], []
                    emitted = True
    if not emitted and block:
        yield _example(block, labels)
    if _file_version(path) != file_version:
        raise ValueError(f"Training data changed during tokenization: {path}")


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


def _encode_sft_rows(batch, indices, *, path, tokenizer, length):
    columns = {name: [] for name in FEATURES}
    for line, index in zip(batch["text"], indices):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            for name, value in sft_example(row, tokenizer, length).items():
                columns[name].append(value)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{index + 1}: {error}") from error
    return columns


def build_dataset(path: str, stage: str, tokenizer, length: int):
    path = str(Path(path).resolve())
    if stage == "pretrain":
        if length < 2:
            raise ValueError("Pretraining block length must be at least 2")
        return Dataset.from_generator(
            _packed_pretrain,
            gen_kwargs={
                "path": path,
                "tokenizer": tokenizer,
                "length": length,
                "file_version": _file_version(path),
            },
            features=FEATURES,
        )

    dataset = load_dataset("text", data_files=path, split="train")
    if not len(dataset):
        raise ValueError(f"No input rows in {path}")
    dataset = dataset.map(
        _encode_sft_rows,
        batched=True,
        batch_size=128,
        with_indices=True,
        remove_columns=dataset.column_names,
        features=FEATURES,
        fn_kwargs={"path": path, "tokenizer": tokenizer, "length": length},
        desc=f"Tokenizing {Path(path).name}",
    )
    if not len(dataset):
        raise ValueError(f"No usable training examples in {path}")
    return dataset
