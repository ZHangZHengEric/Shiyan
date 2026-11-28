import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from copy import deepcopy
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value, load_dataset

from shiyan.agent import AGENT_TEMPLATE, assistant_efforts
from shiyan.agent_tools import validate_tool_calls
from shiyan.chat import extraction_conversation
from shiyan.tokenizer import read_documents

FEATURES = Features({
    "input_ids": Sequence(Value("int32")),
    "attention_mask": Sequence(Value("int8")),
    "labels": Sequence(Value("int32")),
})
_TOKEN_CHUNK_SIZE = 65_536
_TOKEN_STREAM_FEATURES = Features({
    "input_ids": Sequence(Value("int32")),
    "document_starts": Sequence(Value("int32")),
})


def _example(ids: list[int], labels: list[int]) -> dict:
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def _file_version(path: str) -> tuple[int, int, int]:
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _pretrain_token_stream(path, tokenizer, file_version, chunk_size) -> Iterator[dict]:
    if _file_version(path) != file_version:
        raise ValueError(f"Training data changed before tokenization: {path}")
    tokenizer = deepcopy(tokenizer)
    documents = (text for (text,) in read_documents([path]))
    chunk = []
    document_starts = []
    while texts := list(islice(documents, 128)):
        batch = tokenizer(texts, add_special_tokens=False, split_special_tokens=True, verbose=False)
        for text_ids in batch["input_ids"]:
            document = [tokenizer.bos_token_id, *text_ids, tokenizer.eos_token_id]
            document_starts.append(len(chunk))
            for cursor in range(0, len(document), chunk_size):
                chunk.extend(document[cursor:cursor + chunk_size])
                if len(chunk) >= chunk_size:
                    yield {"input_ids": chunk[:chunk_size], "document_starts": document_starts}
                    chunk = chunk[chunk_size:]
                    document_starts = []
    if _file_version(path) != file_version:
        raise ValueError(f"Training data changed during tokenization: {path}")
    if chunk:
        yield {"input_ids": chunk, "document_starts": document_starts}


class PackedPretrainDataset:
    def __init__(self, tokens: Dataset, length: int):
        self._tokens = tokens.with_format("arrow")
        self._length = length
        tail = self._tokens[-1]["input_ids"][0].values
        self._total = (len(tokens) - 1) * _TOKEN_CHUNK_SIZE + len(tail)

    @property
    def cache_files(self):
        return self._tokens.cache_files

    def __len__(self) -> int:
        return max(1, self._total // self._length)

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        start = index * self._length
        stop = min(start + self._length, self._total)
        first_chunk = start // _TOKEN_CHUNK_SIZE
        last_chunk = (stop - 1) // _TOKEN_CHUNK_SIZE
        rows = self._tokens[first_chunk:last_chunk + 1]
        ids = []
        masked_offsets = [0]
        for offset in range(len(rows)):
            base = (first_chunk + offset) * _TOKEN_CHUNK_SIZE
            left = max(0, start - base)
            right = min(_TOKEN_CHUNK_SIZE, stop - base)
            ids.extend(rows["input_ids"][offset].values.slice(left, right - left).to_pylist())
            starts = rows["document_starts"][offset].values.to_numpy()
            first_boundary = bisect_left(starts, left)
            last_boundary = bisect_left(starts, right, lo=first_boundary)
            masked_offsets.extend(base + boundary - start for boundary in starts[first_boundary:last_boundary])
        labels = ids.copy()
        for offset in masked_offsets:
            labels[offset] = -100
        return _example(ids, labels)


class PackedTokenDataset:
    def __init__(self, path: Path, tokenizer, length: int):
        manifest = json.loads((path / "manifest.json").read_text())
        definition = Path(tokenizer.name_or_path) / "tokenizer.json"
        checksum = sha256(definition.read_bytes()).hexdigest()
        if checksum != manifest["tokenizer_sha256"]:
            raise ValueError(f"Token cache uses a different tokenizer: {path}")
        self._length = length
        self._segments = []
        self._ends = []
        positions = documents = 0
        for name in manifest.get("segments", ["."]):
            folder = path / name
            part = manifest if folder == path else json.loads((folder / "manifest.json").read_text())
            if part["tokenizer_sha256"] != checksum:
                raise ValueError(f"Token cache uses a different tokenizer: {folder}")
            tokens = np.memmap(folder / "tokens.bin", dtype="<u2", mode="r")
            starts = np.memmap(folder / "starts.bin", dtype="<u8", mode="r")
            if len(tokens) != part["positions"] or len(starts) != part["documents"] or starts[0] != 0:
                raise ValueError(f"Incomplete token cache: {folder}")
            self._segments.append((tokens, starts))
            positions += len(tokens)
            documents += len(starts)
            self._ends.append(positions)
        if not positions or positions != manifest["positions"] or documents != manifest["documents"]:
            raise ValueError(f"Incomplete token cache: {path}")

    def __len__(self) -> int:
        return max(1, self._ends[-1] // self._length)

    def __getitem__(self, index: int) -> dict:
        return {key: value.tolist() for key, value in self._sample(index).items()}

    def __getitems__(self, indices: list[int]) -> list[dict]:
        return [self._sample(index) for index in indices]

    def _sample(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self._length
        stop = min(start + self._length, self._ends[-1])
        ids = np.empty(stop - start, dtype=np.int64)
        labels = np.empty_like(ids)
        segment = bisect_right(self._ends, start)
        cursor = start
        while cursor < stop:
            tokens, starts = self._segments[segment]
            base = self._ends[segment] - len(tokens)
            limit = min(stop, self._ends[segment])
            lo, hi = cursor - base, limit - base
            dest = slice(cursor - start, limit - start)
            ids[dest] = tokens[lo:hi]
            labels[dest] = ids[dest]
            # Matching the unsigned dtype avoids copying the memory-mapped boundary index.
            left, right = starts.searchsorted(np.asarray((lo, hi), dtype=starts.dtype))
            labels[dest][starts[left:right] - lo] = -100
            cursor = limit
            segment += 1
        labels[0] = -100
        return {"input_ids": ids, "attention_mask": np.ones_like(ids), "labels": labels}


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
    return _example(ids, labels)


def _encode_sft_rows(batch, indices, *, path, tokenizer, length, sft_format):
    columns = {name: [] for name in FEATURES}
    for line, index in zip(batch["text"], indices):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            for name, value in sft_example(row, tokenizer, length, sft_format).items():
                columns[name].append(value)
        except SessionTooLong as error:
            if sft_format != "agent":
                raise ValueError(f"{path}:{index + 1}: {error}") from error
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{index + 1}: {error}") from error
    return columns


def build_dataset(path: str, stage: str, tokenizer, length: int, sft_format="extraction"):
    path = str(Path(path).resolve())
    if stage == "pretrain":
        if length < 2:
            raise ValueError("Pretraining block length must be at least 2")
        if Path(path).is_dir():
            return PackedTokenDataset(Path(path), tokenizer, length)
        tokens = Dataset.from_generator(
            _pretrain_token_stream,
            gen_kwargs={
                "path": path,
                "tokenizer": tokenizer,
                "file_version": _file_version(path),
                "chunk_size": _TOKEN_CHUNK_SIZE,
            },
            features=_TOKEN_STREAM_FEATURES,
            writer_batch_size=8,
        )
        return PackedPretrainDataset(tokens, length)

    data_files = path
    if sft_format == "agent" and Path(path).is_dir():
        if (Path(path) / "train").is_dir() and (Path(path) / "validation").is_dir():
            raise ValueError("select either the train/ or validation/ split directory")
        data_files = [str(p) for p in sorted(Path(path).rglob("*.jsonl"))]
        if not data_files:
            raise ValueError(f"No JSONL shards in {path}")
    dataset = load_dataset("text", data_files=data_files, split="train")
    input_rows = len(dataset)
    if not len(dataset):
        raise ValueError(f"No input rows in {path}")
    dataset = dataset.map(
        _encode_sft_rows,
        batched=True,
        batch_size=128,
        with_indices=True,
        remove_columns=dataset.column_names,
        features=FEATURES,
        fn_kwargs={"path": path, "tokenizer": tokenizer, "length": length, "sft_format": sft_format},
        desc=f"Tokenizing {Path(path).name}",
    )
    if sft_format == "agent":
        print(f"{path}: kept {len(dataset)}/{input_rows} sessions at context length {length}", flush=True)
    if not len(dataset):
        raise ValueError(f"No usable training examples in {path}")
    return dataset
