"""Identify and open pretokenized full-session Arrow shards for Agent SFT."""
import hashlib
import inspect
import json
from pathlib import Path

from shiyan.sft_protocol import AGENT_TEMPLATE, assistant_efforts
from shiyan.sft import sft_example


def cache_identity(tokenizer):
    definition = json.loads(tokenizer.backend_tokenizer.to_str())
    for transient in ("truncation", "padding"):
        definition.pop(transient, None)
    payload = json.dumps([definition, tokenizer.special_tokens_map], sort_keys=True, ensure_ascii=False)
    encoder = AGENT_TEMPLATE + inspect.getsource(assistant_efforts) + inspect.getsource(sft_example)
    return {
        "format": "shiyan-agent-arrow-v1",
        "tokenizer_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "encoder_sha256": hashlib.sha256(encoder.encode()).hexdigest(),
    }


def load_sft_cache(folder: Path, tokenizer, length):
    import numpy as np
    import pyarrow.compute as pc
    from datasets import Dataset, concatenate_datasets

    receipt = json.loads((folder / "sft-cache.json").read_bytes())
    if receipt["identity"] != cache_identity(tokenizer):
        raise ValueError(f"SFT cache tokenizer or message format mismatch: {folder}")
    parts = []
    total = 0
    for shard in receipt["shards"]:
        path = folder / shard["file"]
        if path.stat().st_size != shard["bytes"]:
            raise ValueError(f"Incomplete SFT cache shard: {path}")
        dataset = Dataset.from_file(str(path))
        if len(dataset) != shard["rows"]:
            raise ValueError(f"SFT cache row count mismatch: {path}")
        total += len(dataset)
        if shard["max_length"] > length:
            sizes = pc.list_value_length(dataset.data.column("input_ids")).to_numpy()
            dataset = dataset.select(np.flatnonzero(sizes <= length), keep_in_memory=True)
        if len(dataset):
            parts.append(dataset)
    if total != receipt["rows"] or not parts:
        raise ValueError(f"Empty or incomplete SFT cache at length {length}: {folder}")
    joined = concatenate_datasets(parts)
    print(f"{folder}: kept {len(joined)}/{total} cached sessions at context length {length}", flush=True)
    return joined
