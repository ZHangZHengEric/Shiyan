"""Run the agent SFT tokenizer and compare every supervised target in named JSONL shards."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from transformers import AutoTokenizer

from shiyan.agent import training_effort
from shiyan.data import sft_example
from scripts.corpus.check_agent_previews import expected_target


@lru_cache(maxsize=1)
def load_tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def verify(job):
    pool, rel, tokenizer_dir, window = job
    tokenizer = load_tokenizer(tokenizer_dir)
    lengths, supervised = [], 0
    digest = hashlib.sha256()
    with (pool / rel).open("rb") as data:
        for number, line in enumerate(data, 1):
            digest.update(line)
            row = json.loads(line)
            labels = sft_example(row, tokenizer, 2**31 - 1, "agent")["labels"]
            active = [label for label in labels if label != -100]
            decoded = tokenizer.decode(active, clean_up_tokenization_spaces=False)
            if decoded != expected_target(row, training_effort(row, tokenizer), tokenizer):
                raise ValueError(f"wrong targets at {rel}:{number}")
            lengths.append(len(labels))
            supervised += len(active)
    lengths.sort()
    return dict(
        path=str(rel),
        rows=len(lengths),
        sha256=digest.hexdigest(),
        tokens=sum(lengths),
        supervised_tokens=supervised,
        median_tokens=lengths[len(lengths) // 2],
        p95_tokens=lengths[math.ceil(len(lengths) * 0.95) - 1],
        max_tokens=lengths[-1],
        over_window=sum(n > window for n in lengths),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, nargs="+", help="Paths relative to the pool")
    parser.add_argument("--window", type=int, default=262144)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        files = list(ex.map(verify, [(a.pool, p, a.tokenizer, a.window) for p in a.shards]))
    result = dict(
        tokenizer_sha256=hashlib.sha256((a.tokenizer / "tokenizer.json").read_bytes()).hexdigest(),
        context_length=a.window,
        files=files,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"verified {sum(r['rows'] for r in files)} rows in {len(files)} shards", flush=True)


if __name__ == "__main__":
    main()
