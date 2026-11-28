"""Tokenize every sampled train/validation preview and independently reconstruct its labels."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from shiyan.agent import assistant_efforts, training_effort
from shiyan.data import sft_example


def expected_target(row, effort, tokenizer=None):
    def safe(text):
        return text.replace("<|", "\\u003c|")

    pieces = []
    messages = (assistant_efforts(row["messages"], tokenizer, row.get("reasoning_effort"))
                if tokenizer is not None else row["messages"])
    for m in messages:
        if m["role"] != "assistant" or not m.get("trainable", True):
            continue
        if m.get("reasoning_effort", effort) != "off":
            pieces.extend([safe(m.get("reasoning_content", "")), "<|think_end|>"])
        pieces.append(safe(m["content"]))
        for call in m.get("tool_calls", []):
            wire = json.dumps(call, ensure_ascii=False, separators=(",", ":"))
            pieces.extend(["<|tool_call|>", safe(wire), "<|tool_call_end|>"])
        pieces.append("<|im_end|>")
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previews", type=Path)
    parser.add_argument("tokenizer_dir")
    parser.add_argument("output", type=Path)
    parser.add_argument("--context-length", type=int, default=2048)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    groups = defaultdict(Counter)
    with gzip.open(args.previews, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            effort = training_effort(row, tok)
            sample = sft_example(row, tok, 2**31-1, "agent")
            trained = [token for token in sample["labels"] if token != -100]
            text = tok.decode(trained, clean_up_tokenization_spaces=False)
            if text != expected_target(row, effort, tok):
                position = row["provenance"].get("raw_row", row["provenance"].get("source_row"))
                raise ValueError(f"Wrong targets: {row['source']} {position}")
            c = groups[(row["source"], row["split"])]
            c["reviewed"] += 1
            c["fits_context"] += len(sample["labels"]) <= args.context_length
            c[effort] += 1
    result = dict(context_length=args.context_length, totals=dict(sum(groups.values(), Counter())),
                  shards=[dict(file=s, split=p, **v) for (s, p), v in groups.items()])
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(result["totals"])


if __name__ == "__main__":
    main()
