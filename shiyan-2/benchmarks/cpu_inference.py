"""Compare eager FP32 CPU prefill and cached decode on identical token IDs."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from shiyan2.final_readout import Shiyan2Config, Shiyan2ForCausalLM


@torch.inference_mode()
def measure(forward, ids, prompt_length):
    start = time.perf_counter()
    cache = forward(ids[:, :prompt_length], None)
    prefill = time.perf_counter() - start
    start = time.perf_counter()
    for token in ids[:, prompt_length:].split(1, dim=1):
        cache = forward(token, cache)
    return prefill * 1000, (ids.size(1) - prompt_length) / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout-mode", choices=("top_p", "top4"), default="top_p")
    args = parser.parse_args()
    torch.manual_seed(1729)
    torch.set_num_threads(4)
    config = AutoConfig.from_pretrained(root.parent / "configs/model-44m.json")
    baseline = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
    candidate = Shiyan2ForCausalLM(Shiyan2Config(readout_mode=args.readout_mode)).eval()
    runners = {
        "Shiyan": lambda ids, past: baseline(ids, past_key_values=past, use_cache=True).past_key_values,
        "Shiyan-2": lambda ids, past: candidate(ids, past=past, use_cache=True).cache,
    }
    for length in (128, 1024):
        tokens = torch.randint(config.vocab_size, (1, length + 32))
        samples = {name: [] for name in runners}
        for i in range(8):
            for name in (list(runners) if i % 2 == 0 else reversed(runners)):
                timing = measure(runners[name], tokens, length)
                if i:
                    samples[name].append(timing)
        for name, timings in samples.items():
            prefill, decode = map(statistics.median, zip(*timings))
            print(f"{length=} {name}: prefill_ms={prefill:.2f} decode_tok_s={decode:.2f}", flush=True)


if __name__ == "__main__":
    main()
