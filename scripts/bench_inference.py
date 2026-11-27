"""Measure single-request latency with identical token IDs on vLLM and Mac MPS."""

import argparse
import json
import random
import statistics
import time
import urllib.request


def http_runner(base_url):
    def run(prompt, count):
        payload = {
            "model": "shiyan", "prompt": prompt, "max_tokens": count, "temperature": 0,
            "ignore_eos": True, "stream": True, "return_token_ids": True,
        }
        request = urllib.request.Request(
            base_url.rstrip("/") + "/v1/completions", json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        stamps = []
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)["choices"][0]
                stamps.extend([time.perf_counter()] * len(chunk.get("token_ids") or []))
        return start, stamps
    return run


def mps_runner(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal GPU unavailable")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("mps").eval()

    class Timer:
        def __init__(self):
            self.prompt = True
            self.stamps = []

        def put(self, ids):
            if self.prompt:  # generate() streams the input before its first forward pass.
                self.prompt = False
                return
            self.stamps.append(time.perf_counter())  # generate() has copied ids to CPU.

        def end(self):
            pass

    @torch.inference_mode()
    def run(prompt, count):
        inputs = torch.tensor([prompt], device="mps")
        timer = Timer()
        torch.mps.synchronize()
        start = time.perf_counter()
        model.generate(inputs, do_sample=False, use_cache=True, min_new_tokens=count,
                       max_new_tokens=count, streamer=timer)
        return start, timer.stamps
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url", help="vLLM base URL, e.g. http://127.0.0.1:8000")
    mode.add_argument("--mps", metavar="CHECKPOINT", help="local Transformers checkpoint")
    parser.add_argument("--inputs", type=int, nargs="+", default=[128, 1024])
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if min(args.inputs) < 1 or args.output < 2 or args.runs < 1:
        parser.error("input lengths and runs must be positive; output must be at least 2")
    run = http_runner(args.url) if args.url else mps_runner(args.mps)
    for length in args.inputs:
        samples = []
        for i in range(args.runs + 1):
            rng = random.Random(i)
            prompt = [rng.randrange(128, 16000) for _ in range(length)]
            start, stamps = run(prompt, args.output)
            if len(stamps) != args.output or stamps[-1] <= stamps[0]:
                raise RuntimeError(f"Expected {args.output} timed output tokens, got {len(stamps)}")
            if i:  # Warm up separately for each input length.
                samples.append(((stamps[0] - start) * 1000,
                                (args.output - 1) / (stamps[-1] - stamps[0]),
                                (stamps[-1] - start) * 1000))
        ttft, decode, latency = map(statistics.median, zip(*samples))
        print(f"input={length} output={args.output} runs={args.runs} "
              f"median_ttft_ms={ttft:.2f} median_decode_tok_s={decode:.2f} "
              f"median_last_token_ms={latency:.2f}", flush=True)


if __name__ == "__main__":
    main()
