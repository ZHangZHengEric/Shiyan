"""One FP32 decode step with a synthetic prefix, comparing identical model weights."""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shiyan2 import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.model import Shiyan2Cache
from shiyan2.routing import extend_memory


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=262144)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if not 2 <= args.length <= 262144 or args.runs < 1:
        parser.error("Expected length in [2, 262144] and positive runs")
    torch.set_num_threads(4)
    torch.manual_seed(160)
    model = Shiyan2ForCausalLM(Shiyan2Config()).to(args.device).eval()
    history = []
    for _ in model.layers:
        # Independent synthetic per-layer history; excludes the cost of real prefill.
        shape = (1, args.length-1, model.config.width//8)
        k, v = (torch.randn(shape, device=args.device) for _ in range(2))
        history.append(extend_memory(None, k, k, v))
    cache = Shiyan2Cache(tuple(history))
    ids = torch.tensor([[38]], device=args.device)
    times = {False: [], True: []}
    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
    for i in range(args.runs + 2):
        for full in ((False, True) if i % 2 == 0 else (True, False)):
            sync()
            start = time.perf_counter()
            out = model(ids, past=cache, use_cache=True, full_readout=full)
            sync()
            elapsed = time.perf_counter() - start
            assert torch.isfinite(out.logits).all()
            del out
            if i >= 2:
                times[full].append(elapsed * 1000)
    trace = model(ids, past=cache, trace_routing=True).opened_blocks
    print("selected old blocks by layer:", [rows.size(0) for rows in trace])
    for full, ms in times.items():
        print(f"full_readout={full}  median={statistics.median(ms):.3f} ms")


if __name__ == "__main__":
    main()
