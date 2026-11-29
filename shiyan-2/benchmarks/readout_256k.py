"""FP32, batch 1: routing vs one real forward step on a synthetic 256K cache."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shiyan2.final_readout import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.final_readout import Shiyan2Cache, UnitCache
from shiyan2.readout import EvidenceCache, region_keys, select_positions


def timing(fn, runs, device):
    for _ in range(5):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def synthetic_cache(n, device):
    k, v = (torch.randn(1, n, 64, device=device) for _ in range(2))
    fine = k[:, :n//16*16].reshape(1, -1, 16, 64).mean(2)
    evidence = EvidenceCache(k, v, fine, region_keys(fine))
    units = []
    for _ in range(6):
        local = tuple(torch.randn(1, 4, 63, 64, device=device) for _ in range(2))
        blocks = tuple(torch.randn(1, 2, n//16, 64, device=device) for _ in range(2))
        units.append(UnitCache(local, blocks, torch.randn(1, 1, 512, device=device)))
    return Shiyan2Cache(tuple(units), evidence)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = parser.parse_args().device
    torch.set_num_threads(4)
    torch.manual_seed(26)
    model = Shiyan2ForCausalLM(Shiyan2Config(context_length=262144)).to(device).eval()
    ids = torch.tensor([[38]], device=device)
    cache = synthetic_cache(262142, device)  # next position 262143 is not a block boundary
    q = torch.randn(1, 1, 8, 64, device=device)
    pos = torch.tensor([262142], device=device)
    evidence = cache.evidence
    flat_scores = q.mean(2) @ evidence.block_keys.transpose(1, 2)
    small_scores = flat_scores[..., :64].contiguous()
    for name, scores in (("flat_sort", flat_scores), ("fine_sort", small_scores)):
        print(name, timing(lambda: scores.sort(dim=-1, descending=True, stable=True), 300, device), "ms")
    for mode in ("top4", "top_p"):
        model.readout.mode = mode
        route = lambda: select_positions(q, evidence.block_keys, pos, mode=mode, group_keys=evidence.group_keys)
        print(mode, "route_ms", timing(route, 250, device),
              "model_step_ms", timing(lambda: model(ids, past=cache, use_cache=True), 25, device), flush=True)
    # Exercise the final legal token, including all six block updates.
    before_boundary = model(ids, past=cache, use_cache=True).cache
    final = model(ids, past=before_boundary, use_cache=True)
    assert torch.isfinite(final.logits).all() and final.cache.evidence.keys.size(1) == 262144


if __name__ == "__main__":
    main()
