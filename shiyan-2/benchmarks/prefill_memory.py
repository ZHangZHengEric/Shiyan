"""Compare CUDA allocated high-water marks for actual, unchunked BF16 prefills."""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shiyan2 import Shiyan2ForCausalLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Shiyan-2 Trainer checkpoint (default: seeded random weights)")
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 8192])
    args = parser.parse_args()
    torch.manual_seed(44)
    if args.checkpoint:
        from shiyan2.training import Shiyan2PretrainModel
        model = Shiyan2PretrainModel.from_pretrained(args.checkpoint, local_files_only=True).backbone
    else:
        model = Shiyan2ForCausalLM()
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    print(torch.cuda.get_device_name(), "torch", torch.__version__, flush=True)
    for length in args.lengths:
        if not 1 <= length <= model.config.context_length:
            parser.error("Length outside the model context")
        ids = torch.randint(model.config.vocab_size, (1, length), device="cuda")
        for last_only in (False, True):
            model(ids[:, :32], use_cache=True, last_logit_only=last_only)
        reference = None
        for last_only in (False, True):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            out = model(ids, use_cache=True, last_logit_only=last_only)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            live = torch.cuda.memory_allocated()
            expected_length = 1 if last_only else length
            assert out.logits.shape == (1, expected_length, model.config.vocab_size)
            last = out.logits[:, -1:].float().cpu()
            print(f"{length=} {last_only=} peak_MiB={peak/2**20:.2f} live_MiB={live/2**20:.2f} "
                  f"logits_MiB={out.logits.nbytes/2**20:.5f} seconds={seconds:.2f}", flush=True)
            if reference is None:
                reference = last
            else:
                print("last-logit max abs difference:", (reference-last).abs().max().item(), flush=True)
                torch.testing.assert_close(reference, last, atol=0.03125, rtol=0.016)
            del out


if __name__ == "__main__":
    main()
