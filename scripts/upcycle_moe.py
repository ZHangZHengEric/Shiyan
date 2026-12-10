"""Convert a local dense Shiyan checkpoint to a sparse checkpoint."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoModelForCausalLM, AutoTokenizer

from shiyan.moe import upcycle_dense


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", type=int, default=10)
    parser.add_argument("--expert-groups", type=int, default=1)
    parser.add_argument("--router-bias-update-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be a local model directory")
    if args.output.exists():
        parser.error("output already exists")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    dense = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True, attn_implementation="sdpa")
    sparse = upcycle_dense(
        dense, num_experts=args.experts, num_expert_groups=args.expert_groups,
        router_bias_update_rate=args.router_bias_update_rate, seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".upcycle-", dir=args.output.parent) as tmp:
        staged = Path(tmp) / "model"
        sparse.save_pretrained(staged)
        tokenizer.save_pretrained(staged)
        staged.rename(args.output)
    total, active = sparse.parameter_counts()
    print(f"Saved {args.output} with {total:,} total and {active:,} active parameters per token")


if __name__ == "__main__":
    main()
