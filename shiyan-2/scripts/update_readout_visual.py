"""Refresh the forward walkthrough with measured short and synthetic-cache traces."""
import json
import re
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from benchmarks.readout_256k import synthetic_cache
from shiyan2.final_readout import Shiyan2Config, Shiyan2ForCausalLM
from shiyan2.readout import region_keys, select_blocks


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(160)
    model = Shiyan2ForCausalLM(Shiyan2Config(context_length=262144)).eval()
    seen = {}
    def capture(key, transform):
        def hook(module, args, output):
            seen[key] = transform(output)
        return hook
    for i, unit in enumerate(model.units):
        unit.register_forward_hook(capture(i, lambda out: out[0].square().mean(-1).sqrt()))
    model.readout.q_norm.register_forward_hook(capture("q", lambda x: x))
    model.readout.k_norm.register_forward_hook(capture("k", lambda x: x))
    rows = {}
    for length in (176, 262144):
        cache = None if length == 176 else synthetic_cache(length - 1, "cpu")
        ids = torch.randint(0, 16384, (1, length if cache is None else 1))
        for mode in ("top_p", "top4"):
            model.readout.mode = mode
            out = model(ids, past=cache, use_cache=True)
            for t in (range(124, 177) if cache is None else [length]):
                i = t-1 if cache is None else 0
                row = rows.setdefault(t, dict(id=int(ids[0, i]), rms=[round(float(seen[j][0, i]), 4) for j in range(6)]))
                result = dict(next=int(out.logits[0, i].argmax()), top=[], scores={}, groups=[], candidates=0, mass=0.)
                if t > 128:
                    q = seen["q"][:, i:i+1]
                    fine = out.cache.evidence.block_keys[:, :t//16]
                    n = (t-64+15)//16
                    raw = (q.mean(2) @ fine.transpose(1, 2))[0, 0, :n]
                    # Independent chronological group ranking for display.
                    groups = sorted(range((n+15)//16), key=lambda g: -float(raw[16*g:16*g+16].mean()))[:4]
                    chosen, valid, probs = select_blocks(q, fine, torch.tensor([t-1]), region_keys(fine), mode, 0.9)
                    top = chosen[valid].tolist()
                    show = range(n) if length == 176 else top
                    if mode == "top_p":
                        candidates = [j for g in groups for j in range(g*16, min(g*16+16, n))]
                        assert set(top).issubset(candidates)
                        result.update(groups=[g+1 for g in groups], candidates=len(candidates), mass=float(probs[valid].sum()))
                    else:
                        result["candidates"] = n
                    result.update(top=[j+1 for j in top], scores={j+1:round(float(raw[j]), 4) for j in show})
                row[mode] = result
    target = root.parent / "work/visualizations/shiyan-two-forward.html"
    text, count = re.subn(r"  const trace = [^\n]+;", "  const trace = "+json.dumps(rows, separators=(",", ":"))+";", target.read_text())
    assert count == 1
    target.write_text(text)


if __name__ == "__main__":
    main()
