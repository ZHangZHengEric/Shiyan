"""Small dense specification: no production attention, router, cache or context helpers."""

import unittest

import torch
import torch.nn.functional as F

from shiyan2 import Shiyan2Config, Shiyan2ForCausalLM


def rotary(x):
    # Complex multiplication, independently applied to paired half-head coordinates.
    half = x.size(-1) // 2
    freq = 10000 ** (-torch.arange(half, dtype=torch.float32) / half)
    phase = torch.outer(torch.arange(x.size(1), dtype=torch.float32), freq)
    unit = torch.polar(torch.ones_like(phase), phase)
    paired = torch.complex(x[..., :half], x[..., half:]) * unit[:, None, :]
    return torch.cat((paired.real, paired.imag), dim=-1)


def attend(q, k, v, allowed):
    # [B, T, H, D], with each contiguous group of query heads sharing one KV head.
    head = torch.arange(q.size(2)) // (q.size(2) // k.size(2))
    scores = torch.einsum("bthd,bshd->bhts", q, k[:, :, head]) / q.size(-1)**0.5
    weights = scores.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
    return torch.einsum("bhts,bshd->bthd", weights, v[:, :, head]).flatten(2)


def dense_layer(layer, x, window=None):
    pos = torch.arange(x.size(1))
    allowed = pos[:, None] >= pos
    if window is not None:
        allowed &= pos[:, None] - pos < window
    projected = layer.qkv(layer.norm(x)).unflatten(-1, (-1, layer.dim))
    q, k, v = projected.split([8, layer.kv_heads, layer.kv_heads], dim=2)
    x = x + layer.out(attend(rotary(layer.q_norm(q)), rotary(layer.k_norm(k)), v, allowed[None]))
    return x + layer.ffn(layer.ffn_norm(x))


def dense_reference(model, ids):
    encoded = model.embedding(ids)
    for layer in model.encoder:
        encoded = dense_layer(layer, encoded, window=64)
    # Each completed block becomes visible starting at its own last token.
    summaries = encoded[:, 15::16]
    for layer in model.blocks:
        summaries = dense_layer(layer, summaries)
    zero = torch.zeros_like(encoded[:, :1])
    context = torch.cat([zero.expand(-1, 15, -1), summaries.repeat_interleave(16, dim=1)], dim=1)
    hidden = encoded + context[:, :ids.size(1)]
    for layer in model.decoder:
        hidden = dense_layer(layer, hidden, window=64)

    read = model.readout
    q = read.q_norm(read.q(read.norm(hidden)).unflatten(-1, (8, read.dim)))
    k, v = read.kv(encoded).chunk(2, dim=-1)
    k = read.k_norm(k)
    batch, length = ids.shape
    allowed = torch.zeros(batch, length, length, dtype=torch.bool)
    # Form a set of visible positions per query, then attend densely using its mask.
    with torch.no_grad():
        for t in range(length):
            if t < 128:
                allowed[:, t, :t + 1] = True
                continue
            recent = t + 1 - 64
            allowed[:, t, recent:t + 1] = True
            starts = list(range(0, recent, 16))
            means = torch.stack([k[:, j:j + 16].mean(1) for j in starts], dim=1)
            scores = (means * q[:, t].mean(1)[:, None]).sum(-1)
            for b, row in enumerate(scores.tolist()):
                for j in sorted(range(len(row)), key=row.__getitem__, reverse=True)[:4]:
                    allowed[b, t, starts[j]:starts[j] + 16] = True
    hidden = hidden + read.out(attend(q, k.unsqueeze(2), v.unsqueeze(2), allowed))
    return F.linear(model.final_norm(hidden), model.embedding.weight)


class DenseReferenceTest(unittest.TestCase):
    def test_logits_and_all_parameter_gradients(self):
        torch.manual_seed(811)
        torch.set_num_threads(2)
        model = Shiyan2ForCausalLM(Shiyan2Config(vocab_size=71, width=32, local_ffn=48, global_ffn=80))
        ids = torch.randint(71, (2, 193))
        labels = ids.clone()
        labels[:, :17] = -100
        out = model(ids, labels=labels)
        ref = dense_reference(model, ids)
        ref_loss = F.cross_entropy(ref[:, :-1].reshape(-1, 71), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(out.logits, ref, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(out.loss, ref_loss)
        params = dict(model.named_parameters())
        actual_grad = torch.autograd.grad(out.loss, tuple(params.values()))
        ref_grad = torch.autograd.grad(ref_loss, tuple(params.values()))
        for name, actual, expected in zip(params, actual_grad, ref_grad):
            with self.subTest(name=name):
                torch.testing.assert_close(actual, expected, atol=5e-7, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
