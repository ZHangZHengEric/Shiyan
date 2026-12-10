"""CUDA BF16 expert projections with device-resident group boundaries."""

import torch
import triton
import triton.language as tl


# Each sorted group owns [ends[group - 1], ends[group]). Tile offsets use the
# same layout, rounded up per group so a tile never crosses an expert boundary.
@triton.jit
def _project(
    x, weight, ends, tile_ends, output,
    groups: tl.constexpr, group_block: tl.constexpr,
    inputs: tl.constexpr, outputs: tl.constexpr, transposed: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    row_tile = tl.program_id(0)
    candidates = tl.arange(0, group_block)
    tile_limits = tl.load(tile_ends + candidates, candidates < groups, 0x7fffffff)
    group = tl.sum((row_tile >= tile_limits).to(tl.int32), axis=0)
    if group < groups:
        start = tl.load(ends + group - 1, group > 0, 0)
        stop = tl.load(ends + group)
        first_tile = tl.load(tile_ends + group - 1, group > 0, 0)
        rows = start + (row_tile - first_tile) * bm + tl.arange(0, bm)
        cols = tl.program_id(1) * bn + tl.arange(0, bn)
        inner = tl.arange(0, bk)
        weight = weight + group * inputs * outputs
        accum = tl.zeros((bm, bn), tl.float32)
        for offset in range(tl.cdiv(inputs, bk)):
            k = offset * bk + inner
            a = tl.load(x + rows[:, None] * inputs + k[None, :],
                        (rows[:, None] < stop) & (k[None, :] < inputs), 0)
            if transposed:
                w = weight + k[:, None] * outputs + cols[None, :]
            else:
                w = weight + cols[None, :] * inputs + k[:, None]
            b = tl.load(w, (k[:, None] < inputs) & (cols[None, :] < outputs), 0)
            accum = tl.dot(a, b, accum)
        tl.store(output + rows[:, None] * outputs + cols[None, :], accum,
                 (rows[:, None] < stop) & (cols[None, :] < outputs))


@triton.jit
def _weight_gradient(
    x, grad, ends, output,
    inputs: tl.constexpr, outputs: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    group = tl.program_id(2)
    start = tl.load(ends + group - 1, group > 0, 0)
    stop = tl.load(ends + group)
    out_features = tl.program_id(0) * bm + tl.arange(0, bm)
    in_features = tl.program_id(1) * bn + tl.arange(0, bn)
    inner = tl.arange(0, bk)
    accum = tl.zeros((bm, bn), tl.float32)
    for offset in range(tl.cdiv(stop - start, bk)):
        rows = start + offset * bk + inner
        a = tl.load(grad + rows[None, :] * outputs + out_features[:, None],
                    (rows[None, :] < stop) & (out_features[:, None] < outputs), 0)
        b = tl.load(x + rows[:, None] * inputs + in_features[None, :],
                    (rows[:, None] < stop) & (in_features[None, :] < inputs), 0)
        accum = tl.dot(a, b, accum)
    dst = output + group * inputs * outputs + out_features[:, None] * inputs + in_features[None, :]
    tl.store(dst, accum, (out_features[:, None] < outputs) & (in_features[None, :] < inputs))


def _projection(x, weight, ends, tiles, *, transposed=False):
    groups, weight_out, weight_in = weight.shape
    inputs, outputs = (weight_out, weight_in) if transposed else (weight_in, weight_out)
    out = x.new_empty((len(x), outputs))
    grid = (triton.cdiv(len(x), 64) + groups, triton.cdiv(outputs, 64))
    _project[grid](x, weight, ends, tiles, out, groups, triton.next_power_of_2(groups),
                   inputs, outputs, transposed, 64, 64, 32, num_warps=4)
    return out


class _GroupedProjection(torch.autograd.Function):
    """Project contiguous token groups with weights in [expert, output, input] order."""

    @staticmethod
    def forward(ctx, x, weight, ends, tiles):
        ctx.save_for_backward(x, weight, ends, tiles)
        return _projection(x, weight, ends, tiles)

    @staticmethod
    def backward(ctx, grad):
        x, weight, ends, tiles = ctx.saved_tensors
        grad = grad.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _projection(grad, weight, ends, tiles, transposed=True)
        if ctx.needs_input_grad[1]:
            groups, outputs, inputs = weight.shape
            dw = torch.empty_like(weight)
            grid = (triton.cdiv(outputs, 32), triton.cdiv(inputs, 64), groups)
            _weight_gradient[grid](x, grad, ends, dw, inputs, outputs, 32, 64, 32, num_warps=4)
        return dx, dw, None, None


def grouped_expert_mlp(x, experts, ends):
    """Apply the expert MLPs to sorted rows with no host synchronization."""
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    x = x.to(dtype)
    count = torch.diff(ends, prepend=ends.new_zeros(1))
    tiles = ((count + 63) // 64).cumsum(0, dtype=torch.int32)
    gate_up = torch.stack([
        torch.cat((expert.gate_proj.weight.to(dtype), expert.up_proj.weight.to(dtype)))
        for expert in experts
    ])
    down = torch.stack([expert.down_proj.weight.to(dtype) for expert in experts])
    gate, up = _GroupedProjection.apply(x, gate_up, ends, tiles).chunk(2, dim=-1)
    hidden = experts[0].act_fn(gate) * up
    return _GroupedProjection.apply(hidden, down, ends, tiles)
