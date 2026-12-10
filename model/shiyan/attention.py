from functools import lru_cache

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask


_compiled_flex_attention = torch.compile(flex_attention, fullgraph=True, dynamic=False)


@lru_cache(maxsize=16)
def _sliding_mask(device: torch.device, length: int, window: int):
    def causal_window(batch, head, query, key):
        return (key <= query) & (key > query - window)

    return create_block_mask(causal_window, None, None, length, length, device=device)


def packed_sliding_attention(
    module, query, key, value, attention_mask, *,
    dropout=0.0, scaling=None, sliding_window=None, shiyan_packed_pretrain=False, **kwargs,
):
    if (
        shiyan_packed_pretrain
        and sliding_window
        and query.is_cuda
        and value.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-2] == key.shape[-2]
        and dropout == 0.0
        and not kwargs.get("output_attentions")
        and kwargs.get("head_mask") is None
    ):
        # Q/K normalization can promote the projections to FP32 under autocast.
        query, key = query.to(value.dtype), key.to(value.dtype)
        output = _compiled_flex_attention(
            query, key, value,
            block_mask=_sliding_mask(query.device, query.shape[-2], sliding_window),
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return output.transpose(1, 2).contiguous(), None

    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs,
    )


def register_packed_sliding_attention(backend: str) -> None:
    AttentionInterface.register(backend, packed_sliding_attention)
    AttentionMaskInterface.register(backend, sdpa_mask)
