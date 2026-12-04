from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN
from sglang.srt.mem_cache.kv_precision.codec import Fp8PageCodec
from sglang.srt.mem_cache.kv_precision.slots import LANES_PER_SLOT
from sglang.srt.mem_cache.kv_precision.state_pool import AdaptiveStatePool
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import KVCache


def token_pool_of(allocator: BaseTokenToKVPoolAllocator) -> KVCache:
    """The pool of the full-attention KV layers."""
    pool = allocator.get_kvcache()
    return pool.full_kv_pool if type(pool) is HybridLinearKVPool else pool


def state_pool_of(
    allocator: BaseTokenToKVPoolAllocator,
) -> AdaptiveStatePool | None:
    """None without recurrent state, or with another checkpoint store for it."""
    state = allocator.state
    if state is None or not isinstance(state.ckpt_pool, AdaptiveStatePool):
        return None
    return state.ckpt_pool


def check_pool(
    *,
    allocator: BaseTokenToKVPoolAllocator,
    families: Sequence[str],
) -> None:
    """Reject pools whose pages the codec cannot repack; by exact type, since a
    subclass changes the layout or keeps more state per page."""
    if tuple(families) not in ((TREE_TOKEN,), (TREE_TOKEN, TREE_STATE)):
        raise ValueError(
            "--enable-adaptive-kv-precision supports full-attention KV, alone or with "
            f"recurrent state, got prefix-cache state {tuple(families)}."
        )
    if type(allocator) not in (PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator):
        raise ValueError(
            "--enable-adaptive-kv-precision does not support "
            f"{type(allocator).__name__}."
        )
    pool = token_pool_of(allocator)
    if type(pool) is not MHATokenToKVPool:
        raise ValueError(
            "--enable-adaptive-kv-precision supports the MHA KV pool only, got "
            f"{type(pool).__name__}."
        )
    if pool.kv_cache_layout != "nhd" or pool.is_quantized_kv_cache:
        raise ValueError(
            "--enable-adaptive-kv-precision needs an unquantized KV pool in the nhd "
            f"layout, got layout {pool.kv_cache_layout!r}."
        )
    if pool.store_dtype != torch.bfloat16 or pool.dtype != torch.bfloat16:
        raise ValueError(
            "--enable-adaptive-kv-precision starts from a BF16 KV pool, got "
            f"{pool.dtype}."
        )


def num_slots_of(allocator: BaseTokenToKVPoolAllocator) -> int:
    # Fragmentation can leave every carrier with one FP8 page.
    return allocator.size // allocator.page_size


def build_codec(
    *, allocator: BaseTokenToKVPoolAllocator, stream: torch.Stream | None
) -> Fp8PageCodec:
    pool = token_pool_of(allocator)
    return Fp8PageCodec(
        # Read per use: the pool may rebind its tensors when it is finalized.
        buffers=lambda: (*pool.k_buffer, *pool.v_buffer),
        page_size=allocator.page_size,
        num_fp8_pages=num_slots_of(allocator) * LANES_PER_SLOT,
        device=allocator.device,
        stream=stream,
    )
