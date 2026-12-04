from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from typing import Optional, Sequence

import msgspec
import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.kv_precision.codec import (
    FP8_DTYPE,
    dequantize_pages,
    page_exponents,
    quantize_pages,
)
from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
from sglang.srt.runtime_context import get_exec, get_memory

logger = logging.getLogger(__name__)

# The int8 checkpoint pool's default too; arbitrary here.
_DEFAULT_PAGES_PER_ACTIVE_SLOT = 2
# KVCacheConfigurator._calculate_mamba_ratio is never lower with a prefix cache.
_MIN_ACTIVE_SLOTS_PER_REQUEST = 3


class StateLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Bytes of one recurrent state (all layers, temporal and conv) in either format."""

    num_layers: int
    # [heads, head_v_dim, head_k_dim]
    temporal_shape: tuple[int, int, int]
    conv_shapes: tuple[tuple[int, ...], ...]
    temporal_dtype: torch.dtype
    conv_dtype: torch.dtype

    @classmethod
    def from_cache_params(cls, cache_params, *, num_layers: int) -> StateLayout:
        shape, dtype = cache_params.shape, cache_params.dtype
        return cls(
            num_layers=num_layers,
            temporal_shape=tuple(shape.temporal),
            conv_shapes=tuple(tuple(conv) for conv in shape.conv),
            temporal_dtype=dtype.temporal,
            conv_dtype=dtype.conv,
        )

    @property
    def temporal_numel(self) -> int:
        return self.num_layers * math.prod(self.temporal_shape)

    @property
    def conv_numels(self) -> tuple[int, ...]:
        return tuple(self.num_layers * math.prod(conv) for conv in self.conv_shapes)

    @property
    def full_bytes(self) -> int:
        return (
            self.temporal_numel * self.temporal_dtype.itemsize
            + sum(self.conv_numels) * self.conv_dtype.itemsize
        )

    @property
    def num_temporal_exponents(self) -> int:
        heads, _, head_k_dim = self.temporal_shape
        return self.num_layers * heads * head_k_dim

    @property
    def page_bytes(self) -> int:
        """One FP8 state; a conv tensor has one exponent per layer."""
        exponents = self.num_temporal_exponents
        exponents += self.num_layers * len(self.conv_shapes)
        return self.temporal_numel + sum(self.conv_numels) + exponents

    @property
    def pages_per_full_state(self) -> int:
        return -(-self.full_bytes // self.page_bytes)

    # ===== Full-precision bytes =====

    def pack(
        self, *, temporal: torch.Tensor, convs: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """-> uint8 [pages_per_full_state, page_bytes]."""
        out = torch.zeros(
            (self.pages_per_full_state, self.page_bytes),
            dtype=torch.uint8,
            device=temporal.device,
        )
        flat, at = out.view(-1), 0
        for part in (temporal, *convs):
            data = part.contiguous().view(-1).view(torch.uint8)
            flat[at : at + len(data)] = data
            at += len(data)
        return out

    def unpack(self, pages: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        flat = pages.contiguous().view(-1)
        at = self.temporal_numel * self.temporal_dtype.itemsize
        temporal = flat[:at].view(self.temporal_dtype)
        convs = []
        for shape, numel in zip(self.conv_shapes, self.conv_numels):
            size = numel * self.conv_dtype.itemsize
            data = flat[at : at + size].view(self.conv_dtype)
            convs.append(data.view(self.num_layers, *shape))
            at += size
        return temporal.view(self.num_layers, *self.temporal_shape), convs

    # ===== FP8 bytes =====

    def compress(
        self, *, temporal: torch.Tensor, convs: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """-> uint8 [page_bytes]. A temporal exponent covers one (layer, head, k
        channel), the axis the per-channel decay of the recurrence acts on."""
        groups = [temporal.transpose(-1, -2).flatten(0, 2)]
        groups += [conv.flatten(1) for conv in convs]
        parts = []
        for group in groups:
            exponents = page_exponents(group)
            quantized = quantize_pages(group, exponents)
            parts += [exponents.view(torch.uint8), quantized.view(torch.uint8).view(-1)]
        return torch.cat(parts)

    def decompress(self, page: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        heads, head_v_dim, head_k_dim = self.temporal_shape
        temporal, at = self._decompress_groups(
            page,
            at=0,
            shape=(self.num_temporal_exponents, head_v_dim),
            dtype=self.temporal_dtype,
        )
        temporal = temporal.view(self.num_layers, heads, head_k_dim, head_v_dim)
        convs = []
        for shape, numel in zip(self.conv_shapes, self.conv_numels):
            conv, at = self._decompress_groups(
                page,
                at=at,
                shape=(self.num_layers, numel // self.num_layers),
                dtype=self.conv_dtype,
            )
            convs.append(conv.view(self.num_layers, *shape))
        return temporal.transpose(-1, -2), convs

    @staticmethod
    def _decompress_groups(
        page: torch.Tensor, *, at: int, shape: tuple[int, int], dtype: torch.dtype
    ) -> tuple[torch.Tensor, int]:
        end = at + shape[0]
        exponents = page[at:end].view(torch.int8)
        values = page[end : end + math.prod(shape)].view(FP8_DTYPE).view(shape)
        return dequantize_pages(values, exponents, dtype), end + math.prod(shape)


def min_pages(
    *, layout: StateLayout, config: AdaptiveKVPrecisionConfig, num_active_slots: int
) -> int:
    """Pages with which a running request can always store its state: every other
    one may hold a lock on a cached state, which then cannot be evicted."""
    num_locked = max(1, num_active_slots // _MIN_ACTIVE_SLOTS_PER_REQUEST)
    num_fp8 = math.floor(config.max_fp8_fraction * num_locked)
    # One more than the locked ones: the state about to be stored.
    num_full = num_locked - num_fp8 + 1
    return num_fp8 + layout.pages_per_full_state * num_full


def num_pages_for(
    *,
    layout: StateLayout,
    config: AdaptiveKVPrecisionConfig,
    num_active_slots: int,
    requested: Optional[int],
) -> int:
    least = min_pages(layout=layout, config=config, num_active_slots=num_active_slots)
    if requested is None:
        return max(_DEFAULT_PAGES_PER_ACTIVE_SLOT * num_active_slots, least)
    if requested < least:
        raise ValueError(
            f"--int8-mamba-ckpt-size {requested} is too small for "
            f"--enable-adaptive-kv-precision with {num_active_slots} state slots; "
            f"it needs at least {least}."
        )
    return requested


def state_precision_config() -> Optional[AdaptiveKVPrecisionConfig]:
    """The config of the cached recurrent states; None when they do not adapt, as
    with a checkpoint store chosen by --enable-int8-mamba-checkpoint."""
    try:
        memory, mamba = get_memory(), get_exec().mamba
    except ValueError:
        # Request tables built without server args, in unit tests.
        return None
    if (
        not memory.enable_adaptive_kv_precision
        or mamba.enable_int8_mamba_checkpoint
        or mamba.decode_state_free_radix
    ):
        return None
    return AdaptiveKVPrecisionConfig.from_pairs(memory.adaptive_kv_precision_stages)


def state_pool_bytes(*, cache_params, num_active_slots: int) -> int:
    """What maybe_build_state_pool allocates for that many state slots."""
    config = state_precision_config()
    if config is None:
        return 0
    layout = StateLayout.from_cache_params(
        cache_params, num_layers=len(cache_params.layers)
    )
    num_pages = num_pages_for(
        layout=layout,
        config=config,
        num_active_slots=num_active_slots,
        requested=get_exec().mamba.int8_mamba_ckpt_size,
    )
    return num_pages * layout.page_bytes


def state_pool_bytes_per_active_slot(*, cache_params) -> int:
    """The part of state_pool_bytes that grows with the state slots."""
    if state_precision_config() is None or get_exec().mamba.int8_mamba_ckpt_size:
        return 0
    layout = StateLayout.from_cache_params(
        cache_params, num_layers=len(cache_params.layers)
    )
    return _DEFAULT_PAGES_PER_ACTIVE_SLOT * layout.page_bytes


def maybe_build_state_pool(
    *, cache_params, num_layers: int, num_active_slots: int, device: str
) -> Optional[AdaptiveStatePool]:
    config = state_precision_config()
    if config is None:
        return None
    layout = StateLayout.from_cache_params(cache_params, num_layers=num_layers)
    return AdaptiveStatePool(
        layout=layout,
        config=config,
        num_pages=num_pages_for(
            layout=layout,
            config=config,
            num_active_slots=num_active_slots,
            requested=get_exec().mamba.int8_mamba_ckpt_size,
        ),
        device=device,
    )


class _CachedState(msgspec.Struct):
    pages: list[int]
    last_use: int
    is_stored: bool = False
    is_fp8: bool = False


class AdaptiveStatePool:
    """The prefix cache's recurrent states: full precision, and the least recently
    used ones FP8 under load, by the stages the KV follows.

    Takes the place of MambaCheckpointPool and has its interface. A page holds one
    FP8 state; a full-precision one takes several, anywhere in the arena. The tree
    knows slots only, so a conversion never touches it.

    Decisions read counts and the order of calls only, equal on every TP rank.
    """

    def __init__(
        self,
        *,
        layout: StateLayout,
        config: AdaptiveKVPrecisionConfig,
        num_pages: int,
        device: str,
    ):
        self._layout = layout
        self._config = config
        self._pages_per_full_state = layout.pages_per_full_state
        self._stream: Optional[torch.Stream] = None
        # A state takes at least one page.
        self.num_slots = num_pages
        self._arena = torch.empty(
            (num_pages, layout.page_bytes), dtype=torch.uint8, device=device
        )
        self._allocator = MambaSlotAllocator(size=num_pages, device=device)
        self.clear()
        logger.info(
            "Adaptive state precision: %d pages of %.2f MB, a full-precision state "
            "takes %d, an FP8 one takes 1",
            num_pages,
            layout.page_bytes / (1 << 20),
            self._pages_per_full_state,
        )

    def bind_forward_stream(self, stream: Optional[torch.Stream]) -> None:
        """Forwards load states on this stream; every access runs there, in order."""
        self._stream = stream

    @property
    def fp8_ratio(self) -> float:
        """FP8 part of the cached states."""
        return self._num_fp8 / len(self._states) if self._states else 0.0

    def mem_usage_bytes(self) -> int:
        return self._arena.numel()

    # ===== Slots =====

    def alloc(self, n: int = 1) -> Optional[torch.Tensor]:
        """None when only evicting a cached state can make room."""
        self._cool_for(n)
        if len(self._free_pages) < n * self._pages_per_full_state:
            return None
        slots = self._allocator.alloc(n)
        assert slots is not None, "there are as many slots as pages"
        for slot in slots.tolist():
            pages = self._free_pages[: self._pages_per_full_state]
            self._free_pages = self._free_pages[self._pages_per_full_state :]
            self._states[slot] = _CachedState(pages=pages, last_use=self._tick())
        return slots

    def free(self, slots: torch.Tensor) -> None:
        for slot in slots.view(-1).tolist():
            state = self._states.pop(slot)
            self._num_fp8 -= state.is_fp8
            self._free_pages += state.pages
        self._allocator.free(slots)

    def available_size(self) -> int:
        return self._allocator.available_size()

    def clear(self) -> None:
        self._allocator.clear()
        self._states: dict[int, _CachedState] = {}
        self._free_pages = list(range(self.num_slots))
        self._num_fp8 = 0
        self._clock = 0

    # ===== Transfer to and from the active pool =====

    def store_from_active(self, active_mamba_pool, active_slots, ckpt_slots) -> None:
        cache = active_mamba_pool.mamba_cache
        slots = ckpt_slots.view(-1).tolist()
        with self._stream_scope(active_slots):
            for slot, active in zip(slots, active_slots.view(-1).split(1)):
                state = self._states[slot]
                assert not state.is_fp8, "a state is stored once per allocation"
                self._arena[self._index(state.pages)] = self._layout.pack(
                    temporal=cache.temporal[:, active].squeeze(1),
                    convs=[conv[:, active].squeeze(1) for conv in cache.conv],
                )
                state.is_stored = True
                state.last_use = self._tick()

    def load_to_active(self, active_mamba_pool, ckpt_slots, active_slots) -> None:
        cache = active_mamba_pool.mamba_cache
        slots = ckpt_slots.view(-1).tolist()
        with self._stream_scope(active_slots):
            for slot, active in zip(slots, active_slots.view(-1).split(1)):
                state = self._states[slot]
                temporal, convs = self._read(state)
                cache.temporal[:, active] = temporal.unsqueeze(1)
                for dst, conv in zip(cache.conv, convs):
                    dst[:, active] = conv.unsqueeze(1)
                state.last_use = self._tick()

    # ===== Cooling =====

    def _cool_for(self, n: int) -> None:
        """Convert what the load with ``n`` more full-precision states asks for."""
        used = self.num_slots - len(self._free_pages) + n * self._pages_per_full_state
        target = self._config.target_fraction(used / self.num_slots)
        num_wanted = math.floor(target * len(self._states)) - self._num_fp8
        if num_wanted <= 0:
            return
        warm = [s for s in self._states.values() if s.is_stored and not s.is_fp8]
        warm.sort(key=lambda state: state.last_use)
        with self._stream_scope():
            for state in warm[:num_wanted]:
                self._cool(state)

    def _cool(self, state: _CachedState) -> None:
        temporal, convs = self._read(state)
        page, *freed = state.pages
        self._arena[page] = self._layout.compress(temporal=temporal, convs=convs)
        state.pages = [page]
        state.is_fp8 = True
        self._num_fp8 += 1
        self._free_pages += freed

    def _read(self, state: _CachedState) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if state.is_fp8:
            return self._layout.decompress(self._arena[state.pages[0]])
        return self._layout.unpack(self._arena[self._index(state.pages)])

    # ===== Helpers =====

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _index(self, pages: list[int]) -> torch.Tensor:
        return torch.tensor(pages, dtype=torch.int64).to(
            self._arena.device, non_blocking=True
        )

    def _stream_scope(self, *indices: torch.Tensor):
        if self._stream is None:
            return nullcontext()
        self._stream.wait_stream(torch.cuda.current_stream())
        for index in indices:
            index.record_stream(self._stream)
        return torch.cuda.stream(self._stream)
