from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator, Optional

import torch

from sglang.srt.mem_cache.kv_precision.codec import Fp8PageCodec
from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
from sglang.srt.mem_cache.kv_precision.slots import LANES_PER_SLOT, Fp8PageSlots
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        BaseEvictionResult,
        NodeId,
        UnifiedTreeCoreInterface,
    )

logger = logging.getLogger(__name__)

_FULL = ComponentType.FULL
# Arbitrary; a cooling pass waits for this part of the pool so that steady insertion
# does not rebuild the victim heap and launch a conversion every scheduler step.
_MIN_PASS_POOL_FRACTION = 1 / 64
# Arbitrary; bounds the GPU work one scheduler step adds.
_MAX_PASS_TOKENS = 32768
# >>> adacache: KV tier band. The FP8 target goes up as soon as usage reaches a
# stage, and down only once usage is this far below the stage that set it.
# Cooling frees pool space, so without it the target flips at every threshold.
_HYSTERESIS = float(os.environ.get("ADACACHE_KV_HYSTERESIS", "0.10"))
# <<< adacache <<<


class AdaptiveKVPrecision:
    """Holds the coldest unlocked prefix KV as FP8 pages of the BF16 pool.

    To the tree an FP8 node is a host-only node: its host value is FP8 rows, a hit
    reports as a host hit, and admission restores it through the load-back path.

    FP8 pages are packed two to a carrier page, and the node being cooled lends its
    own first pages as carriers, so cooling needs no free page. Carrier pages belong
    to unlocked nodes only, hence count as evictable.

    Decisions read counts only. Victims, slots and pool sizes are equal on every TP
    rank, so ranks agree without a collective.
    """

    def __init__(
        self,
        *,
        config: AdaptiveKVPrecisionConfig,
        tree_core: UnifiedTreeCoreInterface,
        allocator: BaseTokenToKVPoolAllocator,
        storage: StaticKVStorage,
        sub_pool: str,
        codec: Fp8PageCodec,
        num_slots: int,
        apply_result: Callable[[BaseEvictionResult], None],
    ):
        self._config = config
        self._tree_core = tree_core
        self._allocator = allocator
        self._storage = storage
        self._sub_pool = sub_pool
        self._codec = codec
        self._apply_result = apply_result
        self._page_size = allocator.page_size
        self._pool_tokens = allocator.size
        self._slots = Fp8PageSlots(num_slots)
        # Carrier page of each slot.
        self._slot_pages = torch.zeros(
            num_slots, dtype=torch.int64, device=allocator.device
        )
        self._pass_tokens = max(
            self._page_size, int(self._pool_tokens * _MIN_PASS_POOL_FRACTION)
        )
        self.clear()
        logger.info(
            "Adaptive KV precision: stages=%s, scale overhead %.1f MB",
            [(s.usage, s.fp8_fraction) for s in config.stages],
            codec.overhead_bytes / (1 << 20),
        )

    def clear(self) -> None:
        self._slots.clear()
        # (source pages, FP8 pages) of cooled nodes whose conversion is not issued yet.
        self._pending: list[tuple[torch.Tensor, list[int]]] = []
        self._pending_dropped = False
        # (FP8 tokens, BF16 tokens) at which no further node could be cooled.
        self._stalled_at: Optional[tuple[int, int]] = None
        self._logged_target = 0.0
        self._held_target = 0.0  # adacache: KV tier band

    @property
    def fp8_tokens(self) -> int:
        return self._slots.num_pages * self._page_size

    @property
    def carrier_tokens(self) -> int:
        """Pool tokens under FP8 pages; all of them reclaimable."""
        return self._slots.num_used_slots * self._page_size

    @property
    def fp8_fraction(self) -> float:
        """FP8 part of the unlocked prefix cache, in cached tokens."""
        total = self._unlocked_tokens()
        return self.fp8_tokens / total if total else 0.0

    @property
    def kv_ratio(self) -> float:
        """FP8 part of all KV the pool holds, running requests' included, in tokens."""
        # A restored prefix keeps its FP8 copy until the next step; count it as BF16.
        fp8_tokens = self.fp8_tokens - self._tree_core.full_host_duplicate_tokens()
        bf16_tokens = self._pool_tokens - self._available() - self.carrier_tokens
        total = bf16_tokens + fp8_tokens
        return fp8_tokens / total if total else 0.0

    # ===== Scheduler step =====

    def step(self) -> None:
        """Cool least recently used nodes up to the current load's target."""
        self._release_duplicates()
        usage = 1.0 - self._available() / self._pool_tokens
        target = self._held_target_for(usage)  # adacache: KV tier band
        self._log_target(target, usage)
        deficit = int(target * self._unlocked_tokens()) - self.fp8_tokens
        if deficit < self._pass_tokens:
            return
        state = (self.fp8_tokens, self._bf16_tokens())
        if state == self._stalled_at:
            return
        cooled = self._cool_tokens(min(deficit, _MAX_PASS_TOKENS))
        self._stalled_at = None if cooled else state

    def _held_target_for(self, usage: float) -> float:
        """Stage target with a band (adacache): up at a stage, down only below it."""
        target = self._config.target_fraction(usage)
        if target >= self._held_target:
            self._held_target = target
        else:
            entry = next((st.usage for st in self._config.stages
                          if st.fp8_fraction == self._held_target), 0.0)
            if usage < entry - _HYSTERESIS:
                self._held_target = target
        return self._held_target

    def _cool_tokens(self, num_tokens: int) -> int:
        cooled = 0
        with self._device_walk():
            while cooled < num_tokens:
                node_id = self._next_leaf()
                if node_id is None or not self._fits_cap(node_id):
                    break
                cooled += self._cool(node_id)
        return cooled

    # ===== Reclaim under allocation pressure =====

    def reclaim(self, num_tokens: int) -> int:
        """Free ``num_tokens`` pool tokens if possible; returns what was freed.

        Cools until the FP8 cap, then drops FP8 nodes from the least recently used
        end, which makes room under the cap again."""
        before = self._available()
        goal = before + num_tokens
        self._release_duplicates()
        with self._device_walk():
            leaf: Optional[NodeId] = None
            while self._available() < goal:
                if leaf is None:
                    leaf = self._next_leaf()
                if leaf is not None and self._fits_cap(leaf):
                    self._cool(leaf)
                    leaf = None
                elif self._drop_fp8_leaf():
                    continue
                elif leaf is not None:
                    self._apply_result(self._tree_core.drop_subtree_no_host(leaf))
                    leaf = None
                else:
                    break
        return self._available() - before

    # ===== Restore on a hit =====

    def restore(self, node_id: NodeId, *, mem_quota: Optional[int] = None) -> bool:
        """Bring the FP8 tail of ``node_id``'s path back to BF16."""
        tree_core = self._tree_core
        host_lock = tree_core.inc_host_lock_ref(node_id).to_dec_params()
        path_lock = tree_core.inc_lock_ref(node_id)
        try:
            transfer, _ = tree_core.build_load_back_spec(node_id)
            num_tokens = len(transfer.host_indices)
            if num_tokens == 0 or (
                mem_quota is not None and num_tokens + path_lock.delta > mem_quota
            ):
                return False
            short = num_tokens - self._available()
            if short > 0:
                self.reclaim(short)
            rows = self._storage.take_units(self._sub_pool, num_tokens)
            if rows is None:
                return False
            fp8_pages = self._pages_of(transfer.host_indices)
            self._codec.restore(
                half_pages=self._half_pages(fp8_pages),
                fp8_pages=self._to_device(fp8_pages),
                dst_pages=rows[:: self._page_size] // self._page_size,
            )
            actions = tree_core.commit_load_back(node_id, rows, transfer, {})
            assert not actions, "a Full-only load-back emits no actions"
            tree_core.finish_load_back(node_id)
        finally:
            tree_core.dec_lock_ref(node_id, path_lock.to_dec_params())
            tree_core.dec_host_lock_ref(node_id, host_lock)
        self._release_duplicates()
        return True

    # ===== Freeing =====

    def free_rows(self, values: list[torch.Tensor]) -> None:
        """Free FP8 rows the tree let go of; emptied carriers return to the pool."""
        released: list[int] = []
        for value in values:
            released += self._slots.free(self._pages_of(value))
        if self._pending:
            self._pending_dropped = True
        if released:
            self._allocator.free_page_ids(self._slot_pages[self._to_device(released)])

    def _release_duplicates(self) -> None:
        """Drop the FP8 copy of nodes that are BF16 again: restored ones, and ones a
        request recomputed."""
        self._apply_result(self._tree_core.release_full_host_duplicates())

    def _drop_fp8_leaf(self) -> bool:
        result = self._tree_core.drive_host_eviction(_FULL, self._page_size)
        dropped = result.tracker.get(_FULL, 0) > 0
        self._apply_result(result)
        return dropped

    # ===== Cooling =====

    @contextmanager
    def _device_walk(self) -> Iterator[None]:
        self._tree_core.evict_device_start(_FULL, sys.maxsize)
        try:
            yield
        finally:
            self._tree_core.evict_device_end(_FULL)
            # Before any allocation: a later forward overwrites the freed sources.
            self._flush()

    def _next_leaf(self) -> Optional[NodeId]:
        return self._tree_core.evict_device_next_node(_FULL, {_FULL: 0}).node_id

    def _fits_cap(self, node_id: NodeId) -> bool:
        value, _ = self._tree_core.build_backup_spec(node_id)
        if not len(value):
            return True
        cap = self._config.max_fp8_fraction * self._unlocked_tokens()
        return self.fp8_tokens + len(value) <= cap

    def _cool(self, node_id: NodeId) -> int:
        # Empty when the node already has an FP8 copy; demoting it is then enough.
        value, _ = self._tree_core.build_backup_spec(node_id)
        num_carriers = 0
        if len(value):
            sources = value[:: self._page_size] // self._page_size
            fp8_pages, opened = self._slots.alloc(len(sources))
            num_carriers = len(opened)
            if opened:
                self._slot_pages[self._to_device(opened)] = sources[:num_carriers]
            self._tree_core.commit_backup(node_id, self._rows(fp8_pages), {})
            self._pending.append((sources, fp8_pages))
        result = self._tree_core.demote(node_id)
        for freed in result.device_frees.pop(_FULL):
            self._storage.free_units(
                self._sub_pool, freed[num_carriers * self._page_size :]
            )
        self._apply_result(result)
        return len(value)

    def _flush(self) -> None:
        if not self._pending:
            return
        sources = torch.cat([pages for pages, _ in self._pending])
        fp8_pages = [page for _, pages in self._pending for page in pages]
        if self._pending_dropped:
            # A page dropped in the same walk may have been handed out again.
            last = {page: at for at, page in enumerate(fp8_pages)}
            kept = sorted(at for page, at in last.items() if self._slots.is_used(page))
            sources = sources[self._to_device(kept)]
            fp8_pages = [fp8_pages[at] for at in kept]
        self._pending = []
        self._pending_dropped = False
        if fp8_pages:
            self._codec.compress(
                src_pages=sources,
                half_pages=self._half_pages(fp8_pages),
                fp8_pages=self._to_device(fp8_pages),
            )

    # ===== Counts and indices =====

    def _available(self) -> int:
        return self._allocator.owner_available_size()

    def _bf16_tokens(self) -> int:
        return self._tree_core.full_evictable_size()

    def _unlocked_tokens(self) -> int:
        return self._bf16_tokens() + self.fp8_tokens

    def _rows(self, fp8_pages: list[int]) -> torch.Tensor:
        pages = torch.tensor(fp8_pages, dtype=torch.int64)
        return (
            pages[:, None] * self._page_size + torch.arange(self._page_size)
        ).reshape(-1)

    def _pages_of(self, rows: torch.Tensor) -> list[int]:
        return (rows[:: self._page_size] // self._page_size).tolist()

    def _half_pages(self, fp8_pages: list[int]) -> torch.Tensor:
        pages = self._to_device(fp8_pages)
        carriers = self._slot_pages[pages // LANES_PER_SLOT]
        return carriers * LANES_PER_SLOT + pages % LANES_PER_SLOT

    def _to_device(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor(ids, dtype=torch.int64).to(
            self._slot_pages.device, non_blocking=True
        )

    def _log_target(self, target: float, usage: float) -> None:
        if target == self._logged_target:
            return
        self._logged_target = target
        logger.info(
            "Adaptive KV precision: pool usage %.2f, FP8 target %.0f%% "
            "(now %.0f%%, %d tokens)",
            usage,
            target * 100,
            self.fp8_fraction * 100,
            self.fp8_tokens,
        )
