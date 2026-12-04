from __future__ import annotations

from typing import Iterable

LANES_PER_SLOT = 2


class Fp8PageSlots:
    """Host bookkeeping of FP8 pages packed two to a slot.

    A slot stands for one carrier page of the device pool; which page that is stays
    on the device, so nothing here reads a tensor and TP ranks agree by construction.
    FP8 page ``p`` is lane ``p % 2`` of slot ``p // 2``.
    """

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self.clear()

    def clear(self) -> None:
        self._free_slots = list(range(self.num_slots - 1, -1, -1))
        # Insertion-ordered set of the free lanes of half-used slots.
        self._free_lanes: dict[int, None] = {}
        self._used: set[int] = set()

    @property
    def num_pages(self) -> int:
        return len(self._used)

    @property
    def num_used_slots(self) -> int:
        return self.num_slots - len(self._free_slots)

    def is_used(self, page: int) -> bool:
        return page in self._used

    def alloc(self, num_pages: int) -> tuple[list[int], list[int]]:
        """(FP8 pages, newly opened slots); half-used slots fill up first.

        The caller provides one carrier page per opened slot. Opened slots back the
        tail of the pages in order, so opened slot ``i`` holds only pages whose own
        index is at least ``i``: a caller that lends its first source pages as
        carriers can convert in order, in place.
        """
        pages: list[int] = []
        while self._free_lanes and len(pages) < num_pages:
            page, _ = self._free_lanes.popitem()
            pages.append(page)
        opened: list[int] = []
        while len(pages) < num_pages:
            slot = self._free_slots.pop()
            opened.append(slot)
            first = slot * LANES_PER_SLOT
            pages.append(first)
            if len(pages) < num_pages:
                pages.append(first + 1)
            else:
                self._free_lanes[first + 1] = None
        self._used.update(pages)
        return pages, opened

    def free(self, pages: Iterable[int]) -> list[int]:
        """Slots left empty; their carrier pages go back to the pool."""
        released: list[int] = []
        for page in pages:
            self._used.remove(page)
            sibling = page ^ 1
            if sibling in self._free_lanes:
                del self._free_lanes[sibling]
                slot = page // LANES_PER_SLOT
                self._free_slots.append(slot)
                released.append(slot)
            else:
                self._free_lanes[page] = None
        return released
