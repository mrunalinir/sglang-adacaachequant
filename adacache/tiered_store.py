"""Step 3: load-adaptive store for SGLang's cached (parked) GDN states.

Replaces the state store inside SGLang's MambaCheckpointPool when
ADACACHE_ADAPTIVE=1. SGLang's radix tree still owns the cached states and
still refers to them by slot id; how each slot is stored is decided in here,
so the tree never needs to know a state was compressed.

Memory model: one fixed byte budget, split into pages. A page holds one
compressed state (1 byte per number). A full-precision state takes
`itemsize` pages (4 for the default fp32 state, 2 for bf16), split across any
free pages, so there is no fragmentation. The budget is
`--int8-mamba-ckpt-size` pages: the same bytes stock SGLang's int8 store uses.

Policy (all decided on the scheduler's own thread, at cache-store time):
  * a newly cached state is stored at full precision
  * store usage >= HIGH_WATERMARK raises the level; the level comes down only
    when all cached states would fit at full precision below LOW_WATERMARK
  * at level k, the oldest states (least recently stored or restored) are
    compressed until LEVELS[k-1] of all cached states are compressed
    (0.25, 0.5, 0.75 by default: "oldest 25% / 50% / 75%")
  * a new state that still does not fit raises the level; at the last level
    (the cap) the store refuses and SGLang's stock LRU eviction frees space
  * a compressed state is decompressed on a cache hit (the user comes back);
    the tree's copy stays compressed, the running request gets full precision
"""
import json
import logging
import time
from collections import Counter

import torch

from .fp8_store import dequantize_fp8, quantize_fp8

logger = logging.getLogger("adacache")

HI, LO, RESERVED = "hi", "lo", "reserved"


def make_tiered_store_class(base, cfg):
    """base: SGLang's Int8CheckpointStore (for its int8 math and the type the
    pool expects). cfg: AdaCacheConfig."""
    if cfg.ckpt_format == "fp8":
        quant, dequant = quantize_fp8, dequantize_fp8
    else:
        quant, dequant = base.quantize, base.dequantize

    class TieredCheckpointStore(base):
        FORMAT = f"adaptive-{cfg.ckpt_format}"

        def __init__(self, *, num_layers, num_slots, num_heads, head_v_dim,
                     head_k_dim, device, scale_dtype=torch.bfloat16):
            # Not calling base.__init__: it would allocate one int8 state per slot.
            self.num_layers, self.num_slots = num_layers, num_slots
            self.H, self.d_v, self.d_k, self.device = num_heads, head_v_dim, head_k_dim, device
            self.state_dtype = scale_dtype        # the pool passes the state dtype here
            self.shape = (num_layers, num_heads, head_v_dim, head_k_dim)
            self.numel = num_layers * num_heads * head_v_dim * head_k_dim
            self.pages_hi = torch.empty((), dtype=scale_dtype).element_size()
            self.num_pages = num_slots - 1        # slot 0 is SGLang's reserved dummy
            self.arena = torch.empty(self.num_pages, self.numel, dtype=torch.uint8, device=device)
            self.scale = torch.empty(num_slots, num_layers, num_heads, 1, head_k_dim,
                                     dtype=scale_dtype, device=device)
            self.levels = cfg.levels
            self.cap = cfg.levels[-1] if cfg.levels else 0.0
            self.high, self.low = cfg.high_watermark, cfg.low_watermark
            self.timing = cfg.timing
            self.stats = Counter()
            self._reset()
            logger.warning(
                f"adacache: adaptive store, {self.num_pages} pages of {self.numel / 2**20:.1f} MiB, "
                f"full-precision state = {self.pages_hi} pages ({scale_dtype}), "
                f"compressed = 1 page ({cfg.ckpt_format if cfg.levels else 'never used'}); levels {self.levels}, "
                f"watermarks {self.low}/{self.high}")

        # ---- bookkeeping ----

        def _reset(self):
            self.free_pages = list(range(self.num_pages))
            self.pages = {}       # slot -> list of page ids
            self.tier = {}        # slot -> HI | LO | RESERVED
            self.last_used = {}   # slot -> clock (LRU)
            self.clock = 0
            self.level = 0

        def _touch(self, slot):
            self.clock += 1
            self.last_used[slot] = self.clock

        def counts(self):
            c = Counter(self.tier.values())
            return c[HI] + c[RESERVED], c[LO]

        def usage(self):
            return 1.0 - len(self.free_pages) / self.num_pages

        def demand(self):
            """Share of the budget the cached states would need at full precision."""
            hi, lo = self.counts()
            return (hi + lo) * self.pages_hi / self.num_pages

        def target(self):
            return self.levels[self.level - 1] if self.level else 0.0

        def summary(self):
            hi, lo = self.counts()
            return (f"level {self.level} ({self.target():.0%}) | states full {hi} compressed {lo} | "
                    f"pages {self.num_pages - len(self.free_pages)}/{self.num_pages}")

        # ---- policy ----

        def _set_level(self, new, why):
            if new != self.level:
                old, self.level = self.level, new
                self.stats["level_up" if new > old else "level_down"] += 1
                logger.warning(f"adacache: level {old} -> {new} ({why}) | {self.summary()}")

        def _demote_to_target(self):
            hi, lo = self.counts()
            total = hi + lo
            victims = sorted((s for s, t in self.tier.items() if t == HI),
                             key=lambda s: self.last_used[s])
            n = 0
            t0 = None
            for s in victims:
                if lo + n >= self.target() * total - 1e-9:
                    break
                if n == 0:
                    self._sync()   # no queued GPU read of these pages may still be pending
                    t0 = time.perf_counter()
                self._demote(s)
                n += 1
            if n:
                self._sync()       # freed pages are fully rewritten before anyone reuses them
                ms = (time.perf_counter() - t0) * 1000
                self.stats["demoted"] += n
                self.stats["demote_ms"] += ms
                logger.warning(f"adacache: compressed {n} oldest state(s) in {ms:.2f} ms | {self.summary()}")
                self._after_change()

        def stats_json(self):
            st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}
            hi, lo = self.counts()
            st.update(level=self.level, states_full=hi, states_compressed=lo,
                      pages_used=self.num_pages - len(self.free_pages), pages=self.num_pages)
            return json.dumps(st, sort_keys=True)

        def check(self):
            """Page bookkeeping must always add up."""
            used = [p for ps in self.pages.values() for p in ps]
            assert len(used) == len(set(used)), "a page is owned twice"
            assert not set(used) & set(self.free_pages), "a page is both used and free"
            assert len(used) + len(self.free_pages) == self.num_pages, "pages lost"
            for s, t in self.tier.items():
                want = 1 if t == LO else self.pages_hi
                assert len(self.pages[s]) == want, (s, t, len(self.pages[s]))
            assert self.stats["restored_full"] + self.stats["restored_compressed"] == self.stats["restores"]
            assert self.stats["demoted"] <= self.stats["stored"]

        def _after_change(self):
            if self.timing:
                self.check()
                logger.warning(f"adacache: stats {self.stats_json()}")

        def _sync(self):
            # SGLang's overlap scheduler queues GPU work on more than one stream;
            # compressing rewrites and frees pages, so wait for all of it.
            if self.arena.is_cuda:
                torch.cuda.synchronize(self.arena.device)

        def _demote(self, slot):
            pages = self.pages[slot]
            x = self._read_hi(pages)
            q, s = quant(x.unsqueeze(1))
            self.arena[pages[0]] = q.reshape(-1).view(torch.uint8)
            self.scale[slot] = s[:, 0].to(self.scale.dtype)
            self.free_pages.extend(pages[1:])
            self.pages[slot] = pages[:1]
            self.tier[slot] = LO

        def admit(self, n=1):
            """Called before SGLang hands out n new slots: make room for n
            full-precision states, or refuse (SGLang then evicts LRU)."""
            u = self.usage()
            d = self.demand()
            if u >= self.high and self.level < len(self.levels):
                self._set_level(self.level + 1, f"usage {u:.2f} >= {self.high}")
            elif d < self.low and self.level > 0:
                # Lower only when the cached states would fit at full precision
                # below the low watermark. Plain usage would drop right after
                # compressing and make the level flip up and down.
                self._set_level(self.level - 1, f"full-precision demand {d:.2f} < {self.low}")
            self._demote_to_target()
            need = n * self.pages_hi
            while len(self.free_pages) < need and self.level < len(self.levels):
                self._set_level(self.level + 1, "no room for a new state")
                self._demote_to_target()
            if len(self.free_pages) < need:
                self.stats["refused"] += 1
                self._after_change()
                logger.warning(f"adacache: at cap, asking SGLang to evict | {self.summary()}")
                return False
            return True

        def reserve(self, slots):
            for s in slots.tolist():
                if s in self.pages:
                    self.release(torch.tensor([s]))
                k = self.pages_hi
                self.pages[s], self.free_pages = self.free_pages[:k], self.free_pages[k:]
                self.tier[s] = RESERVED
                self._touch(s)

        def release(self, slots):
            for s in slots.reshape(-1).tolist():
                if s in self.pages:
                    self.free_pages.extend(self.pages.pop(s))
                    self.stats["released_" + self.tier.pop(s)] += 1
                    self.last_used.pop(s, None)

        def clear(self):
            self._reset()

        # ---- data movement ----

        def _write_hi(self, pages, x):
            b = x.contiguous().reshape(-1).view(torch.uint8).reshape(self.pages_hi, self.numel)
            self.arena[pages] = b

        def _read_hi(self, pages):
            return self.arena[pages].reshape(-1).view(self.state_dtype).reshape(self.shape)

        def store(self, slots, state):
            if state.dim() == 4:
                state = state.unsqueeze(1)
            slots = slots.reshape(-1)
            for j, s in enumerate(slots.tolist()):
                if s not in self.pages or len(self.pages[s]) < self.pages_hi:
                    self.reserve(torch.tensor([s]))
                self._write_hi(self.pages[s], state[:, j].to(self.state_dtype))
                self.tier[s] = HI
                self._touch(s)
            self.stats["stored"] += len(slots)

        def load(self, slots, out_dtype):
            slots = slots.reshape(-1)
            out = []
            n_hi = n_lo = 0
            if self.timing:
                self._sync()
                t0 = time.perf_counter()
            for s in slots.tolist():
                if self.tier.get(s) == LO:
                    p = self.pages[s][0]
                    q = self.arena[p].view(torch.int8).reshape(self.shape)
                    out.append(dequant(q, self.scale[s], out_dtype))
                    n_lo += 1
                else:
                    out.append(self._read_hi(self.pages[s]).to(out_dtype))
                    n_hi += 1
                self._touch(s)
            res = torch.stack(out, dim=1)
            self.stats["restored_full"] += n_hi
            self.stats["restored_compressed"] += n_lo
            self.stats["restores"] += n_hi + n_lo
            took = ""
            if self.timing:
                self._sync()
                ms = (time.perf_counter() - t0) * 1000
                self.stats["restore_ms_full" if n_lo == 0 else "restore_ms_compressed"] += ms
                self.stats["restore_events_full" if n_lo == 0 else "restore_events_compressed"] += 1
                took = f" in {ms:.2f} ms"
            logger.warning(f"adacache: restore full={n_hi} compressed={n_lo}{took} | {self.summary()}")
            self._after_change()
            return res

        def mem_usage_bytes(self):
            return (self.arena.numel() * self.arena.element_size()
                    + self.scale.numel() * self.scale.element_size())

        def bytes_per_slot(self):
            return self.mem_usage_bytes() // max(1, self.num_pages)

    return TieredCheckpointStore


def attach_to_pool(pool):
    """Route the pool's slot lifecycle through the store: admission before
    alloc, page release on free and clear. Instance attributes, so only this
    pool object changes."""
    store = pool.temporal
    orig_alloc, orig_free, orig_clear = pool.alloc, pool.free, pool.clear

    def alloc(n=1):
        if not store.admit(n):
            return None
        slots = orig_alloc(n)
        if slots is not None:
            store.reserve(slots)
        return slots

    def free(slots):
        store.release(slots)
        orig_free(slots)

    def clear():
        store.clear()
        orig_clear()

    pool.alloc, pool.free, pool.clear = alloc, free, clear
    logger.warning("adacache: checkpoint pool alloc/free routed through the adaptive store")
