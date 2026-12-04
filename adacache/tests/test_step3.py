"""CPU checks for Step 3 (adaptive store). No GPU, no server.

    python -m adacache.tests.test_step3
"""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from adacache import config
from adacache.tiered_store import HI, LO, make_tiered_store_class

L, H, DV, DK = 2, 2, 16, 16


def _base():
    from sglang.srt.mem_cache.mamba_checkpoint_pool import Int8CheckpointStore
    return Int8CheckpointStore


def _cfg(**kw):
    env = {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}
    env.update(kw)
    return config.from_env(env)


def _store(pages=32, dtype=torch.float32, **kw):
    cls = make_tiered_store_class(_base(), _cfg(**kw))
    return cls(num_layers=L, num_slots=pages + 1, num_heads=H, head_v_dim=DV,
               head_k_dim=DK, device="cpu", scale_dtype=dtype)


def _state(seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(L, H, DV, DK, generator=g)
            * torch.exp(torch.randn(L, H, DV, DK, generator=g)))


class Sim:
    """Drives a store the way SGLang does: admit, take a slot id, store; on
    refusal, evict the least recently used slot (stock LRU) and retry."""

    def __init__(self, store):
        self.st, self.free_ids = store, list(range(1, store.num_slots))
        self.data, self.lru = {}, []

    def put(self, seed):
        for _ in range(16):
            if self.st.admit(1):
                break
            victim = self.lru.pop(0)
            self.st.release(torch.tensor([victim]))
            self.free_ids.append(victim)
            self.data.pop(victim)
        else:
            raise AssertionError("could not admit")
        s = self.free_ids.pop(0)
        self.st.reserve(torch.tensor([s]))
        x = _state(seed)
        self.st.store(torch.tensor([s]), x)
        self.data[s], self.lru = x, self.lru + [s]
        return s

    def get(self, s):
        self.lru.remove(s)
        self.lru.append(s)
        return self.st.load(torch.tensor([s]), torch.float32)[:, 0]


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_full_precision_roundtrip_is_exact():
    sim = Sim(_store())
    s = sim.put(0)
    assert sim.st.tier[s] == HI and len(sim.st.pages[s]) == 4  # fp32 = 4 pages
    assert torch.equal(sim.get(s), sim.data[s])


def test_bf16_state_takes_two_pages():
    st = _store(dtype=torch.bfloat16)
    assert st.pages_hi == 2


def test_compresses_oldest_first_and_restores():
    sim = Sim(_store())
    slots = [sim.put(i) for i in range(9)]      # 8 fit at full precision, 9th forces compression
    st = sim.st
    lo = [s for s in slots if st.tier[s] == LO]
    assert lo, "nothing was compressed"
    assert lo == slots[:len(lo)], f"not oldest-first: {lo}"
    assert st.tier[slots[-1]] == HI, "newest state should stay full precision"
    for s in slots:
        err = _rel(sim.get(s), sim.data[s])
        assert (err == 0.0) if s not in lo else (0 < err < 0.05), (s, err)
    assert len(st.free_pages) + sum(len(p) for p in st.pages.values()) == st.num_pages


def test_levels_cap_then_evict():
    sim = Sim(_store())
    st = sim.st
    seen_levels, max_states = set(), 0
    for i in range(60):
        sim.put(i)
        hi, lo = st.counts()
        seen_levels.add(st.level)
        max_states = max(max_states, hi + lo)
        assert lo <= 0.75 * (hi + lo) + 1, (hi, lo)
    assert seen_levels >= {1, 2, 3}, seen_levels
    assert st.stats["refused"] > 0, "never reached the cap"
    # 32 pages, fp32 = 4 pages, cap 75%: at most 4 full + 14 compressed... ~18 states
    assert 16 <= max_states <= 19, max_states
    print(f"  32 pages: up to {max_states} cached states with compression "
          f"(8 at full precision only); {dict(st.stats)}")


def test_no_levels_is_full_precision_baseline():
    sim = Sim(_store(ADACACHE_LEVELS="none"))
    for i in range(20):
        sim.put(i)
    hi, lo = sim.st.counts()
    assert lo == 0 and hi == 8, (hi, lo)
    assert sim.st.stats["refused"] == 12


def test_level_drops_when_usage_falls():
    sim = Sim(_store())
    slots = [sim.put(i) for i in range(14)]
    assert sim.st.level >= 1
    for s in slots[:12]:
        sim.st.release(torch.tensor([s]))
    sim.st.admit(1)
    assert sim.st.level < 3


def test_level_does_not_flap_while_states_only_grow():
    sim = Sim(_store())
    levels = []
    while sim.st.stats["refused"] == 0:
        sim.put(len(levels))
        levels.append(sim.st.level)
    assert levels == sorted(levels), f"level went down with no state freed: {levels}"
    assert sim.st.stats["level_down"] == 0


def test_int8_format_also_works():
    sim = Sim(_store(ADACACHE_CKPT_FORMAT="int8"))
    slots = [sim.put(i) for i in range(10)]
    s = next(s for s in slots if sim.st.tier[s] == LO)
    assert 0 < _rel(sim.get(s), sim.data[s]) < 0.05


def test_inside_real_checkpoint_pool():
    """The real MambaCheckpointPool, built through the hook, with a fake active pool."""
    os.environ.update({"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"})
    config.reset()
    try:
        from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
        pool = MambaCheckpointPool(num_layers=L, num_slots=32, num_heads=H, head_v_dim=DV,
                                   head_k_dim=DK, conv_shapes=[(3, 8)], conv_dtype=torch.bfloat16,
                                   device="cpu", temporal_dtype=torch.float32)
        assert pool.temporal.FORMAT == "adaptive-fp8"
        active = SimpleNamespace(mamba_cache=SimpleNamespace(
            temporal=torch.randn(L, 9, H, DV, DK), conv=[torch.randn(L, 9, 3, 8).bfloat16()]))
        held = []
        for i in range(40):
            slot = pool.alloc(1)
            if slot is None:                      # SGLang would evict LRU here
                pool.free(held.pop(0))
                slot = pool.alloc(1)
                if slot is None:
                    pool.free(held.pop(0))
                    slot = pool.alloc(1)
            assert slot is not None
            src = torch.tensor([1 + i % 8])
            pool.store_from_active(active, src, slot)
            held.append(slot)
        st = pool.temporal
        hi, lo = st.counts()
        assert lo > 0 and hi > 0, (hi, lo)
        newest, oldest = held[-1], held[0]
        pool.load_to_active(active, newest, torch.tensor([0]))
        assert torch.equal(active.mamba_cache.temporal[:, 0], active.mamba_cache.temporal[:, 1 + 39 % 8])
        pool.load_to_active(active, oldest, torch.tensor([0]))
        assert st.tier[oldest.item()] == LO
        pool.clear()
        assert len(st.free_pages) == st.num_pages and not st.pages
    finally:
        os.environ.pop("ADACACHE_ADAPTIVE")
        config.reset()


def test_eviction_retry_hook_installed():
    root = Path(importlib.util.find_spec("sglang").origin).parent
    src = (root / "srt/mem_cache/unified_cache/components/mamba.py").read_text()
    assert "a page-budgeted store can need several evictions" in src
    pool_src = (root / "srt/mem_cache/mamba_checkpoint_pool.py").read_text()
    assert "_adacache_attach(self)" in pool_src


def test_step8_counters_and_checks():
    import json
    sim = Sim(_store(ADACACHE_TIMING="1"))
    assert sim.st.timing
    for i in range(40):
        s = sim.put(i)
        if i % 3 == 0:
            sim.get(s)
        sim.st.check()
    for s in list(sim.data)[:5]:
        sim.get(s)
    sim.st.check()
    st = json.loads(sim.st.stats_json())
    assert st["restores"] == st["restored_full"] + st["restored_compressed"] > 0
    assert st["restore_events_full"] + st.get("restore_events_compressed", 0) == st["restores"]
    assert st["demote_ms"] >= 0 and st["demoted"] <= st["stored"]
    assert st["released_lo"] + st.get("released_hi", 0) == sim.st.stats["refused"]
    # a compressed state can be restored many times: restores may exceed compressions
    s = next(s for s, t in sim.st.tier.items() if t == LO)
    for _ in range(3):
        sim.get(s)
    assert sim.st.tier[s] == LO
    print(f"  stats {st}")


def test_timing_off_by_default():
    assert not _store().timing


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} adacache Step 3 tests passed")
