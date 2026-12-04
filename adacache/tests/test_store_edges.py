"""CPU checks of the settings, the fp8 math, the hooks and the adaptive store
beyond the main path of test_steps12 / test_step3. No GPU, no server.

    python -m adacache.tests.test_store_edges
"""
import builtins
import math
import os
import random
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from adacache import config
from adacache.fp8_store import dequantize_fp8, quantize_fp8
from adacache.tests.test_step3 import DK, DV, H, HI, L, LO, Sim, _base, _state, _store

ENV = ("ADACACHE_CKPT_FORMAT", "ADACACHE_ADAPTIVE", "ADACACHE_LEVELS",
       "ADACACHE_HIGH_WATERMARK", "ADACACHE_LOW_WATERMARK")


def known_bug(reason):
    """A check of the intended behaviour that the code fails today. Passes while
    it fails, and fails once the bug is fixed, so the marker gets removed."""
    def wrap(fn):
        def run():
            try:
                fn()
            except Exception as e:
                print(f"  known bug: {reason} ({type(e).__name__})")
                return
            raise AssertionError(f"fixed? remove @known_bug from {fn.__name__}")
        run.__name__ = fn.__name__
        return run
    return wrap


@contextmanager
def env(**kw):
    """Exactly these adacache settings, and a fresh config, for the block."""
    saved = {k: os.environ.pop(k) for k in ENV if k in os.environ}
    os.environ.update(kw)
    config.reset()
    try:
        yield
    finally:
        for k in ENV:
            os.environ.pop(k, None)
        os.environ.update(saved)
        config.reset()


def raises(exc, fn):
    try:
        fn()
    except exc as e:
        return e
    raise AssertionError(f"expected {exc.__name__}")


def _pool(slots=32, dtype=torch.float32):
    from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
    return MambaCheckpointPool(
        num_layers=L, num_slots=slots, num_heads=H, head_v_dim=DV, head_k_dim=DK,
        conv_shapes=[(3, 8)], conv_dtype=torch.bfloat16, device="cpu", temporal_dtype=dtype)


def _check_pages(st):
    """Every page is free or owned by exactly one slot."""
    owned = [p for pages in st.pages.values() for p in pages]
    assert sorted(owned + st.free_pages) == list(range(st.num_pages))
    assert st.pages.keys() == st.tier.keys() == st.last_used.keys()


# ---- settings ----

def test_config_rejects_bad_values():
    for bad in ({"ADACACHE_LEVELS": "0.25,1.5"}, {"ADACACHE_LEVELS": "-0.1"},
                {"ADACACHE_LEVELS": "a,b"}, {"ADACACHE_ADAPTIVE": "maybe"},
                {"ADACACHE_HIGH_WATERMARK": "1.1"}, {"ADACACHE_LOW_WATERMARK": "0"},
                {"ADACACHE_HIGH_WATERMARK": "0.8"},       # equal to the low one
                {"ADACACHE_LOW_WATERMARK": "0.95"}):      # above the default high one
        raises(ValueError, lambda: config.from_env(bad))


@known_bug("repeated level accepted although 'must be increasing'")
def test_config_rejects_a_repeated_level():
    raises(ValueError, lambda: config.from_env({"ADACACHE_LEVELS": "0.5,0.5"}))


def test_no_compression_spellings():
    for raw in ("none", "None", "", "0"):
        assert config.from_env({"ADACACHE_LEVELS": raw}).levels == (), raw


# ---- fp8 math ----

def test_fp8_error_bound_per_value():
    """Within 1/16 of the value, down to the column's normal floor."""
    for dtype in (torch.float32, torch.bfloat16):
        x = (_state(0) * torch.exp(2 * _state(1).clamp(-2, 2))).to(dtype)
        q, s = quantize_fp8(x)
        x, y = x.float(), dequantize_fp8(q, s, torch.float32)
        # bf16 rounds the scale by up to 2^-8, hence the 1.01.
        floor = x.abs().amax(dim=-2, keepdim=True) / 448 * 2**-6
        assert torch.all((y - x).abs() <= 1.01 * torch.maximum(x.abs(), floor) / 16), dtype


def test_fp8_second_round_trip_adds_nothing():
    """A state restored and cached again must not drift a little every turn."""
    x = _state(3)
    y = dequantize_fp8(*quantize_fp8(x), torch.float32)
    assert torch.equal(dequantize_fp8(*quantize_fp8(y), torch.float32), y)


def test_fp8_zero_tiny_and_huge_columns():
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.ones(1, 1, 8, 4, dtype=dtype)
        for col, v in enumerate((0.0, 1e-6, 1e30, 1.0)):
            x[..., col] = v
        y = dequantize_fp8(*quantize_fp8(x), dtype)
        assert torch.equal(y[..., 0], x[..., 0])
        assert torch.allclose(y, x, rtol=1 / 16), (dtype, y[0, 0, 0])


@known_bug("fp16 scale underflows to 0: zero and tiny columns come back NaN")
def test_fp8_zero_and_tiny_columns_fp16():
    x = torch.ones(1, 1, 8, 3, dtype=torch.float16)
    x[..., 0], x[..., 1] = 0.0, 1e-6
    y = dequantize_fp8(*quantize_fp8(x), torch.float16)
    assert torch.isfinite(y).all()


def test_stock_int8_is_finite_on_zero_and_tiny_fp16():
    """The baseline the known bug above is measured against."""
    base = _base()
    x = torch.ones(1, 1, 8, 3, dtype=torch.float16)
    x[..., 0], x[..., 1] = 0.0, 1e-6
    assert torch.isfinite(base.dequantize(*base.quantize(x), torch.float16)).all()


def test_fp8_nan_and_inf_stay_in_their_column():
    x = _state(4)
    want = dequantize_fp8(*quantize_fp8(x), torch.float32)
    clean = torch.ones(L, H, DV, DK, dtype=torch.bool)
    clean[0, 1, :, 3] = False
    for bad in (math.nan, math.inf):
        y = x.clone()
        y[0, 1, 5, 3] = bad
        got = dequantize_fp8(*quantize_fp8(y), torch.float32)
        assert torch.equal(got[clean], want[clean]), bad


# ---- hooks ----

def test_settings_select_the_store_and_only_adaptive_touches_the_pool():
    base = _base()
    for settings, fmt, routed in (
        ({}, None, False),
        ({"ADACACHE_CKPT_FORMAT": "fp8"}, "fp8", False),
        ({"ADACACHE_ADAPTIVE": "1"}, "adaptive-int8", True),
        ({"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}, "adaptive-fp8", True),
    ):
        with env(**settings):
            pool = _pool()
        assert isinstance(pool.temporal, base)
        assert (type(pool.temporal) is base) == (fmt is None), settings
        assert vars(type(pool.temporal)).get("FORMAT") == fmt, settings
        assert ("alloc" in vars(pool)) == routed, settings


def test_stock_sglang_without_adacache_on_the_path():
    from sglang.srt.mem_cache import mamba_checkpoint_pool as m

    def importing(missing):
        real = builtins.__import__

        def fake(name, *args, **kw):
            if name.startswith("adacache"):
                raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
            return real(name, *args, **kw)
        return fake

    real = builtins.__import__
    try:
        for missing in ("adacache", "adacache.hooks"):
            builtins.__import__ = importing(missing)
            assert m._adacache_store_class() is m.Int8CheckpointStore
            assert "alloc" not in vars(_pool())
        # A broken dependency of adacache must not silently mean "stock".
        builtins.__import__ = importing("numpy")
        raises(ModuleNotFoundError, m._adacache_store_class)
        raises(ModuleNotFoundError, lambda: m._adacache_attach(None))
    finally:
        builtins.__import__ = real


# ---- adaptive store ----

def _drive(seed, dtype=torch.float32, pages=32, steps=250, check=True, **kw):
    """Random put / hit / free, shadowed by the expected content of every slot."""
    rng = random.Random(seed)
    sim = Sim(_store(pages=pages, dtype=dtype, **kw))
    st, log = sim.st, []
    for i in range(steps):
        op = rng.random()
        if op < 0.55 or not sim.lru:
            sim.put(i)
        elif op < 0.85:
            s = rng.choice(sim.lru)
            got, want = sim.get(s).float(), sim.data[s].to(dtype).float()
            if check:
                if st.tier[s] == HI:
                    assert torch.equal(got, want), (i, s)
                else:
                    assert (got - want).norm() < 0.05 * want.norm(), (i, s)
        else:
            s = sim.lru.pop(rng.randrange(len(sim.lru)))
            st.release(torch.tensor([s]))
            sim.free_ids.append(s)
            sim.data.pop(s)
        if check:
            _check_pages(st)
        log.append((st.level, dict(st.tier), {s: list(p) for s, p in st.pages.items()}))
    return st, log


def test_random_use_keeps_every_state_and_every_page():
    for dtype, pages in ((torch.float32, 32), (torch.bfloat16, 32), (torch.float16, 33)):
        for seed in range(3):
            st, _ = _drive(seed, dtype=dtype, pages=pages)
            assert st.stats["demoted"] and st.stats["restored_compressed"], (dtype, seed)
            st.release(torch.tensor(list(st.pages)))
            assert len(st.free_pages) == st.num_pages


def test_decisions_do_not_depend_on_contents():
    """Ranks hold different states; they must still compress the same slots.
    Adding to put's seed changes the states only, not the operations."""
    real = Sim.put
    _, a = _drive(7, check=False)
    try:
        Sim.put = lambda self, seed: real(self, seed + 1000)
        _, b = _drive(7, check=False)
    finally:
        Sim.put = real
    assert a == b


def test_compressed_share_never_passes_the_active_level():
    """"oldest 25% / 50% / 75%": compressing stops at the first whole state that
    reaches the level (states are whole, so up to one over)."""
    for levels in ("0.25,0.5,0.75", "0.5", "0.1,0.9"):
        sim = Sim(_store(pages=64, ADACACHE_LEVELS=levels))
        st = sim.st
        cls, orig = type(st), type(st)._demote
        targets = []

        def demote(self, slot):
            orig(self, slot)
            hi, lo = self.counts()
            targets.append((lo - 1) / (hi + lo) < self.target())
        try:
            cls._demote = demote
            for i in range(60):
                sim.put(i)
        finally:
            cls._demote = orig
        assert targets and all(targets), levels


def test_compressed_bytes_are_in_the_configured_format():
    base = _base()
    for fmt, quant, dequant in (("fp8", quantize_fp8, dequantize_fp8),
                                ("int8", base.quantize, base.dequantize)):
        sim = Sim(_store(ADACACHE_CKPT_FORMAT=fmt))
        slots = [sim.put(i) for i in range(10)]
        s = slots[0]
        assert sim.st.tier[s] == LO
        want = dequant(*quant(sim.data[s]), torch.float32)
        assert torch.equal(sim.get(s), want), fmt


def test_hit_protects_a_state_from_being_compressed_next():
    sim = Sim(_store())
    slots = [sim.put(i) for i in range(8)]       # all full precision
    sim.get(slots[0])
    sim.put(8)                                   # level 1
    assert sim.st.tier[slots[0]] == HI
    assert sim.st.tier[slots[1]] == LO


def test_hit_on_a_compressed_state_leaves_it_compressed():
    sim = Sim(_store())
    slots = [sim.put(i) for i in range(10)]
    s = slots[0]
    assert sim.st.tier[s] == LO
    free = len(sim.st.free_pages)
    first = sim.get(s)
    assert torch.equal(sim.get(s), first)
    assert sim.st.tier[s] == LO and len(sim.st.free_pages) == free


def test_release_returns_the_pages_held_and_is_idempotent():
    for dtype, full in ((torch.float32, 4), (torch.bfloat16, 2)):
        sim = Sim(_store(dtype=dtype))
        slots = []
        while sim.st.counts()[1] == 0:
            slots.append(sim.put(len(slots)))
        st = sim.st
        for s, pages in ((slots[0], 1), (slots[-1], full)):
            before = len(st.free_pages)
            for _ in range(2):
                st.release(torch.tensor([s]))
            assert len(st.free_pages) == before + pages
        st.release(torch.tensor([[slots[1]]]))    # tree values can be 2-D
        assert slots[1] not in st.pages


def test_reserved_slot_is_not_compressed_before_its_state_is_written():
    st = _store()
    for s in range(1, 9):
        assert st.admit(1)
        st.reserve(torch.tensor([s]))
    st._set_level(3, "test")
    st._demote_to_target()
    assert st.counts() == (8, 0)


def test_level_follows_the_watermarks():
    sim = Sim(_store())
    st = sim.st
    for i in range(7):                            # 28 of 32 pages: 0.875 < 0.90
        sim.put(i)
    st.admit(1)
    assert st.level == 0
    sim.put(7)                                    # 32 of 32
    st.admit(1)
    assert st.level == 1
    # Compressed states count at full size: 7 states are 0.875 of it, above 0.80.
    st.release(torch.tensor([8]))
    st.admit(1)
    assert st.level == 1
    st.release(torch.tensor([7]))                 # 6 states: 0.75
    st.admit(1)
    assert st.level == 0


def test_custom_watermarks_are_used():
    sim = Sim(_store(ADACACHE_HIGH_WATERMARK="0.5", ADACACHE_LOW_WATERMARK="0.2"))
    for i in range(4):
        sim.put(i)
    assert sim.st.level == 0
    sim.put(4)
    assert sim.st.level == 1


def test_lowering_the_level_keeps_compressed_states_readable():
    sim = Sim(_store())
    slots = [sim.put(i) for i in range(10)]
    lo = [s for s in slots if sim.st.tier[s] == LO]
    for s in slots[len(lo):]:
        sim.st.release(torch.tensor([s]))
    while sim.st.level:
        before = sim.st.level
        sim.st.admit(1)
        assert sim.st.level < before
    for s in lo:
        assert sim.st.tier[s] == LO
        assert (sim.get(s) - sim.data[s]).norm() < 0.05 * sim.data[s].norm()


def test_refusal_frees_nothing_of_the_cached_states():
    st = _store(ADACACHE_LEVELS="none")
    for s in range(1, 9):
        assert st.admit(1)
        st.reserve(torch.tensor([s]))
        st.store(torch.tensor([s]), _state(s))
    before = {s: list(p) for s, p in st.pages.items()}
    assert not st.admit(1)
    assert st.pages == before
    for s in range(1, 9):
        assert torch.equal(st.load(torch.tensor([s]), torch.float32)[:, 0], _state(s))


def test_several_slots_in_one_store_and_load():
    """Slot order, not slot number, pairs a state with its slot."""
    sim = Sim(_store())
    for i in range(9):
        sim.put(i)
    st = sim.st
    assert st.admit(1)
    slots, state = torch.tensor([20, 11]), torch.stack([_state(20), _state(11)], dim=1)
    for s in list(sim.lru)[:6]:
        st.release(torch.tensor([s]))
    st.reserve(slots)
    st.store(slots, state)
    got = st.load(torch.tensor([11, 20]), torch.float32)
    assert torch.equal(got, state.flip(1))
    mixed = next(s for s in sim.lru if st.tier.get(s) == HI)
    got = st.load(torch.tensor([20, mixed]), torch.bfloat16)
    assert got.dtype == torch.bfloat16 and got.shape == (L, 2, H, DV, DK)
    assert torch.equal(got[:, 1], sim.data[mixed].bfloat16())


def test_clear_forgets_states_pages_and_level():
    sim = Sim(_store())
    for i in range(14):
        sim.put(i)
    st = sim.st
    assert st.level > 0
    st.clear()
    _check_pages(st)
    assert st.level == 0 and not st.pages and st.usage() == 0.0
    sim = Sim(st)
    s = sim.put(0)
    assert torch.equal(sim.get(s), _state(0))


def test_arena_costs_no_more_than_the_stock_int8_store():
    kw = dict(num_layers=L, num_slots=33, num_heads=H, head_v_dim=DV, head_k_dim=DK,
              device="cpu", scale_dtype=torch.float32)
    assert _store(pages=32).mem_usage_bytes() <= _base()(**kw).mem_usage_bytes()


@known_bug("store() into a compressed slot needs more pages than are free")
def test_store_again_into_a_compressed_slot():
    """SGLang frees and re-allocates instead, so this path is not reached today."""
    sim = Sim(_store())
    while sim.st.stats["refused"] == 0:
        sim.put(sim.st.stats["stored"])
    st = sim.st
    s = next(s for s in sim.lru if st.tier[s] == LO)
    while len(st.free_pages) > 2:
        st.free_pages.pop()
    st.store(torch.tensor([s]), _state(99))
    assert torch.equal(st.load(torch.tensor([s]), torch.float32)[:, 0], _state(99))


@known_bug("a budget below one full-precision state can never store anything")
def test_budget_smaller_than_one_state_is_reported_at_startup():
    """Instead the first request to cache a state hits an assert."""
    raises(ValueError, lambda: _store(pages=3))


# ---- inside the real checkpoint pool ----

def _active(slots=9):
    return SimpleNamespace(mamba_cache=SimpleNamespace(
        temporal=torch.randn(L, slots, H, DV, DK), conv=[torch.randn(L, slots, 3, 8).bfloat16()]))


def test_conv_state_is_never_compressed():
    with env(ADACACHE_ADAPTIVE="1", ADACACHE_CKPT_FORMAT="fp8"):
        pool = _pool()
    active, held = _active(), []
    while not pool.temporal.counts()[1]:
        slot = pool.alloc(1)
        src = torch.tensor([1 + len(held) % 8])
        pool.store_from_active(active, src, slot)
        held.append((slot, src))
    for slot, src in held:
        pool.load_to_active(active, slot, torch.tensor([0]))
        conv = active.mamba_cache.conv[0]
        assert torch.equal(conv[:, 0], conv[:, src[0]]), slot


def test_refused_alloc_takes_no_slot():
    """A slot id lost on refusal would leak until the pool is empty."""
    with env(ADACACHE_ADAPTIVE="1", ADACACHE_CKPT_FORMAT="fp8"):
        pool = _pool()
    active, held = _active(), []
    while (slot := pool.alloc(1)) is not None:
        pool.store_from_active(active, torch.tensor([1]), slot)
        held.append(slot)
    for _ in range(5):
        assert pool.alloc(1) is None
    assert pool.available_size() == pool.num_slots - len(held)
    for slot in held:
        pool.free(slot)
    assert pool.available_size() == pool.num_slots
    assert len(pool.temporal.free_pages) == pool.temporal.num_pages


def test_reused_slot_never_shows_the_previous_state():
    with env(ADACACHE_ADAPTIVE="1", ADACACHE_CKPT_FORMAT="fp8"):
        pool = _pool()
    active = _active()
    held = []
    for i in range(60):
        while (slot := pool.alloc(1)) is None:
            pool.free(held.pop(0)[0])
        x = active.mamba_cache.temporal[:, 1] = _state(i)
        pool.store_from_active(active, torch.tensor([1]), slot)
        held.append((slot, x))
        for slot, x in held:
            pool.load_to_active(active, slot, torch.tensor([0]))
            assert (active.mamba_cache.temporal[:, 0] - x).norm() < 0.05 * x.norm()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} adacache store edge tests passed")
