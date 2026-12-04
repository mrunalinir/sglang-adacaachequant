"""CPU checks of the cached-state stores under SGLang's own radix tree: insert,
hit, evict, lock and flush go through the real cache and slot allocators.

    python -m adacache.tests.test_real_tree
"""
from array import array

import torch

from adacache.tests.test_store_edges import _check_pages, env, raises

ADAPTIVE = {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}
STORES = ({}, {"ADACACHE_CKPT_FORMAT": "fp8"},
          {"ADACACHE_ADAPTIVE": "1", "ADACACHE_LEVELS": "none"},
          {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "int8"}, ADAPTIVE)
N = 20          # tokens per prompt


class Tree:
    """A hybrid (K/V + GDN state) cache whose states live in the checkpoint pool
    (2 x 16 slots of bf16, i.e. 2 pages per full-precision state)."""

    def __init__(self, slots=16):
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.test.kits.unified_radix_cache import fixtures
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures

        self.STATE = ComponentType.MAMBA
        self.f = fixtures
        cfg = CacheConfig(
            page_size=1, components=(ComponentType.FULL, ComponentType.MAMBA), num_layers=2,
            full_attention_layer_ids=(0,), mamba_cache_size=slots, kv_size=4096,
            max_num_reqs=4, max_context_len=512, enable_int8_mamba_checkpoint=True)
        get_device, fixtures.get_device = fixtures.get_device, lambda: "cpu"
        try:
            self.cache, self.alloc, self.rtp = fixtures.build_fixture(
                cfg, tree_core_backend="python")
        finally:
            fixtures.get_device = get_device
        maker = type("M", (UnifiedRadixCacheFixtures,), {"cfg": cfg})()
        self.slot = maker._make_req(self.rtp).kv.mamba_pool_idx.view(-1)
        self.spare = maker._make_req(self.rtp).kv.mamba_pool_idx.view(-1)
        self.pool = self.rtp.state.ckpt_pool
        self.active = self.rtp.mamba_pool.mamba_cache
        self.comp = self.cache.components[self.STATE]

    def tokens(self, i):
        return list(range(i * 100, i * 100 + N))

    def state(self, i):
        g = torch.Generator().manual_seed(i)
        shape = self.active.temporal[:, 0].shape
        return torch.randn(shape, generator=g).to(self.active.temporal.dtype)

    def put(self, i):
        """A request finishes: its state is cached at the end of prompt i."""
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        self.active.temporal[:, self.slot] = self.state(i).unsqueeze(1)
        self.active.conv[0][:, self.slot] = i
        ckpt = self.comp._commit_int8_checkpoint(self.slot)
        key = RadixKey(array("q", self.tokens(i)))
        return self.cache.insert(InsertParams(
            key=key, value=self.alloc.alloc(N), mamba_value=ckpt)).last_device_node

    def hit(self, i):
        """Prompt i comes back: the state it resumes from, or None on a miss."""
        m = self.f.match_prefix(self.cache, self.tokens(i))
        if m.device_prefix_len != N:
            return None
        ckpt = self.f.node_device_value(self.cache, m.last_device_node, self.STATE)
        self.pool.load_to_active(self.rtp.mamba_pool, ckpt.view(-1), self.spare)
        assert torch.all(self.active.conv[0][:, self.spare] == i), "another state's conv"
        return self.active.temporal[:, self.spare].squeeze(1).clone()

    def check(self):
        """The server's idle check: cached + free slots = all slots."""
        held = self.cache.mamba_evictable_size() + self.cache.mamba_protected_size()
        assert held + self.pool.available_size() == self.pool.num_slots
        if "adaptive" in getattr(self.pool.temporal, "FORMAT", ""):
            assert len(self.pool.temporal.pages) == held
            _check_pages(self.pool.temporal)


def test_every_store_returns_the_right_state_under_churn():
    for settings in STORES:
        with env(**settings):
            t = Tree()
        hits = 0
        for i in range(80):
            t.put(i)
            for j in (i, max(0, i - 5), i // 2):
                got = t.hit(j)
                if got is not None:
                    want = t.state(j).float()
                    assert (got.float() - want).norm() < 0.05 * want.norm(), (settings, i, j)
                    hits += 1
            t.check()
        assert hits > 80, settings
        t.cache.sanity_check()


def test_adaptive_keeps_more_states_than_full_precision():
    """Same bytes: full precision < adaptive < everything compressed."""
    held = []
    for settings in (STORES[2], ADAPTIVE, STORES[1]):
        with env(**settings):
            t = Tree()
        for i in range(60):
            t.put(i)
        held.append(t.cache.mamba_evictable_size())
    assert held[0] < held[1] < held[2], held
    assert held[0] == 16 and held[2] == 32, held


def test_newest_states_come_back_bit_exact():
    with env(**ADAPTIVE):
        t = Tree()
    for i in range(60):
        t.put(i)
        assert torch.equal(t.hit(i), t.state(i)), i
    assert t.pool.temporal.stats["demoted"] > 0


def test_eviction_goes_from_the_oldest_state():
    with env(**ADAPTIVE):
        t = Tree()
    for i in range(24):
        t.put(i)
    kept = t.pool.temporal.counts()
    for i in range(24, 40):
        t.put(i)
    alive = [i for i in range(40) if t.hit(i) is not None]
    assert alive == list(range(40 - len(alive), 40)), alive
    assert len(alive) >= sum(kept) - 1


def test_eviction_repeats_until_the_store_admits():
    """With the default levels one eviction is enough, so refuse a few times here."""
    with env(**ADAPTIVE):
        t = Tree()
    for i in range(20):
        t.put(i)
    alloc, evict = t.pool.alloc, t.cache.evict
    for refusals in (1, 3):
        left, evictions = [None] * refusals, []
        t.pool.alloc = lambda n: left.pop() if left else alloc(n)
        t.cache.evict = lambda p: evictions.append(p.mamba_num) or evict(p)
        held = t.cache.mamba_evictable_size()
        t.put(100 + refusals)
        assert evictions == [1] * refusals
        assert t.cache.mamba_evictable_size() == held - refusals + 1
        t.pool.alloc, t.cache.evict = alloc, evict
    t.check()


def test_states_of_running_requests_survive_eviction():
    with env(**ADAPTIVE):
        t = Tree()
    node = t.put(0)
    lock = t.cache.inc_lock_ref(node)
    for i in range(1, 60):
        t.put(i)
    t.check()
    want = t.state(0).float()
    assert (t.hit(0).float() - want).norm() < 0.05 * want.norm()
    t.cache.dec_lock_ref(node, lock.to_dec_params())


def test_all_states_locked_fails_loudly_and_keeps_them():
    """As in stock SGLang: no slot can be freed, so the assert fires."""
    with env(**ADAPTIVE):
        t = Tree()
    n = 0

    def fill():
        nonlocal n
        for i in range(60):
            t.cache.inc_lock_ref(t.put(i))
            n += 1
    raises(AssertionError, fill)
    t.check()
    for i in range(n):
        want = t.state(i).float()
        assert (t.hit(i).float() - want).norm() < 0.05 * want.norm(), i


def test_recaching_a_prompt_does_not_leak_a_slot():
    with env(**ADAPTIVE):
        t = Tree()
    for i in range(6):
        t.put(i)
    free = t.pool.available_size()
    for _ in range(50):
        ckpt = t.comp._commit_int8_checkpoint(t.slot)
        t.comp._free_mamba_value(ckpt)
    assert t.pool.available_size() == free
    t.check()


def test_flush_empties_the_store_and_it_is_usable_again():
    with env(**ADAPTIVE):
        t = Tree()
    for i in range(40):
        t.put(i)
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    t.cache.evict(EvictParams(mamba_num=t.pool.num_slots))
    assert t.pool.available_size() == t.pool.num_slots
    assert len(t.pool.temporal.free_pages) == t.pool.temporal.num_pages
    t.put(50)
    assert torch.equal(t.hit(50), t.state(50))
    t.pool.clear()
    assert not t.pool.temporal.pages


def test_together_with_adaptive_kv_precision():
    """K/V moves to fp8 in the pool, states stay in this store: both compress, a hit
    restores the K/V and starts from the right state, whichever store is on."""
    from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN
    try:
        from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
    except ModuleNotFoundError:
        return print("  skipped: this SGLang has no kv_precision")
    for settings in STORES:
        with env(**settings):
            t = Tree()
        t.cache.init_adaptive_precision(
            AdaptiveKVPrecisionConfig(), families=[TREE_TOKEN, TREE_STATE], forward_stream=None)
        tier, kv = t.cache.adaptive_precision, t.alloc.get_kvcache().full_kv_pool
        restored = 0
        for i in range(60):
            t.put(i)
            m = t.f.match_prefix(t.cache, t.tokens(i))
            rows = t.cache.path_device_indices(m.last_device_node)
            kv.k_buffer[0][rows] = (i % 7) + 1.0       # exact in fp8
            kv.v_buffer[0][rows] = -(i % 7) - 1.0
            tier._release_duplicates()
            tier._cool_tokens(N)                       # as under load
            for j in (i - 4, i - 8):
                m = t.f.match_prefix(t.cache, t.tokens(max(0, j)))
                if j < 0 or not m.host_hit_length:
                    continue
                assert m.host_hit_length == N and t.hit(j) is None
                assert t.cache.load_back(m.best_match_node)
                want = t.state(j).float()
                assert (t.hit(j).float() - want).norm() < 0.05 * want.norm(), (settings, j)
                rows = t.cache.path_device_indices(m.best_match_node)
                assert len(rows) == N
                assert torch.all(kv.k_buffer[0][rows] == (j % 7) + 1.0), (settings, j)
                assert torch.all(kv.v_buffer[0][rows] == -(j % 7) - 1.0), (settings, j)
                restored += 1
            t.check()
        t.cache.sanity_check()
        assert restored > 10 and tier.fp8_tokens > 0, (settings, restored)
        if settings == ADAPTIVE:
            assert t.pool.temporal.counts()[1] > 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} adacache real-tree tests passed")
