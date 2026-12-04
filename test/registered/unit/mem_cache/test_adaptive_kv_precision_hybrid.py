"""Adaptive KV precision on a hybrid cache: KV and recurrent states convert, each in
its pool, and a request never starts from a state that is not its prefix's."""

import random
import unittest
from array import array
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InitLoadBackParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN
from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import (
    StaticKVStorage,
    StaticPoolShape,
    acquire_rows,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")

_FULL, _STATE = ComponentType.FULL, ComponentType.MAMBA

CONFIG = CacheConfig(
    page_size=1,
    components=(_FULL, _STATE),
    num_layers=4,
    full_attention_layer_ids=(1, 3),
    mamba_cache_size=24,
    kv_size=160,
    max_num_reqs=8,
    max_context_len=256,
    head_dim=8,
)


def _seeded(prefix, shape) -> torch.Tensor:
    generator = torch.Generator().manual_seed(hash(tuple(prefix)) & 0xFFFFFFFF)
    return torch.randn(shape, generator=generator)


class _HybridHarness:
    """A real hybrid cache driven through real matching and admission. KV and states
    are functions of the tokens they stand for, so both are checked on every use."""

    def __init__(self, config: CacheConfig = CONFIG, device: str = "cpu"):
        allocator_class = TokenToKVPoolAllocator
        if config.page_size > 1:
            allocator_class = partial(
                PagedTokenToKVPoolAllocator, page_size=config.page_size
            )
        with (
            patch.object(fixtures, "get_device", lambda: device),
            patch.object(fixtures, "TokenToKVPoolAllocator", allocator_class),
        ):
            self.cache, self.allocator, self.table = fixtures.build_fixture(
                config, tree_core_backend="python"
            )
        self.cache.init_adaptive_precision(
            AdaptiveKVPrecisionConfig(),
            families=[TREE_TOKEN, TREE_STATE],
            forward_stream=None,
        )
        self.tier = self.cache.adaptive_precision
        self.core = self.cache.tree_core
        self.kv = self.allocator.get_kvcache().full_kv_pool
        self.active = self.table.mamba_pool.mamba_cache
        self.checkpoints = self.table.mamba_ckpt_pool
        self.lossy_states = self.checkpoints is not None
        self.slots_per_request = 1 + (
            self.table.mamba_initial_tracking_slots
            if config.enable_mamba_extra_buffer
            else 0
        )
        self.num_active_slots = self.table.mamba_allocator.available_size()
        self.page_size = config.page_size
        self.num_fp8_hits = 0
        self.num_fp8_states_seen = 0

    # ===== What a forward would compute =====

    def kv_of(self, prefix) -> torch.Tensor:
        shape = (4, *self.kv.k_buffer[0].shape[1:])
        return (_seeded(prefix, shape) * 10).to(torch.bfloat16)

    def state_of(self, prefix) -> torch.Tensor:
        temporal = self.active.temporal
        return _seeded(prefix, temporal[:, 0].shape).to(temporal.dtype)

    def _buffers(self):
        return (*self.kv.k_buffer, *self.kv.v_buffer)

    def write_kv(self, tokens, rows, start) -> None:
        for at, row in enumerate(rows.tolist()):
            value = self.kv_of(tokens[: start + at + 1])
            for buffer, part in zip(self._buffers(), value):
                buffer[row] = part.to(buffer.device)

    def check_kv(self, tokens, rows) -> None:
        for at, row in enumerate(rows.tolist()):
            want = self.kv_of(tokens[: at + 1]).float()
            got = torch.stack([b[row] for b in self._buffers()]).float().cpu()
            if not torch.all((got - want).abs() <= want.abs() / 16 + 0.05):
                raise AssertionError(f"row {row} (token {at}) lost its KV")

    def check_start_state(self, req) -> None:
        """The state staged for the request is the one at the end of its prefix."""
        source = req.kv.mamba_cow_src_index
        prefix = req.full_untruncated_fill_ids[: req.prefix_len]
        if source is None:
            assert not len(prefix), f"{len(prefix)} cached tokens without a state"
            return
        if self.checkpoints is not None:
            self.checkpoints.load_to_active(
                self.table.mamba_pool, source.view(-1), req.kv.mamba_pool_idx.view(-1)
            )
            source = req.kv.mamba_pool_idx
        got = self.active.temporal[:, source.view(-1)].squeeze(1).float().cpu()
        want = self.state_of(prefix).float()
        tolerance = 0.05 * want.norm() if self.lossy_states else 0
        assert (got - want).norm() <= tolerance, "started from another prefix's state"

    # ===== Requests =====

    def match(self, tokens):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )

    def request(self, tokens) -> Req:
        params = SamplingParams(max_new_tokens=1)
        params.normalize(None)
        req = Req(
            rid="0",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=params,
        )
        req.init_next_round_input(self.cache)
        return req

    def admit(self, req) -> AddReqResult:
        adder = PrefillAdder(
            page_size=self.page_size,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=None,
        )
        result = adder.add_one_req(req, False, None)
        if req in adder.can_run_list:
            return AddReqResult.CONTINUE
        self.drop(req)
        return result

    def drop(self, req) -> None:
        """As Scheduler._drop_unadmitted_match."""
        req.kv.mamba_cow_src_index = None
        if req.kv.holds_mamba:
            self.table.mamba_allocator.free(req.kv.mamba_pool_idx.unsqueeze(-1))
            req.kv.mamba_pool_idx = None

    def start(self, tokens) -> Req | None:
        """Match, admit and prefill ``tokens``; None if admission refuses."""
        req = self.request(tokens)
        fp8_hit = req.host_hit_length
        if self.admit(req) is not AddReqResult.CONTINUE:
            return None
        self.num_fp8_hits += bool(fp8_hit and req.host_loaded_length)
        prefix = self.cache.path_device_indices(req.last_node)
        assert len(prefix) == req.prefix_len
        self.check_kv(tokens, prefix)
        missing = self.slots_per_request - req.kv.holds_mamba
        self.cache.evict_for_alloc(KVDemand(state_slots=missing))
        acquire_rows(self.table, self.table.state, [req])
        self.check_start_state(req)
        need = len(tokens) - req.prefix_len
        self.cache.evict_for_alloc(KVDemand(full_tokens=need))
        rows = self.allocator.alloc(need)
        assert rows is not None, "admitted more than fits"
        self.write_kv(tokens, rows, req.prefix_len)
        slot = req.kv.mamba_pool_idx
        if self.cache.enable_mamba_extra_buffer:
            keep = self.table.get_mamba_ping_pong_keep_idx(req)
            slot = req.kv.mamba_ping_pong_track_buffer[keep]
            req.kv.mamba_last_track_seqlen = len(tokens)
        slot = slot.view(-1)
        self.active.temporal[:, slot] = (
            self.state_of(tokens).unsqueeze(1).to(self.active.temporal.device)
        )
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False
        row = req.kv.req_pool_idx
        self.table.write((row, slice(0, len(tokens))), torch.cat([prefix, rows]))
        req.extend_end = req.kv.kv_committed_len = len(tokens)
        req.kv.kv_allocated_len = len(tokens)
        return req

    def finish(self, req) -> None:
        finish_req(self.cache, req, req.kv.kv_committed_len)
        self.table.free(req)

    def run(self, tokens) -> Req | None:
        req = self.start(tokens)
        if req is not None:
            self.finish(req)
        return req

    # ===== Views of the cache =====

    def node_of(self, tokens):
        """The node ending at ``tokens``, without refreshing any LRU."""
        node, rest = self.core.root_node, list(tokens)
        while rest:
            node = node.children.get(
                RadixKey(array("q", rest)).child_key(self.page_size)
            )
            if node is None or list(node.key.token_ids) != rest[: len(node.key)]:
                return None
            rest = rest[len(node.key) :]
        return node

    def is_fp8(self, tokens) -> bool:
        node = self.node_of(tokens)
        return node is not None and node.evicted and node.backuped

    def has_state(self, tokens) -> bool:
        return self.node_of(tokens).component_data[_STATE].value is not None

    def cool_all(self) -> None:
        """Convert every prefix that fits the cap, whatever the load."""
        self.tier._release_duplicates()
        self.tier._cool_tokens(self.allocator.size)

    def _check_state_pages(self, case) -> None:
        pool = self.cache.adaptive_states
        pages = [p for state in pool._states.values() for p in state.pages]
        case.assertEqual(sorted(pages + pool._free_pages), list(range(pool.num_slots)))
        num_fp8 = sum(len(state.pages) == 1 for state in pool._states.values())
        case.assertEqual(pool.fp8_ratio, num_fp8 / max(1, len(pool._states)))
        self.num_fp8_states_seen += num_fp8

    def check_conservation(self, case, running=()) -> None:
        self.cache.sanity_check()
        tokens = sum(r.kv.kv_committed_len - r.kv.cache_protected_len for r in running)
        case.assertEqual(
            self.allocator.available_size()
            + self.cache.evictable_size()
            + self.cache.protected_size()
            + tokens,
            self.allocator.size,
        )
        cached = self.cache.mamba_evictable_size() + self.cache.mamba_protected_size()
        active_cached = cached
        if self.checkpoints is not None:
            case.assertEqual(
                self.checkpoints.available_size() + cached, self.checkpoints.num_slots
            )
            active_cached = 0
        if self.cache.adaptive_states is not None:
            self._check_state_pages(case)
        case.assertEqual(
            self.table.mamba_allocator.available_size()
            + active_cached
            + len(running) * self.slots_per_request,
            self.num_active_slots,
        )


class TestAdaptiveKVPrecisionHybrid(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _conversations(self, harness, count, length=8):
        prompts = [[100 * i + 1] * length for i in range(count)]
        for prompt in prompts:
            harness.run(prompt)
        return prompts

    def test_kv_converts_and_the_state_stays_bit_exact(self):
        harness = _HybridHarness()
        prompts = self._conversations(harness, 6)
        harness.cool_all()
        cold = prompts[0]
        self.assertTrue(harness.is_fp8(cold))
        self.assertTrue(harness.has_state(cold))
        harness.check_conservation(self)
        # run() compares the state it starts from with zero tolerance.
        req = harness.run(cold + [5] * 4)
        self.assertEqual((req.prefix_len, harness.num_fp8_hits), (8, 1))
        harness.check_conservation(self)

    def test_random_conversations_keep_every_byte_and_state(self):
        for seed, store in enumerate(("slots", "slots", "int8", "int8", "fp8", "fp8")):
            config = replace(
                CONFIG,
                enable_int8_mamba_checkpoint=store == "int8",
                enable_adaptive_kv_precision=store == "fp8",
                mamba_cache_size=24 if store == "slots" else 16,
            )
            with self.subTest(store=store, seed=seed):
                harness = _HybridHarness(config)
                self._random_conversations(harness, random.Random(seed))
                self.assertGreater(harness.num_fp8_hits, 5)
                if store == "fp8":
                    self.assertGreater(harness.num_fp8_states_seen, 100)

    def _random_conversations(self, harness, rng):
        page = harness.page_size
        running, live = [], [[i + 1] * 2 * page for i in range(6)]
        for turn in range(200):
            at = rng.randrange(len(live))
            tokens = live[at] + [1000 + turn] * page * rng.randrange(
                1, 3 if page > 1 else 9
            )
            if len(tokens) > 48:
                live[at] = tokens = [turn + 2000] * 2 * page
            req = harness.start(tokens)
            if req is not None:
                live[at] = tokens
                running.append(req)
            while len(running) > 2 or (running and rng.random() < 0.7):
                harness.finish(running.pop(rng.randrange(len(running))))
            if rng.random() < 0.5:
                harness.tier.step()
            harness.check_conservation(self, running)
        for req in running:
            harness.finish(req)
        harness.cache.evict(EvictParams(num_tokens=harness.allocator.size))
        harness.cache.evict(EvictParams(mamba_num=harness.num_active_slots))
        self.assertEqual(harness.allocator.available_size(), harness.allocator.size)
        self.assertEqual(harness.cache.mamba_evictable_size(), 0)
        harness.check_conservation(self)

    def test_declined_restore_starts_from_the_state_of_the_bf16_part(self):
        """The deeper state is on the device all along; using it with KV that was
        not restored silently corrupts the output."""
        harness = _HybridHarness()
        base = [7] * 8
        harness.run(base)
        harness.run(base + [8] * 8)
        self._conversations(harness, 3)
        # Only the second turn converts; the first is the parent of nothing colder.
        harness.run(base + [9] * 4)
        harness.node_of(base + [8] * 8).last_access_time = 0
        harness.tier._cool_tokens(8)
        self.assertTrue(harness.is_fp8(base + [8] * 8))
        self.assertFalse(harness.is_fp8(base))
        with patch.object(harness.tier, "restore", return_value=False):
            req = harness.start(base + [8] * 8 + [3] * 4)
        self.assertEqual((req.prefix_len, req.host_loaded_length), (8, 0))
        harness.finish(req)
        harness.check_conservation(self)

    def test_state_lost_after_the_match_declines_the_restore(self):
        harness = _HybridHarness()
        cold = self._conversations(harness, 4)[0]
        harness.cool_all()
        req = harness.request(cold + [5] * 4)
        node = req.best_match_node
        self.assertEqual(req.host_hit_length, 8)
        state = harness.core.node_by_id(node).component_data[_STATE]
        taken, state.value = state.value, None
        loaded = harness.cache.init_load_back(
            InitLoadBackParams(best_match_node=node, host_hit_length=8, req=req)
        )
        state.value = taken
        self.assertEqual(loaded[0], 0)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertTrue(harness.is_fp8(cold))

    def test_state_pressure_drops_fp8_kv_nothing_can_resume_from(self):
        harness = _HybridHarness()
        cold = self._conversations(harness, 4)[0]
        harness.cool_all()
        fp8 = harness.tier.fp8_tokens
        result = harness.cache.evict(EvictParams(mamba_num=1))
        self.assertEqual(result.mamba_num_evicted, 1)
        self.assertEqual(harness.tier.fp8_tokens, fp8 - 8)
        self.assertEqual(harness.match(cold).full_kv_hit_length, 0)
        harness.check_conservation(self)

    def test_state_pressure_leaves_kv_that_later_turns_still_need(self):
        """The state of an earlier turn goes; its KV is part of the later prefix,
        whether that earlier turn is FP8 or BF16 over an FP8 child."""
        for cool in ("both", "child"):
            with self.subTest(cool):
                harness = _HybridHarness()
                first, second = [7] * 8, [7] * 8 + [8] * 8
                harness.run(first)
                harness.run(second)
                self._conversations(harness, 4)
                harness.tier._cool_tokens(16 if cool == "both" else 8)
                self.assertTrue(harness.is_fp8(second))
                self.assertEqual(harness.is_fp8(first), cool == "both")
                harness.core.lru_lists[_STATE].reset_node_mru(harness.node_of(second))
                evicted = harness.cache.evict(EvictParams(mamba_num=1))
                self.assertEqual(evicted.mamba_num_evicted, 1)
                self.assertFalse(harness.has_state(first))
                req = harness.run(second + [3] * 4)
                self.assertEqual(req.prefix_len, 16)
                harness.check_conservation(self)

    def test_dropping_a_child_keeps_the_state_of_its_fp8_parent(self):
        harness = _HybridHarness()
        first, second = [7] * 8, [7] * 8 + [8] * 8
        harness.run(first)
        harness.run(second)
        self._conversations(harness, 6)
        harness.tier._cool_tokens(16)
        self.assertTrue(harness.tier._drop_fp8_leaf())
        self.assertIsNone(harness.node_of(second))
        req = harness.run(first + [3] * 4)
        self.assertEqual((req.prefix_len, harness.num_fp8_hits), (8, 1))
        harness.check_conservation(self)

    def test_state_in_use_outlives_kv_and_state_pressure(self):
        harness = _HybridHarness()
        base = [7] * 8
        harness.run(base)
        running = harness.start(base + [8] * 8)
        for i in range(40):
            harness.run([300 + i] * 10)
            harness.tier.step()
        self.assertFalse(harness.is_fp8(base))
        self.assertTrue(harness.has_state(base))
        harness.finish(running)
        harness.check_conservation(self)

    def _observed_stats(self, harness):
        return SchedulerPoolStatsObserver(
            tree_cache=harness.cache,
            storage=StaticKVStorage(
                harness.table,
                harness.allocator,
                shape=StaticPoolShape(
                    has_window=False,
                    has_state=True,
                    token_capacity=harness.allocator.size,
                ),
            ),
            token_to_kv_pool_allocator=harness.allocator,
            session_controller=None,
            hisparse_coordinator=None,
            enable_hisparse=False,
        ).get_pool_stats()

    def test_both_halves_of_the_model_convert_and_are_reported(self):
        harness = _HybridHarness(
            replace(CONFIG, enable_adaptive_kv_precision=True, mamba_cache_size=16)
        )
        for i in range(40):
            harness.run([100 * i + 1] * 8)
            harness.tier.step()
        stats = self._observed_stats(harness)
        self.assertGreater(stats.adaptive_fp8_kv_ratio, 0.2)
        self.assertEqual(stats.adaptive_fp8_state_ratio, harness.checkpoints.fp8_ratio)
        self.assertGreater(stats.adaptive_fp8_state_ratio, 0.2)
        for parts in (
            stats.get_prefill_usage_msg_parts(),
            stats.get_decode_usage_msg_parts(),
        ):
            ratio = stats.adaptive_fp8_state_ratio
            self.assertIn(f"adaptive fp8 state: {ratio:.1%}", parts)
        harness.cache.reset()
        harness.table.state.clear()
        self.assertEqual(self._observed_stats(harness).adaptive_fp8_state_ratio, 0.0)

    def test_states_in_slots_report_no_state_ratio(self):
        stats = self._observed_stats(_HybridHarness())
        self.assertIsNone(stats.adaptive_fp8_state_ratio)

    def test_state_cost_eviction_takes_the_same_paths(self):
        harness = _HybridHarness(replace(CONFIG, eviction_policy="state_cost"))
        self._random_conversations(harness, random.Random(4))
        self.assertGreater(harness.num_fp8_hits, 5)

    def test_pages_and_tracked_checkpoints(self):
        """Multi-token pages, with states taken from the ping-pong buffer."""
        config = replace(
            CONFIG,
            page_size=4,
            kv_size=192,
            mamba_cache_size=32,
            enable_mamba_extra_buffer=True,
            enable_adaptive_kv_precision=True,
        )
        for seed, lazy in ((5, False), (6, True)):
            harness = _HybridHarness(
                replace(config, enable_mamba_extra_buffer_lazy=lazy)
            )
            self._random_conversations(harness, random.Random(seed))
            self.assertGreater(harness.num_fp8_hits, 5)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestAdaptiveKVPrecisionHybridCuda(CustomTestCase):
    setUp = TestAdaptiveKVPrecisionHybrid.setUp
    _random = TestAdaptiveKVPrecisionHybrid._random_conversations

    def test_random_conversations_keep_every_byte_and_state(self):
        harness = _HybridHarness(device="cuda")
        self._random(harness, random.Random(0))
        self.assertGreater(harness.num_fp8_hits, 5)
        harness = _HybridHarness(
            replace(CONFIG, enable_adaptive_kv_precision=True), device="cuda"
        )
        self._random(harness, random.Random(1))
        self.assertGreater(harness.num_fp8_states_seen, 100)


if __name__ == "__main__":
    unittest.main()
