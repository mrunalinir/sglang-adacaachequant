"""Adaptive KV precision on the real prefix tree, allocator and BF16 pool."""

import argparse
import random
import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import kv_cache_hook
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.plan import (
    TREE_STATE,
    TREE_TOKEN,
    TREE_WINDOW,
    TreeSlot,
)
from sglang.srt.mem_cache.kv_precision import codec, tier
from sglang.srt.mem_cache.kv_precision.build import check_pool
from sglang.srt.mem_cache.kv_precision.codec import (
    Fp8PageCodec,
    dequantize_pages,
    page_exponents,
    quantize_pages,
)
from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.registry import create_unified_radix_cache
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, StaticPoolShape
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

HEADS, DIM, LAYERS = 2, 4, 2


class _Harness:
    """Drives the cache as the scheduler does and checks every cached byte."""

    def __init__(
        self, *, pages: int, page_size: int, device: str = "cpu", salt: int = 0
    ):
        self.page_size = page_size
        self.salt = salt
        # As in serving, forwards (write, check) and conversions share this stream.
        self.stream = torch.cuda.Stream() if device == "cuda" else None
        size = pages * page_size
        self.pool = MHATokenToKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=HEADS,
            head_dim=DIM,
            layer_num=LAYERS,
            device=device,
            enable_memory_saver=False,
        )
        if page_size == 1:
            self.allocator = TokenToKVPoolAllocator(
                size=size,
                dtype=torch.bfloat16,
                device=device,
                kvcache=self.pool,
                need_sort=False,
            )
        else:
            self.allocator = PagedTokenToKVPoolAllocator(
                size=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device=device,
                kvcache=self.pool,
                need_sort=False,
            )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=4,
                    row_width=64,
                    device=device,
                    enable_memory_saver=False,
                ),
                token_to_kv_pool_allocator=self.allocator,
                page_size=page_size,
                tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
                adaptive_kv_precision=AdaptiveKVPrecisionConfig(),
            )
        )
        self.cache.init_adaptive_precision(
            AdaptiveKVPrecisionConfig(),
            families=[TREE_TOKEN],
            forward_stream=self.stream,
        )
        self.num_compress_calls = 0
        self.tier = self.cache.adaptive_precision
        self._compress = self.tier._codec.compress
        self.tier._codec.compress = self._checked_compress

    def _checked_compress(self, *, src_pages, half_pages, fp8_pages) -> None:
        """CPU index_copy_ resolves duplicates in order and one chunk gathers every
        source first; CUDA and larger conversions do neither."""
        self.num_compress_calls += 1
        half = half_pages.tolist()
        assert len(set(half)) == len(half), "two FP8 pages share a half page"
        position = {page: at for at, page in enumerate(src_pages.tolist())}
        for at, page in enumerate(half):
            assert position.get(page // 2, -1) <= at, "overwrites an unread source"
        self._compress(src_pages=src_pages, half_pages=half_pages, fp8_pages=fp8_pages)

    @staticmethod
    def key(tokens) -> RadixKey:
        return RadixKey(array("q", tokens))

    def forward_scope(self):
        if self.stream is None:
            return nullcontext()
        self.stream.wait_stream(torch.cuda.current_stream())
        return torch.cuda.stream(self.stream)

    def content(self, prefix) -> torch.Tensor:
        """KV of a token as a function of its prefix: [tensor, HEADS, DIM]."""
        seed = hash((self.salt, *prefix)) & 0xFFFFFFFF
        generator = torch.Generator().manual_seed(seed)
        values = torch.randn(LAYERS * 2, HEADS, DIM, generator=generator)
        return (values * 10).to(torch.bfloat16)

    def write(self, tokens, rows, start: int) -> None:
        if not len(rows):
            return
        prefixes = [tokens[: start + at + 1] for at in range(len(rows))]
        # [tensor, row, HEADS, DIM]
        values = torch.stack([self.content(prefix) for prefix in prefixes], dim=1)
        values = values.to(rows.device)
        with self.forward_scope():
            buffers = (*self.pool.k_buffer, *self.pool.v_buffer)
            for buffer, part in zip(buffers, values):
                buffer[rows] = part

    def check(self, tokens, rows) -> None:
        with self.forward_scope():
            buffers = (*self.pool.k_buffer, *self.pool.v_buffer)
            held = torch.stack([buffer[rows] for buffer in buffers]).float().cpu()
        for at, row in enumerate(rows.tolist()):
            want = self.content(tokens[: at + 1]).float()
            got = held[:, at]
            # FP8 E4M3 rounds normals by 1/16; the rest are near the page's floor.
            tolerance = want.abs() / 16 + 0.05
            if not torch.all((got - want).abs() <= tolerance):
                raise AssertionError(f"row {row} (token {at}) lost its KV")

    def match(self, tokens):
        return self.cache.match_prefix(MatchPrefixParams(key=self.key(tokens)))

    def run_request(self, tokens, *, finish=True):
        """Match, restore, prefill the rest, insert; returns the held lock."""
        cache = self.cache
        result = self.match(tokens)
        node = result.last_device_node
        if result.host_hit_length:
            host_lock = cache.inc_host_lock_ref(result.best_match_node)
            pin = cache.inc_lock_ref(node)
            if cache.load_back(result.best_match_node):
                new_node = result.best_match_node
            else:
                new_node = node
            cache.dec_lock_ref(node, pin.to_dec_params())
            cache.dec_host_lock_ref(result.best_match_node, host_lock.to_dec_params())
            node = new_node
        lock = cache.inc_lock_ref(node)
        prefix = cache.path_device_indices(node)
        self.check(tokens, prefix)
        need = len(tokens) - len(prefix)
        short = need - self.allocator.available_size()
        if short > 0:
            cache.evict(EvictParams(num_tokens=short))
        rows = self.allocator.alloc(need) if need else prefix[:0]
        if rows is None:
            cache.dec_lock_ref(node, lock.to_dec_params())
            return None
        self.write(tokens, rows, len(prefix))
        cache.insert(
            InsertParams(
                key=self.key(tokens),
                value=torch.cat([prefix, rows]),
                prev_prefix_len=len(prefix),
            )
        )
        cache.dec_lock_ref(node, lock.to_dec_params())
        held = self.match(tokens).last_device_node
        receipt = cache.inc_lock_ref(held)
        if finish:
            cache.dec_lock_ref(held, receipt.to_dec_params())
            return None
        return held, receipt

    def observed_stats(self):
        return SchedulerPoolStatsObserver(
            tree_cache=self.cache,
            storage=StaticKVStorage(
                self.cache.req_to_token_pool,
                self.allocator,
                shape=StaticPoolShape(
                    has_window=False,
                    has_state=False,
                    token_capacity=self.allocator.size,
                ),
            ),
            token_to_kv_pool_allocator=self.allocator,
            session_controller=None,
            hisparse_coordinator=None,
            enable_hisparse=False,
        ).get_pool_stats()

    def check_conservation(self, case: unittest.TestCase) -> None:
        self.cache.sanity_check()
        case.assertEqual(
            self.allocator.available_size()
            + self.cache.evictable_size()
            + self.cache.protected_size(),
            self.allocator.size,
        )


def _random_workload(case, harness, rng) -> None:
    page_size = harness.page_size
    held = []
    for _ in range(150):
        family = rng.randrange(1, 5)
        tokens = []
        for _ in range(rng.randrange(1, 6)):
            tokens += [family * 100 + rng.randrange(3)] * (
                page_size * rng.randrange(1, 5)
            )
        receipt = harness.run_request(tokens, finish=rng.random() < 0.8)
        if receipt is not None:
            held.append(receipt)
        if len(held) > 3 or (held and rng.random() < 0.3):
            node, lock = held.pop(rng.randrange(len(held)))
            harness.cache.dec_lock_ref(node, lock.to_dec_params())
        if rng.random() < 0.5:
            harness.tier.step()
        harness.check_conservation(case)
    for node, lock in held:
        harness.cache.dec_lock_ref(node, lock.to_dec_params())
    harness.cache.evict(EvictParams(num_tokens=harness.allocator.size))
    case.assertEqual(harness.allocator.available_size(), harness.allocator.size)


class TestAdaptiveKVPrecision(CustomTestCase):
    def _fill(self, harness, num_prompts, pages_each=4):
        length = harness.page_size * pages_each
        prompts = [[i + 1] * length for i in range(num_prompts)]
        for prompt in prompts:
            harness.run_request(prompt)
            harness.tier.step()
        return prompts

    def test_stages_follow_usage_and_evict_only_past_the_last(self):
        harness = _Harness(pages=64, page_size=4)
        fractions = {}
        seen = []
        for i in range(60):
            prompt = [i + 1] * 16
            harness.run_request(prompt)
            harness.tier.step()
            seen.append(prompt)
            usage = 1 - harness.allocator.available_size() / harness.allocator.size
            fractions[usage] = harness.tier.fp8_fraction
            harness.check_conservation(self)
            self.assertLessEqual(harness.tier.fp8_fraction, 0.75)
            if usage < 0.7 and i < 11:
                self.assertEqual(harness.tier.fp8_fraction, 0)
            cached = sum(
                len(p) == r.device_prefix_len + r.host_hit_length
                for p, r in ((p, harness.match(p)) for p in seen)
            )
            if cached < len(seen):
                # Something was evicted: BF16 alone would have dropped it at 16.
                self.assertGreater(len(seen), 16)
                self.assertGreater(harness.tier.fp8_fraction, 0.5)
                break
        else:
            self.fail("the pool never filled")
        self.assertGreater(max(fractions.values()), 0.6)

    def test_least_recently_used_nodes_cool_first(self):
        harness = _Harness(pages=64, page_size=4)
        prompts = self._fill(harness, 8)
        harness.run_request(prompts[0])
        self._fill_more(harness, 100, 5)
        self.assertEqual(harness.match(prompts[1]).host_hit_length, 16)
        self.assertEqual(harness.match(prompts[0]).host_hit_length, 0)

    def _fill_more(self, harness, base, count):
        for i in range(count):
            harness.run_request([base + i] * 16)
            harness.tier.step()

    def test_locked_nodes_stay_bf16(self):
        harness = _Harness(pages=32, page_size=4)
        held = harness.run_request([7] * 32, finish=False)
        self._fill(harness, 30)
        result = harness.match([7] * 32)
        self.assertEqual((result.device_prefix_len, result.host_hit_length), (32, 0))
        harness.check_conservation(self)
        harness.cache.dec_lock_ref(held[0], held[1].to_dec_params())

    def test_everything_unlocked_can_be_reclaimed(self):
        """Admission credits carriers as evictable: eviction must deliver them."""
        for page_size in (1, 4):
            harness = _Harness(pages=61, page_size=page_size)
            self._fill(harness, 40, pages_each=3)
            self.assertGreater(harness.tier.fp8_tokens, 0)
            harness.cache.evict(EvictParams(num_tokens=harness.allocator.size))
            self.assertEqual(harness.allocator.available_size(), harness.allocator.size)
            self.assertEqual(harness.tier.carrier_tokens, 0)
            harness.check_conservation(self)

    def test_recomputed_prefix_releases_its_fp8_copy(self):
        """A failed restore recomputes the prefix; keeping both copies would leak
        the carriers until the node is evicted."""
        harness = _Harness(pages=64, page_size=4)
        prompts = self._fill(harness, 13)
        cold = prompts[0]
        self.assertEqual(harness.match(cold).host_hit_length, 16)
        before = harness.tier.fp8_tokens
        rows = harness.allocator.alloc(16)
        harness.write(cold, rows, 0)
        harness.cache.insert(InsertParams(key=harness.key(cold), value=rows))
        self.assertEqual(harness.match(cold).device_prefix_len, 16)
        harness.tier._release_duplicates()
        self.assertEqual(harness.tier.fp8_tokens, before - 16)
        harness.check_conservation(self)

    def test_failed_restore_keeps_the_fp8_prefix(self):
        """With every other page locked a restore has nowhere to go: it must back
        out without leaking a lock, and succeed once there is room."""
        harness = _Harness(pages=64, page_size=4)
        cold = self._fill(harness, 13)[0]
        self.assertEqual(harness.match(cold).host_hit_length, 16)
        node = harness.match(cold).best_match_node
        pin = harness.cache.inc_host_lock_ref(node)
        harness.cache.evict(EvictParams(num_tokens=harness.allocator.size))
        hog = harness.allocator.alloc(harness.allocator.available_size())

        self.assertFalse(harness.cache.load_back(node))
        harness.cache.dec_host_lock_ref(node, pin.to_dec_params())
        self.assertEqual(harness.match(cold).host_hit_length, 16)
        self.assertEqual(harness.cache.protected_size(), 0)

        harness.allocator.free(hog)
        harness.run_request(cold)
        harness.tier.step()
        self.assertEqual(harness.match(cold).device_prefix_len, 16)
        harness.check_conservation(self)

    def test_metric_counts_only_converted_tokens_of_all_held_kv(self):
        """Running requests' KV is in the denominator, and a restored prefix leaves
        the numerator."""
        harness = _Harness(pages=64, page_size=4)
        self.assertEqual(harness.observed_stats().adaptive_fp8_kv_ratio, 0.0)
        held = harness.run_request([99] * 32, finish=False)
        prompts = self._fill(harness, 11)
        fp8 = sum(harness.match(prompt).host_hit_length for prompt in prompts)
        self.assertGreater(fp8, 0)
        total = 32 + 16 * len(prompts)
        ratio = harness.observed_stats().adaptive_fp8_kv_ratio
        self.assertAlmostEqual(ratio, fp8 / total)
        stats = harness.observed_stats()
        for parts in (
            stats.get_prefill_usage_msg_parts(),
            stats.get_decode_usage_msg_parts(),
        ):
            self.assertIn(f"adaptive fp8 kv: {fp8 / total:.1%}", parts)
            self.assertFalse([p for p in parts if "fp8 state" in p])

        cold = next(p for p in prompts if harness.match(p).host_hit_length)
        harness.run_request(cold)
        ratio = harness.observed_stats().adaptive_fp8_kv_ratio
        self.assertAlmostEqual(ratio, (fp8 - 16) / total)
        harness.cache.dec_lock_ref(held[0], held[1].to_dec_params())

        harness.cache.adaptive_precision = None
        self.assertIsNone(harness.observed_stats().adaptive_fp8_kv_ratio)

    def test_reset_forgets_fp8_pages(self):
        harness = _Harness(pages=64, page_size=4)
        self._fill(harness, 20)
        harness.cache.reset()
        harness.allocator.clear()
        self.assertEqual(harness.tier.carrier_tokens, 0)
        self._fill(harness, 20)
        harness.check_conservation(self)

    def test_random_workload_keeps_every_byte(self):
        """Shared prefixes, splits, locks and restores under constant pressure. A
        repack that overwrites a page still to be read shows as lost KV."""
        # One page per conversion chunk: in-place order then matters on CPU too.
        self.enterContext(patch.object(codec, "_CHUNK_BYTES", 1))
        for page_size, seed in ((1, 0), (1, 1), (4, 2), (4, 3), (4, 4), (2, 5)):
            harness = _Harness(pages=48, page_size=page_size)
            _random_workload(self, harness, random.Random(seed))

    def test_ranks_decide_alike_whatever_the_kv_holds(self):
        """TP ranks hold different KV and run no collective here: which pages are
        converted, moved and freed must follow from counts alone."""
        ranks = [_Harness(pages=48, page_size=4, salt=salt) for salt in (0, 1)]
        rng = random.Random(0)
        for _ in range(80):
            tokens = [rng.randrange(6)] * 16 + [rng.randrange(40)] * 16
            for rank in ranks:
                rank.run_request(tokens)
                rank.tier.step()
            states = [
                (
                    sorted(rank.allocator.get_all_free_pages().tolist()),
                    rank.tier._slot_pages.tolist(),
                    sorted(rank.tier._slots._used),
                )
                for rank in ranks
            ]
            self.assertEqual(states[0], states[1])
        self.assertGreater(ranks[0].tier.fp8_tokens, 0)

    def test_hit_on_part_of_an_fp8_node_restores_only_that_part(self):
        harness = _Harness(pages=64, page_size=4)
        cold = self._fill(harness, 13)[0]
        fp8 = harness.tier.fp8_tokens
        harness.run_request(cold[:8] + [77] * 8)
        harness.tier._release_duplicates()
        self.assertEqual(harness.tier.fp8_tokens, fp8 - 8)
        result = harness.match(cold)
        self.assertEqual((result.device_prefix_len, result.host_hit_length), (8, 8))
        harness.run_request(cold)
        harness.check_conservation(self)

    def test_restore_over_the_quota_changes_nothing(self):
        """Admission passes what the batch may still take; exceeding it would
        overcommit the pool."""
        harness = _Harness(pages=64, page_size=4)
        cold = self._fill(harness, 13)[0]
        node = harness.match(cold).best_match_node
        before = (harness.allocator.available_size(), harness.tier.fp8_tokens)
        self.assertFalse(harness.cache.load_back(node, mem_quota=15))
        self.assertEqual(
            (harness.allocator.available_size(), harness.tier.fp8_tokens), before
        )
        self.assertEqual(harness.cache.protected_size(), 0)
        self.assertTrue(harness.cache.load_back(node, mem_quota=64))
        self.assertEqual(harness.match(cold).device_prefix_len, 16)

    def test_fp8_prefixes_are_dropped_least_recently_used_first(self):
        harness = _Harness(pages=64, page_size=4)
        prompts = self._fill(harness, 16)
        harness.run_request(prompts[0])
        harness.tier._release_duplicates()
        num_prompts = len(prompts)
        # A match refreshes its prompt, so the drop must be seen from the totals.
        while harness.tier._unlocked_tokens() == 16 * num_prompts:
            harness.run_request([200 + num_prompts] * 16)
            harness.tier.step()
            num_prompts += 1
        self.assertFalse(self._is_cached(harness, prompts[1]))
        self.assertTrue(self._is_cached(harness, prompts[0]))

    @staticmethod
    def _is_cached(harness, prompt) -> bool:
        result = harness.match(prompt)
        return result.device_prefix_len + result.host_hit_length == len(prompt)

    def test_one_step_converts_a_bounded_amount_and_steps_converge(self):
        """A burst that jumps a stage must not stall the scheduler in one step."""
        self.enterContext(patch.object(tier, "_MAX_PASS_TOKENS", 32))
        harness = _Harness(pages=256, page_size=4)
        for i in range(60):
            harness.run_request([i + 1] * 16)
        harness.tier.step()
        self.assertEqual(harness.tier.fp8_tokens, 32)
        usage = 1 - harness.allocator.available_size() / harness.allocator.size
        self.assertGreater(usage, 0.9)
        for _ in range(60):
            harness.tier.step()
        # Cooling frees pages, so load settles below the stage that started it.
        usage = 1 - harness.allocator.available_size() / harness.allocator.size
        target = AdaptiveKVPrecisionConfig().target_fraction(usage)
        self.assertGreaterEqual(harness.tier.fp8_fraction, target - 1 / 16)

    def test_small_deficits_wait_for_a_worthwhile_pass(self):
        """Steady insertion at a stage would otherwise launch a conversion every
        scheduler step."""
        harness = _Harness(pages=512, page_size=1)
        for i in range(37):
            harness.run_request([i + 1] * 10)
        harness.tier.step()
        calls = harness.num_compress_calls
        self.assertEqual(calls, 1)
        self.assertEqual(harness.tier.fp8_tokens, 100)
        # 410 cached tokens put the target 2 over the FP8 tokens held, below the
        # 1/64 pool (8 token) threshold.
        for i in range(4):
            harness.run_request([900 + i] * 10)
        usage = 1 - harness.allocator.available_size() / harness.allocator.size
        self.assertGreaterEqual(usage, 0.7)
        harness.tier.step()
        self.assertEqual(harness.num_compress_calls, calls)

    def test_pass_that_found_nothing_is_not_repeated_until_the_cache_changes(self):
        """A lone node larger than the cap never fits; walking the tree for it on
        every step is pure overhead, but a later node must still be cooled."""
        harness = _Harness(pages=64, page_size=4)
        harness.run_request([1] * 200)
        with patch.object(
            harness.tier, "_cool_tokens", wraps=harness.tier._cool_tokens
        ) as walk:
            for _ in range(5):
                harness.tier.step()
            self.assertEqual(walk.call_count, 1)
            harness.run_request([2] * 8)
            harness.match([1] * 200)
            harness.tier.step()
            self.assertEqual(walk.call_count, 2)
        self.assertEqual(harness.tier.fp8_tokens, 8)

    def test_admission_restores_an_fp8_hit(self):
        harness = _Harness(pages=64, page_size=4)
        cold = self._fill(harness, 13)[0]
        req = self._req(cold + [99] * 4)
        req.init_next_round_input(harness.cache)
        self.assertEqual((req.prefix_len, req.host_hit_length), (0, 16))

        adder = self._adder(harness)
        self.assertEqual(adder.add_one_req(req, False, None), AddReqResult.CONTINUE)

        self.assertEqual((req.prefix_len, req.host_loaded_length), (16, 16))
        rows = harness.cache.path_device_indices(req.last_node)
        harness.check(cold, rows[:16])
        harness.check_conservation(self)

    def test_refused_request_leaves_its_fp8_hit_alone(self):
        harness = _Harness(pages=64, page_size=4)
        cold = self._fill(harness, 13)[0]
        req = self._req(cold + list(range(1000, 1230)), max_new_tokens=200)
        req.init_next_round_input(harness.cache)
        before = (harness.allocator.available_size(), harness.tier.fp8_tokens)

        adder = self._adder(harness)
        self.assertEqual(adder.add_one_req(req, False, None), AddReqResult.NO_TOKEN)

        after = (harness.allocator.available_size(), harness.tier.fp8_tokens)
        self.assertEqual(after, before)
        self.assertEqual(harness.cache.protected_size(), 0)

    def _adder(self, harness) -> PrefillAdder:
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        return PrefillAdder(
            page_size=harness.page_size,
            tree_cache=harness.cache,
            token_to_kv_pool_allocator=harness.allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=None,
        )

    @staticmethod
    def _req(tokens, max_new_tokens=4) -> Req:
        params = SamplingParams(max_new_tokens=max_new_tokens)
        params.normalize(None)
        return Req(
            rid="0",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=params,
        )


class TestAdaptiveKVPrecisionWiring(CustomTestCase):
    """Each piece that, left unwired, would silently keep the cache in BF16 or
    silently run on a setup the packing corrupts."""

    def _publish(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    def test_cache_build_attaches_the_tier(self):
        self._publish(enable_adaptive_kv_precision=True, page_size=4)
        harness = _Harness(pages=16, page_size=4)
        for config in (AdaptiveKVPrecisionConfig(), None):
            params = CacheInitParams(
                disable=False,
                req_to_token_pool=harness.cache.req_to_token_pool,
                token_to_kv_pool_allocator=harness.allocator,
                page_size=4,
                adaptive_kv_precision=config,
            )
            cache = create_unified_radix_cache(
                SimpleNamespace(
                    server_args=None,
                    params=params,
                    is_hybrid_swa=False,
                    is_hybrid_ssm=False,
                    enable_hierarchical_cache=False,
                    model_config=SimpleNamespace(compress_ratios=None),
                    tp_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(forward_stream=None)
                    ),
                )
            )
            self.assertEqual(cache.adaptive_precision is not None, config is not None)

    def test_scheduler_steps_the_tier_only_when_enabled(self):
        for enabled in (True, False):
            self._publish(enable_adaptive_kv_precision=enabled)
            steps = []
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.enable_hierarchical_cache = False
            scheduler.enable_unified_cache_external_linker = False
            scheduler.enable_lmcache = False
            scheduler.enable_hicache_storage = False
            scheduler.tree_cache = SimpleNamespace(
                check_hicache_events=lambda: steps.append(1)
            )
            scheduler._process_hicache_events()
            self.assertEqual(len(steps), int(enabled))

    def test_pools_the_codec_cannot_repack_are_rejected(self):
        class PoolSubclass(MHATokenToKVPool):
            pass

        class AllocatorSubclass(PagedTokenToKVPoolAllocator):
            pass

        def swap_pool_class(harness):
            harness.pool.__class__ = PoolSubclass

        def swap_to_quantized(harness):
            quantized = property(lambda pool: True)
            self.enterContext(
                patch.object(MHATokenToKVPool, "is_quantized_kv_cache", quantized)
            )

        def swap_allocator_class(harness):
            harness.allocator.__class__ = AllocatorSubclass

        def set_pool(name, value):
            return lambda harness: setattr(harness.pool, name, value)

        cases = (
            ("window", [TREE_TOKEN, TREE_WINDOW], lambda h: None, "full-attention"),
            (
                "window and state",
                [TREE_TOKEN, TREE_WINDOW, TREE_STATE],
                lambda h: None,
                "full-attention",
            ),
            ("pool subclass", [TREE_TOKEN], swap_pool_class, "PoolSubclass"),
            ("allocator", [TREE_TOKEN], swap_allocator_class, "AllocatorSubclass"),
            ("layout", [TREE_TOKEN], set_pool("kv_cache_layout", "hnd"), "hnd"),
            ("fp16", [TREE_TOKEN], set_pool("dtype", torch.float16), "BF16"),
            # A pool the user runs in FP8 keeps its bytes as uint8.
            ("fp8", [TREE_TOKEN], set_pool("store_dtype", torch.uint8), "BF16"),
            # Last: the patched class property lasts until the test ends.
            ("quant", [TREE_TOKEN], swap_to_quantized, "unquant"),
        )
        for name, families, change, message in cases:
            with self.subTest(name):
                harness = _Harness(pages=8, page_size=4)
                check_pool(allocator=harness.allocator, families=[TREE_TOKEN])
                change(harness)
                with self.assertRaisesRegex(ValueError, message):
                    check_pool(allocator=harness.allocator, families=families)

    def test_tree_core_without_duplicate_release_is_rejected(self):
        """Such a core would keep the FP8 copy of every restored prefix."""
        harness = _Harness(pages=8, page_size=4)
        harness.cache.tree_core.supports_adaptive_precision = False
        with self.assertRaisesRegex(ValueError, "UnifiedTreeCore"):
            harness.cache.init_adaptive_precision(
                AdaptiveKVPrecisionConfig(), families=[TREE_TOKEN], forward_stream=None
            )

    def test_startup_rejects_what_else_reads_or_moves_cached_pages(self):
        conflicts = (
            dict(disable_radix_cache=True),
            dict(radix_cache_backend="custom"),
            dict(enable_hierarchical_cache=True),
            dict(enable_lmcache=True),
            dict(enable_flexkv=True),
            dict(enable_unified_cache_external_linker=True),
            dict(enable_unified_memory=True),
            dict(enable_hisparse=True),
            dict(enable_session_radix_cache=True),
            dict(enable_streaming_session=True),
            dict(enable_prefill_weight_versions=True),
            dict(speculative_algorithm="EAGLE"),
            dict(dllm_algorithm="x"),
            dict(disaggregation_mode="prefill"),
            dict(disaggregation_mode="decode"),
            dict(pp_size=2),
            dict(dcp_size=2),
            dict(attn_cp_size=2),
            dict(kv_events_config="{}"),
            dict(kv_canary="log"),
            dict(adaptive_kv_precision_stages=[[0.8, 0.5], [0.7, 0.6]]),
        )
        with patch.object(
            type(kv_cache_hook.current_platform), "is_cuda", lambda self: True
        ):
            self._validate()
            for fields in conflicts:
                with self.subTest(**fields), self.assertRaises(ValueError):
                    self._validate(**fields)
            # Stages alone would be silently ignored.
            with self.assertRaises(ValueError):
                self._validate(
                    enable_adaptive_kv_precision=False,
                    adaptive_kv_precision_stages=[[0.6, 0.25]],
                )
        with patch.object(
            type(kv_cache_hook.current_platform), "is_cuda", lambda self: False
        ):
            with self.assertRaisesRegex(ValueError, "NVIDIA"):
                self._validate()

    @staticmethod
    def _validate(**fields):
        fields = {"enable_adaptive_kv_precision": True, **fields}
        kv_cache_hook._validate_adaptive_kv_precision(
            ServerArgs(model_path="dummy", **fields)
        )

    def test_stages_flag_parses_json_pairs(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            ["--model-path", "x", "--adaptive-kv-precision-stages", "[[0.5, 0.25]]"]
        )
        config = AdaptiveKVPrecisionConfig.from_pairs(args.adaptive_kv_precision_stages)
        self.assertEqual(config.target_fraction(0.5), 0.25)


@unittest.skipUnless(torch.cuda.is_available(), "needs the CUDA forward stream")
class TestAdaptiveKVPrecisionCuda(CustomTestCase):
    def test_random_workload_keeps_every_byte_on_the_forward_stream(self):
        """Conversions are issued from the scheduler's stream while forwards read
        and write the pool on their own; a missing wait shows as lost KV."""
        for page_size, seed in ((1, 0), (4, 1)):
            harness = _Harness(pages=48, page_size=page_size, device="cuda")
            _random_workload(self, harness, random.Random(seed))


class TestFp8Codec(CustomTestCase):
    def test_second_round_trip_is_exact(self):
        """Cooling and restoring the same prefix repeatedly must not drift."""
        generator = torch.Generator().manual_seed(0)
        for scale in (1e-20, 1e-3, 1.0, 448.0, 449.0, 1e20):
            pages = (torch.randn(64, 4, 2, 8, generator=generator) * scale).to(
                torch.bfloat16
            )
            pages[0] = 0
            once = self._round_trip(pages)
            self.assertTrue(torch.isfinite(once).all())
            torch.testing.assert_close(self._round_trip(once), once, rtol=0, atol=0)

    def test_outliers_do_not_overflow(self):
        pages = torch.ones(1, 4, 2, 8, dtype=torch.bfloat16)
        pages[0, 0, 0, 0] = 3000.0
        restored = self._round_trip(pages)
        self.assertLessEqual(abs(restored[0, 0, 0, 0].item() / 3000 - 1), 1 / 16)
        self.assertEqual(restored[0, 1, 1, 1].item(), 1.0)

    def test_every_value_is_within_an_fp8_rounding_of_its_own(self):
        """Small values next to large ones keep their relative precision down to
        the format's normal floor (max / 448 * 2**-6, then absolute)."""
        generator = torch.Generator().manual_seed(1)
        spread = torch.randn(32, 4, 2, 64, generator=generator)
        pages = (torch.randn_like(spread) * torch.exp(2 * spread)).to(torch.bfloat16)
        restored = self._round_trip(pages).float()
        pages = pages.float()
        # A page's scale is the power of two above max / 448, hence the 2.
        floor = pages.abs().amax(dim=(1, 2, 3), keepdim=True) * 2 / 448 * 2**-6
        error = (restored - pages).abs()
        self.assertTrue(torch.all(error <= torch.maximum(pages.abs(), floor) / 16))

    def test_bad_page_does_not_spread_to_the_others(self):
        """NaN or inf in one page, or a huge outlier, must not touch a neighbor's
        scale: a batch of pages is converted together."""
        generator = torch.Generator().manual_seed(2)
        clean = torch.randn(3, 4, 2, 8, generator=generator).to(torch.bfloat16)
        want = self._round_trip(clean)
        for bad in (float("nan"), float("inf"), 1e30):
            pages = clean.clone()
            pages[1, 0, 0, 0] = bad
            got = self._round_trip(pages)
            torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
            torch.testing.assert_close(got[2], want[2], rtol=0, atol=0)

    def test_each_layers_k_and_v_are_scaled_alone(self):
        """All layers are converted, and one with huge values must not crush the
        precision of another."""
        page_size, scales = 4, (1e-4, 1.0, 1e4, 1e-2)
        generator = torch.Generator().manual_seed(3)
        buffers = [
            (torch.randn(8 * page_size, 2, 4, generator=generator) * scale).to(
                torch.bfloat16
            )
            for scale in scales
        ]
        want = [buffer[: 3 * page_size].clone() for buffer in buffers]
        page_codec = Fp8PageCodec(
            buffers=lambda: buffers,
            page_size=page_size,
            num_fp8_pages=16,
            device="cpu",
            stream=None,
        )
        # Three pages into pages 0 and 1 (three half pages), then back to 4, 5, 6.
        half_pages, fp8_pages = torch.tensor([0, 1, 2]), torch.tensor([5, 9, 2])
        page_codec.compress(
            src_pages=torch.tensor([0, 1, 2]),
            half_pages=half_pages,
            fp8_pages=fp8_pages,
        )
        page_codec.restore(
            half_pages=half_pages,
            fp8_pages=fp8_pages,
            dst_pages=torch.tensor([4, 5, 6]),
        )
        for buffer, before, scale in zip(buffers, want, scales):
            got = buffer[4 * page_size : 7 * page_size].float()
            error = (got - before.float()).abs()
            self.assertTrue(torch.all(error <= before.float().abs() / 16 + scale / 50))

    @staticmethod
    def _round_trip(pages):
        exponents = page_exponents(pages)
        quantized = quantize_pages(pages, exponents)
        return dequantize_pages(quantized, exponents, pages.dtype)


class TestAdaptiveKVPrecisionConfig(CustomTestCase):
    def test_stage_boundaries(self):
        config = AdaptiveKVPrecisionConfig()
        for usage, fraction in (
            (0.69, 0.0),
            (0.70, 0.25),
            (0.80, 0.50),
            (0.90, 0.75),
            (1.0, 0.75),
        ):
            self.assertEqual(config.target_fraction(usage), fraction)

    def test_bad_stages_are_rejected(self):
        for pairs in (
            [],
            [[0.7]],
            [[0.7, 1.5]],
            [[1.0, 0.5]],
            [[0.8, 0.25], [0.7, 0.5]],
            [[0.7, 0.5], [0.8, 0.25]],
            [0.7, 0.5],
        ):
            with self.assertRaises(ValueError):
                AdaptiveKVPrecisionConfig.from_pairs(pairs)


if __name__ == "__main__":
    unittest.main()
