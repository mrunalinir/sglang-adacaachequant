"""Adaptive KV precision on the real prefix tree, allocator and BF16 pool (CPU)."""

import random
import unittest
from array import array
from unittest.mock import patch

import torch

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
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW, TreeSlot
from sglang.srt.mem_cache.kv_precision import codec
from sglang.srt.mem_cache.kv_precision.codec import (
    dequantize_pages,
    page_exponents,
    quantize_pages,
)
from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, StaticPoolShape
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HEADS, DIM, LAYERS = 2, 4, 2


class _Harness:
    """Drives the cache as the scheduler does and checks every cached byte."""

    def __init__(self, *, pages: int, page_size: int):
        self.page_size = page_size
        size = pages * page_size
        self.pool = MHATokenToKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=HEADS,
            head_dim=DIM,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        if page_size == 1:
            self.allocator = TokenToKVPoolAllocator(
                size=size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=self.pool,
                need_sort=False,
            )
        else:
            self.allocator = PagedTokenToKVPoolAllocator(
                size=size,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=self.pool,
                need_sort=False,
            )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=4,
                    row_width=64,
                    device="cpu",
                    enable_memory_saver=False,
                ),
                token_to_kv_pool_allocator=self.allocator,
                page_size=page_size,
                tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
                adaptive_kv_precision=AdaptiveKVPrecisionConfig(),
            )
        )
        self.cache.init_adaptive_precision(
            AdaptiveKVPrecisionConfig(), families=[TREE_TOKEN], forward_stream=None
        )
        self.tier = self.cache.adaptive_precision
        self._compress = self.tier._codec.compress
        self.tier._codec.compress = self._checked_compress

    def _checked_compress(self, *, src_pages, half_pages, fp8_pages) -> None:
        """CPU index_copy_ resolves duplicates in order and one chunk gathers every
        source first; CUDA and larger conversions do neither."""
        half = half_pages.tolist()
        assert len(set(half)) == len(half), "two FP8 pages share a half page"
        position = {page: at for at, page in enumerate(src_pages.tolist())}
        for at, page in enumerate(half):
            assert position.get(page // 2, -1) <= at, "overwrites an unread source"
        self._compress(src_pages=src_pages, half_pages=half_pages, fp8_pages=fp8_pages)

    @staticmethod
    def key(tokens) -> RadixKey:
        return RadixKey(array("q", tokens))

    @staticmethod
    def content(prefix) -> torch.Tensor:
        """KV of a token as a function of its prefix: [tensor, HEADS, DIM]."""
        generator = torch.Generator().manual_seed(hash(tuple(prefix)) & 0xFFFFFFFF)
        values = torch.randn(LAYERS * 2, HEADS, DIM, generator=generator)
        return (values * 10).to(torch.bfloat16)

    def write(self, tokens, rows, start: int) -> None:
        buffers = (*self.pool.k_buffer, *self.pool.v_buffer)
        for at, row in enumerate(rows.tolist()):
            value = self.content(tokens[: start + at + 1])
            for buffer, part in zip(buffers, value):
                buffer[row] = part

    def check(self, tokens, rows) -> None:
        buffers = (*self.pool.k_buffer, *self.pool.v_buffer)
        for at, row in enumerate(rows.tolist()):
            want = self.content(tokens[: at + 1]).float()
            got = torch.stack([buffer[row] for buffer in buffers]).float()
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
            rng = random.Random(seed)
            harness = _Harness(pages=48, page_size=page_size)
            held = []
            for _ in range(150):
                families = rng.randrange(1, 5)
                tokens = []
                for _ in range(rng.randrange(1, 6)):
                    tokens += [families * 100 + rng.randrange(3)] * (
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
                harness.check_conservation(self)
            for node, lock in held:
                harness.cache.dec_lock_ref(node, lock.to_dec_params())
            harness.cache.evict(EvictParams(num_tokens=harness.allocator.size))
            self.assertEqual(harness.allocator.available_size(), harness.allocator.size)

    def test_window_models_are_rejected(self):
        harness = _Harness(pages=8, page_size=4)
        with self.assertRaisesRegex(ValueError, "full-attention"):
            harness.cache.init_adaptive_precision(
                AdaptiveKVPrecisionConfig(),
                families=[TREE_TOKEN, TREE_WINDOW],
                forward_stream=None,
            )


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
