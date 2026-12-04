"""The recurrent-state half of adaptive KV precision: conversion, stages, sizing."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.kv_precision.config import (
    AdaptiveKVPrecisionConfig,
    PrecisionStage,
)
from sglang.srt.mem_cache.kv_precision.state_pool import (
    AdaptiveStatePool,
    StateLayout,
    maybe_build_state_pool,
    min_pages,
    num_pages_for,
)
from sglang.srt.runtime_context import get_context, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

# text_config of https://huggingface.co/Qwen/Qwen3.5-0.8B: 24 layers, every fourth
# one full attention.
QWEN35_GDN_LAYERS = [i for i in range(24) if i % 4 != 3]


def _qwen35_cache_params(temporal=torch.float32) -> Mamba2CacheParams:
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=128 * 16,
        n_groups=16,
        num_heads=16,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        conv_shard_groups=[2048, 2048, 2048],
    )
    return Mamba2CacheParams(
        shape=shape,
        layers=QWEN35_GDN_LAYERS,
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=temporal),
    )


def _small_layout(temporal=torch.float32) -> StateLayout:
    return StateLayout(
        num_layers=3,
        temporal_shape=(2, 8, 5),
        conv_shapes=((12, 3),),
        temporal_dtype=temporal,
        conv_dtype=torch.bfloat16,
    )


def _state(layout: StateLayout, seed: int):
    generator = torch.Generator().manual_seed(seed)
    temporal = torch.randn(
        layout.num_layers, *layout.temporal_shape, generator=generator
    )
    convs = [
        torch.randn(layout.num_layers, *shape, generator=generator)
        for shape in layout.conv_shapes
    ]
    return temporal.to(layout.temporal_dtype), [c.to(layout.conv_dtype) for c in convs]


class _Pools:
    """An adaptive pool next to an active pool whose slot 0 is scratch."""

    def __init__(self, num_pages, config=None, device="cpu", stream=None):
        self.layout = _small_layout()
        self.pool = AdaptiveStatePool(
            layout=self.layout,
            config=config or AdaptiveKVPrecisionConfig(),
            num_pages=num_pages,
            device=device,
        )
        self.pool.bind_forward_stream(stream)
        temporal, convs = _state(self.layout, 0)
        self.active = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                temporal=torch.zeros(3, 4, *temporal.shape[1:]).to(device),
                conv=[torch.zeros(3, 4, 12, 3, dtype=torch.bfloat16).to(device)],
            )
        )
        self.device = device

    def _slot(self, index) -> torch.Tensor:
        return torch.tensor([index], device=self.device)

    def put(self, seed: int):
        """Store state ``seed``; its slot, or None when the pool refuses."""
        slot = self.pool.alloc(1)
        if slot is None:
            return None
        temporal, convs = _state(self.layout, seed)
        cache = self.active.mamba_cache
        cache.temporal[:, 1] = temporal.to(self.device)
        cache.conv[0][:, 1] = convs[0].to(self.device)
        self.pool.store_from_active(self.active, self._slot(1), slot)
        return slot

    def get(self, slot):
        self.pool.load_to_active(self.active, slot, self._slot(2))
        cache = self.active.mamba_cache
        return cache.temporal[:, 2].cpu(), cache.conv[0][:, 2].cpu()

    def error(self, slot, seed: int) -> float:
        """Largest relative error over the state and its conv window."""
        temporal, convs = _state(self.layout, seed)
        pairs = zip(self.get(slot), (temporal, convs[0]))
        return max(
            float((got.float() - want.float()).norm() / want.float().norm())
            for got, want in pairs
        )


class TestAdaptiveStateLayout(CustomTestCase):
    def test_qwen35_08b_state_is_covered_whole_and_shrinks_almost_fourfold(self):
        """Both parts of all 18 GDN layers are in the page, and nothing else fits: an
        FP8 state that outgrew a quarter of the full one would need a fifth page."""
        params = _qwen35_cache_params()
        layout = StateLayout.from_cache_params(params, num_layers=18)
        self.assertEqual(layout.full_bytes, params.mamba_cache_per_req)
        self.assertEqual(layout.full_bytes, 18 * (16 * 128 * 128 * 4 + 6144 * 3 * 2))
        self.assertEqual(
            layout.page_bytes, 18 * (16 * 128 * 128 + 6144 * 3 + 16 * 128 + 1)
        )
        self.assertEqual(layout.pages_per_full_state, 4)
        bf16 = StateLayout.from_cache_params(
            _qwen35_cache_params(torch.bfloat16), num_layers=18
        )
        self.assertEqual(bf16.pages_per_full_state, 2)

    def test_qwen35_08b_state_round_trips(self):
        layout = StateLayout.from_cache_params(_qwen35_cache_params(), num_layers=18)
        temporal, convs = _state(layout, 1)
        # Channels of very different magnitude, as the per-channel decay produces.
        temporal *= torch.logspace(-6, 3, layout.temporal_shape[-1])
        full = layout.unpack(layout.pack(temporal=temporal, convs=convs))
        self.assertTrue(torch.equal(full[0], temporal))
        self.assertTrue(torch.equal(full[1][0], convs[0]))

        page = layout.compress(temporal=temporal, convs=convs)
        self.assertEqual(len(page), layout.page_bytes)
        got, got_convs = layout.decompress(page)
        for have, want in ((got, temporal), (got_convs[0], convs[0])):
            self.assertEqual((have.dtype, have.shape), (want.dtype, want.shape))
            floor = want.abs().amax() * 2**-14 if have is not got else 0
            column_peak = want.abs().amax(dim=-2, keepdim=True)
            bound = want.abs() / 16 + (
                floor if have is not got else column_peak / 2**14
            )
            self.assertTrue(torch.all((have - want).abs() <= bound))

    def test_every_dtype_stays_finite_and_converting_again_adds_no_error(self):
        """A zero or tiny column must not divide by a scale that underflowed."""
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype):
                layout = _small_layout(dtype)
                temporal, convs = _state(layout, 2)
                temporal[..., 0], temporal[..., 1] = 0.0, 1e-6
                convs[0][0] = 0.0
                once = layout.decompress(
                    layout.compress(temporal=temporal, convs=convs)
                )
                again = layout.decompress(
                    layout.compress(temporal=once[0], convs=once[1])
                )
                self.assertTrue(torch.isfinite(once[0]).all())
                self.assertFalse(once[0][..., 0].any())
                self.assertLess((once[0][..., 1] - temporal[..., 1]).abs().max(), 2e-7)
                self.assertTrue(torch.equal(once[0], again[0]))
                self.assertTrue(torch.equal(once[1][0], again[1][0]))


class TestAdaptiveStatePool(CustomTestCase):
    def test_stages_convert_the_oldest_and_the_cap_comes_before_refusal(self):
        pools = _Pools(num_pages=40)
        slots, seen = [], set()
        while (slot := pools.put(len(slots))) is not None:
            slots.append(slot)
            num_fp8 = round(pools.pool.fp8_ratio * len(slots))
            # The seventh state brings the usage to 28 / 40.
            if len(slots) <= 7:
                self.assertEqual(num_fp8, len(slots) // 7)
            self.assertLessEqual(num_fp8, 0.75 * len(slots))
            seen.add(num_fp8)
            # Oldest first, and only those.
            kinds = [len(s.pages) == 1 for s in pools.pool._states.values()]
            self.assertEqual(kinds, sorted(kinds, reverse=True))
        # At full precision 10 states fit.
        self.assertGreaterEqual(len(slots), 20)
        self.assertGreater(pools.pool.fp8_ratio, 0.7)
        self.assertLessEqual(pools.pool.fp8_ratio, 0.75)
        self.assertGreater(len(seen), 4)
        for seed, slot in enumerate(slots):
            is_fp8 = pools.pool._states[int(slot)].is_fp8
            error = pools.error(slot, seed)
            self.assertLess(error, 0.05)
            self.assertEqual(error == 0, not is_fp8)

    def test_refusal_is_lifted_by_one_eviction(self):
        """At the cap, dropping the oldest state must make room; the caller gives up
        after a fixed number of evictions."""
        pools = _Pools(num_pages=40)
        slots = []
        while (slot := pools.put(0)) is not None:
            slots.append(slot)
        for _ in range(30):
            evictions = 0
            while (slot := pools.put(0)) is None:
                pools.pool.free(slots.pop(0))
                evictions += 1
            slots.append(slot)
            self.assertLessEqual(evictions, 4)
        for slot in slots:
            pools.pool.free(slot)
        self.assertEqual(sorted(pools.pool._free_pages), list(range(40)))
        self.assertEqual(pools.pool.available_size(), 40)

    def test_a_hit_keeps_a_state_warm(self):
        pools = _Pools(num_pages=40)
        first = pools.put(0)
        slots = [pools.put(seed) for seed in range(1, 6)]
        pools.get(first)
        while pools.pool.fp8_ratio == 0:
            self.assertIsNotNone(pools.put(9))
        self.assertTrue(pools.pool._states[int(slots[0])].is_fp8)
        self.assertFalse(pools.pool._states[int(first)].is_fp8)

    def test_a_slot_waiting_for_its_state_is_not_converted(self):
        pools = _Pools(num_pages=12)
        waiting = pools.pool.alloc(1)
        for seed in range(2):
            pools.put(seed)
        pools.put(3)
        self.assertFalse(pools.pool._states[int(waiting)].is_fp8)

    def test_clear_returns_every_page(self):
        pools = _Pools(num_pages=24)
        while pools.put(0) is not None:
            pass
        pools.pool.clear()
        self.assertEqual((pools.pool.fp8_ratio, pools.pool.available_size()), (0.0, 24))
        self.assertIsNotNone(pools.put(1))

    def test_smallest_pool_serves_every_running_request(self):
        """No request can be left without room while all others hold their cached
        state locked; that is a server crash, not a miss."""
        layout = _small_layout()
        configs = (
            AdaptiveKVPrecisionConfig(),
            AdaptiveKVPrecisionConfig(
                stages=(PrecisionStage(usage=0.5, fp8_fraction=0.3),)
            ),
        )
        for config in configs:
            for num_active in range(1, 40):
                num_pages = min_pages(
                    layout=layout, config=config, num_active_slots=num_active
                )
                pools = _Pools(num_pages=num_pages, config=config)
                for seed in range(max(1, num_active // 3) + 1):
                    self.assertIsNotNone(pools.put(seed), (config, num_active, seed))
                with self.assertRaisesRegex(ValueError, "at least"):
                    num_pages_for(
                        layout=layout,
                        config=config,
                        num_active_slots=num_active,
                        requested=num_pages - 1,
                    )


class TestAdaptiveStateWiring(CustomTestCase):
    def _build(self, **fields):
        with get_context().override_server_args(**fields):
            return maybe_build_state_pool(
                cache_params=SimpleNamespace(
                    shape=SimpleNamespace(temporal=(2, 8, 5), conv=[(12, 3)]),
                    dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
                ),
                num_layers=3,
                num_active_slots=10,
                device="cpu",
            )

    def test_one_flag_covers_the_states_unless_another_store_is_chosen(self):
        self.assertIsNone(self._build(enable_adaptive_kv_precision=False))
        self.assertIsNone(
            self._build(
                enable_adaptive_kv_precision=True, enable_int8_mamba_checkpoint=True
            )
        )
        pool = self._build(enable_adaptive_kv_precision=True)
        self.assertEqual(pool.num_slots, 20)

    def test_stages_and_size_flags_reach_the_pool(self):
        pool = self._build(
            enable_adaptive_kv_precision=True,
            adaptive_kv_precision_stages=[[0.5, 0.5]],
            int8_mamba_ckpt_size=64,
        )
        self.assertEqual(pool.num_slots, 64)
        self.assertEqual(pool._config.max_fp8_fraction, 0.5)

    def _size(self, *, enabled, max_mamba_cache_size=None, ckpt_size=None):
        """(state slots, bytes left for KV) of Qwen3.5-0.8B in 30 GB."""
        params = _qwen35_cache_params()
        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(mamba2_cache_params=params),
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            fused_entry_bytes=lambda name: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            attn_dp_size=1,
            pp_size=1,
            allocate_intermediate_ssm=True,
            hybrid_gdn_config=None,
            hybrid_kda_config=None,
            model_config=SimpleNamespace(num_hidden_layers=24),
        )
        with get_context().override_server_args(
            disable_radix_cache=False,
            max_mamba_cache_size=max_mamba_cache_size,
            max_running_requests=None,
            mamba_full_memory_ratio=0.9,
            enable_linear_replayssm_spec=False,
            enable_adaptive_kv_precision=enabled,
            int8_mamba_ckpt_size=ckpt_size,
        ):
            left = KVCacheConfigurator._handle_max_mamba_cache(fake, 30.0)
            return get_schedule().max_mamba_cache_size, left * (1 << 30)

    def test_qwen35_08b_pools_fit_the_memory_budget(self):
        """The cached states' pool comes out of the state budget, not on top of it;
        otherwise startup runs out of memory or KV is oversized."""
        params = _qwen35_cache_params()
        layout = StateLayout.from_cache_params(params, num_layers=18)
        budget = 30 * (1 << 30)
        for max_size, ckpt_size in ((None, None), (None, 600), (64, None), (64, 400)):
            with self.subTest(max_size=max_size, ckpt_size=ckpt_size):
                slots, left = self._size(
                    enabled=True, max_mamba_cache_size=max_size, ckpt_size=ckpt_size
                )
                pages = num_pages_for(
                    layout=layout,
                    config=AdaptiveKVPrecisionConfig(),
                    num_active_slots=slots,
                    requested=ckpt_size,
                )
                state_bytes = (slots + 1) * params.mamba_cache_per_req
                self.assertAlmostEqual(
                    left + state_bytes + pages * layout.page_bytes, budget, delta=1024
                )
        _, left_off = self._size(enabled=False)
        _, left_on = self._size(enabled=True)
        self.assertAlmostEqual(left_on, left_off, delta=2 * params.mamba_cache_per_req)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestAdaptiveStatePoolCuda(CustomTestCase):
    def test_states_survive_conversion_on_the_forward_stream(self):
        pools = _Pools(num_pages=40, device="cuda", stream=torch.cuda.Stream())
        slots = []
        while (slot := pools.put(len(slots))) is not None:
            slots.append(slot)
        torch.cuda.synchronize()
        for seed, slot in enumerate(slots):
            self.assertLess(pools.error(slot, seed), 0.05)


if __name__ == "__main__":
    unittest.main()
