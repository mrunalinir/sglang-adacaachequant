"""CPU checks for Step 1 (config) and Step 2 (fp8 store). No GPU, no server.

Run inside the Modal image (real SGLang installed):
    python -m adacache.tests.test_steps12
"""
import torch

from adacache import config, hooks
from adacache.fp8_store import FP8, dequantize_fp8, make_fp8_store_class, quantize_fp8


def _base():
    from sglang.srt.mem_cache.mamba_checkpoint_pool import Int8CheckpointStore
    return Int8CheckpointStore


def _state(L=2, N=1, H=4, dv=128, dk=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    # wide dynamic range inside each row, like a real recurrent state
    return (torch.randn(L, N, H, dv, dk, generator=g)
            * torch.exp(2 * torch.randn(L, N, H, dv, dk, generator=g))).float()


def test_config_defaults():
    c = config.from_env({})
    assert c == config.AdaCacheConfig(), c


def test_config_parse_and_reject():
    c = config.from_env({"ADACACHE_CKPT_FORMAT": "FP8", "ADACACHE_ADAPTIVE": "1",
                         "ADACACHE_LEVELS": "0.3,0.6,0.9"})
    assert c.ckpt_format == "fp8" and c.adaptive and c.levels == (0.3, 0.6, 0.9)
    for bad in ({"ADACACHE_CKPT_FORMAT": "int4"}, {"ADACACHE_LEVELS": "0.5,0.2"},
                {"ADACACHE_HIGH_WATERMARK": "0.5", "ADACACHE_LOW_WATERMARK": "0.7"}):
        try:
            config.from_env(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad config {bad}")


def test_fp8_beats_int8_same_grouping():
    base = _base()
    x = _state()
    qi, si = base.quantize(x)
    xi = base.dequantize(qi, si, torch.float32)
    qf, sf = quantize_fp8(x)
    xf = dequantize_fp8(qf, sf, torch.float32)
    rel = lambda y: ((y - x).norm() / x.norm()).item()
    zero = lambda y: ((y == 0) & (x != 0)).float().mean().item()
    print(f"  rel L2 error  int8 {rel(xi):.4f}  fp8 {rel(xf):.4f}")
    print(f"  zeroed        int8 {zero(xi):.3f}   fp8 {zero(xf):.3f}")
    assert si.shape == sf.shape and qf.dtype == torch.int8
    assert zero(xf) < zero(xi)
    assert rel(xf) < 0.05


def test_store_load_api():
    Fp8 = make_fp8_store_class(_base())
    L, H, dv, dk = 2, 4, 128, 128
    st = Fp8(num_layers=L, num_slots=6, num_heads=H, head_v_dim=dv, head_k_dim=dk,
             device="cpu", scale_dtype=torch.float32)
    x = _state(L, 2, H, dv, dk, seed=1)
    slots = torch.tensor([1, 3])
    st.store(slots, x)
    y = st.load(slots, torch.float32)
    assert y.shape == x.shape and y.dtype == torch.float32
    assert ((y - x).norm() / x.norm()).item() < 0.05
    pool = torch.zeros(L, 5, H, dv, dk)
    st.copy_to_pool(pool, slots, torch.tensor([0, 4]))
    assert torch.equal(pool[:, [0, 4]], y)
    assert st.qdata.dtype == torch.int8  # fp8 bytes live in the int8 buffer
    assert st.qdata[:, 1].view(FP8).float().abs().max().item() <= 448.0


def test_hook_picks_store():
    base = _base()
    import os
    old = os.environ.get("ADACACHE_CKPT_FORMAT")
    try:
        for fmt, want_fp8 in (("int8", False), ("fp8", True)):
            os.environ["ADACACHE_CKPT_FORMAT"] = fmt
            config.reset()
            cls = hooks.checkpoint_store_class(base)
            assert (cls is not base) == want_fp8, (fmt, cls)
    finally:
        config.reset()
        if old is None:
            os.environ.pop("ADACACHE_CKPT_FORMAT", None)
        else:
            os.environ["ADACACHE_CKPT_FORMAT"] = old


def test_sglang_hook_installed():
    import inspect
    from sglang.srt.mem_cache import mamba_checkpoint_pool as m
    assert hasattr(m, "_adacache_store_class"), "hook not in SGLang's mamba_checkpoint_pool.py"
    assert "_adacache_store_class()(" in inspect.getsource(m.MambaCheckpointPool.__init__)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} adacache Step 1-2 tests passed")
