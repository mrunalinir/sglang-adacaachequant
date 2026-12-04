"""Step 2: an fp8 store for cached GDN states, a drop-in for SGLang's int8 one.

Same layout and same scale grouping as SGLang's Int8CheckpointStore
(one scale per (layer, slot, head, k-channel), max taken over d_v), so the only
difference between the two is the 1-byte number format:
  int8          q = round(x / s), s = amax / 127      (uniform steps)
  fp8 (e4m3)    q = fp8(x / s),   s = amax / 448      (log-spaced steps)
fp8 keeps small values that int8 rounds to zero. In the offline A1 study this
grouping measured state int8_row 2.50x vs fp8_row 1.12x the noise floor
(PG-19 test, all 18 state layers).

The fp8 bytes are stored in the base class's int8 buffer (same 1-byte size) and
reinterpreted with .view(), so indexing and copies use plain int8 kernels.
"""
import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def quantize_fp8(state: torch.Tensor):
    """state [..., H, d_v, d_k] -> (fp8 bytes as int8, scale [..., H, 1, d_k])."""
    s32 = state.to(torch.float32)
    amax = s32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
    scale = (amax / FP8_MAX).to(state.dtype)  # stored precision, used both ways
    q = (s32 / scale.to(torch.float32)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.view(torch.int8), scale


def dequantize_fp8(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype):
    if q.dtype == torch.int8:
        q = q.view(FP8)
    return (q.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)


_CACHE = {}


def make_fp8_store_class(base):
    """Subclass SGLang's Int8CheckpointStore (passed in, so this module does not
    import SGLang) with fp8 quantize / dequantize."""
    if base in _CACHE:
        return _CACHE[base]

    class Fp8CheckpointStore(base):
        FORMAT = "fp8"
        QMAX = FP8_MAX

        @classmethod
        def quantize(cls, state):
            return quantize_fp8(state)

        @staticmethod
        def dequantize(q, scale, out_dtype):
            return dequantize_fp8(q, scale, out_dtype)

    _CACHE[base] = Fp8CheckpointStore
    return Fp8CheckpointStore
