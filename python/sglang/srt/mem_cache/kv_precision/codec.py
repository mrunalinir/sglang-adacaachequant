from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, Sequence

import torch

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
# Arbitrary; bounds the scratch one conversion chunk of one tensor takes.
_CHUNK_BYTES = 64 << 20
# Keeps 2**exponent a normal float32 while covering every finite BF16 page.
_MAX_EXPONENT = 120


def page_exponents(pages: torch.Tensor) -> torch.Tensor:
    """Smallest int8 ``e`` per page with ``max|x| <= 448 * 2**e``; [n, ...] -> [n].

    A power of two makes the round trip exact from the second one on: an FP8 value
    times ``2**e`` is exact in BF16, so restoring and cooling again adds no error.
    """
    peak = pages.abs().flatten(1).amax(dim=1).float() / FP8_MAX
    mantissa, exponent = torch.frexp(peak)
    # frexp gives [0.5, 1) * 2**e; exactly 0.5 is the power of two below.
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    exponent = torch.where(torch.isfinite(peak), exponent, 0)
    return exponent.clamp(-_MAX_EXPONENT, _MAX_EXPONENT).to(torch.int8)


def quantize_pages(pages: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    shape = (-1,) + (1,) * (pages.dim() - 1)
    scaled = torch.ldexp(pages.float(), -exponents.int().view(shape))
    # The cast turns out-of-range values into NaN instead of saturating.
    return scaled.clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)


def dequantize_pages(
    pages: torch.Tensor, exponents: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    shape = (-1,) + (1,) * (pages.dim() - 1)
    return torch.ldexp(pages.float(), exponents.int().view(shape)).to(dtype)


class Fp8PageCodec:
    """Converts BF16 pages of a pool to FP8 half pages of the same pool and back.

    ``buffers`` returns the pool's BF16 tensors, each [rows, ...] with a page's rows
    contiguous, so a page reinterprets as two FP8 half pages (lanes) of the same
    shape. Half page ``h`` is lane ``h % 2`` of pool page ``h // 2``.
    """

    def __init__(
        self,
        *,
        buffers: Callable[[], Sequence[torch.Tensor]],
        page_size: int,
        num_fp8_pages: int,
        device: torch.device | str,
        stream: torch.Stream | None,
    ):
        self._buffers = buffers
        self._page_size = page_size
        self._stream = stream
        # [tensor, fp8 page]
        self._exponents = torch.zeros(
            (len(buffers()), num_fp8_pages), dtype=torch.int8, device=device
        )

    @property
    def overhead_bytes(self) -> int:
        return self._exponents.numel()

    def compress(
        self,
        *,
        src_pages: torch.Tensor,
        half_pages: torch.Tensor,
        fp8_pages: torch.Tensor,
    ) -> None:
        """BF16 pages -> half pages, in order: a half page may overwrite a source
        page that comes at its own position or earlier."""
        with self._stream_scope(src_pages, half_pages, fp8_pages):
            for i, buffer in enumerate(self._buffers()):
                for part in self._chunks(buffer, len(src_pages)):
                    pages = self._paged(buffer).index_select(0, src_pages[part])
                    exponents = page_exponents(pages)
                    self._exponents[i].index_copy_(0, fp8_pages[part], exponents)
                    quantized = quantize_pages(pages, exponents)
                    self._half_paged(buffer).index_copy_(
                        0, half_pages[part], quantized.view(torch.uint8)
                    )

    def restore(
        self,
        *,
        half_pages: torch.Tensor,
        fp8_pages: torch.Tensor,
        dst_pages: torch.Tensor,
    ) -> None:
        """Half pages -> BF16 pages; no destination page may hold a source lane."""
        with self._stream_scope(half_pages, fp8_pages, dst_pages):
            for i, buffer in enumerate(self._buffers()):
                for part in self._chunks(buffer, len(dst_pages)):
                    stored = self._half_paged(buffer).index_select(0, half_pages[part])
                    exponents = self._exponents[i].index_select(0, fp8_pages[part])
                    pages = dequantize_pages(
                        stored.view(FP8_DTYPE), exponents, buffer.dtype
                    )
                    self._paged(buffer).index_copy_(0, dst_pages[part], pages)

    def _stream_scope(self, *indices: torch.Tensor):
        # Forwards read and write the pool on this stream: run between them.
        if self._stream is None:
            return nullcontext()
        self._stream.wait_stream(torch.cuda.current_stream())
        for index in indices:
            index.record_stream(self._stream)
        return torch.cuda.stream(self._stream)

    def _chunks(self, buffer: torch.Tensor, count: int) -> list[slice]:
        page_bytes = self._page_size * buffer[0].numel() * buffer.element_size()
        step = max(1, _CHUNK_BYTES // page_bytes)
        return [slice(at, at + step) for at in range(0, count, step)]

    def _paged(self, buffer: torch.Tensor) -> torch.Tensor:
        num_pages = buffer.shape[0] // self._page_size
        rows = buffer[: num_pages * self._page_size]
        return rows.view(num_pages, self._page_size, *buffer.shape[1:])

    def _half_paged(self, buffer: torch.Tensor) -> torch.Tensor:
        num_pages = buffer.shape[0] // self._page_size
        rows = buffer[: num_pages * self._page_size]
        return rows.view(torch.uint8).view(
            num_pages * 2, self._page_size, *buffer.shape[1:]
        )
