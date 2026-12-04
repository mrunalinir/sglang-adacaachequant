from __future__ import annotations

from typing import Sequence

import msgspec


class PrecisionStage(msgspec.Struct, frozen=True):
    """From this pool usage on, this fraction of the unlocked prefix cache is FP8."""

    usage: float
    fp8_fraction: float


DEFAULT_STAGES = (
    PrecisionStage(usage=0.70, fp8_fraction=0.25),
    PrecisionStage(usage=0.80, fp8_fraction=0.50),
    PrecisionStage(usage=0.90, fp8_fraction=0.75),
)


class AdaptiveKVPrecisionConfig(msgspec.Struct, frozen=True):
    stages: tuple[PrecisionStage, ...] = DEFAULT_STAGES

    @classmethod
    def from_pairs(
        cls, pairs: Sequence[Sequence[float]] | None
    ) -> AdaptiveKVPrecisionConfig:
        """Build from ``[usage, fp8_fraction]`` pairs; None takes the defaults."""
        if pairs is None:
            return cls()
        try:
            stages = tuple(
                PrecisionStage(usage=float(usage), fp8_fraction=float(fraction))
                for usage, fraction in pairs
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "--adaptive-kv-precision-stages must be a JSON list of "
                f"[usage, fp8_fraction] pairs, got {pairs!r}."
            ) from exc
        _validate_stages(stages)
        return cls(stages=stages)

    @property
    def max_fp8_fraction(self) -> float:
        return self.stages[-1].fp8_fraction

    def target_fraction(self, usage: float) -> float:
        target = 0.0
        for stage in self.stages:
            if usage >= stage.usage:
                target = stage.fp8_fraction
        return target


def _validate_stages(stages: tuple[PrecisionStage, ...]) -> None:
    if not stages:
        raise ValueError("--adaptive-kv-precision-stages must not be empty.")
    for stage in stages:
        if not 0.0 < stage.usage < 1.0 or not 0.0 < stage.fp8_fraction <= 1.0:
            raise ValueError(
                "--adaptive-kv-precision-stages needs 0 < usage < 1 and "
                f"0 < fp8_fraction <= 1, got {stage}."
            )
    for lower, upper in zip(stages, stages[1:]):
        if upper.usage <= lower.usage or upper.fp8_fraction <= lower.fp8_fraction:
            raise ValueError(
                "--adaptive-kv-precision-stages must ascend in both usage and "
                f"fp8_fraction, got {lower} before {upper}."
            )
