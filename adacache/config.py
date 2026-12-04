"""Step 1: adacache settings, read from environment variables.

Environment variables (not new --flags) keep every change inside adacache/:
SGLang's own argument parser is untouched, and the server reads these at start.

  ADACACHE_CKPT_FORMAT     int8 | fp8      format of compressed cached states
                                           (used with --enable-int8-mamba-checkpoint;
                                           int8 = stock SGLang behaviour)
  ADACACHE_ADAPTIVE        0 | 1           Step 3: keep cached states full precision and
                                           compress the oldest ones only under pressure
  ADACACHE_LEVELS          0.25,0.5,0.75   compressed share of cached states at each level;
                                           the last one is the cap before eviction.
                                           "none" = never compress (full-precision baseline)
  ADACACHE_HIGH_WATERMARK  0.90            store usage that raises the level
  ADACACHE_LOW_WATERMARK   0.80            store usage that lowers it again
  ADACACHE_TIMING          0 | 1           Step 8: time compress / restore on the GPU
                                           (adds a GPU sync per restore) and check the
                                           store's page bookkeeping after every change

Unset variables keep the defaults, which reproduce stock SGLang exactly.
"""
import logging
import os
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

logger = logging.getLogger("adacache")

FORMATS = ("int8", "fp8")


@dataclass(frozen=True)
class AdaCacheConfig:
    ckpt_format: str = "int8"
    adaptive: bool = False
    levels: Tuple[float, ...] = (0.25, 0.5, 0.75)
    high_watermark: float = 0.90
    low_watermark: float = 0.80
    timing: bool = False


def _bool(s: str) -> bool:
    v = s.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"not a boolean: {s!r}")


def from_env(env: Optional[Mapping[str, str]] = None) -> AdaCacheConfig:
    env = os.environ if env is None else env
    d = AdaCacheConfig()
    fmt = env.get("ADACACHE_CKPT_FORMAT", d.ckpt_format).strip().lower()
    if fmt not in FORMATS:
        raise ValueError(f"ADACACHE_CKPT_FORMAT must be one of {FORMATS}, got {fmt!r}")
    adaptive = _bool(env.get("ADACACHE_ADAPTIVE", "0"))
    raw = env.get("ADACACHE_LEVELS")
    if raw is None:
        levels = d.levels
    elif raw.strip().lower() in ("", "none", "0"):
        levels = ()
    else:
        levels = tuple(float(x) for x in raw.split(",") if x.strip())
    if any(not 0.0 < x <= 1.0 for x in levels) or list(levels) != sorted(levels):
        raise ValueError(f"ADACACHE_LEVELS must be increasing fractions in (0, 1], got {levels}")
    hi = float(env.get("ADACACHE_HIGH_WATERMARK", d.high_watermark))
    lo = float(env.get("ADACACHE_LOW_WATERMARK", d.low_watermark))
    if not 0.0 < lo < hi <= 1.0:
        raise ValueError(f"need 0 < LOW_WATERMARK < HIGH_WATERMARK <= 1, got {lo}, {hi}")
    timing = _bool(env.get("ADACACHE_TIMING", "0"))
    return AdaCacheConfig(fmt, adaptive, levels, hi, lo, timing)


_CFG: Optional[AdaCacheConfig] = None


def get() -> AdaCacheConfig:
    """The process-wide config, read once and logged."""
    global _CFG
    if _CFG is None:
        _CFG = from_env()
        logger.warning(f"adacache config: {_CFG}")
    return _CFG


def reset() -> None:
    """Forget the cached config (tests only)."""
    global _CFG
    _CFG = None
