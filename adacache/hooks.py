"""Entry points that SGLang's hook lines call. Keep each one small."""
import logging

from . import config

logger = logging.getLogger("adacache")


def checkpoint_store_class(default_cls):
    """Called from MambaCheckpointPool.__init__: which store holds cached states.
      ADAPTIVE=0, int8 -> SGLang's own class (stock: compress every cached state)
      ADAPTIVE=0, fp8  -> Step 2 fp8 store (compress every cached state)
      ADAPTIVE=1       -> Step 3 store: full precision, compress oldest under load"""
    cfg = config.get()
    if cfg.adaptive:
        from .tiered_store import make_tiered_store_class
        cls = make_tiered_store_class(default_cls, cfg)
        desc = (f"adaptive, compressed format {cfg.ckpt_format}" if cfg.levels
                else "adaptive, never compresses (full-precision baseline)")
    elif cfg.ckpt_format == "fp8":
        from .fp8_store import make_fp8_store_class
        cls, desc = make_fp8_store_class(default_cls), "fp8"
    else:
        cls, desc = default_cls, "int8"
    logger.warning(f"adacache: cached-state store = {desc} ({cls.__name__})")
    return cls


def attach_checkpoint_pool(pool):
    """Called at the end of MambaCheckpointPool.__init__. Only the adaptive
    store needs to see slot alloc/free; the others leave the pool untouched."""
    from .tiered_store import attach_to_pool
    if getattr(pool.temporal, "FORMAT", "").startswith("adaptive"):
        attach_to_pool(pool)
