"""Entry points that SGLang's hook lines call. Keep each one small."""
import logging

from . import config

logger = logging.getLogger("adacache")


def checkpoint_store_class(default_cls):
    """Called from MambaCheckpointPool.__init__: which store holds cached states.
    int8 (default) returns SGLang's own class unchanged."""
    fmt = config.get().ckpt_format
    if fmt == "int8":
        cls = default_cls
    elif fmt == "fp8":
        from .fp8_store import make_fp8_store_class
        cls = make_fp8_store_class(default_cls)
    else:
        raise ValueError(fmt)
    logger.warning(f"adacache: cached-state store = {fmt} ({cls.__name__})")
    return cls
