"""Adaptive KV precision: the least recently used part of the prefix cache is held
in FP8 under load, inside the BF16 pool, and restored to BF16 on a hit."""
