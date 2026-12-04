# adacache

Load-adaptive precision for the conversation states SGLang keeps in its cache
(CMU 11-868 project). All project code lives in this folder.

## Layout

| file | what it is |
|---|---|
| `config.py` | Step 1. Settings from `ADACACHE_*` environment variables, validated |
| `fp8_store.py` | Step 2. fp8 store for cached GDN states, drop-in for SGLang's int8 store |
| `hooks.py` | Functions SGLang's hook lines call |
| `tests/test_steps12.py` | CPU tests for Steps 1 and 2 |
| `modal_run.py` | Modal runner: `--mode test` (CPU) and the GPU server comparison |
| `step0_modal.py` | Step 0 / 0b runner (stock SGLang, kept for reproducibility) |
| `results/` | JSON output of every run |

## Settings

| variable | values | default |
|---|---|---|
| `ADACACHE_CKPT_FORMAT` | `int8`, `fp8` | `int8` (stock SGLang) |
| `ADACACHE_ADAPTIVE` | `0`, `1` | `0` (used from Step 3) |
| `ADACACHE_LEVELS` | increasing fractions | `0.25,0.5,0.75` |
| `ADACACHE_HIGH_WATERMARK` / `ADACACHE_LOW_WATERMARK` | 0 to 1 | `0.90` / `0.80` |

The format setting only matters with `--enable-int8-mamba-checkpoint` on.
With nothing set, behaviour is exactly stock SGLang.

## Hook lines in SGLang

SGLang builds the cache objects itself, inside its scheduler subprocesses, so
there is no outside place to swap them in. Each hook is a few lines marked
`# >>> adacache hook` and falls back to stock SGLang if `adacache` is not on
the Python path.

| SGLang file | hook |
|---|---|
| `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py` | `_adacache_store_class()` picks the cached-state store (int8 or fp8) |
