# adacache

Load-adaptive precision for the conversation states SGLang keeps in its cache
(CMU 11-868 project). All project code lives in this folder.

## Layout

| file | what it is |
|---|---|
| `config.py` | Step 1. Settings from `ADACACHE_*` environment variables, validated |
| `fp8_store.py` | Step 2. fp8 store for cached GDN states, drop-in for SGLang's int8 store |
| `tiered_store.py` | Step 3. Adaptive store: full precision, oldest states compressed under pressure |
| `hooks.py` | Functions SGLang's hook lines call |
| `tests/test_steps12.py` | CPU tests for Steps 1 and 2 |
| `tests/test_step3.py` | CPU tests for Step 3 |
| `tests/test_store_edges.py` | CPU tests of settings, fp8 math, hooks and store edge cases; known bugs are marked `@known_bug` |
| `tests/test_real_tree.py` | CPU tests of the stores under SGLang's own radix tree |
| `modal_run.py` | Modal runner: `--mode test` (CPU), `--exp step2`, `step3`, `step3b`, `step4` (all configs on one GPU, graded answer log-prob), `step5` (repeated park cycles, RQ2), `step8` (step5 + GPU timings, evictions by tier, bookkeeping checks, RQ2 by compression count) |
| `modal_deploy.py` | Deploys this branch's SGLang on Modal (Qwen3.5-0.8B, `--enable-adaptive-kv-precision`); `python adacache/modal_deploy.py` smoke-tests it |
| `step0_modal.py` | Step 0 / 0b runner (stock SGLang, kept for reproducibility) |
| `results/` | JSON output of every run |

## Settings

| variable | values | default |
|---|---|---|
| `ADACACHE_CKPT_FORMAT` | `int8`, `fp8` | `int8` (stock SGLang) |
| `ADACACHE_ADAPTIVE` | `0`, `1` | `0` (Step 3 store when `1`) |
| `ADACACHE_LEVELS` | increasing fractions, or `none` | `0.25,0.5,0.75` (last = cap before eviction) |
| `ADACACHE_TIMING` | `0`, `1` | `0` (Step 8: time compress/restore with a GPU sync, check bookkeeping) |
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
| `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py` | `_adacache_store_class()` picks the store (int8, fp8, adaptive); `_adacache_attach(self)` lets the adaptive store see slot alloc/free |
| `python/sglang/srt/mem_cache/unified_cache/components/mamba.py` | when a cached-state slot can't be had, evict up to 16 times (was once): freeing one compressed state frees 1 page, a new full-precision state needs 4 |
