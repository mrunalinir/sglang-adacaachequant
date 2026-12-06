# CPU offload vs fp8 on GPU (NVIDIA A100-SXM4-40GB, torch 2.6.0+cu124)

## Part 1: cost per state (median ms, CUDA events, 20 warmup + 200 reps)

| states | fp8 on GPU restore | fp32 from CPU (pinned) | fp32 from CPU (pageable) | fp8 from CPU + dequant | fp8 compress | fp32 to CPU | fp8 to CPU | fp32 copy GB/s |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.1096 | 0.7997 | 1.177 | 0.3277 | 0.126 | 0.8448 | 0.3709 | 22.75 |
| 8 | 0.6779 | 5.8746 | 9.2107 | 2.4596 | 0.9636 | 5.9665 | 2.8656 | 24.78 |
| 32 | 2.6132 | 23.5988 | 44.0393 | 9.3164 | 3.6874 | 23.8649 | 10.5317 | 24.67 |

Bytes per state: fp32 19,537,920, fp8 5,529,600. Checks: {'fp8_cpu_equals_fp8_gpu': True, 'fp32_cpu_exact': True, 'fp8_rel_l2_error': 0.01925}

## Part 2: returning turns in ShareGPT sets 1-3 (Phase A, fp8all, served from cache)

| set | turns | prefix tokens p50 / max | fp8 on GPU total ms | fp32 from CPU total ms | fp8 from CPU total ms | host MiB fp32 / fp8 |
|---|---|---|---|---|---|---|
| 1 | 390 | 576 / 1856 | 42.7 | 311.9 | 127.8 | 7267 / 2057 |
| 2 | 416 | 512 / 1856 | 45.6 | 332.7 | 136.3 | 7751 / 2194 |
| 3 | 440 | 640 / 1856 | 48.2 | 351.9 | 144.2 | 8198 / 2320 |

Per state: fp8 on GPU 0.1096 ms, fp32 from CPU 0.7997 ms, fp8 from CPU 0.3277 ms per state.
