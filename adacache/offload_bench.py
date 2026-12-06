"""CPU offload vs fp8 on GPU for cached GDN states, on the same ShareGPT sets.

Question: when a cached GDN state would be evicted, is it better to keep it on the
GPU in fp8 (ours) or move it to CPU memory and copy it back when the chat returns?

Part 1, GPU (Modal, one A100-40GB): times, per conversation state of
Qwen3.5-0.8B (18 GDN layers x [16 heads, 128 d_v, 128 d_k] fp32 = 18 MiB, plus a
bf16 conv window [18, 6144, 3]):
  fp8_gpu      dequantize an fp8 state already on the GPU (our restore)
  fp32_cpu     copy the fp32 state CPU -> GPU (pinned memory, plain CPU offload)
  fp32_cpu_pg  same from pageable (non-pinned) memory
  fp8_cpu      copy the fp8 state CPU -> GPU (pinned) and dequantize (both combined)
plus the offload direction (GPU -> CPU) and fp8 compress, for batches of 1, 8, 32
states. CUDA events, 20 warmup + 200 timed reps, median and p90.

Part 2, local (no GPU): uses the committed Phase A replays of ShareGPT sets 1-3
(all 256 conversations per set, every turn). For every returning turn that was
served from the cache in A/fp8all, it adds up the cost of bringing the state back
under each option and the CPU memory each option would need to hold those states.
(Recompute vs restore was measured in-engine in Step 4: 45 ms vs 158 ms at 8.7K
tokens; ShareGPT turns are too short and the TTFT at 4 RPS too noisy to refit it.)

Commands (from the fork root):
  MODAL_PROFILE=srushtiv modal run adacache/offload_bench.py      # part 1, ~5 min
  python adacache/offload_bench.py report                         # part 2
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "offload"
FINAL = HERE / "results" / "final"

LAYERS, HEADS, DV, DK = 18, 16, 128, 128
CONV = (LAYERS, 6144, 3)
BATCHES = (1, 8, 32)
WARMUP, REPS = 20, 200


# ----------------------------------------------------------------- part 1 (GPU)
def bench(device="cuda", reps=REPS, warmup=WARMUP):
    import torch
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, "/root")
    from fp8_store import quantize_fp8, dequantize_fp8

    cuda = device == "cuda"
    gen = torch.Generator(device="cpu").manual_seed(0)

    def timer(fn):
        ts = []
        for i in range(warmup + reps):
            if cuda:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                a.record()
                fn()
                b.record()
                torch.cuda.synchronize()
                t = a.elapsed_time(b)
            else:
                import time
                t0 = time.perf_counter()
                fn()
                t = (time.perf_counter() - t0) * 1e3
            if i >= warmup:
                ts.append(t)
        ts.sort()
        return {"median_ms": round(statistics.median(ts), 4),
                "p90_ms": round(ts[int(0.9 * len(ts))], 4)}

    out = {"device": torch.cuda.get_device_name(0) if cuda else "cpu (dry run)",
           "torch": torch.__version__, "reps": reps, "warmup": warmup,
           "state_shape": [LAYERS, HEADS, DV, DK], "conv_shape": list(CONV), "batches": {}}
    for n in BATCHES:
        # state-like values: mostly small with a few large entries per row
        s = (torch.randn(n, LAYERS, HEADS, DV, DK, generator=gen) * 0.05)
        s = s * (1 + 20 * (torch.rand(s.shape, generator=gen) < 0.002))
        conv = torch.randn(n, *CONV, generator=gen).to(torch.bfloat16)
        g32, gconv = s.to(device), conv.to(device)
        q, sc = quantize_fp8(g32)
        pin = cuda
        h32 = torch.empty(g32.shape, dtype=torch.float32, pin_memory=pin)
        h32_pg = torch.empty(g32.shape, dtype=torch.float32)
        hq = torch.empty(q.shape, dtype=torch.int8, pin_memory=pin)
        hsc = torch.empty(sc.shape, dtype=sc.dtype, pin_memory=pin)
        hconv = torch.empty(gconv.shape, dtype=gconv.dtype, pin_memory=pin)
        h32.copy_(g32.cpu()); h32_pg.copy_(h32); hq.copy_(q.cpu()); hsc.copy_(sc.cpu())
        hconv.copy_(gconv.cpu())
        d32 = torch.empty_like(g32)
        dconv = torch.empty_like(gconv)
        dq, dsc = torch.empty_like(q), torch.empty_like(sc)
        nb = cuda

        def fp8_gpu():
            d32.copy_(dequantize_fp8(q, sc, torch.float32))

        def fp32_cpu():
            d32.copy_(h32, non_blocking=nb)
            dconv.copy_(hconv, non_blocking=nb)

        def fp32_cpu_pg():
            d32.copy_(h32_pg)
            dconv.copy_(hconv, non_blocking=nb)

        def fp8_cpu():
            dq.copy_(hq, non_blocking=nb)
            dsc.copy_(hsc, non_blocking=nb)
            dconv.copy_(hconv, non_blocking=nb)
            d32.copy_(dequantize_fp8(dq, dsc, torch.float32))

        def fp8_compress():
            quantize_fp8(g32)

        def off_fp32():
            h32.copy_(g32, non_blocking=nb)
            hconv.copy_(gconv, non_blocking=nb)

        def off_fp8():
            qq, ss = quantize_fp8(g32)
            hq.copy_(qq, non_blocking=nb)
            hsc.copy_(ss, non_blocking=nb)
            hconv.copy_(gconv, non_blocking=nb)

        # correctness: every restore path gives the same tensor as the reference
        fp8_gpu(); ref8 = d32.clone()
        fp8_cpu(); same8 = bool(torch.equal(d32, ref8))
        fp32_cpu(); same32 = bool(torch.equal(d32, g32))
        rel = float((ref8 - g32).norm() / g32.norm())
        row = {"restore": {k: timer(f) for k, f in (("fp8_gpu", fp8_gpu), ("fp32_cpu", fp32_cpu),
                                                     ("fp32_cpu_pg", fp32_cpu_pg),
                                                     ("fp8_cpu", fp8_cpu))},
               "offload": {k: timer(f) for k, f in (("fp8_compress", fp8_compress),
                                                     ("fp32_to_cpu", off_fp32),
                                                     ("fp8_to_cpu", off_fp8))},
               "bytes_per_state": {"fp32": 4 * LAYERS * HEADS * DV * DK + 2 * CONV[0] * CONV[1] * CONV[2],
                                   "fp8": LAYERS * HEADS * DV * DK + 4 * LAYERS * HEADS * DK
                                   + 2 * CONV[0] * CONV[1] * CONV[2]},
               "check": {"fp8_cpu_equals_fp8_gpu": same8, "fp32_cpu_exact": same32,
                         "fp8_rel_l2_error": round(rel, 5)}}
        mb = row["bytes_per_state"]["fp32"] * n / 2**20
        row["fp32_cpu_GBps"] = round(mb / 1024 / (row["restore"]["fp32_cpu"]["median_ms"] / 1e3), 2)
        out["batches"][str(n)] = row
        del g32, gconv, q, sc, d32, dq, dsc
        if cuda:
            torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------- part 2 (local)
def _jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def _fit(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def report():
    bj = json.loads((OUT / "bench.json").read_text())
    r1 = bj["batches"]["1"]["restore"]
    cost = {k: r1[k]["median_ms"] for k in ("fp8_gpu", "fp32_cpu", "fp8_cpu")}
    sets = {}
    for shard in (1, 2, 3):
        d = FINAL / f"shard{shard}" / "A"
        if not (d / "default_replay.jsonl").exists():
            continue
        hits = [r for r in _jsonl(d / "fp8all_replay.jsonl") if r.get("cached_tokens")]
        toks = [r["cached_tokens"] for r in hits]
        sets[shard] = {
            "returning_turns_from_cache": len(hits),
            "cached_prefix_tokens_p50": statistics.median(toks),
            "cached_prefix_tokens_max": max(toks),
            **{f"{k}_ms_total": round(v * len(hits), 1) for k, v in cost.items()},
            "host_MiB_needed_fp32": round(len(hits) * bj["batches"]["1"]["bytes_per_state"]["fp32"] / 2**20),
            "host_MiB_needed_fp8": round(len(hits) * bj["batches"]["1"]["bytes_per_state"]["fp8"] / 2**20),
        }

    L = [f"# CPU offload vs fp8 on GPU ({bj['device']}, torch {bj['torch']})", "",
         "## Part 1: cost per state (median ms, CUDA events, "
         f"{bj['warmup']} warmup + {bj['reps']} reps)", "",
         "| states | fp8 on GPU restore | fp32 from CPU (pinned) | fp32 from CPU (pageable) | "
         "fp8 from CPU + dequant | fp8 compress | fp32 to CPU | fp8 to CPU | fp32 copy GB/s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, row in bj["batches"].items():
        r, o = row["restore"], row["offload"]
        L.append(f"| {n} | {r['fp8_gpu']['median_ms']} | {r['fp32_cpu']['median_ms']} | "
                 f"{r['fp32_cpu_pg']['median_ms']} | {r['fp8_cpu']['median_ms']} | "
                 f"{o['fp8_compress']['median_ms']} | {o['fp32_to_cpu']['median_ms']} | "
                 f"{o['fp8_to_cpu']['median_ms']} | {row['fp32_cpu_GBps']} |")
    c = bj["batches"]["1"]
    L += ["", f"Bytes per state: fp32 {c['bytes_per_state']['fp32']:,}, fp8 {c['bytes_per_state']['fp8']:,}. "
          f"Checks: {c['check']}", "",
          "## Part 2: returning turns in ShareGPT sets 1-3 (Phase A, fp8all, served from cache)", "",
          "| set | turns | prefix tokens p50 / max | fp8 on GPU total ms | fp32 from CPU total ms | "
          "fp8 from CPU total ms | host MiB fp32 / fp8 |", "|---|---|---|---|---|---|---|"]
    for k, s in sets.items():
        L.append(f"| {k} | {s['returning_turns_from_cache']} | {s['cached_prefix_tokens_p50']:.0f} / "
                 f"{s['cached_prefix_tokens_max']} | {s['fp8_gpu_ms_total']} | "
                 f"{s['fp32_cpu_ms_total']} | {s['fp8_cpu_ms_total']} | "
                 f"{s['host_MiB_needed_fp32']} / {s['host_MiB_needed_fp8']} |")
    if len(sets) > 1:
        L += ["", f"Per state: fp8 on GPU {cost['fp8_gpu']} ms, fp32 from CPU {cost['fp32_cpu']} ms, "
              f"fp8 from CPU {cost['fp8_cpu']} ms per state."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "per_set.json").write_text(json.dumps(sets, indent=1))
    print("\n".join(L))
    print(f"\nwrote {OUT / 'report.md'}")


# ----------------------------------------------------------------- Modal wiring
if __name__ == "__main__" and len(sys.argv) > 1:
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "dryrun":       # CPU check of part 1 code paths, tiny reps
        print(json.dumps(bench("cpu", reps=2, warmup=1), indent=1))
    sys.exit(0)

import modal  # noqa: E402

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.6.0", "numpy")
         .add_local_file(HERE / "fp8_store.py", "/root/fp8_store.py"))
app = modal.App("adacache-offload", image=image)


@app.function(gpu="A100-40GB", timeout=1800)
def gpu_bench():
    import torch
    assert torch.cuda.is_available()
    return bench("cuda")


@app.local_entrypoint()
def main():
    res = gpu_bench.remote()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({n: r["restore"] for n, r in res["batches"].items()}, indent=1))
    print(f"wrote {OUT / 'bench.json'}; next: python adacache/offload_bench.py report")
