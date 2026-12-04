"""Run adacache on Modal: CPU tests, and the GPU server comparison.

Image: stock SGLang at the commit our fork is pinned to (0c0bbf2), built once
and cached. Our own changes are NOT baked into that build; they are added on
top when a container starts:
  * adacache/ (this folder) is mounted at /fork/adacache, on PYTHONPATH
  * the few SGLang files that carry an adacache hook line (HOOKED below) are
    copied over the installed SGLang files
So editing adacache/ or a hooked file never triggers the ~17 min rebuild.

Data: synthetic prompts generated below (no dataset, no split).

--exp step2: warm-up, 3 tracked 2-turn conversations (A ~2.1K, B ~4.3K,
  C ~8.8K tokens at turn 2), 12 fillers in between. Configs roomy, int8, fp8.
--exp step3: warm-up, then 8 conversations (~2.1K tokens) all park after
  turn 1, then all return for turn 2 in the same order (oldest first).
--exp step3b: same as step3, two variants, each on its own server:
  newest : ~2.1K tokens, return newest first (recent ones stay full precision)
  long   : ~8.7K tokens, return oldest first (recompute is slow enough to see)
  Configs roomy, full, adaptive.
--exp step4: every config runs in ONE container, one after another (fair
  latency), and quality is graded instead of exact-match: turn 2 asks for item 5
  of the conversation's document and is scored by the teacher-forced log-prob of
  the correct answer sentence (identical token ids in every config).
  Variants long_oldest and long_newest (8 x ~8.7K tokens).
  Configs roomy, full, adaptive, fp8all, int8all (stock SGLang int8).
--exp step5 (RQ2, repeated park cycles): N conversations (~8.7K tokens) take
  K=8 more turns each, round robin, so every conversation parks and comes back
  8 times. Each turn adds ~110 tokens (a short note, a question, its correct
  answer), enough to cross a 64-token state checkpoint, so a fresh state is
  stored every turn. A store that compresses every state re-rounds the
  conversation each time; error that builds up shows as dNLL growing with the
  cycle number. All configs on one GPU, graded like step4.
  active4: 4 conversations (the active set fits adaptive's full-precision share)
  active8: 8 conversations (heavier pressure)
  Configs roomy128 (reference, nothing compressed or evicted), full, adaptive,
  fp8all, int8all.
--exp step8: the step5 workload with ADACACHE_TIMING=1 (counters): GPU time to
  compress and to restore, evictions by tier, a bookkeeping check after every
  store change, and RQ2 by the number of times a conversation's state has been
  through compression (counted per conversation) instead of by cycle.
  Every cached-state store gets the same 32 pages (= stock int8 bytes):
  roomy    : 64 active slots, no separate store          (reference replies)
  full     : adaptive store, never compresses            (full precision, 8 states fit)
  adaptive : adaptive store, oldest 25/50/75% -> fp8     (ours)
  fp8all   : Step 2 store, every cached state fp8         (always compressed)

Commands (from the fork root):
  modal run adacache/modal_run.py --mode test                 # CPU only, no GPU
  modal run adacache/modal_run.py --exp step2
  modal run adacache/modal_run.py --exp step3
  modal run adacache/modal_run.py --exp step9       # team harness + ShareGPT-256, ~1 h
"""
import datetime
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent          # adacache/
FORK = HERE.parent
# project/load-adaptive-llm-serving. Only meaningful on the laptop: inside the
# container this file sits at /root/modal_run.py and the mounts already exist.
HARNESS = (FORK.parents[1] if modal.is_local() else Path("/")) / "load-adaptive-llm-serving"
if modal.is_local():
    assert (FORK / "python" / "pyproject.toml").exists(), f"not the fork root: {FORK}"
    assert (HARNESS / "data" / "ShareGPT_subset_256.json").exists(), (
        f"team harness not found at {HARNESS} (needed for the image mounts)")

SGLANG_REPO = "https://github.com/sgl-project/sglang.git"
SGLANG_SHA = "0c0bbf2e6d2c9bc9845e781b28692d456f33f773"   # our fork's base commit
HOOKED = ["sglang/srt/mem_cache/mamba_checkpoint_pool.py",       # relative to python/
          "sglang/srt/mem_cache/unified_cache/components/mamba.py"]

MODEL = "Qwen/Qwen3.5-0.8B"
PORT = 30000
PATH = "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "unzip", "build-essential", "cmake", "perl", "nasm",
                 "clang", "libclang-dev", "pkg-config", "libssl-dev", "zlib1g-dev",
                 "protobuf-compiler", "libprotobuf-dev", "libnuma1", "libnuma-dev")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": PATH, "SETUPTOOLS_SCM_PRETEND_VERSION": "1.0.0.dev0+adacache",
          "HF_HOME": "/hf", "CARGO_TERM_VERBOSE": "false", "CARGO_TERM_PROGRESS_WHEN": "never"})
    .run_commands(
        f"git init -q /sgl && cd /sgl && git remote add origin {SGLANG_REPO} "
        f"&& git fetch -q --depth 1 origin {SGLANG_SHA} && git checkout -q FETCH_HEAD",
        "pip install --upgrade pip setuptools-rust setuptools-scm",
        "cd /sgl/python && (pip install . > /tmp/build.log 2>&1 "
        "|| (grep -n -i -E 'error|failed' /tmp/build.log | tail -n 40; "
        "echo '----- last 120 lines -----'; tail -n 120 /tmp/build.log; exit 1))")
    .pip_install("aiohttp")
    .env({"PYTHONPATH": "/fork"})
    .add_local_dir(HERE, "/fork/adacache",
                   ignore=["**/__pycache__", "**/*.pyc", "results/**"])
    # team harness (load-adaptive-llm-serving, next to sglang-setup/) for step9
    .add_local_dir(HARNESS / "experiments", "/harness/experiments",
                   ignore=["results/**", "**/__pycache__", "**/*.pyc"])
    .add_local_file(HARNESS / "data" / "ShareGPT_subset_256.json",
                    "/harness/data/ShareGPT_subset_256.json")
)
for rel in HOOKED:
    image = image.add_local_file(FORK / "python" / rel, f"/fork/hooked/{rel}")

hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("adacache", image=image)


def install_hooks():
    """Copy our hooked SGLang files over the installed (stock) ones."""
    import importlib.util
    site = Path(importlib.util.find_spec("sglang").origin).parent.parent
    for rel in HOOKED:
        shutil.copyfile(f"/fork/hooked/{rel}", site / rel)
    print(f"adacache: installed {len(HOOKED)} hooked SGLang file(s) into {site}")


STORE = ["--max-mamba-cache-size", "8", "--enable-int8-mamba-checkpoint",
         "--int8-mamba-ckpt-size", "32"]
CONFIGS = {   # name -> (server flags, extra env)
    "roomy": (["--max-mamba-cache-size", "64"], {}),
    "tight": (["--max-mamba-cache-size", "8"], {}),
    "int8": (STORE, {"ADACACHE_CKPT_FORMAT": "int8"}),
    "fp8": (STORE, {"ADACACHE_CKPT_FORMAT": "fp8"}),
    "fp8all": (STORE, {"ADACACHE_CKPT_FORMAT": "fp8"}),
    "full": (STORE, {"ADACACHE_ADAPTIVE": "1", "ADACACHE_LEVELS": "none"}),
    "adaptive": (STORE, {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}),
    "int8all": (STORE, {"ADACACHE_CKPT_FORMAT": "int8"}),
    "roomy128": (["--max-mamba-cache-size", "128"], {}),
}
DEFAULT_CONFIGS = {"step2": "roomy,int8,fp8", "step3": "roomy,full,adaptive,fp8all",
                   "step3b": "roomy,full,adaptive",
                   "step4": "roomy,full,adaptive,fp8all,int8all",
                   "step5": "roomy128,full,adaptive,fp8all,int8all",
                   "step8": "roomy128,full,adaptive,fp8all,int8all"}
EXP_ENV = {"step8": {"ADACACHE_TIMING": "1"}}   # extra env for every config of an exp
VARIANTS = {"step2": {"": {}}, "step3": {"": {}},
            "step3b": {"newest": {"order": "newest", "facts": 80},
                       "long": {"order": "oldest", "facts": 320}},
            "step4": {"long_oldest": {"order": "oldest", "facts": 320},
                      "long_newest": {"order": "newest", "facts": 320}},
            "step5": {"active4": {"convs": 4, "cycles": 8, "facts": 320},
                      "active8": {"convs": 8, "cycles": 8, "facts": 320}}}
VARIANTS["step8"] = VARIANTS["step5"]
STEP3_CONVS = 8
TRACKED = {"A": 80, "B": 160, "C": 320}   # facts per document


def doc(i, n=80):
    facts = " ".join(
        f"Fact {i}-{j}: item {j} in set {i} has value {(i * 7919 + j * 104729) % 1000}."
        for j in range(n))
    return f"Document {i}. {facts}\n"


def generate(text, max_new=32):
    """Streamed request. Returns reply text, meta_info, TTFT (s), total (s)."""
    body = {"text": text, "stream": True,
            "sampling_params": {"max_new_tokens": max_new, "temperature": 0}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, last = None, None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            if ttft is None:
                ttft = time.perf_counter() - t0
            last = json.loads(payload)
    return last["text"], last["meta_info"], ttft, time.perf_counter() - t0


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out, time.perf_counter() - t0


def value(i, j):
    return (i * 7919 + j * 104729) % 1000


_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL)
    return _TOK


def enc(text):
    return tok().encode(text, add_special_tokens=False)


def step4_workload(name, out, tail, order="oldest", facts=320):
    """Turn 1 parks each conversation. Turn 2 = turn-1 ids + a FIXED answer + a
    new question + the correct answer sentence, all as token ids, so every
    config scores exactly the same tokens. One prefill (max 1 new token) both
    restores the parked state and scores the answer."""
    post({"text": "Warm-up. " + doc(99, 20) + "Summarize:",
          "sampling_params": {"max_new_tokens": 8, "temperature": 0}})
    convs = {}
    for c in range(1, STEP3_CONVS + 1):
        s = 200 + c
        t1 = enc(doc(s, facts) + f"Question: what is the value of item 3 in set {s}?\nAnswer:")
        post({"input_ids": t1, "sampling_params": {"max_new_tokens": 8, "temperature": 0}})
        q2 = enc(f" {value(s, 3)}.\nQuestion: and item 5 in set {s}?\nAnswer:")
        ref = enc(f" Item 5 in set {s} has value {value(s, 5)}.")
        convs[f"c{c}"] = (t1 + q2, ref)
    out["after_park"] = tail.new()
    keys = list(convs)
    for k in (reversed(keys) if order == "newest" else keys):
        ctx, ref = convs[k]
        tail.new()
        r, dt = post({"input_ids": ctx + ref, "return_logprob": True,
                      "logprob_start_len": len(ctx) - 1,
                      "sampling_params": {"max_new_tokens": 1, "temperature": 0}})
        m = r["meta_info"]
        lp = (m.get("input_token_logprobs") or [])[-len(ref):]
        ids_ok = [e[1] for e in lp] == ref
        vals = [e[0] for e in lp if e[0] is not None]
        nll = -sum(vals) / max(1, len(vals))
        full, comp = restores(tail.new())
        src = "compressed" if comp else ("full" if full else ("hit" if m.get("cached_tokens") else "miss"))
        out["turn2"][k] = {"prompt_tokens": m.get("prompt_tokens"),
                           "cached_tokens": m.get("cached_tokens"),
                           "prefill_ms": round(dt * 1000, 2), "restored_from": src,
                           "answer_nll": nll, "answer_tokens": len(vals), "ids_ok": ids_ok}
        print(f"[{name}] {k}: CACHED {m.get('cached_tokens')}, from {src}, "
              f"prefill {dt*1000:.1f} ms, answer NLL {nll:.5f} ({len(vals)} tok, ids_ok={ids_ok})")


def stop_server(proc):
    import signal
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue
    for _ in range(30):            # wait until the port is really closed
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            time.sleep(2)
        except Exception:
            break
    time.sleep(5)


def step5_workload(name, out, tail, convs=4, cycles=8, facts=320):
    """Repeated park cycles. Every turn is one scoring request: context + the
    correct answer, teacher-forced. Its finished state is cached and becomes the
    parked state the next turn of that conversation restores from."""
    post({"text": "Warm-up. " + doc(99, 20) + "Summarize:",
          "sampling_params": {"max_new_tokens": 8, "temperature": 0}})
    hist = {}
    for c in range(1, convs + 1):
        s = 300 + c
        t1 = enc(doc(s, facts) + f"Question: what is the value of item 3 in set {s}?\nAnswer:")
        post({"input_ids": t1, "sampling_params": {"max_new_tokens": 8, "temperature": 0}})
        hist[c] = t1 + enc(f" {value(s, 3)}.")
    out["after_park"] = tail.new()
    for k in range(1, cycles + 1):
        for c in range(1, convs + 1):
            s = 300 + c
            j = (k * 37 + c) % facts
            note = " ".join(f"Note {k}-{i}: item {i} in set {s}x has value {value(s + 500, k * 10 + i)}."
                            for i in range(6))
            ctx = hist[c] + enc(f"\n{note}\nQuestion: what is the value of item {j} in set {s}?\nAnswer:")
            ref = enc(f" Item {j} in set {s} has value {value(s, j)}.")
            tail.new()
            r, dt = post({"input_ids": ctx + ref, "return_logprob": True,
                          "logprob_start_len": len(ctx) - 1,
                          "sampling_params": {"max_new_tokens": 1, "temperature": 0}})
            m = r["meta_info"]
            lp = (m.get("input_token_logprobs") or [])[-len(ref):]
            vals = [e[0] for e in lp if e[0] is not None]
            lines = tail.new()
            full, comp = restores(lines)
            r_ms, d_ms, d_n = timings(lines)
            src = "compressed" if comp else ("full" if full else ("hit" if m.get("cached_tokens") else "miss"))
            out["turn2"][f"c{c}/k{k}"] = {
                "restore_ms": round(r_ms, 3), "compress_ms": round(d_ms, 3), "compressed_n": d_n,
                "conv": c, "cycle": k, "prompt_tokens": m.get("prompt_tokens"),
                "cached_tokens": m.get("cached_tokens"), "prefill_ms": round(dt * 1000, 2),
                "restored_from": src, "answer_nll": -sum(vals) / max(1, len(vals)),
                "answer_tokens": len(vals), "ids_ok": [e[1] for e in lp] == ref}
            hist[c] = ctx + ref
        row = [t for t in out["turn2"].values() if t["cycle"] == k]
        print(f"[{name}] cycle {k}: from " + ", ".join(
            f"{x} {sum(1 for t in row if t['restored_from'] == x)}"
            for x in ("full", "compressed", "hit", "miss")))


def wait_ready(proc, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError("server not ready")


@app.function(timeout=900)
def test():
    install_hooks()
    failed = []
    for mod in ("adacache.tests.test_steps12", "adacache.tests.test_step3"):
        r = subprocess.run(["python", "-m", mod], cwd="/fork", capture_output=True, text=True)
        print(f"===== {mod} =====")
        print("\n".join(l for l in (r.stdout + r.stderr).splitlines()
                        if not l.startswith("adacache")))
        if r.returncode:
            failed.append(mod)
    if failed:
        raise SystemExit(f"adacache tests FAILED: {failed}")


class LogTail:
    """New adacache lines in the server log since the last call."""

    def __init__(self, path):
        self.path, self.pos = path, 0

    def new(self):
        time.sleep(0.3)
        with open(self.path) as f:
            f.seek(self.pos)
            text = f.read()
            self.pos = f.tell()
        return [l[l.index("adacache"):] for l in text.splitlines() if "adacache" in l]


def restores(lines):
    full = comp = 0
    for l in lines:
        if "adacache: restore" in l:
            full += int(l.split("full=")[1].split()[0])
            comp += int(l.split("compressed=")[1].split()[0])
    return full, comp


def _ms(l):
    return float(l.split(" in ")[1].split(" ms")[0]) if " in " in l and " ms" in l else 0.0


def timings(lines):
    """Restore ms and compress ms (and states compressed) in these log lines."""
    rest = sum(_ms(l) for l in lines if "adacache: restore" in l)
    comp = [l for l in lines if "adacache: compressed" in l]
    n = sum(int(l.split("compressed ")[1].split()[0]) for l in comp)
    return rest, sum(_ms(l) for l in comp), n


def step2_workload(name, out, tail):
    generate("Warm-up. " + doc(99, 20) + "Summarize:")
    first = {}
    for k, n in TRACKED.items():
        t1 = doc(100 + n, n) + f"Question: what is the value of item 3 in set {100 + n}?\nAnswer:"
        reply, m, ttft, _ = generate(t1)
        first[k] = (t1, reply)
    for i in range(1, 13):
        generate(doc(i) + "Summarize in one line:")
    for k, n in TRACKED.items():
        t1, reply1 = first[k]
        t2 = t1 + reply1 + f"\nQuestion: and item 5 in set {100 + n}?\nAnswer:"
        reply, m, ttft, tot = generate(t2)
        out["turn2"][k] = {"prompt_tokens": m.get("prompt_tokens"),
                           "cached_tokens": m.get("cached_tokens"),
                           "ttft_ms": round(ttft * 1000, 2),
                           "total_ms": round(tot * 1000, 2), "reply": reply}
        print(f"[{name}] {k} turn 2: prompt {m.get('prompt_tokens')}, CACHED "
              f"{m.get('cached_tokens')}, TTFT {ttft*1000:.1f} ms")


def step3_workload(name, out, tail, order="oldest", facts=80):
    generate("Warm-up. " + doc(99, 20) + "Summarize:")
    first = {}
    for c in range(1, STEP3_CONVS + 1):
        k = f"c{c}"
        t1 = doc(200 + c, facts) + f"Question: what is the value of item 3 in set {200 + c}?\nAnswer:"
        reply, m, ttft, _ = generate(t1)
        first[k] = (t1, reply)
    out["after_park"] = tail.new()
    returns = range(1, STEP3_CONVS + 1)
    for c in (reversed(returns) if order == "newest" else returns):
        k = f"c{c}"
        t1, reply1 = first[k]
        t2 = t1 + reply1 + f"\nQuestion: and item 5 in set {200 + c}?\nAnswer:"
        tail.new()
        reply, m, ttft, tot = generate(t2)
        full, comp = restores(tail.new())
        src = "compressed" if comp else ("full" if full else ("hit" if m.get("cached_tokens") else "miss"))
        out["turn2"][k] = {"prompt_tokens": m.get("prompt_tokens"),
                           "cached_tokens": m.get("cached_tokens"),
                           "ttft_ms": round(ttft * 1000, 2),
                           "total_ms": round(tot * 1000, 2), "restored_from": src,
                           "reply": reply}
        print(f"[{name}] {k} turn 2: CACHED {m.get('cached_tokens')}, from {src}, "
              f"TTFT {ttft*1000:.1f} ms")


WORKLOADS = {"step2": step2_workload, "step3": step3_workload, "step3b": step3_workload,
             "step4": step4_workload, "step5": step5_workload, "step8": step5_workload}


@app.function(gpu="A100-40GB", volumes={"/hf": hf}, timeout=3600)
def run(job):
    install_hooks()
    return serve_and_run(*job)


@app.function(gpu="A100-40GB", volumes={"/hf": hf}, timeout=5400)
def run_seq(job):
    """Several configs in ONE container, one after another (same GPU, fair latency)."""
    exp, names, variant = job
    install_hooks()
    return [serve_and_run(exp, n, variant) for n in names]


def serve_and_run(exp, name, variant):
    flags, extra_env = CONFIGS[name]
    extra_env = {**extra_env, **EXP_ENV.get(exp, {})}
    env = {**os.environ, **extra_env}
    logpath = f"/tmp/{name}.log"
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", MODEL,
           "--port", str(PORT), "--log-level", "info", *flags]
    print(" ".join(cmd), extra_env)
    out = {"exp": exp, "config": name, "variant": variant, "flags": flags, "env": extra_env,
           "turn2": {}}
    with open(logpath, "w") as log:
        # own process group, so stopping it also stops SGLang's scheduler and
        # detokenizer children and frees the GPU before the next config starts
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            wait_ready(proc)
            tail = LogTail(logpath)
            tail.new()
            WORKLOADS[exp](name, out, tail, **VARIANTS[exp][variant])
        finally:
            stop_server(proc)
    lines = open(logpath).read().splitlines()
    ada = [l[l.index("adacache"):] for l in lines if "adacache" in l]
    out["adacache_log"] = ada
    out["store"] = next((l for l in ada if "cached-state store" in l), None)
    name = f"{name}/{variant}" if variant else name
    print(f"[{name}] store: {out['store'] or 'none (stock SGLang path)'}")
    shown = [l for l in ada if any(w in l for w in ("level ", "compressed ", "at cap", "adaptive store"))
             and "adacache: stats" not in l]
    for l in shown[:12] + (["..."] if len(shown) > 12 else []):
        print(f"[{name}]   {l[:160]}")
    st = [l for l in ada if "adacache: stats" in l]
    if st:
        print(f"[{name}]   final {st[-1][:400]}")
    errs = [l for l in lines if "Traceback" in l or "Error" in l]
    if errs:
        print(f"----- {name}: server errors -----\n" + "\n".join(errs[-20:]))
    hf.commit()
    return out



# ============================== Step 9 ======================================
# End-to-end on the team's data and harness (load-adaptive-llm-serving):
#   data    data/ShareGPT_subset_256.json: 256 conversations (length-stratified
#           from ShareGPT V3), every turn used (923 requests).
#   load    experiments/hicache_sharegpt_4rps.py, run unchanged: multi-turn
#           replay with the dataset's own replies as history, Poisson 4 RPS,
#           max 32 in flight, seed 42, greedy, ignore_eos, file order.
#   quality the same scoring as experiments/quality.py (logprobs of the
#           ShareGPT reply, top-20, turns <= 8192 tokens, KL vs the reference),
#           but visited turn by turn across all 256 conversations, so each
#           conversation is parked while the other 255 run and comes back
#           through the cache (restored, compressed or recomputed).
# All configs run one after another on ONE A100 with the same commit, model
# revision, dtype and server flags as the team baselines.
REV = "2fc06364715b967f1860aea9cf38778875588b17"
COMMON9 = ["--revision", REV, "--dtype", "bfloat16", "--enable-metrics", "--enable-cache-report"]
TIGHT9 = ["--mem-fraction-static", "0.75"]
STORE9 = COMMON9 + TIGHT9 + ["--max-mamba-cache-size", "80", "--enable-int8-mamba-checkpoint",
                             "--int8-mamba-ckpt-size", "256"]
CONFIGS9 = {   # same state memory for stock / int8all / fp8all / adaptive:
    # 144 fp32 slots = 80 fp32 slots + 256 one-byte pages (= 64 fp32 states)
    "default": (COMMON9, {}),                                  # team baseline 1 flags, reference
    "stock": (COMMON9 + TIGHT9 + ["--max-mamba-cache-size", "144"], {}),   # evict + recompute
    "int8all": (STORE9, {"ADACACHE_CKPT_FORMAT": "int8"}),     # SGLang int8 checkpoints
    "fp8all": (STORE9, {"ADACACHE_CKPT_FORMAT": "fp8"}),
    "adaptive": (STORE9, {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}),
}
COMPRESSED_STORE9 = ("int8all", "fp8all")
results_vol = modal.Volume.from_name("adacache-results", create_if_missing=True)


def quality_items():
    """Tokenized turns, same selection as experiments/quality.py collect."""
    import sys
    sys.path.insert(0, "/harness/experiments")
    import quality as Q
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    convs = {}
    for conv_id, turn, history, reply in Q.chat_turns(Path("/harness/data/ShareGPT_subset_256.json")):
        full = Q.token_ids(tok, history + [{"role": "assistant", "content": reply}])
        start = Q.reply_start(Q.token_ids(tok, history, add_generation_prompt=True), full)
        if start == len(full) or len(full) > Q.MAX_TOKENS:
            continue
        convs.setdefault(conv_id, []).append((turn, full, start))
    order = []           # turn by turn across conversations (file order)
    depth = max(len(v) for v in convs.values())
    for k in range(depth):
        for conv_id, items in convs.items():
            if k < len(items):
                order.append((conv_id,) + items[k])
    return order


def quality_pass(name, tail, items, ref):
    import sys
    sys.path.insert(0, "/harness/experiments")
    import quality as Q
    one = {"max_new_tokens": 1, "temperature": 0}
    recs, keep = [], {}
    for i, (conv_id, turn, full, start) in enumerate(items):
        tail.new()
        h, _ = post({"input_ids": full[:start], "sampling_params": one})   # the return: restore / recompute
        full_n, comp_n = restores(tail.new())
        r, _ = post({"input_ids": full, "sampling_params": one, "return_logprob": True,
                     "logprob_start_len": start, "top_logprobs_num": Q.TOP_K})
        m = r["meta_info"]
        pairs = [(lp, top) for lp, top in zip(m["input_token_logprobs"], m["input_top_logprobs"])
                 if lp[0] is not None and top]
        lps = [lp[0] for lp, _ in pairs]
        top = [{t[1]: t[0] for t in tp} for _, tp in pairs]
        ids = [lp[1] for lp, _ in pairs]
        cached = h["meta_info"].get("cached_tokens") or 0
        if comp_n:
            src = "compressed"
        elif full_n:
            src = "full"
        elif cached:
            src = "compressed" if name in COMPRESSED_STORE9 else "hit"
        else:
            src = "miss"
        rec = {"conv_id": conv_id, "turn": turn, "tokens": len(lps), "nll_sum": -sum(lps),
               "history_cached": cached, "history_tokens": start, "restored_from": src}
        if ref is not None:
            rr = ref.get((conv_id, turn))
            if rr and rr["ids"] == ids:
                kls = [Q.kl_topk(a, b) for a, b in zip(rr["top"], top)]
                rec["kl_sum"] = sum(kls)
                rec["kl_n"] = len(kls)
        else:
            keep[(conv_id, turn)] = {"ids": ids, "top": top}
        recs.append(rec)
        if (i + 1) % 200 == 0:
            print(f"[{name}] quality {i + 1}/{len(items)}")
    return recs, keep


def adacache_counts(lines):
    full, comp = restores(lines)
    return {"restored_full": full, "restored_compressed": comp,
            "compressions": sum(int(l.split("compressed ")[1].split()[0])
                                for l in lines if "adacache: compressed" in l),
            "at_cap_evictions": sum(1 for l in lines if "at cap" in l)}


@app.function(gpu="A100-40GB", volumes={"/hf": hf, "/results": results_vol}, timeout=6 * 3600)
def run_step9(names, run_id):
    import signal
    install_hooks()
    items = quality_items()
    print(f"step9: {len(items)} quality turns from {len({i[0] for i in items})} conversations; "
          f"configs {names}")
    outdir = Path("/results") / run_id
    outdir.mkdir(parents=True, exist_ok=True)
    summary, ref = {}, None
    for name in names:
        flags, extra_env = CONFIGS9[name]
        env = {**os.environ, **extra_env}
        logpath = outdir / f"{name}_server.log"
        cmd = ["python", "-m", "sglang.launch_server", "--model-path", MODEL,
               "--port", str(PORT), "--log-level", "info", *flags]
        print(" ".join(cmd), extra_env)
        out = {"config": name, "flags": flags, "env": extra_env}
        with open(logpath, "w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
            try:
                wait_ready(proc)
                tail = LogTail(str(logpath))
                tail.new()
                # 1. load: the team replay, unchanged
                rp = subprocess.run(
                    ["python", "-u", "experiments/hicache_sharegpt_4rps.py", "run",
                     "--endpoint", f"http://127.0.0.1:{PORT}", "--model", MODEL,
                     "--out", str(outdir / f"{name}_replay.jsonl")],
                    cwd="/harness", capture_output=True, text=True)
                print(rp.stdout[-3000:] + rp.stderr[-2000:])
                out["replay_stdout"] = rp.stdout
                out["replay_adacache"] = adacache_counts(tail.new())
                # 2. empty the cache, then the quality pass
                urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/flush_cache", method="POST"), timeout=120)
                time.sleep(3)
                tail.new()
                recs, keep = quality_pass(name, tail, items, ref)
                out["quality_adacache"] = adacache_counts(tail.new())
                if ref is None:
                    ref = keep
                (outdir / f"{name}_quality.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in recs) + "\n")
            finally:
                stop_server(proc)
        lines = open(logpath).read().splitlines()
        out["errors"] = [l for l in lines if "Traceback" in l or "Error" in l][-20:]
        out["store"] = next((l[l.index("adacache"):] for l in lines if "cached-state store" in l), None)
        summary[name] = out
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
        results_vol.commit()
        hf.commit()
    files = {}
    for f in sorted(outdir.iterdir()):
        if not f.name.endswith("_server.log"):
            files[f.name] = f.read_text()
    return summary, files


def step9_report(summary, files, names):
    def pct(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")

    print("\n===== Step 9: replay (team harness, ShareGPT-256, 4 RPS, max 32 in flight) =====")
    print(" config     reqs  err  TTFT p50/p90/p99 s (all)      TTFT p50/p90 s (returning)  "
          "TPOT p50 ms  out tok/s  prefix hit")
    for n in names:
        recs = [json.loads(l) for l in files.get(f"{n}_replay.jsonl", "").splitlines() if l.strip()]
        ok = [r for r in recs if "error" not in r and r.get("ttft") is not None]
        if not ok:
            print(f" {n:9} no records")
            continue
        tt = [r["ttft"] for r in ok]
        ret = [r["ttft"] for r in ok if r["turn"] > 0]
        tp = [r["tpot"] for r in ok if r.get("tpot")]
        wall = max(r["sent_at"] + r["latency"] for r in ok) - min(r["sent_at"] for r in ok)
        out_tok = sum(r.get("completion_tokens") or 0 for r in ok)
        prompt = sum(r.get("prompt_tokens") or 0 for r in ok)
        cached = sum(r.get("cached_tokens") or 0 for r in ok)
        print(f" {n:9} {len(recs):5} {len(recs) - len(ok):4}  "
              f"{pct(tt, 50):.3f}/{pct(tt, 90):.3f}/{pct(tt, 99):.3f}          "
              f"{pct(ret, 50):.3f}/{pct(ret, 90):.3f}                "
              f"{1000 * pct(tp, 50):7.2f}  {out_tok / wall:9.0f}  {cached / max(1, prompt):9.1%}")
        if summary[n].get("replay_adacache", {}).get("restored_full", 0) + \
                summary[n].get("replay_adacache", {}).get("restored_compressed", 0):
            print(f"           store during replay: {summary[n]['replay_adacache']}")
    print("\n===== Step 9: quality (reply logprobs, KL vs default; turns > 0 are returning) =====")
    print(" config     turns  PPL all   KL all     returning: n   PPL      KL       "
          "restored from (returning)")
    import math
    for n in names:
        recs = [json.loads(l) for l in files.get(f"{n}_quality.jsonl", "").splitlines() if l.strip()]
        if not recs:
            continue
        def ppl(rs):
            t = sum(r["tokens"] for r in rs)
            return math.exp(sum(r["nll_sum"] for r in rs) / max(1, t))
        def kl(rs):
            n_ = sum(r.get("kl_n", 0) for r in rs)
            return sum(r.get("kl_sum", 0) for r in rs) / n_ if n_ else float("nan")
        ret = [r for r in recs if r["turn"] > 0]
        src = {}
        for r in ret:
            src[r["restored_from"]] = src.get(r["restored_from"], 0) + 1
        print(f" {n:9} {len(recs):6}  {ppl(recs):7.4f}  {kl(recs):.6f}   {len(ret):5}  "
              f"{ppl(ret):7.4f}  {kl(ret):.6f}  {src}")
        by = {}
        for r in ret:
            by.setdefault(r["restored_from"], []).append(r)
        if len(by) > 1 or n != names[0]:
            print("            KL by source: " + ", ".join(
                f"{k} {kl(v):.6f} (n={len(v)})" for k, v in sorted(by.items())))
        if summary[n].get("quality_adacache"):
            print(f"            store during quality pass: {summary[n]['quality_adacache']}")
        if summary[n].get("errors"):
            print(f"            server errors: {summary[n]['errors'][-3:]}")


@app.local_entrypoint()
def main(mode: str = "run", exp: str = "step2", configs: str = ""):
    if mode == "test":
        test.remote()
        return
    if exp == "step9":
        names = (configs or "default,stock,int8all,fp8all,adaptive").split(",")
        assert names[0] == "default", "the first config is the KL reference and must be default"
        run_id = f"step9_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        print(f"{run_id}: configs {names}; data ShareGPT_subset_256.json (all 256 conversations)")
        summary, files = run_step9.remote(names, run_id)
        outdir = HERE / "results" / run_id
        outdir.mkdir(parents=True, exist_ok=True)
        for fname, text in files.items():
            (outdir / fname).write_text(text)
        step9_report(summary, files, names)
        print(f"\nsaved {outdir}  (server logs stay on the Modal volume adacache-results/{run_id})")
        return
    names = (configs or DEFAULT_CONFIGS[exp]).split(",")
    results = {}
    if exp in ("step4", "step5", "step8"):
        outs = [r for batch in run_seq.map([(exp, names, v) for v in VARIANTS[exp]]) for r in batch]
    else:
        outs = list(run.map([(exp, n, v) for v in VARIANTS[exp] for n in names]))
    for r in outs:
        results[f"{r['config']}/{r['variant']}" if r["variant"] else r["config"]] = r
    if exp in ("step4", "step5", "step8"):
        {"step4": step4_summary, "step5": step5_summary,
         "step8": step8_summary}[exp](results, names)
        save(exp, results)
        return
    for v in VARIANTS[exp]:
        key = (lambda n: f"{n}/{v}") if v else (lambda n: n)
        ref = results.get(key("roomy"))
        if v:
            print(f"\n===== variant {v}: {VARIANTS[exp][v]} =====")
        print("\n config    conv  prompt  cached  from        TTFT_ms  total_ms  reply==roomy")
        for name in names:
            for k, t in results[key(name)]["turn2"].items():
                same = "-" if ref is None else str(t["reply"] == ref["turn2"][k]["reply"])
                print(f" {name:8} {k:>4} {t['prompt_tokens']:>7} {t['cached_tokens']:>7}  "
                      f"{t.get('restored_from', '-'):10} {t['ttft_ms']:>8} {t['total_ms']:>9}  {same}")
        print()
        for name in names:
            r = results[key(name)]
            t2 = r["turn2"].values()
            hits = sum(1 for t in t2 if t["cached_tokens"])
            comp = sum(1 for t in t2 if t.get("restored_from") == "compressed")
            fullp = sum(1 for t in t2 if t.get("restored_from") == "full")
            same = "-" if ref is None else sum(
                t["reply"] == ref["turn2"][k]["reply"] for k, t in r["turn2"].items())
            ttft = sorted(t["ttft_ms"] for t in t2)
            print(f" {name:8} hits {hits}/{len(ttft)}  from full {fullp}  from compressed {comp}  "
                  f"median TTFT {ttft[len(ttft) // 2]} ms  replies==roomy {same}")
    save(exp, results)


def save(exp, results):
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    path = outdir / f"{exp}_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {path}")


def step5_summary(results, names, variants=None):
    ref_name = names[0]
    for v, spec in (variants or VARIANTS["step5"]).items():
        ref = results[f"{ref_name}/{v}"]["turn2"]
        K = spec["cycles"]
        print(f"\n===== variant {v}: {spec} (all configs on one GPU, reference {ref_name}) =====")
        print("\n mean |dNLL| vs reference, by park cycle (nats per answer token)")
        print(" config   " + "".join(f"   k{k:<5}" for k in range(1, K + 1)) + "   all     slope/cycle")
        for n in names:
            t2 = results[f"{n}/{v}"]["turn2"]
            by_k = [[abs(t["answer_nll"] - ref[key]["answer_nll"])
                     for key, t in t2.items() if t["cycle"] == k] for k in range(1, K + 1)]
            means = [sum(x) / len(x) for x in by_k]
            allv = [d for x in by_k for d in x]
            ks = list(range(1, K + 1))
            mk, mm = sum(ks) / K, sum(means) / K
            slope = sum((a - mk) * (b - mm) for a, b in zip(ks, means)) / sum((a - mk) ** 2 for a in ks)
            print(f" {n:8} " + "".join(f" {m:8.5f}" for m in means)
                  + f" {sum(allv) / len(allv):8.5f}   {slope:+.6f}")
        print("\n mean signed dNLL (positive = less confident in the correct answer)")
        for n in names:
            t2 = results[f"{n}/{v}"]["turn2"]
            d = [t["answer_nll"] - ref[key]["answer_nll"] for key, t in t2.items()]
            print(f" {n:8} {sum(d) / len(d):+.5f}   (n={len(d)})")
        print("\n where each turn's parked state came from, and latency")
        for n in names:
            t2 = list(results[f"{n}/{v}"]["turn2"].values())
            cnt = {x: sum(1 for t in t2 if t["restored_from"] == x) for x in ("full", "compressed", "hit", "miss")}
            pf = sorted(t["prefill_ms"] for t in t2)
            ok = all(t["ids_ok"] for t in t2)
            print(f" {n:8} {cnt}  median prefill {pf[len(pf) // 2]} ms  ids_ok {ok}")


ALWAYS_COMPRESSED = ("fp8all", "int8all", "fp8", "int8")   # stock store path: every hit is compressed


def roundings(name, t2):
    """Per turn: how many times this conversation's state has been through
    compression so far (restored from a compressed copy). A recompute (miss)
    starts the conversation over from exact tokens, so it resets to 0."""
    rounds, out = {}, {}
    for key in sorted(t2, key=lambda k: (t2[k]["cycle"], t2[k]["conv"])):
        t = t2[key]
        c = t["conv"]
        src = t["restored_from"]
        if src == "miss":
            rounds[c] = 0
        elif src == "compressed" or (src == "hit" and name in ALWAYS_COMPRESSED):
            rounds[c] = rounds.get(c, 0) + 1
        out[key] = rounds.get(c, 0)
    return out


def last_stats(r):
    for l in reversed(r.get("adacache_log", [])):
        if "adacache: stats " in l:
            return json.loads(l.split("adacache: stats ", 1)[1].split(" | ")[0])
    return None


def step8_summary(results, names):
    step5_summary(results, names, variants=VARIANTS["step8"])
    ref_name = names[0]
    for v in VARIANTS["step8"]:
        ref = results[f"{ref_name}/{v}"]["turn2"]
        print(f"\n===== variant {v}: counters =====")
        print("\n RQ2 by times through compression: mean |dNLL| (count)")
        rows = {}
        for n in names:
            t2 = results[f"{n}/{v}"]["turn2"]
            rk = roundings(n, t2)
            by = {}
            for key, t in t2.items():
                by.setdefault(rk[key], []).append(abs(t["answer_nll"] - ref[key]["answer_nll"]))
            rows[n] = by
        mx = max(k for by in rows.values() for k in by)
        print(" config   " + "".join(f"     r{k:<6}" for k in range(mx + 1)))
        for n, by in rows.items():
            cells = [f" {sum(by[k]) / len(by[k]):.5f}({len(by[k]):>2})" if k in by else " " * 12
                     for k in range(mx + 1)]
            print(f" {n:8} " + "".join(cells))
        print("\n GPU time and evictions (adaptive store, ADACACHE_TIMING=1)")
        for n in names:
            r = results[f"{n}/{v}"]
            st = last_stats(r)
            if not st:
                continue
            rf = st.get("restore_ms_full", 0) / max(1, st.get("restore_events_full", 0))
            rc = st.get("restore_ms_compressed", 0) / max(1, st.get("restore_events_compressed", 0))
            dc = st.get("demote_ms", 0) / max(1, st.get("demoted", 0))
            seen = sum(1 for t in r["turn2"].values() if t["restored_from"] in ("full", "compressed"))
            ok = "OK" if seen == st.get("restores") else f"MISMATCH (client {seen})"
            print(f" {n:8} restore full {rf:.2f} ms x{st.get('restore_events_full', 0)}, "
                  f"restore compressed {rc:.2f} ms x{st.get('restore_events_compressed', 0)}, "
                  f"compress {dc:.2f} ms/state x{st.get('demoted', 0)}, "
                  f"evicted full {st.get('released_hi', 0)} / compressed {st.get('released_lo', 0)}, "
                  f"stored {st.get('stored', 0)}, restores {st.get('restores', 0)} [{ok}]")


def step4_summary(results, names):
    for v in VARIANTS["step4"]:
        ref = results[f"roomy/{v}"]["turn2"]
        print(f"\n===== variant {v}: {VARIANTS['step4'][v]} (all configs on one GPU) =====")
        print("\n config    conv  cached  from        prefill_ms  answer_NLL  dNLL_vs_roomy")
        for n in names:
            for k, t in results[f"{n}/{v}"]["turn2"].items():
                d = t["answer_nll"] - ref[k]["answer_nll"]
                print(f" {n:8} {k:>4} {t['cached_tokens']:>7}  {t['restored_from']:10} "
                      f"{t['prefill_ms']:>10}  {t['answer_nll']:>10.5f}  {d:>+13.5f}")
        print()
        for n in names:
            t2 = results[f"{n}/{v}"]["turn2"]
            d = [abs(t["answer_nll"] - ref[k]["answer_nll"]) for k, t in t2.items()]
            hits = sum(1 for t in t2.values() if t["cached_tokens"])
            fullp = sum(1 for t in t2.values() if t["restored_from"] == "full")
            comp = sum(1 for t in t2.values() if t["restored_from"] == "compressed")
            pf = sorted(t["prefill_ms"] for t in t2.values())
            ok = all(t["ids_ok"] for t in t2.values())
            print(f" {n:8} hits {hits}/{len(pf)} (full {fullp}, compressed {comp})  "
                  f"median prefill {pf[len(pf) // 2]} ms  "
                  f"mean |dNLL| {sum(d) / len(d):.5f}  max |dNLL| {max(d):.5f}  ids_ok {ok}")
