"""Run adacache on Modal: CPU tests, and the GPU server comparison.

Image: stock SGLang at the commit our fork is pinned to (0c0bbf2), built once
and cached. Our own changes are NOT baked into that build; they are added on
top when a container starts:
  * adacache/ (this folder) is mounted at /fork/adacache, on PYTHONPATH
  * the few SGLang files that carry an adacache hook line (HOOKED below) are
    copied over the installed SGLang files
So editing adacache/ or a hooked file never triggers the ~17 min rebuild.

Step 2 comparison. Data: synthetic prompts generated below (no dataset, no
split). Same workload as Step 0b: warm-up, 3 tracked 2-turn conversations
(A ~2.1K, B ~4.3K, C ~8.8K tokens at turn 2), 12 fillers in between.
  roomy : 64 state slots, nothing compressed       (reference replies)
  int8  : 8 active + 32 cached slots, int8          (stock SGLang store)
  fp8   : 8 active + 32 cached slots, fp8 (ours)    (ADACACHE_CKPT_FORMAT=fp8)

Commands (from the fork root):
  modal run adacache/modal_run.py --mode test      # CPU only, no GPU
  modal run adacache/modal_run.py                  # roomy, int8, fp8 in parallel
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
if modal.is_local():
    assert (FORK / "python" / "pyproject.toml").exists(), f"not the fork root: {FORK}"

SGLANG_REPO = "https://github.com/sgl-project/sglang.git"
SGLANG_SHA = "0c0bbf2e6d2c9bc9845e781b28692d456f33f773"   # our fork's base commit
HOOKED = ["sglang/srt/mem_cache/mamba_checkpoint_pool.py"]   # relative to python/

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
    .env({"PYTHONPATH": "/fork"})
    .add_local_dir(HERE, "/fork/adacache",
                   ignore=["**/__pycache__", "**/*.pyc", "results/**"])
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


CONFIGS = {   # name -> (server flags, extra env)
    "roomy": (["--max-mamba-cache-size", "64"], {}),
    "tight": (["--max-mamba-cache-size", "8"], {}),
    "int8": (["--max-mamba-cache-size", "8", "--enable-int8-mamba-checkpoint",
              "--int8-mamba-ckpt-size", "32"], {"ADACACHE_CKPT_FORMAT": "int8"}),
    "fp8": (["--max-mamba-cache-size", "8", "--enable-int8-mamba-checkpoint",
             "--int8-mamba-ckpt-size", "32"], {"ADACACHE_CKPT_FORMAT": "fp8"}),
}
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
    r = subprocess.run(["python", "-m", "adacache.tests.test_steps12"], cwd="/fork",
                       capture_output=True, text=True)
    print(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit("adacache tests FAILED")


@app.function(gpu="A100-40GB", volumes={"/hf": hf}, timeout=3600)
def run(name: str):
    install_hooks()
    flags, extra_env = CONFIGS[name]
    env = {**os.environ, **extra_env}
    logpath = f"/tmp/{name}.log"
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", MODEL,
           "--port", str(PORT), "--log-level", "info", *flags]
    print(" ".join(cmd), extra_env)
    out = {"config": name, "flags": flags, "env": extra_env, "turn2": {}}
    with open(logpath, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            wait_ready(proc)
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
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    lines = open(logpath).read().splitlines()
    out["adacache_log"] = sorted({l.split("adacache", 1)[1][:120] for l in lines if "adacache" in l})
    print(f"[{name}] adacache log lines: {out['adacache_log'] or 'NONE'}")
    errs = [l for l in lines if "Traceback" in l or "Error" in l]
    if errs:
        print(f"----- {name}: server errors -----\n" + "\n".join(errs[-20:]))
    hf.commit()
    return out


@app.local_entrypoint()
def main(mode: str = "run", configs: str = "roomy,int8,fp8"):
    if mode == "test":
        test.remote()
        return
    names = configs.split(",")
    results = {r["config"]: r for r in run.map(names)}
    ref = results.get("roomy")
    print("\n config  conv  prompt  cached  TTFT_ms  total_ms  reply==roomy")
    for name in names:
        for k, t in results[name]["turn2"].items():
            same = "-" if ref is None else str(t["reply"] == ref["turn2"][k]["reply"])
            print(f" {name:6} {k:>4} {t['prompt_tokens']:>7} {t['cached_tokens']:>7} "
                  f"{t['ttft_ms']:>8} {t['total_ms']:>9}  {same}")
    for name in names:
        print(f" {name:6} store: {results[name]['adacache_log'] or 'no adacache log line'}")
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    path = outdir / f"step2_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {path}")
