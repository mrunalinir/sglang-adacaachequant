"""Step 0b on the team fork: time and compare a returning conversation (no code changes).

Modal builds THIS fork from source (python/ + rust/) into the image.

Data: synthetic prompts generated below (no dataset, no split). Per config:
3 tracked conversations of different lengths (A ~1.75K, B ~3.5K, C ~7K tokens,
2 turns each) + 12 filler conversations (~1.75K each). Mechanism check, not a
reported result.

Order per config: warm-up, A/B/C turn 1, 12 fillers, A/B/C turn 2.
For each turn 2 it records: tokens served from cache, time to first token
(TTFT, includes prefill or restore), total time, and the greedy reply text.
The local side compares each reply to the roomy reply for the same conversation
and writes adacache/results/step0b_<time>.json.

  roomy : 64 state slots                      -> hit, short TTFT
  tight : 8 state slots (stock)               -> evicted, full recompute
  int8  : 8 active + 32 int8 cached slots     -> kept in int8, restored

Commands (from the fork root):
  modal run adacache/step0_modal.py --mode check
  modal run adacache/step0_modal.py                     # all three, in parallel
"""
import datetime
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

FORK = Path(__file__).resolve().parents[1]
# This file also runs inside the container (as /root/step0_modal.py), where the
# fork path does not exist; only check it on the laptop.
if modal.is_local():
    assert (FORK / "python" / "pyproject.toml").exists(), f"not the fork root: {FORK}"

MODEL = "Qwen/Qwen3.5-0.8B"
PORT = 30000
IGNORE = ["**/.git", "**/__pycache__", "**/target", "**/*.pyc", "**/node_modules"]
PATH = "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "unzip", "build-essential", "cmake", "perl", "nasm",
                 "clang", "libclang-dev", "pkg-config", "libssl-dev", "zlib1g-dev",
                 "protobuf-compiler", "libprotobuf-dev", "libnuma1", "libnuma-dev")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": PATH, "SETUPTOOLS_SCM_PRETEND_VERSION": "1.0.0.dev0+adacache",
          "HF_HOME": "/hf", "CARGO_TERM_VERBOSE": "false", "CARGO_TERM_PROGRESS_WHEN": "never"})
    .add_local_dir(FORK / "python", "/fork/python", copy=True, ignore=IGNORE)
    .add_local_dir(FORK / "rust", "/fork/rust", copy=True, ignore=IGNORE)
    .add_local_dir(FORK / "proto", "/fork/proto", copy=True, ignore=IGNORE)
    .add_local_dir(FORK / "scripts", "/fork/scripts", copy=True, ignore=IGNORE)
    .run_commands("pip install --upgrade pip setuptools-rust setuptools-scm",
                  # full build log goes to a file; on failure print only its tail,
                  # so the real error is not lost to Modal's log rate limit
                  "cd /fork/python && (pip install . > /tmp/build.log 2>&1 "
                  "|| (grep -n -i -E 'error|failed' /tmp/build.log | tail -n 40; "
                  "echo '----- last 120 lines -----'; tail -n 120 /tmp/build.log; exit 1))")
)
hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("adacache-step0", image=image)

CONFIGS = {
    "roomy": ["--max-mamba-cache-size", "64"],
    "tight": ["--max-mamba-cache-size", "8"],
    "int8": ["--max-mamba-cache-size", "8",
             "--enable-int8-mamba-checkpoint", "--int8-mamba-ckpt-size", "32"],
}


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
    total = time.perf_counter() - t0
    return last["text"], last["meta_info"], ttft, total


TRACKED = {"A": 80, "B": 160, "C": 320}   # facts per document -> ~1.75K / 3.5K / 7K tokens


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
def check():
    import sglang
    print("sglang imported from", sglang.__file__)
    out = subprocess.run(["python", "-m", "sglang.launch_server", "--help"],
                         capture_output=True, text=True).stdout
    for flag in ["--max-mamba-cache-size", "--enable-int8-mamba-checkpoint"]:
        print(flag, "OK" if flag in out else "MISSING")


@app.function(gpu="A100-40GB", volumes={"/hf": hf}, timeout=3600)
def run(name: str):
    logpath = f"/tmp/{name}.log"
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", MODEL,
           "--port", str(PORT), "--log-level", "info", *CONFIGS[name]]
    print(" ".join(cmd))
    out = {"config": name, "flags": CONFIGS[name], "turn2": {}}
    with open(logpath, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
            generate("Warm-up. " + doc(99, 20) + "Summarize:")
            first = {}
            for k, n in TRACKED.items():
                t1 = doc(100 + n, n) + f"Question: what is the value of item 3 in set {100 + n}?\nAnswer:"
                reply, m, ttft, tot = generate(t1)
                first[k] = (t1, reply)
                print(f"[{name}] {k} turn 1: prompt {m.get('prompt_tokens')}, cached {m.get('cached_tokens')}, "
                      f"TTFT {ttft*1000:.1f} ms")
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
                print(f"[{name}] {k} turn 2: prompt {m.get('prompt_tokens')}, CACHED {m.get('cached_tokens')}, "
                      f"TTFT {ttft*1000:.1f} ms, total {tot*1000:.1f} ms")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    lines = open(logpath).read().splitlines()
    errs = [l for l in lines if "Traceback" in l or "Error" in l]
    if errs:
        print(f"----- {name}: server errors -----")
        print("\n".join(errs[-20:]))
    hf.commit()
    return out


@app.local_entrypoint()
def main(mode: str = "run", configs: str = "roomy,tight,int8"):
    if mode == "check":
        check.remote()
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
    outdir = Path(__file__).resolve().parent / "results"
    outdir.mkdir(exist_ok=True)
    path = outdir / f"step0b_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {path}")

