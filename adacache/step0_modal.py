"""Step 0 on the team fork: watch SGLang park, evict and restore a conversation.

No SGLang code is changed. Modal builds THIS fork from source (python/ + rust/)
into the image, so whatever is in the fork is what runs.

Data: synthetic prompts generated below (no dataset, no split). Per config:
1 tracked conversation (A, 2 turns, ~1.2K tokens) + 12 filler conversations.
This is a mechanism check only, not a reported result.

For each config it starts the server on one A100-40GB, then
  1. conversation A, turn 1        -> A's state is cached (parked)
  2. 12 fillers, one at a time     -> fill the state cache
  3. conversation A, turn 2        -> did A come back from the cache?
and prints cached_tokens for A's turn 2 plus the server's cache log lines.

  roomy : 64 state slots                      -> expect a big cache hit
  tight : 8 state slots (stock)               -> A evicted: expect ~0 (recompute)
  int8  : 8 active + 32 int8 cached slots     -> A kept compressed: expect a hit

Commands (from the fork root):
  modal run adacache/step0_modal.py --mode check            # build + import only (no GPU)
  modal run adacache/step0_modal.py --configs roomy         # one config
  modal run adacache/step0_modal.py                         # all three
"""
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
    body = {"text": text, "sampling_params": {"max_new_tokens": max_new, "temperature": 0}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out["text"], out["meta_info"]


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
    with open(logpath, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
            turn1 = doc(0) + "Question: what is the value of item 3 in set 0?\nAnswer:"
            reply, m1 = generate(turn1)
            print(f"[{name}] A turn 1: prompt {m1.get('prompt_tokens')}, cached {m1.get('cached_tokens')}")
            for i in range(1, 13):
                _, mf = generate(doc(i) + "Summarize in one line:")
                print(f"[{name}] filler {i}: cached {mf.get('cached_tokens')}")
            turn2 = turn1 + reply + "\nQuestion: and item 5 in set 0?\nAnswer:"
            _, m2 = generate(turn2)
            print(f"[{name}] A turn 2: prompt {m2.get('prompt_tokens')}, CACHED {m2.get('cached_tokens')}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    lines = open(logpath).read().splitlines()
    keep = [l for l in lines if "#cached-token" in l or "mamba usage" in l
            or "Error" in l or "error" in l]
    print(f"----- {name}: server log, cache lines and errors -----")
    print("\n".join(keep[-40:]) if keep else "\n".join(lines[-40:]))
    hf.commit()


@app.local_entrypoint()
def main(mode: str = "run", configs: str = "roomy,tight,int8"):
    if mode == "check":
        check.remote()
        return
    for name in configs.split(","):
        run.remote(name)
