"""Deploy this branch's SGLang on Modal: Qwen/Qwen3.5-0.8B served with
--enable-adaptive-kv-precision (fp8 tier for the full-attention KV and the GDN
states).

Image: stock SGLang built at our base commit (the same build steps as
modal_run.py, so Modal reuses that cached build), then every file this branch
changes under python/, taken from git HEAD (not the working tree), copied over
the installed package. The build checks the SHA-256 of each installed file and
records the commit, so the deployed server runs exactly the committed branch.
adacache/ is not on the path: the cached states use the core state pool.

Commands (from the fork root):
  modal deploy adacache/modal_deploy.py     # build and deploy
  python adacache/modal_deploy.py           # smoke test the deployed app
The server scales to zero 10 minutes after the last call.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "sglang-adaptive-precision"
SGLANG_REPO = "https://github.com/sgl-project/sglang.git"
SGLANG_SHA = "0c0bbf2e6d2c9bc9845e781b28692d456f33f773"   # the branch's base commit
MODEL = "Qwen/Qwen3.5-0.8B"
PORT = 30000
FLAGS = ["--enable-adaptive-kv-precision", "--enable-metrics"]
PATH = "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
FORK = Path(__file__).resolve().parent.parent


def git(*args):
    return subprocess.run(["git", *args], cwd=FORK, check=True, capture_output=True,
                          text=True).stdout


def stage_branch():
    """Write the branch's changed python/ files, as committed at HEAD, and their
    manifest into a fresh directory."""
    status = git("diff", "--name-status", SGLANG_SHA, "HEAD", "--", ".",
                 ":!adacache", ":!test", ":!docs").split("\n")
    changed = [line.split("\t") for line in status if line]
    bad = [c for c in changed if c[0] not in ("M", "A") or not c[1].startswith("python/sglang/")]
    assert not bad, f"not an overlay of Python files: {bad}"
    stage = Path(tempfile.mkdtemp(prefix="sglang-branch-"))
    files = {}
    for _, path in changed:
        data = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=FORK, check=True,
                              capture_output=True).stdout
        rel = path[len("python/"):]
        (stage / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / "files" / rel).write_bytes(data)
        files[rel] = hashlib.sha256(data).hexdigest()
    manifest = {"commit": git("rev-parse", "HEAD").strip(),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "base": SGLANG_SHA, "files": files}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (stage / "install.py").write_text(INSTALL)
    return stage


INSTALL = '''
import hashlib, importlib.util, json, shutil
from pathlib import Path
site = Path(importlib.util.find_spec("sglang").origin).parent.parent
manifest = json.loads(Path("/branch/manifest.json").read_text())
for rel, digest in manifest["files"].items():
    (site / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f"/branch/files/{rel}", site / rel)
    assert hashlib.sha256((site / rel).read_bytes()).hexdigest() == digest, rel
print(f"installed {len(manifest['files'])} files of {manifest['branch']} "
      f"{manifest['commit']} into {site}")
'''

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
)
if modal.is_local():
    image = image.add_local_dir(stage_branch(), "/branch", copy=True)
image = image.run_commands("python /branch/install.py")

hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.cls(gpu="A100-40GB", volumes={"/hf": hf}, timeout=1800, startup_timeout=1800,
         scaledown_window=600, max_containers=1)
class Server:
    @modal.enter()
    def start(self):
        self.log = open("/tmp/server.log", "w")
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL,
               "--port", str(PORT), "--log-level", "info", *FLAGS]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited:\n" + self._tail(80))
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except Exception:
                time.sleep(5)
        hf.commit()

    def _tail(self, n):
        self.log.flush()
        return "\n".join(Path("/tmp/server.log").read_text().splitlines()[-n:])

    @modal.method()
    def info(self) -> dict:
        lines = Path("/tmp/server.log").read_text().splitlines()
        keep = ("Adaptive", "adaptive", "mamba", "max_total_num_tokens", "int8")
        return {"manifest": json.loads(Path("/branch/manifest.json").read_text())["commit"],
                "cmd": self.proc.args, "log": [l for l in lines if any(k in l for k in keep)][-40:]}

    @modal.method()
    def generate(self, body: dict) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    @modal.method()
    def metrics(self) -> dict:
        text = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30).read().decode()
        wanted = ("adaptive_fp8", "token_usage", "mamba_usage", "cache_hit_rate")
        return {l.split("{")[0]: float(l.rsplit(" ", 1)[1]) for l in text.splitlines()
                if not l.startswith("#") and any(w in l for w in wanted)}

    @modal.method()
    def log_tail(self, n: int = 60) -> str:
        return self._tail(n)

    @modal.exit()
    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def smoke():
    """Call the deployed app: a prompt, the same prompt again (a cache hit), and the
    adaptive gauges."""
    server = modal.Cls.from_name(APP_NAME, "Server")()
    t0 = time.time()
    info = server.info.remote()
    print(f"server up in {time.time() - t0:.0f} s, commit {info['manifest']}")
    print("\n".join(info["log"]))
    prompt = " ".join(f"Fact {j}: item {j} has value {j * 7 % 100}." for j in range(300))
    body = {"text": prompt + "\nQuestion: what is the value of item 12?\nAnswer:",
            "sampling_params": {"max_new_tokens": 16, "temperature": 0}}
    for turn in (1, 2):
        out = server.generate.remote(body)
        meta = out["meta_info"]
        print(f"turn {turn}: prompt {meta['prompt_tokens']}, cached {meta['cached_tokens']}, "
              f"reply {out['text']!r}")
    print(json.dumps(server.metrics.remote(), indent=1))


if __name__ == "__main__":
    smoke()
