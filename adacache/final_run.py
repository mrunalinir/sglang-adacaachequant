"""AdaCache final end-to-end run on Modal.

System under test (branch final-run, from adaptive-precision-bench):
  * GDN layers (18): our adacache store (adacache/), selected with
    --enable-int8-mamba-checkpoint + ADACACHE_* env. With that flag on, the
    branch's own GDN state pool stays off by design (state_pool.py).
  * Attention layers (6): the branch's fp8 KV tier, --enable-adaptive-kv-precision,
    with a hysteresis band added (ADACACHE_KV_HYSTERESIS, default 0.10).
  * final system = KV tier on + adaptive GDN store with levels 25/50/75/100%.

Image: stock SGLang at 0c0bbf2 (same build as modal_run.py), then at container
start every file this branch changes under python/sglang (working tree, so the
installer's tier.py patch is included) is copied over the installed package,
and adacache/ is mounted at /fork/adacache.

Data (built once by --mode prep, written to adacache/data/):
  set1 = load-adaptive-llm-serving/data/ShareGPT_subset_256.json (team split)
  set2, set3 = 256 conversations each from ShareGPT_V3_unfiltered_cleaned_split.json,
    same validity filter and 16-bin length-stratified sampling as
    data/sharegpt_splitter.py, seeds 1 and 2, disjoint from set1 and each other
  long = 256 conversations from the same file, disjoint from set1-3, >= 4
    human/gpt turn pairs, last request 4,096-16,384 prompt tokens (Qwen3.5
    chat template), seed 0. Shard k runs its third.
Shard k (one Modal account each) runs every phase on set k and long third k,
all configs one after another on ONE A100-40GB.

Phases (GDN memory in fp32-state equivalents E; store = 80 or 160 active slots
plus 4*(E - slots) one-byte pages):
  A  4 RPS, Step 9 sizing (E=144): default, stock, int8all, fp8all, adaptive75,
     adaptive100. Replay + quality pass (KL vs default).
  B  16 RPS, KV pool fixed at 100,000 tokens, E=224 (160 slots): GDN store
     {full precision, fp8all, adaptive100} x KV tier {off, on}. Replay + quality.
  C  4 RPS, E in {112, 208, 288}: stock, fp8all, adaptive100. Replay only
     (E=144 comes from phase A).
  D  long third, 4 RPS, E=224 (160 slots): default, stock, gdn (adaptive100,
     KV off), final (adaptive100 + KV on). Replay + quality.

Commands (from the fork root, on branch final-run):
  modal run adacache/final_run.py --mode test                # CPU unit tests
  modal run adacache/final_run.py --mode prep                # build data, print stats
  modal run adacache/final_run.py --mode smoke               # ~15 min GPU check
  modal run --detach adacache/final_run.py --mode run --shard 1
  modal volume get adacache-final shard1 adacache/results/final/
  python adacache/final_run.py report                        # tables over shards
"""
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent          # adacache/
FORK = HERE.parent
HARNESS = (FORK.parents[1] if modal.is_local() else Path("/")) / "load-adaptive-llm-serving"
DATA = HERE / "data"

SGLANG_REPO = "https://github.com/sgl-project/sglang.git"
SGLANG_SHA = "0c0bbf2e6d2c9bc9845e781b28692d456f33f773"
MODEL = "Qwen/Qwen3.5-0.8B"
REV = "2fc06364715b967f1860aea9cf38778875588b17"
PORT = 30000
PATH = "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
SHAREGPT_URL = ("https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered"
                "/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json")


def branch_files():
    """python/sglang files that differ from the base commit (working tree + untracked)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=FORK, check=True, capture_output=True,
                              text=True).stdout.split("\n")
    changed = [l.split("\t") for l in git("diff", "--name-status", SGLANG_SHA, "--",
                                          "python/sglang") if l]
    bad = [c for c in changed if c[0] not in ("M", "A")]
    assert not bad, f"not an overlay of added/modified files: {bad}"
    files = [c[1] for c in changed]
    files += [l for l in git("ls-files", "--others", "--exclude-standard", "python/sglang") if l]
    return sorted({f[len("python/"):] for f in files if f.endswith(".py")})


if modal.is_local():
    assert (FORK / "python" / "pyproject.toml").exists(), f"not the fork root: {FORK}"
    assert (HARNESS / "data" / "ShareGPT_subset_256.json").exists(), f"no harness at {HARNESS}"
    OVERLAY = branch_files()
    assert any("kv_precision/tier.py" in f for f in OVERLAY), (
        "kv_precision not in the overlay: run this on branch final-run")
    DATA.mkdir(exist_ok=True)
else:
    OVERLAY = []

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
    .add_local_dir(HARNESS / "experiments", "/harness/experiments",
                   ignore=["results/**", "**/__pycache__", "**/*.pyc"])
    .add_local_file(HARNESS / "data" / "ShareGPT_subset_256.json",
                    "/harness/data/ShareGPT_subset_256.json")
    .add_local_file(HARNESS / "data" / "sharegpt_splitter.py", "/harness/data/sharegpt_splitter.py")
)
for rel in OVERLAY:
    image = image.add_local_file(FORK / "python" / rel, f"/fork/overlay/{rel}")

hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("adacache-final", create_if_missing=True)
raw_vol = modal.Volume.from_name("sharegpt-raw", create_if_missing=True)
app = modal.App("adacache-final", image=image)


def install_overlay():
    import importlib.util
    site = Path(importlib.util.find_spec("sglang").origin).parent.parent
    files = [p for p in Path("/fork/overlay").rglob("*.py")]
    for p in files:
        dest = site / p.relative_to("/fork/overlay")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    print(f"final: installed {len(files)} branch file(s) into {site}")
    return len(files)


# ----------------------------------------------------------------- configs
COMMON = ["--revision", REV, "--dtype", "bfloat16", "--enable-metrics", "--enable-cache-report"]
MEM = ["--mem-fraction-static", "0.75"]
KVON = ["--enable-adaptive-kv-precision"]
FP8 = {"ADACACHE_CKPT_FORMAT": "fp8"}
INT8 = {"ADACACHE_CKPT_FORMAT": "int8"}
ADA75 = {"ADACACHE_ADAPTIVE": "1", "ADACACHE_CKPT_FORMAT": "fp8"}
ADA100 = {**ADA75, "ADACACHE_LEVELS": "0.25,0.5,0.75,1.0"}
FULL = {"ADACACHE_ADAPTIVE": "1", "ADACACHE_LEVELS": "none"}


def store(e, slots=80, extra=()):
    return COMMON + MEM + list(extra) + ["--max-mamba-cache-size", str(slots),
                                         "--enable-int8-mamba-checkpoint",
                                         "--int8-mamba-ckpt-size", str(4 * (e - slots))]


def stock(e, extra=()):
    return COMMON + MEM + list(extra) + ["--max-mamba-cache-size", str(e)]


KVB = ["--max-total-tokens", "100000"]
# phase -> [(config, flags, env, quality)]
PHASES = {
    "A": [("default", COMMON, {}, True),
          ("stock", stock(144), {}, True),
          ("int8all", store(144), INT8, True),
          ("fp8all", store(144), FP8, True),
          ("adaptive75", store(144), ADA75, True),
          ("adaptive100", store(144), ADA100, True)],
    "B": [(f"{g}_kv{k}", store(224, 160, KVB) + (KVON if k == "on" else []), env, True)
          for g, env in (("full", FULL), ("fp8all", FP8), ("adaptive100", ADA100))
          for k in ("off", "on")],
    "C": [(f"{n}_E{e}", (stock(e) if n == "stock" else store(e)), env, False)
          for e in (112, 208, 288)
          for n, env in (("stock", {}), ("fp8all", FP8), ("adaptive100", ADA100))],
    "D": [("default", COMMON, {}, True),
          ("stock", stock(224), {}, True),
          ("gdn", store(224, 160), ADA100, True),
          ("final", store(224, 160) + KVON, ADA100, True)],
}
RATE = {"A": 4, "B": 16, "C": 4, "D": 4}
REF = {"A": "A/default", "B": "A/default", "C": None, "D": "D/default"}


# ----------------------------------------------------------------- server helpers
def post(body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError("server not ready")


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
    for _ in range(30):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            time.sleep(2)
        except Exception:
            break
    time.sleep(5)


class LogTail:
    def __init__(self, path):
        self.path, self.pos = path, 0

    def new(self):
        time.sleep(0.3)
        with open(self.path, errors="replace") as f:
            f.seek(self.pos)
            text = f.read()
            self.pos = f.tell()
        return text.splitlines()


def store_counts(lines):
    full = comp = compressions = at_cap = 0
    for l in lines:
        if "adacache: restore" in l:
            full += int(l.split("full=")[1].split()[0])
            comp += int(l.split("compressed=")[1].split()[0])
        elif "adacache: compressed" in l:
            compressions += int(l.split("compressed ")[1].split()[0])
        elif "adacache: at cap" in l:
            at_cap += 1
    kv_targets = [l for l in lines if "Adaptive KV precision: pool usage" in l]
    return {"restored_full": full, "restored_compressed": comp, "compressions": compressions,
            "at_cap_evictions": at_cap, "kv_target_changes": len(kv_targets),
            "kv_last_target": kv_targets[-1][kv_targets[-1].index("Adaptive"):] if kv_targets else None}


# ----------------------------------------------------------------- quality pass
def quality_items(path):
    sys.path.insert(0, "/harness/experiments")
    import quality as Q
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    convs = {}
    for conv_id, turn, history, reply in Q.chat_turns(Path(path)):
        full = Q.token_ids(tok, history + [{"role": "assistant", "content": reply}])
        start = Q.reply_start(Q.token_ids(tok, history, add_generation_prompt=True), full)
        if start == len(full) or len(full) > Q.MAX_TOKENS:
            continue
        convs.setdefault(conv_id, []).append((turn, full, start))
    order = []
    depth = max((len(v) for v in convs.values()), default=0)
    for k in range(depth):
        for conv_id, items in convs.items():
            if k < len(items):
                order.append((conv_id,) + items[k])
    return order


def quality_pass(tail, items, ref, deadline_s=3600):
    sys.path.insert(0, "/harness/experiments")
    import quality as Q
    one = {"max_new_tokens": 1, "temperature": 0}
    recs, keep, t0 = [], {}, time.time()
    for i, (conv_id, turn, full, start) in enumerate(items):
        if time.time() - t0 > deadline_s:
            recs.append({"aborted": f"deadline after {i} turns"})
            break
        tail.new()
        h = post({"input_ids": full[:start], "sampling_params": one})
        c = store_counts(tail.new())
        r = post({"input_ids": full, "sampling_params": one, "return_logprob": True,
                  "logprob_start_len": start, "top_logprobs_num": Q.TOP_K})
        m = r["meta_info"]
        pairs = [(lp, top) for lp, top in zip(m["input_token_logprobs"], m["input_top_logprobs"])
                 if lp[0] is not None and top]
        lps = [lp[0] for lp, _ in pairs]
        top = [{t[1]: t[0] for t in tp} for _, tp in pairs]
        ids = [lp[1] for lp, _ in pairs]
        cached = h["meta_info"].get("cached_tokens") or 0
        src = ("compressed" if c["restored_compressed"] else "full" if c["restored_full"]
               else "hit" if cached else "miss")
        rec = {"conv_id": conv_id, "turn": turn, "tokens": len(lps), "nll_sum": -sum(lps),
               "history_cached": cached, "history_tokens": start, "restored_from": src}
        if ref is not None:
            rr = ref.get(f"{conv_id}|{turn}")
            if rr and rr["ids"] == ids:
                kls = [Q.kl_topk(a, b) for a, b in zip(rr["top"], top)]
                rec["kl_sum"], rec["kl_n"] = sum(kls), len(kls)
        else:
            keep[f"{conv_id}|{turn}"] = {"ids": ids, "top": top}
        recs.append(rec)
        if (i + 1) % 200 == 0:
            print(f"    quality {i + 1}/{len(items)}", flush=True)
    return recs, keep


# ----------------------------------------------------------------- one config
def run_config(outdir, phase, name, flags, env_extra, dataset, rate, items, ref, n_prompts,
               replay=True):
    """Server up, team replay, flush, quality pass (when items is not None), server down."""
    logpath = outdir / f"{name}_server.log"
    cmd = ["python", "-m", "sglang.launch_server", "--model-path", MODEL, "--port", str(PORT),
           "--log-level", "info", *flags]
    print(f"[{phase}/{name}] {' '.join(flags)} {env_extra}", flush=True)
    out = {"phase": phase, "config": name, "flags": flags, "env": env_extra, "rate": rate,
           "dataset": str(dataset), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    keep = None
    with open(logpath, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **env_extra}, start_new_session=True)
        try:
            wait_ready(proc)
            tail = LogTail(str(logpath))
            tail.new()
            t0 = time.time()
            try:
                if not replay:
                    raise StopIteration
                rp = subprocess.run(
                    ["python", "-u", "experiments/hicache_sharegpt_4rps.py", "run",
                     "--endpoint", f"http://127.0.0.1:{PORT}", "--model", MODEL,
                     "--dataset", str(dataset), "--num-prompts", str(n_prompts),
                     "--request-rate", str(rate), "--out", str(outdir / f"{name}_replay.jsonl")],
                    cwd="/harness", capture_output=True, text=True, timeout=5400)
                out["replay_stdout"] = rp.stdout[-6000:]
                out["replay_stderr"] = rp.stderr[-3000:]
                out["replay_exit"] = rp.returncode
            except subprocess.TimeoutExpired:
                out["replay_exit"] = "timeout"
            except StopIteration:
                out["replay_exit"] = "skipped"
            out["replay_s"] = round(time.time() - t0, 1)
            out["replay_store"] = store_counts(tail.new())
            print((out.get("replay_stdout") or "")[-1500:], flush=True)
            if items is not None:
                urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/flush_cache", method="POST"), timeout=120)
                time.sleep(3)
                tail.new()
                recs, keep = quality_pass(tail, items, ref)
                out["quality_store"] = store_counts(tail.new())
                (outdir / f"{name}_quality.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in recs) + "\n")
            out["done"] = True
        except Exception as e:  # keep going: one bad config must not end the night
            out["done"] = False
            out["error"] = f"{type(e).__name__}: {e}"
            print(f"[{phase}/{name}] FAILED {out['error']}", flush=True)
        finally:
            stop_server(proc)
    lines = open(logpath, errors="replace").read().splitlines()
    out["server_errors"] = [l for l in lines if "Traceback" in l or "Error" in l][-20:]
    out["store_line"] = next((l for l in lines if "cached-state store" in l), None)
    out["kv_tier_line"] = next((l for l in lines if "Adaptive KV precision: stages" in l), None)
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out, keep


@app.function(gpu="A100-40GB", volumes={"/hf": hf, "/results": results_vol}, timeout=14 * 3600)
def run_shard(shard: int, phases: str = "ABCD"):
    install_overlay()
    sets = {1: "/harness/data/ShareGPT_subset_256.json",
            2: "/fork/adacache/data/ShareGPT_set2_256.json",
            3: "/fork/adacache/data/ShareGPT_set3_256.json"}
    root = Path("/results") / f"shard{shard}"
    root.mkdir(parents=True, exist_ok=True)
    long_path = root / "long_part.json"
    long_file = Path("/fork/adacache/data/ShareGPT_long_256.json")
    long_all = json.loads(long_file.read_text()) if long_file.exists() else []
    long_path.write_text(json.dumps(long_all[shard - 1::3]))
    data = {"A": sets[shard], "B": sets[shard], "C": sets[shard], "D": str(long_path)}
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    print(f"shard {shard}: set {data['A']}, long part {len(long_all[shard - 1::3])} conversations",
          flush=True)
    items, refs = {}, {}
    for phase in phases:
        outdir = root / phase
        outdir.mkdir(exist_ok=True)
        for name, flags, env_extra, quality in PHASES[phase]:
            key = f"{phase}/{name}"
            ref_key = REF[phase]
            if summary.get(key, {}).get("done"):
                print(f"[{key}] already done, skipping", flush=True)
                continue
            if quality and ref_key and ref_key != key and ref_key not in refs:
                # resumed run: the reference outputs are not in memory, rebuild them
                rp, rn = ref_key.split("/")
                rflags, renv = next((f, e) for n, f, e, _ in PHASES[rp] if n == rn)
                if data[rp] not in items:
                    items[data[rp]] = quality_items(data[rp])
                (root / "refs").mkdir(exist_ok=True)
                _, refs[ref_key] = run_config(root / "refs", rp, rn, rflags, renv, data[rp],
                                              RATE[rp], items[data[rp]], None, 1000, replay=False)
            if quality and data[phase] not in items:
                items[data[phase]] = quality_items(data[phase])
                print(f"  {len(items[data[phase]])} quality turns for {data[phase]}", flush=True)
            is_ref = key == ref_key
            out, keep = run_config(outdir, phase, name, flags, env_extra, data[phase], RATE[phase],
                                   items[data[phase]] if quality else None,
                                   None if is_ref else refs.get(ref_key), 1000)
            if is_ref and keep is not None:
                refs[key] = keep
            summary[key] = out
            summary_path.write_text(json.dumps(summary, indent=1))
            results_vol.commit()
            hf.commit()
    print(f"shard {shard}: finished; {sum(1 for v in summary.values() if v.get('done'))}/"
          f"{len(summary)} configs done", flush=True)
    return {k: {"done": v.get("done"), "error": v.get("error")} for k, v in summary.items()}


@app.function(gpu="A100-40GB", volumes={"/hf": hf}, timeout=3600)
def smoke():
    """Start the final system, send a few multi-turn requests, check both tiers load."""
    install_overlay()
    outdir = Path("/tmp/smoke")
    outdir.mkdir(exist_ok=True)
    name, flags, env_extra, _ = PHASES["D"][3]
    flags = flags[:]
    flags[flags.index("--int8-mamba-ckpt-size") + 1] = "16"           # tiny store: force pressure
    flags[flags.index("--max-mamba-cache-size") + 1] = "40"
    flags += ["--max-total-tokens", "20000"]                          # tiny KV: force the KV tier
    out, _ = run_config(outdir, "smoke", name, flags, env_extra,
                        "/harness/data/ShareGPT_subset_256.json", 8, None, None, 40)
    report = {k: out.get(k) for k in ("done", "error", "store_line", "kv_tier_line",
                                      "replay_exit", "replay_store", "server_errors")}
    report["hit_line"] = next((l for l in (out.get("replay_stdout") or "").splitlines()
                               if "Prefix cache hit" in l), None)
    report["errors_line"] = next((l for l in (out.get("replay_stdout") or "").splitlines()
                                  if "errors" in l), None)
    return report


@app.function(timeout=1800)
def test():
    install_overlay()
    failed = []
    for mod in ("adacache.tests.test_steps12", "adacache.tests.test_step3",
                "adacache.tests.test_final"):
        r = subprocess.run(["python", "-m", mod], cwd="/fork", capture_output=True, text=True)
        print(f"===== {mod} =====")
        print("\n".join(l for l in (r.stdout + r.stderr).splitlines()
                        if not l.startswith("adacache:")))
        if r.returncode:
            failed.append(mod)
    if failed:
        raise SystemExit(f"tests FAILED: {failed}")


# ----------------------------------------------------------------- data prep
@app.function(volumes={"/raw": raw_vol, "/hf": hf}, timeout=3600, memory=16384, cpu=8)
def prep():
    import hashlib
    import random
    sys.path.insert(0, "/harness/data")
    sys.path.insert(0, "/harness/experiments")
    import sharegpt_splitter as S
    from transformers import AutoTokenizer
    raw = Path("/raw/ShareGPT_V3_unfiltered_cleaned_split.json")
    if not raw.exists() or raw.stat().st_size == 0:
        S.download(SHAREGPT_URL, raw)
        raw_vol.commit()
    blob = raw.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    data = json.loads(blob)
    valid = [c for c in data if S.is_valid(c)]
    team = json.loads(Path("/harness/data/ShareGPT_subset_256.json").read_text())
    used = {c["id"] for c in team}
    out = {}
    for name, seed in (("set2", 1), ("set3", 2)):
        pool = [c for c in valid if c["id"] not in used]
        pick = S.stratified_sample(pool, 256, 16, random.Random(seed))
        used |= {c["id"] for c in pick}
        out[name] = pick
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)

    def pairs(conv):
        msgs, reqs = [], []
        t = conv["conversations"]
        for i in range(0, len(t) - 1, 2):
            if t[i].get("from") != "human" or t[i + 1].get("from") != "gpt":
                break
            msgs.append({"role": "user", "content": t[i]["value"]})
            reqs.append(list(msgs))
            msgs.append({"role": "assistant", "content": t[i + 1]["value"]})
        return reqs

    import quality as Q

    def ntok(msgs):   # tokens of the message texts plus a few per message for the template
        text = "\n".join(m["content"] for m in msgs)
        return len(tok(text, add_special_tokens=False)["input_ids"]) + 5 * len(msgs)

    def ntok_template(msgs):
        return len(Q.token_ids(tok, msgs, add_generation_prompt=True))

    # The _split file cuts every conversation into pieces of about 2K tokens with ids
    # <base>_0, <base>_1, ...; long conversations exist only after re-joining them.
    import re
    groups = {}
    for c in data:
        m = re.match(r"^(.*)_(\d+)$", str(c.get("id", "")))
        if m:
            groups.setdefault(m.group(1), {})[int(m.group(2))] = c
    joined = []
    for base, parts in groups.items():
        ks = sorted(parts)
        if len(ks) < 2 or ks != list(range(len(ks))):
            continue                                       # single piece or a piece missing
        if any(parts[k]["id"] in used for k in ks):
            continue                                       # overlaps set1-3
        joined.append({"id": f"{base}_joined",
                       "pieces": [parts[k]["id"] for k in ks],
                       "conversations": [t for k in ks for t in parts[k]["conversations"]]})
    cand = []
    for c in joined:
        reqs = pairs(c)
        chars = sum(len(m["content"]) for m in reqs[-1]) if reqs else 0
        if len(reqs) >= 4 and 8000 <= chars <= 200000:      # cheap prefilter before tokenizing
            cand.append((c, reqs))
    qualify, counts = [], []
    for c, reqs in cand:
        n = ntok(reqs[-1])
        counts.append(n)
        if 4096 <= n <= 16384:
            qualify.append((c, n))
    counts.sort()
    cq = lambda p: counts[min(len(counts) - 1, int(p * len(counts)))] if counts else None
    check = [(sum(len(m["content"]) for m in r[-1]), ntok(r[-1]), ntok_template(r[-1]))
             for _, r in cand[:5]]
    stats = {"sharegpt_sha256": sha, "valid": len(valid), "joined_conversations": len(joined),
             "long_candidates": len(cand),
             "candidate_tokens_p10_p50_p90_max": [cq(0.1), cq(0.5), cq(0.9), cq(1.0)],
             "count_check_chars_plain_template": check,
             "long_qualifying": len(qualify)}
    if len(qualify) < 256:
        stats["error"] = f"only {len(qualify)} conversations meet the long rule (need 256)"
    else:
        rng = random.Random(0)
        out["long"] = [c for c, _ in rng.sample(qualify, 256)]

    def describe(convs):
        reqs = [r for c in convs for r in pairs(c)]
        lens = sorted(ntok(r) for r in reqs)
        q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
        return {"conversations": len(convs), "requests": len(reqs),
                "prompt_tokens_p10": q(0.1), "prompt_tokens_p50": q(0.5),
                "prompt_tokens_p90": q(0.9), "prompt_tokens_max": lens[-1]}
    stats["set1_team"] = describe(team)
    for k in ("set2", "set3", "long"):
        if k in out:
            stats[k] = describe(out[k])
    if "long" in out:
        for k in (1, 2, 3):
            stats[f"long_part{k}"] = describe(out["long"][k - 1::3])
    ids = [c["id"] for c in team] + [c["id"] for k in ("set2", "set3") for c in out[k]]
    ids += [p for c in out.get("long", []) for p in c["pieces"]]
    stats["all_ids_distinct"] = len(ids) == len(set(ids))
    files = {"ShareGPT_set2_256.json": json.dumps(out["set2"], ensure_ascii=False),
             "ShareGPT_set3_256.json": json.dumps(out["set3"], ensure_ascii=False)}
    if "long" in out:
        files["ShareGPT_long_256.json"] = json.dumps(out["long"], ensure_ascii=False)
    return stats, files


# ----------------------------------------------------------------- entry points
@app.local_entrypoint()
def main(mode: str = "run", shard: int = 0, phases: str = "ABCD"):
    if mode == "test":
        test.remote()
    elif mode == "prep":
        stats, files = prep.remote()
        print(json.dumps(stats, indent=1))
        if stats.get("error"):
            print("WARNING: " + stats["error"] + ": no long split written, phase D cannot run")
        for name, text in files.items():
            (DATA / name).write_text(text)
        (DATA / "split_stats.json").write_text(json.dumps(stats, indent=1))
        print(f"wrote {sorted(files)} and split_stats.json to {DATA}")
    elif mode == "smoke":
        print(json.dumps(smoke.remote(), indent=1))
    elif mode == "run":
        assert shard in (1, 2, 3), "--shard 1, 2 or 3"
        need = ["ShareGPT_set2_256.json", "ShareGPT_set3_256.json"]
        need += ["ShareGPT_long_256.json"] if "D" in phases else []
        for f in need:
            assert (DATA / f).exists(), f"missing adacache/data/{f}: run --mode prep first"
        # spawn, not remote: the local command returns at once and nothing that
        # happens to this terminal (Ctrl+C, closing it, sleep) can cancel the run.
        call = run_shard.spawn(shard, phases)
        print(f"shard {shard} launched as call {call.object_id}; it runs on Modal until done. "
              f"Safe to close this terminal. Follow with: modal app logs <app id>")
    else:
        raise SystemExit(f"unknown mode {mode}")


# ----------------------------------------------------------------- report (local)
def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def _replay_metrics(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    ok = [r for r in recs if "error" not in r and r.get("ttft") is not None]
    if not ok:
        return None
    ret = [r for r in ok if r["turn"] > 0]
    wall = max(r["sent_at"] + r["latency"] for r in ok) - min(r["sent_at"] for r in ok)
    prompt = sum(r.get("prompt_tokens") or 0 for r in ok)
    return {"requests": len(recs), "errors": len(recs) - len(ok),
            "hit": sum(r.get("cached_tokens") or 0 for r in ok) / max(1, prompt),
            "ttft_p50": _pct([r["ttft"] for r in ok], 50), "ttft_p90": _pct([r["ttft"] for r in ok], 90),
            "ttft_ret_p50": _pct([r["ttft"] for r in ret], 50),
            "ttft_ret_p90": _pct([r["ttft"] for r in ret], 90),
            "tpot_p50": _pct([r["tpot"] for r in ok if r.get("tpot")], 50),
            "out_tok_s": sum(r.get("completion_tokens") or 0 for r in ok) / wall}


def _quality_metrics(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    recs = [r for r in recs if "turn" in r]
    ret = [r for r in recs if r["turn"] > 0]

    def kl(rs):
        n = sum(r.get("kl_n", 0) for r in rs)
        return sum(r.get("kl_sum", 0) for r in rs) / n if n else float("nan")
    t = sum(r["tokens"] for r in recs)
    m = {"turns": len(recs), "ppl": math.exp(sum(r["nll_sum"] for r in recs) / max(1, t)),
         "kl_ret": kl(ret), "served_from_cache": sum(1 for r in ret if r["restored_from"] != "miss")}
    for src in ("compressed", "full", "hit", "miss"):
        rs = [r for r in ret if r["restored_from"] == src]
        m[f"n_{src}"] = len(rs)
        m[f"kl_{src}"] = kl(rs)
    return m


def report(root=HERE / "results" / "final"):
    shards = sorted(p for p in root.glob("shard*") if (p / "summary.json").exists())
    assert shards, f"no shard*/summary.json under {root}"
    rows = {}
    for sd in shards:
        summary = json.loads((sd / "summary.json").read_text())
        for key, s in summary.items():
            phase, name = key.split("/")
            r = {"done": s.get("done"), "error": s.get("error")}
            rp = sd / phase / f"{name}_replay.jsonl"
            if rp.exists() and (m := _replay_metrics(rp)):
                r.update(m)
            qp = sd / phase / f"{name}_quality.jsonl"
            if qp.exists():
                r.update(_quality_metrics(qp))
            r["kv_target_changes"] = (s.get("replay_store") or {}).get("kv_target_changes")
            for l in (s.get("replay_stdout") or "").splitlines():
                if l.startswith("KV cache usage: max"):
                    r["kv_max"] = float(l.split("max ")[1].split(",")[0])
                    if "GDN state usage: max" in l:
                        r["gdn_max"] = float(l.split("GDN state usage: max ")[1].split()[0])
            rows.setdefault(key, []).append(r)

    def ms(vals, scale=1.0, fmt="{:.3f}"):
        v = [x * scale for x in vals if isinstance(x, (int, float)) and not math.isnan(x)]
        if not v:
            return "n/a"
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        return (fmt + " ± " + fmt).format(statistics.mean(v), sd) + f" (n={len(v)})"

    lines = [f"# AdaCache final run: {len(shards)} shard(s), mean ± std over shards", ""]
    for phase in "ABCD":
        keys = [k for k in rows if k.startswith(phase + "/")]
        if not keys:
            continue
        lines += [f"## Phase {phase}", "",
                  "| config | done | prefix hit % | TTFT p50 ms | TTFT p90 ms | returning TTFT p50 ms | "
                  "TPOT p50 ms | out tok/s | KL returning (x1e-4) | KL compressed (x1e-4) | "
                  "served from cache | PPL | KV target changes | KV usage max | GDN usage max |",
                  "|" + "---|" * 15]
        for k in keys:
            rs = rows[k]
            g = lambda f: [r.get(f) for r in rs]
            done = f"{sum(1 for r in rs if r['done'])}/{len(rs)}"
            lines.append("| " + " | ".join([
                k.split("/")[1], done, ms(g("hit"), 100, "{:.1f}"), ms(g("ttft_p50"), 1000, "{:.0f}"),
                ms(g("ttft_p90"), 1000, "{:.0f}"), ms(g("ttft_ret_p50"), 1000, "{:.0f}"),
                ms(g("tpot_p50"), 1000, "{:.2f}"), ms(g("out_tok_s"), 1, "{:.0f}"),
                ms(g("kl_ret"), 1e4, "{:.2f}"), ms(g("kl_compressed"), 1e4, "{:.2f}"),
                ms(g("served_from_cache"), 1, "{:.0f}"), ms(g("ppl"), 1, "{:.4f}"),
                ms(g("kv_target_changes"), 1, "{:.0f}"), ms(g("kv_max"), 1, "{:.2f}"),
                ms(g("gdn_max"), 1, "{:.2f}")]) + " |")
            for r in rs:
                if r.get("error"):
                    lines.append(f"| ↳ error | {r['error'][:120]} |" + " |" * 13)
        lines.append("")
    text = "\n".join(lines)
    (root / "report.md").write_text(text)
    print(text)
    print(f"\nwrote {root / 'report.md'}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    report(Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results" / "final")
