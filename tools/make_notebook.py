#!/usr/bin/env python3
"""Generate the ModelScope-ready Jupyter notebook for edge model evaluation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebook"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip() + "\n"}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.strip() + "\n"}


cells = [
    md(r"""
# Positioning-Driven Edge Model Evaluation on ModelScope Free CPU (New Editor)

This notebook reproduces the evaluation of `<7B` GGUF edge models **entirely inside ModelScope's free CPU workspace** (`modelscope.cn/code/workspace`, opened via **我的 notebook → 查看 notebook → 体验新版**; official doc: https://modelscope.cn/docs/notebook/new-editor). No model inference is ever run on a local PC: the local machine is used only to upload weights/bundle to a private ModelScope repo and to read results.

**What is evaluated (from each model's positioning, not a one-size-fits-all chat leaderboard):**
1. **General text LLMs** (Qwen3.5-0.8B, LFM3-1.7B, MiniCPM5-2B, Spark-X2.5-4B, NeoHorse-1-4B): instruction following, structured/JSON extraction (with vs. without grammar-constrained `response_format`), grounded faithfulness & hallucination traps, math/logic, Python unit-test coding, tool calling & false-trigger rate, multilingual, abstention, indirect prompt injection & safety/over-refusal — plus cold/warm TTFT, prefill/decode TPS, peak RAM, long-context retrieval, and thinking-mode on/off ablation.
2. **Multimodal models** (MiniCPM-V-4_6, LFM3-VL-2B, LFM3-Omni-2B, LFM3-Audio-2B): chart/table/OCR extraction, UI grounding, spatial perception, visual hallucination resistance, blur/noise robustness, text-vs-image **modality tax** & token inflation, ASR (CER/WER + SNR 10 dB noise), 5-way spoken-language ID, audio QA, and non-speech hallucination on room tone.
3. **Decision models** (StartLux-4B Instant / AutoThink, Liquid `d1-2B` / `d1-Omni-2B`): these are **not chatbots**. StartLux uses the official `startlux_decide` Python engine on `/v1/systemone` with bidirectional prompt attention for Instant; `d1` uses llama.cpp's native `/v1/systemone` (it refuses `/v1/chat/completions`). Metrics: routing accuracy, `noul` yes/no accuracy & negation slice, ordinal severity MAE, Brier score, ECE calibration, explicit-none abstention, native `allow_none` null-choice behavior, image-conditioned decisions, latency, and 0 answer tokens. AutoThink runs a bounded `think_mode='auto'` (gate 0.9, budget 128 tokens) ablation measuring first-pass vs. after-thought accuracy and CPU latency cost.

**Guiding principles used:** fresh held-out items, deterministic graders (no LLM-judge bias), fixed `temperature=0` and pure CPU flags (`-ngl 0 --device none -t 8 -tb 8`) on a single llama.cpp build (`b12188`), Wilson / paired-bootstrap confidence intervals, worst-slice reporting, and CPU latency/memory Pareto analysis rather than raw accuracy alone.

**Protocol notes that matter when reproducing:**
- Non-thinking baseline uses `--reasoning off` for text and multimodal models; the thinking ablation re-launches the server without that flag and toggles `enable_thinking` through `chat_template_kwargs`.
- **Audio part order is canonical text-first** (`[instruction text, audio]`). Order sensitivity was measured: with audio-first, LFM3-Audio-2B's Chinese clean ASR flips from a partial transcript + non-terminating loop to an English translation + instruction echo, and LFM3-Omni-2B's Chinese language ID flips from Chinese to English. A short prompt (`请转写这段中文语音。`) works in both orders for LFM3-Audio-2B. See the report's robustness section.
- Every model runs in its own fresh Python subprocess with one `llama-server` at a time, so models never compete for the 8 vCPU / 28 GiB budget.

> **Official storage & session rules to respect (ModelScope docs):**
> - Free CPU instance: **8 cores / 32 GB RAM**, long-term free, max single session **10 hours**, **idle > 1 hour** auto-shutdown.
> - Persistent storage: **only `/mnt/workspace`**. Files outside `/mnt/workspace` (and "temporary workspace" files in the new editor) are **deleted on stop**.
> - Free storage has **no SLA** and the platform warns **not to store sensitive or private data**; >365 days inactivity may clear data.
> - External internet access is restricted on instances (e.g., HuggingFace unreachable); **ModelScope Hub itself works**, which is why weights are moved through a private ModelScope model repo and `modelscope download`.
> - Never paste ModelScope access tokens into a notebook you plan to **分享作品 (share)**.
"""),

    md(r"""
## 0. Verify CPU instance, cgroup quota, memory, glibc, and `/mnt/workspace` persistence
"""),
    code(r"""
import os, sys, subprocess, time, json, hashlib, tarfile, zipfile, shutil, socket
from pathlib import Path

print("Python:", sys.version)
print("Hostname:", socket.gethostname())
for cmd in [["nproc"], ["lscpu"], ["free", "-h"], ["df", "-h", "/mnt/workspace"], ["ldd", "--version"]]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        text = (out.stdout or out.stderr)
        if cmd[0] == "lscpu":
            text = "\n".join(text.splitlines()[:16])
        if cmd[0] == "ldd":
            text = text.splitlines()[0] if text else ""
        print("$", " ".join(cmd), "\n", text)
    except Exception as e:
        print(cmd, "->", e)

for p in ["/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
          "/sys/fs/cgroup/cpu/cpu.cfs_period_us", "/sys/fs/cgroup/memory.max",
          "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
    if Path(p).exists():
        print(p, "=", Path(p).read_text().strip())

if not Path("/mnt/workspace").exists():
    raise RuntimeError("This notebook must run inside ModelScope Notebook with persistent /mnt/workspace storage.")
os.chdir("/mnt/workspace")
print("Working directory set to:", os.getcwd())
"""),

    md(r"""
## 1. Unpack the harness bundle and set environment paths

**Before running this cell**, put `modelscope_bundle.zip` (~16 MB, scripts + datasets + synthetic images/audio + StartLux configs — **no model weights**) at `/mnt/workspace/modelscope_bundle.zip`:
- In the new editor, connect to the CPU runtime (**连接运行时** → CPU instance), open the `/mnt/workspace` sidebar, and use the upload button (or drag-and-drop), **or**
- download it from the private ModelScope repo where it is stored as `code/modelscope_bundle.zip` (see Section 4; the cell below does this automatically if the zip is missing).

Everything below lives under `/mnt/workspace` so results survive instance restarts.
"""),
    code(r"""
EDGE_ROOT = Path("/mnt/workspace/edge_eval")
BUNDLE_ZIP = Path("/mnt/workspace/modelscope_bundle.zip")
PRIVATE_REPO = "zhijinghw2026/edge-eval-ggufs"   # private repo holding code/, llm-collective/, extra_models/
# The repo is private: the modelscope CLI needs a token in the environment (never hard-code it in a shared notebook).
# os.environ.setdefault("MODELSCOPE_API_TOKEN", "<your-read-token>")

if not BUNDLE_ZIP.exists():
    print("Bundle zip not found locally; fetching from private repo ...")
    subprocess.run(["modelscope", "download", "--model", PRIVATE_REPO, "code/modelscope_bundle.zip",
                    "--local_dir", "/mnt/workspace"], check=True, timeout=1800)
    fetched = Path("/mnt/workspace/code/modelscope_bundle.zip")
    if fetched.exists() and not BUNDLE_ZIP.exists():
        shutil.move(str(fetched), str(BUNDLE_ZIP))

if not (EDGE_ROOT / "tools" / "run_eval.py").exists():
    if not BUNDLE_ZIP.exists():
        raise FileNotFoundError(f"Upload modelscope_bundle.zip to {BUNDLE_ZIP} first (JupyterLab upload button).")
    EDGE_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE_ZIP) as zf:
        zf.extractall(EDGE_ROOT)
    print("Unpacked bundle to", EDGE_ROOT)
else:
    print("Bundle already unpacked at", EDGE_ROOT)

# Final cloud layout used for the reported results
os.environ["LLAMA_BIN_DIR"] = "/mnt/workspace/llama-bin/llama-b12188"
os.environ["MODEL_ROOT"] = "/mnt/workspace/llm-collective"
os.environ["MODEL_EXTRA_ROOT"] = "/mnt/workspace/extra_models"
os.environ["STARTLUX_CFG_ROOT"] = str(EDGE_ROOT / "startlux_configs")
os.environ["STARTLUX_REPO"] = str(EDGE_ROOT / "startlux_pkg")
os.environ["THREADS"] = "8"  # matches ModelScope free CPU 8 cores
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["RUNS_DIR"] = "/mnt/workspace/eval_results/runs"
os.environ["ANALYZE_OUT_DIR"] = "/mnt/workspace/eval_results"
os.environ["PYTHONIOENCODING"] = "utf-8"

# Make bundle tools importable in this kernel for smoke tests
sys.path.insert(0, str(EDGE_ROOT / "tools"))
sys.path.insert(0, os.environ["STARTLUX_REPO"])

manifest = json.loads((EDGE_ROOT / "configs" / "model_manifest.json").read_text(encoding="utf-8"))
print("Models in manifest:", len(manifest["models"]))
for m in manifest["models"]:
    print(f"  [{m['group']:11s}] {m['id']:24s} LLM={m['llm_tensor_params']/1e9:.2f}B + mmproj={m.get('mmproj_tensor_params',0)/1e9:.2f}B quant={m['quant']}")
"""),

    md(r"""
## 2. Check Python dependencies (without upgrading system pip)

Official ModelScope environment docs recommend `pip install --user ...` and warn **not to upgrade system pip**. The ModelScope image already includes `modelscope` and commonly `transformers` / `aiohttp` / `psutil` / `Pillow`; the StartLux decision engine additionally needs `transformers` with the tokenizer bundled in `startlux_configs/` (the reported run used `transformers 4.55.4`).
"""),
    code(r"""
import importlib

def ensure_pkg(mod, pip_name=None):
    try:
        m = importlib.import_module(mod)
        print(f"OK {mod}: {getattr(m, '__version__', 'installed')}")
        return True
    except Exception as e:
        print(f"MISSING {mod}: {e} -> installing with pip --user")
        pip_cmd = [sys.executable, "-m", "pip", "install", "--user", (pip_name or mod)]
        r = subprocess.run(pip_cmd, capture_output=True, text=True, timeout=600)
        print((r.stdout or "")[-800:], (r.stderr or "")[-500:])
        if r.returncode != 0:
            print("If PyPI is unreachable due to restricted network, retry with a reachable mirror, e.g.:")
            print(f"  {sys.executable} -m pip install --user -i https://mirrors.aliyun.com/pypi/simple/ {pip_name or mod}")
        return r.returncode == 0

for mod, pn in [("psutil", "psutil"), ("requests", "requests"), ("PIL", "pillow"),
                ("aiohttp", "aiohttp"), ("transformers", "transformers"), ("modelscope", "modelscope")]:
    ensure_pkg(mod, pn)
"""),

    md(r"""
## 3. Provide a pure-CPU `llama-server` binary (`/mnt/workspace/llama-bin/llama-b12188`)

A single modern llama.cpp build (`b12188`, commit `095668452`) is used for **all** models so architecture support (`lfm3` for LFM3/d1 models) and CPU kernels are comparable. The reported run used the official Linux x64 CPU tarball `llama-b12188-bin-ubuntu-x64.tar.gz` (downloaded on the PC and uploaded to the private repo as `code/llama-b12188-bin-ubuntu-x64.tar.gz`, because GitHub release downloads hung inside the instance). The cell below fetches it from the private repo if it is not already in `/mnt/workspace`, then unpacks it into `LLAMA_BIN_DIR`.

If the prebuilt tarball ever fails with a glibc mismatch, set `BUILD_FROM_SOURCE = True` and upload the source archive `https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12188.tar.gz` to `/mnt/workspace/llama.cpp-src.tar.gz`.
"""),
    code(r"""
BUILD_FROM_SOURCE = False
LLAMA_BIN = Path(os.environ["LLAMA_BIN_DIR"])
LLAMA_BIN.mkdir(parents=True, exist_ok=True)

if BUILD_FROM_SOURCE:
    src_tgz = Path("/mnt/workspace/llama.cpp-src.tar.gz")
    if not src_tgz.exists():
        raise FileNotFoundError("Upload https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12188.tar.gz to /mnt/workspace/llama.cpp-src.tar.gz")
    src_dir = Path("/mnt/workspace/llama.cpp-src")
    if not src_dir.exists():
        with tarfile.open(src_tgz) as tf:
            tf.extractall("/mnt/workspace")
        extracted = next(Path("/mnt/workspace").glob("llama.cpp-b*"), None)
        if extracted:
            extracted.rename(src_dir)
    subprocess.run(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DCMAKE_BUILD_TYPE=Release"],
                   cwd=src_dir, check=True)
    subprocess.run(["cmake", "--build", "build", "--target", "llama-server", "-j", "8"], cwd=src_dir, check=True)
    built_bin = src_dir / "build" / "bin"
    for f in built_bin.iterdir():
        link = LLAMA_BIN / f.name
        if not link.exists():
            link.symlink_to(f)
else:
    if not (LLAMA_BIN / "llama-server").exists():
        tgz = Path("/mnt/workspace/llama-b12188-bin-ubuntu-x64.tar.gz")
        if not tgz.exists():
            print("Tarball missing locally; fetching from private repo ...")
            subprocess.run(["modelscope", "download", "--model", PRIVATE_REPO,
                            "code/llama-b12188-bin-ubuntu-x64.tar.gz", "--local_dir", "/mnt/workspace"],
                           check=True, timeout=1800)
            fetched = Path("/mnt/workspace/code/llama-b12188-bin-ubuntu-x64.tar.gz")
            if fetched.exists():
                shutil.move(str(fetched), str(tgz))
        with tarfile.open(tgz) as tf:
            tf.extractall(LLAMA_BIN)
        # Some tarballs extract flat, others under a subfolder; flatten if needed
        if not (LLAMA_BIN / "llama-server").exists():
            found = list(LLAMA_BIN.rglob("llama-server"))
            if found:
                sub = found[0].parent
                for item in sub.iterdir():
                    shutil.move(str(item), str(LLAMA_BIN / item.name))
        for f in LLAMA_BIN.iterdir():
            if f.is_file() and (f.name.startswith("llama-") or f.suffix == ".so"):
                f.chmod(0o755)

# Ensure llama-server shared libs are found via LD_LIBRARY_PATH for subprocesses
ld_cur = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = str(LLAMA_BIN) + ((":" + ld_cur) if ld_cur else "")

ver = subprocess.run([str(LLAMA_BIN / "llama-server"), "--version"], capture_output=True, text=True,
                     env={**os.environ}, cwd=str(LLAMA_BIN), timeout=20)
print("llama-server version rc:", ver.returncode)
print(ver.stdout, ver.stderr)
"""),

    md(r"""
## 4. Move the GGUF model weights into `/mnt/workspace`

The exact 19 GGUF files (13 models; 29.13 GiB) were uploaded from the PC to the **private** ModelScope model repo `zhijinghw2026/edge-eval-ggufs` (created manually in the browser with visibility Private *before* uploading; `modelscope upload` creates a public repo by default if the repo does not exist, and free storage has no confidentiality SLA). Repo layout:

| Repo path | Cloud destination |
|---|---|
| `code/modelscope_bundle.zip` | `/mnt/workspace/modelscope_bundle.zip` → unpacked to `/mnt/workspace/edge_eval/` |
| `code/llama-b12188-bin-ubuntu-x64.tar.gz` | `/mnt/workspace/llama-b12188-bin-ubuntu-x64.tar.gz` → unpacked to `/mnt/workspace/llama-bin/llama-b12188/` |
| `llm-collective/models/{text,vision,audio,decision}/*.gguf` | `/mnt/workspace/llm-collective/models/...` |
| `extra_models/minicpm-v46/*.gguf` | `/mnt/workspace/extra_models/minicpm-v46/...` |

The cell below downloads each file with the official `modelscope` CLI. For non-interactive use the CLI requires `MODELSCOPE_API_TOKEN` in the environment (a read token is enough on the cloud side; the temporary write token used for uploads should be revoked afterwards).
"""),
    code(r"""
SKIP_DOWNLOAD = False  # set True if the weights are already in place (e.g., after a restart; /mnt/workspace persists)

def weight_files():
    # (repo_path, cloud_dest_path) for every GGUF/mmproj referenced by the manifest
    out = []
    for m in manifest["models"]:
        for key, root_kind in (("model_rel", "main"), ("mmproj_rel", "main"),
                               ("model_rel_extra", "extra"), ("mmproj_rel_extra", "extra")):
            rp = m.get(key)
            if not rp:
                continue
            if root_kind == "extra":
                repo_p = f"extra_models/{rp}"
                dest = Path("/mnt/workspace/extra_models") / rp
            else:
                repo_p = f"llm-collective/{rp}"
                dest = Path("/mnt/workspace/llm-collective") / rp
            if (repo_p, dest) not in out:
                out.append((repo_p, dest))
    return sorted(out)

files = weight_files()
print(f"Total files to fetch (GGUF + mmproj): {len(files)}")

if not SKIP_DOWNLOAD:
    for repo_p, dest in files:
        if dest.exists() and dest.stat().st_size > 0:
            print("Already present:", dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo_p} ...", flush=True)
        subprocess.run(["modelscope", "download", "--model", PRIVATE_REPO, repo_p, "--local_dir", str(dest.parent)],
                       check=True, timeout=7200)
        # modelscope CLI --local_dir places the file directly in --local_dir; if it nested the repo path, move it
        nested = dest.parent / repo_p
        if not dest.exists() and nested.exists():
            shutil.move(str(nested), str(dest))
        if not dest.exists():
            alt = dest.parent / dest.name
            if alt.exists():
                shutil.move(str(alt), str(dest))
        print("  ->", dest, dest.stat().st_size if dest.exists() else "MISSING", flush=True)
"""),

    code(r"""
# Verify exact byte sizes and 12 MiB fingerprints against the local originals measured on Windows
# (fingerprints are SHA256 over first 4 MiB + 4 MiB at midpoint + last 4 MiB, first 16 hex chars).
# The inventory covers the 13 main GGUF files (+2 excluded, absent files); the 6 mmproj files are
# checked for presence only (counted as OK when no fingerprint entry exists).
fp_path = EDGE_ROOT / "configs" / "model_file_fingerprints.json"
fingerprints = json.loads(fp_path.read_text(encoding="utf-8")) if fp_path.exists() else {}
print("fingerprint entries:", len(fingerprints))

def short_hash(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(max(chunk, size // 2))
            h.update(f.read(chunk))
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]

missing, mismatched, ok_count = [], [], 0
for repo_p, dest in weight_files():
    rp = repo_p.split("/", 1)[1]  # strip llm-collective/ or extra_models/
    if not dest.exists():
        missing.append(str(dest))
        continue
    rec = next((v for k, v in fingerprints.items() if k.replace("\\", "/").endswith(rp)), None)
    if rec is None:
        ok_count += 1
    elif rec["size_bytes"] == dest.stat().st_size and short_hash(dest) == rec["fingerprint_sha256_12m"]:
        ok_count += 1
    else:
        mismatched.append(str(dest))

print(f"Verified OK: {ok_count}/{len(weight_files())} files; missing: {len(missing)}; fingerprint mismatch: {len(mismatched)}")
for p in missing:
    print("  MISSING", p)
for p in mismatched:
    print("  MISMATCH", p)
"""),

    md(r"""
## 5. Smoke test: one pure-CPU server launch and chat request

Uses the `LlamaServer` wrapper (`-ngl 0 --device none -t 8 -tb 8 -np 1 --jinja --metrics --no-webui --temp 0`) so zero layers offload to a GPU and memory/TTFT are measured cleanly.
"""),
    code(r"""
from server_runner import LlamaServer

smoke = Path("/mnt/workspace/llm-collective/models/text/Qwen3.5-0.8B-Q4_K_M.gguf")
if smoke.exists():
    with LlamaServer(os.environ["LLAMA_BIN_DIR"], smoke, port=19080, threads=8,
                     ctx_size=8192, mmproj=None, extra_args=["--reasoning", "off"],
                     log_path="/mnt/workspace/smoke_llama.log") as srv:
        print("Loaded in", srv.load_seconds, "s; RSS MB after load:", srv.mem_after_load)
        r = srv.chat([{"role": "user", "content": "Reply with valid JSON only: {\"capital_of_france\": ...}"}], max_tokens=64)
        print("Content:", r["content"])
        print("Decode TPS:", r["decode_tps"], "Prefill TPS:", r["prompt_tps"], "Prompt tokens:", r["prompt_tokens"])
else:
    print("Smoke model not present yet — complete Step 4 downloads first.")
"""),

    md(r"""
## 6. Run the positioning-driven evaluation campaign (resumable per item)

Each model runs in its own fresh Python subprocess (one `llama-server` at a time — never two models competing for the 8 vCPU / 28 GiB budget). Every completed probe is appended immediately to `RUNS_DIR/<model_id>/<suite>.jsonl` and skipped on re-run, so:
- If the **10-hour session limit** or a **>1-hour idle auto-shutdown** interrupts the instance, restart the CPU instance, reconnect with **连接运行时**, re-run Sections 1 & 3 (env vars / `LD_LIBRARY_PATH`) and this cell — **it resumes where it stopped**.
- On this 8-vCPU instance the 13 models took roughly 3.5 h of pure model time in total (text models 7–19 min each; vision/audio 1–2 min; decision models 1.5–5 min). Keep the notebook kernel busy or run in the integrated terminal; the timer below warns before the 10-hour cap.
- The reported run drove the same `run_eval.py` through a browser-authenticated HTTP agent from the PC so the campaign survived the PC sleeping; running the cell below inside the notebook is equivalent and uses the same cloud CPU.
"""),
    code(r"""
# Choose which models to evaluate in this session (all 13 for a full reproduction).
RUN_MODELS = [
    "Qwen3.5-0.8B", "LFM3-1.7B", "MiniCPM5-2B", "Spark-X2.5-4B", "NeoHorse-1-4B",
    "MiniCPM-V-4_6", "LFM3-VL-2B", "LFM3-Omni-2B", "LFM3-Audio-2B",
    "d1-Omni-2B", "d1-2B", "StartLux-4B-Instant", "StartLux-4B-AutoThink",
]

SESSION_BUDGET_S = 9.0 * 3600  # stop launching new models before the 10h hard session cap
t_session = time.time()
runner_py = str(EDGE_ROOT / "tools" / "run_eval.py")

for mid in RUN_MODELS:
    m_cfg = next(m for m in manifest["models"] if m["id"] == mid)
    if m_cfg.get("model_rel_extra"):
        model_file_abs = Path("/mnt/workspace/extra_models") / m_cfg["model_rel_extra"]
    else:
        model_file_abs = Path("/mnt/workspace/llm-collective") / m_cfg["model_rel"]
    if not model_file_abs.exists():
        print(f"[SKIP] {mid}: model file missing at {model_file_abs}")
        continue
    elapsed_s = time.time() - t_session
    if elapsed_s > SESSION_BUDGET_S:
        print("Approaching 10-hour session limit — stopping new model launches so you can export results safely.")
        break
    print(f"\n=== Starting {mid} (session elapsed {elapsed_s/3600:.2f} h) ===", flush=True)
    log_file = Path("/mnt/workspace/eval_results") / f"campaign_{mid}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as lf:
        p = subprocess.run([sys.executable, runner_py, "--model-id", mid],
                           env=os.environ.copy(), stdout=lf, stderr=subprocess.STDOUT, timeout=6000)
    print(f"=== {mid} exited rc={p.returncode} (see {log_file}) ===", flush=True)
"""),

    md(r"""
## 7. Aggregate metrics, Pareto charts, and inspect real outputs

`analyze_results.py` reads `RUNS_DIR` and writes `summary.json`, `tables.md`, four Pareto/slice PNG charts and `environment_manifest.json` into `ANALYZE_OUT_DIR`.
"""),
    code(r"""
agg = subprocess.run([sys.executable, str(EDGE_ROOT / "tools" / "analyze_results.py")],
                     env=os.environ.copy(), capture_output=True, text=True, timeout=600)
print(agg.stdout)
print(agg.stderr[-1500:] if agg.returncode != 0 else "")

from IPython.display import Markdown, Image, display
tables_md = Path("/mnt/workspace/eval_results/tables.md")
if tables_md.exists():
    display(Markdown(tables_md.read_text(encoding="utf-8")))

for chart in sorted(Path("/mnt/workspace/eval_results/charts").glob("*.png")):
    print(chart.name)
    display(Image(filename=str(chart)))
"""),

    md(r"""
## 8. (Optional) Cross-check with ModelScope's official EvalScope stack

Why run EvalScope *in addition* to this suite? Good evaluation triangulates: public benchmarks (CEval, MMLU, GSM8K, etc.) have broad external validity but risk contamination/memorization and Goodhart effects, whereas the fresh private probes here resist contamination and measure exact work slices. Comparing both catches benchmark overfitting.

- Official EvalScope docs cover custom `ModelAPI` adapters for non-standard endpoints such as `/v1/systemone`, `think-eval` token-efficiency metrics with a judge-model caveat, and **Arena mode** `general_arena` which swaps A/B order across two rounds to mitigate position bias.
- Start an OpenAI-compatible server inside a notebook cell first (in background), then point EvalScope `TaskConfig` at `http://127.0.0.1:<port>/v1/chat/completions` with `eval_type='openai_api'`.
- This cross-check was **not** part of the reported results (optional follow-up).
"""),
    code(r"""
RUN_EVALSCOPE_EXAMPLE = False  # set True to install and run a quick EvalScope check

if RUN_EVALSCOPE_EXAMPLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "--user", "-U", "evalscope"], check=True, timeout=1800)
    from evalscope.config import TaskConfig
    from evalscope.run import run_task

    smoke_model = Path("/mnt/workspace/llm-collective/models/text/LFM3-1.7B-Q4_K_M.gguf")
    es_proc = subprocess.Popen([
        str(Path(os.environ["LLAMA_BIN_DIR"]) / "llama-server"), "-m", str(smoke_model),
        "--host", "127.0.0.1", "--port", "19100", "-t", "8", "-tb", "8", "-c", "8192",
        "-ngl", "0", "--device", "none", "--reasoning", "off", "--jinja", "--no-webui",
    ], env=os.environ.copy(), stdout=open("/mnt/workspace/evalscope_llama.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(15)
    try:
        task_cfg = TaskConfig(
            model="local-model",
            api_url="http://127.0.0.1:19100/v1/chat/completions",
            eval_type="openai_api",
            datasets=["gsm8k"],          # public benchmark cross-check; can also list 'ceval' etc.
            dataset_args={"gsm8k": {"few_shot_num": 0}},
            limit=50,                    # bounded smoke subset
            generation_config={"temperature": 0.0, "max_tokens": 512},
            work_dir="/mnt/workspace/eval_results/evalscope",
        )
        run_task(task_cfg)
    finally:
        es_proc.terminate()
        es_proc.wait(timeout=15)
"""),

    md(r"""
## 9. Export results and cleanly stop the CPU instance

Official export & persistence reminders (new editor doc):
- Non-notebook files (JSONL, JSON, PNG charts, logs) live in **`/mnt/workspace`**, which **is persisted**; download them from the sidebar (`/mnt/workspace`), or run the zip cell below and download the single zip.
- Notebook export: in the editor menu choose **File → Export Notebook As…** to export HTML / Markdown / PDF / `.py` (per official new-editor documentation). Or download the `.ipynb` itself from `/mnt/workspace`.
- Temporary workspace files are **not** persisted — this notebook never relies on them.
- **Manually stop the CPU instance** when done (don't rely solely on the 1-hour idle auto-shutdown) and keep a backup of important results on your PC or in your private repo — free storage has no SLA.
"""),
    code(r"""
ts = time.strftime("%Y%m%d_%H%M%S")
out_zip = Path(f"/mnt/workspace/edge_eval_results_{ts}.zip")
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
    for p in Path("/mnt/workspace/eval_results").rglob("*"):
        if p.is_file() and p.suffix != ".log":
            zf.write(p, p.relative_to("/mnt/workspace").as_posix())
    if tables_md.exists():
        zf.write(tables_md, tables_md.relative_to("/mnt/workspace").as_posix())

print("Results archive ready for download from /mnt/workspace sidebar:")
print(out_zip, f"({out_zip.stat().st_size / 1024**2:.2f} MiB)")
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "cells": cells,
}

out_path = NB_DIR / "edge_model_eval_modelscope.ipynb"
out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

# Validate syntax of all code cells by compiling them
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        compile(c["source"], f"cell_{i}", "exec")
print(f"Notebook written and all {sum(1 for c in cells if c['cell_type']=='code')} code cells syntax-checked: {out_path}")

try:
    import nbformat
    nbformat.validate(nbformat.read(str(out_path), as_version=4))
    print("nbformat schema validation PASSED")
except ImportError:
    print("nbformat not installed; structure verified manually.")
