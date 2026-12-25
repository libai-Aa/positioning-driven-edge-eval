#!/usr/bin/env python3
"""Sequential evaluation campaign on the ModelScope cloud CPU instance only."""
import json, os, subprocess, sys, time
from pathlib import Path

BASE = Path("/mnt/workspace/edge_eval")
OUT = Path("/mnt/workspace/eval_results")
RUNS = OUT / "runs"
OUT.mkdir(parents=True, exist_ok=True)
ENV = os.environ.copy()
ENV.update({
    "LLAMA_BIN_DIR": "/mnt/workspace/llama-bin/llama-b12188",
    "MODEL_ROOT": "/mnt/workspace/llm-collective",
    "MODEL_EXTRA_ROOT": "/mnt/workspace/extra_models",
    "STARTLUX_CFG_ROOT": str(BASE / "startlux_configs"),
    "STARTLUX_REPO": str(BASE / "startlux_pkg"),
    "THREADS": "8",
    "OMP_NUM_THREADS": "8",
    "RUNS_DIR": str(RUNS),
    "ANALYZE_OUT_DIR": str(OUT),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUNBUFFERED": "1",
})
ORDER = [
    "Qwen3.5-0.8B", "LFM3-1.7B", "MiniCPM5-2B", "Spark-X2.5-4B", "NeoHorse-1-4B",
    "LFM3-VL-2B", "LFM3-Audio-2B", "LFM3-Omni-2B", "MiniCPM-V-4_6",
    "d1-2B", "d1-Omni-2B", "StartLux-4B-Instant", "StartLux-4B-AutoThink",
]
only = [x for x in os.environ.get("ONLY_MODELS", "").split(",") if x]
if only:
    ORDER = [m for m in ORDER if m in only]
status_path = OUT / "campaign_status.json"
status = json.loads(status_path.read_text()) if status_path.exists() else {}
for mid in ORDER:
    if status.get(mid, {}).get("rc") == 0:
        print(f"[campaign] skip completed {mid}", flush=True)
        continue
    log_path = OUT / f"campaign_{mid}.log"
    t0 = time.time()
    print(f"[campaign] START {mid} at {time.strftime('%H:%M:%S')}", flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== campaign start {mid} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        lf.flush()
        proc = subprocess.Popen([sys.executable, "-u", str(BASE / "tools" / "run_eval.py"), "--model-id", mid], cwd=str(BASE), env=ENV, stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.wait()
    dt = round(time.time() - t0, 1)
    status[mid] = {"rc": rc, "seconds": dt, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"[campaign] END {mid} rc={rc} {dt}s at {time.strftime('%H:%M:%S')}", flush=True)
print("[campaign] ALL_DONE", flush=True)
