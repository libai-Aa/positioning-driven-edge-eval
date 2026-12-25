#!/usr/bin/env python3
"""Sequential campaign orchestrator.

Runs one model per subprocess (fresh memory space per model), never runs two inference
servers concurrently, checkpoints every item, and only cleans up stray llama-server
processes on OUR reserved evaluation port range (18700-18999).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
RESULTS = ROOT / "results"

ORDER = [
    "Qwen3.5-0.8B",
    "LFM3-1.7B",
    "MiniCPM5-2B",
    "Spark-X2.5-4B",
    "NeoHorse-1-4B",
    "MiniCPM-V-4_6",
    "LFM3-VL-2B",
    "LFM3-Omni-2B",
    "LFM3-Audio-2B",
    "d1-Omni-2B",
    "d1-2B",
    "StartLux-4B-Instant",
    "StartLux-4B-AutoThink",
]

SUITES_OVERRIDE = {
    # eff already completed cleanly for Qwen3.5-0.8B
    "Qwen3.5-0.8B": "text,longctx,think",
}


def cleanup_our_servers():
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            if "llama-server" not in name:
                continue
            cmd = p.info.get("cmdline") or []
            cmd_s = " ".join(cmd)
            for port in range(18700, 19000):
                if f"--port {port}" in cmd_s:
                    p.terminate()
                    try:
                        p.wait(timeout=8)
                    except Exception:
                        p.kill()
                    break
        except Exception:
            pass


def write_status(st: dict):
    st["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / "campaign_status.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    st = {"current": None, "completed": [], "failed": [], "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_status(st)

    # Clear stale text run for Qwen3.5-0.8B so it uses the updated max_tokens
    q_dir = RESULTS / "runs" / "Qwen3.5-0.8B"
    for fname in ("text.jsonl", "text_summary.json"):
        f = q_dir / fname
        if f.exists():
            f.unlink()

    for mid in ORDER:
        st["current"] = mid
        write_status(st)

        # Ensure no leftover server on our port range from a prior crashed child
        cleanup_our_servers()
        for _ in range(4):
            avail_gb = psutil.virtual_memory().available / (1024 ** 3)
            if avail_gb >= 4.0:
                break
            print(f"Low available RAM ({avail_gb:.2f} GiB); waiting 15s before {mid}", flush=True)
            time.sleep(15)

        log_fp = RESULTS / f"campaign_{mid}.log"
        cmd = [sys.executable, str(TOOLS / "run_eval.py"), "--model-id", mid]
        if mid in SUITES_OVERRIDE:
            cmd += ["--suites", SUITES_OVERRIDE[mid]]
        print(f"\n[campaign {time.strftime('%H:%M:%S')}] START {mid}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        with open(log_fp, "w", encoding="utf-8") as lf:
            try:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=5400)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -999
                print(f"[campaign] TIMEOUT for {mid} after 5400s", flush=True)
        cleanup_our_servers()
        elapsed = round(time.time() - t0, 1)
        # Treat non-zero rc or fatal_error.txt as failed (summaries still preserved)
        fatal_f = RESULTS / "runs" / mid / "fatal_error.txt"
        if rc != 0 or fatal_f.exists():
            st["failed"].append({"model": mid, "rc": rc, "elapsed_s": elapsed})
            print(f"[campaign] DONE-WITH-ERROR {mid} rc={rc} elapsed={elapsed}s", flush=True)
        else:
            st["completed"].append({"model": mid, "elapsed_s": elapsed})
            print(f"[campaign] DONE-OK {mid} elapsed={elapsed}s", flush=True)
        write_status(st)

    st["current"] = None
    st["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_status(st)
    print("[campaign] ALL MODELS PROCESSED", flush=True)


if __name__ == "__main__":
    main()
