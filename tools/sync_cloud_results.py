#!/usr/bin/env python3
"""Download cloud evaluation artifacts to eval_project/results/cloud_runs/."""
import sys, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cloud_agent"))
from cloud_client import Cloud

DEST = ROOT / "results" / "cloud_runs"

def main():
    c = Cloud()
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    r = c.run("find /mnt/workspace/eval_results -type f", timeout=30)
    files = sorted(x.strip() for x in r.get("stdout", "").splitlines() if x.strip())
    n = 0
    for f in files:
        if only and only not in f:
            continue
        if f.endswith(".log") and "campaign" not in f:
            continue
        rel = f[len("/mnt/workspace/eval_results/"):]
        if "/llama_" in rel:
            continue
        local = DEST / rel
        if local.exists() and local.stat().st_size > 0:
            continue
        try:
            sz = c.download(f, local)
            n += 1
        except Exception as e:
            print("ERR", f, type(e).__name__, str(e)[:120])
    print(f"downloaded {n} new files; total local files:", sum(1 for _ in DEST.rglob("*") if _.is_file()) if DEST.exists() else 0)

if __name__ == "__main__":
    main()
