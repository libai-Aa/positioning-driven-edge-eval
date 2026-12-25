#!/usr/bin/env python3
"""Upload all 19 model files to the private ModelScope repo in priority order, with retries."""
import sys, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".venv-ms" / "Lib" / "site-packages"))
from modelscope.hub.api import HubApi

REPO = "zhijinghw2026/edge-eval-ggufs"
LLM = Path(r"D:/llm-collective")
EXTRA = Path(r"D:/models")

# (local_path, repo_path, cloud_abs_path_after_download)
FILES = [
    (LLM / "models/text/Qwen3.5-0.8B-Q4_K_M.gguf", "llm-collective/models/text/Qwen3.5-0.8B-Q4_K_M.gguf"),
    (LLM / "models/text/LFM3-1.7B-Q4_K_M.gguf", "llm-collective/models/text/LFM3-1.7B-Q4_K_M.gguf"),
    (LLM / "models/vision/mmproj-LFM3-VL-2B-Q8_0.gguf", "llm-collective/models/vision/mmproj-LFM3-VL-2B-Q8_0.gguf"),
    (LLM / "models/vision/LFM3-VL-2B-Q8_0.gguf", "llm-collective/models/vision/LFM3-VL-2B-Q8_0.gguf"),
    (LLM / "models/audio/mmproj-LFM3-Audio-2B-Q8_0.gguf", "llm-collective/models/audio/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
    (LLM / "models/audio/LFM3-Audio-2B-Q8_0.gguf", "llm-collective/models/audio/LFM3-Audio-2B-Q8_0.gguf"),
    (LLM / "models/decision/mmproj-d1-2B-Q8_0.gguf", "llm-collective/models/decision/mmproj-d1-2B-Q8_0.gguf"),
    (LLM / "models/decision/d1-2B-Q8_0.gguf", "llm-collective/models/decision/d1-2B-Q8_0.gguf"),
    (EXTRA / "minicpm-v46/mmproj-model-f16.gguf", "extra_models/minicpm-v46/mmproj-model-f16.gguf"),
    (EXTRA / "minicpm-v46/MiniCPM-V-4_6-Q8_0.gguf", "extra_models/minicpm-v46/MiniCPM-V-4_6-Q8_0.gguf"),
    (LLM / "models/text/MiniCPM5-2B-Q8_0.gguf", "llm-collective/models/text/MiniCPM5-2B-Q8_0.gguf"),
    (LLM / "models/text/Spark-X2.5-4B-Q4_K_M.gguf", "llm-collective/models/text/Spark-X2.5-4B-Q4_K_M.gguf"),
    (LLM / "models/text/NeoHorse-1-4B-Q4_K_M.gguf", "llm-collective/models/text/NeoHorse-1-4B-Q4_K_M.gguf"),
    (LLM / "models/vision/mmproj-LFM3-Omni-2B-Q8_0.gguf", "llm-collective/models/vision/mmproj-LFM3-Omni-2B-Q8_0.gguf"),
    (LLM / "models/vision/LFM3-Omni-2B-Q8_0.gguf", "llm-collective/models/vision/LFM3-Omni-2B-Q8_0.gguf"),
    (LLM / "models/decision/mmproj-d1-Omni-2B-Q8_0.gguf", "llm-collective/models/decision/mmproj-d1-Omni-2B-Q8_0.gguf"),
    (LLM / "models/decision/d1-Omni-2B-Q8_0.gguf", "llm-collective/models/decision/d1-Omni-2B-Q8_0.gguf"),
    (LLM / "models/text/StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf", "llm-collective/models/text/StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf"),
    (LLM / "models/text/StartLux-Decision-v1.1-4B-AutoThink-Q8_0.gguf", "llm-collective/models/text/StartLux-Decision-v1.1-4B-AutoThink-Q8_0.gguf"),
]

def main():
    token = (ROOT / ".ms_token").read_text(encoding="utf-8").strip()
    api = HubApi()
    api.login(token)
    status_path = ROOT / "results" / "upload_status.json"
    done = set()
    if status_path.exists():
        done = set(json.loads(status_path.read_text(encoding="utf-8")).get("done", []))
    status = {"done": sorted(done), "failed": []}
    for lp, rp in FILES:
        if rp in done:
            print(f"SKIP {rp}", flush=True)
            continue
        size = lp.stat().st_size if lp.exists() else -1
        print(f"START {rp} {size/1024/1024:.1f} MiB", flush=True)
        ok = False
        for attempt in range(1, 4):
            t0 = time.time()
            try:
                api.upload_file(repo_id=REPO, path_or_fileobj=str(lp), path_in_repo=rp)
                dt = time.time() - t0
                print(f"OK {rp} {dt:.1f}s {size/1024/1024/max(dt,0.01):.2f} MiB/s", flush=True)
                done.add(rp)
                status["done"] = sorted(done)
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                ok = True
                break
            except Exception as e:
                print(f"ERR attempt {attempt} {rp}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                time.sleep(5)
        if not ok:
            status["failed"].append(rp)
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(f"FAILED {rp}", flush=True)
    print("ALL_DONE", flush=True)

if __name__ == "__main__":
    main()
