#!/usr/bin/env python3
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server_runner import LlamaServer

BIN_DIR = r"D:\Downloads\llama_b10903"

candidates = [
    ("Qwen3.5-0.8B", r"D:\llm-collective\models\text\Qwen3.5-0.8B-Q4_K_M.gguf", None, []),
    ("LFM3-1.7B", r"D:\llm-collective\models\text\LFM3-1.7B-Q4_K_M.gguf", None, ["--chat-template-kwargs", '{"enable_thinking": false}']),
    ("MiniCPM5-2B", r"D:\llm-collective\models\text\MiniCPM5-2B-Q8_0.gguf", None, []),
    ("Spark-X2.5-4B", r"D:\llm-collective\models\text\Spark-X2.5-4B-Q4_K_M.gguf", None, ["--chat-template-kwargs", '{"enable_thinking": false}']),
    ("NeoHorse-1-4B", r"D:\llm-collective\models\text\NeoHorse-1-4B-Q4_K_M.gguf", None, ["--chat-template-kwargs", '{"enable_thinking": false}']),
    ("StartLux-4B-Instant", r"D:\llm-collective\models\text\StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf", None, []),
    ("StartLux-4B-AutoThink", r"D:\llm-collective\models\text\StartLux-Decision-v1.1-4B-AutoThink-Q8_0.gguf", None, []),
    ("LFM3-VL-2B", r"D:\llm-collective\models\vision\LFM3-VL-2B-Q8_0.gguf", r"D:\llm-collective\models\vision\mmproj-LFM3-VL-2B-Q8_0.gguf", ["--chat-template-kwargs", '{"enable_thinking": false}']),
    ("LFM3-Omni-2B", r"D:\llm-collective\models\vision\LFM3-Omni-2B-Q8_0.gguf", r"D:\llm-collective\models\vision\mmproj-LFM3-Omni-2B-Q8_0.gguf", []),
    ("LFM3-Audio-2B", r"D:\llm-collective\models\audio\LFM3-Audio-2B-Q8_0.gguf", r"D:\llm-collective\models\audio\mmproj-LFM3-Audio-2B-Q8_0.gguf", []),
    ("d1-2B", r"D:\llm-collective\models\decision\d1-2B-Q8_0.gguf", r"D:\llm-collective\models\decision\mmproj-d1-2B-Q8_0.gguf", []),
    ("d1-Omni-2B", r"D:\llm-collective\models\decision\d1-Omni-2B-Q8_0.gguf", r"D:\llm-collective\models\decision\mmproj-d1-Omni-2B-Q8_0.gguf", []),
    ("MiniCPM-V-4_6", r"D:\models\minicpm-v46\MiniCPM-V-4_6-Q8_0.gguf", r"D:\models\minicpm-v46\mmproj-model-f16.gguf", []),
    ("YuE2-3B", r"D:\llm-collective\models\audio\yue2\YuE2-3B-Q6_K.gguf", None, []),
    ("MiniCPM5-DSpark", r"D:\llm-collective\models\draft\MiniCPM5-2.6B-DSpark.gguf", None, []),
]

results = []
out_path = Path(r"C:\Users\huaro\WorkBuddy AI\2026-12-25-02-03-50\eval_project\results\smoke_results.json")
for i, (label, model, mmproj, extra) in enumerate(candidates):
    port = 18100 + i
    print(f"=== Smoke: {label} ===", flush=True)
    entry = {"label": label, "model": model, "mmproj": mmproj, "extra_args": extra}
    t0 = time.perf_counter()
    try:
        with LlamaServer(BIN_DIR, model, port=port, threads=8, ctx_size=4096, mmproj=mmproj,
                         extra_args=extra, log_path=rf"C:\Users\huaro\WorkBuddy AI\2026-12-25-02-03-50\eval_project\results\smoke_{label}.log") as srv:
            entry["load"] = {"load_seconds": srv.load_seconds, "mem_after_load": srv.mem_after_load}
            offloaded_line = [l for l in srv.startup_log_tail.splitlines() if "offload" in l.lower() or "device" in l.lower()][:8]
            entry["device_log_lines"] = offloaded_line
            r = srv.chat([{"role": "user", "content": "Reply with exactly one word: PONG"}], max_tokens=32)
            entry["text_reply"] = r["content"][:300]
            entry["reasoning_head"] = r["reasoning_content"][:200]
            entry["timing"] = {k: r[k] for k in ("wall_ms", "prompt_tokens", "completion_tokens", "prompt_tps", "decode_tps")}
            entry["ok"] = True
    except Exception as e:
        entry["ok"] = False
        entry["error"] = str(e)[:1200]
    print(json.dumps({k: v for k, v in entry.items() if k != "load"}, ensure_ascii=False)[:900], flush=True)
    results.append(entry)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
