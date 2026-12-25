#!/usr/bin/env python3
import base64
import io
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server_runner import LlamaServer

ROOT = Path(r"C:\Users\huaro\WorkBuddy AI\2026-12-25-02-03-50\eval_project")
BIN = str(ROOT / "runtime" / "cpu-b12188")

# Check non-causal flag in StartLux GGUF metadata raw header
def has_noncausal_kv(path):
    with open(path, 'rb') as f:
        head = f.read(65536)
    return b"qwen35.attention.causal" in head

print("StartLux Instant GGUF contains qwen35.attention.causal key:", has_noncausal_kv(r"D:\llm-collective\models\text\StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf"))

# Make a simple synthetic image with crisp text and chart bars for vision smoke test
img = Image.new("RGB", (640, 360), "white")
d = ImageDraw.Draw(img)
d.rectangle([40, 180, 120, 320], fill=(40, 100, 200))
d.rectangle([160, 100, 240, 320], fill=(220, 60, 50))
d.rectangle([280, 240, 360, 320], fill=(50, 170, 90))
d.text((40, 20), "Warehouse Q3: North=120, South=240", fill="black")
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
data_uri = f"data:image/png;base64,{b64}"
tmp_img = ROOT / "results" / "smoke_vision.png"
tmp_img.write_bytes(buf.getvalue())

out = []

tests = [
    ("LFM3-1.7B", r"D:\llm-collective\models\text\LFM3-1.7B-Q4_K_M.gguf", None, ["--reasoning", "off"], "text"),
    ("LFM3-VL-2B", r"D:\llm-collective\models\vision\LFM3-VL-2B-Q8_0.gguf", r"D:\llm-collective\models\vision\mmproj-LFM3-VL-2B-Q8_0.gguf", ["--reasoning", "off"], "image"),
    ("LFM3-Omni-2B", r"D:\llm-collective\models\vision\LFM3-Omni-2B-Q8_0.gguf", r"D:\llm-collective\models\vision\mmproj-LFM3-Omni-2B-Q8_0.gguf", [], "image"),
    ("d1-2B", r"D:\llm-collective\models\decision\d1-2B-Q8_0.gguf", r"D:\llm-collective\models\decision\mmproj-d1-2B-Q8_0.gguf", [], "text"),
    ("MiniCPM-V-4_6", r"D:\models\minicpm-v46\MiniCPM-V-4_6-Q8_0.gguf", r"D:\models\minicpm-v46\mmproj-model-f16.gguf", ["--reasoning", "off"], "image"),
]

for i, (name, model, mmproj, extra, mode) in enumerate(tests):
    port = 18300 + i
    rec = {"name": name, "mode": mode}
    try:
        with LlamaServer(BIN, model, port=port, threads=8, ctx_size=8192, mmproj=mmproj, extra_args=extra,
                         log_path=str(ROOT / f"results" / f"b12188_{name}.log")) as srv:
            rec["load_seconds"] = srv.load_seconds
            rec["mem_after_load"] = srv.mem_after_load
            if mode == "image":
                msgs = [{"role": "user", "content": [
                    {"type": "text", "text": "What are the numbers after North and South in the image? Reply in JSON with keys north and south as integers only."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ]}]
            else:
                msgs = [{"role": "user", "content": "Output valid JSON only: {\"capital_of_france\": \"...\"}"}]
            r = srv.chat(msgs, max_tokens=128)
            rec["content"] = r["content"][:500]
            rec["reasoning"] = r["reasoning_content"][:200]
            rec["timing"] = {k: r[k] for k in ("wall_ms", "prompt_tokens", "completion_tokens", "decode_tps")}
            rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = str(e)[:800]
    print(name, json.dumps(rec, ensure_ascii=False)[:800], flush=True)
    out.append(rec)

# Test native StartLux Instant + startlux-decide service over CPU llama-server
for label, model, cfg, extra in [
    ("StartLux-Instant-Native", r"D:\llm-collective\models\text\StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf",
     r"D:\llm-collective\configs\startlux-bf16",
     ["--ctx-checkpoints", "0", "-b", "8192", "-ub", "8192", "--flash-attn", "off"]),
    ("StartLux-AutoThink-Native", r"D:\llm-collective\models\text\StartLux-Decision-v1.1-4B-AutoThink-Q8_0.gguf",
     r"D:\llm-collective\configs\startlux-autothink-bf16",
     ["--ctx-checkpoints", "0", "-b", "8192", "-ub", "8192", "--flash-attn", "off"]),
]:
    port = 18350 if "Instant" in label else 18351
    dport = 18450 if "Instant" in label else 18451
    rec = {"name": label}
    try:
        with LlamaServer(BIN, model, port=port, threads=8, ctx_size=16384, mmproj=None, extra_args=extra,
                         log_path=str(ROOT / f"results" / f"b12188_{label}_llama.log")) as srv:
            import os
            env = os.environ.copy()
            env["STARTLUX_LLAMACPP_BIDIR"] = "server"
            logf = open(ROOT / f"results" / f"{label}_decide.log", "w", encoding="utf-8")
            dp = subprocess.Popen([
                r"D:\Hermes\hermes-agent\venv\Scripts\startlux-decide.exe", "serve",
                "--model", cfg, "--backend", "llamacpp",
                "--llamacpp-url", f"http://127.0.0.1:{port}",
                "--host", "127.0.0.1", "--port", str(dport),
            ], env=env, stdout=logf, stderr=subprocess.STDOUT)
            try:
                ok = False
                t0 = time.time()
                while time.time() - t0 < 60:
                    try:
                        r = requests.get(f"http://127.0.0.1:{dport}/health", timeout=2)
                        if r.status_code == 200:
                            ok = True
                            break
                    except Exception:
                        pass
                    if dp.poll() is not None:
                        break
                    time.sleep(1)
                if not ok:
                    logf.flush()
                    txt = Path(logf.name).read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError("decide server failed health: " + txt[-1500:])
                payload = {
                    "state": {"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."},
                    "questions": {
                        "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                                 "criteria": {"billing": "Payments and refunds", "shipping": "Delivery", "technical": "App and login"}},
                        "urgent": {"type": "noul", "instructions": "Should this ticket be answered today?"},
                        "severity": {"type": "score", "instructions": "How severe is the impact?",
                                     "criteria": ["cosmetic", "annoying", "blocks the customer"]},
                    },
                }
                if "Instant" in label:
                    payload["think_mode"] = "never"
                t1 = time.perf_counter()
                resp = requests.post(f"http://127.0.0.1:{dport}/v1/systemone", json=payload, timeout=120)
                rec["native_ms"] = round((time.perf_counter() - t1) * 1000, 1)
                rec["native_status"] = resp.status_code
                rec["native_json"] = resp.json() if resp.status_code == 200 else resp.text[:500]
                rec["ok"] = resp.status_code == 200
            finally:
                dp.terminate()
                try:
                    dp.wait(timeout=10)
                except Exception:
                    dp.kill()
                logf.close()
    except Exception as e:
        rec["ok"] = False
        rec["error"] = str(e)[:1000]
    print(label, json.dumps(rec, ensure_ascii=False)[:1200], flush=True)
    out.append(rec)

# Test audio with llama-mtmd-cli for LFM3-Audio-2B (ASR on real local WAV clips)
wav = r"D:\llm-collective\models\asr\sensevoice\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17\test_wavs\zh.wav"
cmd = [str(Path(BIN) / "llama-mtmd-cli.exe"), "-m", r"D:\llm-collective\models\audio\LFM3-Audio-2B-Q8_0.gguf",
       "--mmproj", r"D:\llm-collective\models\audio\mmproj-LFM3-Audio-2B-Q8_0.gguf",
       "--audio", wav, "-p", "Transcribe the speech verbatim in its original language. Output only the transcription.",
       "-t", "8", "-c", "8192", "-ngl", "0", "--device", "none", "--no-mmproj-offload", "-n", "128", "--temp", "0", "--no-warmup"]
t0 = time.perf_counter()
p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
out.append({"name": "LFM3-Audio-2B-CLI-ASR", "rc": p.returncode, "wall_s": round(time.perf_counter() - t0, 2),
            "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-1200:]})
print("LFM3-Audio CLI rc=", p.returncode, p.stdout[-800:], flush=True)

(ROOT / "results" / "b12188_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
