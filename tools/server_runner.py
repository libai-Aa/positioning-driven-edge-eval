#!/usr/bin/env python3
"""CPU-only llama-server lifecycle manager with memory and timing capture.

Works identically on Windows (local llama.cpp binaries) and Linux (ModelScope CPU workspace).
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import psutil
import requests

class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]

def get_process_mem_mb(proc: subprocess.Popen) -> dict:
    if sys.platform.startswith("win"):
        pmc = ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(ProcessMemoryCounters)
        # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ = 0x0400 | 0x0010
        h = ctypes.windll.kernel32.OpenProcess(0x0410, False, proc.pid)
        if h:
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            ctypes.windll.kernel32.CloseHandle(h)
            if ok:
                return {
                    "rss_working_set_mb": round(pmc.WorkingSetSize / 1048576, 1),
                    "peak_working_set_mb": round(pmc.PeakWorkingSetSize / 1048576, 1),
                    "peak_commit_mb": round(pmc.PeakPagefileUsage / 1048576, 1),
                }
    p = psutil.Process(proc.pid)
    rss = p.memory_info().rss / 1048576
    hwm_mb = rss
    status_path = Path(f"/proc/{proc.pid}/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                hwm_mb = float(line.split()[1]) / 1024.0
                break
    return {"rss_working_set_mb": round(rss, 1), "peak_working_set_mb": round(hwm_mb, 1), "peak_commit_mb": round(p.memory_info().rss / 1048576, 1)}

class LlamaServer:
    def __init__(self, binary_dir: str | Path, model_path: str | Path, port: int = 18080,
                 threads: int = 8, ctx_size: int = 8192, mmproj: Optional[str | Path] = None,
                 extra_args: Optional[list[str]] = None, log_path: Optional[str | Path] = None,
                 env_extra: Optional[dict] = None):
        self.binary_dir = Path(binary_dir)
        self.model_path = Path(model_path)
        self.port = port
        self.threads = threads
        self.ctx_size = ctx_size
        self.mmproj = Path(mmproj) if mmproj else None
        self.extra_args = extra_args or []
        self.log_path = Path(log_path) if log_path else None
        self.env_extra = env_extra or {}
        self.proc: Optional[subprocess.Popen] = None
        self.base_url = f"http://127.0.0.1:{port}"
        self.load_seconds: Optional[float] = None
        self.mem_after_load: dict = {}
        self.startup_log_tail = ""

    def start(self, timeout: float = 180) -> dict:
        exe = self.binary_dir / ("llama-server.exe" if sys.platform.startswith("win") else "llama-server")
        cmd = [
            str(exe), "-m", str(self.model_path),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-t", str(self.threads), "-tb", str(self.threads),
            "-c", str(self.ctx_size),
            "-ngl", "0",
            "-np", "1",
            "--jinja",
            "--metrics",
            "--no-webui",
            "--temp", "0",
        ]
        if self.mmproj:
            cmd += ["--mmproj", str(self.mmproj), "--no-mmproj-offload"]
        cmd += ["--device", "none"]
        cmd += self.extra_args
        env = os.environ.copy()
        # Hard-disable CUDA offload; --device none and -ngl 0 keep all layers on CPU
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = str(self.threads)
        if not sys.platform.startswith("win"):
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = str(self.binary_dir) + ((":" + ld) if ld else "")
        env.update(self.env_extra)
        log_file = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.PIPE
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, text=True)
        self._log_file = log_file if log_file is not subprocess.PIPE else None
        self._cmd = cmd
        deadline = t0 + timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                out = ""
                if self._log_file:
                    self._log_file.flush()
                    out = Path(self.log_path).read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}): {out[-2500:]}")
            try:
                r = requests.get(f"{self.base_url}/health", timeout=3)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    self.load_seconds = round(time.perf_counter() - t0, 3)
                    time.sleep(0.5)
                    self.mem_after_load = get_process_mem_mb(self.proc)
                    break
            except Exception:
                pass
            time.sleep(1.0)
        else:
            self.stop()
            raise TimeoutError("llama-server did not become healthy in time")
        if self.log_path and Path(self.log_path).exists():
            self.startup_log_tail = Path(self.log_path).read_text(encoding="utf-8", errors="replace")[-6000:]
        return {"load_seconds": self.load_seconds, "mem_after_load": self.mem_after_load, "cmd": cmd}

    def chat(self, messages, max_tokens=256, temperature=0.0, response_format=None,
             tools=None, tool_choice=None, chat_template_kwargs=None, top_p=1.0, timeout=240,
             cache_prompt=False, extra_payload=None):
        payload = {
            "model": "local-model",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
            "cache_prompt": cache_prompt,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if extra_payload:
            payload.update(extra_payload)
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        mem = get_process_mem_mb(self.proc) if self.proc else {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": msg.get("tool_calls"),
            "finish_reason": choice.get("finish_reason"),
            "wall_ms": round(wall_ms, 2),
            "ttft_ms": round(timings.get("prompt_ms", 0), 2),  # non-stream prompt processing latency
            "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n")),
            "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n")),
            "prompt_tps": timings.get("prompt_per_second"),
            "decode_tps": timings.get("predicted_per_second"),
            "predicted_ms": timings.get("predicted_ms"),
            "mem": mem,
            "raw_message": {k: v for k, v in msg.items() if k in ("content", "reasoning_content", "reasoning", "tool_calls", "role")},
        }

    def complete(self, prompt, max_tokens=128, temperature=0.0, stop=None):
        payload = {
            "prompt": prompt, "n_predict": max_tokens, "temperature": temperature,
            "top_k": 1 if temperature == 0 else 40, "cache_prompt": False, "stream": False,
        }
        if stop:
            payload["stop"] = stop
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/completion", json=payload, timeout=180)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        d = r.json()
        t = d.get("timings") or {}
        return {
            "content": d.get("content", ""),
            "wall_ms": round(wall_ms, 2),
            "prompt_tokens": t.get("prompt_n"),
            "completion_tokens": t.get("predicted_n"),
            "prompt_tps": t.get("prompt_per_second"),
            "decode_tps": t.get("predicted_per_second"),
            "ttft_ms": t.get("prompt_ms"),
            "mem": get_process_mem_mb(self.proc) if self.proc else {},
        }

    def chat_timed(self, messages, max_tokens=128, temperature=0.0, chat_template_kwargs=None, timeout=300, cache_prompt=False):
        """Streaming request to measure true end-to-end TTFT and decode rate."""
        payload = {
            "model": "local-model", "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": 1.0, "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": cache_prompt,
        }
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        t0 = time.perf_counter()
        first_token_t = None
        content_parts, reasoning_parts = [], []
        usage, timings = {}, {}
        finish_reason = None
        with requests.post(f"{self.base_url}/v1/chat/completions", json=payload, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    dc = delta.get("content") or ""
                    dr = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (dc or dr) and first_token_t is None:
                        first_token_t = time.perf_counter()
                    if dc:
                        content_parts.append(dc)
                    if dr:
                        reasoning_parts.append(dr)
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
        end_t = time.perf_counter()
        ttft_ms = (first_token_t - t0) * 1000 if first_token_t else None
        decode_ms = (end_t - first_token_t) * 1000 if first_token_t else None
        mem = get_process_mem_mb(self.proc) if self.proc else {}
        return {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "finish_reason": finish_reason,
            "wall_ms": round((end_t - t0) * 1000, 2),
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "ttft_note": "includes first reasoning token" if (reasoning_parts and first_token_t) else None,
            "decode_tps_wall": round(1000.0 * (usage.get("completion_tokens", 0) - 1) / decode_ms, 2) if decode_ms and decode_ms > 0 else None,
            "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n")),
            "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n")),
            "prompt_tps": timings.get("prompt_per_second"),
            "decode_tps_server": timings.get("predicted_per_second"),
            "mem": mem,
        }

    def tokenize(self, text, add_special=False):
        r = requests.post(f"{self.base_url}/tokenize", json={"content": text, "add_special": add_special}, timeout=30)
        r.raise_for_status()
        return r.json().get("tokens", [])

    def completion_raw(self, payload, timeout=180):
        t0 = time.perf_counter()
        body = {"cache_prompt": False, "stream": False, "n_predict": 1, "temperature": 0.0}
        body.update(payload)
        r = requests.post(f"{self.base_url}/completion", json=body, timeout=timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        d = r.json()
        d["_wall_ms"] = round(wall_ms, 2)
        return d

    def systemone(self, payload, timeout=300):
        t0 = time.perf_counter()
        body = {"model": "local-model"}
        body.update(payload)
        r = requests.post(f"{self.base_url}/v1/systemone", json=body, timeout=timeout)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        mem = get_process_mem_mb(self.proc) if self.proc else {}
        return {
            "status": r.status_code,
            "wall_ms": round(wall_ms, 2),
            "json": r.json() if "application/json" in r.headers.get("content-type", "") else None,
            "text": r.text[:800] if r.status_code != 200 else None,
            "mem": mem,
        }

    def slots(self):
        r = requests.get(f"{self.base_url}/slots", timeout=10)
        return r.json() if r.status_code == 200 else []

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        if getattr(self, "_log_file", None):
            self._log_file.close()
            self._log_file = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
