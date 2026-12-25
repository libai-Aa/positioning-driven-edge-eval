#!/usr/bin/env python3
"""Controller client for the cloud remote_agent via Playwright browser-authenticated HTTP.

Connects to Edge over CDP (so requests carry the user's ModelScope/DSW session cookies),
talks to https://2563858-proxy-18777.dsw-gateway-cn-hangzhou.data.aliyun.com using X-Agent-Key.
All execution happens on ModelScope's cloud CPU instance, never on local CPU.
"""
import base64
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(r"C:\Users\huaro\WorkBuddy AI\2026-12-25-02-03-50\eval_project")
AGENT_URL = "https://dsw-gateway-cn-hangzhou.data.aliyun.com/dsw-2565372/proxy/18777"
class Cloud:
    def __init__(self):
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.connect_over_cdp("http://127.0.0.1:19222")
        self.ctx = self.browser.contexts[0]

    def _hdr(self):
        key = (ROOT / ".agent_key").read_text(encoding="utf-8").strip()
        return {"X-Agent-Key": key}

    def health(self):
        r = self.ctx.request.get(f"{AGENT_URL}/health", headers=self._hdr(), timeout=20000)
        return r.status, r.json()

    def run(self, cmd, cwd="/mnt/workspace", timeout=180, env=None):
        payload = {"cmd": cmd, "cwd": cwd, "timeout": timeout}
        if env:
            payload["env"] = env
        r = self.ctx.request.post(f"{AGENT_URL}/run", data=payload, headers=self._hdr(), timeout=int((timeout + 30) * 1000))
        try:
            return r.json()
        except Exception:
            return {"http_status": r.status, "text": r.text()[:2000]}

    def start(self, cmd, cwd="/mnt/workspace", env=None):
        payload = {"cmd": cmd, "cwd": cwd}
        if env:
            payload["env"] = env
        r = self.ctx.request.post(f"{AGENT_URL}/start", data=payload, headers=self._hdr(), timeout=30000)
        return r.json()

    def job(self, jid):
        r = self.ctx.request.get(f"{AGENT_URL}/job/{jid}", headers=self._hdr(), timeout=30000)
        return r.json()

    def stop_job(self, jid):
        r = self.ctx.request.post(f"{AGENT_URL}/stop_job", data={"job_id": jid}, headers=self._hdr(), timeout=30000)
        return r.json()

    def read(self, path, max_bytes=400000):
        r = self.ctx.request.get(f"{AGENT_URL}/read?path={path}&max_bytes={max_bytes}", headers=self._hdr(), timeout=60000)
        return r.json()

    def write_text(self, remote_path, text, chmod_exec=False):
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        r = self.ctx.request.post(f"{AGENT_URL}/write", data={"path": remote_path, "b64": b64, "chmod_exec": chmod_exec},
                                  headers=self._hdr(), timeout=120000)
        return r.json()

    def write_bytes(self, remote_path, data: bytes, chmod_exec=False):
        b64 = base64.b64encode(data).decode("ascii")
        r = self.ctx.request.post(f"{AGENT_URL}/write", data={"path": remote_path, "b64": b64, "chmod_exec": chmod_exec},
                                  headers=self._hdr(), timeout=180000)
        return r.json()

    def download(self, remote_path, local_path: Path):
        r = self.ctx.request.get(f"{AGENT_URL}/download?path={remote_path}", headers=self._hdr(), timeout=180000)
        if r.status != 200:
            raise RuntimeError(f"download failed {r.status}: {r.text()[:200]}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(r.body())
        return local_path.stat().st_size


if __name__ == "__main__":
    c = Cloud()
    print("health:", c.health())
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        print(json.dumps(c.run(sys.argv[2], timeout=int(sys.argv[3]) if len(sys.argv) > 3 else 60), ensure_ascii=False, indent=2))
