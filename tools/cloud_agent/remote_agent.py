#!/usr/bin/env python3
"""Stdlib-only remote execution & file agent running ON ModelScope cloud CPU (DSW instance).

Bound on container port 18777; reached from controller through DSW's official per-port
HTTPS proxy. Authenticated by a random per-session X-Agent-Key header in addition to
DSW's own session-cookie gateway auth.
"""
import base64
import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 18777
KEY_FILE = Path("/mnt/workspace/.agent_key")
JOBS_DIR = Path("/mnt/workspace/.agent_jobs")
JOBS_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_KEY = KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else "changeme"
PROCS = {}


def safe_path(p: str) -> Path:
    pp = Path(p).resolve()
    # Restrict to /mnt/workspace and /tmp (runtime scratch) for safety
    if not (str(pp).startswith("/mnt/workspace") or str(pp).startswith("/tmp")):
        raise ValueError("path outside allowed roots: " + str(pp))
    return pp


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep agent.log small

    def _auth_ok(self) -> bool:
        if self.headers.get("X-Agent-Key") != EXPECTED_KEY:
            self.send_response(403)
            self.end_headers()
            return False
        return True

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            # unauthenticated health check (only confirms liveness, reveals no secrets)
            self._json({"alive": True, "host": socket.gethostname()})
            return
        if not self._auth_ok():
            return
        if self.path == "/health":
            self._json({"ok": True, "host": socket.gethostname(), "cwd": os.getcwd()})
            return
        if self.path.startswith("/job/"):
            jid = self.path.split("/")[-1]
            d = JOBS_DIR / jid
            rc_f = d / "rc"
            out_f = d / "out.log"
            rec = {"id": jid, "done": rc_f.exists()}
            if rc_f.exists():
                try:
                    rec["rc"] = int(rc_f.read_text().strip())
                except Exception:
                    rec["rc"] = -1
            if out_f.exists():
                sz = out_f.stat().st_size
                with open(out_f, "rb") as f:
                    if sz > 16000:
                        f.seek(max(0, sz - 12000))
                    rec["tail"] = f.read().decode("utf-8", errors="replace")
                rec["log_bytes"] = sz
            # also check proc alive if in memory
            p = PROCS.get(jid)
            if p is not None:
                rec["poll"] = p.poll()
                if p.poll() is not None and rc_f.exists() is False:
                    rec["done"] = True
                    rec["rc"] = p.returncode
            self._json(rec)
            return
        if self.path.startswith("/read"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            fp = safe_path(q["path"][0])
            max_b = int(q.get("max_bytes", ["400000"])[0])
            if not fp.exists():
                self._json({"error": "not found"}, status=404)
                return
            raw = fp.read_bytes()
            if len(raw) > max_b:
                raw = raw[-max_b:]
            self._json({"path": str(fp), "size": fp.stat().st_size, "text": raw.decode("utf-8", errors="replace")})
            return
        if self.path.startswith("/download"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            fp = safe_path(q["path"][0])
            if not fp.exists():
                self._json({"error": "not found"}, status=404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(fp.stat().st_size))
            self.end_headers()
            with open(fp, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return
        self._json({"error": "unknown route"}, status=404)

    def do_POST(self):
        if not self._auth_ok():
            return
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        try:
            if self.path == "/run":
                body = json.loads(raw.decode("utf-8"))
                cmd = body["cmd"]
                cwd = body.get("cwd") or "/mnt/workspace"
                timeout = min(float(body.get("timeout", 60)), 240)
                extra_env = body.get("env") or {}
                env = os.environ.copy()
                env.update({k: str(v) for k, v in extra_env.items()})
                t0 = time.time()
                try:
                    p = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
                    self._json({"rc": p.returncode, "stdout": p.stdout[-30000:], "stderr": p.stderr[-15000:], "wall_s": round(time.time() - t0, 2)})
                except subprocess.TimeoutExpired as e:
                    self._json({"rc": -999, "timeout": True, "stdout": (e.stdout or "")[-15000:] if isinstance(e.stdout, str) else "", "wall_s": round(time.time() - t0, 2)})
                return
            if self.path == "/start":
                body = json.loads(raw.decode("utf-8"))
                cmd = body["cmd"]
                cwd = body.get("cwd") or "/mnt/workspace"
                extra_env = body.get("env") or {}
                jid = f"j{int(time.time())}_{os.urandom(3).hex()}"
                d = JOBS_DIR / jid
                d.mkdir(parents=True, exist_ok=True)
                (d / "cmd.txt").write_text(cmd, encoding="utf-8")
                env = os.environ.copy()
                env.update({k: str(v) for k, v in extra_env.items()})
                log_f = open(d / "out.log", "w", encoding="utf-8")
                wrapper = f"( {cmd} ) ; echo $? > {d}/rc"
                proc = subprocess.Popen(["bash", "-c", wrapper], cwd=cwd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                PROCS[jid] = proc
                self._json({"job_id": jid, "pid": proc.pid, "dir": str(d)})
                return
            if self.path == "/write":
                body = json.loads(raw.decode("utf-8"))
                fp = safe_path(body["path"])
                fp.parent.mkdir(parents=True, exist_ok=True)
                data = base64.b64decode(body["b64"])
                fp.write_bytes(data)
                if body.get("chmod_exec"):
                    fp.chmod(0o755)
                self._json({"written": str(fp), "bytes": len(data)})
                return
            if self.path == "/stop_job":
                body = json.loads(raw.decode("utf-8"))
                jid = body["job_id"]
                p = PROCS.get(jid)
                if p and p.poll() is None:
                    try:
                        os.killpg(os.getpgid(p.pid), 9)
                    except Exception:
                        p.kill()
                    self._json({"stopped": jid})
                else:
                    self._json({"not_running": jid})
                return
            self._json({"error": "unknown route"}, status=404)
        except Exception as e:
            self._json({"error": str(e)}, status=500)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    print(f"Remote agent listening on 0.0.0.0:{PORT} host={socket.gethostname()}", flush=True)
    srv.serve_forever()
