#!/usr/bin/env python3
import base64
import hashlib
import secrets
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(r"C:\Users\huaro\WorkBuddy AI\2026-12-25-02-03-50\eval_project")
sys.path.insert(0, str(ROOT / "cloud_agent"))
from cloud_client import Cloud  # noqa: E402

AGENT_SRC = (ROOT / "cloud_agent" / "remote_agent.py").read_bytes()
B64 = base64.b64encode(AGENT_SRC).decode("ascii")
KEY = secrets.token_hex(24)
(ROOT / ".agent_key").write_text(KEY, encoding="utf-8")
print(f"Generated agent key (sha12={hashlib.sha256(KEY.encode()).hexdigest()[:12]}), b64 script len={len(B64)}")

with sync_playwright() as p:
    b = p.chromium.connect_over_cdp("http://127.0.0.1:19222")
    ctx = b.contexts[0]
    page = next(pg for pg in ctx.pages if "modelscope.cn/code/workspace" in pg.url)
    page.bring_to_front()
    f = next(fr for fr in page.frames if "main.html" in fr.url)
    # Click terminal area to focus xterm
    term = f.locator(".xterm").last
    term.click(timeout=10000)
    ta = f.locator("textarea.xterm-helper-textarea").last
    ta.focus()

    def send(line, wait=0.5):
        # clear any partial input line first
        page.keyboard.press("Control+C")
        page.keyboard.press("Control+L")
        page.keyboard.insert_text(line)
        page.keyboard.press("Enter")
        time.sleep(wait)

    # Write key file via python base64 (no special chars in hex key)
    send(f"python3 -c \"open('/mnt/workspace/.agent_key','w').write('{KEY}')\" && chmod 600 /mnt/workspace/.agent_key", 0.8)
    # Clean b64 file
    send("rm -f /mnt/workspace/.agent.b64", 0.5)
    # Send in 3000-char chunks
    n_chunks = (len(B64) + 2999) // 3000
    for i in range(n_chunks):
        chunk = B64[i * 3000:(i + 1) * 3000]
        send(f"echo -n '{chunk}' >> /mnt/workspace/.agent.b64", 0.45)
    send("base64 -d /mnt/workspace/.agent.b64 > /mnt/workspace/remote_agent.py && rm -f /mnt/workspace/.agent.b64", 1.0)
    send("nohup python3 /mnt/workspace/remote_agent.py > /mnt/workspace/agent.log 2>&1 & echo AGENT_STARTED_$!", 2.0)
    time.sleep(5)

# Verify through DSW proxy from Playwright request context
c = Cloud()
for attempt in range(5):
    try:
        st, body = c.health()
        print("Cloud health attempt", attempt, st, body)
        if st == 200 and body.get("ok"):
            r = c.run("sha256sum /mnt/workspace/remote_agent.py; cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null; lscpu | head -n 22; df -h /mnt/workspace; python3 -c 'import psutil, requests, PIL; print(\"core py libs ok\")'")
            print("Cloud check rc:", r.get("rc"))
            print(r.get("stdout"))
            print("stderr:", r.get("stderr", "")[:800])
            local_sha = hashlib.sha256(AGENT_SRC).hexdigest()
            print("Local agent sha256:", local_sha, "match:", local_sha in r.get("stdout", ""))
            break
    except Exception as e:
        print("health err attempt", attempt, str(e)[:200])
    time.sleep(3)
