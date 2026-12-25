#!/usr/bin/env python3
"""Tiny CLI for the ModelScope cloud agent.

Usage:
  python tools/cloud_cli.py health
  python tools/cloud_cli.py run "<cmd>" [timeout]
  python tools/cloud_cli.py start "<cmd>" [timeout]     # background, prints job id
  python tools/cloud_cli.py job <job_id>
  python tools/cloud_cli.py read <remote_path> [max_bytes]
  python tools/cloud_cli.py put <local_path> <remote_path>
  python tools/cloud_cli.py get <remote_path> <local_path>
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cloud_agent"))
from cloud_client import Cloud


def main():
    c = Cloud()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "health"
    if cmd == "health":
        st, body = c.health()
        print(st, json.dumps(body, ensure_ascii=False)[:1500])
    elif cmd == "run":
        t = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        r = c.run(sys.argv[2], timeout=t)
        print(json.dumps(r, ensure_ascii=False)[:200000])
    elif cmd == "start":
        env = None
        if len(sys.argv) > 3 and sys.argv[3] != "-":
            env = json.loads(sys.argv[3])
        r = c.start(sys.argv[2], env=env)
        print(json.dumps(r, ensure_ascii=False)[:2000])
    elif cmd == "job":
        r = c.job(sys.argv[2])
        print(json.dumps(r, ensure_ascii=False)[:200000])
    elif cmd == "read":
        mb = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
        r = c.read(sys.argv[2], max_bytes=mb)
        print(json.dumps(r, ensure_ascii=False)[:200000])
    elif cmd == "put":
        data = Path(sys.argv[2]).read_bytes()
        r = c.write_bytes(sys.argv[3], data)
        print(json.dumps(r, ensure_ascii=False)[:2000])
    elif cmd == "get":
        n = c.download(sys.argv[2], Path(sys.argv[3]))
        print("downloaded", n)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
