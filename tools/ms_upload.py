#!/usr/bin/env python3
"""Upload files to the private ModelScope repo using the local isolated venv SDK.
Usage: python ms_upload.py <local_file> <path_in_repo> [<local_file> <path_in_repo> ...]
Reads token from eval_project/.ms_token (never logged).
"""
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".venv-ms" / "Lib" / "site-packages"))
from modelscope.hub.api import HubApi

REPO = "zhijinghw2026/edge-eval-ggufs"

def main():
    args = sys.argv[1:]
    assert len(args) >= 2 and len(args) % 2 == 0, "need pairs local,remote"
    token = (ROOT / ".ms_token").read_text(encoding="utf-8").strip()
    api = HubApi()
    api.login(token)
    for local, remote in zip(args[0::2], args[1::2]):
        lp = Path(local)
        t0 = time.time()
        print(f"UPLOAD {lp} ({lp.stat().st_size/1024/1024:.1f} MiB) -> {REPO}/{remote}", flush=True)
        r = api.upload_file(repo_id=REPO, path_or_fileobj=str(lp), path_in_repo=remote)
        dt = time.time() - t0
        mb = lp.stat().st_size / 1024 / 1024
        print(f"DONE {remote} in {dt:.1f}s ({mb/dt:.2f} MiB/s) -> {str(r)[:200]}", flush=True)

if __name__ == "__main__":
    main()
