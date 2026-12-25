#!/usr/bin/env python3
"""Re-apply graders to already-stored text/think outputs (no inference).

Run on the ModelScope cloud instance after a grader-only fix (here: typographic
apostrophe normalization in graders.grade_item). Rewrites text.jsonl / think.jsonl
grades and regenerates the matching *_summary.json while keeping model_meta.
"""
import json
import os
import sys
from pathlib import Path

EDGE = Path("/mnt/workspace/edge_eval")
RUNS = Path(os.environ.get("RUNS_DIR", "/mnt/workspace/eval_results/runs"))
os.environ.setdefault("RUNS_DIR", str(RUNS))
sys.path.insert(0, str(EDGE / "tools"))
import run_eval as R  # noqa: E402
from graders import grade_item  # noqa: E402


def regrade_file(fp: Path, items: dict, strip_think: bool, label: str):
    recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = 0
    for r in recs:
        it = items.get(r.get("id"))
        if not it:
            continue
        old = (r.get("grade") or {}).get("pass")
        content = r.get("content") or ""
        if strip_think:
            content = R.clean_for_grade(content)
        g = grade_item(it["grader"], {"content": content, "tool_calls": r.get("tool_calls")})
        if g.get("pass") != old:
            changed += 1
            print(f"  CHANGE {label} {r.get('id')} {old} -> {g.get('pass')}", flush=True)
        r["grade"] = g
    fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    return recs, changed


def main():
    text_items = {it["id"]: it for it in json.loads((EDGE / "configs" / "dataset_text.json").read_text(encoding="utf-8"))}
    think_items = {it["id"]: it for it in json.loads((EDGE / "configs" / "dataset_think.json").read_text(encoding="utf-8"))}
    total_changed = 0
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        fp = d / "text.jsonl"
        if fp.exists():
            recs, changed = regrade_file(fp, text_items, False, d.name)
            total_changed += changed
            sp = d / "text_summary.json"
            if sp.exists():
                old_s = json.loads(sp.read_text(encoding="utf-8"))
                new_s = R.summarize_text_records(recs)
                new_s["suite"] = "text"
                new_s["model_meta"] = old_s.get("model_meta")
                sp.write_text(json.dumps(new_s, ensure_ascii=False, indent=2), encoding="utf-8")
        fp = d / "think.jsonl"
        if fp.exists():
            recs, changed = regrade_file(fp, think_items, True, d.name + ":think")
            total_changed += changed
            sp = d / "think_summary.json"
            if sp.exists():
                old_s = json.loads(sp.read_text(encoding="utf-8"))
                new_s = R.summarize_think_records(recs)
                new_s["suite"] = "think"
                new_s["model_meta"] = old_s.get("model_meta")
                sp.write_text(json.dumps(new_s, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REGRADE_DONE changed_grades=", total_changed, flush=True)


if __name__ == "__main__":
    main()
