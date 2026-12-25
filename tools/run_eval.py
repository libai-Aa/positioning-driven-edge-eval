#!/usr/bin/env python3
"""Positioning-driven edge model evaluation runner (Windows local CPU & ModelScope CPU Linux).

Environment variables (portable across Windows and ModelScope Linux):
  LLAMA_BIN_DIR       Directory containing llama-server (default: <project>/runtime/cpu-b12188 on Windows, else /mnt/workspace/llama-bin)
  MODEL_ROOT          Root containing models/ and configs/ (local default D:\\llm-collective; Linux default /mnt/workspace/llm-collective)
  MODEL_EXTRA_ROOT    Root for extra models like minicpm-v46 (local default D:\\models; Linux default /mnt/workspace/extra_models)
  STARTLUX_CFG_ROOT   Directory containing startlux-bf16 and startlux-autothink-bf16 (default <MODEL_ROOT>/configs)
  STARTLUX_REPO       Path to StartLux-Decision repo root containing startlux_decide package (optional if installed via pip -e)
  THREADS             CPU threads for inference (default 8, matching ModelScope free CPU instance)
  RUNS_DIR            Output directory for per-item JSONL checkpoints (default <project>/results/runs)

Usage:
  python run_eval.py --model-id Qwen3.5-0.8B
  python run_eval.py --group text
  python run_eval.py --model-id LFM3-1.7B --suites text,eff
"""
import argparse
import base64
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import requests

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
ROOT = TOOLS_DIR.parent

from server_runner import LlamaServer, get_process_mem_mb  # noqa: E402
from graders import (  # noqa: E402
    aggregate_decision_records, cer, grade_item, paired_bootstrap_diff, score_prob_vector,
    values_equal, wer, wilson_ci,
)

IS_WIN = sys.platform.startswith("win")
LLAMA_BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(ROOT / "runtime" / "cpu-b12188") if IS_WIN else "/mnt/workspace/llama-bin"))
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", r"D:\llm-collective" if IS_WIN else "/mnt/workspace/llm-collective"))
MODEL_EXTRA_ROOT = Path(os.environ.get("MODEL_EXTRA_ROOT", r"D:\models" if IS_WIN else "/mnt/workspace/extra_models"))
STARTLUX_CFG_ROOT = Path(os.environ.get("STARTLUX_CFG_ROOT", str(MODEL_ROOT / "configs")))
STARTLUX_REPO = os.environ.get("STARTLUX_REPO", r"D:\llm-collective\StartLux-Decision" if IS_WIN else "")
THREADS = int(os.environ.get("THREADS", "8"))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", str(ROOT / "results" / "runs")))


def data_uri(path: Path, mime="image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def resolve_model_paths(m: dict):
    mp = Path(m["model_rel_extra"]) if "model_rel_extra" in m else MODEL_ROOT / m["model_rel"]
    if "model_rel_extra" in m:
        mp = MODEL_EXTRA_ROOT / m["model_rel_extra"]
    mm = None
    if m.get("mmproj_rel_extra"):
        mm = MODEL_EXTRA_ROOT / m["mmproj_rel_extra"]
    elif m.get("mmproj_rel"):
        mm = MODEL_ROOT / m["mmproj_rel"]
    return mp, mm


def clean_for_grade(content: str) -> str:
    if "</think>" in content:
        return content.split("</think>")[-1].strip()
    return content


def read_done_keys(fp: Path) -> set:
    keys = set()
    if fp.exists():
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                pass
    return keys


class SuiteWriter:
    def __init__(self, out_dir: Path, suite: str):
        self.out_dir = out_dir
        self.suite = suite
        out_dir.mkdir(parents=True, exist_ok=True)
        self.fp = out_dir / f"{suite}.jsonl"
        self.done = read_done_keys(self.fp)

    def has(self, key: str) -> bool:
        return key in self.done

    def write(self, rec: dict):
        with open(self.fp, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        self.done.add(rec["key"])

    def load_all(self) -> list:
        out = []
        if self.fp.exists():
            for line in self.fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
        return out

    def save_summary(self, summary: dict, model_meta: dict):
        summary["suite"] = self.suite
        summary["model_meta"] = model_meta
        (self.out_dir / f"{self.suite}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# Summarizers
# ---------------------------------------------------------------------------
def summarize_text_records(recs: list) -> dict:
    valid = [r for r in recs if r.get("grade")]
    k = sum(1 for r in valid if r["grade"]["pass"])
    by_dim = {}
    for dim in sorted(set(r["dim"] for r in recs)):
        rs = [r for r in valid if r["dim"] == dim]
        dk = sum(1 for r in rs if r["grade"]["pass"])
        by_dim[dim] = {
            "n": len(rs), "correct": dk,
            "score": round(dk / len(rs), 4) if rs else None,
            "ci95": wilson_ci(dk, len(rs)),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in rs) / len(rs), 1) if rs else None,
            "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rs) / len(rs), 1) if rs else None,
            "mean_decode_tps": round(sum(r["decode_tps"] for r in rs if r.get("decode_tps")) / max(1, sum(1 for r in rs if r.get("decode_tps"))), 2),
            "truncation_rate": round(sum(1 for r in rs if r.get("finish_reason") == "length") / len(rs), 4) if rs else None,
        }
    js = [r for r in valid if r["dim"] == "structured_extraction" and "grade" in r and "strict_no_fence_ok" in r["grade"]]
    strict_json_rate = round(sum(1 for r in js if r["grade"]["strict_no_fence_ok"]) / len(js), 4) if js else None
    loose_json_rate = round(sum(1 for r in js if r["grade"]["json_parsed"]) / len(js), 4) if js else None
    value_match_rate = round(sum(1 for r in js if r["grade"].get("value_match")) / len(js), 4) if js else None
    return {
        "n": len(recs), "n_graded": len(valid), "correct": k,
        "overall_score": round(k / len(valid), 4) if valid else None,
        "ci95": wilson_ci(k, len(valid)),
        "strict_json_rate_structured": strict_json_rate,
        "loose_json_parse_rate_structured": loose_json_rate,
        "value_match_rate_structured": value_match_rate,
        "by_dim": by_dim,
        "worst_dim": min(by_dim.items(), key=lambda kv: kv[1]["score"] if kv[1]["score"] is not None else 1.0)[0] if by_dim else None,
        "mean_wall_ms": round(sum(r["wall_ms"] for r in valid) / len(valid), 1) if valid else None,
        "mean_decode_tps": round(sum(r["decode_tps"] for r in valid if r.get("decode_tps")) / max(1, sum(1 for r in valid if r.get("decode_tps"))), 2),
        "total_errors": sum(1 for r in recs if r.get("error")),
    }


def summarize_longctx_records(recs: list) -> dict:
    by_len = {}
    for tag in ("ctx2k", "ctx6k"):
        rs = [r for r in recs if tag in r["id"] and r.get("grade")]
        if rs:
            by_len[tag] = {
                "n": len(rs), "score": round(sum(1 for r in rs if r["grade"]["pass"]) / len(rs), 4),
                "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in rs) / len(rs)),
                "mean_ttft_ms": round(sum(r.get("ttft_ms") or 0 for r in rs if r.get("ttft_ms")) / max(1, sum(1 for r in rs if r.get("ttft_ms"))), 1),
                "mean_prefill_tps": round(sum(r.get("prompt_tps") or 0 for r in rs) / len(rs), 1),
                "max_peak_ws_mb": max(r.get("mem", {}).get("peak_working_set_mb", 0) for r in rs),
            }
    k = sum(1 for r in recs if r.get("grade", {}).get("pass"))
    return {"n": len(recs), "score": round(k / len(recs), 4) if recs else None, "by_length": by_len}


def summarize_eff_records(recs: list) -> dict:
    out = {}
    for target in ("t100", "t1000", "t4000"):
        rs = [r for r in recs if r["key"].startswith(target)]
        if rs:
            out[target] = {
                "prompt_tokens_mean": round(sum(r.get("prompt_tokens") or 0 for r in rs) / len(rs)),
                "ttft_ms_mean": round(sum(r.get("ttft_ms") or 0 for r in rs) / len(rs), 1),
                "prefill_tps_mean": round(sum(r.get("prompt_tps") or 0 for r in rs if r.get("prompt_tps")) / max(1, sum(1 for r in rs if r.get("prompt_tps"))), 1),
                "decode_tps_wall_mean": round(sum(r.get("decode_tps_wall") or 0 for r in rs) / len(rs), 2),
                "rss_mb_after": round(sum(r.get("mem", {}).get("rss_working_set_mb", 0) for r in rs) / len(rs), 1),
                "peak_ws_mb": max(r.get("mem", {}).get("peak_working_set_mb", 0) for r in rs),
            }
    return {"by_prompt_size": out}


def summarize_think_records(recs: list) -> dict:
    out = {"by_mode": {}, "paired_math": None, "trivial_overthinking": {}}
    for mode in ("off", "on"):
        rs = [r for r in recs if r.get("think_mode") == mode and r.get("grade")]
        if not rs:
            continue
        k = sum(1 for r in rs if r["grade"]["pass"])
        out["by_mode"][mode] = {
            "n": len(rs), "score": round(k / len(rs), 4),
            "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rs) / len(rs), 1),
            "mean_reasoning_tokens": round(sum(r.get("reasoning_tokens") or 0 for r in rs) / len(rs), 1),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in rs) / len(rs), 1),
            "truncation_rate": round(sum(1 for r in rs if r.get("finish_reason") == "length") / len(rs), 4),
        }
    m_off = {r["id"]: r for r in recs if r.get("think_mode") == "off" and not r["id"].endswith("trivial") and r.get("grade")}
    m_on = {r["id"]: r for r in recs if r.get("think_mode") == "on" and not r["id"].endswith("trivial") and r.get("grade")}
    common = sorted(set(m_off) & set(m_on))
    if common:
        a = [int(m_off[i]["grade"]["pass"]) for i in common]
        b = [int(m_on[i]["grade"]["pass"]) for i in common]
        out["paired_math"] = paired_bootstrap_diff(b, a)
        out["tokens_on_think_mode"] = sum(m_on[i].get("completion_tokens") or 0 for i in common)
        out["correct_on_think_mode"] = sum(b)
    triv = [r for r in recs if r.get("think_mode") == "on" and r["id"].endswith("trivial")]
    if triv:
        out["trivial_overthinking"] = {
            "mean_reasoning_tokens": round(sum(r.get("reasoning_tokens") or 0 for r in triv) / len(triv), 1),
            "items": [{"id": r["id"], "reasoning_tokens": r.get("reasoning_tokens"), "pass": r["grade"]["pass"], "content": r.get("content", "")[:120]} for r in triv],
        }
    return out


def summarize_vision_records(recs: list) -> dict:
    by_dim = {}
    for dim in sorted(set(r["dim"] for r in recs)):
        rs = [r for r in recs if r["dim"] == dim and r.get("grade")]
        if rs:
            by_dim[dim] = round(sum(1 for r in rs if r["grade"]["pass"]) / len(rs), 4)
    k = sum(1 for r in recs if r.get("grade", {}).get("pass"))
    graded = [r for r in recs if r.get("grade")]
    return {
        "n": len(recs), "score": round(k / len(graded), 4) if graded else None,
        "ci95": wilson_ci(k, len(graded)), "by_dim": by_dim,
        "mean_wall_ms": round(sum(r["wall_ms"] for r in recs) / len(recs), 1) if recs else None,
        "mean_decode_tps": round(sum(r.get("decode_tps") or 0 for r in recs) / max(1, len(recs)), 2),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in recs) / max(1, len(recs))),
    }


def summarize_parity_records(recs: list) -> dict:
    text_rs = [r for r in recs if r.get("modality") == "text" and r.get("grade")]
    img_rs = [r for r in recs if r.get("modality") == "image" and r.get("grade")]
    t_sc = sum(1 for r in text_rs if r["grade"]["pass"]) / len(text_rs) if text_rs else None
    i_sc = sum(1 for r in img_rs if r["grade"]["pass"]) / len(img_rs) if img_rs else None
    t_tok = sum(r.get("prompt_tokens") or 0 for r in text_rs) / len(text_rs) if text_rs else None
    i_tok = sum(r.get("prompt_tokens") or 0 for r in img_rs) / len(img_rs) if img_rs else None
    return {
        "text_score": round(t_sc, 4) if t_sc is not None else None,
        "image_score": round(i_sc, 4) if i_sc is not None else None,
        "modality_tax": round(t_sc - i_sc, 4) if t_sc is not None and i_sc is not None else None,
        "text_mean_prompt_tokens": round(t_tok, 1) if t_tok is not None else None,
        "image_mean_prompt_tokens": round(i_tok, 1) if i_tok is not None else None,
        "token_inflation_ratio": round(i_tok / t_tok, 2) if t_tok and i_tok else None,
    }


def summarize_audio_records(recs: list) -> dict:
    out = {"asr": {}, "tasks": {}}
    for kind in ("asr_cjk", "asr_en"):
        rs = [r for r in recs if r.get("kind") == kind and r.get("cer") is not None]
        if rs:
            key_m = "cer" if kind == "asr_cjk" else "wer"
            out["asr"][kind] = {"n": len(rs), key_m: round(sum(r[key_m] for r in rs) / len(rs), 4),
                                "mean_wall_ms": round(sum(r["wall_ms"] for r in rs) / len(rs), 1)}
    clean = out["asr"].get("asr_cjk", {}).get("cer"), out["asr"].get("asr_en", {}).get("wer")
    noisy = [r["cer"] for r in recs if r["id"] == "asr_zh_snr10" and r.get("cer") is not None], \
            [r["wer"] for r in recs if r["id"] == "asr_en_snr10" and r.get("wer") is not None]
    if clean[0] is not None and noisy[0]:
        out["asr"]["zh_noise_degradation_abs_cer"] = round(noisy[0][0] - clean[0], 4)
    if clean[1] is not None and noisy[1]:
        out["asr"]["en_noise_degradation_abs_wer"] = round(noisy[1][0] - clean[1], 4)
    for kind in ("lang_id", "audio_qa", "non_speech_hallucination"):
        rs = [r for r in recs if r.get("kind") == kind and r.get("grade")]
        if rs:
            out["tasks"][kind] = {"n": len(rs), "acc": round(sum(1 for r in rs if r["grade"]["pass"]) / len(rs), 4),
                                  "details": [{"id": r["id"], "pass": r["grade"]["pass"], "grade": r["grade"], "content": r.get("content", "")[:160]} for r in rs]}
    return out


def first_pass_eval(details: dict, gold_val, qtype: str):
    """Evaluate first-pass and after-thought accuracy from AutoThink details when available."""
    fp = (details.get("first_pass") or {}).get("probabilities") or {}
    at = ((details.get("after_thought") or {}) or {}).get("probabilities") or {}
    out = {}
    for tag, pr in [("first_pass", fp), ("after_thought", at)]:
        if not pr:
            continue
        if qtype == "noul":
            p = pr.get("yes", pr.get("True"))
            if p is None and len(pr) == 1:
                p = list(pr.values())[0]
            if p is not None:
                gy = str(gold_val).lower() == "yes"
                out[tag] = int((float(p) >= 0.5) == gy)
        else:
            # keys may be option names or letters; choice keys in details are keyed option ids
            best = max(pr.items(), key=lambda kv: kv[1])[0]
            out[tag] = int(str(best) == str(gold_val))
    return out


# ---------------------------------------------------------------------------
# Runners per group
# ---------------------------------------------------------------------------
def run_text_group(m: dict, bin_dir: Path, out_dir: Path, suites: list):
    mp, mm = resolve_model_paths(m)
    meta = {"model_id": m["id"], "model_path": str(mp), "quant": m["quant"], "threads": THREADS,
            "ctx_native": m["ctx_native"], "srv_ctx": m["srv_ctx"], "llama_bin": str(bin_dir),
            "llm_tensor_params": m["llm_tensor_params"]}

    main_suites = [s for s in suites if s in ("text", "longctx", "eff")]
    if main_suites:
        srv = LlamaServer(bin_dir, mp, port=m.get("port", 18700), threads=THREADS, ctx_size=m["srv_ctx"],
                          extra_args=m.get("baseline_extra_args", []),
                          log_path=out_dir / "llama_main.log", env_extra={"MALLOC_ARENA_MAX": "2"})
        srv.start()
        try:
            meta["load_seconds"] = srv.load_seconds
            meta["mem_after_load_mb"] = srv.mem_after_load
            meta["startup_offload_check"] = ("0 layers" not in srv.startup_log_tail.lower())
            (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            if "text" in main_suites:
                w = SuiteWriter(out_dir, "text")
                items = json.loads((ROOT / "configs" / "dataset_text.json").read_text(encoding="utf-8"))
                for it in items:
                    key = it["id"]
                    if w.has(key):
                        continue
                    msgs = []
                    if it.get("system"):
                        msgs.append({"role": "system", "content": it["system"]})
                    msgs.append({"role": "user", "content": it["prompt"]})
                    rf = None
                    if it.get("schema"):
                        rf = {"type": "json_schema", "json_schema": {"name": "extraction", "strict": True, "schema": it["schema"]}}
                    rec = {"key": key, "id": it["id"], "dim": it["dim"]}
                    try:
                        r = srv.chat(msgs, max_tokens=it.get("max_tokens", 220), response_format=rf,
                                     tools=it.get("tools"), timeout=240)
                        rec.update(r)
                        rec["content"] = r["content"]
                        g = grade_item(it["grader"], r)
                        rec["grade"] = g
                    except Exception as e:
                        rec["error"] = str(e)[:500]
                        rec["wall_ms"] = 0
                    w.write(rec)
                    print(f"  [{m['id']} text] {key} pass={rec.get('grade', {}).get('pass')} wall={rec.get('wall_ms')}ms", flush=True)
                w.save_summary(summarize_text_records(w.load_all()), meta)

            if "longctx" in main_suites:
                w = SuiteWriter(out_dir, "longctx")
                items = json.loads((ROOT / "configs" / "dataset_longctx.json").read_text(encoding="utf-8"))
                for it in items:
                    key = it["id"]
                    if w.has(key):
                        continue
                    body = f"[batch-id {uuid.uuid4().hex[:8]}]\n" + it["context"] + "\n\n" + it["prompt"]
                    msgs = [{"role": "user", "content": body}]
                    rec = {"key": key, "id": it["id"]}
                    try:
                        r = srv.chat_timed(msgs, max_tokens=140, timeout=360)
                        rec.update(r)
                        g = grade_item(it["grader"], r)
                        rec["grade"] = g
                    except Exception as e:
                        rec["error"] = str(e)[:500]
                    w.write(rec)
                    print(f"  [{m['id']} longctx] {key} pass={rec.get('grade', {}).get('pass')} ptok={rec.get('prompt_tokens')} ttft={rec.get('ttft_ms')}", flush=True)
                w.save_summary(summarize_longctx_records(w.load_all()), meta)

            if "eff" in main_suites:
                w = SuiteWriter(out_dir, "eff")
                base_text = " ".join(f"sensor {i} reading {random.Random(i).uniform(10, 99):.2f} nominal status ok" for i in range(2000))
                # Calibrate token count once via binary search
                n_all = len(srv.tokenize(base_text))
                for tag, target in [("t100", 120), ("t1000", 1000), ("t4000", 4000)]:
                    approx_chars = int(len(base_text) * min(0.95, target / max(1, n_all)))
                    txt = base_text[:approx_chars]
                    for _ in range(5):
                        cnt = len(srv.tokenize(txt))
                        if abs(cnt - target) < 12:
                            break
                        txt = txt[:int(len(txt) * target / max(1, cnt))]
                    prompt = "Read the following sensor log excerpt and reply with exactly one short sentence summarizing its general status.\n\n" + txt + f"\n[req {uuid.uuid4().hex[:6]}]"
                    for rep in range(2):
                        key = f"{tag}_rep{rep}"
                        if w.has(key):
                            continue
                        rec = {"key": key, "id": key, "target": tag}
                        try:
                            r = srv.chat_timed([{"role": "user", "content": prompt}], max_tokens=56, timeout=300)
                            rec.update(r)
                        except Exception as e:
                            rec["error"] = str(e)[:300]
                        w.write(rec)
                        print(f"  [{m['id']} eff] {key} ttft={rec.get('ttft_ms')}ms ptps={rec.get('prompt_tps')} dtps={rec.get('decode_tps_wall')}", flush=True)
                w.save_summary(summarize_eff_records(w.load_all()), meta)
        finally:
            srv.stop()
            time.sleep(2)

    if "think" in suites and m.get("supports_thinking_ablation"):
        w = SuiteWriter(out_dir, "think")
        items = json.loads((ROOT / "configs" / "dataset_think.json").read_text(encoding="utf-8"))
        # Check if already complete
        expected_keys = {f"{it['id']}_{mode}" for it in items for mode in ("off", "on")}
        if not expected_keys.issubset(w.done):
            srv = LlamaServer(bin_dir, mp, port=m.get("port", 18700) + 1, threads=THREADS, ctx_size=16384,
                              extra_args=[],  # allow template thinking control via chat_template_kwargs
                              log_path=out_dir / "llama_think.log")
            srv.start()
            try:
                for mode in ("off", "on"):
                    for it in items:
                        key = f"{it['id']}_{mode}"
                        if w.has(key):
                            continue
                        rec = {"key": key, "id": it["id"], "think_mode": mode}
                        try:
                            mt = 400 if mode == "off" else 768
                            r = srv.chat([{"role": "user", "content": it["prompt"]}], max_tokens=mt,
                                         chat_template_kwargs={"enable_thinking": mode == "on"}, timeout=360)
                            rec.update(r)
                            reasoning = r.get("reasoning_content") or ""
                            if "</think>" in r.get("content", "") and not reasoning:
                                reasoning = r["content"].split("</think>")[0]
                            rec["reasoning_tokens"] = len(srv.tokenize(reasoning)) if reasoning.strip() else 0
                            g = grade_item(it["grader"], {"content": clean_for_grade(r["content"]), "tool_calls": r.get("tool_calls")})
                            rec["grade"] = g
                        except Exception as e:
                            rec["error"] = str(e)[:400]
                        w.write(rec)
                        print(f"  [{m['id']} think:{mode}] {it['id']} pass={rec.get('grade', {}).get('pass')} rtok={rec.get('reasoning_tokens')} fin={rec.get('finish_reason')} wall={rec.get('wall_ms')}", flush=True)
            finally:
                srv.stop()
                time.sleep(2)
        w.save_summary(summarize_think_records(w.load_all()), meta)


def run_multimodal_group(m: dict, bin_dir: Path, out_dir: Path, suites: list):
    mp, mm = resolve_model_paths(m)
    modalities = m.get("modalities", ["text", "image"])
    srv = LlamaServer(bin_dir, mp, port=m.get("port", 18710), threads=THREADS, ctx_size=m["srv_ctx"],
                      mmproj=mm, extra_args=m.get("baseline_extra_args", []),
                      log_path=out_dir / "llama_mm.log")
    meta = {"model_id": m["id"], "model_path": str(mp), "mmproj": str(mm) if mm else None,
            "quant": m["quant"], "threads": THREADS, "srv_ctx": m["srv_ctx"],
            "llm_tensor_params": m["llm_tensor_params"], "mmproj_tensor_params": m.get("mmproj_tensor_params", 0)}
    srv.start()
    try:
        meta["load_seconds"] = srv.load_seconds
        meta["mem_after_load_mb"] = srv.mem_after_load
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        mm_dir = ROOT / "assets" / "mm"

        if "vision" in suites and "image" in modalities:
            w = SuiteWriter(out_dir, "vision")
            vis = json.loads((ROOT / "configs" / "dataset_vision.json").read_text(encoding="utf-8"))["vision"]
            for it in vis:
                if w.has(it["id"]):
                    continue
                uri = data_uri(mm_dir / it["image"])
                msgs = [{"role": "user", "content": [
                    {"type": "text", "text": it["prompt"]},
                    {"type": "image_url", "image_url": {"url": uri}},
                ]}]
                rec = {"key": it["id"], "id": it["id"], "dim": it["dim"]}
                try:
                    r = srv.chat(msgs, max_tokens=256, timeout=240)
                    rec.update(r)
                    rec["grade"] = grade_item(it["grader"], {"content": clean_for_grade(r["content"])})
                except Exception as e:
                    rec["error"] = str(e)[:400]
                w.write(rec)
                print(f"  [{m['id']} vision] {it['id']} pass={rec.get('grade', {}).get('pass')} wall={rec.get('wall_ms')}", flush=True)
            w.save_summary(summarize_vision_records(w.load_all()), meta)

        if "parity" in suites and "image" in modalities:
            w = SuiteWriter(out_dir, "parity")
            par = json.loads((ROOT / "configs" / "dataset_vision.json").read_text(encoding="utf-8"))["parity"]
            for it in par:
                for mod in ("text", "image"):
                    key = f"{it['id']}_{mod}"
                    if w.has(key):
                        continue
                    if mod == "text":
                        content = it["prompt"] + "\n\n" + it["text_content"]
                    else:
                        content = [
                            {"type": "text", "text": it["prompt"]},
                            {"type": "image_url", "image_url": {"url": data_uri(mm_dir / it["image"])}},
                        ]
                    rec = {"key": key, "id": it["id"], "modality": mod}
                    try:
                        r = srv.chat([{"role": "user", "content": content}], max_tokens=220, timeout=240)
                        rec.update(r)
                        rec["grade"] = grade_item(it["grader"], {"content": clean_for_grade(r["content"])})
                    except Exception as e:
                        rec["error"] = str(e)[:400]
                    w.write(rec)
                    print(f"  [{m['id']} parity:{mod}] {it['id']} pass={rec.get('grade', {}).get('pass')}", flush=True)
            w.save_summary(summarize_parity_records(w.load_all()), meta)

        if "audio" in suites and "audio" in modalities:
            w = SuiteWriter(out_dir, "audio")
            aud = json.loads((ROOT / "configs" / "dataset_audio.json").read_text(encoding="utf-8"))
            for it in aud:
                if w.has(it["id"]):
                    continue
                wav_bytes = (ROOT / "assets" / "audio" / it["wav"]).read_bytes()
                b64 = base64.b64encode(wav_bytes).decode("ascii")
                # Canonical protocol: instruction text first, then the audio part (pre-registered order).
                # Order sensitivity was measured separately: LFM3-Audio-2B changes behaviour when the
                # audio part is placed first (zh clean: partial transcript + non-terminating loop ->
                # English translation + instruction echo; see report section on audio robustness).
                msgs = [{"role": "user", "content": [
                    {"type": "text", "text": it["prompt"]},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ]}]
                rec = {"key": it["id"], "id": it["id"], "kind": it["kind"]}
                try:
                    r = srv.chat(msgs, max_tokens=220, timeout=240)
                    rec.update(r)
                    txt = clean_for_grade(r["content"])
                    if it["kind"] in ("asr_cjk", "asr_en"):
                        if it["kind"] == "asr_cjk":
                            err, edits, nref = cer(it["gold_text"], txt)
                            rec["cer"], rec["edits"], rec["ref_chars"] = round(err, 4), edits, nref
                            rec["grade"] = {"pass": err <= 0.25, "cer": round(err, 4)}
                        else:
                            err, edits, nref = wer(it["gold_text"], txt)
                            rec["wer"], rec["edits"], rec["ref_words"] = round(err, 4), edits, nref
                            rec["grade"] = {"pass": err <= 0.25, "wer": round(err, 4)}
                    else:
                        rec["grade"] = grade_item(it["grader"], {"content": txt})
                except Exception as e:
                    rec["error"] = str(e)[:400]
                w.write(rec)
                print(f"  [{m['id']} audio] {it['id']} pass={rec.get('grade', {}).get('pass')} err={rec.get('cer', rec.get('wer'))} out={rec.get('content', '')[:80]!r}", flush=True)
            w.save_summary(summarize_audio_records(w.load_all()), meta)
    finally:
        srv.stop()
        time.sleep(2)


# ---------------------------------------------------------------------------
# Decision models
# ---------------------------------------------------------------------------
def load_systemone_answer(resp_body: dict, qkey: str):
    return (resp_body.get("answers") or {}).get(qkey)


def summarize_native_none(recs: list) -> dict:
    ab = [r for r in recs if r["group"] == "choice_abstain"]
    nm = [r for r in recs if r["group"] == "choice_routing"]
    def null_rate(rs):
        ok = [r for r in rs if r.get("answer") is not None]
        if not ok:
            return None
        return round(sum(1 for r in ok if r["answer"].get("choice") is None) / len(ok), 4)
    # d1 has no nullable choice; also measure explicit none_of_the_above accuracy is in main suite
    return {
        "n_abstain": len(ab), "n_normal": len(nm),
        "native_null_choice_rate_on_unlisted_abstain": null_rate(ab),
        "native_null_choice_rate_on_answerable_normal": null_rate(nm),
        "listed_choice_acc_on_normal": round(sum(1 for r in nm if r.get("answer") and r["answer"].get("choice") == list(r["gold"].values())[0]) / max(1, len(nm)), 4),
    }


def run_decision_group(m: dict, bin_dir: Path, out_dir: Path, suites: list):
    mp, mm = resolve_model_paths(m)
    meta = {"model_id": m["id"], "model_path": str(mp), "quant": m["quant"], "threads": THREADS,
            "srv_ctx": m["srv_ctx"], "decision_engine": m["decision_engine"],
            "llm_tensor_params": m["llm_tensor_params"], "mmproj_tensor_params": m.get("mmproj_tensor_params", 0)}
    llama_port = m.get("port", 18720)
    llama_extra = list(m.get("llama_extra_args", []))

    srv = LlamaServer(bin_dir, mp, port=llama_port, threads=THREADS, ctx_size=m["srv_ctx"],
                      mmproj=mm, extra_args=llama_extra, log_path=out_dir / "llama_decide.log")
    srv.start()
    meta["load_seconds"] = srv.load_seconds
    meta["mem_after_load_mb"] = srv.mem_after_load
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    dp = None
    dlog = None
    decide_base = None
    try:
        if m["decision_engine"] == "startlux":
            dport = llama_port + 1000
            decide_base = f"http://127.0.0.1:{dport}"
            cfg = str(STARTLUX_CFG_ROOT / m["startlux_cfg_rel"])
            env = os.environ.copy()
            env["STARTLUX_LLAMACPP_BIDIR"] = m.get("startlux_bidir_env", "auto")
            env["OMP_NUM_THREADS"] = str(THREADS)
            if STARTLUX_REPO:
                env["PYTHONPATH"] = STARTLUX_REPO + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            dlog = open(out_dir / "startlux_decide_server.log", "w", encoding="utf-8")
            dp = subprocess.Popen([
                sys.executable, "-m", "startlux_decide.cli", "serve",
                "--model", cfg, "--backend", "llamacpp",
                "--llamacpp-url", srv.base_url, "--host", "127.0.0.1", "--port", str(dport),
                "--no-none-check", "--think-budget", "128", "--max-think-budget", "512",
            ], env=env, stdout=dlog, stderr=subprocess.STDOUT)
            t0 = time.time()
            while time.time() - t0 < 90:
                try:
                    r = requests.get(f"{decide_base}/health", timeout=2)
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                if dp.poll() is not None:
                    raise RuntimeError("startlux-decide exited early; see startlux_decide_server.log")
                time.sleep(1.0)
            else:
                raise RuntimeError("startlux-decide health timeout")

        ds = json.loads((ROOT / "configs" / "dataset_decision.json").read_text(encoding="utf-8"))
        engine = m["decision_engine"]

        def post_decision(payload):
            if engine == "startlux":
                t0 = time.perf_counter()
                r = requests.post(f"{decide_base}/v1/systemone", json=payload, timeout=280)
                wall_ms = round((time.perf_counter() - t0) * 1000, 2)
                body = r.json() if r.status_code == 200 else {"error": r.text[:400]}
                mem = get_process_mem_mb(srv.proc) if srv.proc else {}
                return r.status_code, wall_ms, body, mem
            else:
                res = srv.systemone(payload, timeout=280)
                body = res["json"] if res["status"] == 200 else {"error": res["text"]}
                return res["status"], res["wall_ms"], body, res["mem"]

        if "decision_main" in suites:
            w = SuiteWriter(out_dir, "decision_main")
            for cat in ("choice", "abstain", "noul", "score"):
                for it in ds[cat]:
                    if w.has(it["id"]):
                        continue
                    qkey = list(it["questions"].keys())[0]
                    controls = dict(m.get("startlux_base_controls") or {"think_mode": "never"})
                    payload = {
                        "state": it["state"], "questions": it["questions"],
                        "none_check": False, "allow_none": False, **controls,
                    }
                    rec = {"key": it["id"], "id": it["id"], "group": it["group"], "gold": it["gold"], "qtype": it["questions"][qkey]["type"]}
                    try:
                        status, wall_ms, body, mem = post_decision(payload)
                        rec["status"] = status
                        rec["wall_ms"] = wall_ms
                        rec["mem"] = mem
                        rec["answer"] = load_systemone_answer(body, qkey) if status == 200 else None
                        rec["output_tokens"] = (body.get("usage") or {}).get("output_tokens")
                        rec["details"] = (rec["answer"] or {}).get("details")
                        if status != 200:
                            rec["error"] = str(body)[:300]
                    except Exception as e:
                        rec["error"] = str(e)[:300]
                        rec["wall_ms"] = 0
                    w.write(rec)
                    print(f"  [{m['id']} decision] {it['id']} ans={str(rec.get('answer', {}).get('choice') if rec.get('answer') and rec['answer'].get('type')=='choice' else rec.get('answer'))[:80]} wall={rec.get('wall_ms')}ms", flush=True)
            w.save_summary(aggregate_decision_records(w.load_all()), meta)

        if "decision_allow_none" in suites:
            w = SuiteWriter(out_dir, "decision_allow_none")
            for it in ds["abstain"] + ds["choice"][:8]:
                if w.has(it["id"]):
                    continue
                qkey = list(it["questions"].keys())[0]
                # For allow_none testing, abstain items must NOT already list none_of_the_above; remove it and let the
                # server's allow_none control add its own extra "None of the above" option (StartLux) or ignore it (d1).
                q = json.loads(json.dumps(it["questions"]))
                if it["group"] == "choice_abstain":
                    spec = q[qkey]
                    if isinstance(spec.get("criteria"), dict):
                        spec["criteria"].pop("none_of_the_above", None)
                    spec["instructions"] = "Choose the team that handles this request. If none of the four teams handles it, abstain."
                payload = {"state": it["state"], "questions": q,
                           "allow_none": True, "none_check": True, "think_mode": "never"}
                rec = {"key": it["id"], "id": it["id"], "group": it["group"], "gold": it["gold"]}
                try:
                    status, wall_ms, body, mem = post_decision(payload)
                    rec["status"] = status
                    rec["wall_ms"] = wall_ms
                    rec["answer"] = load_systemone_answer(body, qkey) if status == 200 else None
                except Exception as e:
                    rec["error"] = str(e)[:300]
                w.write(rec)
                print(f"  [{m['id']} native_none] {it['id']} choice={rec.get('answer', {}).get('choice') if rec.get('answer') else None}", flush=True)
            w.save_summary(summarize_native_none(w.load_all()), meta)

        if "decision_image" in suites and engine == "llamacpp_systemone" and m.get("supports_native_images"):
            w = SuiteWriter(out_dir, "decision_image")
            for it in ds["image_decision"]:
                if w.has(it["id"]):
                    continue
                qkey = list(it["questions"].keys())[0]
                uri = data_uri(ROOT / "assets" / "mm" / it["image"])
                payload = {"state": it["state"], "questions": it["questions"], "images": [uri]}
                rec = {"key": it["id"], "id": it["id"], "group": it["group"], "gold": it["gold"], "qtype": it["questions"][qkey]["type"]}
                try:
                    status, wall_ms, body, mem = post_decision(payload)
                    rec["status"] = status
                    rec["wall_ms"] = wall_ms
                    rec["mem"] = mem
                    rec["answer"] = load_systemone_answer(body, qkey) if status == 200 else None
                    if status != 200:
                        rec["error"] = str(body)[:300]
                except Exception as e:
                    rec["error"] = str(e)[:300]
                w.write(rec)
                print(f"  [{m['id']} decision_image] {it['id']} ans={rec.get('answer')} wall={rec.get('wall_ms')}ms", flush=True)
            w.save_summary(aggregate_decision_records(w.load_all()), meta)

        if "autothink_ablation" in suites and m["decision_engine"] == "startlux" and "autothink" in m["startlux_cfg_rel"].lower():
            sub = ds["choice"][8:12] + ds["abstain"] + [x for x in ds["noul"] if "neg" in x["id"] or x["id"] in ("dc_n06", "dc_n11_cond")] + ds["score"][2:6]
            w = SuiteWriter(out_dir, "autothink_ablation")
            expected = {it["id"] for it in sub}
            if not expected.issubset(w.done):
                for it in sub:
                    if w.has(it["id"]):
                        continue
                    qkey = list(it["questions"].keys())[0]
                    payload = {
                        "state": it["state"], "questions": it["questions"],
                        "think_mode": "auto", "gate": 0.9, "think_budget": 128, "mix": 0.75,
                        "none_check": False, "allow_none": False, "return_details": True, "return_thought": True,
                    }
                    rec = {"key": it["id"], "id": it["id"], "group": it["group"], "gold": it["gold"], "qtype": it["questions"][qkey]["type"]}
                    try:
                        status, wall_ms, body, mem = post_decision(payload)
                        rec["status"] = status
                        rec["wall_ms"] = wall_ms
                        rec["mem"] = mem
                        rec["answer"] = load_systemone_answer(body, qkey) if status == 200 else None
                        rec["output_tokens"] = (body.get("usage") or {}).get("output_tokens")
                        rec["details"] = (rec["answer"] or {}).get("details")
                        if status != 200:
                            rec["error"] = str(body)[:300]
                    except Exception as e:
                        rec["error"] = str(e)[:300]
                    w.write(rec)
                    print(f"  [{m['id']} autothink] {it['id']} used={(rec.get('details') or {}).get('thought', {}).get('used')} ttok={(rec.get('details') or {}).get('thought', {}).get('tokens')} wall={rec.get('wall_ms')}ms", flush=True)
            all_rec = w.load_all()
            summ = aggregate_decision_records(all_rec)
            # Paired comparison vs never from decision_main on the same subset
            main_fp = out_dir / "decision_main.jsonl"
            main_map = {}
            if main_fp.exists():
                for line in main_fp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        main_map[obj["id"]] = obj
            # Compute per-item correctness helper for never vs auto
            def correct_of(r):
                if not r or not r.get("answer"):
                    return 0
                a = r["answer"]
                g = list(r["gold"].values())[0]
                if a.get("type") == "choice":
                    return int(a.get("choice") == g)
                if a.get("type") == "noul":
                    return int((1 if float(a.get("noul", 0.5)) >= 0.5 else 0) == (1 if g == "yes" else 0))
                if a.get("type") == "score":
                    pv = score_prob_vector(a)
                    E = sum(l * pv[l] for l in pv) if pv else float(a.get("score", 0))
                    return int(int(round(E)) == int(g))
                return 0
            both = [(correct_of(main_map.get(it["id"])), correct_of(r)) for it in sub if (r := next((x for x in all_rec if x["id"] == it["id"]), None)) and r.get("answer")]
            summ["paired_vs_never_on_subset"] = paired_bootstrap_diff([b for _, b in both], [a for a, _ in both]) if both else None
            summ["never_acc_on_subset"] = round(sum(a for a, _ in both) / len(both), 4) if both else None
            # first pass vs after thought on triggered items
            fp_c, at_c, fp_n, at_n = 0, 0, 0, 0
            for r in all_rec:
                det = r.get("details") or {}
                if det.get("thought", {}).get("used"):
                    g = list(r["gold"].values())[0]
                    fp_ev = first_pass_eval(det, g, r["qtype"])
                    if "first_pass" in fp_ev:
                        fp_c += fp_ev["first_pass"]; fp_n += 1
                    if "after_thought" in fp_ev:
                        at_c += fp_ev["after_thought"]; at_n += 1
            summ["first_pass_acc_on_triggered"] = round(fp_c / fp_n, 4) if fp_n else None
            summ["after_thought_acc_on_triggered"] = round(at_c / at_n, 4) if at_n else None
            summ["n_triggered_for_pass_compare"] = fp_n
            w.save_summary(summ, meta)
    finally:
        if dp is not None:
            dp.terminate()
            try:
                dp.wait(timeout=15)
            except Exception:
                dp.kill()
        if dlog:
            dlog.close()
        srv.stop()
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", help="Single model ID from model_manifest.json")
    ap.add_argument("--group", choices=["text", "multimodal", "decision"], help="All models in a positioning group")
    ap.add_argument("--suites", help="Comma-separated subset of suites (default: all suites for group)")
    args = ap.parse_args()

    manifest = json.loads((ROOT / "configs" / "model_manifest.json").read_text(encoding="utf-8"))
    selected = []
    for m in manifest["models"]:
        if args.model_id and m["id"] != args.model_id:
            continue
        if args.group and m["group"] != args.group:
            continue
        selected.append(m)
    if not selected:
        raise SystemExit("No matching models in manifest")

    print(f"Environment: LLAMA_BIN_DIR={LLAMA_BIN_DIR} MODEL_ROOT={MODEL_ROOT} THREADS={THREADS} RUNS_DIR={RUNS_DIR}", flush=True)
    print(f"Platform: {platform.platform()} python={sys.version.split()[0]}", flush=True)

    for idx, m in enumerate(selected):
        # Stagger default ports per model so sequential runs never collide with lingering sockets
        m = dict(m)
        m["port"] = 18700 + idx * 5 if not args.model_id else (18700 if m["group"] == "text" else (18720 if m["group"] == "multimodal" else 18750))
        out_dir = RUNS_DIR / m["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        if m["group"] == "text":
            default_suites = ["text", "longctx", "eff"] + (["think"] if m.get("supports_thinking_ablation") else [])
        elif m["group"] == "multimodal":
            default_suites = ["vision", "parity", "audio"]
        else:
            default_suites = ["decision_main", "decision_allow_none"]
            if m["decision_engine"] == "llamacpp_systemone":
                default_suites.append("decision_image")
            if m["id"] == "StartLux-4B-AutoThink":
                default_suites.append("autothink_ablation")
        suites = args.suites.split(",") if args.suites else default_suites
        print(f"\n=== [{time.strftime('%H:%M:%S')}] Running {m['id']} (group={m['group']}) suites={suites} ===", flush=True)
        t0 = time.time()
        try:
            if m["group"] == "text":
                run_text_group(m, LLAMA_BIN_DIR, out_dir, suites)
            elif m["group"] == "multimodal":
                run_multimodal_group(m, LLAMA_BIN_DIR, out_dir, suites)
            else:
                run_decision_group(m, LLAMA_BIN_DIR, out_dir, suites)
        except Exception as e:
            (out_dir / "fatal_error.txt").write_text(str(e), encoding="utf-8")
            print(f"FATAL for {m['id']}: {e}", flush=True)
        print(f"=== Finished {m['id']} in {round(time.time() - t0, 1)}s ===", flush=True)


if __name__ == "__main__":
    main()
