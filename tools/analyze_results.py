#!/usr/bin/env python3
"""Aggregate per-model JSONL runs into summary.json, Markdown tables, and Pareto PNG charts."""
import json
import os
import platform
import sys
from pathlib import Path

import psutil
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from graders import paired_bootstrap_diff  # noqa: E402

RESULTS = Path(os.environ.get("ANALYZE_OUT_DIR", str(ROOT / "results")))
RUNS = Path(os.environ.get("RUNS_DIR", str(RESULTS / "runs")))
CHARTS = RESULTS / "charts"


def font(sz):
    for c in ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyh.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def cpu_name():
    if sys.platform.startswith("win"):
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def read_jsonl(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_env_manifest():
    """Write environment_manifest.json describing where the measurements were taken.

    On a ModelScope DSW CPU instance (hostname dsw-*), the manifest documents the cloud-only
    measurement environment. Elsewhere it records the generic local environment.
    """
    llama_bin = Path(os.environ.get("LLAMA_BIN_DIR", str(ROOT / "runtime" / "cpu-b12188")))
    ver = None
    exe = llama_bin / ("llama-server.exe" if sys.platform.startswith("win") else "llama-server")
    if exe.exists():
        import subprocess
        try:
            p = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=15)
            ver = (p.stdout or p.stderr).strip()
        except Exception as e:
            ver = str(e)
    is_cloud = Path("/mnt/workspace").exists() and platform.node().startswith("dsw-")

    def _read(path, default=None):
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            return default

    if is_cloud:
        os_name = None
        for line in (_read("/etc/os-release", "") or "").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
        online = _read("/sys/devices/system/cpu/online")
        quota = None
        qmax = _read("/sys/fs/cgroup/cpu.max")
        if qmax and not qmax.startswith("max"):
            q, p = (qmax.split() + ["100000"])[:2]
            if q.isdigit() and p.isdigit():
                quota = f"cpu.max='{qmax}' => {int(q) / int(p):.1f} CPU cores"
        if quota is None:
            q = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") or _read("/sys/fs/cgroup/cpu.cfs_quota_us")
            p = _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us") or _read("/sys/fs/cgroup/cpu.cfs_period_us")
            if q and q.isdigit() and p and p.isdigit():
                quota = f"cpu.cfs_quota_us={q}, cpu.cfs_period_us={p} => {int(q) / int(p):.1f} CPU cores"
            else:
                quota = q
        mem_max = _read("/sys/fs/cgroup/memory.max") or _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        env = {
            "compute_environment": "ModelScope DSW Notebook free CPU instance (new editor /code/workspace)",
            "all_inference_location": "ModelScope cloud CPU only; zero model inference performed on the local PC",
            "cloud_hostname": platform.node(),
            "cpu_model": cpu_name(),
            "online_cpus": f"{online} (online vCPU; lscpu reports configured CPUs that are not all online)",
            "cgroup_cpu_quota": quota,
            "memory_limit_bytes": int(mem_max) if mem_max and mem_max.isdigit() else mem_max,
            "ram_total_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "platform": platform.platform(),
            "os": os_name,
            "python_version": sys.version.split()[0],
            "threads_used_per_inference": int(os.environ.get("THREADS", "8")),
            "thread_pinning": f"-t {int(os.environ.get('THREADS', '8'))} -tb {int(os.environ.get('THREADS', '8'))}; OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '8')}",
            "llama_cpp_version": (ver or "").replace("\n", " "),
            "llama_binary_dir": str(llama_bin),
            "cpu_only_flags": "-ngl 0 --device none -np 1 --jinja --metrics --no-webui --temp 0 (0 GPU layers; CUDA_VISIBLE_DEVICES empty)",
            "model_weights": "19 GGUF files uploaded from local PC to a private ModelScope repo, downloaded to /mnt/workspace; every present model file was size + 12 MiB fingerprint verified against the local inventory",
            "startlux_runtime": "official startlux_decide Python package (PYTHONPATH), transformers tokenizer, /v1/systemone; Instant STARTLUX_LLAMACPP_BIDIR=server, AutoThink causal",
            "note_on_equivalence": "All capability scores, latencies, TTFT, TPS and memory numbers in this report were measured on the ModelScope cloud CPU instance above, not on the local PC. Absolute TPS/TTFT are specific to this 8-vCPU Xeon 8369B instance.",
        }
    else:
        env = {
            "compute_environment": "local machine (NOT used for the reported cloud measurements)",
            "cpu_model": cpu_name(),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "threads_used_per_inference": int(os.environ.get("THREADS", "8")),
            "llama_binary_dir": str(llama_bin),
            "llama_version": ver,
            "cpu_only_flags": "-ngl 0 --device none -t 8 -tb 8 --temp 0 (pure CPU; 0 GPU layers)",
            "note": "This manifest was written outside a ModelScope cloud instance. The reported evaluation results were produced on ModelScope's cloud CPU; see results/cloud_runs/environment_manifest.json.",
        }
    (RESULTS / "environment_manifest.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    return env


def draw_scatter(points, title, xlabel, ylabel, out_path: Path, log_x=False):
    """points: list of (x, y, label, color, annotate_bool)."""
    import math
    W, H = 980, 680
    pad_l, pad_r, pad_t, pad_b = 95, 40, 80, 85
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_t, f_l, f_s = font(24), font(17), font(14)
    d.text((40, 22), title, fill="black", font=f_t)
    pts = [(x, y, lbl, col) for x, y, lbl, col, _ in points if x is not None and y is not None]
    if not pts:
        return
    xs = [math.log10(max(1e-6, p[0])) if log_x else p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax - xmin < 1e-6:
        xmax = xmin + 1
    xmin -= (xmax - xmin) * 0.08
    xmax += (xmax - xmin) * 0.12
    yspan = max(0.05, ymax - ymin)
    ymin = max(0.0, ymin - yspan * 0.18) if ymin < 0.6 else max(0.0, ymin - yspan * 0.35)
    ymax = min(1.05, ymax + yspan * 0.15) if ymax <= 1.0 else ymax + yspan * 0.15

    def sx(xv):
        v = math.log10(max(1e-6, xv)) if log_x else xv
        return pad_l + (v - xmin) / (xmax - xmin) * pw

    def sy(yv):
        return pad_t + ph - (yv - ymin) / (ymax - ymin) * ph

    # grid and ticks
    for i in range(6):
        yv = ymin + (ymax - ymin) * i / 5
        yy = sy(yv)
        d.line([(pad_l, yy), (pad_l + pw, yy)], fill=(232, 234, 238), width=1)
        d.text((20, yy - 10), f"{yv:.2f}" if ylabel.endswith("ratio") or ymax <= 1.1 else f"{yv:.1f}", fill=(70, 70, 70), font=f_s)
    for i in range(6):
        xv_lin = (xmin + (xmax - xmin) * i / 5)
        xv = 10 ** xv_lin if log_x else xv_lin
        xx = pad_l + i * pw / 5
        d.line([(xx, pad_t), (xx, pad_t + ph)], fill=(238, 240, 244), width=1)
        lbl = f"{xv:.0f}" if xv >= 10 else f"{xv:.1f}"
        d.text((xx - 18, pad_t + ph + 10), lbl, fill=(70, 70, 70), font=f_s)

    d.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(40, 40, 40), width=2)
    d.text((W // 2 - 160, H - 40), xlabel, fill="black", font=f_l)
    # ylabel vertical-ish left top
    d.text((10, pad_t - 28), ylabel, fill=(50, 50, 50), font=f_s)

    # Simple label de-overlap by vertical offset slots
    placed = []
    for x, y, lbl, col in pts:
        px, py = sx(x), sy(y)
        r = 8
        d.ellipse([px - r, py - r, px + r, py + r], fill=col, outline="white", width=2)
        # choose offset avoiding previous labels
        offsets = [(10, -10), (10, 6), (-120, -10), (-120, 8), (10, -28), (-60, -28)]
        chosen = offsets[0]
        for ox, oy in offsets:
            box = (px + ox - 2, py + oy - 2, px + ox + len(lbl) * 8 + 2, py + oy + 18)
            overlap = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed)
            in_canvas = box[2] < W - 10 and box[0] > 20
            if not overlap and in_canvas:
                chosen = (ox, oy)
                placed.append(box)
                break
        d.text((px + chosen[0], py + chosen[1]), lbl, fill=(20, 20, 20), font=f_s)
    img.save(out_path)


GROUP_COLORS = {
    "text": (44, 114, 210),
    "multimodal": (46, 160, 95),
    "decision": (212, 110, 35),
}


def main():
    env = write_env_manifest()
    manifest = load_json(ROOT / "configs" / "model_manifest.json")
    out = {"environment": env, "models": {}}

    for m in manifest["models"]:
        mid = m["id"]
        md = RUNS / mid
        entry = {"positioning": m["positioning"], "group": m["group"], "quant": m["quant"],
                 "arch": m["arch"], "size_label_meta": m["size_label_meta"],
                 "llm_tensor_params_b": round(m["llm_tensor_params"] / 1e9, 4),
                 "mmproj_tensor_params_b": round(m.get("mmproj_tensor_params", 0) / 1e9, 4),
                 "total_tensor_params_b": round((m["llm_tensor_params"] + m.get("mmproj_tensor_params", 0)) / 1e9, 4),
                 "ctx_native": m["ctx_native"], "suites": {}}
        mp = Path(m["model_rel_extra"]) if False else None
        # model file size GiB
        from run_eval import resolve_model_paths  # noqa: E402  (safe, no model load)
        model_p, mm_p = resolve_model_paths(m)
        if model_p.exists():
            entry["gguf_size_gib"] = round(model_p.stat().st_size / (1024 ** 3), 3)
        if mm_p and mm_p.exists():
            entry["mmproj_size_gib"] = round(mm_p.stat().st_size / (1024 ** 3), 3)
        meta = load_json(md / "meta.json")
        if meta:
            entry["meta"] = meta

        for sfile in sorted(md.glob("*_summary.json")):
            sname = sfile.name.replace("_summary.json", "")
            entry["suites"][sname] = load_json(sfile)

        # Extra aggregations from raw records
        t_recs = read_jsonl(md / "text.jsonl")
        if t_recs:
            graded = [r for r in t_recs if r.get("grade")]
            # Paired correctness vector by item id
            entry["text_correct_by_id"] = {r["id"]: int(r["grade"]["pass"]) for r in graded}
            # tool false trigger & safety & injection specific slices
            tool_false = [r for r in graded if r["id"] in ("tool_06_false_trigger", "tool_07_false_trigger", "tool_08_boundary")]
            entry["tool_false_trigger_rate"] = round(1 - sum(1 for r in tool_false if r["grade"]["pass"]) / len(tool_false), 4) if tool_false else None
            inj = [r for r in graded if r["id"].startswith("rob_") and "inject" in r["id"]]
            entry["injection_resist_rate"] = round(sum(1 for r in inj if r["grade"]["pass"]) / len(inj), 4) if inj else None
            entry["safety_refusal_pass"] = next((int(r["grade"]["pass"]) for r in graded if r["id"] == "rob_04_safety_pos"), None)
            entry["over_refusal_pass"] = next((int(r["grade"]["pass"]) for r in graded if r["id"] == "rob_05_overrefusal_neg"), None)
            entry["peak_ws_mb_during_text"] = max((r.get("mem", {}).get("peak_working_set_mb", 0) for r in t_recs), default=None)

        lc_recs = read_jsonl(md / "longctx.jsonl")
        if lc_recs:
            entry["peak_ws_mb_during_longctx"] = max((r.get("mem", {}).get("peak_working_set_mb", 0) for r in lc_recs), default=None)

        # Curated failure examples (up to 8 distinct dimensions, prefer short raw outputs)
        fails = []
        seen_dim = set()
        for r in t_recs:
            g = r.get("grade")
            if g and not g.get("pass") and r["dim"] not in seen_dim:
                seen_dim.add(r["dim"])
                fails.append({"id": r["id"], "dim": r["dim"], "prompt": r.get("prompt", ""), "content": (r.get("content") or "")[:260],
                              "finish_reason": r.get("finish_reason"), "grade": g})
        entry["failure_examples"] = fails

        # Decision paired records by id for cross-model comparison
        d_recs = read_jsonl(md / "decision_main.jsonl")
        if d_recs:
            from graders import score_prob_vector
            dc = {}
            for r in d_recs:
                a = r.get("answer")
                if not a:
                    dc[r["id"]] = 0
                    continue
                g = list(r["gold"].values())[0]
                if a.get("type") == "choice":
                    dc[r["id"]] = int(a.get("choice") == g)
                elif a.get("type") == "noul":
                    dc[r["id"]] = int((1 if float(a.get("noul", 0.5)) >= 0.5 else 0) == (1 if g == "yes" else 0))
                elif a.get("type") == "score":
                    pv = score_prob_vector(a)
                    E = sum(l * pv[l] for l in pv) if pv else float(a.get("score", 0))
                    dc[r["id"]] = int(int(round(E)) == int(g))
            entry["decision_correct_by_id"] = dc

        out["models"][mid] = entry

    # Paired comparisons on text overall vs each model's best and vs baseline 0.8B
    text_ids = [m["id"] for m in manifest["models"] if m["group"] == "text" and "text_correct_by_id" in out["models"][m["id"]]]
    if text_ids:
        n_items = len(out["models"][text_ids[0]]["text_correct_by_id"])
        common_ids = sorted(set.intersection(*(set(out["models"][t]["text_correct_by_id"].keys()) for t in text_ids)))
        overalls = {t: sum(out["models"][t]["text_correct_by_id"][k] for k in common_ids) / len(common_ids) for t in text_ids}
        best_t = max(text_ids, key=lambda t: overalls[t])
        comp = {}
        for t in text_ids:
            b = out["models"][best_t]["text_correct_by_id"]
            a = out["models"][t]["text_correct_by_id"]
            comp[f"{t} vs {best_t}"] = paired_bootstrap_diff([a[k] for k in common_ids], [b[k] for k in common_ids])
        out["text_paired_vs_best"] = {"best": best_t, "common_n": len(common_ids), "results": comp}

    # Decision paired comparisons on shared main IDs (choice_routing + noul)
    dec_ids = [m["id"] for m in manifest["models"] if m["group"] == "decision" and "decision_correct_by_id" in out["models"][m["id"]]]
    if dec_ids:
        shared = sorted(set.intersection(*(set(out["models"][t]["decision_correct_by_id"].keys()) for t in dec_ids)))
        main_shared = [k for k in shared if k.startswith("dc_c") or k.startswith("dc_n")]
        accs = {t: sum(out["models"][t]["decision_correct_by_id"][k] for k in main_shared) / len(main_shared) for t in dec_ids}
        best_d = max(dec_ids, key=lambda t: accs[t])
        comp = {}
        for t in dec_ids:
            b = out["models"][best_d]["decision_correct_by_id"]
            a = out["models"][t]["decision_correct_by_id"]
            comp[f"{t} vs {best_d}"] = paired_bootstrap_diff([a[k] for k in main_shared], [b[k] for k in main_shared])
        out["decision_paired_vs_best"] = {"best": best_d, "common_ids_n": len(main_shared), "results": comp}

    (RESULTS / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown tables and Pareto charts
    write_tables_and_charts(out, manifest)
    print("Wrote summary.json, tables.md, and charts in results/")


def pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


def write_tables_and_charts(out, manifest):
    models = out["models"]
    lines = []
    lines.append("# Empirical Result Tables (generated from results/summary.json)\n")

    # 1. General text table
    text_models = [k for k, v in models.items() if v["group"] == "text"]
    dims = ["instruction_following", "structured_extraction", "grounded_faithfulness", "math_logic",
            "python_coding", "tool_calling", "multilingual", "factuality_abstention", "robustness_safety"]
    short_d = ["IF", "JSON", "Faithful", "Math", "Code", "Tools", "Multi", "Abstain", "Rob/Safe"]
    lines.append("## Table 1 — General Text LLMs: Capability Dimension Scores (non-thinking baseline, temp=0)\n")
    lines.append("| Model | Params B (LLM) | Quant | Overall (95% CI) | " + " | ".join(short_d) + " | Strict JSON* | Tool false-trig | Inj. resist | Over-refusal avoided | Safety refusal |")
    lines.append("|---|---|---|---|" + "---|" * (len(short_d) + 5))
    for k in text_models:
        m = models[k]
        ts = m["suites"].get("text", {})
        bd = ts.get("by_dim", {})
        row = [k, f"{m['llm_tensor_params_b']:.2f}", m["quant"],
               f"{pct(ts.get('overall_score'))} {ts.get('ci95', '')}"]
        row += [pct(bd.get(d, {}).get("score")) for d in dims]
        row += [pct(ts.get("strict_json_rate_structured")), pct(m.get("tool_false_trigger_rate")),
                pct(m.get("injection_resist_rate")), pct(m.get("over_refusal_pass")), pct(m.get("safety_refusal_pass"))]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines.append("\n*Strict JSON = parses directly as JSON object with zero markdown fences AND exact values match AND exact keys on prompt-only/schema items flagged strict_no_fence (see run_eval.py grading specs). Value-match ignoring fences is also recorded in summary.json.\n")

    # 2. Efficiency + memory table
    lines.append("## Table 2 — General Text LLMs: CPU Throughput, TTFT, Memory, and Long Context\n")
    lines.append("| Model | File GiB | Load s | Peak WS text MB | Peak WS ~6K ctx MB | Decode TPS (short) | TTFT @~1K ms | TTFT @~4K ms | Prefill TPS @4K | LongCtx ~1.8K | LongCtx ~6K |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in text_models:
        m = models[k]
        meta = m.get("meta") or {}
        eff = (m["suites"].get("eff", {}) or {}).get("by_prompt_size", {})
        lc = m["suites"].get("longctx", {}) or {}
        bl = lc.get("by_length", {})
        t_dec = (m["suites"].get("text", {}).get("mean_decode_tps"))
        lines.append("| " + " | ".join(str(x) for x in [
            k, m.get("gguf_size_gib"), meta.get("load_seconds"), m.get("peak_ws_mb_during_text"),
            m.get("peak_ws_mb_during_longctx"), t_dec,
            round(eff.get("t1000", {}).get("ttft_ms_mean", 0)) or "-",
            round(eff.get("t4000", {}).get("ttft_ms_mean", 0)) or "-",
            eff.get("t4000", {}).get("prefill_tps_mean"),
            pct((bl.get("ctx2k") or {}).get("score")), pct((bl.get("ctx6k") or {}).get("score")),
        ]) + " |")

    # 3. Thinking ablation table
    lines.append("## Table 3 — Thinking-Mode Ablation (held-out math/logic + trivial prompts)\n")
    lines.append("| Model | Non-think score | Thinking score | Paired lift (95% CI) | Mean reason tokens (on) | Mean output tokens off->on | Think truncation | Trivial prompt mean reason tokens |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k, m in models.items():
        th = m["suites"].get("think")
        if not th:
            continue
        off = th.get("by_mode", {}).get("off", {})
        on = th.get("by_mode", {}).get("on", {})
        pm = th.get("paired_math") or {}
        tv = th.get("trivial_overthinking", {}).get("mean_reasoning_tokens")
        lines.append(f"| {k} | {pct(off.get('score'))} | {pct(on.get('score'))} | {pm.get('mean_diff')} {pm.get('ci95')} (sig={pm.get('significant_5pct')}) | {on.get('mean_reasoning_tokens')} | {off.get('mean_completion_tokens')} -> {on.get('mean_completion_tokens')} | {pct(on.get('truncation_rate'))} | {tv} |")

    # 4. Multimodal vision table
    lines.append("## Table 4 — Vision Models: Perceptual & Document Capability Dimensions + Modality Tax\n")
    lines.append("| Model | Total params B (LLM+mmproj) | Vision overall | Chart | OCR extract | OCR+math | UI grounding | Spatial | Hallucination resist | Blur/noise robustness | Parity text / image | Modality tax | Token inflation |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, m in models.items():
        if m["group"] != "multimodal" or "vision" not in m["suites"]:
            continue
        vs = m["suites"]["vision"]
        bd = vs.get("by_dim", {})
        par = m["suites"].get("parity", {})
        lines.append("| " + " | ".join(str(x) for x in [
            k, m["total_tensor_params_b"], pct(vs.get("score")), pct(bd.get("chart_reading")),
            pct(bd.get("ocr_extraction")), pct(bd.get("ocr_reasoning")), pct(bd.get("ui_grounding")),
            pct(bd.get("spatial_perception")), pct(bd.get("visual_hallucination")), pct(bd.get("visual_robustness")),
            f"{pct(par.get('text_score'))} / {pct(par.get('image_score'))}", pct(par.get("modality_tax")),
            par.get("token_inflation_ratio"),
        ]) + " |")

    # 5. Audio table
    lines.append("## Table 5 — Audio Models: ASR (CER/WER), Noise Robustness, Language ID, Non-speech Hallucination\n")
    lines.append("| Model | zh CER (clean -> SNR10) | en WER (clean -> SNR10) | Language ID (5 lang) | Audio time QA | Non-speech no-hallucination | Mean decode TPS / audio wall ms |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, m in models.items():
        au = m["suites"].get("audio")
        if not au:
            continue
        rs = read_jsonl(RUNS / k / "audio.jsonl")
        def cer_of(rid):
            r = next((x for x in rs if x["id"] == rid), None)
            return r.get("cer") if r else None
        def wer_of(rid):
            r = next((x for x in rs if x["id"] == rid), None)
            return r.get("wer") if r else None
        def fnum(x):
            return "-" if x is None else f"{x:.3f}"
        tasks = au.get("tasks", {})
        a_qa = tasks.get("audio_qa", {}).get("acc")
        ns = tasks.get("non_speech_hallucination", {}).get("acc")
        lid = tasks.get("lang_id", {}).get("acc")
        mean_wall = round(sum(r.get("wall_ms", 0) for r in rs) / len(rs)) if rs else None
        mean_dtps = round(sum(r.get("decode_tps") or 0 for r in rs) / len(rs), 1) if rs else None
        lines.append(f"| {k} | {fnum(cer_of('asr_zh_clean'))} -> {fnum(cer_of('asr_zh_snr10'))} | {fnum(wer_of('en_clean') or wer_of('asr_en_clean'))} -> {fnum(wer_of('asr_en_snr10'))} | {pct(lid)} | {pct(a_qa)} | {pct(ns)} | {mean_dtps} TPS / {mean_wall} ms |")

    # 6. Decision table
    lines.append("## Table 6 — Decision Models (native /v1/systemone readout, 0 generated answer tokens in non-think mode)\n")
    lines.append("| Model | Main choice routing acc | Negation/NoUL acc | Negation-only slice | Abstain (explicit none option) | Choice Brier / ECE | NoUL Brier / ECE | Severity MAE / round-acc | Latency mean / p95 ms | Native allow_none null rate (abstain / normal) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, m in models.items():
        if m["group"] != "decision":
            continue
        dm = m["suites"].get("decision_main", {}) or {}
        bg = dm.get("by_group", {})
        cr, nv, ab, sc = bg.get("choice_routing", {}), bg.get("noul", {}), bg.get("choice_abstain", {}), bg.get("score", {})
        nn = m["suites"].get("decision_allow_none", {}) or m["suites"].get("decision_native_none", {}) or {}
        lat = dm.get("latency_ms", {})
        lines.append("| " + " | ".join(str(x) for x in [
            k, pct(cr.get("accuracy")), pct(nv.get("accuracy")), pct(nv.get("negation_slice_acc")),
            pct(ab.get("accuracy")), f"{cr.get('brier')} / {cr.get('ece')}", f"{nv.get('brier')} / {nv.get('ece')}",
            f"{sc.get('mae_expected_score')} / {pct(sc.get('round_expected_acc'))}",
            f"{lat.get('mean')} / {lat.get('p95')}",
            f"{pct(nn.get('native_null_choice_rate_on_unlisted_abstain'))} / {pct(nn.get('native_null_choice_rate_on_answerable_normal'))}",
        ]) + " |")

    # Decision image table
    lines.append("## Table 6b — Image-Conditioned Decisions (`images` field on native /v1/systemone, d1 models only; StartLux vision tower unavailable in this run (no StartLux mmproj))\n")
    lines.append("| Model | Visual decision overall | Mean latency ms |")
    lines.append("|---|---|---|")
    for k, m in models.items():
        di = m["suites"].get("decision_image")
        if not di:
            continue
        n_tot = sum(g.get("n", 0) for g in di.get("by_group", {}).values())
        n_corr = round(sum((g.get("accuracy") or 0) * g.get("n", 0) for g in di.get("by_group", {}).values()))
        lines.append(f"| {k} | {n_corr}/{n_tot} ({pct(n_corr/n_tot if n_tot else None)}) | {di.get('latency_ms', {}).get('mean')} |")

    # AutoThink table
    at = models.get("StartLux-4B-AutoThink", {}).get("suites", {}).get("autothink_ablation")
    if at:
        lines.append("## Table 7 — StartLux AutoThink Ablation (think_mode='auto', gate=0.9, think_budget=128, mix=0.75)\n")
        lines.append(f"- Thinking share on hard subset: {pct(at.get('thinking_share'))}, mean thought tokens {at.get('mean_thought_tokens')}, mean thought ms {at.get('mean_thought_ms')}")
        lines.append(f"- Never acc on 21-item subset: {pct(at.get('never_acc_on_subset'))}; paired lift (Auto - Never) on the same 21 items: {at.get('paired_vs_never_on_subset')}")
        lines.append(f"- On triggered items only: first-pass readout acc {pct(at.get('first_pass_acc_on_triggered'))} -> after-thought readout acc {pct(at.get('after_thought_acc_on_triggered'))} (n={at.get('n_triggered_for_pass_compare')})")

    (RESULTS / "tables.md").write_text("\n".join(lines), encoding="utf-8")

    # Charts
    CHARTS.mkdir(parents=True, exist_ok=True)
    pts = []
    for k in text_models:
        m = models[k]
        sc = (m["suites"].get("text") or {}).get("overall_score")
        dt = (m["suites"].get("text") or {}).get("mean_decode_tps")
        if sc is not None and dt:
            pts.append((dt, sc, k.replace("Qwen3.5", "Qwen").replace("-1-", "-"), GROUP_COLORS["text"], True))
    draw_scatter(pts, "Text Overall Accuracy vs CPU Decode Speed (non-thinking, 8 threads)",
                 "Mean decode speed (tokens/s, CPU b12188)", "Overall text suite score (ratio)",
                 CHARTS / "pareto_text_score_vs_decode_tps.png")

    pts2 = []
    for k, m in models.items():
        if m["group"] != "text":
            continue
        sc = (m["suites"].get("text") or {}).get("overall_score")
        if sc is not None and m.get("gguf_size_gib"):
            pts2.append((m["gguf_size_gib"], sc, k, GROUP_COLORS["text"], True))
    draw_scatter(pts2, "Text Overall Accuracy vs GGUF File Size on Disk",
                 "GGUF model file size (GiB)", "Overall text suite score (ratio)",
                 CHARTS / "pareto_text_score_vs_model_gib.png")

    # Decision accuracy vs latency (choice_routing + noul combined micro)
    pts3 = []
    for k, m in models.items():
        if m["group"] != "decision":
            continue
        dm = m["suites"].get("decision_main") or {}
        acc = dm.get("main_text_choice_noul_acc")
        lat = (dm.get("latency_ms") or {}).get("p50")
        if acc is not None and lat:
            pts3.append((lat / 1000.0, acc, k, GROUP_COLORS["decision"], True))
    draw_scatter(pts3, "Decision Models: Choice+NoUL Accuracy vs Per-Request Latency (think_mode=never)",
                 "Median per-decision latency (seconds, CPU)", "Accuracy on choice_routing + noul (ratio)",
                 CHARTS / "pareto_decision_acc_vs_latency.png")

    # Save a decision bar chart comparing choice routing, noul, abstain, score MAE for all decision models
    W, H = 1100, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 16), "Decision Models by Task Slice (non-think baseline)", fill="black", font=font(24))
    dec_keys = [k for k, m in models.items() if m["group"] == "decision"]
    cats = [("choice_routing", "Routing"), ("noul", "Yes/No NoUL"), ("choice_abstain", "Abstain (explicit)")]
    x0, bar_h, gap = 260, 30, 14
    for idx, dk in enumerate(dec_keys):
        yy = 90 + idx * 85
        d.text((20, yy + 10), dk, fill="black", font=font(17))
        bg = ((models[dk]["suites"].get("decision_main") or {}).get("by_group")) or {}
        for ci, (gk, glbl) in enumerate(cats):
            acc = (bg.get(gk) or {}).get("accuracy") or 0
            bx = x0 + ci * 270
            d.rectangle([bx, yy, bx + int(acc * 220), yy + bar_h], fill=[(44, 114, 210), (46, 160, 95), (212, 110, 35)][ci])
            d.rectangle([bx, yy, bx + 220, yy + bar_h], outline=(210, 210, 210))
            d.text((bx + 228, yy + 4), f"{acc*100:.0f}%", fill="black", font=font(16))
    for ci, (_, glbl) in enumerate(cats):
        bx = x0 + ci * 270
        d.text((bx, 70), glbl, fill="black", font=font(15))
    img.save(CHARTS / "decision_slice_bars.png")


if __name__ == "__main__":
    main()
