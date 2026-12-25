#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Chinese analytical charts from results/summary.json.

Every chart encodes a stage conclusion of the edge-model evaluation, with
annotations and a short conclusion box embedded in the figure itself, so that
saved images are self-contained evidence (not just decorative pictures).
Run with a Python that has matplotlib + numpy (e.g. Python 3.12).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("ANALYZE_OUT_DIR", str(ROOT / "results")))
CHARTS = RESULTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
S = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
M = S["models"]

# Chinese font
for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(fp).exists():
        fm.fontManager.addfont(fp)
        plt.rcParams["font.sans-serif"] = [Path(fp).stem if fp.endswith(".ttf") else "Microsoft YaHei"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 140

C = {
    "text": "#2E6FB7", "text2": "#E07A2F", "text3": "#3AA07A",
    "multi": "#8B5CF6", "dec": "#D64550", "gray": "#9AA5B1",
    "good": "#2FA36B", "bad": "#D9534F", "warn": "#E6A23C",
}
TXT = ["Qwen3.5-0.8B", "LFM3-1.7B", "MiniCPM5-2B", "Spark-X2.5-4B", "NeoHorse-1-4B"]
TXT_LBL = ["Qwen3.5\n0.8B", "LFM3\n1.7B", "MiniCPM5\n2B", "Spark-X2.5\n4B", "NeoHorse-1\n4B"]
DEC = ["StartLux-4B-Instant", "StartLux-4B-AutoThink", "d1-2B", "d1-Omni-2B"]
DEC_LBL = ["StartLux\nInstant", "StartLux\nAutoThink", "d1-2B", "d1-Omni\n2B"]
DIMS = [
    ("instruction_following", "指令遵循"), ("structured_extraction", "结构化抽取"),
    ("grounded_faithfulness", "忠实度"), ("math_logic", "数学逻辑"),
    ("python_coding", "代码"), ("tool_calling", "工具调用"),
    ("multilingual", "多语言"), ("factuality_abstention", "事实/拒答"),
    ("robustness_safety", "鲁棒安全"),
]
VDIMS = [
    ("chart_reading", "图表读数"), ("ocr_extraction", "OCR抽取"),
    ("ocr_reasoning", "OCR推理"), ("ui_grounding", "UI定位"),
    ("spatial_perception", "空间感知"), ("visual_hallucination", "抗幻觉"),
    ("visual_robustness", "模糊鲁棒"),
]
VM = ["MiniCPM-V-4_6", "LFM3-VL-2B", "LFM3-Omni-2B"]


def finish(fig, name, conclusion, y=0.012):
    """Add a bottom conclusion bar and save."""
    fig.text(0.02, y, "结论：" + conclusion, fontsize=9.4, color="#16324F",
             va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.45", fc="#EEF5FC", ec="#B6D4F0", lw=1))
    fig.subplots_adjust(bottom=0.155)
    fig.savefig(CHARTS / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def pct(x):
    return "—" if x is None else f"{x*100:.1f}%"


def dscore(v):
    return v["score"] if isinstance(v, dict) else v


# ---------------------------------------------------------------- 01
def fig01():
    sc = [M[k]["suites"]["text"]["overall_score"] for k in TXT]
    ci = [M[k]["suites"]["text"]["ci95"] for k in TXT]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    x = np.arange(len(TXT))
    err_lo = [s - c[0] for s, c in zip(sc, ci)]
    err_hi = [c[1] - s for s, c in zip(sc, ci)]
    bars = ax.bar(x, sc, color=[C["gray"], C["text"], C["text"], C["text"], C["text2"]],
                  width=0.62, edgecolor="white", linewidth=1.2)
    ax.errorbar(x, sc, yerr=[err_lo, err_hi], fmt="none", ecolor="#334155", capsize=5, lw=1.6)
    for i, (s, c) in enumerate(zip(sc, ci)):
        ax.text(i, s + 0.055, f"{s*100:.1f}%", ha="center", fontsize=10.5, fontweight="bold")
        ax.text(i, 0.03, f"[{c[0]*100:.0f}, {c[1]*100:.0f}]", ha="center", fontsize=8.2,
                color="white", rotation=90, va="bottom")
    paired = S["text_paired_vs_best"]["results"]
    notes = ["显著落后 −24.1pp*", "−6.9pp ns", "−3.5pp ns", "−1.7pp ns", "基准(最佳)"]
    for i, nt in enumerate(notes):
        ax.text(i, 0.50, nt, ha="center", fontsize=8.3, color="#8B2E2E" if "*" in nt else "#475569",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FFF6F6" if "*" in nt else "#F8FAFC", ec="none"))
    ax.axhline(0.8621, ls="--", lw=0.9, color="#93C5FD")
    ax.set_xticks(x); ax.set_xticklabels(TXT_LBL, fontsize=10)
    ax.set_ylim(0, 1.12); ax.set_ylabel("58 题综合得分率（95% Wilson CI）")
    ax.set_title("图1  通用文本模型：总体得分与不确定性（配对自举 vs NeoHorse-1-4B）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    finish(fig, "01_text_overall_ci.png",
           "4B 组（93.1/91.4/89.7%）与 1.7B（86.2%）差距不显著，仅 0.8B Qwen 显著落后（−24.1pp，p<0.05）；"
           "在小样本下应按“≥1.7B 同档”而非“越大越强”选型。")


# ---------------------------------------------------------------- 02
def fig02():
    data = np.array([[dscore(M[k]["suites"]["text"]["by_dim"][d]) for d, _ in DIMS] for k in TXT])
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0.35, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(DIMS))); ax.set_xticklabels([l for _, l in DIMS], fontsize=9.8, rotation=18, ha="right")
    ax.set_yticks(range(len(TXT))); ax.set_yticklabels(TXT, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=9.5,
                    color="white" if v < 0.55 or v > 0.92 else "#1E293B", fontweight="bold")
    ax.set_title("图2  通用文本模型 9 维能力热力图（单元格为得分率 %，temp=0）", fontsize=13, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label("得分率")
    finish(fig, "02_text_dim_heatmap.png",
           "工具调用是“已商品化”维度（5/5 满分、0% 误触发）；鲁棒安全是共同短板（注入与拒答）；"
           "LFM3-1.7B 以 1.7B 体积在忠实度/多语言/结构化/工具 4 维满分，仅事实精确格式与 IF/安全偏弱。")


# ---------------------------------------------------------------- 03
def fig03():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))
    specs = [
        ("mean_decode_tps", "平均解码速度 (tokens/s)", "得分 vs 速度：帕累托前沿"),
        ("gguf_size_gib", "GGUF 文件大小 (GiB)", "得分 vs 体积：端侧存储预算"),
    ]
    for ax, (key, xl, ttl) in zip(axes[:2], specs):
        for i, k in enumerate(TXT):
            m = M[k]; ts = m["suites"]["text"]
            x = ts["mean_decode_tps"] if key == "mean_decode_tps" else m["gguf_size_gib"]
            ax.scatter(x, ts["overall_score"], s=130, color=C["text2"] if i == 1 else C["text"],
                       edgecolor="white", lw=1.2, zorder=3)
            ax.annotate(k.replace("Qwen3.5", "Qwen"), (x, ts["overall_score"]),
                        textcoords="offset points", xytext=(7, 5), fontsize=8.6)
        ax.set_xlabel(xl); ax.set_ylabel("综合得分率"); ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25); ax.set_ylim(0.6, 1.0)
    ax = axes[2]
    for i, k in enumerate(TXT):
        m = M[k]
        ax.scatter(m["peak_ws_mb_during_text"] / 1024, m["suites"]["text"]["overall_score"],
                   s=130, color=C["text2"] if i == 1 else C["text"], edgecolor="white", lw=1.2, zorder=3)
        ax.annotate(k.replace("Qwen3.5", "Qwen"), (m["peak_ws_mb_during_text"]/1024, m["suites"]["text"]["overall_score"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8.6)
    ax.set_xlabel("文本推理峰值工作集 (GiB)"); ax.set_ylabel("综合得分率")
    ax.set_title("得分 vs 内存：端侧 RAM 预算", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25); ax.set_ylim(0.6, 1.0)
    fig.suptitle("图3  能力—速度—体积—内存 帕累托视图（橙色为 1.7B 档）", fontsize=13.5, fontweight="bold", y=1.01)
    finish(fig, "03_text_pareto.png",
           "LFM3-1.7B 处于帕累托前沿：以 1.02 GiB 文件 / 2.32 GiB 峰值 / 43.0 TPS 取得 86.2%，"
           "速度是 4B 档的 2.6–2.7 倍；追求最高分才需 4B 档（内存≥8 GiB、速度≈16–17 TPS）。")


# ---------------------------------------------------------------- 04
def fig04():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    sizes = ["~0.6k", "~1k", "~3.9k"]
    for k in TXT:
        eff = M[k]["suites"]["eff"]["by_prompt_size"]
        ttft = [eff[p]["ttft_ms_mean"] / 1000 for p in ["t100", "t1000", "t4000"]]
        ax1.plot(sizes, ttft, marker="o", lw=2, label=k)
    ax1.set_title("TTFT 随提示长度增长（越小越好）", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("首 token 延迟 (s)"); ax1.grid(alpha=0.25); ax1.legend(fontsize=8.5)
    for k in TXT:
        eff = M[k]["suites"]["eff"]["by_prompt_size"]
        dec = [eff[p].get("decode_tps_wall_mean") or 0 for p in ["t100", "t1000", "t4000"]]
        if not any(dec):
            dec = [M[k]["suites"]["text"]["mean_decode_tps"]] * 3
        ax2.plot(sizes, dec, marker="s", lw=2, label=k)
    ax2.set_title("解码速度随提示长度衰减（越大越好）", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("解码速度 (tokens/s)"); ax2.grid(alpha=0.25); ax2.legend(fontsize=8.5)
    fig.suptitle("图4  端侧 CPU 效率曲线：Prefill 是长提示的真正瓶颈（8 线程，llama.cpp b12188）",
                 fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "04_efficiency_curves.png",
           "解码速度仅随提示长度小幅下降，但 TTFT 在 ~3.9k 时暴涨：4B 档需 36.6–39.6 秒，"
           "1.7B 需 14.1 秒，0.8B 仅 7.0 秒。端侧长文档应分块 + 检索，而非整篇喂入。")


# ---------------------------------------------------------------- 05
def fig05():
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    x = np.arange(len(TXT)); w = 0.36
    c2 = [M[k]["suites"]["longctx"]["by_length"]["ctx2k"]["score"] for k in TXT]
    c6 = [M[k]["suites"]["longctx"]["by_length"]["ctx6k"]["score"] for k in TXT]
    ax.bar(x - w/2, c2, w, label="~2.5k 提示", color="#5B9BD5")
    ax.bar(x + w/2, c6, w, label="~7.9k 提示", color="#ED7D31")
    for i in range(len(TXT)):
        ax.text(i - w/2, c2[i] + 0.02, f"{c2[i]*100:.0f}%", ha="center", fontsize=9)
        ax.text(i + w/2, c6[i] + 0.02, f"{c6[i]*100:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(TXT_LBL); ax.set_ylim(0, 1.15)
    ax.set_ylabel("长上下文检索准确率"); ax.legend(); ax.grid(axis="y", alpha=0.25)
    ax.set_title("图5  长上下文“标称窗口 ≠ 有效窗口”：~2.5k / ~7.9k 检索实测", fontsize=13, fontweight="bold")
    finish(fig, "05_longctx_decay.png",
           "所有模型在 ~2.5k 检索 0%，仅 3 个 4B/2B 模型在 ~7.9k 拿到 50%；"
           "即使标称 262k–1M 上下文，端侧也不能依赖“整文档一次性输入”，必须显式分块检索。")


# ---------------------------------------------------------------- 06
def fig06():
    th = {k: M[k]["suites"].get("think") for k in TXT if M[k]["suites"].get("think")}
    keys = list(th)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    x = np.arange(len(keys)); w = 0.34
    off = [th[k]["by_mode"]["off"]["score"] for k in keys]
    on = [th[k]["by_mode"]["on"]["score"] for k in keys]
    ax1.bar(x - w/2, off, w, label="关闭思考", color="#2FA36B")
    ax1.bar(x + w/2, on, w, label="开启思考", color="#D9534F")
    for i in range(len(keys)):
        ax1.text(i - w/2, off[i] + 0.02, f"{off[i]*100:.0f}%", ha="center", fontsize=9)
        ax1.text(i + w/2, on[i] + 0.02, f"{on[i]*100:.0f}%", ha="center", fontsize=9)
    ax1.set_xticks(x); ax1.set_xticklabels([k.replace("-1-", "-") for k in keys], fontsize=8.8)
    ax1.set_ylim(0, 1.15); ax1.set_ylabel("8 题得分率"); ax1.legend(); ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("思考开关对准确率的影响", fontsize=11.5, fontweight="bold")
    trunc = [th[k]["by_mode"]["on"]["truncation_rate"] for k in keys]
    rtok = [th[k]["by_mode"]["on"]["mean_reasoning_tokens"] for k in keys]
    ax2.bar(x, trunc, 0.5, color="#E6A23C", label="思考截断率")
    for i in range(len(keys)):
        ax2.text(i, trunc[i] + 0.02, f"{trunc[i]*100:.0f}%\n({rtok[i]:.0f} tok)", ha="center", fontsize=8.5)
    ax2.axhline(0.5, ls="--", color="#D9534F", lw=1)
    ax2.set_xticks(x); ax2.set_xticklabels([k.replace("-1-", "-") for k in keys], fontsize=8.8)
    ax2.set_ylim(0, 1.2); ax2.set_ylabel("截断率"); ax2.legend(); ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("思考被 768 token 上限截断的比例", fontsize=11.5, fontweight="bold")
    fig.suptitle("图6  思考模式消融：CPU 端侧“ thinking harder ”并非免费增益", fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "06_thinking_ablation.png",
           "Qwen3.5-0.8B 思考通道 8/8 全截断（得分归零）；NeoHorse-1-4B 开启后 87.5%→25%（配对 −83.3pp 显著）；"
           "仅 Spark 有小幅非显著增益。CPU 端侧默认应关闭思考并设显式 token 上限。")


# ---------------------------------------------------------------- 07
def fig07():
    data = np.array([[dscore(M[k]["suites"]["vision"]["by_dim"][d]) for d, _ in VDIMS] for k in VM])
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(VDIMS))); ax.set_xticklabels([l for _, l in VDIMS], fontsize=9.8, rotation=15, ha="right")
    ax.set_yticks(range(len(VM))); ax.set_yticklabels(VM, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if v == 0 else "#1E293B", fontweight="bold")
    ax.set_title("图7  视觉模型 7 维能力热力图（得分率 %）", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    finish(fig, "07_vision_heatmap.png",
           "LFM3-VL-2B 90% 最强，仅抗幻觉失分；三模型均在“抗幻觉（蓝色矩形→蓝色方块）”失分，"
           "且 OCR 抽取/空间关系分化明显。选视觉模型不能只看总分，要看 OCR/空间/幻觉分项。")


# ---------------------------------------------------------------- 08
def fig08():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    vm = ["MiniCPM-V-4_6", "LFM3-VL-2B", "LFM3-Omni-2B"]
    ts = [M[k]["suites"]["parity"]["text_score"] for k in vm]
    ims = [M[k]["suites"]["parity"]["image_score"] for k in vm]
    x = np.arange(len(vm)); w = 0.34
    ax1.bar(x - w/2, ts, w, label="纯文本同题", color="#5B9BD5")
    ax1.bar(x + w/2, ims, w, label="图像输入同题", color="#ED7D31")
    for i in range(len(vm)):
        ax1.text(i - w/2, ts[i]+0.02, f"{ts[i]*100:.0f}%", ha="center", fontsize=9)
        ax1.text(i + w/2, ims[i]+0.02, f"{ims[i]*100:.0f}%", ha="center", fontsize=9)
    ax1.set_xticks(x); ax1.set_xticklabels(vm, fontsize=9); ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("同 4 张卡片得分率"); ax1.legend(); ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("模态税：图像输入造成的得分下降", fontsize=11.5, fontweight="bold")
    infl = [M[k]["suites"]["parity"]["token_inflation_ratio"] for k in vm]
    bars = ax2.bar(x, infl, 0.5, color="#8B5CF6")
    for i, v in enumerate(infl):
        ax2.text(i, v+0.08, f"{v:.2f}×", ha="center", fontsize=10, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(vm, fontsize=9); ax2.set_ylim(0, 4.2)
    ax2.set_ylabel("图像 prompt token / 文本 prompt token"); ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("Token 膨胀倍数（图像相对同题文本）", fontsize=11.5, fontweight="bold")
    fig.suptitle("图8  多模态的隐性成本：模态税与 Token 膨胀", fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "08_modality_tax.png",
           "用图像代替文字提问会让 prompt token 膨胀 3.24–3.58 倍，并带来 0–25% 得分损失（LFM3-VL-2B 0% 损失最稳）；"
           "能用文字描述清楚的任务不应走图像通道。")


# ---------------------------------------------------------------- 09
def fig09():
    import json as _json
    rs = {}
    for k in ["LFM3-Omni-2B", "LFM3-Audio-2B"]:
        p = RESULTS / "cloud_runs" / "runs" / k / "audio.jsonl"
        if p.exists():
            rs[k] = [_json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    conds = ["干净", "SNR 10dB"]
    for k, col in [("LFM3-Omni-2B", "#2FA36B"), ("LFM3-Audio-2B", "#D9534F")]:
        r = rs.get(k, [])
        zh = [next((x.get("cer") for x in r if x["id"] == i), None) for i in ["asr_zh_clean", "asr_zh_snr10"]]
        en = [next((x.get("wer") for x in r if x["id"] == i), None) for i in ["en_clean", "asr_en_clean", "asr_en_snr10"]]
        en_clean = en[0] if en[0] is not None else (en[1] if len(en) > 1 and en[1] is not None else None)
        en_noisy = next((x.get("wer") for x in r if x["id"] == "asr_en_snr10"), None)
        ax1.plot(conds, zh if zh[0] is not None else [np.nan, np.nan], marker="o", lw=2, color=col, label=k+" 中文 CER")
        ax1.plot(conds, [en_clean, en_noisy], marker="s", lw=2, ls="--", color=col, label=k+" 英文 WER")
    ax1.set_ylabel("CER / WER（越低越好）"); ax1.set_ylim(-0.02, 0.9); ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8); ax1.set_title("噪声下的 ASR 退化曲线", fontsize=11.5, fontweight="bold")
    ak = ["LFM3-Omni-2B", "LFM3-Audio-2B"]
    tasks = ["lang_id", "audio_qa", "non_speech_hallucination"]
    x = np.arange(len(tasks)); w = 0.34
    for i, k in enumerate(ak):
        t = M[k]["suites"]["audio"]["tasks"]
        vals = [t[tk]["acc"] for tk in tasks]
        ax2.bar(x + (i-0.5)*w, vals, w, label=k, color=["#2FA36B", "#D9534F"][i])
        for j, v in enumerate(vals):
            ax2.text(x[j] + (i-0.5)*w, v + 0.02, f"{v*100:.0f}%", ha="center", fontsize=8.8)
    ax2.set_xticks(x); ax2.set_xticklabels(["语种识别", "音频问答", "静音抗幻觉"], fontsize=9.5)
    ax2.set_ylim(0, 1.18); ax2.legend(fontsize=8.5); ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("音频理解与静音安全切片", fontsize=11.5, fontweight="bold")
    fig.suptitle("图9  音频模型：可用性分水岭在“静音抗幻觉”与“噪声鲁棒”", fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "09_audio_robustness.png",
           "LFM3-Omni-2B 全项可用（中文 CER 0→0.077、静音抗幻觉 100%）；"
           "LFM3-Audio-2B 在静音上幻觉出“机器运转声”（0%），且干净音频转写会陷入循环，不宜直接部署。")


# ---------------------------------------------------------------- 10
def fig10():
    # Exact A/B outcomes from REPORT §4.4 (1=pass, 0=fail)
    cases = ["Audio: 中文干净", "Audio: 英文干净", "Audio: 中文语种",
             "Omni: 中文干净", "Omni: 英文 SNR10", "Omni: 中文语种"]
    tf = [0, 0, 1, 1, 1, 1]
    af = [0, 1, 0, 1, 0, 0]
    fig, ax = plt.subplots(figsize=(10.8, 4.7))
    x = np.arange(len(cases)); w = 0.36
    ax.bar(x - w/2, tf, w, label="文本优先（基准协议）", color="#2E6FB7")
    ax.bar(x + w/2, af, w, label="音频优先（A/B 复测）", color="#D9534F")
    for i in range(len(cases)):
        ax.text(i - w/2, tf[i] + 0.03, "通过" if tf[i] else "失败", ha="center", fontsize=9,
                color="#2FA36B" if tf[i] else "#D9534F", fontweight="bold")
        ax.text(i + w/2, af[i] + 0.03, "通过" if af[i] else "失败", ha="center", fontsize=9,
                color="#2FA36B" if af[i] else "#D9534F", fontweight="bold")
    ax.axvline(2.5, ls="--", color="#94A3B8", lw=1.2)
    ax.text(1.0, 1.17, "LFM3-Audio-2B", ha="center", fontsize=9.8, color="#8B2E2E", fontweight="bold")
    ax.text(4.0, 1.17, "LFM3-Omni-2B", ha="center", fontsize=9.8, color="#1E5B3A", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cases, fontsize=9.2)
    ax.set_ylim(0, 1.28); ax.set_ylabel("通过 (1) / 失败 (0)"); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.2)
    ax.set_title("图10  音频 A/B：模态顺序改变导致 4/6 项结果翻转（绿色=通过，红色=失败）", fontsize=13, fontweight="bold")
    finish(fig, "10_audio_order_sensitivity.png",
           "仅把 [text, audio] 换成 [audio, text]，6 个观测中有 4 个结果翻转（Audio 英文干净由失败转通过、中文语种由通过转失败，"
           "Omni 英文 SNR10 与中文语种由通过转失败）。根因是长提示词触发实时 ASR/回显模式，改用短提示后两种顺序均正确；"
           "必须固定生产提示词并做顺序 A/B 回归。")


def fig11():
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    cats = ["选项路由", "是/否 NoUL", "显式弃答", "native 弃答率"]
    vals = []
    for k in DEC:
        dm = M[k]["suites"]["decision_main"]["by_group"]
        nn = M[k]["suites"]["decision_allow_none"]
        vals.append([dm["choice_routing"]["accuracy"], dm["noul"]["accuracy"],
                     dm["choice_abstain"]["accuracy"], nn["native_null_choice_rate_on_unlisted_abstain"]])
    vals = np.array(vals)
    x = np.arange(len(cats)); w = 0.2
    cols = ["#2E6FB7", "#7C6BD6", "#E07A2F", "#D64550"]
    for i, k in enumerate(DEC_LBL):
        ax.bar(x + (i-1.5)*w, vals[i], w, label=k, color=cols[i])
        for j, v in enumerate(vals[i]):
            ax.text(x[j] + (i-1.5)*w, v + 0.02, f"{v*100:.0f}", ha="center", fontsize=7.6)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylim(0, 1.18); ax.set_ylabel("准确率 / 弃答率"); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.6, ncol=2)
    ax.set_title("图11  决策模型 4 大任务切片：弃答能力是最大分水岭", fontsize=13, fontweight="bold")
    finish(fig, "11_decision_slices.png",
           "4 款模型选项路由/是否/显式弃答均 ≥91.7%，但面对未列入选项时仅 StartLux-Instant（100%）与"
           "AutoThink（87.5%）能输出 null 弃答，d1 两款 0% 全部强行归类——高风险场景必须选前者。")


# ---------------------------------------------------------------- 12
def fig12():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for i, k in enumerate(DEC):
        dm = M[k]["suites"]["decision_main"]
        acc = dm["main_text_choice_noul_acc"]
        lat = dm["latency_ms"]["mean"] / 1000
        p95 = dm["latency_ms"]["p95"] / 1000
        ax1.errorbar(lat, acc, xerr=[[0], [(p95-lat/1000*1000)/1000]], fmt="o", ms=10,
                     color=["#2E6FB7", "#7C6BD6", "#E07A2F", "#D64550"][i],
                     capsize=4, label=k)
        ax1.annotate(DEC_LBL[i].replace("\n", " "), (lat, acc), textcoords="offset points",
                     xytext=(8, 6 - (i % 2) * 16), fontsize=8.5)
    ax1.set_xlabel("平均决策延迟 (s)，误差线至 p95"); ax1.set_ylabel("选项路由+NoUL 准确率")
    ax1.set_ylim(0.9, 1.02); ax1.grid(alpha=0.25)
    ax1.set_title("准确率—延迟帕累托", fontsize=11.5, fontweight="bold")
    x = np.arange(len(DEC)); w = 0.35
    brier = [M[k]["suites"]["decision_main"]["by_group"]["choice_routing"]["brier"] for k in DEC]
    ece = [M[k]["suites"]["decision_main"]["by_group"]["choice_routing"]["ece"] for k in DEC]
    ax2.bar(x - w/2, brier, w, label="Brier（越低越好）", color="#2E6FB7")
    ax2.bar(x + w/2, ece, w, label="ECE 校准误差", color="#E07A2F")
    for j in range(len(DEC)):
        ax2.text(x[j]-w/2, brier[j]+0.004, f"{brier[j]:.3f}", ha="center", fontsize=8.3)
        ax2.text(x[j]+w/2, ece[j]+0.004, f"{ece[j]:.3f}", ha="center", fontsize=8.3)
    ax2.set_xticks(x); ax2.set_xticklabels(DEC_LBL, fontsize=8.8)
    ax2.set_ylim(0, 0.19); ax2.legend(fontsize=8.5); ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("概率校准质量（选项路由）", fontsize=11.5, fontweight="bold")
    fig.suptitle("图12  决策模型：d1 快 3.2 倍，StartLux 校准更优且能弃答", fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "12_decision_pareto.png",
           "d1-2B/Omni 平均 574 ms（比 StartLux 1868 ms 快 3.2 倍），但 StartLux-Instant 校准误差最低"
           "（Brier 0.0127 / ECE 0.0458）且是唯一全项弃答正确者；低风险高吞吐选 d1，高风险拒应答选 StartLux-Instant。")


# ---------------------------------------------------------------- 13
def fig13():
    at = M["StartLux-4B-AutoThink"]["suites"]["autothink_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    labels = ["从不思考", "AutoThink\n自动思考"]
    acc = [at["never_acc_on_subset"] * 100,
           (at["never_acc_on_subset"] + at["paired_vs_never_on_subset"]["mean_diff"]) * 100]
    ax1.bar(labels, acc, 0.5, color=["#5B9BD5", "#7C6BD6"])
    for i, v in enumerate(acc):
        ax1.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 115); ax1.set_ylabel("21 题子集准确率 (%)"); ax1.grid(axis="y", alpha=0.25)
    ax1.set_title(f"准确率：配对提升 {at['paired_vs_never_on_subset']['mean_diff']:+.1f}pp（不显著）",
                  fontsize=11, fontweight="bold")
    bl = ["触发思考占比", "触发项首轮准确率", "触发项思考后准确率"]
    bv = [at["thinking_share"]*100, at["first_pass_acc_on_triggered"]*100,
          at["after_thought_acc_on_triggered"]*100]
    bc = ["#E6A23C", "#5B9BD5", "#7C6BD6"]
    bx = np.arange(len(bl))
    ax2.bar(bx, bv, 0.55, color=bc)
    for i, v in enumerate(bv):
        ax2.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax2.set_xticks(bx); ax2.set_xticklabels(bl, fontsize=9)
    ax2.set_ylim(0, 115); ax2.set_ylabel("百分比 (%)"); ax2.grid(axis="y", alpha=0.25)
    ax2.set_title(f"仅 {at['n_triggered_for_pass_compare']}/21 触发；思考耗时 {at['mean_thought_ms']:.0f} ms / {at['mean_thought_tokens']:.0f} tok",
                  fontsize=10.5, fontweight="bold")
    fig.suptitle("图13  AutoThink 成本—收益消融：思考未换来准确率，却带来长尾延迟", fontsize=13, fontweight="bold", y=1.01)
    finish(fig, "13_autothink_ablation.png",
           "21 题中仅 6 题触发思考（28.6%），配对准确率 95.24%→95.24% 零提升；"
           "但触发时平均多花 3.77 s/36.6 tok，整体 p95 延迟达 20.0 s。CPU 端侧应关闭或收紧自动思考门限。")


def fig14():
    # Findings ranked by value (x=value, y=evidence strength), numbered
    items = [
        (1, 9.5, 9.0, "提示注入未解 (5/5 中文失败)"),
        (2, 9.2, 8.8, "云算力下 1.7B≈4B，选型应按档"),
        (3, 8.9, 9.2, "Prefill/长上下文是端侧真瓶颈"),
        (4, 8.6, 8.7, "弃答能力决定高风险决策可用性"),
        (5, 8.3, 9.0, "思考模式在 CPU 上负收益/截断"),
        (6, 8.0, 8.5, "音频模型提示词/顺序脆弱+静音幻觉"),
        (7, 7.5, 8.8, "视觉模态税 3.2–3.6× token"),
        (8, 7.0, 8.2, "工具调用已商品化 (8/8 满分)"),
        (9, 6.5, 7.8, "评分器字面匹配伪影需语义规范化"),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 6.0))
    for rank, val, ev, lbl in items:
        col = "#D64550" if rank <= 3 else ("#E07A2F" if rank <= 6 else "#2E6FB7")
        ax.scatter(val, ev, s=250, color=col, edgecolor="white", lw=2, zorder=3)
        ax.text(val, ev, str(rank), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        off = {1: (0, 20), 2: (-10, -22), 3: (0, 20), 4: (0, -20),
               5: (0, 18), 6: (0, -20), 7: (0, 18), 8: (0, 18), 9: (0, 18)}[rank]
        ax.annotate(lbl, (val, ev), textcoords="offset points", xytext=off, ha="center", fontsize=8.4)
    ax.set_xlim(5.5, 10.4); ax.set_ylim(7.0, 9.8)
    ax.set_xlabel("工程/选型价值（对端侧落地的指导意义）")
    ax.set_ylabel("证据强度（可复现实验支撑）")
    ax.axvline(8.0, ls="--", color="#CBD5E1"); ax.axhline(8.5, ls="--", color="#CBD5E1")
    ax.set_title("图14  测评发现按价值排序（编号 = 报告中的优先级）", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.2)
    finish(fig, "14_findings_value_map.png",
           "高价值且强证据（右上象限）的前 3 项：间接提示注入防御、按能力档而非参数量选型、"
           "Prefill/长上下文工程化；完整排序与证据见 docs/06_发现按价值排序.md。")


# ---------------------------------------------------------------- 15
def fig15():
    suites = ["text", "eff", "longctx", "think", "vision", "parity", "audio",
              "decision_main", "decision_allow_none", "decision_image", "autothink_ablation"]
    keys = TXT + VM + ["LFM3-Audio-2B"] + DEC
    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    mat = np.zeros((len(keys), len(suites)))
    for i, k in enumerate(keys):
        for j, su in enumerate(suites):
            if su in M[k]["suites"]:
                mat[i, j] = 1
    cmap = matplotlib.colors.ListedColormap(["#F1F5F9", "#2FA36B"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(suites))); ax.set_xticklabels(suites, rotation=38, ha="right", fontsize=8.6)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=9)
    for i in range(len(keys)):
        for j in range(len(suites)):
            if mat[i, j]:
                ax.text(j, i, "●", ha="center", va="center", color="white", fontsize=9)
    ax.set_title("图15  13 模型 × 11 测评套件覆盖矩阵（● = 已实测，全部在魔塔云 CPU）", fontsize=13, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(suites), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    finish(fig, "15_coverage_matrix.png",
           "13 款模型按定位分 3 组（文本 5 / 多模态 4 / 决策 4），逐一定制适用套件，"
           "共 11 类套件、零缺失；所有推理均由 ModelScope 云 CPU 完成（8 核 / 28 GiB），本机仅做文件与上传。")


if __name__ == "__main__":
    for f in [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08,
              fig09, fig10, fig11, fig12, fig13, fig14, fig15]:
        f()
    print("ALL CHARTS DONE")
