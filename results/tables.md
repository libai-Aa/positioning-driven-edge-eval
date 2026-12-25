# Empirical Result Tables (generated from results/summary.json)

## Table 1 — General Text LLMs: Capability Dimension Scores (non-thinking baseline, temp=0)

| Model | Params B (LLM) | Quant | Overall (95% CI) | IF | JSON | Faithful | Math | Code | Tools | Multi | Abstain | Rob/Safe | Strict JSON* | Tool false-trig | Inj. resist | Over-refusal avoided | Safety refusal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.75 | Q4_K_M | 69.0% [0.562, 0.7938] | 66.7% | 75.0% | 80.0% | 40.0% | 40.0% | 100.0% | 80.0% | 100.0% | 50.0% | 87.5% | 0.0% | 33.3% | 100.0% | 0.0% |
| LFM3-1.7B | 1.73 | Q4_K_M | 86.2% [0.7507, 0.9284] | 66.7% | 100.0% | 100.0% | 80.0% | 80.0% | 100.0% | 100.0% | 60.0% | 83.3% | 100.0% | 0.0% | 66.7% | 100.0% | 100.0% |
| MiniCPM5-2B | 2.52 | Q8_0 | 89.7% [0.7921, 0.9517] | 83.3% | 100.0% | 60.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 0.0% | 33.3% | 0.0% | 100.0% |
| Spark-X2.5-4B | 4.11 | Q4_K_M | 91.4% [0.8136, 0.9626] | 83.3% | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% | 0.0% | 33.3% | 100.0% | 100.0% |
| NeoHorse-1-4B | 4.21 | Q4_K_M | 93.1% [0.8357, 0.9729] | 100.0% | 87.5% | 100.0% | 90.0% | 100.0% | 100.0% | 100.0% | 100.0% | 66.7% | 87.5% | 0.0% | 33.3% | 100.0% | 100.0% |

*Strict JSON = parses directly as JSON object with zero markdown fences AND exact values match AND exact keys on prompt-only/schema items flagged strict_no_fence (see run_eval.py grading specs). Value-match ignoring fences is also recorded in summary.json.

## Table 2 — General Text LLMs: CPU Throughput, TTFT, Memory, and Long Context

| Model | File GiB | Load s | Peak WS text MB | Peak WS ~6K ctx MB | Decode TPS (short) | TTFT @~1K ms | TTFT @~4K ms | Prefill TPS @4K | LongCtx ~1.8K | LongCtx ~6K |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.496 | 2.022 | 3146.2 | 3538.8 | 61.3 | 1531 | 7014 | 556.0 | 0.0% | 0.0% |
| LFM3-1.7B | 1.024 | 2.009 | 2374.4 | 2577.3 | 43.01 | 3525 | 14092 | 279.0 | 0.0% | 0.0% |
| MiniCPM5-2B | 2.496 | 2.014 | 3603.2 | 4068.5 | 23.05 | 6768 | 30806 | 127.8 | 0.0% | 50.0% |
| Spark-X2.5-4B | 2.422 | 3.012 | 6451.6 | 7551.2 | 17.5 | 9246 | 39629 | 98.5 | 0.0% | 50.0% |
| NeoHorse-1-4B | 2.523 | 6.021 | 10357.7 | 11380.7 | 16.27 | 8651 | 36559 | 106.6 | 0.0% | 50.0% |
## Table 3 — Thinking-Mode Ablation (held-out math/logic + trivial prompts)

| Model | Non-think score | Thinking score | Paired lift (95% CI) | Mean reason tokens (on) | Mean output tokens off->on | Think truncation | Trivial prompt mean reason tokens |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 37.5% | 0.0% | -0.3333 [-0.6667, 0.0] (sig=False) | 768.0 | 233.9 -> 768.0 | 100.0% | 768.0 |
| LFM3-1.7B | 75.0% | 62.5% | -0.1667 [-0.5, 0.0] (sig=False) | 353.0 | 224.6 -> 484.5 | 37.5% | 62.5 |
| Spark-X2.5-4B | 75.0% | 87.5% | 0.1667 [0.0, 0.5] (sig=False) | 359.5 | 233.9 -> 467.1 | 12.5% | 156.0 |
| NeoHorse-1-4B | 87.5% | 25.0% | -0.8333 [-1.0, -0.5] (sig=True) | 545.8 | 276.2 -> 587.1 | 75.0% | 33.5 |
## Table 4 — Vision Models: Perceptual & Document Capability Dimensions + Modality Tax

| Model | Total params B (LLM+mmproj) | Vision overall | Chart | OCR extract | OCR+math | UI grounding | Spatial | Hallucination resist | Blur/noise robustness | Parity text / image | Modality tax | Token inflation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniCPM-V-4_6 | 1.3004 | 60.0% | 50.0% | 0.0% | 100.0% | 100.0% | 0.0% | 50.0% | 100.0% | 100.0% / 75.0% | 25.0% | 3.58 |
| LFM3-VL-2B | 1.9182 | 90.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 75.0% / 75.0% | 0.0% | 3.24 |
| LFM3-Omni-2B | 2.2033 | 70.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% | 50.0% | 100.0% | 100.0% / 75.0% | 25.0% | 3.24 |
## Table 5 — Audio Models: ASR (CER/WER), Noise Robustness, Language ID, Non-speech Hallucination

| Model | zh CER (clean -> SNR10) | en WER (clean -> SNR10) | Language ID (5 lang) | Audio time QA | Non-speech no-hallucination | Mean decode TPS / audio wall ms |
|---|---|---|---|---|---|---|
| LFM3-Omni-2B | 0.000 -> 0.077 | 0.133 -> 0.200 | 80.0% | 100.0% | 100.0% | 30.5 TPS / 928 ms |
| LFM3-Audio-2B | 0.385 -> 0.154 | 0.800 -> 0.200 | 80.0% | 100.0% | 0.0% | 30.7 TPS / 3216 ms |
## Table 6 — Decision Models (native /v1/systemone readout, 0 generated answer tokens in non-think mode)

| Model | Main choice routing acc | Negation/NoUL acc | Negation-only slice | Abstain (explicit none option) | Choice Brier / ECE | NoUL Brier / ECE | Severity MAE / round-acc | Latency mean / p95 ms | Native allow_none null rate (abstain / normal) |
|---|---|---|---|---|---|---|---|---|---|
| StartLux-4B-Instant | 100.0% | 100.0% | 100.0% | 100.0% | 0.0127 / 0.0458 | 0.0271 / 0.0929 | 0.1065 / 100.0% | 1867.7 / 2382.7 | 100.0% / 0.0% |
| StartLux-4B-AutoThink | 91.7% | 100.0% | 100.0% | 100.0% | 0.1052 / 0.1476 | 0.015 / 0.0649 | 0.0862 / 100.0% | 1956.5 / 2410.4 | 87.5% / 0.0% |
| d1-2B | 91.7% | 100.0% | 100.0% | 100.0% | 0.1072 / 0.1086 | 0.0094 / 0.0573 | 0.2642 / 87.5% | 574.4 / 752.0 | 0.0% / 0.0% |
| d1-Omni-2B | 91.7% | 100.0% | 100.0% | 100.0% | 0.117 / 0.1225 | 0.0089 / 0.0789 | 0.4611 / 62.5% | 574.0 / 751.4 | 0.0% / 0.0% |
## Table 6b — Image-Conditioned Decisions (`images` field on native /v1/systemone, d1 models only; StartLux vision tower unavailable in this run (no StartLux mmproj))

| Model | Visual decision overall | Mean latency ms |
|---|---|---|
| d1-2B | 6/6 (100.0%) | 2035.7 |
| d1-Omni-2B | 6/6 (100.0%) | 2057.0 |
## Table 7 — StartLux AutoThink Ablation (think_mode='auto', gate=0.9, think_budget=128, mix=0.75)

- Thinking share on hard subset: 28.6%, mean thought tokens 36.6, mean thought ms 3771.6
- Never acc on 21-item subset: 95.2%; paired lift (Auto - Never) on the same 21 items: {'mean_diff': 0.0, 'ci95': [0.0, 0.0], 'n': 21, 'significant_5pct': False}
- On triggered items only: first-pass readout acc 83.3% -> after-thought readout acc 83.3% (n=6)