# 端侧小模型（<7B）能力测评：方法、发现与复现

> 一份**只使用魔塔（ModelScope）云 CPU 算力**完成的端侧模型测评实践。覆盖 13 款 <7B 模型、11 类测评套件、19 个 GGUF 权重，从「模型定位」出发建立 **能力维度 → 可观测事例（能干什么）→ 场景具象化工作切片（完成哪一场景哪一部分工作）** 的完整地图，并沉淀为可视化证据与可复现工程。

**一句话结论**：在 8 核云 CPU 上，1.7B 档（LFM3-1.7B，86.2%）与 4B 档（最高 93.1%）统计同档但速度快 2.6–2.7 倍；真正的工程风险不在总分，而在**提示注入、长上下文失效、思考截断、静音幻觉与弃答能力缺失**。

---

## 目录导航（按阅读顺序）

| 章节 | 回答的问题 |
|---|---|
| [01 测评目的与优秀思想](docs/01_测评目的与优秀思想.md) | 为什么测？怎样才算优秀的模型测评？测评的「珠峰」是谁、干了什么？ |
| [02 魔塔 CPU 算力实操指南](docs/02_魔塔CPU算力实操指南.md) | 怎么用魔塔新版编辑器 CPU 环境跑测评？权重如何上云？有哪些坑？ |
| [03 测评对象与定位](docs/03_测评对象与定位.md) | 测了哪 13 款模型？各自定位是什么？为什么排除另外几类文件？ |
| [04 能力维度地图](docs/04_能力维度地图.md) | **核心**：怎么从定位出发，把能力维度落到可观测事例与场景工作切片？ |
| [05 测评结果与透明度](docs/05_测评结果与发现.md) | 各组分数、配对检验、评分器修复与残留伪影 |
| [06 发现按价值排序](docs/06_发现按价值排序.md) | 测评中发现的问题，按对工程落地的价值从高到低排序 |
| [07 图表解读](docs/07_图表解读.md) | **15 张图逐张给出「数据 → 分析 → 结论」** |
| [08 多角度检查结论](docs/08_多角度检查结论.md) | 对照原始指令逐项核查，是否保质保量、有无偷工减料 |
| [英文全本 REPORT.md](REPORT.md) | 完整技术报告（含逐题证据与原始输出摘录） |

---

## 核心图表速览（每张图均自带分析结论，详见 [docs/07](docs/07_图表解读.md)）

**文本能力与不确定性**
![图1 文本总体得分与置信区间](results/charts/01_text_overall_ci.png)
![图2 文本 9 维能力热力图](results/charts/02_text_dim_heatmap.png)

**帕累托与效率瓶颈**
![图3 能力-速度-体积-内存帕累托](results/charts/03_text_pareto.png)
![图4 Prefill 效率曲线](results/charts/04_efficiency_curves.png)
![图5 长上下文失效](results/charts/05_longctx_decay.png)
![图6 思考模式消融](results/charts/06_thinking_ablation.png)

**多模态与音频**
![图7 视觉 7 维热力图](results/charts/07_vision_heatmap.png)
![图8 模态税与 token 膨胀](results/charts/08_modality_tax.png)
![图9 音频鲁棒性](results/charts/09_audio_robustness.png)
![图10 音频顺序敏感性 A/B](results/charts/10_audio_order_sensitivity.png)

**决策与发现排序**
![图11 决策任务切片](results/charts/11_decision_slices.png)
![图12 决策准确率-延迟帕累托](results/charts/12_decision_pareto.png)
![图13 AutoThink 成本收益](results/charts/13_autothink_ablation.png)
![图14 发现按价值排序](results/charts/14_findings_value_map.png)
![图15 覆盖矩阵](results/charts/15_coverage_matrix.png)

---

## 快速开始（后来者复现与接续）

1. **读方法**：[01](docs/01_测评目的与优秀思想.md) → [04](docs/04_能力维度地图.md) → [05](docs/05_测评结果与发现.md)。
2. **一键复现**：把 `notebook/edge_model_eval_modelscope.ipynb` 导入 `modelscope.cn/code/workspace`，连接免费 CPU 运行时（8 vCPU / 32 GB），按单元执行（会自动从私有仓库下载 bundle 与权重并校验指纹）。详细命令见 [02](docs/02_魔塔CPU算力实操指南.md)。
3. **复算图表**：`python tools/make_charts.py`（需 matplotlib + numpy）从 `results/summary.json` 重新生成 15 张图；`tools/analyze_results.py` 从 `results/cloud_runs/runs/` 重新生成 `summary.json` 与 `tables.md`。
4. **接续研究**：按 [06](docs/06_发现按价值排序.md) 的路线扩展样本量、补 EvalScope 交叉校验、对齐量化档、扩展音频协议矩阵与 StartLux 视觉塔。

## 仓库结构

```
README.md, REPORT.md, LICENSE, .gitignore
docs/        01..08 中文方法/结果/图表解读/审计报告
notebook/    edge_model_eval_modelscope.ipynb  (魔塔一键复现 notebook)
tools/       graders.py, run_eval.py, analyze_results.py, make_charts.py,
             server_runner.py, build_datasets.py, make_notebook.py, ...
configs/     model_manifest.json, dataset_*.json, model_file_fingerprints.json
assets/      mm/ 合成图片、audio/ 合成音频
results/     summary.json, tables.md, environment_manifest.json,
             charts/ (15 张带结论的图 + 4 张原始帕累托图),
             cloud_runs/ (逐题 JSONL、逐模型摘要、campaign 日志)
modelscope_bundle.zip   不含权重与密钥的评测框架包
```

## 安全与署名

- 本仓库**不含任何权重、令牌、Cookie 或浏览器配置**；`.gitignore` 已排除 `.ms_token`、`.agent_key`、`.ms_cookies.json`、`browser_profile_ms/`、`.venv-ms/`。临时上传 token 与 GitHub 令牌请在使用后及时撤销。
- 所有推理均在 ModelScope 云 CPU 完成，未使用本机 CPU。
