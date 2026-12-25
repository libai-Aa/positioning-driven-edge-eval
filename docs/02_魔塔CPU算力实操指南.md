# 二、怎么使用魔塔（ModelScope）提供的 CPU 算力进行测评

> 本次测评**全部推理均在魔塔云 CPU 实例完成**，本地 PC 只用于文件整理、哈希校验、打包、通过 Hub SDK 上传权重与浏览器控制；**未使用本机 CPU 做任何模型推理**。这份指南把踩过的坑与可复现路径一次写清。

## 2.1 魔塔新版编辑器 CPU 环境要点

入口：`https://modelscope.cn/docs/notebook/new-editor` → 我的 notebook → 查看 notebook → **体验新版** → `https://modelscope.cn/code/workspace` → **连接运行时**。

| 项目 | 实测参数 / 规则 |
|---|---|
| 免费 CPU 实例 | 8 vCPU / 32 GB 内存；单次会话最长 10 h，空闲 >1 h 自动停止 |
| 持久化目录 | `/mnt/workspace` 持久化；临时工作区不保存；WorkSpace 只存 `.ipynb` |
| 导出 | File → Export Notebook As…；分享作品前务必清除密钥 |
| 存储 | 免费存储无 SLA，重要结果及时下载留存 |
| 依赖安装 | `pip install --user …`，不要升级系统 pip |
| 外网 | 公网受限，但 ModelScope Hub 可达 |

实测云端环境（详见 `results/environment_manifest.json`）：Intel Xeon Platinum 8369B @2.70 GHz、8 在线 vCPU（cgroup `cpu.cfs_quota_us=800000 / cpu.cfs_period_us=100000` = 8.0 核）、内存限额 28 GiB、Ubuntu 22.04.5 LTS 用户态（内核 5.10.134-17.3.al8）、Python 3.11.11、`/mnt/workspace` 挂载于阿里云 NAS。

## 2.2 权重与运行环境如何上云（两种文件）

1. **建私有模型仓库**：在 ModelScope 新建仓库，**在上传前先把可见性设为 Private**（`zhijinghw2026/edge-eval-ggufs`）。用临时写 token（如 `edge-eval-upload-temp`）通过 `tools/ms_upload.py`（`HubApi.upload_file`）上传：
   - `code/modelscope_bundle.zip`：评测框架包（工具 / 数据集 / 合成图片与音频 / StartLux 配置与纯 Python 包，不含任何权重与密钥）；
   - `code/llama-b12188-bin-ubuntu-x64.tar.gz`：Linux x86_64 CPU 版 llama.cpp b12188；
   - `llm-collective/models/{text,vision,audio,decision}/*` 与 `extra_models/minicpm-v46/*`：19 个 GGUF / mmproj 权重文件。
2. **云端下载**：`MODELSCOPE_API_TOKEN=<只读token> modelscope download --model zhijinghw2026/edge-eval-ggufs --local_dir /mnt/workspace`（非交互 CLI 必须带该环境变量）。
3. **指纹核验**：`tools/verify_fingerprints.py` 按 `configs/model_file_fingerprints.json` 校验 13 个主 GGUF（13/13 命中）；6 个 mmproj 无指纹条目，仅校验存在性。

> 安全提示：临时写 token 用后即撤销；不要把 `.ms_token` / `.agent_key` / `.ms_cookies.json` / `browser_profile_ms/` 提交到任何仓库。

## 2.3 一键复现（notebook）

导入 `notebook/edge_model_eval_modelscope.ipynb`（11 个代码单元，已通过语法检查、不含密钥），连接 CPU 运行时后按顺序执行：

1. 环境核查（CPU 核数、内存、cgroup、Python 版本）；
2. 若缺失，自动从私有仓库下载 bundle / 二进制 / 权重；
3. 解压 bundle 与 llama.cpp 二进制，设置 `cloud_env.sh` 中的环境变量；
4. 指纹核验 + 冒烟测试；
5. 逐模型 campaign（每模型每套件逐题落盘 JSONL，支持中断续跑）；
6. `tools/analyze_results.py` 汇总 `summary.json` / `tables.md` / `charts/`；
7. 导出结果 zip 并下载到本地，手动停止 CPU 实例。

## 2.4 CPU-only 推理参数（实测稳定配置）

```
llama-server -m <GGUF> -t 8 -tb 8 -c <ctx> -ngl 0 -np 1 --jinja --metrics \
             --no-webui --temp 0 --device none
```
并设 `CUDA_VISIBLE_DEVICES=""`、`LD_LIBRARY_PATH=<binary dir>`；`--reasoning off` 作为非思考基线；多模态加 `--mmproj`。StartLux 通过官方 `startlux_decide` 与 llama.cpp 原生 `/v1/systemone` 读取决策头（0 生成 token，非思考模式）。

## 2.5 本机 ↔ 云端控制面（本次实际采用的工程方案）

由于浏览器端逐条操作 13 模型 × 11 套件效率极低，我们在云端实例内启动了一个仅监听本机代理的轻量 HTTP agent（`cloud_agent/remote_agent.py`，stdlib `ThreadingHTTPServer`，路由 `/ping /health /run /start /job/<id> /stop_job /read /download /write`），通过 Edge 调试端口 + 已登录的魔塔会话 cookie 走 `dsw-gateway` 代理调用。这样**所有计算仍在云端 CPU 执行**，本地只发命令与取回结果。后来者若直接在 notebook 中运行第 5 步，无需这套控制面——它只是本次自动化执行的脚手架，已连同诊断脚本一并保留在 `tools/` 与 `cloud_agent/` 供参考。

在 Git Bash 下向云端传 `/mnt/...` 路径时需加 `MSYS_NO_PATHCONV=1`，否则路径会被改写为 `C:/.../PortableGit/mnt/...`。
