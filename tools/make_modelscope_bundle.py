#!/usr/bin/env python3
"""Assemble a self-contained, weight-free bundle for ModelScope CPU workspace upload.

The bundle contains only our harness code, freshly authored datasets, synthetic images,
audio test clips (from local SenseVoice test_wavs), and StartLux config/tokenizer folders
+ pure-Python package (no model weights, no user private configs or logs).
"""
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "modelscope_bundle"


def copy_file(src: Path, dst_rel: str):
    dst = OUT / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # Tools
    for name in ["server_runner.py", "graders.py", "run_eval.py", "analyze_results.py", "build_datasets.py", "run_campaign_cloud.py"]:
        copy_file(ROOT / "tools" / name, f"tools/{name}")

    # Configs / datasets
    for name in ["model_manifest.json", "dataset_text.json", "dataset_think.json", "dataset_longctx.json",
                 "dataset_vision.json", "dataset_audio.json", "dataset_decision.json"]:
        copy_file(ROOT / "configs" / name, f"configs/{name}")

    # Model hashes manifest (byte size + 12 MiB fingerprint for verifying uploaded GGUFs)
    inv_p = ROOT / "results" / "gguf_inventory.json"
    if inv_p.exists():
        inv = json.loads(inv_p.read_text(encoding="utf-8"))
        hashes = {r["path"]: {"size_bytes": r["size_bytes"], "fingerprint_sha256_12m": r["fingerprint_sha256_12m"]} for r in inv}
        (OUT / "configs" / "model_file_fingerprints.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")

    # Assets
    for p in (ROOT / "assets" / "mm").glob("*"):
        if p.is_file():
            copy_file(p, f"assets/mm/{p.name}")
    for p in (ROOT / "assets" / "audio").glob("*.wav"):
        copy_file(p, f"assets/audio/{p.name}")

    # StartLux config folders (tokenizers + decision_config.json + templates; NO weights)
    coll = Path(r"D:\llm-collective")
    for cfg_name in ["startlux-bf16", "startlux-autothink-bf16"]:
        for p in (coll / "configs" / cfg_name).glob("*"):
            if p.is_file():
                copy_file(p, f"startlux_configs/{cfg_name}/{p.name}")

    # StartLux pure-python package source
    pkg_src = coll / "StartLux-Decision" / "startlux_decide"
    for p in pkg_src.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            copy_file(p, f"startlux_pkg/{p.relative_to(pkg_src.parent).as_posix()}")

    # Convenience runner shell wrapper for Linux
    (OUT / "run_campaign_linux.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "export LLAMA_BIN_DIR=${LLAMA_BIN_DIR:-/mnt/workspace/llama-bin/llama-b12188}\n"
        "export MODEL_ROOT=${MODEL_ROOT:-/mnt/workspace/llm-collective}\n"
        "export MODEL_EXTRA_ROOT=${MODEL_EXTRA_ROOT:-/mnt/workspace/extra_models}\n"
        "export STARTLUX_CFG_ROOT=${STARTLUX_CFG_ROOT:-$(pwd)/startlux_configs}\n"
        "export STARTLUX_REPO=${STARTLUX_REPO:-$(pwd)/startlux_pkg}\n"
        "export THREADS=${THREADS:-8}\n"
        "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}\n"
        "export RUNS_DIR=${RUNS_DIR:-/mnt/workspace/eval_results/runs}\n"
        "export ANALYZE_OUT_DIR=${ANALYZE_OUT_DIR:-/mnt/workspace/eval_results}\n"
        "export PYTHONIOENCODING=utf-8\n"
        "# usage: bash run_campaign_linux.sh --model-id <model_id> [--suites ...]   (single model/suite run)\n"
        "#        python3 tools/run_campaign_cloud.py                               (all 13 models, resumable)\n"
        "python3 tools/run_eval.py \"$@\"\n",
        encoding="utf-8",
    )

    zpath = ROOT / "modelscope_bundle.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        for p in OUT.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUT).as_posix())
    size_mb = zpath.stat().st_size / (1024 * 1024)
    print(f"Bundle ready: {zpath} ({size_mb:.2f} MiB), {sum(1 for p in OUT.rglob('*') if p.is_file())} files")


if __name__ == "__main__":
    main()
