#!/usr/bin/env bash
# 本地打包，供 Colab 会话解包（Day 31）。
#
#   bash scripts/colab/make_bundle.sh
#   → results/colab/agentic_rl.tgz      （把这个文件传到 Google Drive）
#
# 打包内容：仓库代码 + data/processed（4 个 parquet）+ data/datasets（评测集）。
# 让 Colab 侧**不用再下载任何数据集**：hf-mirror 断流是我们在国内遇到的头号坑，
# Colab 虽然在美国，但少一步网络依赖就少一种失败方式。
# 模型（3.4GB）不打进来，Colab 直接从 HuggingFace 拉，比传 Drive 快。
set -euo pipefail

REPO_LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
OUT_DIR="${REPO_LOCAL}/results/colab"
TGZ="${OUT_DIR}/agentic_rl.tgz"
STAGE=$(mktemp -d)

mkdir -p "${OUT_DIR}" "${STAGE}/agentic_rl/data/processed" "${STAGE}/agentic_rl/data/datasets"

cd "${REPO_LOCAL}"
# 顶层条目挨个拷（不要用 --exclude=data：bsdtar 会连 src/agentic_rl/data 一起排掉）
for item in $(ls -A); do
  case "${item}" in
    .venv|.git|data|checkpoints|results|third_party|learn|reports|__pycache__|.pytest_cache|.DS_Store) continue ;;
  esac
  cp -R "${item}" "${STAGE}/agentic_rl/"
done

for f in gsm8k_train.parquet math_train.parquet gsm8k_train_tool.parquet math_train_tool.parquet gsm8k_test.parquet; do
  [ -f "data/processed/${f}" ] && cp "data/processed/${f}" "${STAGE}/agentic_rl/data/processed/"
done
# 评测集全量打包：原来这里是硬编码白名单，新增题集（如 E1 的 musttool.jsonl）会被静默漏掉。
for f in data/datasets/*; do
  [ -f "$f" ] && cp "$f" "${STAGE}/agentic_rl/data/datasets/"
done

# Colab 侧默认没有 venv，直接把包装进系统 python；这里给个占位说明
cp "${REPO_LOCAL}/scripts/colab/README.md" "${STAGE}/agentic_rl/COLAB_START_HERE.md" 2>/dev/null || true

# 别把 __pycache__ 打进去：占体积（31M → 2M），而且可能是别的 Python 版本编的
find "${STAGE}" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "${STAGE}" -name '*.pyc' -delete 2>/dev/null || true

tar -czf "${TGZ}" -C "${STAGE}" agentic_rl
rm -rf "${STAGE}"

echo "包大小: $(du -h "${TGZ}" | cut -f1)  →  ${TGZ}"
echo "包含：repo + data/processed（CoT parquet，工具版在 Colab 侧离线生成）+ data/datasets（如果有）"
echo "下一步：把 ${TGZ} 上传到 Google Drive 的 agentic_rl/ 目录，然后在 Colab 里跑"
echo "  bash /content/agentic_rl/scripts/colab/setup_colab.sh"
