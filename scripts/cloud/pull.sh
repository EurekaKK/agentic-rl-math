#!/usr/bin/env bash
# 本地：把云上的结果拉回来（不含合并后的 HF 权重）。
#
#   bash scripts/cloud/pull.sh zhixing-2x4090
set -euo pipefail

ALIAS=${1:-zhixing-2x4090}
REPO_LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "${REPO_LOCAL}/results/logs"

rsync -av -e ssh \
  --exclude 'hf/' --exclude 'hf_tool/' \
  "${ALIAS}:/root/results/" "${REPO_LOCAL}/results/"
rsync -av -e ssh --include='*/' --include='*.log' --exclude='*' \
  "${ALIAS}:/root/logs/" "${REPO_LOCAL}/results/logs/"
echo "已拉到 ${REPO_LOCAL}/results（checkpoint 与 HF 权重留在云上）"
