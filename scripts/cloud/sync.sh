#!/usr/bin/env bash
# 本地 → 云实例：打 tar、scp、解包（Day 31）。
#
#   bash scripts/cloud/sync.sh zhixing-2x4090
#
# 用 ~/.ssh/config 里的别名，不在命令行里写 host/port。仓库里的 data/、checkpoints/、
# results/、third_party/ 不传（云上有自己的副本；third_party 只是本地阅读用的 verl 源码）。
set -euo pipefail

ALIAS=${1:-zhixing-2x4090}
REPO_LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
REMOTE=${REMOTE:-/root/agentic_rl}
TGZ=/tmp/agentic_rl_repo.tgz

cd "${REPO_LOCAL}"
tar -czf "${TGZ}" \
  --exclude=.venv --exclude=.git --exclude=data --exclude=checkpoints \
  --exclude=results --exclude=third_party --exclude=__pycache__ \
  --exclude='*.pyc' --exclude=.pytest_cache .

echo "包大小: $(du -h "${TGZ}" | cut -f1)"
ssh "${ALIAS}" "mkdir -p ${REMOTE}"
scp -q "${TGZ}" "${ALIAS}:/root/"
ssh "${ALIAS}" "tar -xzf /root/$(basename "${TGZ}") -C ${REMOTE} && rm -f /root/$(basename "${TGZ}")"
echo "已同步到 ${ALIAS}:${REMOTE}"
