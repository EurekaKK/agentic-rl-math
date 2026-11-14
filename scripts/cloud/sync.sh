#!/usr/bin/env bash
# 本地 → 云实例：打 tar、scp、解包（Day 31）。
#
#   bash scripts/cloud/sync.sh zhixing-2x5090
#
# 用 ~/.ssh/config 里的别名，不在命令行里写 host/port。仓库里的 data/、checkpoints/、
# results/、third_party/ 不传（云上有自己的副本；third_party 只是本地阅读用的 verl 源码）。
#
# 坑：不要用 `--exclude=data` 这类 pattern。bsdtar（macOS 自带）会把 pattern 拿去匹配
# **任意一层路径**，`data` 会顺手把 `src/agentic_rl/data/` 整包排掉，云上 import
# `agentic_rl.data` 直接 ModuleNotFoundError（2026-11-14 在 5090 上踩到）。
# 所以这里改成「先列顶层条目，再按名字喂给 tar」。
set -euo pipefail

ALIAS=${1:-zhixing-2x5090}
REPO_LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
REMOTE=${REMOTE:-/root/agentic_rl}
TGZ=/tmp/agentic_rl_repo.tgz

cd "${REPO_LOCAL}"
# 只跳过这几样（顶层），其余整包传；空格文件名不存在，按空白展开足够。
# 不用 mapfile：macOS 自带的 /bin/bash 是 3.2，没有 mapfile。
TOP_LIST=$(ls -A | grep -vxE '\.venv|\.git|data|checkpoints|results|third_party|__pycache__|\.pytest_cache|\.DS_Store' || true)
if [ -z "${TOP_LIST}" ]; then
  echo "没有可传的文件，检查目录" >&2
  exit 1
fi

# shellcheck disable=SC2086
 tar -czf "${TGZ}" --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' ${TOP_LIST}

# 自检：数据模块必须进包，否则云上 import 会挂
tar -tzf "${TGZ}" | grep -q 'src/agentic_rl/data/' || {
  echo "!! 包里缺 src/agentic_rl/data/，检查 exclude 规则" >&2
  exit 1
}

echo "包大小: $(du -h "${TGZ}" | cut -f1)"
ssh "${ALIAS}" "mkdir -p ${REMOTE}"
scp -q "${TGZ}" "${ALIAS}:/root/"
ssh "${ALIAS}" "tar -xzf /root/$(basename "${TGZ}") -C ${REMOTE} && rm -f /root/$(basename "${TGZ}")"
echo "已同步到 ${ALIAS}:${REMOTE}"
