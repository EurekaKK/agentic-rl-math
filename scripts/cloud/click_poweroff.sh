#!/usr/bin/env bash
# 通过 Orca 内置浏览器点 AutoDL 控制台的「关机」按钮（不用 SSH 关机）。
#
#   bash scripts/cloud/click_poweroff.sh --dry-run    # 只找按钮，不点
#   bash scripts/cloud/click_poweroff.sh             # 真点 + 校验变成「已关机」
#
# 优先用浏览器（控制台按钮走平台自己的流程）；**浏览器失败时回退到 SSH `shutdown`**。
# 用户要求：浏览器点不动就用 SSH 关，反正要停机。
# 步骤：找到 AutoDL 标签页 → 打开实例列表 → snapshot 拿到「关机」按钮的 ref → 点击 →
#       处理二次确认 → 等页面出现「已关机」。
set -uo pipefail
ORCA=${ORCA_CLI_COMMAND:-orca}
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
SSH_HOST=${SSH_HOST:-root@connect.westb.seetacloud.com}
SSH_PORT=${SSH_PORT:-38754}
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
LOG="/tmp/click_poweroff.log"
ssh_poweroff() {
  say "回退：SSH shutdown"
  ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" \
      -o IdentitiesOnly=yes -o ConnectTimeout=15 -p "${SSH_PORT}" "${SSH_HOST}" \
      "sync; nohup shutdown -h now >/dev/null 2>&1 || poweroff" >/dev/null 2>&1 || true
  sleep 20
  if ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "${SSH_KEY}" \
        -o IdentitiesOnly=yes -o ConnectTimeout=10 -p "${SSH_PORT}" "${SSH_HOST}" "echo alive" 2>/dev/null | grep -q alive; then
    say "SSH 后仍可达 —— 关机可能没生效"
    return 1
  fi
  say "SSH 已不可达 → 机器已停机"
  return 0
}
say() { printf '== [%s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "${LOG}"; }

# 1) 找 AutoDL 标签页
PAGE=$($ORCA tab list --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); r=d.get('result',d)
for t in (r.get('tabs') or []):
    if 'autodl.com' in str(t.get('url','')):
        print(t.get('browserPageId') or t.get('pageId') or t.get('id') or '')
        break
")
if [ -z "${PAGE}" ]; then
  say "没有找到 AutoDL 标签页，先创建一个"
  PAGE=$($ORCA tab create --url https://www.autodl.com/console/instance/list --json 2>/dev/null \
    | python3 -c "import json,sys;d=json.load(sys.stdin);r=d.get('result',d);print(r.get('browserPageId') or r.get('pageId') or r.get('id') or '')")
fi
[ -n "${PAGE}" ] || { say "!! 打不开 AutoDL 标签页"; ssh_poweroff && exit 0; exit 1; }
say "标签页 ${PAGE}"

# 2) 打开实例列表
$ORCA goto --page "${PAGE}" --url https://www.autodl.com/console/instance/list --json >/dev/null 2>&1
sleep 6

# 3) 找「关机」按钮的 ref（snapshot 里形如：- button "关机" [ref=e86]）
SNAP=$($ORCA snapshot --page "${PAGE}" --interactive 2>/dev/null)
REF=$(echo "${SNAP}" | grep -oE 'button "关机" \[ref=(e[0-9]+)\]' | head -1 | grep -oE 'e[0-9]+')
if [ -z "${REF}" ]; then
  if echo "${SNAP}" | grep -q '"已关机"'; then say "实例已经是关机状态"; exit 0; fi
  say "!! 没找到「关机」按钮（页面可能没加载完或实例状态异常）"
  echo "${SNAP}" | grep -E "button" | head -8 | tee -a "${LOG}"
  ssh_poweroff && exit 0; exit 2
fi
say "找到关机按钮 ${REF}"
if [ "${DRY}" = "1" ]; then say "dry-run：不点击"; exit 0; fi

# 4) 点击 + 处理可能的二次确认
if ! $ORCA click --page "${PAGE}" --element "@${REF}" --json >/dev/null 2>&1; then
  say "!! 点击失败"
  ssh_poweroff && exit 0
  exit 3
fi
sleep 4
CONFIRM=$($ORCA snapshot --page "${PAGE}" --interactive 2>/dev/null | grep -oE 'button "(确认|确定|关机)" \[ref=(e[0-9]+)\]' | tail -1 | grep -oE 'e[0-9]+')
if [ -n "${CONFIRM}" ]; then
  say "二次确认 ${CONFIRM}"
  $ORCA click --page "${PAGE}" --element "@${CONFIRM}" --json >/dev/null 2>&1 || true
fi

# 5) 等页面出现「已关机」
for _ in $(seq 1 30); do
  sleep 10
  if $ORCA snapshot --page "${PAGE}" --interactive 2>/dev/null | grep -q '已关机'; then
    say "已关机（控制台确认）"; exit 0
  fi
done
say "!! 点了关机但 5 分钟内没看到「已关机」"
ssh_poweroff && exit 0
say "浏览器与 SSH 都没能关机，请人工处理"
exit 4
