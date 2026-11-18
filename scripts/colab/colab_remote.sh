#!/usr/bin/env bash
# 本地 Mac 远程接管与盯盘 Colab VM 的控制脚本（基于 bore.pub 原生 TCP/SSH 隧道，无时长限制）。
#
# 用法：
#   bash scripts/colab/colab_remote.sh snippet              # 生成粘到 Colab 运行的开启 SSH 代码（自动注入本机公钥）
#   bash scripts/colab/colab_remote.sh bind <host:port>     # 绑定 Colab 打出的 bore.pub:XXXX 地址并测试连通性
#   bash scripts/colab/colab_remote.sh push                 # 直接从本地 Mac rsync 代码+数据集到 Colab（免手动传 Drive）
#   bash scripts/colab/colab_remote.sh status               # 查看 Colab GPU/RAM、训练进程存活、最新 step 与 checkpoint
#   bash scripts/colab/colab_remote.sh exec "<cmd>"         # 在 Colab 上远程执行任意命令
#   bash scripts/colab/colab_remote.sh pull                 # 把 Colab 上的日志、轨迹 dump 和评测结果 rsync 拉回本地 results/colab/
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STATE_DIR="${REPO_ROOT}/results/colab"
HOST_FILE="${STATE_DIR}/.ssh_host"

mkdir -p "${STATE_DIR}"

get_pubkey() {
  for k in ~/.ssh/id_ed25519.pub ~/.ssh/id_rsa.pub; do
    if [ -f "${k}" ]; then
      cat "${k}"
      return 0
    fi
  done
  echo "!! 未找到 ~/.ssh/id_ed25519.pub 或 id_rsa.pub，请先 ssh-keygen -t ed25519" >&2
  return 1
}

read_endpoint() {
  if [ -f "${HOST_FILE}" ]; then
    cat "${HOST_FILE}"
  else
    echo "bore.pub:43821"
  fi
}

SSH_OPTS=(
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=4
  -o ConnectTimeout=8
  -o LogLevel=ERROR
)

resolve_live_endpoint() {
  local cur
  cur=$(read_endpoint)
  for ep in "${cur}" "bore.pub:43821" "bore.pub:43822" "bore.pub:43823"; do
    local h="${ep%:*}" p="${ep##*:}"
    if ssh "${SSH_OPTS[@]}" -p "${p}" "root@${h}" "true" 2>/dev/null; then
      echo "${ep}" > "${HOST_FILE}"
      echo "${ep}"
      return 0
    fi
  done
  echo "${cur}"
}

run_ssh() {
  local ep host port
  ep=$(resolve_live_endpoint)
  host="${ep%:*}"
  port="${ep##*:}"
  ssh "${SSH_OPTS[@]}" -p "${port}" "root@${host}" "$@"
}

cmd=${1:-help}
shift || true

case "${cmd}" in
  snippet)
    PUBKEY=$(get_pubkey)
    cat <<EOF
# === 复制下方代码到 Colab Cell 运行（看到 COLAB_SSH=bore.pub:XXXX 后保持该 Cell 运行即可，不要点停止） ===
import os, re, socket, subprocess, sys, time
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')

for d in ['/content/drive/MyDrive/agentic_rl/checkpoints', '/content/drive/MyDrive/agentic_rl/logs',
          '/content/drive/MyDrive/agentic_rl/results', '/content/drive/MyDrive/agentic_rl/hf',
          '/content/logs', '/root/.ssh', '/run/sshd']:
    os.makedirs(d, exist_ok=True)

auth = '/root/.ssh/authorized_keys'
pub = "${PUBKEY}"
existing = open(auth).read() if os.path.exists(auth) else ''
if pub not in existing:
    open(auth, 'a').write(pub + '\n')
os.chmod('/root/.ssh', 0o700)
os.chmod(auth, 0o600)

subprocess.run('command -v sshd >/dev/null || (apt-get update -qq && apt-get install -y -qq openssh-server)', shell=True, check=True)
subprocess.run('ssh-keygen -A >/dev/null 2>&1 || true', shell=True)
subprocess.run(['killall', '-q', 'sshd', 'bore'], check=False)
subprocess.run('/usr/sbin/sshd -p 2222 -o StrictModes=no -o PermitRootLogin=prohibit-password -o PubkeyAuthentication=yes -o AuthorizedKeysFile=/root/.ssh/authorized_keys', shell=True, check=True)

banner = socket.create_connection(('127.0.0.1', 2222), timeout=5).recv(64).decode(errors='ignore').strip()
print('Local sshd ok:', banner, flush=True)

subprocess.run('test -x /usr/local/bin/bore || (curl -sL --retry 3 https://github.com/ekzhang/bore/releases/download/v0.6.0/bore-v0.6.0-x86_64-unknown-linux-musl.tar.gz | tar -xz -C /usr/local/bin && chmod +x /usr/local/bin/bore)', shell=True, check=True)
log_path = '/content/logs/bore.log'
PORTS = [43821, 43822, 43823, 0]
def start_bore():
    subprocess.run(['killall', '-q', 'bore'], check=False)
    time.sleep(1.0)
    for target_port in PORTS:
        try:
            log_f = open(log_path, 'w')
            p = subprocess.Popen(['/usr/local/bin/bore', 'local', '2222', '--to', 'bore.pub', '--port', str(target_port)],
                                 stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(16):
                txt = open(log_path).read()
                m = re.search(r'bore\.pub:(\d+)', txt)
                if m:
                    addr, port = m.group(0), int(m.group(1))
                    pub_banner = socket.create_connection(('bore.pub', port), timeout=5).recv(64).decode(errors='ignore').strip()
                    print(f'[{time.strftime("%H:%M:%S")}] COLAB_SSH={addr} ({pub_banner})', flush=True)
                    return p, addr, port
                if p.poll() is not None:
                    break
                time.sleep(0.5)
        except Exception:
            pass
    return None, None, None

proc, addr, port = start_bore()
print('=== 永不退出保活模式已启动（即使 bore.pub 短暂抖动也不会抛异常中断 Cell） ===', flush=True)
step = 0
while True:
    time.sleep(30)
    step += 1
    try:
        if port is None:
            raise RuntimeError('no port')
        s = socket.create_connection(('bore.pub', port), timeout=5)
        b = s.recv(32)
        s.close()
        if not b.startswith(b'SSH-'):
            raise RuntimeError('empty banner')
    except Exception:
        proc, addr, port = start_bore()
    if step % 2 == 0:
        out = subprocess.getoutput("grep -a -E 'step:[0-9]+|存活|global_step' /content/logs/formal_grpo_tool.log /content/logs/train_grpo_tool.log 2>/dev/null | tail -n 1 | cut -c1-120")
        print(f'[{time.strftime("%H:%M:%S")}] keepalive ({addr}) | {out}', flush=True)
EOF
    ;;

  bind)
    RAW=${1:-}
    [ -n "${RAW}" ] || { echo "用法: $0 bind <bore.pub:PORT>" >&2; exit 1; }
    CLEAN=$(echo "${RAW}" | grep -oE '[a-zA-Z0-9.-]+:[0-9]+' | tail -1)
    [ -n "${CLEAN}" ] || { echo "!! 无法从 ${RAW} 解析出 host:port" >&2; exit 1; }
    echo "${CLEAN}" > "${HOST_FILE}"
    echo "已绑定 Colab SSH 隧道: ${CLEAN}"
    echo "== 测试 SSH 连通性 =="
    run_ssh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && free -g | head -2 && uptime"
    ;;

  push)
    ep=$(resolve_live_endpoint)
    host="${ep%:*}"
    port="${ep##*:}"
    echo "== 打包最新代码与数据 =="
    bash "${REPO_ROOT}/scripts/colab/make_bundle.sh"
    if run_ssh "test -d /content/agentic_rl/data/processed" 2>/dev/null; then
      echo "== 增量同步代码改动 (src/ scripts/ configs/ notebooks/) 到 Colab (${ep}) =="
      rsync -az --timeout=60 \
        -e "ssh ${SSH_OPTS[*]} -p ${port}" \
        "${REPO_ROOT}/src" "${REPO_ROOT}/scripts" "${REPO_ROOT}/configs" "${REPO_ROOT}/notebooks" \
        "root@${host}:/content/agentic_rl/"
    else
      echo "== 通过 SSH 隧道 (${ep}) 首次全量上传并解包到 Colab:/content/agentic_rl =="
      rsync -az --timeout=180 \
        -e "ssh ${SSH_OPTS[*]} -p ${port}" \
        "${STATE_DIR}/agentic_rl.tgz" "root@${host}:/content/agentic_rl.tgz"
      run_ssh "tar -xzf /content/agentic_rl.tgz -C /content && cp -f /content/agentic_rl.tgz /content/drive/MyDrive/agentic_rl/agentic_rl.tgz 2>/dev/null || true"
    fi
    echo "== 同步完成 =="
    ;;

  status)
    run_ssh '
      echo "=== [1] 时间与机器负载 ==="
      date "+%F %T" && uptime
      echo "=== [2] GPU 与内存 ==="
      nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null || true
      free -h | head -2
      echo "=== [3] 训练/评测进程状态 ==="
      for pf in /content/logs/train_*.pid; do
        [ -f "$pf" ] || continue
        pid=$(cat "$pf")
        if kill -0 "$pid" 2>/dev/null; then
          echo "RUNNING: $pf (PID=$pid)"
        else
          echo "STOPPED: $pf (PID=$pid, rc=$(cat "${pf%.pid}.rc" 2>/dev/null || echo unknown))"
        fi
      done
      ps -ef | grep -E "main_ppo|eval_react|eval_zeroshot|setup_colab" | grep -v grep | head -5 || echo "(无相关活动进程)"
      echo "=== [4] 最新训练日志进度 ==="
      for lf in /content/logs/train_*.log /content/logs/setup_colab.log; do
        [ -f "$lf" ] || continue
        echo "--- $lf (tail -8) ---"
        (grep -E "step:[0-9]+|global_step|\[mask-debug\]|Error|Exception|==" "$lf" 2>/dev/null || true) | tail -8
      done
      echo "=== [5] 已落盘 Checkpoint ==="
      ls -d /content/checkpoints/*/* 2>/dev/null || echo "(尚无本地 checkpoint)"
      ls -d /content/drive/MyDrive/agentic_rl/hf/* 2>/dev/null || true
    '
    ;;

  exec)
    [ $# -gt 0 ] || { echo "用法: $0 exec \"<命令>\"" >&2; exit 1; }
    run_ssh "$@"
    ;;

  pull)
    ep=$(resolve_live_endpoint)
    host="${ep%:*}"
    port="${ep##*:}"
    mkdir -p "${STATE_DIR}/logs" "${STATE_DIR}/results"
    echo "== 从 Colab (${ep}) 拉回 logs 与 results 到 ${STATE_DIR}/ =="
    rsync -az --timeout=180 \
      -e "ssh ${SSH_OPTS[*]} -p ${port}" \
      "root@${host}:/content/logs/" "${STATE_DIR}/logs/" || true
    rsync -az --timeout=180 \
      -e "ssh ${SSH_OPTS[*]} -p ${port}" \
      "root@${host}:/content/results/" "${STATE_DIR}/results/" --exclude="hf_*" || true
    ls -la "${STATE_DIR}/logs" "${STATE_DIR}/results"
    ;;

  *)
    echo "用法: $0 {snippet|bind <host:port>|push|status|exec <cmd>|pull}"
    exit 1
    ;;
esac
