#!/usr/bin/env bash
# 上机前的网络体检：3 分钟出结论，别在开机后才浪费几小时。
#
#   bash scripts/cloud/netcheck.sh
#   bash scripts/cloud/netcheck.sh --try-turbo     # AutoDL：先 source /etc/network_turbo 再测
#
# 背景：2026-11 在智星云上因为下载 torch/vllm/verl 卡了几个小时，环境都没装好。
# 那次的经验是——**网络问题要在开机前用可量化的方式确认**，而不是"试试看"。
#
# 判据（达不到就别开 GPU，先解决镜像/上传）：
#   PyPI 镜像      ≥ 5 MB/s    （torch+vllm 约 5–7 GB，低于这个就要等 20 分钟以上）
#   ModelScope     ≥ 5 MB/s    （Qwen3-1.7B 权重 3.4 GB）
#   GitHub(codeload) 可达      （verl 0.9.1 从 codeload 拉；国内经常需要加速）
set -uo pipefail

# 目标 CUDA 版本决定要装哪个 torch wheel。AutoDL 现在多为 CUDA 13.0/13.2 镜像，
# 对应 torch 2.11.0+cu130（这套组合我们在 Colab 上全流程验证过：训练+评测都跑通）。
TORCH_CUDA=${TORCH_CUDA:-cu130}
TORCH_VER=${TORCH_VER:-2.11.0}
PY_VER=${PY_VER:-312}

TRY_TURBO=0
[ "${1:-}" = "--try-turbo" ] && TRY_TURBO=1

red() { printf '\033[31m%s\033[0m\n' "$*"; }
grn() { printf '\033[32m%s\033[0m\n' "$*"; }
ylw() { printf '\033[33m%s\033[0m\n' "$*"; }

speed() { # $1=url $2=字节数（用 Range 只下这么多）
  local url=$1 bytes=${2:-20000000}
  curl -sL -o /dev/null -w '%{speed_download} %{http_code}' \
    --max-time 45 -r "0-$((bytes - 1))" "$url" 2>/dev/null || echo "0 000"
}

report() { # $1=名字 $2=输出 "speed http" $3=阈值(MB/s)
  local name=$1 out=$2 need=$3
  local spd http; spd=$(echo "$out" | awk '{print $1}'); http=$(echo "$out" | awk '{print $2}')
  local mb; mb=$(awk -v s="${spd:-0}" 'BEGIN{printf "%.1f", s/1048576}')
  if [ "${http:-000}" = "200" ] || [ "${http:-000}" = "206" ]; then
    if awk -v m="${mb}" -v n="${need}" 'BEGIN{exit !(m>=n)}'; then
      grn "  ✔ ${name}: ${mb} MB/s"
    else
      red "  ✖ ${name}: ${mb} MB/s（要求 ≥${need}）"
    fi
  else
    red "  ✖ ${name}: HTTP ${http:-000}（连不上）"
  fi
}

echo "== 环境 =="
echo "  主机: $(hostname)  内核: $(uname -r)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || ylw "  没有 GPU（无卡模式下正常）"
echo "  内存: $(free -g | awk '/^Mem:/{print $2}') GiB  | 磁盘 /root: $(df -h /root 2>/dev/null | tail -1 | awk '{print $4}') 可用"

if [ "${TRY_TURBO}" = "1" ] && [ -f /etc/network_turbo ]; then
  echo "== 启用 AutoDL 学术加速 =="
  # shellcheck disable=SC1091
  source /etc/network_turbo && echo "  已 source /etc/network_turbo"
fi

echo "== 下载速度（各取前 20 MB 测）=="
report "阿里云 PyPI 镜像" "$(speed 'https://mirrors.aliyun.com/pypi/web/simple/torch/')" 5
report "阿里云 torch ${TORCH_VER}+${TORCH_CUDA}" "$(speed "https://mirrors.aliyun.com/pytorch-wheels/${TORCH_CUDA}/torch-${TORCH_VER}%2B${TORCH_CUDA}-cp${PY_VER}-cp${PY_VER}-manylinux_2_28_x86_64.whl")" 5
report "ModelScope（Qwen3 权重源）" "$(speed 'https://modelscope.cn/api/v1/models/Qwen/Qwen3-1.7B/repo?Revision=master&FilePath=config.json')" 5
report "HF 镜像 hf-mirror" "$(speed 'https://hf-mirror.com/Qwen/Qwen3-1.7B/resolve/main/config.json')" 1

echo "== 可达性（要的是"能连上"，不是速度）=="
for url in https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1 \
           https://github.com https://huggingface.co; do
  code=$(curl -sL -o /dev/null -w '%{http_code}' --max-time 20 -r 0-1000 "$url" 2>/dev/null || echo 000)
  case "$code" in
    200|206) grn "  ✔ ${url%%/tar.gz*}（HTTP ${code}）" ;;
    *)       red "  ✖ ${url}（HTTP ${code}）" ;;
  esac
done

cat <<'TIP'

== 结论怎么用 ==
- 全部 ✔        → 直接跑 scripts/cloud/setup.sh，预计 8–12 分钟装完
- PyPI ✖        → 换清华源：INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
- GitHub ✖      → 本地把 verl tarball 传上去（3 MB）：
                   curl -sL -o verl.tgz https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1
                   scp verl.tgz <实例>:/root/
                 然后 VERL_TGZ=/root/verl.tgz bash scripts/cloud/setup.sh
- ModelScope ✖  → 本地传 Qwen3-1.7B（3.4 GB，上行 1.5 MB/s 约 38 分钟）或改用 hf-mirror
- 都 ✖          → 这台机器别租，换平台
TIP
