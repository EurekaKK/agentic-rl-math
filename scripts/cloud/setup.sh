#!/usr/bin/env bash
# 云端会话的第一步：检查机器 + 装环境 + 下数据。幂等，可以重复跑。
#
#   bash scripts/cloud/setup.sh
#
# 设计原则：
#   - 什么都先检查再动手：环境在盘上会保留，第二次开机大部分步骤应该秒过；
#   - 失败就退出（set -e），并把进度写进 /root/logs/setup.log，方便冒烟前排查。
set -euo pipefail

ROOT=${ROOT:-/root}
MODEL=${MODEL:-${ROOT}/data/models/Qwen3-1.7B}
DATA=${DATA:-${ROOT}/data/processed}
REPO=${REPO:-${ROOT}/agentic_rl}
VENV=${VENV:-${ROOT}/venv}
LOG=${ROOT}/logs/setup.log
mkdir -p "${ROOT}/logs" "${ROOT}/data/datasets" "${DATA}"
exec > >(tee -a "${LOG}") 2>&1

echo "==================== $(date '+%F %T') setup ===================="

echo "== 机器 =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# cu130 的 wheel 需要驱动支持 CUDA 13（≈580+）。这里先卡一次，别装完 20 分钟才发现跑不起来。
CUDA_VER=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | head -1 | grep -oE "[0-9]+\.[0-9]+" || true)
echo "驱动支持的 CUDA: ${CUDA_VER:-unknown}"
if [ -n "${CUDA_VER}" ] && [ "${CUDA_VER%%.*}" -lt 13 ] && [ "${TORCH_CUDA:-cu130}" = "cu130" ]; then
  echo "!! 驱动只到 CUDA ${CUDA_VER}，装 cu130 的 torch 会跑不起来"
  echo "   换一个驱动 ≥ 580（CUDA 13）的镜像；或确认好兼容版本后用"
  echo "   TORCH_VER=<x.y.z> TORCH_CUDA=cu124 VLLM_VER=<ver> bash scripts/cloud/setup.sh"
  exit 1
fi
free -g | head -2
MEM_GB=$(free -g | awk '/^Mem:/{print $2}')
if [ "${MEM_GB}" -lt 40 ]; then
  echo "!! 只有 ${MEM_GB}GB 内存：GRPO 要同时跑 FSDP actor/ref + vLLM，容易 OOM。"
  echo "   32GB 这类机器先降 batch（64→32）、dataloader_num_workers=0，盯 RSS 再往上加"
fi
df -h / | tail -1
nproc

echo "== 基础工具 =="
for cmd in curl git tmux aria2c ninja; do
  command -v "${cmd}" >/dev/null || {
    apt-get update -qq
    # 不要在这里装 python3.12-venv/-dev：部分镜像的 apt 源里没有这两个包，
    # 一装就整段失败（2026-12-03 在 vGPU-48G 上踩过）。python 交给下面「挑一个能用的」逻辑。
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      curl git tmux aria2 ninja-build build-essential || true
    break
  }
done

echo "== Python 环境 =="
# verl 本体是一个仓库（要用 ``--no-deps -e`` 装，锁住 v0.9.1）。新盘上先下源码。
# 用 codeload 的 tarball 而不是 git clone：GitHub clone 在国内这台机器上只有几十 KB/s，
# 2.6MB 的源码包能卡 10 分钟；tarball 走同一个域名但快得多。版本号读的是
# ``verl/version/version`` 文件，没有 .git 也能装。
if [ ! -d "${ROOT}/verl" ]; then
  echo "下载 verl v0.9.1 源码"
  TMP_VERL=$(mktemp -d)
  # VERL_TGZ：先用本地传上来的包（GitHub 不可达时唯一办法）。
  # 本地取法：curl -sL -o verl.tgz https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1
  if [ -n "${VERL_TGZ:-}" ] && [ -f "${VERL_TGZ}" ]; then
    echo "  用本地包 ${VERL_TGZ}"
    cp "${VERL_TGZ}" "${TMP_VERL}/verl.tgz"
  elif curl -sL --retry 3 -m 300 \
      -o "${TMP_VERL}/verl.tgz" \
      "https://codeload.github.com/volcengine/verl/tar.gz/refs/tags/v0.9.1"; then
    :
  else
    echo "tarball 失败，回退到 git clone"
    git clone --depth 1 --branch v0.9.1 https://github.com/volcengine/verl "${ROOT}/verl"
  fi
  tar -xzf "${TMP_VERL}/verl.tgz" -C "${TMP_VERL}"
  mv "${TMP_VERL}/verl-0.9.1" "${ROOT}/verl"
  rm -rf "${TMP_VERL}"
fi
cat "${ROOT}/verl/verl/version/version" 2>/dev/null || true

# 盘上已经装好的话直接跳过（保留实例/数据盘时，第二次开机应该几秒过）
if "${VENV}/bin/python" -c \
  "import torch, vllm, verl, sympy, pyarrow, ray, datasets; assert torch.cuda.is_available()" \
  >/dev/null 2>&1; then
  echo "已存在可用的 torch/vllm/verl/datasets，跳过安装"
  NEED_INSTALL=0
else
  NEED_INSTALL=1
fi

# verl v0.9.1 锁定 torch==2.11.0 + vllm==0.24.0（cu130）。
# uv sync 会按 uv.lock 去 pypi.org 取元数据，国内网络会卡住；这里用同样的版本号
# 从阿里云装，效果等价：torch 从 pytorch-wheels/cu130 拿，其余走 pypi 镜像。
INDEX=https://mirrors.aliyun.com/pypi/simple/
TORCH_VER=${TORCH_VER:-2.11.0}
TORCH_CUDA=${TORCH_CUDA:-cu130}
VLLM_VER=${VLLM_VER:-0.24.0}
TORCH_INDEX="https://mirrors.aliyun.com/pytorch-wheels/${TORCH_CUDA}/"

# 挑一个可用的 Python（verl 0.9.1 要求 <3.13）。很多租来的镜像里 python 只在 conda 下、
# 或者压根不在 PATH 里（AutoDL/vGPU 常见），所以显式找一圈，别假设 `python3` 存在。
PICK_PY=""
for cand in "${PYTHON:-}" /usr/bin/python3.12 /usr/bin/python3.11 /usr/bin/python3.10 \
            /root/miniconda3/bin/python /opt/conda/bin/python "$(command -v python3 || true)"; do
  [ -n "${cand}" ] && [ -x "${cand}" ] || continue
  ver=$("${cand}" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo "")
  case "${ver}" in 3.10|3.11|3.12) PICK_PY="${cand}"; break;; esac
done
echo "选用的 Python: ${PICK_PY:-无}（$([ -n "${PICK_PY}" ] && "${PICK_PY}" -V 2>&1)）"

if [ "${NEED_INSTALL}" = "1" ]; then
  if [ ! -x "${VENV}/bin/python" ]; then
    if [ -n "${PICK_PY}" ]; then
      "${PICK_PY}" -m venv "${VENV}" || "$(dirname "${PICK_PY}")/python3" -m venv "${VENV}"
    else
      # 系统里没有任何可用的 3.10–3.12：装 uv，让它自己下 3.12
      command -v uv >/dev/null || pip install -q -i "${INDEX:-https://mirrors.aliyun.com/pypi/simple/}" uv
      uv venv --python 3.12 "${VENV}"
    fi
  fi
  if ! command -v uv >/dev/null; then
    "${VENV}/bin/pip" install -q -i "${INDEX}" uv
    export PATH="${VENV}/bin:${PATH}"
  fi
  UV="${VENV}/bin/uv"

  # torch 的 wheel 有 2.5GB，uv 直接下载在国内镜像上实测会在中途 transport error
  # （2026-12-03 vGPU-48G：4.6 MB/s，重试 3 次仍失败）。先 aria2c 多线程+断点续传到本地，
  # 再从文件装；aria2 没有就退回 uv。
  TORCH_WHEEL="${TORCH_WHEEL_NAME:-torch-${TORCH_VER}%2B${TORCH_CUDA}-cp312-cp312-manylinux_2_28_x86_64.whl}"
  TORCH_URL="${TORCH_INDEX}${TORCH_WHEEL}"
  TORCH_FILE="${ROOT}/wheels/$(echo "${TORCH_WHEEL}" | sed 's/%2B/+/')"
  mkdir -p "$(dirname "${TORCH_FILE}")"
  WANT_BYTES=$(curl -sIL --max-time 60 "${TORCH_URL}" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
  HAVE_BYTES=$( [ -f "${TORCH_FILE}" ] && stat -c %s "${TORCH_FILE}" || echo 0 )
  if [ "${HAVE_BYTES}" != "${WANT_BYTES}" ] || [ "${WANT_BYTES}" -lt 100000000 ]; then
    if command -v aria2c >/dev/null; then
      echo "aria2c 下载 torch wheel（$(awk -v b="${WANT_BYTES}" 'BEGIN{printf "%.1f", b/1048576}') MB）"
      aria2c -x 16 -s 16 -k 1M --continue=true --max-tries=0 --retry-wait=5 \
        -d "$(dirname "${TORCH_FILE}")" -o "$(basename "${TORCH_FILE}")" "${TORCH_URL}" -q
    fi
  fi
  HAVE_BYTES=$( [ -f "${TORCH_FILE}" ] && stat -c %s "${TORCH_FILE}" || echo 0 )
  if [ "${HAVE_BYTES}" = "${WANT_BYTES}" ] && [ "${WANT_BYTES}" -gt 100000000 ]; then
    echo "  本地 wheel 校验通过（${HAVE_BYTES} bytes），从文件安装"
    "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" "${TORCH_FILE}"
  else
    echo "  !! 本地 wheel 不可用（have=${HAVE_BYTES} want=${WANT_BYTES}），退回 uv 直接下载"
    "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
      --find-links "${TORCH_INDEX}" "torch==${TORCH_VER}+${TORCH_CUDA}"
  fi
  "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
    "vllm==${VLLM_VER}"
  "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" --no-deps \
    -e "${ROOT}/verl"
  "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
    "ray[default]" hydra-core tensordict codetiming dill pandas peft torchdata \
    pylatexenc accelerate pyarrow sympy orjson datasets
  # v0.9.1 的 main_ppo 硬 import transfer_queue，PyPI 上没有，只能从 GitHub 装；
  # 装不上不阻断（只有用到 transfer queue 后端时才会真的报错）。
  "${UV}" pip install --python "${VENV}/bin/python" --index-url "${INDEX}" \
    "git+https://github.com/Ascend/TransferQueue.git" || \
    echo "!! transfer_queue 装失败，后续按需手动补"
fi

echo "== 环境自检 =="
"${VENV}/bin/python" - <<'PY2'
import torch, vllm, sympy, pyarrow
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"vllm {vllm.__version__}")
assert torch.cuda.is_available(), "torch 看不到 GPU"
# sm_120（5090）这类新卡如果 wheel 里没有对应 kernel，import 能过、跑起来才报
# "no kernel image is available"，先把能力号和编译架构打出来。
cap = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"gpu0 {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}")
print(f"arch_list: {archs}")


def compatible(arch_list, target):
    """CUDA 的 minor 版本向前兼容：sm_86 的 cubin 能跑在 sm_89（4090）上。

    所以别只查完全相等 —— cu130 的 wheel 没有 sm_89，但有 sm_86，
    4090 正是靠它跑起来的（2026-11-15 实测）。
    """
    for item in arch_list:
        if not item.startswith("sm_"):
            continue
        # sm_90 → (9,0)，sm_120 → (12,0)：三位数要按前两位拆，否则会把 120 读成 1/20
        num = item[3:]
        major, minor = (int(num[0]), int(num[1:])) if len(num) == 2 else (int(num[:2]), int(num[2:]))
        if major == target[0] and minor <= target[1]:
            return item
    return None


match = compatible(archs, cap)
assert match, f"torch wheel 不含可跑 sm_{cap[0]}{cap[1]} 的 kernel，换 TORCH_CUDA 重装"
print(f"用 {match} 的 kernel 跑 sm_{cap[0]}{cap[1]}")
PY2
"${VENV}/bin/python" -c "import verl; print('verl import ok')" 2>/dev/null || \
  echo "!! verl import 失败，冒烟时按报错补依赖"

echo "== 模型 =="
if [ ! -f "${MODEL}/model.safetensors.index.json" ]; then
  mkdir -p "${MODEL}"
  cd "${MODEL}"
  aria2c -x 8 -s 8 --console-log-level=warn \
    "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00001-of-00002.safetensors" \
    "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00002-of-00002.safetensors"
  for f in config.json generation_config.json model.safetensors.index.json \
           tokenizer.json tokenizer_config.json vocab.json merges.txt; do
    curl -sL --retry 3 -o "${f}" \
      "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/${f}"
  done
fi
# 分片下载可能中途失败（aria2 只报第一个文件），按 index 逐个核对，缺什么补什么
for shard in $(python3 -c "import json;print(' '.join(sorted(set(json.load(open('${MODEL}/model.safetensors.index.json'))['weight_map'].values()))))"); do
  if [ ! -f "${MODEL}/${shard}" ]; then
    echo "补下载 ${shard}"
    curl -sL --retry 3 -o "${MODEL}/${shard}" \
      "https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/${shard}"
  fi
done
du -sh "${MODEL}"

echo "== 评测数据 =="
cd "${ROOT}/data/datasets"
[ -f gsm8k_test.parquet ] || curl -sL -m 120 --retry 3 -o gsm8k_test.parquet \
  "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
# MATH-500: hf-mirror 这个文件经常挂（实测卡 10 分钟只下到 24KB），ModelScope 快得多。
[ -f math500_test.jsonl ] || curl -sL -m 120 --retry 3 -o math500_test.jsonl \
  "https://www.modelscope.cn/datasets/AI-ModelScope/MATH-500/resolve/master/test.jsonl"
# 静默截断会让评测数字很难看：行数不对就直接停。
MATH_LINES=$(wc -l < math500_test.jsonl 2>/dev/null || echo 0)
if [ "${MATH_LINES}" -lt 400 ]; then
  echo "!! math500_test.jsonl 只有 ${MATH_LINES} 行，重新下载"
  rm -f math500_test.jsonl
  exit 1
fi
echo "math500 ${MATH_LINES} 行"
du -sh "${ROOT}/data/datasets"

echo "== 训练数据 =="
if [ ! -f "${DATA}/gsm8k_train.parquet" ] || [ ! -f "${DATA}/math_train.parquet" ]; then
  cd "${REPO}"
  "${VENV}/bin/python" scripts/build_verl_data.py --dataset all --out-dir "${DATA}"
fi
du -sh "${DATA}"

echo "== 完成 =="
date '+%F %T'
