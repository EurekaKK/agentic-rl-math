#!/usr/bin/env bash
# Day 42 一键上机：开卡 → 传包 → 装环境 → 拉 checkpoint → 跑评测格（可反复执行，断点续跑）。
#
#   bash scripts/colab/run_day42.sh              # 全流程
#   CKPT_ONLY=1 bash scripts/colab/run_day42.sh  # 只准备环境+权重，不跑评测
#   DRIVE_FOLDER=<url> ...                        # 换 Drive 目录
#
# 为什么每一步都先检查：Colab runtime 随时可能被回收，网络也随时会断（实测 Google 域名
# 会整段不可达）。重跑这条命令应该从断点继续，而不是重新装一遍。
set -euo pipefail

ROOT_LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
RT="python3 ${ROOT_LOCAL}/scripts/colab/runtime.py"
BUNDLE=${BUNDLE:-${ROOT_LOCAL}/results/colab/agentic_rl.tgz}
DRIVE_FOLDER=${DRIVE_FOLDER:-https://drive.google.com/drive/folders/1cg-K2LZf-xHoGUZA2Ejxi7E22UbX5qE9}
CKPT_REMOTE_PATH=${CKPT_REMOTE_PATH:-hf/global_step_140}
CKPT_LOCAL_DIR=${CKPT_LOCAL_DIR:-/content/results/hf_grpo_tool/global_step_140}
CKPT_NAME=${CKPT_NAME:-global_step_140}
REPEATS=${REPEATS:-2}
CKPT_ONLY=${CKPT_ONLY:-0}
LOG_LOCAL=${LOG_LOCAL:-${ROOT_LOCAL}/results/day42/logs}

mkdir -p "${LOG_LOCAL}" "${ROOT_LOCAL}/results/day42"

say() { echo "== [$(date '+%H:%M:%S')] $* =="; }

# ---------------------------------------------------------------------------
# 0. 网络自检：Google 系域名必须通，否则所有 API 都连不上（2026-11-27 实测踩过）
# ---------------------------------------------------------------------------
say "网络自检"
curl -s -o /dev/null -m 15 https://oauth2.googleapis.com/token \
  || { echo "!! oauth2.googleapis.com 不通：检查代理/VPN 是否在跑（本机无本地代理端口）"; exit 1; }

# ---------------------------------------------------------------------------
# 1. 找一台可用的机器：优先复用，其次 A100/STANDARD，再退到别的规格
# ---------------------------------------------------------------------------
say "查已有 runtime"
RUNTIME=$($RT list 2>/dev/null | awk 'NF{print $1; exit}' || true)
if [ -n "${RUNTIME}" ]; then
  say "复用 ${RUNTIME}"
else
  for spec in A100/STANDARD L4/STANDARD T4/HIGHMEM H100/STANDARD T4/STANDARD; do
    say "申请 ${spec}"
    out=$($RT create "${spec}" 2>&1 || true)
    echo "   ${out}"
    case "${out}" in
      *成功*) RUNTIME=$($RT list | awk 'NF{print $1; exit}'); break ;;
    esac
    sleep 10
  done
  [ -n "${RUNTIME:-}" ] || { echo "!! 所有 GPU 规格都是 NO_RUNTIMES，过几分钟再跑本脚本"; exit 1; }
fi
say "使用 ${RUNTIME}"

run() { $RT run "${RUNTIME}" "$1"; }

# ---------------------------------------------------------------------------
# 2. 传代码包 + 装环境（venv 已存在就跳过，约 5–10 分钟）
# ---------------------------------------------------------------------------
if ! run "test -d /content/agentic_rl/src/agentic_rl && echo HAVE_CODE" | grep -q HAVE_CODE; then
  say "上传代码包 $(du -h "${BUNDLE}" | cut -f1)"
  $RT upload "${RUNTIME}" "${BUNDLE}" content/agentic_rl.tgz
  run "tar -xzf /content/agentic_rl.tgz -C /content 2>/dev/null; ls /content/agentic_rl | head -3"
fi

if run "test -x /content/venv/bin/python && echo HAVE_VENV" | grep -q HAVE_VENV; then
  say "环境已就绪，跳过 setup"
else
  say "后台安装环境（日志 /content/logs/setup_detached.log）"
  run "mkdir -p /content/logs && setsid nohup bash /content/agentic_rl/scripts/colab/setup_colab.sh > /content/logs/setup_detached.log 2>&1 < /dev/null & echo started"
  for _ in $(seq 1 40); do
    sleep 30
    if run "grep -q '完成 ====' /content/logs/setup_detached.log && echo DONE" | grep -q DONE; then
      say "setup 完成"
      break
    fi
    run "tail -n 1 /content/logs/setup_detached.log"
  done
  run "test -x /content/venv/bin/python && echo HAVE_VENV" | grep -q HAVE_VENV \
    || { echo "!! setup 没完成，看 /content/logs/setup_detached.log"; exit 1; }
fi

# ---------------------------------------------------------------------------
# 3. 从 Drive 拉合并后的 HF 权重（按 id 精确下载，不拉整个目录）
# ---------------------------------------------------------------------------
if run "test -f ${CKPT_LOCAL_DIR}/config.json && echo HAVE_CKPT" | grep -q HAVE_CKPT; then
  say "权重已存在，跳过下载"
else
  say "从 Drive 拉 ${CKPT_REMOTE_PATH}"
  # uv 建的 venv 没有 pip（setup_colab.sh 用的是 `uv pip install --python`）
  run "/content/venv/bin/python -c 'import gdown' >/dev/null 2>&1 || uv pip install --python /content/venv/bin/python -q gdown"
  # manifest 必须在本地生成：Colab 的数据中心 IP 列 Drive 目录会被 404 限流，
  # 但按单个 file id 下载是通的。
  MANIFEST=${MANIFEST:-${ROOT_LOCAL}/results/day42/ckpt_manifest.json}
  [ -f "${MANIFEST}" ] || ${ROOT_LOCAL}/.venv/bin/python "${ROOT_LOCAL}/scripts/colab/fetch_drive.py" \
    --build-manifest "${DRIVE_FOLDER}" "${CKPT_REMOTE_PATH}" "${MANIFEST}"
  $RT upload "${RUNTIME}" "${ROOT_LOCAL}/scripts/colab/fetch_drive.py" content/fetch_drive.py
  $RT upload "${RUNTIME}" "${MANIFEST}" content/ckpt_manifest.json
  run "/content/venv/bin/python /content/fetch_drive.py --manifest /content/ckpt_manifest.json '${CKPT_LOCAL_DIR}'" \
    || { echo "!! 权重没拉下来"; exit 1; }
  run "test -f ${CKPT_LOCAL_DIR}/config.json && du -sh ${CKPT_LOCAL_DIR}" \
    || { echo "!! 权重不完整"; exit 1; }
fi

if [ "${CKPT_ONLY}" = "1" ]; then
  say "CKPT_ONLY=1，到此为止"
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. 跑评测格（TAG 区分输出名，绝不覆盖已有明细）
# ---------------------------------------------------------------------------
MUSTTOOL=/content/agentic_rl/data/datasets/musttool.jsonl

pull_results() { # 每格跑完立即拉回本地：runtime 被回收是常态（实测 T4 约 1h 就被收），
                 # 只等整批结束的话一被回收就全白跑。
  for f in $(run "ls /content/results/*.jsonl 2>/dev/null" | tr -d '\r'); do
    local base; base=$(basename "$f")
    [ -f "${ROOT_LOCAL}/results/day42/${base}" ] && continue
    $RT download "${RUNTIME}" "content/results/${base}" "${ROOT_LOCAL}/results/day42/${base}" || true
  done
}

eval_cell() { # $1=名字 $2=环境变量 $3=eval_colab.sh 的参数（mode dataset [ckpt]）
  say "格 $1 ($3)"
  # TAG 必须每格都带：eval_colab.sh 的默认输出名只包含 mode/dataset/tok/prompt，
  # 不同格很容易撞成同一个文件名（2026-11-27 踩过：拉结果时按 _day42 过滤找不到文件）
  run "cd /content/agentic_rl && setsid nohup env TAG=_day42_$1 $2 bash scripts/colab/eval_colab.sh $3 >> /content/logs/day42_$1.log 2>&1 < /dev/null & echo launched"
  for _ in $(seq 1 90); do
    sleep 30
    if run "grep -q '累计评测汇总' /content/logs/day42_$1.log && echo FIN" | grep -q FIN; then
      break
    fi
    run "tail -n 1 /content/logs/day42_$1.log 2>/dev/null | cut -c1-110" || true
  done
  run "grep -h '^acc=' /content/logs/day42_$1.log | tail -1 || echo '!! 没有 acc 行'" || true
  pull_results
}

# 全部格统一 MAX_TOKENS=2048 / max_model_len=8192，和 Day 41 的 tok2048 明细同口径。
# 注意：旧的 baseline 1（46.0% / 38.8%）是 max_tokens=1024、max_model_len=4096，
# 两者不能直接相减，所以 base 侧必须按 2048 重跑一份。
T2048=2048

# 按信息量排序：先补主方法对它自己的 base 对照（最高价值），再补 MATH，再 P1，再方差。
# 注意必须同机同精度配对：T4 上已跑过一递 ckpt+GSM8K（62.93%，fp16），
# 这里在 A100/bf16 重跑一次，后面的 base 对照才能和它相减。
eval_cell ckpt_gsm8k "MAX_TOKENS=${T2048}" "tool gsm8k ${CKPT_NAME}"
eval_cell base_gsm8k "MAX_TOKENS=${T2048}" "react gsm8k"
eval_cell ckpt_math  "MAX_TOKENS=${T2048}" "tool math ${CKPT_NAME}"
eval_cell base_math  "MAX_TOKENS=${T2048}" "react math"
# P1：family_hint 能不能把过度调用压下去（musttool 200）
eval_cell ckpt_familyhint "PROMPT_VARIANT=family_hint MAX_TOKENS=${T2048} DATA_FILE=${MUSTTOOL}" "tool gsm8k ${CKPT_NAME}"
eval_cell base_familyhint "PROMPT_VARIANT=family_hint MAX_TOKENS=${T2048} DATA_FILE=${MUSTTOOL}" "react gsm8k"
# E2 方差底：同配置重跑
for i in $(seq 1 "${REPEATS}"); do
  eval_cell "ckpt_gsm8k_rep${i}" "MAX_TOKENS=${T2048}" "tool gsm8k ${CKPT_NAME}"
done

# ---------------------------------------------------------------------------
# 5. 把结果和日志拉回本地
# ---------------------------------------------------------------------------
say "拉回结果"
for f in $(run "ls /content/results/*.jsonl 2>/dev/null" | tr -d '\r'); do
  $RT download "${RUNTIME}" "content/results/$(basename "$f")" "${ROOT_LOCAL}/results/day42/$(basename "$f")" || true
done
for f in $(run "ls /content/logs/day42_*.log /content/logs/setup_detached.log 2>/dev/null" | tr -d '\r'); do
  $RT download "${RUNTIME}" "content/logs/$(basename "$f")" "${LOG_LOCAL}/$(basename "$f")" || true
done

say "完成。结果在 results/day42/，日志在 results/day42/logs/"
echo "记得释放机器：$RT delete ${RUNTIME}"
