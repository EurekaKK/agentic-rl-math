#!/usr/bin/env bash
# E1：工具在「模型自己算不动」的题上到底有没有净收益（PLAN 阶段 3.6 第一优先）。
#
# 题集：`data/datasets/musttool.jsonl`（200 题，6 个家族，见 scripts/build_musttool_set.py）
#   big_mul / big_div / long_sum / mod_pow / iterate = 难题（答案 5 位以上，手算必错）
#   easy                                            = 控制组（两位乘法，两组都该满分）
#
# 三个配置：
#   A base + 纯 CoT         （无工具，zeroshot 模式）—— 天花板
#   B base + 连续解          （有工具，未训练，react 模式）
#   C step140 + 连续解       （有工具，旧主方法权重，tool 模式；**需要 Drive** 或本地已有权重）
#
# 判读：若难题家族上 C > A，则「工具在必须用时确有价值」；若 C < A，工具路线彻底出局。
# 控制组 easy 用来确认「挂工具本身没有额外伤害」。
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
DATA_FILE=${DATA_FILE:-${ROOT}/data/datasets/musttool.jsonl}
LOG=${LOG:-/content/logs/e1.log}
DONE=${DONE:-/content/logs/e1.done}
CKPT=${CKPT:-global_step_140}

mkdir -p "$(dirname "$DONE")" "$RES"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

[ -f "$DATA_FILE" ] || { log "✘ 找不到题集 $DATA_FILE（本地跑 scripts/build_musttool_set.py 后打包上传）"; exit 1; }
log "题集：$DATA_FILE（$(wc -l < "$DATA_FILE") 题）"

run_cfg() {  # $1 名字  $2 mode  $3 额外环境
  local name=$1 mode=$2 extra=${3:-}
  log "▶ ${name}（mode=${mode}）"
  if env $extra DATA_FILE="$DATA_FILE" bash scripts/colab/eval_colab.sh "$mode" gsm8k "$CKPT" 2>&1 | tee -a "$LOG" | tail -2; then
    log "✔ ${name}"
  else
    log "✘ ${name}（跳过）"
  fi
}

run_cfg "A base+纯CoT" zeroshot "MAX_TOKENS=2048"
run_cfg "B base+连续解" react "PROMPT_VARIANT=cot_first MAX_TOKENS=2048"

# C 需要旧主方法权重；没有本地副本就必须挂 Drive
if [ -f "${RES}/hf_grpo_tool/${CKPT}/config.json" ] || [ -f "/content/drive/MyDrive/agentic_rl/hf/${CKPT}/config.json" ]; then
  run_cfg "C step140+连续解" tool "PROMPT_VARIANT=cot_first MAX_TOKENS=2048"
else
  log "↷ 跳过 C：既没有 ${RES}/hf_grpo_tool/${CKPT}，Drive 也没挂（先 colab drivemount）"
fi

log "★ 按家族拆判读"
python - "$RES" <<'PY' 2>&1 | tee -a "$LOG"
import glob, json, os, sys, collections
res = sys.argv[1]
files = {
    "A base+纯CoT": f"{res}/zeroshot_gsm8k_tok2048.jsonl",
    "B base+连续解": f"{res}/react_gsm8k_tok2048_cot_first.jsonl",
    "C step140+连续解": f"{res}/tool_gsm8k_{os.environ.get('CKPT','global_step_140')}_tok2048_cot_first.jsonl",
}
order = ["big_mul", "big_div", "long_sum", "mod_pow", "iterate", "easy"]
rows = {}
for name, path in files.items():
    if not os.path.exists(path):
        print(f"{name}: 缺数据（{path}）")
        continue
    acc = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        fam = str(r.get("id", "")).split("-")[0]
        acc[fam].append(bool(r.get("correct")))
    rows[name] = {f: (sum(v) / len(v) if v else float("nan")) for f, v in acc.items()}

if rows:
    head = "配置".ljust(18) + "".join(f"{f:>11s}" for f in order) + f"{'难题均':>9s}"
    print(head)
    for name, per in rows.items():
        hard = [per[f] for f in order[:-1] if f in per]
        line = name.ljust(18) + "".join(f"{per.get(f, float('nan')):>11.1%}" for f in order)
        line += f"{sum(hard)/len(hard):>9.1%}" if hard else f"{'n/a':>9s}"
        print(line)
    print("\n读法：难题五列若「C > A」，工具在必须用时确有价值；若 C ≤ A，工具路线出局。")
    print("      easy 列是控制组，三行都应接近 100%。")
PY

log "===== E1 结束 ====="
touch "$DONE"
