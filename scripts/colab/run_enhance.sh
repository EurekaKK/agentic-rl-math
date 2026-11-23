#!/usr/bin/env bash
# 增强实验批次（PLAN 阶段 3.6 的 E1 / E2 / E3）：全部是评测，不训练。
#
#   E1 必用工具集：200 题 6 家族 × 3 配置（A base 纯CoT / B base 连续解 / C step140 连续解）
#   E2 方差底    ：同一配置重复 2 次（base 连续解 / GSM8K），用来判断 +2.6 是不是噪声
#   E3 base 2×2  ：补 base+plain+schema、base+连续解+无schema 两格，确认两税与训练无关
#
# 为什么能同批跑：三组都只用「base 权重」或「已有 step140 权重」，不训练，
# 一组 4–6 分钟，合计约 40–60 分钟。C 组需要 Drive（权重只在 Drive 上）。
set -uo pipefail

ROOT=${ROOT:-/content/agentic_rl}
RES=${RES:-/content/results}
DIAG=${DIAG:-/content/diagnostics}      # 陪跑产物：E1 结算用
DATA_FILE=${DATA_FILE:-${ROOT}/data/datasets/musttool.jsonl}
LOG=${LOG:-/content/logs/enhance.log}
DONE=${DONE:-/content/logs/enhance.done}
CKPT=${CKPT:-global_step_140}

mkdir -p "$(dirname "$DONE")" "$RES" "$DIAG"
rm -f "$DONE"
cd "$ROOT" || { echo "找不到 $ROOT"; exit 1; }
: >"$LOG"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

has_drive() { touch /content/drive/MyDrive/.wt 2>/dev/null && rm -f /content/drive/MyDrive/.wt; }

run() {  # $1 描述  $2 mode  $3 dataset  $4 额外 env
  local desc=$1 mode=$2 ds=$3 extra=${4:-}
  log "▶ ${desc}"
  if env $extra DATA_FILE="${DATA_FILE_OVERRIDE:-${DATA_FILE}}" bash scripts/colab/eval_colab.sh "$mode" "$ds" "$CKPT" 2>&1 | tee -a "$LOG" | tail -2; then
    log "✔ ${desc}"
  else
    log "✘ ${desc}（继续下一组）"
  fi
}

log "===== 增强实验批次开始 ====="
[ -f "$DATA_FILE" ] && log "题集存在：$DATA_FILE（$(wc -l < "$DATA_FILE") 题）" || log "!! 题集缺失，E1 会失败"

# ---------- E1：必用工具集 ----------
log "--- E1 必用工具集 ---"
run "E1-A base 纯CoT"            zeroshot gsm8k "MAX_TOKENS=2048 TAG=_musttool"
run "E1-B base 连续解"            react    gsm8k "PROMPT_VARIANT=cot_first MAX_TOKENS=2048 TAG=_musttool"
if has_drive || [ -f "${RES}/hf_grpo_tool/${CKPT}/config.json" ]; then
  run "E1-C step140 连续解"       tool     gsm8k "PROMPT_VARIANT=cot_first MAX_TOKENS=2048 TAG=_musttool"
else
  log "↷ 跳过 E1-C：没有 step140 权重且 Drive 未挂载"
fi

# ---------- E3：base 上的 2×2 补两格 ----------
log "--- E3 base 2×2 补格 ---"
for ds in gsm8k math; do
  run "E3 plain+schema / ${ds}"          react "$ds" "PROMPT_VARIANT=plain MAX_TOKENS=2048 TAG=_e3"
  run "E3 cot_first+无schema / ${ds}"    react "$ds" "PROMPT_VARIANT=cot_first TOOL_SCHEMA=off MAX_TOKENS=2048 TAG=_e3"
done

# ---------- E2：方差底（同配置重复两次） ----------
log "--- E2 方差底（base 连续解 / GSM8K）---"
run "E2 重复#1" react gsm8k "PROMPT_VARIANT=cot_first MAX_TOKENS=2048 TAG=_rep1"
run "E2 重复#2" react gsm8k "PROMPT_VARIANT=cot_first MAX_TOKENS=2048 TAG=_rep2"

# ---------- 结算 ----------
log "★ 结算"
python - "$RES" <<'PY' 2>&1 | tee -a "$LOG"
import collections, glob, json, os, sys
res = sys.argv[1]
def read(path):
    if not os.path.exists(path): return None
    return [json.loads(l) for l in open(path)]

print("\n### E1 必用工具集（按家族；难题五列 C>A 才说明工具有价值）")
rows = {
    "A base+纯CoT": f"{res}/zeroshot_gsm8k_tok2048_musttool.jsonl",
    "B base+连续解": f"{res}/react_gsm8k_tok2048_cot_first_musttool.jsonl",
    "C step140+连续解": f"{res}/tool_gsm8k_global_step_140_tok2048_cot_first_musttool.jsonl",
}
fams = ["big_mul", "big_div", "long_sum", "mod_pow", "iterate", "easy"]
print("配置".ljust(18) + "".join(f"{f:>10s}" for f in fams))
for name, path in rows.items():
    data = read(path)
    if data is None:
        print(name.ljust(18) + " 缺数据（" + os.path.basename(path) + "）"); continue
    per = collections.defaultdict(list)
    for r in data:
        per[str(r.get("id","")).split("-")[0]].append(bool(r.get("correct")))
    print(name.ljust(18) + "".join(f"{sum(v)/len(v):>10.1%}" if v else f"{'n/a':>10s}" for f, v in
          ((f, per.get(f, [])) for f in fams)))

print("\n### E3 base 上的 2×2（左列=文字，上排=schema）")
cells = {
    ("clean", "schema"): f"{res}/react_gsm8k_tok2048_plain_e3.jsonl",
    ("clean", "noschema"): None,
    ("cot_first", "schema"): f"{res}/react_gsm8k_tok2048_cot_first_e3.jsonl",
    ("cot_first", "noschema"): f"{res}/react_gsm8k_tok2048_cot_first_noschema_e3.jsonl",
}
for ds in ("gsm8k", "math"):
    print(f"  [{ds}]")
    for (text, sch), _ in cells.items():
        p = f"{res}/react_{ds}_tok2048_{'plain' if text=='clean' else 'cot_first'}{'_noschema' if sch=='noschema' else ''}_e3.jsonl"
        d = read(p)
        acc = f"{sum(bool(r.get('correct')) for r in d)/len(d):.1%}" if d else "缺"
        print(f"    {text:<10s} {sch:<9s} {acc}")

print("\n### E2 方差底（base 连续解 / GSM8K，历史值 74.9%）")
for tag in ("_rep1", "_rep2"):
    d = read(f"{res}/react_gsm8k_tok2048_cot_first{tag}.jsonl")
    print(f"  {tag}: " + (f"{sum(bool(r.get('correct')) for r in d)/len(d):.1%}" if d else "缺"))
PY

log "===== 增强实验批次结束 ====="
touch "$DONE"
