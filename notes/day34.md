# Day 34：奖励塑形消融——前置数据、指标口径与上机清单

> 状态：本地设计与前置数据分析已完成（2026-11-19 深夜），**实验未上机**。
> 数据源全部是盘上已有的全量评测明细，没有一条是新跑的。

## 0. 一句话结论

`w_tool=0` 那一组的 140 步数据**已经在手上**（Day 33 的 step140 全量评测），所以 Day 34 只需要新跑 `w_tool=0.1` 一组。
而下面的失败模式定量说明：加工具奖励最可能买到的是「更强的调用习惯」，不是「更高的准确率」——所以判决重点必须放在 **reward hacking 的可观测指标**上，而不是「加了奖励分数有没有涨」。

---

## 1. 前置数据：把 1819 道错题拆成四类

数据：`results/colab/results/tool_{gsm8k,math}_global_step_{40,100,120,140}.jsonl`（GSM8K 1319 + MATH-500 500，全量）。

四类的判定规则（可直接从 jsonl 自动判，无需重跑模型）：

| 类别 | 判定 | 含义 |
|---|---|---|
| `tool_wrong` | `correct=False` 且 `num_tool_calls>0` 且非截断/非轮数打满 | 工具调了、代码跑通了，但答案错 → 读题/建模错 |
| `no_tool_wrong` | `correct=False` 且 `num_tool_calls==0` | 该调没调，纯脑算错 |
| `max_turns` | `error=="max_turns"` | 4 轮打满仍在试（多为连续报错重试） |
| `truncated` | `finish_reason=="length"` | 单轮生成撞 1024 token 上限被截断 |

**GSM8K（n=1319）**

| ckpt | acc | tool_wrong | no_tool_wrong | max_turns | truncated |
|---|---|---|---|---|---|
| step 40 | 51.5% | 589 | 33 | 14 | 4 |
| step 100 | 61.3% | 416 | 73 | 17 | 5 |
| step 120 | 63.4% | 390 | 80 | 9 | 4 |
| **step 140** | **67.2%** | **337（78%）** | **84（19%）** | **9（2%）** | **3（1%）** |

**MATH-500（n=500）**

| ckpt | acc | tool_wrong | no_tool_wrong | max_turns | truncated |
|---|---|---|---|---|---|
| step 40 | 43.2% | 174 | 40 | 36 | 34 |
| step 100 | 48.2% | 130 | 52 | 32 | 45 |
| step 120 | 49.0% | 134 | 54 | 24 | 43 |
| **step 140** | **52.4%** | **120（50%）** | **63（26%）** | **20（8%）** | **35（15%）** |

两条可以直接写进论文的结论：

1. **GSM8K 上 78% 的错题是「工具用了但还是错」**，且这批题的代码执行是成功的——说明瓶颈在**读题与建模**，不在工具与算力。加 tool reward 对这类错误**在结构上无效**。
2. **MATH 上有 15% 的错题是纯工程损耗**（35 条单轮截断 + 20 条轮数打满，合计 55/238）。这部分是纯配置问题，不需要训练就能回血。

---

## 2. 交叉表：工具 RL 到底在哪赢、在哪输

同一批题、同一套判分，逐题对齐（`id` 对齐，1319/1319、500/500 全部命中）。

**GSM8K：带工具 GRPO(140) vs 纯推理 GRPO(500)**

| | 数量 | 占比 |
|---|---|---|
| 两者都对 | 817 | 61.9% |
| **仅纯推理对（工具 RL 弄坏）** | **280** | **21.2%** |
| 仅工具 RL 对（工具 RL 独赢） | 69 | 5.2% |
| 都错 | 153 | 11.6% |

净亏 **211 题**。MATH-500 同口径：都对 224、仅纯推理对 89、仅工具 RL 对 38、都错 149，净亏 **51 题**。

**再看这 280 道「被弄坏」的题在工具 RL 下的表现**：83%（232/280）仍然调了工具，平均 0.94 次调用、1.91 轮——也就是说**它们不是被「少调工具」坑的，是被「调了工具仍然读错题」坑的**。
对照那 69 道「独赢」的题：71%（49/69）调了工具、平均 0.71 次调用——**工具 RL 的独家胜利并没有集中在「更依赖工具」的题上**。

这直接推翻了「工具 RL 的差距靠多调工具就能补回来」这个朴素假设，也是 Day 34 设计成「稀疏工具奖励」而不是「更大奖励」的理由。

---

## 3. 抽样人工复核（step140 GSM8K，tool_wrong 类，逐条看的 6 条）

| id | gold | 模型答案 | 错误性质 |
|---|---|---|---|
| 2 | 70000 | 149500 | 把「150% 涨幅」算成「15%」——**读题错**，算术无误 |
| 4 | 20 | 6 | 投喂量分配理解错——**建模错** |
| 7 | 160 | 240 | 「40% 处开始减速」的基准搞错——**读题错** |
| 8 | 45 | 280 | 问「离家多远」却算了「总路程」——**题意错** |
| 11 | 694 | 204 | 只算了 donuts，漏掉另外两类糕点——**漏条件** |
| 14 | 60 | 60% | 求「人数」却输出百分比——**单位/对象错** |

6/6 全部是「式子错、工具忠实地算对了错的式子」。这正好复现 Day 19 在 0.5B 上的发现（`notes/day19.md`：**工具不修正错误计划**），只是现在有了全量证据链：**1.7B + 140 步 RL 依然没学会读懂题，只学会了写对代码**。

---

## 4. Day 36 案例分析骨架（四类 + 抽样清单）

| 类 | 定义 | 自动判定 | 规模（GSM8K step140） | 人工复核什么 |
|---|---|---|---|---|
| **A 读题/建模错** | 调了工具、代码成功、答案错 | `tool_wrong` | 337 | 标出错在哪个条件（漏条件/比例基准/问句对象） |
| **B 盲信工具输出** | 工具给出数值，模型直接抄，无二次校验 | 从 `tool_wrong` 里筛：答案数值出现在 observation 中 | 待标注（A 的子集） | observation 里的数与最终 boxed 数是否一致 |
| **C 该调没调** | 纯文字推算，出错 | `no_tool_wrong` | 84 | 是否其实需要多步算；是否属于「简单题」误判 |
| **D 预算耗尽** | 4 轮打满 / 单轮截断 | `max_turns` / `truncated` | 9 + 3 | 是「报错后不会修正」还是「题太长」 |

抽样命令（每类 10 条，导成人工可读文本）：

```bash
source .venv/bin/activate
python - <<'PY'
import json, itertools
rows=[json.loads(l) for l in open('results/colab/results/tool_gsm8k_global_step_140.jsonl')]
num=lambda x: int(float(x or 0))
def cls(r):
    if r['correct']: return None
    if r.get('finish_reason')=='length': return 'D_trunc'
    if r.get('error')=='max_turns': return 'D_maxturns'
    return 'A_tool_wrong' if num(r.get('num_tool_calls'))>0 else 'C_no_tool'
buckets={}
for r in rows:
    k=cls(r)
    if k: buckets.setdefault(k,[]).append(r)
for k,v in buckets.items():
    print('='*20,k,len(v))
    for r in v[:10]:
        print(f"id={r['id']} gold={r['gold']} calls={r['num_tool_calls']} turns={r['num_turns']}")
        print('  TAIL:', r['response'][-260:].replace('\n',' '))
PY
```

**Day 36 的交付物定成**：每类 10 条、给出「错误发生在哪一步」的一句话标注 + 一张「四类错误随 step 演化」的表（已有数据，直接算），论文里就是一张失败模式图。

---

## 5. Day 34 消融设计（判定标准先写死，避免事后编故事）

| 组 | 工具奖励 | 数据来源 | 备注 |
|---|---|---|---|
| G0 | `w_tool=0.0` | **已有** Day 33 step140 全量评测 | 不需要重跑 |
| G1 | `w_tool=0.1` | 新跑 140 步 | 唯一新增开销 |

奖励定义（`src/agentic_rl/rewards/verl_reward.py`）：
`score = 1.0 × acc + 0.1 × fmt + w_tool × tool_used`，其中 `tool_used = 1.0` 当且仅当整条轨迹至少有 1 次真实 `exit_code=0`（按「有没有」而非次数），并上报 `tool_used` / `tool_calls_obs` / `tool_successes`。

**为什么取 0.1**：格式分 0.1 已经验证不会抢答对的主信号（Day 23）；`tool_used` 也取 0.1 时，一次成功调用最多等价于一次格式正确，不足以驱动「无意义调用」。若想看更强的诱导，再加一组 0.2 作为上界（预算允许才跑）。

**预注册假设与判决线**（训练前写死，跑完只做核对）：

- **H1（主）**：`w_tool=0.1` 会显著抬高调用率（GSM8K 均值 0.78 → ≥1.0），但 **acc 变化 ≤ ±1.5 点**（即视为无提升）。
- **H2（hacking）**：会出现过度调用迹象——`calls≥3` 占比从基线（GSM8K 1.0% / MATH 5.8%）上升，且 GSM8K 上 `tool_used_wrong` 的比例不下降（基线 337/433 = 78%）。
- **H3（副作用）**：MATH 上调用率上升可能反而降分——多轮工具输出挤占 3072 总长度预算，触发更多单轮截断（基线 35 条）。

**判决**：H1+H2 成立 → 结论写成「稀疏工具奖励无效且诱发过度调用」。这个结论比「加了奖励更好」值钱得多，因为它和 ReTool 的「先 SFT 冷启动再 RL」路线互相印证：缺的是轨迹质量，不是奖励强度。

---

## 6. 观测指标表（上机前钉死，训练时就要采集）

| 侧 | 指标 | 来源 | G0 基线（step140） | H2 成立的信号 |
|---|---|---|---|---|
| 训练 | `reward` 首尾 20 步均值 | `plot_training.py` | 0.157 → 0.262 | 升但评测不升 |
| 训练 | `entropy` / `kl_loss` | 同上 | 0.055 → 0.082 / 0.001–0.006 | 熵塌缩 |
| 训练 | `resp_len` / `turns` | 同上 | 433 → 455 / 4.45 → 3.76 | turns 回升 |
| 训练 | `tool_used` 上报比例 | `reward_extra_info` | 需冒烟先确认字段 | 快速贴近 1.0 |
| 训练 | `tool_calls_obs` 分布 | 同上 | 待记录 | 长尾变厚 |
| 评测 | acc（GSM8K / MATH） | `eval_react.py` | 67.2% / 52.4% | 不升 |
| 评测 | 平均调用 / 轮数 | 同上 | 0.78 / 0.88、1.77 / 1.84 | 调用涨 |
| 评测 | `calls≥3` 占比 | 本文 §1 脚本 | 1.0% / 5.8% | 明显上涨 = hacking |
| 评测 | `no_tool` 占比 | 同上 | 25.5% / 33.6% | 下降（说明失去选择性） |
| 评测 | `tool_used_wrong` | 同上 | 337 / 120 | 不降 |
| 评测 | `max_turns` + `truncated` | 同上 | 9+3 / 20+35 | 上升 = 副作用 |

**冒烟必须先做的一件事**：确认 `tool_used` / `tool_calls_obs` / `tool_successes` 三个字段真的出现在 reward 日志里。Day 33 §4 只写了「会向 `reward_extra_info` 上报」，没验过在训练日志中的落点——这是这次上机前唯一的未知项。

---

## 7. 上机命令

### 7.1 Colab（L4 24G，单卡，推荐先跑这组）

```bash
# RUN 必须换名！否则 RESUME_FROM_DRIVE 会去拉主实验 grpo_tool 的 step140 断点
RUN=grpo_tool_wtool01 STEPS=140 TRAIN_BS=32 SAVE_FREQ=25 TOOL_REWARD_WEIGHT=0.1 \
  bash /content/agentic_rl/scripts/colab/train_colab.sh
```

成本：~600 s/步 × 140 ≈ **23 小时**（L4 实测，Day 32）。要分 2–3 段跑，每段从合并后的 HF 权重重启（内存墙，见 Day 33 §5.3）。

### 7.2 2×4090（48G×2，付费，约 12 小时）

```bash
SESSION=grpo_tool_w01 OUT_DIR=/root/checkpoints/grpo_tool_w01 \
TOOL_REWARD_WEIGHT=0.1 STEPS=140 \
  bash scripts/cloud/train_tool.sh
```

### 7.3 评测（全量，与主实验同口径）

```bash
MAX_TURNS=4 bash scripts/colab/eval_colab.sh        # Colab
# 或本地对合并后的权重：
python scripts/eval_react.py --model <merged_hf_dir> --max-turns 4 \
  --dataset gsm8k --out results/day34/tool_w01_gsm8k.jsonl
python scripts/eval_react.py --model <merged_hf_dir> --max-turns 4 \
  --dataset math  --out results/day34/tool_w01_math.jsonl
```

---

## 8. 顺手修掉的两处口径问题

### 8.1 【已修】启动脚本不透传 `TOOL_REWARD_WEIGHT`

`scripts/colab/train_colab.sh` 和 `scripts/cloud/train_tool.sh` 原来只透传自己那份 env 白名单，`TOOL_REWARD_WEIGHT` 不在里面——照原样跑 `w_tool=0.1` 会被**静默降回 0.0**，白烧 23 小时。
已补：两个脚本都新增 `TOOL_REWARD_WEIGHT` 透传与启动回显，并加单测 `test_train_colab_forwards_tool_reward_weight_to_train_script`（`tests/test_colab_scripts.py`）钉住。

### 8.2 评测单轮上限 1024 < 训练 3072

- 训练端：`MAX_RESPONSE=3072`（`configs/grpo_tool_qwen3_1_7b.sh`，Day 31 §7 已从 2048 改上来）。
- 评测端：`src/agentic_rl/config.py` 的 `MAX_RESPONSE_TOKENS = 1024`，是**单轮**生成上限。

结果：MATH 有 35/500（7%）单轮被截断直接判错，GSM8K 3 条。这是「训练/评测口径不一致」，审稿人会问。
建议：额外跑一组 `--max-tokens 2048` 的评测复核（只有评测开销，不用重训），若 acc 上涨就统一口径重测 step140 全量。

---

## 9. 本文数字的复现方式

```bash
source .venv/bin/activate
# §1 四分类
python - <<'PY'
import json, collections
def load(p): return [json.loads(l) for l in open(p)]
num=lambda x: int(float(x or 0))
for ds in ['gsm8k','math']:
    for step,tag in [(40,'global_step_40'),(100,'global_step_100'),(120,'global_step_120'),(140,'global_step_140')]:
        rows=load(f'results/colab/results/tool_{ds}_{tag}.jsonl'); c=collections.Counter()
        for r in rows:
            if r['correct']: c['correct']+=1; continue
            tc=num(r.get('num_tool_calls'))
            if r.get('finish_reason')=='length': c['trunc']+=1
            elif r.get('error')=='max_turns': c['max_turns']+=1
            elif tc==0: c['no_tool']+=1
            else: c['tool_wrong']+=1
        print(ds, step, len(rows), dict(c))
PY
```

§2 交叉表用 `results/day25_kl01/final_{gsm8k,math}.jsonl`（纯推理 GRPO 500 步，83.2%/62.6%）按 `id` 对齐 step140 工具评测明细。

---

## 10. 上机 checklist（按门禁顺序，S1 → S2 → S3）

### S1 干预评测（1–2 h，只花评测机时）

```bash
# 禁止调工具：1 轮 = 模型没机会发起工具调用。同一份 step140 权重、同一全量测试集。
MAX_TURNS=1 bash scripts/colab/eval_colab.sh tool gsm8k global_step_140
MAX_TURNS=1 bash scripts/colab/eval_colab.sh tool math  global_step_140

# 对照就是已有的 4 轮结果，不要重跑：
#   results/colab/results/tool_gsm8k_global_step_140.jsonl  67.2%
#   results/colab/results/tool_math_global_step_140.jsonl   52.4%
```

输出名会自动带 `_turns1` 后缀（2026-11-20 修：原来 tool 模式的输出名只有
`dataset + checkpoint`，换个 `MAX_TURNS` 重跑会直接覆盖 Day 33 的证据文件）。

**判读**：GSM8K 的 `_turns1` 若 ≥ 67.2%，工具在 GSM8K 上是净负；MATH 的 `_turns1` 若显著低于 52.4%，工具在 MATH 上是净正。两边同向就说明"工具价值依赖题型"成立。

顺带把评测口径对齐（单轮 1024 → 2048，见 §8.2）：

```bash
MAX_TOKENS=2048 bash scripts/colab/eval_colab.sh tool math global_step_140
# 输出 tool_math_global_step_140_tok2048
```

### S2 二阶段 RL（L4 ~10 h / 60 步）——前置三项，缺一不开卡

1. **格式合规率 + 全 0 组占比**：先跑 5 步冒烟，dump rollout 里能 parse 出 `tool_call` 的比例。合规率太低 → 整组 reward 恒 0 → 梯度为 0，步数白烧。
2. **确认装着的 verl 有没有 `filter_groups`**（本地只有源码转储，`.venv` 里没装 verl，无法先验）：
   ```bash
   python -c "import verl.trainer.config as c; print([k for k in dir(c) if 'Filter' in k])"
   ```
3. **打开动态采样**（键名以第 2 步的输出为准）：
   ```bash
   algorithm.filter_groups.enable=true algorithm.filter_groups.metric=reward
   ```
   `max_num_gen_batches=0` 的语义本地无法确认，开跑前读一次该字段的注释。

```bash
# 初值换成纯推理 GRPO 的 500 步合并权重（MODEL 指向合并后的 HF 目录）
RUN=grpo_tool_from_reasoning STEPS=60 TRAIN_BS=32 SAVE_FREQ=20 TOOL_REWARD_WEIGHT=0.0 \
MODEL=/content/models/Qwen3-1.7B-grpo-kl01-500step \
  bash /content/agentic_rl/scripts/colab/train_colab.sh
```

**门禁**：`_turns1` 之外的正式全量评测若能从 67.2% 补到 ≥ 75%，说明病根主要是初值被 base 拖累，S3 可以降级为"锦上添花"；补不上再做 S3。

### S3 冷启动 SFT（只在 S2 补不上差距时做）

```bash
# 1) 用强模型 greedy 采正确轨迹（别用 T=0.9：Day 27 的老师比 greedy 弱，只涨 +1.1）
python scripts/build_sft_data.py --data data/processed/gsm8k_train.parquet \
  --model <strong_ckpt> --n 1 --temperature 0.0 --max-per-problem 1 \
  --out /root/results/strong_cot_gsm8k.jsonl

# 2) 合成 ReAct 轨迹（真实沙箱执行，答案仍判对才保留）
python scripts/synth_tool_traces.py --in /root/results/strong_cot_gsm8k.jsonl \
  --out /root/data/processed/sft_tool_coldstart.jsonl --max-calls 2 --direct-ratio 0.3

# 3) 转 verl SFT trainer 要的 parquet
python scripts/build_sft_parquet.py --inputs /root/data/processed/sft_tool_coldstart.jsonl \
  --out /root/data/processed/sft_tool_train.parquet

# 4) SFT（先 LoRA r=32 两 epoch，和 Day 27 同口径）
TRAIN=/root/data/processed/sft_tool_train.parquet OUT=/root/checkpoints/sft_tool_coldstart \
  bash configs/sft_lora_qwen3_1_7b.sh
```

**S3 的三个已知风险**

1. **系统提示可能不逐字一致**：合成数据用 `REACT_TOOL_SYSTEM_PROMPT`，但 RL 时工具 schema 由 chat template 的 `tools=` 注入。SFT 前后各打印一次渲染结果对比，不一致就先对齐再训。
2. **LoRA 可能学不会格式迁移**：Day 27 的 LoRA（r=32、2 epoch）只涨 +1.1。SFT 后先验"能否稳定输出 `tool_calls`"，不行就升全参 SFT。
3. **负样本比例会改变行为分布**：60.5% 是有可外包算式的题，其余自然落入 negative 池。若实测"不调工具"比例过高（选择性过强），把 `--direct-ratio` 从 0.3 降到 0.2。
