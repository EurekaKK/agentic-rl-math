#!/usr/bin/env python3
"""生成 2026-11-07 那 24 小时实验的可视化 HTML 报告。

数据来自：
  results/day24_grpo/   主训练（400 步）的日志、曲线、评测
  results/day25_kl01/   续跑实验（kl_coef=0.01，100 步）的日志、曲线、评测

图片全部 base64 内嵌，输出是单个 HTML，可以直接发给别人看。
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "report_2026-11-07.html"

# ---- 结果数字（来自 sweep / final_*.log，见 notes/day24.md、day25.md）----
METHODS = [
    ("Zero-shot CoT", 78.2, 58.2, "baseline 0"),
    ("Prompt ReAct", 56.0, None, "baseline 1"),
    ("GRPO 400 步", 82.5, 62.2, "kl_coef=0.001"),
    ("GRPO 续跑 100 步", 83.2, 62.6, "kl_coef=0.01, T=0.7"),
    ("LoRA SFT（RFT）", 79.3, 59.0, "baseline 3"),
]
SWEEP = [
    ("base", 0, 78.5),
    ("step150", 150, 83.5),
    ("step350", 350, 80.5),
    ("step400", 400, 79.0),
]
KL_SWEEP = [("step50", 50, 82.0), ("step100", 100, 80.5)]
TRAIN_METRICS = [
    ("reward（训练 T=1.0）", "0.319", "0.325", "走平"),
    ("回答长度", "446", "439", "稳定"),
    ("KL（进 loss）", "0.0009", "0.058", "持续上升"),
    ("策略熵", "0.165", "0.045", "塌缩"),
    ("梯度范数", "0.24", "0.38", "缓升"),
    ("每步耗时", "137 s", "127 s", "稳定"),
]
PITFALLS = [
    ("apt 包名", "`aria2c` 不存在", "改成 `aria2`"),
    ("uv 卡死", "`uv sync` 从 pypi.org 取元数据，国内挂住", "用 verl 锁定版本从阿里云装"),
    ("打包漏文件", "`tar --exclude=data` 把 `src/.../data` 也排除了", "改用显式文件清单"),
    ("缺依赖", "`orjson`、`transfer_queue` 没有", "pip 补装；TransferQueue 从 GitHub 装"),
    ("注意力后端", "默认 FlashAttention2 未安装", "`attn_implementation=sdpa`"),
    ("并行度", "TP=2 但只有 1 张卡", "`TP=1`"),
    ("内存 OOM", "47GB 内存下 Ray 杀 worker", "关 Ray 监控 + batch 64→32 + workers 0"),
    ("ref 慢", "ref logprob 317 s/步", "开 dynamic bsz，降到 19 s"),
    ("续跑", "冒烟 checkpoint 被当续跑点", "冒烟用独立目录，正式训练写死步数"),
]
DELIVERABLES = [
    ("训练脚本", "`configs/grpo_reasoning_qwen3_1_7b.sh`", "一条命令启动 GRPO"),
    ("云端会话", "`scripts/cloud/`", "setup / baselines / train / eval_sweep"),
    ("曲线分析", "`scripts/plot_training.py`", "日志 → 6 张曲线 + 前后对比"),
    ("SFT 数据", "`results/day24_grpo/sft_*.jsonl`", "6228 条（GSM8K 3598 + MATH 2630）"),
    ("LoRA SFT", "`configs/sft_lora_qwen3_1_7b.sh`", "baseline 3，45 分钟跑完"),
    ("笔记", "`notes/day24.md`、`day25.md`、`day27.md`", "配置、踩坑、曲线、结论"),
]


def b64(figure) -> str:
    """matplotlib figure → base64 PNG data URI。"""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def file_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def comparison_chart() -> str:
    """四种方法在 GSM8K / MATH 上的对比柱状图。"""
    figure, axis = plt.subplots(figsize=(9, 4.2))
    names = [m[0] for m in METHODS]
    gsm = [m[1] for m in METHODS]
    math_vals = [m[2] if m[2] is not None else 0 for m in METHODS]
    import numpy as np

    positions = np.arange(len(names))
    axis.bar(positions - 0.2, gsm, width=0.38, label="GSM8K test", color="#4c72b0")
    axis.bar(positions + 0.2, math_vals, width=0.38, label="MATH-500", color="#dd8452")
    for index, value in enumerate(gsm):
        axis.text(index - 0.2, value + 1, f"{value:.1f}", ha="center", fontsize=9)
    for index, value in enumerate(math_vals):
        if value:
            axis.text(index + 0.2, value + 1, f"{value:.1f}", ha="center", fontsize=9)
    axis.set_xticks(positions)
    axis.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=9)
    axis.set_ylim(0, 100)
    axis.set_ylabel("accuracy (%)")
    axis.set_title("accuracy by method")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    return b64(figure)


def sweep_chart() -> str:
    """checkpoint 200 题子集的准确率 vs 步数。"""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, data, title in (
        (axes[0], SWEEP, "main run (kl_coef=0.001)"),
        (axes[1], KL_SWEEP, "continuation (kl_coef=0.01)"),
    ):
        steps = [d[1] for d in data]
        accs = [d[2] for d in data]
        axis.plot(steps, accs, marker="o", color="#4c72b0")
        for step, acc in zip(steps, accs):
            axis.annotate(f"{acc:.1f}%", (step, acc), textcoords="offset points",
                          xytext=(0, 8), ha="center", fontsize=9)
        axis.axhline(78.5, linestyle="--", color="gray", linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("step")
        axis.grid(alpha=0.3)
        axis.set_ylim(74, 87)
    axes[0].set_ylabel("GSM8K first-200 accuracy (%)")
    axes[0].text(320, 79.2, "base 78.5%", fontsize=8, color="gray")
    figure.suptitle("checkpoint sweep (200-problem subset: debugging only)", fontsize=10)
    return b64(figure)


def build() -> None:
    curves_main = file_uri(ROOT / "results/day24_grpo/curves.png")
    curves_kl = file_uri(ROOT / "results/day25_kl01/curves.png")
    comparison = comparison_chart()
    sweep = sweep_chart()

    methods_rows = "\n".join(
        f"<tr><td>{name}</td><td>{gsm:.1f}%</td>"
        f"<td>{f'{math:.1f}%' if math else '–'}</td><td class='muted'>{note}</td></tr>"
        for name, gsm, math, note in METHODS
    )
    metric_rows = "\n".join(
        f"<tr><td>{name}</td><td>{head}</td><td>{tail}</td><td class='muted'>{note}</td></tr>"
        for name, head, tail, note in TRAIN_METRICS
    )
    pitfall_rows = "\n".join(
        f"<tr><td>{stage}</td><td class='mono'>{problem}</td><td>{fix}</td></tr>"
        for stage, problem, fix in PITFALLS
    )
    deliverable_rows = "\n".join(
        f"<tr><td>{name}</td><td class='mono'>{path}</td><td class='muted'>{note}</td></tr>"
        for name, path, note in DELIVERABLES
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>24 小时 GRPO 实验报告 · 2026-11-07</title>
<style>
  :root {{
    --bg: #f6f7fb; --card: #ffffff; --ink: #1f2430; --muted: #6b7280;
    --line: #e5e7eb; --accent: #4c72b0; --good: #2f855a; --warn: #b7791f;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink);
         font-family: -apple-system, "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
         line-height: 1.65; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 40px 24px 80px; }}
  header {{ margin-bottom: 28px; }}
  h1 {{ font-size: 30px; margin: 0 0 8px; letter-spacing: -.5px; }}
  .sub {{ color: var(--muted); font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
           gap: 14px; margin: 26px 0 34px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px;
          padding: 18px 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
  .kpi .label {{ font-size: 13px; color: var(--muted); }}
  .kpi .value {{ font-size: 30px; font-weight: 650; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi .delta {{ font-size: 13px; color: var(--good); margin-top: 2px; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px;
             padding: 26px 28px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
  h2 {{ font-size: 19px; margin: 0 0 14px; }}
  h3 {{ font-size: 15px; margin: 22px 0 8px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); }}
  th {{ font-size: 12.5px; color: var(--muted); font-weight: 600; text-transform: uppercase;
        letter-spacing: .04em; }}
  tr:last-child td {{ border-bottom: none; }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }}
  img {{ width: 100%; border-radius: 10px; border: 1px solid var(--line); margin-top: 6px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 820px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .callout {{ border-left: 3px solid var(--accent); background: #f2f6fc;
              padding: 12px 16px; border-radius: 0 10px 10px 0; margin: 14px 0; font-size: 14px; }}
  .callout.warn {{ border-color: var(--warn); background: #fdf8ef; }}
  ul {{ margin: 8px 0; padding-left: 20px; }}
  li {{ margin: 4px 0; }}
  .timeline td:first-child {{ white-space: nowrap; color: var(--muted); font-variant-numeric: tabular-nums; }}
  footer {{ color: var(--muted); font-size: 13px; text-align: center; margin-top: 30px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>GRPO 24 小时实验报告</h1>
    <div class="sub">Qwen3-1.7B · GSM8K + MATH · A100 80G · 2026-11-06 23:19 → 11-07 23:19</div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="label">GSM8K test</div><div class="value">83.2%</div>
      <div class="delta">base 78.2% → +5.0</div></div>
    <div class="kpi"><div class="label">MATH-500</div><div class="value">62.6%</div>
      <div class="delta">base 58.2% → +4.4</div></div>
    <div class="kpi"><div class="label">训练步数</div><div class="value">500</div>
      <div class="delta">400 + 续跑 100</div></div>
    <div class="kpi"><div class="label">花费</div><div class="value">¥192</div>
      <div class="delta">24h × ¥8/h</div></div>
  </div>

  <section>
    <h2>一、结论先说</h2>
    <div class="callout"><strong>纯推理 GRPO 有效，但幅度有限</strong>：在 1.7B 上，GSM8K +5.0 点、MATH-500 +4.4 点。
      更大的价值在两侧：<strong>prompt Agent 用工具反而比 zero-shot CoT 低 22 点</strong>（56.0% vs 78.2%），
      这正是后面「带工具 RL」要解决的；以及踩清了 verl 在单卡、48GB 内存、国内网络下的完整配置。</div>
    <img src="{comparison}" alt="methods comparison">
    <table>
      <thead><tr><th>方法</th><th>GSM8K</th><th>MATH-500</th><th>说明</th></tr></thead>
      <tbody>{methods_rows}</tbody>
    </table>
    <div class="callout warn">评测口径：GSM8K 1319 题全量、MATH-500 500 题全量，greedy 解码（T=0）。
      小样本子集（前 200 题）只用来排查 bug，不用于报数——这次两种口径给出过完全相反的结论。</div>
  </section>

  <section>
    <h2>二、时间线（24 小时）</h2>
    <table class="timeline">
      <tr><td>23:19</td><td>开机，装环境（apt + torch 2.11.0+cu130 + vLLM 0.24 + verl v0.9.1）</td></tr>
      <tr><td>00:26</td><td>数据生成完成：GSM8K train 7473 + MATH train 7436</td></tr>
      <tr><td>00:29</td><td>baseline 0 · GSM8K = 78.2%</td></tr>
      <tr><td>00:30–00:44</td><td>baseline 0 · MATH-500 = 58.2%；ReAct 20 题验证工具调用 1.05 次/题</td></tr>
      <tr><td>00:44</td><td>baseline 1 · ReAct 全量 = 56.0%（工具 0.81 次/题）</td></tr>
      <tr><td>01:47–02:14</td><td>GRPO 冒烟调参：修 sdpa、TP=1、Ray OOM、ref logprob 从 317s 降到 19s</td></tr>
      <tr><td>02:14–16:22</td><td><strong>正式训练 400 步</strong>，14h03m，约 130 s/步</td></tr>
      <tr><td>16:22–17:00</td><td>checkpoint 合并（FSDP→HF）+ sweep + 全量评测 + 拒绝采样</td></tr>
      <tr><td>17:41–21:35</td><td><strong>续跑实验 100 步</strong>（kl_coef 0.01、T=0.7）</td></tr>
      <tr><td>21:50</td><td>续跑结果：GSM8K 83.2%、MATH 62.6%</td></tr>
    </table>
  </section>

  <section>
    <h2>三、训练曲线</h2>
    <h3>主训练（400 步，kl_coef=0.001）</h3>
    <img src="{curves_main}" alt="main run curves">
    <table>
      <thead><tr><th>指标</th><th>前 20 步</th><th>后 20 步</th><th>判断</th></tr></thead>
      <tbody>{metric_rows}</tbody>
    </table>
    <div class="callout"><strong>最重要的教训：训练 reward 不能直接看。</strong>
      训练时用 verl 默认的 <code>temperature=1.0</code> 采样，reward 全程在 0.30 附近走平；
      但 greedy 评测却涨了 5 个点。指标口径不一致，是这次第一个大坑。</div>

    <h3>续跑实验（100 步，kl_coef=0.01、T=0.7）</h3>
    <img src="{curves_kl}" alt="kl experiment curves">
    <div class="callout">熵从 0.031 回升到 0.045：<strong>把 KL 系数从 0.001 提到 0.01 能托住探索</strong>；
      同时成绩继续涨（82.5 → 83.2），说明 400 步还没到上限。</div>
  </section>

  <section>
    <h2>四、checkpoint 评测</h2>
    <img src="{sweep}" alt="checkpoint sweep">
    <table>
      <thead><tr><th>checkpoint</th><th>GSM8K 前 200 题</th><th>GSM8K 全量</th><th>MATH-500</th></tr></thead>
      <tbody>
        <tr><td>base</td><td>78.5%</td><td>78.2%</td><td>58.2%</td></tr>
        <tr><td>step 150</td><td><strong>83.5%</strong></td><td>81.1%</td><td>61.4%</td></tr>
        <tr><td>step 400</td><td>79.0%</td><td>82.5%</td><td>62.2%</td></tr>
        <tr><td>+100 步（kl 0.01）</td><td>80.5%</td><td><strong>83.2%</strong></td><td><strong>62.6%</strong></td></tr>
      </tbody>
    </table>
    <div class="callout warn">200 题子集说 step150 最好，全量说 step400 最好——<strong>小样本评测会骗人</strong>。
      GSM8K test 前 200 条的难度分布和整体不同，这就是为什么报数只能用全量。</div>
  </section>

  <section>
    <h2>五、附：GRPO 模型再跑 ReAct（意外的发现）</h2>
    <p>把训练好的模型（从没用过工具）放回 prompt Agent 里，和基座对比：</p>
    <table>
      <thead><tr><th>模型</th><th>准确率</th><th>工具调用/题</th><th>平均轮数</th></tr></thead>
      <tbody>
        <tr><td>base + ReAct</td><td>56.0%（1319 题）</td><td>0.81</td><td>1.80</td></tr>
        <tr><td><strong>GRPO + ReAct</strong></td><td><strong>76.5%</strong>（200 题）</td><td><strong>0.30</strong></td><td><strong>1.30</strong></td></tr>
      </tbody>
    </table>
    <div class="callout warn"><strong>纯推理 RL 让模型更不愿意用工具</strong>：工具调用从 0.81 次/题掉到 0.30 次/题。
      它学会了"直接算就够了"，而模型本身变强以后，prompt Agent 的成绩也从 56% 涨到 76.5%。
      结论：<strong>工具能力不会从纯推理 RL 里自然长出来，必须专门训</strong>——这正是 Day 28 之后要做的事。</div>
  </section>

  <section>
    <h2>六、附：自采样 SFT 为什么只涨 1 点</h2>
    <p>把同一批拒绝采样数据（6228 条）拿去做 LoRA SFT（rank 32、2 epoch、45 分钟），结果：</p>
    <table>
      <thead><tr><th>评测</th><th>base</th><th>LoRA SFT</th><th>GRPO</th></tr></thead>
      <tbody>
        <tr><td>GSM8K test（1319）</td><td>78.2%</td><td><strong>79.3%（+1.1）</strong></td><td>83.2%（+5.0）</td></tr>
        <tr><td>MATH-500（500）</td><td>58.2%</td><td><strong>59.0%（+0.8）</strong></td><td>62.6%（+4.4）</td></tr>
      </tbody>
    </table>
    <div class="callout"><strong>自采样 SFT 没有逼近 pass@k。</strong>预期是"采样 4 次总能碰到正确答案，学会就该往上走"，
      实际只涨 1 个点。四个原因：<br>
      ① 数据用 T=0.9 采样、评测是 greedy，学到的分布比自己的 greedy 还差（每题平均只有 1.8 条正确答案）；<br>
      ② LoRA rank 32 + 2 epoch，容量和步数都小（GRPO 是全参 400 步）；<br>
      ③ 6228 条数据窄，没有难度分层；<br>
      ④ 只迭代了一轮，STaR 类方法要多轮才能见效。
    </div>
    <div class="callout warn"><strong>结论：同数据预算下，在线 RL 明显优于离线模仿</strong>（+5.0 vs +1.1）。
      要突破这个天花板只有两条路：换更强的 teacher 做蒸馏，或者多轮迭代 + 更严格的筛选（短解优先、难度加权）。</div>
  </section>

  <section>
    <h2>七、踩过的九个坑</h2>
    <table>
      <thead><tr><th>环节</th><th>问题</th><th>解法</th></tr></thead>
      <tbody>{pitfall_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>八、产出</h2>
    <table>
      <thead><tr><th>内容</th><th>路径</th><th>说明</th></tr></thead>
      <tbody>{deliverable_rows}</tbody>
    </table>
    <div class="callout">SFT 数据：GSM8K 2000 题 × 4 采样保留 3598 条、MATH 1500 题 × 4 保留 2630 条，
      合计 <strong>6228 条</strong>，可直接用于 Day 27 的 LoRA SFT 对比。</div>
  </section>

  <section>
    <h2>九、下一步</h2>
    <ul>
      <li><strong>Day 27</strong>：LoRA SFT（基线 3），用这批 6228 条拒绝采样数据，约 8 小时 GPU。</li>
      <li><strong>Day 28–31</strong>：读 verl 的多轮工具调用，接 Day 18 的沙箱；重点是 <strong>工具返回的 token 不参与 loss</strong>。</li>
      <li><strong>调参方向</strong>：`kl_loss_coef=0.01`、`temperature=0.7`、`train_batch_size` 32→64、训练中每 50 步验证一次。</li>
      <li><strong>要回答的问题</strong>：带工具 RL 能不能把 GSM8K 从 83% 拉到 90% 以上，MATH 能不能明显提升。</li>
    </ul>
  </section>

  <footer>数据来源：results/day24_grpo/、results/day25_kl01/ ｜ 图由 scripts/plot_training.py、scripts/make_report.py 生成</footer>
</div>
</body>
</html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"报告已生成：{OUT}（{OUT.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    build()
