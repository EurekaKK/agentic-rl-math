"""verl reward function 适配层（Day 23 实现）。

verl 的 reward function 签名是固定的一小段接口，数据里的 ``reward_model.ground_truth``
和 ``data_source`` 会传进来。这里只做适配，真正的判分逻辑在 :mod:`agentic_rl.rewards.answer`。

Day 23 还要决定：
- 纯推理 GRPO：reward = 答案正确（0/1）
- 带工具 GRPO：reward = 答案正确 + 很小的格式分 + 可选的工具调用奖励（Day 34 消融）
"""

from __future__ import annotations

import os
from typing import Any

from agentic_rl.agent.parse import extract_tool_outcomes
from agentic_rl.config import (
    REWARD_CORRECT_WEIGHT,
    REWARD_FORMAT_WEIGHT,
    REWARD_TOOL_WEIGHT,
)
from agentic_rl.rewards.answer import grade
from agentic_rl.rewards.format import format_reward


def _task_family(text: str) -> str:
    """按题面特征判断算术类型，用于选择性调用奖励。

    只认题面本身，不看模型回答——否则模型可以通过「假装在算」来骗奖励。
    注意：先去掉 XML 标签（<observation>、</observation> 等），
    否则闭合标签里的 "/" 会被误判成除法（2026-11-24 实测）。
    """
    import re
    text = re.sub(r"<[^>]+>", "", text)
    lower = text.lower()
    if "mod " in lower and ("^" in lower or "pow" in lower):
        return "mod_pow"
    if "iterate" in lower or "recurs" in lower or "x_{" in lower or "x_0" in lower:
        return "iterate"
    if " + " in text and text.count("+") >= 5:
        return "long_sum"
    if "÷" in text or "/" in text:
        return "big_div"
    if "×" in text or "*" in text:
        return "big_mul"
    return "unknown"


_DEBUG_PRINTED = False

# 探针（2026-11-25）：设 AGENTIC_RL_REWARD_PROBE=<路径> 时，模块加载即落一行，
# 用来确认奖励到底在哪个进程、带着哪套环境变量跑。不设就完全不产生副作用。
_probe_path = os.environ.get("AGENTIC_RL_REWARD_PROBE")
if _probe_path:
    try:
        with open(_probe_path, "a", encoding="utf-8") as _fh:
            _fh.write(
                f"import pid={os.getpid()} "
                f"sel={os.environ.get('AGENTIC_RL_SELECTIVE_REWARD_WEIGHT')!r} "
                f"tool={os.environ.get('AGENTIC_RL_TOOL_REWARD_WEIGHT')!r}\n"
            )
    except OSError:
        pass


def _env_float(name: str, default: str) -> float:
    """读环境变量成 float，容忍启动脚本多包的一层引号（\\"0.2\\"）。"""
    raw = (os.environ.get(name, default) or default).strip().strip("'\"")
    try:
        return float(raw)
    except ValueError:
        return float(default)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, Any]:
    """verl 的 reward function 入口。

    签名固定成 verl ``NaiveRewardManager`` 调用它的方式（``naive.py:130``）：
    四个关键字参数，返回 float 或 dict。这里返回 dict：

    - ``score``：真正参与训练，``1.0 × 答对 + 0.1 × 格式对 + w_tool × 成功调工具``；
    - ``acc`` / ``format`` / ``tool_used``：写进 ``reward_extra_info``，
      方便在训练日志里分开观察准确率、格式率与工具调用率是否出现 reward hacking。

    判分复用 Day 16 的 :func:`agentic_rl.rewards.answer.grade`，和评测完全同一套，
    所以不会出现“训练判对、评测判错”的偏差。
    """
    dataset = "math" if "math" in (data_source or "").lower() else "gsm8k"
    result = grade(solution_str, ground_truth, dataset)
    # 多个不同答案算歧义：宁可判错，也不给格式分（否则“多写几个答案”能被奖励）
    fmt = 0.0 if result.ambiguous else format_reward(solution_str)
    # 注意：verl 的 NaiveRewardManager 只传纯文本 solution_str（不含 role:tool 消息），
    # 所以 extract_tool_outcomes 只认 <observation> 会漏掉「模型写了 <tool_call> 但没执行」的情况。
    # 这里分开两个信号：
    #   tool_used     = 真实执行成功（exit_code=0），用于「用对了」的奖励
    #   has_tool_call = 写了 <tool_call>（不管是否执行），用于「尝试调了」的选择性奖励
    outcomes = extract_tool_outcomes(solution_str)
    tool_used = 1.0 if any(outcomes) else 0.0
    # 注意：solution_str = prompt_str + response_str，其中 prompt_str 包含工具说明（<tools> 标签），
    # 而 <tool_call> 可能出现在 prompt 里（工具说明）或 response 里（实际调用）。
    # 这里用**不在 <tools> 标签内的 <tool_call>** 作为「实际调用」的信号。
    import re
    # 去掉 <tools>...</tools> 里的内容（工具说明），只保留模型实际输出
    cleaned = re.sub(r"<tools>.*?</tools>", "", solution_str, flags=re.DOTALL)
    has_tool_call = "<tool_call>" in cleaned
    # 每次调用时读环境变量，方便 Day 34 消融在启动脚本/单测里动态开关
    tool_weight = _env_float("AGENTIC_RL_TOOL_REWARD_WEIGHT", str(REWARD_TOOL_WEIGHT))

    # 选择性调用奖励（2026-11-24）：E1 数据显示 RL 把「少调工具」学过头，
    # 在算术密集任务上反而不调。这里按题目类型给信号：
    #   该调（多步算术）：调了 +w_selective，没调 −w_selective
    #   不该调（一步/简单）：调了 −w_selective×ratio，没调 0
    # 开关：AGENTIC_RL_SELECTIVE_REWARD_WEIGHT（默认 0.0，主实验不开）
    # E8（2026-11-26）：ratio 默认 0.25（= 原来的 w/4）。Day 41 实测「−0.05 相对
    # +1.0 可忽略，easy/big_mul 调用率仍 1.00」，把 AGENTIC_RL_SELECTIVE_PENALTY_RATIO
    # 设为 1.0 即对称惩罚（不该调扣满 w），用来看过度调用能不能被压下去。
    selective_weight = _env_float("AGENTIC_RL_SELECTIVE_REWARD_WEIGHT", "0.0")
    penalty_ratio = _env_float("AGENTIC_RL_SELECTIVE_PENALTY_RATIO", "0.25")
    call_cost = _env_float("AGENTIC_RL_CALL_COST", "0.0")
    global _DEBUG_PRINTED
    if not _DEBUG_PRINTED and os.environ.get("AGENTIC_RL_REWARD_DEBUG") == "1":
        _DEBUG_PRINTED = True
        # Ray actor 的 stderr 不会进训练主日志（写到 /tmp/ray/session_*/logs），
        # 所以这里直接落一个文件，保证能读到 worker 里真实的生效权重。
        _dbg_path = os.environ.get("AGENTIC_RL_REWARD_DEBUG_FILE", "/tmp/reward_debug.txt")
        try:
            with open(_dbg_path, "a", encoding="utf-8") as fh:
                fh.write(
                    f"pid={os.getpid()} tool_w={tool_weight} selective_w={selective_weight} "
                    f"penalty_ratio={penalty_ratio} call_cost={call_cost} "
                    f"raw_sel={os.environ.get('AGENTIC_RL_SELECTIVE_REWARD_WEIGHT')!r} "
                    f"raw_cost={os.environ.get('AGENTIC_RL_CALL_COST')!r}\n"
                )
        except OSError:
            pass
    selective_bonus = 0.0
    if selective_weight > 0:
        # 任务类型从 extra_info 读（数据生成时写入），不从 solution_str 猜——
        # 模型回答里可能提到「mod」或「×」但那是它在描述，不是题目类型。
        # 注意：verl 的 dump 不保存 extra_info，所以 task_family 必须从 solution_str 里提取。
        # 规则：看模型回答里有没有多步算术的**实际计算**（不是题目描述）。
        # 类别必须从**题目**判，不能从模型输出判：模型自己写的 python 代码里有 "/" 和 "*"，
        # 会把 4 位数乘法误判成 big_div（2026-11-25 实测：128 条 dump 里 60 条被误判）。
        info = extra_info or {}
        fam = info.get("task_family") or _task_family(str(info.get("question", ""))) or _task_family(solution_str)
        if fam in ("big_div", "long_sum", "mod_pow", "iterate"):
            selective_bonus = selective_weight if has_tool_call else -selective_weight
        elif fam in ("big_mul", "easy"):
            selective_bonus = -selective_weight * penalty_ratio if has_tool_call else 0.0

    # E-cost（2026-12-02）：让**调用本身带成本**，与家族无关。
    #
    # 为什么需要它：三档「按家族罚错」的惩罚（0.05 / 0.20 / 1.00）都没能让 easy 的调用率下降——
    # 因为多调一次的代价是确定的小损失，少调一次的代价是可能的**大**损失（答错 −1.0），
    # 只要调用能提高答对概率，全调就是最优解。改法是把「调用」变成有价格的商品：
    #   score = ... − δ × 实际执行次数
    # 这样模型要权衡的是「这次调用值不值 δ」，而不是「被不被罚」。
    n_calls = float(len(outcomes))
    cost_penalty = -call_cost * n_calls if call_cost > 0 else 0.0

    return {
        "score": (
            REWARD_CORRECT_WEIGHT * float(result.correct)
            + REWARD_FORMAT_WEIGHT * fmt
            + tool_weight * tool_used
            + selective_bonus
            + cost_penalty
        ),
        "acc": float(result.correct),
        "format": fmt,
        "ambiguous": float(result.ambiguous),
        "tool_used": tool_used,
        "tool_calls_obs": float(len(outcomes)),
        "tool_successes": float(sum(outcomes)),
        "has_tool_call": float(has_tool_call),
        "selective_bonus": selective_bonus,
        "call_cost": cost_penalty,
        "n_calls": n_calls,
    }
