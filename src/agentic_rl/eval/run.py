"""评测主流程：题目 → prompt → 生成 → 判分 → 统计（Day 17）。

生成函数用参数注入（``generate``），这样同一套流程既能接 vLLM，也能接
“读一份现成回答”的假生成器——本地没有 GPU 也能把判分和统计测通。

为什么不直接写 ``vllm.LLM``：评测逻辑不该依赖 GPU。把生成隔离成一个
``list[str] -> list[list[str]]`` 的函数，Day 19 的 ReAct Agent 也能塞进同一个接口，
Day 20 之后换模型、换采样参数都不用改评测代码。

拼 prompt 也用 ``prompt_fn`` 注入：``evaluate`` 里只有「判分 + 统计 + 落盘」是不变的，
prompt 模板随 baseline 变（CoT / ReAct / SFT checkpoint 各有各的 chat template）。
这样 ``evaluate`` 不需要 tokenizer，本地测试传一个假函数就行，也不会出现
「两个平行列表对错了位」的问题。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from agentic_rl.eval.datasets import Problem
from agentic_rl.eval.metrics import Completion, EvalRecord, EvalSummary, summarize
from agentic_rl.rewards.answer import grade

PromptFn = Callable[[Problem], str]
# 生成器返回每条回答的 Completion（文本 + finish_reason）。允许直接返回 str，
# 方便本地用现成回答测试；缺 finish_reason 时就当作正常结束。
Generator = Callable[[Sequence[str]], list[list[Completion | str]]]


def evaluate(
    problems: Sequence[Problem],
    generate: Generator,
    *,
    prompt_fn: PromptFn,
    out_path: str | Path | None = None,
) -> tuple[list[EvalRecord], EvalSummary]:
    """跑一遍评测，返回 ``(records, summary)``。

    - ``prompt_fn`` 把一道题变成模型输入。真实评测传
      ``lambda p: build_prompt(tokenizer, p.question, p.dataset)``；不需要生成时
      （读现成回答）传 ``lambda p: p.question`` 即可。
    - ``generate`` 接收 prompt 列表，返回 ``responses[i]`` = 第 i 个 prompt 的 n 条回答；
      n=1 就是普通评测，n>1 用于 pass@k / 拒绝采样。
    - 判分用 Day 16 的 :func:`agentic_rl.rewards.answer.grade`，按数据集选抽取器。
    - ``out_path`` 给了就**边跑边写** jsonl：评测跑一半崩了，前面的结果不会丢。
    """
    prompts = [prompt_fn(problem) for problem in problems]

    responses = generate(prompts)
    if len(responses) != len(problems):
        raise ValueError(
            f"生成结果数量不对：{len(responses)} vs {len(problems)}"
        )

    records: list[EvalRecord] = []
    handle = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        handle = out_path.open("w", encoding="utf-8")

    try:
        for problem, samples in zip(problems, responses, strict=True):
            if not samples:
                samples = [""]
            for sample_idx, response in enumerate(samples):
                record = _grade_one(problem, _as_completion(response), sample_idx)
                records.append(record)
                if handle is not None:
                    handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
                    handle.flush()
    finally:
        if handle is not None:
            handle.close()

    return records, summarize(records)


def _as_completion(response: Completion | str) -> Completion:
    if isinstance(response, Completion):
        return response
    if isinstance(response, str):
        return Completion(text=response)
    raise TypeError(f"生成结果只能是 Completion 或 str，收到 {type(response)!r}")


def _grade_one(problem: Problem, completion: Completion, sample_idx: int) -> EvalRecord:
    """单条判分。空回答、截断、判分异常都记成 ``error``，不让一道题打断整个评测。

    区分三种「没答对」：

    - ``empty_response``：模型什么都没输出（一般是模板或采样出了问题）；
    - ``truncated``：撞到 ``max_tokens`` 且没抽出答案——是**没写完**，不是不会做，
      要看 ``max_response_tokens`` 和输出长度分布；
    - 其余：真的答错了，进案例分析。
    """
    base = {
        "question": problem.question,
        "gold": problem.gold,
        "response": completion.text,
        "id": problem.id,
        "sample_idx": sample_idx,
        "dataset": problem.dataset,
        "num_tool_calls": 0,
        "num_turns": 1,
        "finish_reason": completion.finish_reason,
    }
    if not completion.text.strip():
        return EvalRecord(correct=False, error="empty_response", **base)
    try:
        result = grade(completion.text, problem.gold, problem.dataset)
    except Exception as exc:  # 判分器不该崩，但崩了也要留下现场
        return EvalRecord(correct=False, error=f"{type(exc).__name__}: {exc}", **base)

    error = None
    if completion.finish_reason == "length" and result.pred.normalized is None:
        error = "truncated"
    return EvalRecord(correct=result.correct, error=error, **base)
