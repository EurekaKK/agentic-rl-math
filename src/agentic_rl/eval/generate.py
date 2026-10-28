"""vLLM 批量生成（Day 17 实现，只在云 GPU 上跑）。

本地没有 vLLM，所以 ``import vllm`` 要放在函数内部，保证这个模块在 Mac 上也能导入。
"""

from __future__ import annotations

from collections.abc import Sequence


def generate_batch(
    prompts: Sequence[str],
    *,
    model: str,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.8,
    n: int = 1,
) -> list[list[str]]:
    """用 vLLM 批量生成，返回每个 prompt 的 ``n`` 条回答。

    Day 17 要确认：
    - 直接用 ``vllm.LLM.generate``，不要自己写 batch 循环；
    - 采样参数和 verl rollout 一致；
    - ``n>1`` 时用同一个 prompt 采样多条，用于 pass@k 或拒绝采样；
    - 生成结果立刻落盘，评测脚本崩了不用重跑。
    """
    raise NotImplementedError("Day 17：实现 generate_batch")


def build_prompt(tokenizer, question: str, dataset: str) -> str:
    """把题目套进 chat template，返回字符串 prompt。

    Qwen3 非思考模式要显式传 ``enable_thinking=False``；system prompt 用
    :data:`agentic_rl.prompts.COT_SYSTEM_PROMPT`。Day 17 实现。
    """
    raise NotImplementedError("Day 17：实现 build_prompt")
