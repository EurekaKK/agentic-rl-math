"""vLLM 批量生成（Day 17）。

本地没有 vLLM，所以 ``import vllm`` 一律放在函数内部，保证这个模块在 Mac 上也能导入、
单元测试能跑。

两个要点：

1. **采样参数和 rollout 一致**：``config.py`` 里的 temperature / top_p / top_k /
   max_tokens 同时给评测和 GRPO rollout 用。评测时换了采样参数，baseline 之间就不可比。
2. **``n>1`` 复用同一个 prompt**：一次生成多条，用于 pass@k 和 Day 26 的拒绝采样，
   比循环调 ``generate`` 快得多（vLLM 会把同一个 prompt 的 n 条请求一起调度）。
"""

from __future__ import annotations

from collections.abc import Sequence

from agentic_rl.eval.metrics import Completion
from agentic_rl.config import (
    ENABLE_THINKING,
    MAX_RESPONSE_TOKENS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
)
from agentic_rl.prompts import COT_SYSTEM_PROMPT


def build_prompt(
    tokenizer,
    question: str,
    dataset: str = "gsm8k",
    *,
    system_prompt: str = COT_SYSTEM_PROMPT,
) -> str:
    """把题目套进 chat template，返回字符串 prompt。

    - 用 ``add_generation_prompt=True`` 让模板补上 ``<|im_start|>assistant``；
    - Qwen3 要显式 ``enable_thinking=False``（见 ``config.ENABLE_THINKING``），
      否则默认走 thinking 模式，答案长度和 baseline 都不可比；
    - 别的 tokenizer 模板不认这个参数会抛 ``TypeError``，这时退化成不传。
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=ENABLE_THINKING, **kwargs
        )
    except TypeError:
        # 非 Qwen3 模板（比如 Qwen2.5）没有 enable_thinking 参数。
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate_batch(
    prompts: Sequence[str],
    *,
    model: str,
    llm=None,
    max_tokens: int = MAX_RESPONSE_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    top_k: int = TOP_K,
    n: int = 1,
    seed: int | None = None,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    dtype: str = "bfloat16",
) -> list[list[Completion]]:
    """用 vLLM 批量生成，返回每个 prompt 的 ``n`` 条回答。

    ``llm`` 可以传入已经构造好的 ``vllm.LLM``，避免评测多个数据集时反复加载权重
    （1.7B 加载一次也要十几秒）。不传就按 ``model`` 现场构造。

    返回 :class:`~agentic_rl.eval.metrics.Completion` 而不是纯字符串，是为了带上
    ``finish_reason``：``length`` 说明撞到 ``max_tokens`` 被截断，这种「没写完」
    要和「答错了」分开统计。

    ``dtype`` 默认 bf16（与主实验一致），但 T4 这类 Turing 卡**不支持 bf16**：
    vLLM 会报「Bfloat16 is only supported on GPUs with compute capability of at least 8.0」，
    所以评测入口必须能显式传 ``float16``（2026-11-23 在 T4 上实测）。
    """
    import os

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams

    if llm is None:
        llm = LLM(
            model=model,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )

    sampling = SamplingParams(
        n=n,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(list(prompts), sampling)
    return [
        [
            Completion(
                text=completion.text,
                finish_reason=completion.finish_reason,
                num_tokens=len(completion.token_ids),
            )
            for completion in out.outputs
        ]
        for out in outputs
    ]
