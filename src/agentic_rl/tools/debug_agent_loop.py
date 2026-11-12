"""冒烟用的 agent loop：包一层 ``ToolAgentLoop``，把 mask 结构打进日志（Day 31）。

只在冒烟时用。注册名是 ``tool_agent_debug``，通过
``actor_rollout_ref.rollout.agent.agent_loop_config_path`` 指向
``configs/tools/agent_loop_debug.yaml`` 生效；正式训练切回 ``tool_agent``。

环境变量：

- ``MASK_DEBUG_SAMPLES``：最多打印几条轨迹（默认 4，每个 worker 各自计数）；
- ``MASK_DEBUG_CHARS``：每段文本截到多少字符（默认 200）。

不改 verl 源码，也不影响 mask 本身 —— 只读 ``AgentLoopOutput``。
"""

from __future__ import annotations

import os

from verl.experimental.agent_loop.agent_loop import register
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.utils.rollout_trace import rollout_trace_op

from agentic_rl.tools.mask_report import format_mask_report


@register("tool_agent_debug")
class MaskDebugToolAgentLoop(ToolAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.debug_samples = int(os.getenv("MASK_DEBUG_SAMPLES", "4"))
        self.debug_chars = int(os.getenv("MASK_DEBUG_CHARS", "200"))
        self.debug_printed = 0

    @rollout_trace_op
    async def run(self, sampling_params, priority: int = 0, **kwargs):
        output = await super().run(sampling_params, priority=priority, **kwargs)
        if self.debug_printed < self.debug_samples:
            self.debug_printed += 1
            report = format_mask_report(
                output.response_ids,
                output.response_mask,
                lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False),
                index=self.debug_printed,
                # verl 的这个指标是「工具执行耗时（秒）」，不是调用次数
                tools_called=output.metrics.tool_calls > 0,
                tool_time=output.metrics.tool_calls,
                num_turns=output.num_turns,
                max_chars=self.debug_chars,
            )
            print(report, flush=True)
        return output
