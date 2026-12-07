"""双教师在策略蒸馏（MOPD, Multi-Teacher On-Policy Distillation）核心模块。

借鉴 MiniMax M4 技术报告的「先扩后收（Scale-Out-Then-Scale-In）」后训练范式：
此前我们已在 1.7B 上通过分领域/分吸引子 GRPO 训出两个互补专家：
- ``T_math``（``cotfirst_d005``，``cot_first`` prompt）：GSM8K 77.9% / MATH 60.4% / easy 0% 调用；
- ``T_tool``（``ecost_d05``，``default`` prompt）：``musttool`` 算术难题 97.0%。

核心机制：
1. **On-Policy Rollout**：学生模型统一使用 ``cot_first`` 接口自己与真实 Python 沙箱交互，
   彻底避开离线老师轨迹 SFT（``S3-teacher``）的分布偏移问题；
2. **Prompt-Decoupled Teacher Scoring（跨 Prompt 逐 token 对齐）**：
   学生与教师的 system prompt 长度不同，但后续多轮轨迹 ``response_ids`` 与 ``response_mask``
   （assistant=1，``<tool_response>`` 观察段=0）完全共享；拼上各自 prompt 前缀后，
   仅对 ``response_mask == 1`` 的监督位置做 1-to-1 逐 token 分布对齐；
3. **Chunked Full-Vocab Distillation（分块精确词表蒸馏）**：
   按 chunk 过学生与教师的 ``lm_head`` 计算精确的 Forward KL / Reverse KL / JSD，
   既避免了 ``(B, T, 151936)`` 全 logits 显存爆炸，又能在学生尚未探索出 ``<tool_call>`` 时
   通过教师词表分布一步拉起关键动作 token 的概率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

TOOL_TEACHER_FAMILIES = frozenset({"big_div", "long_sum", "mod_pow", "iterate"})

DistillMode = Literal["forward", "reverse", "jsd"]


def route_teacher(dataset: str, task_family: str | None = None) -> Literal["tool", "math"]:
    """按样本来源与算术家族将轨迹路由到对应的领域教师。

    - ``musttool`` 里的 4 个多步算术难题（``big_div / long_sum / mod_pow / iterate``）
      路由给算术工具专家 ``T_tool``（``ecost_d05``）；
    - GSM8K、MATH 以及 ``musttool`` 里的 ``easy``、``big_mul``（心算/低调用最优）
      路由给推理专家 ``T_math``（``cotfirst_d005``）。
    """
    fam = (task_family or "").strip().lower()
    if fam in TOOL_TEACHER_FAMILIES:
        return "tool"
    return "math"


@dataclass(frozen=True)
class AlignedTrajectory:
    """跨 Prompt 对齐后的单条 on-policy 多轮轨迹张量规格。

    关键不变量：
    - ``student_input_ids = student_prompt_ids + response_ids``
    - ``teacher_input_ids = teacher_prompt_ids + response_ids``
    - 对任意位置 ``i``（``0 <= i < len(response_ids)``），预测 ``response_ids[i]`` 的
      hidden 位于 ``student_resp_start + i - 1``（学生）与 ``teacher_resp_start + i - 1``（教师），
      目标 token 完全相同，且当且仅当 ``response_mask[i] == 1`` 时参与蒸馏损失。
    """

    student_input_ids: list[int]
    teacher_input_ids: list[int]
    student_resp_start: int
    teacher_resp_start: int
    response_mask: list[int]
    teacher_role: Literal["tool", "math"]
    num_tool_calls: int = 0
    correct: bool = False


def align_student_teacher_ids(
    student_prompt_ids: Sequence[int],
    teacher_prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    response_mask: Sequence[int],
    *,
    teacher_role: Literal["tool", "math"],
    max_seq_len: int | None = None,
    num_tool_calls: int = 0,
    correct: bool = False,
) -> AlignedTrajectory:
    """将一条学生 rollout 的多轮 ``response_ids`` 同时拼到学生与教师各自的 prompt 之后。

    若指定 ``max_seq_len``，会按两边中更长的 prompt 统一截断 ``response_ids`` 尾部，
    保证学生和教师的监督位置仍然严格 1-to-1 对齐。
    """
    if not student_prompt_ids or not teacher_prompt_ids:
        raise ValueError("student_prompt_ids 和 teacher_prompt_ids 均不能为空")
    if len(response_ids) != len(response_mask):
        raise ValueError(
            f"response_ids 长度 ({len(response_ids)}) 与 response_mask ({len(response_mask)}) 不一致"
        )

    resp = list(response_ids)
    mask = [1 if m else 0 for m in response_mask]
    if max_seq_len is not None:
        max_prompt = max(len(student_prompt_ids), len(teacher_prompt_ids))
        budget = max(max_seq_len - max_prompt, 0)
        if len(resp) > budget:
            resp = resp[:budget]
            mask = mask[:budget]

    s_prompt = list(student_prompt_ids)
    t_prompt = list(teacher_prompt_ids)
    return AlignedTrajectory(
        student_input_ids=s_prompt + resp,
        teacher_input_ids=t_prompt + resp,
        student_resp_start=len(s_prompt),
        teacher_resp_start=len(t_prompt),
        response_mask=mask,
        teacher_role=teacher_role,
        num_tool_calls=num_tool_calls,
        correct=correct,
    )


def _token_kl_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mode: DistillMode = "jsd",
    temperature: float = 1.0,
) -> torch.Tensor:
    """对已对齐的 ``(N, V)`` logits 计算逐 token 蒸馏损失（返回 shape ``(N,)``）。

    在 fp32 精度下算 log_softmax / softmax，避免 bf16 下的数值下溢与 NaN。
    """
    inv_t = 1.0 / temperature
    s_logp = F.log_softmax(student_logits.float() * inv_t, dim=-1)
    t_logp = F.log_softmax(teacher_logits.float() * inv_t, dim=-1)

    if mode == "forward":
        # D_KL(P_teacher || P_student) = sum_v P_t(v) * (log P_t(v) - log P_s(v))
        t_p = t_logp.exp()
        loss = (t_p * (t_logp - s_logp)).sum(dim=-1)
    elif mode == "reverse":
        # D_KL(P_student || P_teacher) = sum_v P_s(v) * (log P_s(v) - log P_t(v))
        s_p = s_logp.exp()
        loss = (s_p * (s_logp - t_logp)).sum(dim=-1)
    elif mode == "jsd":
        # Generalized JSD (beta=0.5): 0.5 * KL(P_t || M) + 0.5 * KL(P_s || M)
        # 在 on-policy distillation（GKD）中兼具 mode-covering（拉起 <tool_call>）与 mode-seeking（防分布发散）
        s_p = s_logp.exp()
        t_p = t_logp.exp()
        m_p = 0.5 * (s_p + t_p)
        m_logp = torch.log(m_p.clamp_min(1e-12))
        kl_t = (t_p * (t_logp - m_logp)).sum(dim=-1)
        kl_s = (s_p * (s_logp - m_logp)).sum(dim=-1)
        loss = 0.5 * (kl_t + kl_s)
    else:
        raise ValueError(f"未知蒸馏模式：{mode!r}，可选 'forward' / 'reverse' / 'jsd'")

    return loss * (temperature * temperature)


def _gather_supervised_hidden(
    model,
    input_ids: torch.Tensor,
    resp_start: int,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """跑 backbone 并只抽出 ``response_mask == 1`` 对应的预测位置 hidden（shape ``(N_sup, D)``）。

    ``input_ids`` shape 为 ``(1, L)``，``response_mask`` shape 为 ``(T,)``，满足 ``resp_start + T == L``。
    预测 ``response[i]`` 的 logit 来自 ``hidden[0, resp_start + i - 1]``。
    """
    backbone = getattr(model, "model", model)
    hidden = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # (L, D)
    t_len = int(response_mask.numel())
    if t_len == 0:
        return hidden[:0]
    # 预测 response[0..T-1] 的 hidden 区间是 [resp_start - 1, resp_start + T - 1)
    pred_hidden = hidden[resp_start - 1 : resp_start + t_len - 1]
    keep = response_mask.bool()
    return pred_hidden[keep]


def chunked_distill_loss(
    student_model,
    teacher_model,
    traj: AlignedTrajectory,
    *,
    device: torch.device | str,
    mode: DistillMode = "jsd",
    temperature: float = 1.0,
    chunk_size: int = 512,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int]:
    """对单条对齐轨迹计算分块精确词表蒸馏损失，返回 ``(mean_loss, n_supervised_tokens)``。

    教师全程 ``torch.no_grad()``；学生与教师按 ``chunk_size`` 分块过各自的 ``lm_head``，
    数学上与全序列算完 logits 再求 KL 完全等价，但显存占用降低 10 倍以上。
    """
    mask_t = torch.tensor(traj.response_mask, dtype=torch.bool, device=device)
    n_sup = int(mask_t.sum().item())
    if n_sup == 0:
        zero = next(student_model.parameters()).sum() * 0.0
        return zero, 0

    s_ids = torch.tensor([traj.student_input_ids], dtype=torch.long, device=device)
    t_ids = torch.tensor([traj.teacher_input_ids], dtype=torch.long, device=device)

    s_head = getattr(student_model, "lm_head", None) or student_model.get_output_embeddings()
    t_head = getattr(teacher_model, "lm_head", None) or teacher_model.get_output_embeddings()

    dev_type = torch.device(device).type
    use_ac = autocast_dtype is not None and dev_type == "cuda"

    with torch.no_grad():
        with torch.amp.autocast(device_type=dev_type, dtype=autocast_dtype or torch.bfloat16, enabled=use_ac):
            t_sel = _gather_supervised_hidden(teacher_model, t_ids, traj.teacher_resp_start, mask_t)

    with torch.amp.autocast(device_type=dev_type, dtype=autocast_dtype or torch.bfloat16, enabled=use_ac):
        s_sel = _gather_supervised_hidden(student_model, s_ids, traj.student_resp_start, mask_t)

    if s_sel.size(0) != t_sel.size(0):
        raise RuntimeError(f"对齐异常：student supervised={s_sel.size(0)} != teacher supervised={t_sel.size(0)}")

    total_loss: torch.Tensor | None = None
    for start in range(0, n_sup, chunk_size):
        end = min(start + chunk_size, n_sup)
        with torch.no_grad():
            with torch.amp.autocast(device_type=dev_type, dtype=autocast_dtype or torch.bfloat16, enabled=use_ac):
                t_logits = t_head(t_sel[start:end])
        with torch.amp.autocast(device_type=dev_type, dtype=autocast_dtype or torch.bfloat16, enabled=use_ac):
            s_logits = s_head(s_sel[start:end])
        part = _token_kl_from_logits(s_logits, t_logits, mode=mode, temperature=temperature).sum()
        total_loss = part if total_loss is None else total_loss + part

    assert total_loss is not None
    return total_loss / n_sup, n_sup
