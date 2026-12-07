"""双教师在策略蒸馏（MOPD）核心逻辑单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from agentic_rl.distill.mopd import (
    align_student_teacher_ids,
    chunked_distill_loss,
    route_teacher,
)


class _ToyBackbone(nn.Module):
    """极简自回归测试模型（带位置与因果上下文混合），用来检验跨 prompt 对齐与精确 KL。"""

    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.emb(input_ids)
        # 轻量因果前缀和：让每个位置的 hidden 依赖前面全部 token（测 prompt 不同导致的分布差）
        h = torch.cumsum(torch.tanh(self.proj(x)), dim=1) / torch.arange(
            1, x.size(1) + 1, device=x.device, dtype=x.dtype
        ).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=h)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.model = _ToyBackbone(vocab=vocab, dim=dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


def test_route_teacher_splits_hard_arithmetic_and_reasoning():
    for fam in ("big_div", "long_sum", "mod_pow", "iterate"):
        assert route_teacher("gsm8k", fam) == "tool"
    for fam in ("easy", "big_mul", "unknown", "", None):
        assert route_teacher("gsm8k", fam) == "math"
        assert route_teacher("math", fam) == "math"


def test_align_student_teacher_ids_with_different_prompt_lengths_and_truncation():
    s_prompt = [1, 2, 3, 4, 5]  # 长度 5（cot_first 较长）
    t_prompt = [1, 9, 8]        # 长度 3（default 较短）
    resp = [10, 11, 12, 13, 14]
    mask = [1, 1, 0, 0, 1]      # 中间两 token 是工具 observation

    traj = align_student_teacher_ids(s_prompt, t_prompt, resp, mask, teacher_role="tool")
    assert traj.student_resp_start == 5
    assert traj.teacher_resp_start == 3
    assert traj.student_input_ids[traj.student_resp_start :] == resp
    assert traj.teacher_input_ids[traj.teacher_resp_start :] == resp
    assert traj.response_mask == [1, 1, 0, 0, 1]

    # 按较长 prompt (5) 截断到 max_seq_len=8 -> response 只保留前 3 个 token
    trunc = align_student_teacher_ids(s_prompt, t_prompt, resp, mask, teacher_role="tool", max_seq_len=8)
    assert len(trunc.student_input_ids) == 8
    assert len(trunc.teacher_input_ids) == 6
    assert trunc.response_mask == [1, 1, 0]
    assert trunc.student_input_ids[trunc.student_resp_start :] == [10, 11, 12]
    assert trunc.teacher_input_ids[trunc.teacher_resp_start :] == [10, 11, 12]


@pytest.mark.parametrize("mode", ["forward", "reverse", "jsd"])
def test_identical_student_and_teacher_has_zero_kl(mode):
    torch.manual_seed(0)
    model = _ToyCausalLM(vocab=32, dim=16)
    prompt = [1, 2, 3, 4]
    resp = [5, 6, 7, 8, 9]
    mask = [1, 1, 0, 1, 1]
    traj = align_student_teacher_ids(prompt, prompt, resp, mask, teacher_role="math")

    loss, n_sup = chunked_distill_loss(model, model, traj, device="cpu", mode=mode, chunk_size=2)
    assert n_sup == 4
    assert float(loss.item()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("mode", ["forward", "reverse", "jsd"])
def test_chunked_distill_loss_matches_full_matrix_exactly(mode):
    torch.manual_seed(7)
    student = _ToyCausalLM(vocab=24, dim=12)
    teacher = _ToyCausalLM(vocab=24, dim=12)
    teacher.eval().requires_grad_(False)

    s_prompt = [1, 2, 3, 4, 5]
    t_prompt = [9, 8, 7]
    resp = [10, 11, 12, 13, 14, 15]
    mask = [1, 1, 0, 0, 1, 1]
    traj = align_student_teacher_ids(s_prompt, t_prompt, resp, mask, teacher_role="tool")

    # 参考实现：整条序列算完 logits 再按 mask 挑出来求 KL
    s_h = student.model(torch.tensor([traj.student_input_ids])).last_hidden_state[0]
    t_h = teacher.model(torch.tensor([traj.teacher_input_ids])).last_hidden_state[0]
    s_logits = student.lm_head(s_h[traj.student_resp_start - 1 : -1])
    t_logits = teacher.lm_head(t_h[traj.teacher_resp_start - 1 : -1])
    keep = torch.tensor(mask, dtype=torch.bool)
    s_lp = F.log_softmax(s_logits[keep], dim=-1)
    t_lp = F.log_softmax(t_logits[keep], dim=-1)
    if mode == "forward":
        ref = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean()
    elif mode == "reverse":
        ref = (s_lp.exp() * (s_lp - t_lp)).sum(dim=-1).mean()
    else:
        m_p = 0.5 * (s_lp.exp() + t_lp.exp())
        m_lp = torch.log(m_p.clamp_min(1e-12))
        ref = (0.5 * (t_lp.exp() * (t_lp - m_lp)).sum(dim=-1) + 0.5 * (s_lp.exp() * (s_lp - m_lp)).sum(dim=-1)).mean()

    for chunk_size in (1, 2, 16):
        got, n_sup = chunked_distill_loss(
            student, teacher, traj, device="cpu", mode=mode, chunk_size=chunk_size
        )
        assert n_sup == 4
        assert float(got.item()) == pytest.approx(float(ref.item()), rel=1e-5, abs=1e-6)


def test_mask_zero_observation_produces_no_direct_loss_and_teacher_stays_frozen():
    torch.manual_seed(3)
    student = _ToyCausalLM(vocab=20, dim=8)
    teacher = _ToyCausalLM(vocab=20, dim=8)
    teacher.eval().requires_grad_(False)

    # 全部 response_mask=0 时 loss 必须为 0、n_sup=0
    traj_empty = align_student_teacher_ids([1, 2], [3, 4], [5, 6, 7], [0, 0, 0], teacher_role="tool")
    loss0, n0 = chunked_distill_loss(student, teacher, traj_empty, device="cpu", mode="jsd")
    assert n0 == 0
    assert float(loss0.item()) == 0.0

    # 有监督位置时学生收到非零梯度、教师保持完全冻结
    traj = align_student_teacher_ids([1, 2, 3], [4, 5], [6, 7, 8, 9], [1, 0, 0, 1], teacher_role="tool")
    loss, n_sup = chunked_distill_loss(student, teacher, traj, device="cpu", mode="jsd", chunk_size=1)
    assert n_sup == 2
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in student.parameters())
    assert all(p.grad is None for p in teacher.parameters())
