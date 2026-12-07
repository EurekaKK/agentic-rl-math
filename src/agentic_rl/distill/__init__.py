"""蒸馏相关模块（MiniMax M4 风格的 Multi-Teacher On-Policy Distillation）。"""

from agentic_rl.distill.mopd import (
    TOOL_TEACHER_FAMILIES,
    AlignedTrajectory,
    align_student_teacher_ids,
    chunked_distill_loss,
    route_teacher,
)

__all__ = [
    "TOOL_TEACHER_FAMILIES",
    "AlignedTrajectory",
    "align_student_teacher_ids",
    "chunked_distill_loss",
    "route_teacher",
]
