"""agent/state.py — 面试状态定义（骨架）

InterviewState 是 LangGraph 图状态；结构化输出模型统一放在 agent/models.py。
后续阶段（代码面 / 多评估者 / 报告）直接在本文件扩展字段。
"""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class InterviewState(TypedDict, total=False):
    # ---- 会话层（QA 循环使用） ----
    messages: Annotated[list, add_messages]
    questions: list[dict]            # 题库: [{question, points, max_probes}]
    current_question: dict | None    # 当前题目（含 points 清单）
    question_index: int              # 当前题号（从 0 开始）
    probe_count: int                 # 当前题已追问次数
    coverage: dict | None            # 最近一次 CoverageResult（model_dump 后）
    phase: str                       # intro|qa|coding|reverse_q|eval|done

    # ---- 配置层（D1-2 已产出原型，后续接入） ----
    jd: str
    resume: str
    round_plan: list[dict]

    # ---- 代码面（D8-10 接入） ----
    code_task: dict | None
    code_result: dict | None

    # ---- 评分层（D11-12 接入） ----
    round_scores: list[dict]
    report: dict | None

    # ---- 记忆层（D11-12 接入） ----
    weakness_profile: dict
