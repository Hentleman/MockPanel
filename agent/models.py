"""agent/models.py — 结构化输出模型（骨架）

集中管理 LLM 结构化输出与业务模型。
后续把 scripts/generateQuestion.py 里的 Question 模型迁移到这里统一管理。
"""
from pydantic import BaseModel, Field


class CoverageItem(BaseModel):
    """单个预期答案要点（追问点）的覆盖判定。"""
    point: str = Field(description="被检查的预期答案要点")
    covered: bool = Field(description="回答是否覆盖该要点")
    evidence: str = Field(description="引用回答原文作为证据；未覆盖时说明缺了什么")


class CoverageResult(BaseModel):
    """evaluate_answer 节点的结构化输出：逐点覆盖判定。"""
    items: list[CoverageItem] = Field(description="每个要点的覆盖判定列表")


class Question(BaseModel):
    question: str = Field(description="面试题原文")
    points: list = Field(description="预期答案要点")
    score: float = Field(description="评分")
    

# 后续迁移至此: RoundSpec、ScoreCard、Report...