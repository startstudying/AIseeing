"""Agent 层数据契约

StudentWindowState 是 fuse_yolo_csl_pmnet.predict_windows 单条输出的
结构化视图(只取 Agent 层需要的字段,忽略 prediction 全量)。
所有 Agent 之间传递的数据结构在此定义,避免循环依赖。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StudentWindowState:
    """单个学生在单个时间窗的 CSL-PMNet 推理结果视图

    字段来源:fuse_yolo_csl_pmnet.predict_windows 输出的单条 window dict。
    保留 CSL-PMNet 的 evidence,供 teaching_agent 生成可解释建议。
    """

    student_id: int
    window_start: float
    window_end: float
    state: str
    state_confidence: float
    semantic_behavior: str
    trend: str
    evidence: dict[str, Any]


@dataclass(frozen=True)
class ClassLevelSignal:
    """班级级聚合信号(analysis_agent 产出)"""

    window_start: float
    window_end: float
    state_distribution: dict[str, float]
    dominant_state: str
    distracted_ratio: float
    fatigued_ratio: float
    engaged_ratio: float
    declining_students: list[int]
    fatigued_students: list[int]
    distracted_students: list[int]
    total_students: int

    @property
    def is_attention_dropping(self) -> bool:
        """注意力下降判定:分心+疲劳合计占比 >= 0.30"""
        return (self.distracted_ratio + self.fatigued_ratio) >= 0.30

    @property
    def is_fatigue_clustered(self) -> bool:
        """疲劳聚集判定:疲劳学生数 >= 3 或疲劳占比 >= 0.20"""
        return len(self.fatigued_students) >= 3 or self.fatigued_ratio >= 0.20


@dataclass(frozen=True)
class TeachingSuggestion:
    """单条教学建议"""

    timestamp: str
    class_level_signal: str
    suggestions: list[str]
    target_students: list[int]
    rationale: str


@dataclass(frozen=True)
class ClassroomReport:
    """课堂总结报告(report_agent 产出)"""

    total_windows: int
    total_students: int
    overall_state_distribution: dict[str, float]
    attention_curve: list[dict[str, Any]]
    top_suggestions: list[TeachingSuggestion]
    at_risk_students: list[int]
    summary: str
