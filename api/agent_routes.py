"""Agent 教学反馈与 Student Digital Twin 的 API 路由

接受 fuse_yolo_csl_pmnet 输出格式的 windows,返回 ClassroomReport 或
单学生画像。挂在主 app 上,与现有 /infer 路由并存。
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agent import run_classroom_analysis
from agent.types import StudentWindowState
from agent.vision_agent import VisionAgent
from twin import build_student_profile

router = APIRouter(prefix="/agent", tags=["agent"])


class WindowEvent(BaseModel):
    """fuse 输出的单个 window"""

    student_id: int = Field(..., ge=0)
    window_start: float = Field(0.0, ge=0.0)
    window_end: float = Field(0.0, ge=0.0)
    state: str
    confidence: float = 0.0
    evidence: dict[str, Any] = Field(default_factory=dict)
    prediction: dict[str, Any] = Field(default_factory=dict)


class AnalyzeRequest(BaseModel):
    windows: list[WindowEvent] = Field(..., min_length=1)


class AnalyzeResponse(BaseModel):
    total_windows: int
    total_students: int
    overall_state_distribution: dict[str, float]
    attention_curve: list[dict[str, Any]]
    top_suggestions: list[dict[str, Any]]
    at_risk_students: list[int]
    summary: str


@router.post("/analyze", response_model=AnalyzeResponse, summary="课堂 Agent 分析")
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    """输入 fuse windows,返回课堂总结报告(状态分布、注意力曲线、教学建议)"""
    windows = [w.model_dump() for w in req.windows]
    report = run_classroom_analysis(windows)
    payload = asdict(report)
    return AnalyzeResponse(
        total_windows=payload["total_windows"],
        total_students=payload["total_students"],
        overall_state_distribution=payload["overall_state_distribution"],
        attention_curve=payload["attention_curve"],
        top_suggestions=[asdict(s) for s in report.top_suggestions],
        at_risk_students=payload["at_risk_students"],
        summary=payload["summary"],
    )


class TwinResponse(BaseModel):
    student_id: int
    attention_pattern: dict[str, float]
    participation_level: str
    fatigue_curve: list[dict[str, Any]]
    behavior_transition: dict[str, dict[str, int]]
    dominant_state: str
    total_windows: int


@router.post("/twin/{student_id}", response_model=TwinResponse, summary="学生数字画像")
def student_twin(student_id: int, req: AnalyzeRequest) -> TwinResponse:
    """输入 fuse windows,返回指定学生的数字画像(只取该学生)"""
    windows = [w.model_dump() for w in req.windows]
    states: list[StudentWindowState] = VisionAgent().parse_windows(windows)
    own = [s for s in states if s.student_id == student_id]
    if not own:
        raise HTTPException(
            status_code=404, detail=f"windows 中没有 student_id={student_id}"
        )
    profile = build_student_profile(student_id, own)
    p = asdict(profile)
    return TwinResponse(**p)
