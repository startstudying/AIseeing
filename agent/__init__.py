"""AIseeing Agent 教学反馈层

接在 CSL-PMNet 推理输出之后(fuse_yolo_csl_pmnet.predict_windows 的产物),
做班级级聚合、教学建议生成与课堂总结,不改模型。

约束(沿用项目原定位):
  - 不进行学生评分,只产出"建议"与"需关注的学生"
  - rationale 必须引用 CSL-PMNet 的 evidence 字段,保证可解释
  - 规则驱动,不依赖外部 LLM;LLM 可作为 report_agent 的可选增强

入口:
  orchestrator.run_classroom_analysis(windows) -> ClassroomReport
"""
from agent.types import (
    ClassroomReport,
    StudentWindowState,
    TeachingSuggestion,
)
from agent.vision_agent import VisionAgent
from agent.analysis_agent import AnalysisAgent
from agent.teaching_agent import TeachingAgent
from agent.report_agent import ReportAgent
from agent.orchestrator import Orchestrator, run_classroom_analysis

__all__ = [
    "ClassroomReport",
    "StudentWindowState",
    "TeachingSuggestion",
    "VisionAgent",
    "AnalysisAgent",
    "TeachingAgent",
    "ReportAgent",
    "Orchestrator",
    "run_classroom_analysis",
]
