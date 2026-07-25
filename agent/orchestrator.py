"""Orchestrator

把 Vision → Analysis → Teaching → Report 四个 Agent 串成一条管线。
run_classroom_analysis 是对外入口,输入 fuse 的 window 列表,输出 ClassroomReport。
"""
from __future__ import annotations

from typing import Any

from agent.analysis_agent import AnalysisAgent
from agent.report_agent import ReportAgent
from agent.teaching_agent import TeachingAgent
from agent.types import ClassroomReport, StudentWindowState
from agent.vision_agent import VisionAgent


class Orchestrator:
    """Agent 链编排"""

    def __init__(
        self,
        vision: VisionAgent | None = None,
        analysis: AnalysisAgent | None = None,
        teaching: TeachingAgent | None = None,
        report: ReportAgent | None = None,
    ) -> None:
        self.vision = vision or VisionAgent()
        self.analysis = analysis or AnalysisAgent()
        self.teaching = teaching or TeachingAgent()
        self.report = report or ReportAgent()

    def run_classroom_analysis(
        self, windows: list[dict[str, Any]]
    ) -> ClassroomReport:
        """完整 Agent 链:fuse windows -> ClassroomReport"""
        # 1. Vision: 归一化为 StudentWindowState
        states: list[StudentWindowState] = self.vision.parse_windows(windows)

        # 2. Analysis: 聚合成班级级时间窗信号
        signals = self.analysis.aggregate(states)

        # 3. Teaching: 每个时间窗生成一条建议
        #    把同窗学生按 window_start 取回,供 evidence 引用
        suggestions = []
        for signal in signals:
            window_states = [
                s for s in states if s.window_start == signal.window_start
            ]
            suggestions.append(self.teaching.generate(signal, window_states))

        # 4. Report: 汇总课堂报告
        return self.report.build(signals, suggestions)


def run_classroom_analysis(
    windows: list[dict[str, Any]],
) -> ClassroomReport:
    """便捷入口:用默认 Agent 实例跑完整管线"""
    return Orchestrator().run_classroom_analysis(windows)
