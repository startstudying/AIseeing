"""Report Agent

负责:把整堂课的 ClassLevelSignal 序列和 TeachingSuggestion 序列
  聚合成 ClassroomReport 课堂总结。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.types import ClassroomReport, ClassLevelSignal, TeachingSuggestion


class ReportAgent:
    """课堂总结报告生成"""

    def build(
        self,
        signals: list[ClassLevelSignal],
        suggestions: list[TeachingSuggestion],
    ) -> ClassroomReport:
        total_windows = len(signals)
        total_students = max((s.total_students for s in signals), default=0)

        overall = self._overall_distribution(signals)
        attention_curve = self._attention_curve(signals)
        at_risk = self._at_risk_students(suggestions)
        top_suggestions = self._top_suggestions(suggestions)
        summary = self._summary(signals, suggestions, total_students, at_risk)

        return ClassroomReport(
            total_windows=total_windows,
            total_students=total_students,
            overall_state_distribution=overall,
            attention_curve=attention_curve,
            top_suggestions=top_suggestions,
            at_risk_students=at_risk,
            summary=summary,
        )

    def _overall_distribution(
        self, signals: list[ClassLevelSignal]
    ) -> dict[str, float]:
        if not signals:
            return {}
        totals: dict[str, float] = defaultdict(float)
        for s in signals:
            for state, ratio in s.state_distribution.items():
                totals[state] += ratio
        return {k: v / len(signals) for k, v in totals.items()}

    def _attention_curve(
        self, signals: list[ClassLevelSignal]
    ) -> list[dict[str, Any]]:
        return [
            {
                "window_start": s.window_start,
                "window_end": s.window_end,
                "engaged_ratio": round(s.engaged_ratio, 4),
                "distracted_ratio": round(s.distracted_ratio, 4),
                "fatigued_ratio": round(s.fatigued_ratio, 4),
                "dominant_state": s.dominant_state,
            }
            for s in signals
        ]

    def _at_risk_students(self, suggestions: list[TeachingSuggestion]) -> list[int]:
        seen: set[int] = set()
        for sug in suggestions:
            seen.update(sug.target_students)
        return sorted(seen)

    def _top_suggestions(
        self, suggestions: list[TeachingSuggestion]
    ) -> list[TeachingSuggestion]:
        """优先保留有目标学生(需关注)的建议;最多 5 条"""
        with_targets = [s for s in suggestions if s.target_students]
        without_targets = [s for s in suggestions if not s.target_students]
        ordered = with_targets + without_targets
        return ordered[:5]

    def _summary(
        self,
        signals: list[ClassLevelSignal],
        suggestions: list[TeachingSuggestion],
        total_students: int,
        at_risk: list[int],
    ) -> str:
        if not signals:
            return "无有效课堂数据"
        engaged = round(
            sum(s.engaged_ratio for s in signals) / len(signals) * 100
        )
        distracted = round(
            sum(s.distracted_ratio for s in signals) / len(signals) * 100
        )
        action_count = sum(
            1 for s in suggestions if s.target_students
        )
        return (
            f"课堂共 {len(signals)} 个时间窗、{total_students} 名学生。"
            f"全程平均主动参与 {engaged}%、分心 {distracted}%。"
            f"生成 {action_count} 条需关注建议,涉及 {len(at_risk)} 名学生。"
        )
