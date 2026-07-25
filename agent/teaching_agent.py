"""Teaching Agent

负责:基于 ClassLevelSignal 生成可解释教学建议。

规则驱动,不调用 LLM。每条建议的 rationale 必须引用 CSL-PMNet 的
evidence 字段(状态分布、占比、学生数),保证可解释。

约束:不进行学生评分,只产出"建议"与"需关注的学生"。
"""
from __future__ import annotations

from typing import Any

from agent.types import ClassLevelSignal, StudentWindowState, TeachingSuggestion


class TeachingAgent:
    """规则驱动的可解释教学建议生成"""

    def generate(
        self,
        signal: ClassLevelSignal,
        window_states: list[StudentWindowState],
    ) -> TeachingSuggestion:
        """根据一个时间窗的班级信号生成教学建议"""
        suggestions: list[str] = []
        target_students: list[int] = []
        rationale_parts: list[str] = []

        if signal.is_attention_dropping:
            distracted_pct = round(signal.distracted_ratio * 100)
            fatigued_pct = round(signal.fatigued_ratio * 100)
            suggestions.append("增加课堂互动,设置提问或小组讨论环节")
            target_students.extend(signal.distracted_students)
            rationale_parts.append(
                f"分心学生占比 {distracted_pct}%、疲劳学生占比 {fatigued_pct}%,"
                f"合计超过 30% 阈值"
            )

        if signal.is_fatigue_clustered:
            suggestions.append("调整教学节奏,插入短暂活动或切换教学形式")
            target_students.extend(signal.fatigued_students)
            rationale_parts.append(
                f"疲劳聚集: {len(signal.fatigued_students)} 名学生状态为 suspected_fatigued"
            )

        if signal.declining_students:
            suggestions.append(
                f"关注 {len(signal.declining_students)} 名状态呈下降趋势的学生"
            )
            target_students.extend(signal.declining_students)
            rationale_parts.append(
                f"趋势头判定 declining 的学生: {signal.declining_students}"
            )

        if not suggestions:
            suggestions.append("保持当前教学节奏,课堂整体参与度良好")
            rationale_parts.append(
                f"主动参与占比 {round(signal.engaged_ratio * 100)}%,"
                f"主状态为 {signal.dominant_state}"
            )

        # 去重保序
        seen: set[int] = set()
        unique_targets: list[int] = []
        for sid in target_students:
            if sid not in seen:
                seen.add(sid)
                unique_targets.append(sid)

        evidence_summary = self._summarize_evidence(window_states)
        rationale = " | ".join(rationale_parts)
        if evidence_summary:
            rationale = f"{rationale} | 证据: {evidence_summary}"

        return TeachingSuggestion(
            timestamp=self._format_timestamp(signal.window_start, signal.window_end),
            class_level_signal=signal.dominant_state,
            suggestions=suggestions,
            target_students=unique_targets,
            rationale=rationale,
        )

    def _summarize_evidence(self, states: list[StudentWindowState]) -> str:
        """从窗口内学生的 evidence 提取高频行为,作为建议依据"""
        label_totals: dict[str, int] = {}
        for s in states:
            dist = s.evidence.get("label_distribution", {})
            if isinstance(dist, dict):
                for label, count in dist.items():
                    label_totals[str(label)] = label_totals.get(str(label), 0) + int(count)
        if not label_totals:
            return ""
        top = sorted(label_totals.items(), key=lambda x: x[1], reverse=True)[:3]
        return ", ".join(f"{label}×{count}" for label, count in top)

    def _format_timestamp(self, start: float, end: float) -> str:
        def fmt(t: float) -> str:
            m, s = divmod(int(t), 60)
            return f"{m:02d}:{s:02d}"

        return f"{fmt(start)}-{fmt(end)}"
