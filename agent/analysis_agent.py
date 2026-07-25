"""Analysis Agent

负责:把按学生分组的 StudentWindowState 聚合成班级级时间序列信号
  (ClassLevelSignal),识别注意力下降、疲劳聚集、分心学生。

一个 ClassLevelSignal 对应一个时间窗内的全班快照。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.types import ClassLevelSignal, StudentWindowState


class AnalysisAgent:
    """班级级时间窗聚合"""

    def aggregate(
        self, states: list[StudentWindowState]
    ) -> list[ClassLevelSignal]:
        """按 window_start 分组,每组产出一个班级级信号

        同一时间窗内所有学生的状态聚合为分布,并标记需关注的学生。
        """
        by_window: dict[float, list[StudentWindowState]] = defaultdict(list)
        for s in states:
            by_window[s.window_start].append(s)

        signals: list[ClassLevelSignal] = []
        for window_start in sorted(by_window.keys()):
            members = by_window[window_start]
            window_end = members[0].window_end
            signals.append(self._build_signal(window_start, window_end, members))
        return signals

    def _build_signal(
        self,
        window_start: float,
        window_end: float,
        members: list[StudentWindowState],
    ) -> ClassLevelSignal:
        total = len(members)
        state_counts: dict[str, int] = defaultdict(int)
        declining: list[int] = []
        fatigued: list[int] = []
        distracted: list[int] = []

        for m in members:
            state_counts[m.state] += 1
            if m.trend == "declining":
                declining.append(m.student_id)
            if m.state == "suspected_fatigued":
                fatigued.append(m.student_id)
            if m.state == "suspected_distracted":
                distracted.append(m.student_id)

        distribution = {k: v / total for k, v in state_counts.items()} if total else {}

        engaged_ratio = (
            distribution.get("active_engaged", 0.0) + distribution.get("passive_engaged", 0.0)
        )
        distracted_ratio = distribution.get("suspected_distracted", 0.0)
        fatigued_ratio = distribution.get("suspected_fatigued", 0.0)

        dominant_state = max(state_counts, key=state_counts.get) if state_counts else "unknown"

        return ClassLevelSignal(
            window_start=window_start,
            window_end=window_end,
            state_distribution=dict(distribution),
            dominant_state=dominant_state,
            distracted_ratio=distracted_ratio,
            fatigued_ratio=fatigued_ratio,
            engaged_ratio=engaged_ratio,
            declining_students=sorted(declining),
            fatigued_students=sorted(fatigued),
            distracted_students=sorted(distracted),
            total_students=total,
        )
