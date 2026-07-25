"""Vision Agent

负责:把 fuse_yolo_csl_pmnet.predict_windows 的原始输出转成 Agent 层
  StudentWindowState 视图,并按学生分组。

不调用任何模型,纯结构转换。这是 Agent 链的入口。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.types import StudentWindowState


class VisionAgent:
    """把 fuse 输出归一化为 StudentWindowState"""

    def parse_windows(self, windows: list[dict[str, Any]]) -> list[StudentWindowState]:
        """把 fuse 的 window dict 列表转成 StudentWindowState 列表"""
        states: list[StudentWindowState] = []
        for window in windows:
            prediction = window.get("prediction", {})
            states.append(
                StudentWindowState(
                    student_id=int(window.get("student_id", 0)),
                    window_start=float(window.get("window_start", window.get("start_time", 0.0))),
                    window_end=float(window.get("window_end", window.get("end_time", 0.0))),
                    state=str(window.get("state", prediction.get("state", "unknown"))),
                    state_confidence=float(
                        window.get("confidence", prediction.get("state_confidence", 0.0))
                    ),
                    semantic_behavior=str(prediction.get("semantic_behavior", "unknown")),
                    trend=str(prediction.get("trend", "stable")),
                    evidence=dict(window.get("evidence", prediction.get("evidence", {}))),
                )
            )
        return states

    def group_by_student(
        self, states: list[StudentWindowState]
    ) -> dict[int, list[StudentWindowState]]:
        """按 student_id 分组,每个学生的时间窗按 start 排序"""
        grouped: dict[int, list[StudentWindowState]] = defaultdict(list)
        for s in states:
            grouped[s.student_id].append(s)
        for student_id in grouped:
            grouped[student_id].sort(key=lambda x: x.window_start)
        return dict(grouped)
