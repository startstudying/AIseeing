"""行为时序追踪器

按学生 ID 隔离，支持滑动时间窗聚合，用于将原始检测结果转换为
ProxyStateEngine 可消费的 actions 列表。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class BehaviorEvent:
    """单条行为检测事件"""
    label: str
    duration: float = 0.0
    timestamp: float = 0.0
    confidence: float = 0.0
    bbox: list[float] = field(default_factory=list)


class BehaviorTracker:
    """多学生行为时序追踪器"""

    def __init__(self, window_seconds: float = 20.0):
        self.window_seconds = float(window_seconds)
        self._events: dict[int, list[BehaviorEvent]] = defaultdict(list)

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def add_detection(
        self,
        student_id: int,
        label: str,
        duration: float = 0.0,
        timestamp: float = 0.0,
        confidence: float = 0.0,
        bbox: list[float] | None = None,
    ) -> None:
        """添加单条行为检测记录。"""
        event = BehaviorEvent(
            label=label,
            duration=float(duration),
            timestamp=float(timestamp),
            confidence=float(confidence),
            bbox=bbox or [],
        )
        self._events[student_id].append(event)
        self._events[student_id].sort(key=lambda e: e.timestamp)

    def add_event(self, student_id: int, event: BehaviorEvent) -> None:
        """直接添加 BehaviorEvent 对象。"""
        self._events[student_id].append(event)
        self._events[student_id].sort(key=lambda e: e.timestamp)

    # ------------------------------------------------------------------
    # 读取 / 转换
    # ------------------------------------------------------------------

    def get_window_actions(
        self,
        student_id: int,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[dict]:
        """返回指定时间范围内的行为列表（供 ProxyStateEngine 使用）。"""
        events = self._events.get(student_id, [])
        if start_time is not None:
            events = [e for e in events if e.timestamp >= start_time]
        if end_time is not None:
            events = [e for e in events if e.timestamp <= end_time]
        return [
            {'label': e.label, 'duration': e.duration}
            for e in events
        ]

    def sliding_windows(
        self,
        student_id: int,
        total_seconds: float | None = None,
        step_seconds: float | None = None,
    ) -> Iterable[dict]:
        """为单个学生生成滑动时间窗。

        Yields dicts with keys:
            - student_id
            - start_time
            - end_time
            - actions: list[dict]
        """
        events = self._events.get(student_id, [])
        if not events:
            return

        step = step_seconds or self.window_seconds
        t_max = total_seconds or (events[-1].timestamp + self.window_seconds)
        t = 0.0
        while t < t_max:
            actions = self.get_window_actions(student_id, start_time=t, end_time=t + self.window_seconds)
            yield {
                'student_id': student_id,
                'start_time': round(t, 2),
                'end_time': round(t + self.window_seconds, 2),
                'actions': actions,
            }
            t += step

    def all_student_ids(self) -> list[int]:
        return sorted(self._events.keys())

    def clear(self) -> None:
        self._events.clear()
