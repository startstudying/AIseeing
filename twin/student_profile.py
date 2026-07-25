"""Student Digital Twin 画像构建

输入:同一 student_id 在多个时间窗上的 StudentWindowState 序列。
输出:StudentDigitalTwin,含注意力模式、参与等级、疲劳曲线、状态转移。

纯聚合,零模型推理。状态转移计数用于诊断"参与→分心"这类退化模式。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from agent.types import StudentWindowState


@dataclass(frozen=True)
class StudentDigitalTwin:
    """单个学生的课堂数字画像"""

    student_id: int
    attention_pattern: dict[str, float]
    participation_level: str
    fatigue_curve: list[dict[str, Any]]
    behavior_transition: dict[str, dict[str, int]]
    dominant_state: str
    total_windows: int


def build_student_profile(
    student_id: int,
    windows: list[StudentWindowState],
) -> StudentDigitalTwin:
    """把单个学生的多窗口状态聚合成画像

    windows 须按 window_start 升序(由 VisionAgent.group_by_student 保证)。
    """
    if not windows:
        return StudentDigitalTwin(
            student_id=student_id,
            attention_pattern={},
            participation_level="unknown",
            fatigue_curve=[],
            behavior_transition={},
            dominant_state="unknown",
            total_windows=0,
        )

    # 防御性排序:即便调用方未排序也保证时间顺序
    windows = sorted(windows, key=lambda x: x.window_start)
    total = len(windows)

    # 注意力模式:各 semantic_behavior 占比
    semantic_counts: Counter[str] = Counter(w.semantic_behavior for w in windows)
    attention_pattern = {k: v / total for k, v in semantic_counts.items()}

    # 参与等级:由 state 分布导出
    state_counts: Counter[str] = Counter(w.state for w in windows)
    state_dist = {k: v / total for k, v in state_counts.items()}
    engaged = state_dist.get("active_engaged", 0.0) + state_dist.get("passive_engaged", 0.0)
    fatigued = state_dist.get("suspected_fatigued", 0.0)
    distracted = state_dist.get("suspected_distracted", 0.0)

    if engaged >= 0.7:
        participation_level = "high"
    elif fatigued >= 0.3 or distracted >= 0.4:
        participation_level = "at_risk"
    elif engaged >= 0.4:
        participation_level = "medium"
    else:
        participation_level = "low"

    # 疲劳曲线:每个窗口的 (时间, state)
    fatigue_curve = [
        {
            "window_start": w.window_start,
            "window_end": w.window_end,
            "state": w.state,
            "trend": w.trend,
        }
        for w in windows
    ]

    # 状态转移计数:state[t] -> state[t+1]
    transitions: dict[str, dict[str, int]] = {}
    for i in range(1, total):
        prev = windows[i - 1].state
        curr = windows[i].state
        transitions.setdefault(prev, {})
        transitions[prev][curr] = transitions[prev].get(curr, 0) + 1

    dominant_state = state_counts.most_common(1)[0][0]

    return StudentDigitalTwin(
        student_id=student_id,
        attention_pattern=attention_pattern,
        participation_level=participation_level,
        fatigue_curve=fatigue_curve,
        behavior_transition=transitions,
        dominant_state=dominant_state,
        total_windows=total,
    )


def build_profiles(
    states: list[StudentWindowState],
) -> dict[int, StudentDigitalTwin]:
    """按 student_id 分组后批量构建画像"""
    by_student: dict[int, list[StudentWindowState]] = {}
    for s in states:
        by_student.setdefault(s.student_id, []).append(s)

    profiles: dict[int, StudentDigitalTwin] = {}
    for student_id, windows in by_student.items():
        windows.sort(key=lambda x: x.window_start)
        profiles[student_id] = build_student_profile(student_id, windows)
    return profiles
