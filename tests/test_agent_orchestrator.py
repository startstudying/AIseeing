from __future__ import annotations

from agent import run_classroom_analysis
from agent.vision_agent import VisionAgent


def _window(
    student_id: int,
    start: float,
    state: str,
    trend: str = "stable",
    semantic: str = "attentive",
    labels: dict[str, int] | None = None,
) -> dict:
    return {
        "student_id": student_id,
        "window_start": start,
        "window_end": start + 20.0,
        "state": state,
        "confidence": 0.85,
        "evidence": {
            "label_distribution": labels or {"read": 2},
            "total_actions": 2,
            "total_duration": 10.0,
        },
        "prediction": {
            "state": state,
            "state_confidence": 0.85,
            "semantic_behavior": semantic,
            "trend": trend,
            "evidence": {"label_distribution": labels or {"read": 2}},
        },
    }


def test_vision_agent_parses_window_dict_to_state() -> None:
    windows = [_window(student_id=1, start=0.0, state="active_engaged")]

    states = VisionAgent().parse_windows(windows)

    assert len(states) == 1
    s = states[0]
    assert s.student_id == 1
    assert s.window_start == 0.0
    assert s.state == "active_engaged"
    assert s.state_confidence == 0.85
    assert s.semantic_behavior == "attentive"
    assert s.evidence["label_distribution"] == {"read": 2}


def test_vision_agent_groups_by_student_and_sorts_by_start() -> None:
    windows = [
        _window(student_id=2, start=20.0, state="active_engaged"),
        _window(student_id=1, start=0.0, state="active_engaged"),
        _window(student_id=1, start=20.0, state="suspected_distracted"),
    ]

    grouped = VisionAgent().group_by_student(VisionAgent().parse_windows(windows))

    assert sorted(grouped.keys()) == [1, 2]
    assert [s.window_start for s in grouped[1]] == [0.0, 20.0]
    assert grouped[1][1].state == "suspected_distracted"


def test_orchestrator_end_to_end_engaged_classroom() -> None:
    windows = [
        _window(student_id=1, start=0.0, state="active_engaged"),
        _window(student_id=2, start=0.0, state="active_engaged"),
        _window(student_id=3, start=0.0, state="active_engaged"),
    ]

    report = run_classroom_analysis(windows)

    assert report.total_windows == 1
    assert report.total_students == 3
    assert report.overall_state_distribution["active_engaged"] == 1.0
    # 全员参与,不应产生需关注学生
    assert report.at_risk_students == []
    assert "保持当前教学节奏" in " ".join(
        s for sug in report.top_suggestions for s in sug.suggestions
    )


def test_orchestrator_flags_distracted_cluster() -> None:
    windows = [
        _window(student_id=1, start=0.0, state="active_engaged"),
        _window(student_id=2, start=0.0, state="suspected_distracted", labels={"phone": 3}),
        _window(student_id=3, start=0.0, state="suspected_distracted", labels={"phone": 2}),
        _window(student_id=4, start=0.0, state="active_engaged"),
    ]

    report = run_classroom_analysis(windows)

    # 2/4 = 50% 分心,超过 30% 阈值,应触发互动建议
    all_suggestions = [s for sug in report.top_suggestions for s in sug.suggestions]
    assert any("互动" in s for s in all_suggestions)
    assert 2 in report.at_risk_students
    assert 3 in report.at_risk_students
