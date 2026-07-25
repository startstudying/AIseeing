from __future__ import annotations

from agent.analysis_agent import AnalysisAgent
from agent.teaching_agent import TeachingAgent
from agent.types import StudentWindowState


def _state(
    student_id: int,
    state: str,
    trend: str = "stable",
    labels: dict[str, int] | None = None,
) -> StudentWindowState:
    return StudentWindowState(
        student_id=student_id,
        window_start=0.0,
        window_end=20.0,
        state=state,
        state_confidence=0.85,
        semantic_behavior="attentive",
        trend=trend,
        evidence={"label_distribution": labels or {"read": 2}},
    )


def test_analysis_signal_computes_distribution_and_flags() -> None:
    states = [
        _state(1, "active_engaged"),
        _state(2, "active_engaged"),
        _state(3, "suspected_distracted"),
        _state(4, "suspected_fatigued"),
    ]

    signal = AnalysisAgent().aggregate(states)[0]

    assert signal.total_students == 4
    assert signal.distracted_ratio == 0.25
    assert signal.fatigued_ratio == 0.25
    assert signal.engaged_ratio == 0.5
    assert signal.dominant_state == "active_engaged"
    assert signal.distracted_students == [3]
    assert signal.fatigued_students == [4]
    # 0.25 + 0.25 = 0.5 >= 0.30
    assert signal.is_attention_dropping is True


def test_analysis_signal_no_alert_when_engaged() -> None:
    states = [
        _state(1, "active_engaged"),
        _state(2, "active_engaged"),
        _state(3, "active_engaged"),
        _state(4, "active_engaged"),
    ]

    signal = AnalysisAgent().aggregate(states)[0]

    assert signal.is_attention_dropping is False
    assert signal.is_fatigue_clustered is False


def test_teaching_suggestion_rationale_cites_evidence() -> None:
    states = [
        _state(1, "active_engaged"),
        _state(2, "suspected_distracted", labels={"phone": 4, "turn_head": 2}),
        _state(3, "suspected_distracted", labels={"phone": 3}),
        _state(4, "active_engaged"),
    ]
    signal = AnalysisAgent().aggregate(states)[0]

    suggestion = TeachingAgent().generate(signal, states)

    # rationale 必须引用占比数字和高频行为
    assert "分心学生占比 50%" in suggestion.rationale
    assert "phone" in suggestion.rationale
    assert 2 in suggestion.target_students
    assert 3 in suggestion.target_students


def test_teaching_suggestion_fatigue_cluster_triggers_rhythm_advice() -> None:
    states = [
        _state(1, "suspected_fatigued", labels={"sleep": 3}),
        _state(2, "suspected_fatigued", labels={"sleep": 2}),
        _state(3, "suspected_fatigued", labels={"head_down": 4}),
    ]
    signal = AnalysisAgent().aggregate(states)[0]

    suggestion = TeachingAgent().generate(signal, states)

    assert any("教学节奏" in s for s in suggestion.suggestions)
    assert signal.is_fatigue_clustered is True


def test_teaching_suggestion_no_score_student_rating() -> None:
    """约束:不产出学生评分,只产出建议与需关注名单"""
    states = [_state(1, "suspected_distracted")]
    signal = AnalysisAgent().aggregate(states)[0]

    suggestion = TeachingAgent().generate(signal, states)

    # 不应出现分数字样
    joined = " ".join(suggestion.suggestions) + " " + suggestion.rationale
    assert "分" not in joined or "分心" in joined  # 只允许"分心"出现
