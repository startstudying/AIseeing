from __future__ import annotations

from twin import build_profiles, build_student_profile
from twin.student_profile import StudentDigitalTwin
from agent.types import StudentWindowState


def _state(
    student_id: int,
    start: float,
    state: str,
    semantic: str = "attentive",
    trend: str = "stable",
) -> StudentWindowState:
    return StudentWindowState(
        student_id=student_id,
        window_start=start,
        window_end=start + 20.0,
        state=state,
        state_confidence=0.85,
        semantic_behavior=semantic,
        trend=trend,
        evidence={},
    )


def test_empty_windows_returns_unknown_profile() -> None:
    profile = build_student_profile(1, [])

    assert profile.student_id == 1
    assert profile.participation_level == "unknown"
    assert profile.total_windows == 0
    assert profile.attention_pattern == {}


def test_high_participation_when_engaged_dominant() -> None:
    windows = [
        _state(1, 0.0, "active_engaged"),
        _state(1, 20.0, "active_engaged"),
        _state(1, 40.0, "active_engaged"),
        _state(1, 60.0, "passive_engaged"),
    ]

    profile = build_student_profile(1, windows)

    assert profile.participation_level == "high"
    assert profile.dominant_state == "active_engaged"
    assert profile.attention_pattern["attentive"] == 1.0


def test_at_risk_when_fatigued_ratio_high() -> None:
    windows = [
        _state(2, 0.0, "active_engaged"),
        _state(2, 20.0, "suspected_fatigued", semantic="fatigued"),
        _state(2, 40.0, "suspected_fatigued", semantic="fatigued"),
        _state(2, 60.0, "suspected_fatigued", semantic="fatigued"),
    ]

    profile = build_student_profile(2, windows)

    assert profile.participation_level == "at_risk"
    assert profile.attention_pattern["fatigued"] == 0.75


def test_behavior_transition_counts_state_changes() -> None:
    windows = [
        _state(3, 0.0, "active_engaged"),
        _state(3, 20.0, "active_engaged"),
        _state(3, 40.0, "suspected_distracted"),
        _state(3, 60.0, "suspected_fatigued"),
    ]

    profile = build_student_profile(3, windows)

    # active_engaged -> active_engaged ×1, -> suspected_distracted ×1
    assert profile.behavior_transition["active_engaged"]["active_engaged"] == 1
    assert profile.behavior_transition["active_engaged"]["suspected_distracted"] == 1
    # suspected_distracted -> suspected_fatigued ×1
    assert profile.behavior_transition["suspected_distracted"]["suspected_fatigued"] == 1


def test_fatigue_curve_preserves_time_order() -> None:
    windows = [
        _state(4, 40.0, "suspected_distracted"),
        _state(4, 0.0, "active_engaged"),
        _state(4, 20.0, "active_engaged"),
    ]

    profile = build_student_profile(4, windows)

    starts = [p["window_start"] for p in profile.fatigue_curve]
    assert starts == [0.0, 20.0, 40.0]
    assert profile.fatigue_curve[0]["state"] == "active_engaged"
    assert profile.fatigue_curve[2]["state"] == "suspected_distracted"


def test_build_profiles_groups_multiple_students() -> None:
    states = [
        _state(1, 0.0, "active_engaged"),
        _state(1, 20.0, "active_engaged"),
        _state(2, 0.0, "suspected_fatigued", semantic="fatigued"),
        _state(2, 20.0, "suspected_fatigued", semantic="fatigued"),
    ]

    profiles = build_profiles(states)

    assert set(profiles.keys()) == {1, 2}
    assert profiles[1].participation_level == "high"
    assert profiles[2].participation_level == "at_risk"
    assert isinstance(profiles[1], StudentDigitalTwin)
