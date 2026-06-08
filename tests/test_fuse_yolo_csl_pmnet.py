from __future__ import annotations

from dataclasses import dataclass

from tools.fuse_yolo_csl_pmnet import build_action_windows, predict_windows


@dataclass(frozen=True)
class _FakePrediction:
    state: str
    state_confidence: float
    micro_behaviors: list[str]
    semantic_behavior: str
    trend: str
    evidence: dict
    all_logits: dict


class _FakeModel:
    def predict(self, actions):
        return _FakePrediction(
            state="active_engaged",
            state_confidence=0.8123,
            micro_behaviors=["head_up"],
            semantic_behavior="attentive",
            trend="stable",
            evidence={"total_actions": len(actions)},
            all_logits={"state": [0.1, 0.2]},
        )


def test_build_action_windows_groups_tracks_into_csl_actions() -> None:
    frames = [
        {
            "frame_index": 0,
            "timestamp": 0.0,
            "tracks": [
                {"track_id": 7, "bbox": [0, 0, 10, 10], "label": "read", "score": 0.9},
            ],
        },
        {
            "frame_index": 1,
            "timestamp": 1.0,
            "tracks": [
                {"track_id": 7, "bbox": [1, 0, 10, 10], "label": "write", "score": 0.8},
                {"track_id": 9, "bbox": [5, 5, 10, 10], "label": "turn_head", "score": 0.7},
            ],
        },
    ]

    windows = build_action_windows(frames, window_seconds=2.0, step_seconds=2.0)

    assert len(windows) == 2
    track7 = next(w for w in windows if w["student_id"] == 7)
    assert track7["actions"] == [
        {"label": "read", "duration": 1.0, "confidence": 0.9},
        {"label": "write", "duration": 1.0, "confidence": 0.8},
    ]
    track9 = next(w for w in windows if w["student_id"] == 9)
    assert track9["actions"] == [
        {"label": "turn_head", "duration": 1.0, "confidence": 0.7},
    ]


def test_build_action_windows_ignores_unknown_labels_by_default() -> None:
    frames = [
        {
            "frame_index": 0,
            "timestamp": 0.0,
            "tracks": [
                {"track_id": 1, "bbox": [0, 0, 1, 1], "label": "teacher", "score": 1.0},
                {"track_id": 1, "bbox": [0, 0, 1, 1], "label": "read", "score": 1.0},
            ],
        },
    ]

    windows = build_action_windows(frames, window_seconds=2.0)

    assert windows[0]["actions"] == [
        {"label": "read", "duration": 1.0, "confidence": 1.0},
    ]


def test_predict_windows_returns_stable_state_envelope() -> None:
    windows = [
        {
            "student_id": 7,
            "start_time": 0.0,
            "end_time": 20.0,
            "actions": [{"label": "read", "duration": 1.0, "confidence": 0.9}],
        }
    ]

    result = predict_windows(_FakeModel(), windows)[0]

    assert result["student_id"] == 7
    assert result["window_start"] == 0.0
    assert result["window_end"] == 20.0
    assert result["state"] == "active_engaged"
    assert result["confidence"] == 0.8123
    assert result["trend"] == "stable"
    assert result["evidence"] == {"total_actions": 1}
    assert result["prediction"]["semantic_behavior"] == "attentive"
