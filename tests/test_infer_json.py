from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from infer import result_to_json_payload


def _box(cls_id: int, conf: float, xyxy: list[float]) -> SimpleNamespace:
    return SimpleNamespace(
        cls=torch.tensor([cls_id], dtype=torch.float32),
        conf=torch.tensor([conf], dtype=torch.float32),
        xyxy=torch.tensor([xyxy], dtype=torch.float32),
    )


def test_result_to_json_payload_is_stable_for_downstream_fusion() -> None:
    result = SimpleNamespace(
        path="sample.jpg",
        boxes=[
            _box(1, 0.87654, [1.111, 2.222, 3.333, 4.444]),
            _box(5, 0.5, [10.0, 11.0, 12.0, 13.0]),
        ],
    )

    payload = result_to_json_payload(result, {1: "read", 5: "turn_head"})

    assert payload == {
        "source": str(Path("sample.jpg")),
        "detections": [
            {
                "class_id": 1,
                "class_name": "read",
                "label": "read",
                "confidence": 0.8765,
                "bbox_xyxy": [1.11, 2.22, 3.33, 4.44],
            },
            {
                "class_id": 5,
                "class_name": "turn_head",
                "label": "turn_head",
                "confidence": 0.5,
                "bbox_xyxy": [10.0, 11.0, 12.0, 13.0],
            },
        ],
    }


def test_result_to_json_payload_handles_empty_boxes() -> None:
    result = SimpleNamespace(path="empty.jpg", boxes=None)

    assert result_to_json_payload(result, {}) == {
        "source": str(Path("empty.jpg")),
        "detections": [],
    }
