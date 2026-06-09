from __future__ import annotations

import json
from pathlib import Path

from models.model_outputs import ACTION_LABELS, MICRO_ACTIONS, SEMANTIC_BEHAVIORS


def _write_label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_build_csl_from_scb_yolo_writes_valid_jsonl_windows(tmp_path: Path) -> None:
    from tools.build_csl_from_scb_yolo import build_csl_from_yolo

    src = tmp_path / "yolo"
    _write_label(src / "labels" / "train" / "clipA_0001.txt", "0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.2 0.2\n")
    _write_label(src / "labels" / "train" / "clipA_0002.txt", "2 0.3 0.3 0.2 0.2\n")
    _write_label(src / "labels" / "val" / "clipB_0001.txt", "3 0.3 0.3 0.2 0.2\n4 0.2 0.2 0.2 0.2\n")

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    summary = build_csl_from_yolo(src, train_jsonl, val_jsonl, window_size=2)

    assert summary["records"]["train"] == 1
    assert summary["records"]["val"] == 1
    record = json.loads(train_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert record["action_ids"] == [
        ACTION_LABELS.index("raise_hand"),
        ACTION_LABELS.index("read"),
        ACTION_LABELS.index("write"),
    ]
    assert len(record["durations"]) == len(record["action_ids"])
    assert len(record["confidences"]) == len(record["action_ids"])
    assert len(record["micro_target"]) == len(MICRO_ACTIONS)
    assert len(record["semantic_target"]) == len(SEMANTIC_BEHAVIORS)
    assert isinstance(record["state_target"], int)
    assert isinstance(record["trend_target"], int)


def test_build_csl_from_scb_yolo_rejects_unknown_class_id(tmp_path: Path) -> None:
    from tools.build_csl_from_scb_yolo import build_csl_from_yolo

    src = tmp_path / "yolo"
    _write_label(src / "labels" / "train" / "bad.txt", "9 0.5 0.5 0.2 0.2\n")

    try:
        build_csl_from_yolo(src, tmp_path / "train.jsonl", tmp_path / "val.jsonl")
    except ValueError as exc:
        assert "unknown YOLO class id" in str(exc)
    else:
        raise AssertionError("expected unknown class id to raise ValueError")


def test_build_csl_from_scb_yolo_groups_after_subset_prefix(tmp_path: Path) -> None:
    from tools.build_csl_from_scb_yolo import build_csl_from_yolo

    src = tmp_path / "yolo"
    _write_label(src / "labels" / "train" / "hand_read_write_1001001.txt", "0 0.5 0.5 0.2 0.2\n")
    _write_label(src / "labels" / "train" / "hand_read_write_1001002.txt", "1 0.5 0.5 0.2 0.2\n")
    _write_label(src / "labels" / "train" / "hand_read_write_2001001.txt", "2 0.5 0.5 0.2 0.2\n")

    summary = build_csl_from_yolo(
        src,
        tmp_path / "train.jsonl",
        tmp_path / "val.jsonl",
        window_size=8,
    )

    assert summary["records"]["train"] == 2
