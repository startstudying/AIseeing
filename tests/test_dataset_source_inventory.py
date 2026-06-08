from __future__ import annotations

import json
from pathlib import Path

from tools.audit_dataset_source import audit_path


REQUIRED_SOURCES = [
    "Whiffe/SCB-dataset",
    "CCNUZFW/SCBehavior",
    "nontaphatfirm/Classroom-Behavior-Detector",
    "Enock02333/student-behavior-detection",
    "ArwaASM/In-classroom-Interaction-Detection",
    "Guigor020/Student-Attention-Analysis-YOLOv8",
    "omidmnezami/Engagement-Recognition",
]


def test_dataset_source_inventory_mentions_required_repos() -> None:
    text = Path("docs/datasets/classroom_dataset_sources.md").read_text(encoding="utf-8")
    for source in REQUIRED_SOURCES:
        assert source in text


def test_inventory_records_license_or_use_boundary() -> None:
    text = Path("docs/datasets/classroom_dataset_sources.md").read_text(encoding="utf-8").lower()
    assert "license" in text or "use" in text
    assert "non-commercial" in text or "verify" in text


def test_download_sources_include_ranked_github_datasets() -> None:
    sources = json.loads(Path("data/download_sources.json").read_text(encoding="utf-8"))
    assert sources["scbehavior_ccnuzfw"]["type"] == "git"
    assert sources["scbehavior_ccnuzfw"]["target_dir"] == "data/scbehavior_ccnuzfw_raw"
    assert "verify" in sources["scbehavior_ccnuzfw"]["license"].lower()
    assert sources["classroom_behavior_detector_ref"]["type"] == "reference"


def test_audit_dataset_source_counts_files(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "classes.txt").write_text("read\nwrite\n", encoding="utf-8")
    (tmp_path / "images" / "a.jpg").write_bytes(b"fake")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = audit_path(tmp_path)

    assert report["exists"] is True
    assert report["image_count"] == 1
    assert report["yolo_label_count"] == 1
    assert report["yolo_class_counts"] == {"0": 1}
