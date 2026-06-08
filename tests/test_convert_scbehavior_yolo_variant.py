from __future__ import annotations

import json
from pathlib import Path

from tools.convert_scbehavior_yolo_variant import CLASS_NAMES, convert_yolo_tree


def test_scbehavior_ccnuzfw_mapping_exists() -> None:
    ontology = json.loads(Path("data/action_ontology.json").read_text(encoding="utf-8"))
    mapping = ontology["dataset_mappings"]["scbehavior_ccnuzfw"]
    assert mapping == {
        "read": "read",
        "write": "write",
        "lookup": "lookup",
        "raise_hand": "raise_hand",
        "turn_head": "turn_head",
        "stand": "stand",
        "discuss": "discuss",
    }


def test_convert_yolo_tree_writes_variant_manifest_and_data_yaml(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    out = tmp_path / "out"
    (src / "SCBehavior_YOLO" / "images" / "train").mkdir(parents=True)
    (src / "SCBehavior_YOLO" / "labels" / "train").mkdir(parents=True)
    (src / "SCBehavior_YOLO" / "images" / "train" / "a.jpg").write_bytes(b"fake")
    (src / "SCBehavior_YOLO" / "labels" / "train" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    summary = convert_yolo_tree(src, out)

    assert summary["class_names"] == CLASS_NAMES
    assert summary["copied_images"] == 1
    assert summary["copied_labels"] == 1
    assert out.joinpath("images", "train", "a.jpg").exists()
    assert out.joinpath("labels", "train", "a.txt").exists()
    assert json.loads(out.joinpath("dataset_manifest.json").read_text(encoding="utf-8")) == summary
    data_yaml = out.joinpath("data.yaml").read_text(encoding="utf-8")
    assert "nc: 7" in data_yaml
    for class_name in CLASS_NAMES:
        assert f"  - {class_name}" in data_yaml


def test_convert_yolo_tree_rejects_label_class_outside_contract(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    out = tmp_path / "out"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    (src / "images" / "train" / "bad.jpg").write_bytes(b"fake")
    (src / "labels" / "train" / "bad.txt").write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    try:
        convert_yolo_tree(src, out)
    except ValueError as exc:
        assert "outside the 7-class SCBehavior contract" in str(exc)
    else:
        raise AssertionError("Expected invalid class id to raise ValueError")
