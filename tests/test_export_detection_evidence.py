from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from tools.export_detection_evidence import (
    CLASS_TO_PROXY_STATE,
    _matrix_to_rows,
    build_per_class_metrics,
    compute_summary_metrics,
    count_proxy_state_label_support,
    count_yolo_label_support,
    map_class_support_to_state_support,
    normalize_export_paths,
    resolve_dataset_paths,
    write_evidence_artifacts,
)


class _Array:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


def test_build_per_class_metrics_reads_ultralytics_box_arrays() -> None:
    result = SimpleNamespace(
        names={0: "raise_hand", 1: "read"},
        nt_per_image=_Array([2, 1]),
        nt_per_class=_Array([9, 4]),
        box=SimpleNamespace(
            p=_Array([0.8, 0.25]),
            r=_Array([0.5, 0.5]),
            f1=_Array([0.6153846, 0.3333333]),
            ap50=_Array([0.7, 0.2]),
            ap=_Array([0.4, 0.1]),
        ),
    )
    support = {
        "val": {
            0: {"images_with_class": 3, "instances": 10},
            1: {"images_with_class": 2, "instances": 5},
        }
    }

    rows = build_per_class_metrics(result, support["val"])

    assert rows == [
        {
            "class_id": 0,
            "class_name": "raise_hand",
            "images": 2,
            "instances": 9,
            "raw_label_images": 3,
            "raw_label_instances": 10,
            "precision": 0.8,
            "recall": 0.5,
            "f1": 0.615385,
            "map50": 0.7,
            "map50_95": 0.4,
        },
        {
            "class_id": 1,
            "class_name": "read",
            "images": 1,
            "instances": 4,
            "raw_label_images": 2,
            "raw_label_instances": 5,
            "precision": 0.25,
            "recall": 0.5,
            "f1": 0.333333,
            "map50": 0.2,
            "map50_95": 0.1,
        },
    ]


def test_compute_summary_metrics_includes_macro_and_weighted_f1() -> None:
    per_class = [
        {"instances": 10, "f1": 0.6},
        {"instances": 5, "f1": 0.3},
    ]
    result = SimpleNamespace(
        results_dict={
            "metrics/precision(B)": 0.5,
            "metrics/recall(B)": 0.4,
            "metrics/mAP50(B)": 0.3,
            "metrics/mAP50-95(B)": 0.2,
        }
    )

    metrics = compute_summary_metrics(result, per_class)

    assert metrics == {
        "precision": 0.5,
        "recall": 0.4,
        "map50": 0.3,
        "map50_95": 0.2,
        "macro_f1": 0.45,
        "weighted_f1": 0.5,
    }


def test_proxy_state_mapping_covers_current_detector_classes() -> None:
    assert CLASS_TO_PROXY_STATE == {
        "raise_hand": "focused",
        "read": "focused",
        "write": "focused",
        "discuss": "warning",
        "head_down": "distracted",
        "turn_head": "distracted",
    }


def test_count_yolo_label_support_counts_images_and_instances(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    train = labels / "train"
    val = labels / "val"
    train.mkdir(parents=True)
    val.mkdir(parents=True)
    (train / "a.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.3 0.3 0.1 0.1\n",
        encoding="utf-8",
    )
    (train / "b.txt").write_text("1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (val / "c.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    support = count_yolo_label_support(labels_root=labels, class_names=["raise_hand", "read"])

    assert support["train"][0] == {
        "class_id": 0,
        "class_name": "raise_hand",
        "images_with_class": 1,
        "instances": 2,
    }
    assert support["train"][1] == {
        "class_id": 1,
        "class_name": "read",
        "images_with_class": 2,
        "instances": 2,
    }
    assert support["val"][0] == {
        "class_id": 0,
        "class_name": "raise_hand",
        "images_with_class": 1,
        "instances": 1,
    }


def test_map_class_support_to_state_support_rolls_up_instances() -> None:
    class_support = {
        "val": {
            0: {"class_id": 0, "class_name": "raise_hand", "images_with_class": 3, "instances": 10},
            4: {"class_id": 4, "class_name": "head_down", "images_with_class": 2, "instances": 5},
        }
    }

    state_support = map_class_support_to_state_support(class_support)

    assert state_support["val"]["focused"] == {
        "state": "focused",
        "images_with_state": 3,
        "instances": 10,
    }
    assert state_support["val"]["distracted"] == {
        "state": "distracted",
        "images_with_state": 2,
        "instances": 5,
    }


def test_count_proxy_state_label_support_counts_unique_images_and_instances(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    val = labels / "val"
    val.mkdir(parents=True)
    val.joinpath("a.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n1 0.4 0.4 0.1 0.1\n4 0.3 0.3 0.1 0.1\n",
        encoding="utf-8",
    )
    val.joinpath("b.txt").write_text("2 0.2 0.2 0.1 0.1\n", encoding="utf-8")

    support = count_proxy_state_label_support(
        labels_root=labels,
        class_names=["raise_hand", "read", "write", "discuss", "head_down", "turn_head"],
        splits=("val",),
    )

    assert support["val"]["focused"] == {
        "state": "focused",
        "images_with_state": 2,
        "instances": 3,
    }
    assert support["val"]["distracted"] == {
        "state": "distracted",
        "images_with_state": 1,
        "instances": 1,
    }


def test_matrix_to_rows_labels_predicted_rows_and_true_columns() -> None:
    rows = _matrix_to_rows(
        [[5, 1, 2], [0, 3, 4], [6, 7, 8]],
        ["raise_hand", "read"],
    )

    assert rows[0] == ["predicted/true", "raise_hand", "read", "background"]
    assert rows[1] == ["raise_hand", 5, 1, 2]


def test_write_evidence_artifacts_creates_expected_files(tmp_path: Path) -> None:
    output_dir = tmp_path / "evaluation"
    summary = {
        "weights": "runs/detect/exp/weights/best.pt",
        "data": "data/scb_hf_yolo/data.yaml",
        "run_dir": "runs/detect/exp",
        "metrics": {
            "precision": 0.5,
            "recall": 0.4,
            "map50": 0.3,
            "map50_95": 0.2,
            "macro_f1": 0.45,
            "weighted_f1": 0.5,
        },
    }
    per_class = [
        {
            "class_id": 0,
            "class_name": "raise_hand",
            "images": 3,
            "instances": 10,
            "raw_label_images": 3,
            "raw_label_instances": 10,
            "precision": 0.8,
            "recall": 0.5,
            "f1": 0.615385,
            "map50": 0.7,
            "map50_95": 0.4,
        }
    ]
    class_support = {
        "val": {
            0: {"class_id": 0, "class_name": "raise_hand", "images_with_class": 3, "instances": 10},
        }
    }
    state_support = {
        "val": {
            "focused": {"state": "focused", "images_with_state": 3, "instances": 10},
        }
    }
    confusion_matrix = [["actual/pred", "raise_hand"], ["raise_hand", 8]]

    paths = write_evidence_artifacts(
        output_dir=output_dir,
        summary=summary,
        per_class_rows=per_class,
        class_support=class_support,
        state_support=state_support,
        confusion_matrix=confusion_matrix,
    )

    assert (output_dir / "evaluation_summary.json").exists()
    assert (output_dir / "evaluation_report.md").exists()
    assert (output_dir / "per_class_metrics.csv").exists()
    assert (output_dir / "class_sample_counts.csv").exists()
    assert (output_dir / "state_sample_counts.csv").exists()
    assert (output_dir / "confusion_matrix.csv").exists()
    summary_data = json.loads((output_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary_data["metrics"]["macro_f1"] == 0.45
    assert "per_class_metrics.csv" in paths
    report = (output_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "Precision" in report
    assert "raw YOLO label support" in report
    assert "Proxy-State Sample Support" in report
    assert "not state accuracy" in report


def test_resolve_dataset_paths_uses_yaml_path_field(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    (dataset_root / "labels" / "train").mkdir(parents=True)
    (dataset_root / "labels" / "val").mkdir(parents=True)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "path: dataset\ntrain: images/train\nval: images/val\nnc: 2\nnames: ['raise_hand', 'read']\n",
        encoding="utf-8",
    )

    resolved = resolve_dataset_paths(data_yaml)

    assert resolved["dataset_root"] == dataset_root
    assert resolved["labels_root"] == dataset_root / "labels"
    assert resolved["class_names"] == ["raise_hand", "read"]


def test_normalize_export_paths_returns_absolute_paths(tmp_path: Path) -> None:
    weights = tmp_path / "runs" / "detect" / "exp" / "weights" / "best.pt"
    data = tmp_path / "data" / "dataset.yaml"
    run_dir = tmp_path / "runs" / "detect" / "exp"

    normalized = normalize_export_paths(weights, data, run_dir)

    assert normalized["weights"].is_absolute()
    assert normalized["data"].is_absolute()
    assert normalized["run_dir"].is_absolute()
    assert normalized["run_dir"] == run_dir.resolve()
