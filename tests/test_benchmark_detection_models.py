from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tools.benchmark_detection_models import (
    DetectionBenchmarkConfig,
    _extract_validation_metrics,
    run_detection_benchmark,
)


class _FakeYOLO:
    calls: list[tuple[str, dict]] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.trainer = SimpleNamespace(save_dir=Path("/tmp") / weights.replace(".", "_"))

    def train(self, **kwargs):
        self.calls.append((self.weights, kwargs))
        return SimpleNamespace()

    def val(self, **kwargs):
        return SimpleNamespace(
            results_dict={
                "metrics/precision(B)": 0.7,
                "metrics/recall(B)": 0.6,
                "metrics/mAP50(B)": 0.8,
                "metrics/mAP50-95(B)": 0.5,
            }
        )


def test_extract_validation_metrics_uses_ultralytics_keys() -> None:
    results = SimpleNamespace(
        results_dict={
            "metrics/precision(B)": 0.7,
            "metrics/recall(B)": 0.6,
            "metrics/mAP50(B)": 0.8,
            "metrics/mAP50-95(B)": 0.5,
        }
    )

    assert _extract_validation_metrics(results) == {
        "precision": 0.7,
        "recall": 0.6,
        "map50": 0.8,
        "map50_95": 0.5,
        "per_class": [],
    }


def test_extract_validation_metrics_includes_per_class_metrics() -> None:
    results = SimpleNamespace(
        names={0: "read", 1: "write"},
        results_dict={
            "metrics/precision(B)": 0.7,
            "metrics/recall(B)": 0.6,
            "metrics/mAP50(B)": 0.8,
            "metrics/mAP50-95(B)": 0.5,
        },
        box=SimpleNamespace(
            p=[0.91, 0.82],
            r=[0.71, 0.62],
            ap50=[0.88, 0.77],
            ap=[0.55, 0.44],
        ),
    )

    assert _extract_validation_metrics(results)["per_class"] == [
        {"class_id": 0, "class_name": "read", "precision": 0.91, "recall": 0.71, "map50": 0.88, "map50_95": 0.55},
        {"class_id": 1, "class_name": "write", "precision": 0.82, "recall": 0.62, "map50": 0.77, "map50_95": 0.44},
    ]


def test_run_detection_benchmark_writes_summary(tmp_path: Path) -> None:
    _FakeYOLO.calls = []
    output_json = tmp_path / "benchmark.json"
    config = DetectionBenchmarkConfig(
        data="dataset.yaml",
        models=("yolov8n.pt", "yolov8s.pt"),
        project=str(tmp_path / "runs"),
        epochs=1,
        batch=2,
        imgsz=320,
        fraction=0.01,
        output_json=str(output_json),
        yolo_cls=_FakeYOLO,
    )

    summary = run_detection_benchmark(config)

    assert output_json.exists()
    assert summary["dataset"] == "dataset.yaml"
    assert [item["weights"] for item in summary["runs"]] == ["yolov8n.pt", "yolov8s.pt"]
    assert summary["runs"][0]["metrics"]["map50"] == 0.8
    assert "per_class" in summary["runs"][0]["metrics"]
    assert _FakeYOLO.calls[0][1]["fraction"] == 0.01
