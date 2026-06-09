"""Run repeatable YOLO detector benchmarks for the prepared classroom dataset."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


YOLOFactory = Callable[[str], Any]


@dataclass(frozen=True)
class DetectionBenchmarkConfig:
    data: str
    models: Sequence[str]
    project: str = "runs/detect_benchmarks"
    epochs: int = 1
    batch: int = 2
    imgsz: int = 640
    fraction: float = 1.0
    device: str = ""
    output_json: str = "runs/detect_benchmarks/benchmark_summary.json"
    yolo_cls: YOLOFactory | None = None


def _metric_value(results_dict: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in results_dict:
            return float(results_dict[key])
    return 0.0


def _as_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(item) for item in value]


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, list) and class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _extract_per_class_metrics(val_results: Any) -> list[dict[str, Any]]:
    box = getattr(val_results, "box", None)
    if box is None:
        return []
    precision = _as_float_list(getattr(box, "p", None))
    recall = _as_float_list(getattr(box, "r", None))
    map50 = _as_float_list(getattr(box, "ap50", None))
    map50_95 = _as_float_list(getattr(box, "ap", None))
    count = min(len(precision), len(recall), len(map50), len(map50_95))
    names = getattr(val_results, "names", {})
    return [
        {
            "class_id": class_id,
            "class_name": _class_name(names, class_id),
            "precision": round(precision[class_id], 6),
            "recall": round(recall[class_id], 6),
            "map50": round(map50[class_id], 6),
            "map50_95": round(map50_95[class_id], 6),
        }
        for class_id in range(count)
    ]


def _extract_validation_metrics(val_results: Any) -> dict[str, float]:
    """Extract stable detector metrics from Ultralytics validation results."""
    results_dict = getattr(val_results, "results_dict", {}) or {}
    return {
        "precision": round(_metric_value(results_dict, "metrics/precision(B)", "precision"), 6),
        "recall": round(_metric_value(results_dict, "metrics/recall(B)", "recall"), 6),
        "map50": round(_metric_value(results_dict, "metrics/mAP50(B)", "map50"), 6),
        "map50_95": round(_metric_value(results_dict, "metrics/mAP50-95(B)", "map50-95", "map50_95"), 6),
        "per_class": _extract_per_class_metrics(val_results),
    }


def _resolve_save_dir(model: Any, project: str, name: str) -> str:
    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    if save_dir is not None:
        return str(save_dir)
    return str(Path(project) / name)


def _train_kwargs(config: DetectionBenchmarkConfig, name: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "data": config.data,
        "epochs": config.epochs,
        "batch": config.batch,
        "imgsz": config.imgsz,
        "project": config.project,
        "name": name,
        "exist_ok": True,
        "fraction": config.fraction,
    }
    if config.device:
        kwargs["device"] = config.device
    return kwargs


def run_detection_benchmark(config: DetectionBenchmarkConfig) -> dict[str, Any]:
    """Train and validate each configured detector and write a JSON summary."""
    if not config.models:
        raise ValueError("at least one detector model is required")

    yolo_cls = config.yolo_cls
    if yolo_cls is None:
        from ultralytics import YOLO

        yolo_cls = YOLO

    runs: list[dict[str, Any]] = []
    for weights in config.models:
        run_name = Path(weights).stem
        model = yolo_cls(weights)
        train_kwargs = _train_kwargs(config, run_name)
        model.train(**train_kwargs)
        val_results = model.val(data=config.data, imgsz=config.imgsz, batch=config.batch)
        runs.append({
            "weights": weights,
            "run_name": run_name,
            "save_dir": _resolve_save_dir(model, config.project, run_name),
            "train_kwargs": train_kwargs,
            "metrics": _extract_validation_metrics(val_results),
        })

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": config.data,
        "runs": runs,
    }
    output_path = Path(config.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLO detector variants on one dataset.")
    parser.add_argument("--data", default="dataset.yaml")
    parser.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolov8s.pt"])
    parser.add_argument("--project", default="runs/detect_benchmarks")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--device", default="")
    parser.add_argument("--output-json", default="runs/detect_benchmarks/benchmark_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_detection_benchmark(
        DetectionBenchmarkConfig(
            data=args.data,
            models=tuple(args.models),
            project=args.project,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            fraction=args.fraction,
            device=args.device,
            output_json=args.output_json,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
