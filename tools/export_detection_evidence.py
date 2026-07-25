from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import yaml


CLASS_TO_PROXY_STATE = {
    "raise_hand": "focused",
    "read": "focused",
    "write": "focused",
    "discuss": "warning",
    "head_down": "distracted",
    "turn_head": "distracted",
}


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


def _metric_value(results_dict: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in results_dict:
            return round(float(results_dict[key]), 6)
    return 0.0


def build_per_class_metrics(
    val_results: Any,
    val_support: dict[int, dict[str, int]],
) -> list[dict[str, Any]]:
    box = getattr(val_results, "box", None)
    if box is None:
        return []

    precision = _as_float_list(getattr(box, "p", None))
    recall = _as_float_list(getattr(box, "r", None))
    f1 = _as_float_list(getattr(box, "f1", None))
    map50 = _as_float_list(getattr(box, "ap50", None))
    map50_95 = _as_float_list(getattr(box, "ap", None))
    validated_images = _as_float_list(getattr(val_results, "nt_per_image", None))
    validated_instances = _as_float_list(getattr(val_results, "nt_per_class", None))
    count = min(len(precision), len(recall), len(f1), len(map50), len(map50_95))
    names = getattr(val_results, "names", {})

    rows: list[dict[str, Any]] = []
    for class_id in range(count):
        support = val_support.get(class_id, {})
        raw_images = int(support.get("images_with_class", 0))
        raw_instances = int(support.get("instances", 0))
        rows.append({
            "class_id": class_id,
            "class_name": _class_name(names, class_id),
            "images": int(validated_images[class_id]) if class_id < len(validated_images) else raw_images,
            "instances": int(validated_instances[class_id]) if class_id < len(validated_instances) else raw_instances,
            "raw_label_images": raw_images,
            "raw_label_instances": raw_instances,
            "precision": round(precision[class_id], 6),
            "recall": round(recall[class_id], 6),
            "f1": round(f1[class_id], 6),
            "map50": round(map50[class_id], 6),
            "map50_95": round(map50_95[class_id], 6),
        })
    return rows


def compute_summary_metrics(
    val_results: Any,
    per_class_rows: list[dict[str, Any]],
) -> dict[str, float]:
    results_dict = getattr(val_results, "results_dict", {}) or {}
    total_instances = sum(int(row["instances"]) for row in per_class_rows)
    macro_f1 = (
        sum(float(row["f1"]) for row in per_class_rows) / len(per_class_rows)
        if per_class_rows
        else 0.0
    )
    weighted_f1 = (
        sum(float(row["f1"]) * int(row["instances"]) for row in per_class_rows) / total_instances
        if total_instances
        else 0.0
    )
    return {
        "precision": _metric_value(results_dict, "metrics/precision(B)", "precision"),
        "recall": _metric_value(results_dict, "metrics/recall(B)", "recall"),
        "map50": _metric_value(results_dict, "metrics/mAP50(B)", "map50"),
        "map50_95": _metric_value(results_dict, "metrics/mAP50-95(B)", "map50_95", "map50-95"),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
    }


def count_yolo_label_support(
    labels_root: Path,
    class_names: list[str],
    splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, dict[int, dict[str, int | str]]]:
    support: dict[str, dict[int, dict[str, int | str]]] = {}
    for split in splits:
        split_dir = labels_root / split
        split_support: dict[int, dict[str, int | str]] = {
            class_id: {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "images_with_class": 0,
                "instances": 0,
            }
            for class_id in range(len(class_names))
        }
        if split_dir.exists():
            for label_file in sorted(split_dir.glob("*.txt")):
                seen_in_image: set[int] = set()
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    class_id = int(float(parts[0]))
                    if class_id not in split_support:
                        continue
                    split_support[class_id]["instances"] = int(split_support[class_id]["instances"]) + 1
                    seen_in_image.add(class_id)
                for class_id in seen_in_image:
                    split_support[class_id]["images_with_class"] = (
                        int(split_support[class_id]["images_with_class"]) + 1
                    )
        support[split] = split_support
    return support


def map_class_support_to_state_support(
    class_support: dict[str, dict[int, dict[str, int | str]]],
) -> dict[str, dict[str, dict[str, int | str]]]:
    state_support: dict[str, dict[str, dict[str, int | str]]] = {}
    for split, split_support in class_support.items():
        state_rows: dict[str, dict[str, int | str]] = {}
        for row in split_support.values():
            class_name = str(row["class_name"])
            state = CLASS_TO_PROXY_STATE.get(class_name)
            if state is None:
                continue
            target = state_rows.setdefault(
                state,
                {"state": state, "images_with_state": 0, "instances": 0},
            )
            target["images_with_state"] = int(target["images_with_state"]) + int(row["images_with_class"])
            target["instances"] = int(target["instances"]) + int(row["instances"])
        state_support[split] = state_rows
    return state_support


def count_proxy_state_label_support(
    labels_root: Path,
    class_names: list[str],
    splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, dict[str, dict[str, int | str]]]:
    state_support: dict[str, dict[str, dict[str, int | str]]] = {}
    for split in splits:
        split_dir = labels_root / split
        split_support: dict[str, dict[str, int | str]] = {}
        if split_dir.exists():
            for label_file in sorted(split_dir.glob("*.txt")):
                seen_states: set[str] = set()
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    class_id = int(float(parts[0]))
                    if class_id < 0 or class_id >= len(class_names):
                        continue
                    state = CLASS_TO_PROXY_STATE.get(class_names[class_id])
                    if state is None:
                        continue
                    target = split_support.setdefault(
                        state,
                        {"state": state, "images_with_state": 0, "instances": 0},
                    )
                    target["instances"] = int(target["instances"]) + 1
                    seen_states.add(state)
                for state in seen_states:
                    split_support[state]["images_with_state"] = int(
                        split_support[state]["images_with_state"]
                    ) + 1
        state_support[split] = split_support
    return state_support


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _flatten_class_support(class_support: dict[str, dict[int, dict[str, int | str]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, split_support in class_support.items():
        for row in split_support.values():
            rows.append({"split": split, **row})
    return rows


def _flatten_state_support(state_support: dict[str, dict[str, dict[str, int | str]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, split_support in state_support.items():
        for row in split_support.values():
            rows.append({"split": split, **row})
    return rows


def _write_confusion_matrix_csv(path: Path, matrix: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(matrix)


def _render_markdown_report(
    summary: dict[str, Any],
    per_class_rows: list[dict[str, Any]],
    state_support: dict[str, dict[str, dict[str, int | str]]],
) -> str:
    metrics = summary["metrics"]
    state_rows = _flatten_state_support(state_support)
    lines = [
        "# Detection Evaluation Evidence",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Precision | {metrics['precision']:.6f} |",
        f"| Recall | {metrics['recall']:.6f} |",
        f"| mAP50 | {metrics['map50']:.6f} |",
        f"| mAP50-95 | {metrics['map50_95']:.6f} |",
        f"| Macro F1 | {metrics['macro_f1']:.6f} |",
        f"| Weighted F1 | {metrics['weighted_f1']:.6f} |",
        "",
        "## Per-Class Metrics",
        "",
        "| Class | Eval Images | Eval Instances | Raw Label Images | Raw Label Instances | Precision | Recall | F1 | mAP50 | mAP50-95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in per_class_rows:
        lines.append(
            f"| {row['class_name']} | {row['images']} | {row['instances']} | "
            f"{row['raw_label_images']} | {row['raw_label_instances']} | "
            f"{row['precision']:.6f} | {row['recall']:.6f} | {row['f1']:.6f} | "
            f"{row['map50']:.6f} | {row['map50_95']:.6f} |"
        )
    lines.extend([
        "",
        "## Proxy-State Sample Support",
        "",
        "| Split | State | Images | Instances |",
        "| --- | --- | ---: | ---: |",
    ])
    for row in state_rows:
        lines.append(
            f"| {row['split']} | {row['state']} | {row['images_with_state']} | {row['instances']} |"
        )
    lines.extend([
        "",
        "## Audit Notes",
        "",
        "- Precision/Recall/F1 are exported from Ultralytics validation metrics, not inferred from screenshots.",
        "- Class and proxy-state sample counts are raw YOLO label support computed directly from label files; Ultralytics validation may remove duplicate labels or ignore corrupt images before metric calculation.",
        "- Proxy-state sample support is a deterministic label roll-up for dataset distribution only, not state accuracy.",
        "- In `confusion_matrix.csv`, rows are predicted classes and columns are true classes, matching Ultralytics detection confusion matrix plots.",
    ])
    return "\n".join(lines) + "\n"


def write_evidence_artifacts(
    output_dir: Path,
    summary: dict[str, Any],
    per_class_rows: list[dict[str, Any]],
    class_support: dict[str, dict[int, dict[str, int | str]]],
    state_support: dict[str, dict[str, dict[str, int | str]]],
    confusion_matrix: list[list[Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "evaluation_summary.json"
    per_class_path = output_dir / "per_class_metrics.csv"
    class_counts_path = output_dir / "class_sample_counts.csv"
    state_counts_path = output_dir / "state_sample_counts.csv"
    confusion_path = output_dir / "confusion_matrix.csv"
    report_path = output_dir / "evaluation_report.md"

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        per_class_path,
        per_class_rows,
        [
            "class_id",
            "class_name",
            "images",
            "instances",
            "raw_label_images",
            "raw_label_instances",
            "precision",
            "recall",
            "f1",
            "map50",
            "map50_95",
        ],
    )
    _write_csv(
        class_counts_path,
        _flatten_class_support(class_support),
        ["split", "class_id", "class_name", "images_with_class", "instances"],
    )
    _write_csv(
        state_counts_path,
        _flatten_state_support(state_support),
        ["split", "state", "images_with_state", "instances"],
    )
    _write_confusion_matrix_csv(confusion_path, confusion_matrix)
    report_path.write_text(_render_markdown_report(summary, per_class_rows, state_support), encoding="utf-8")

    return {
        "evaluation_summary.json": str(summary_path),
        "per_class_metrics.csv": str(per_class_path),
        "class_sample_counts.csv": str(class_counts_path),
        "state_sample_counts.csv": str(state_counts_path),
        "confusion_matrix.csv": str(confusion_path),
        "evaluation_report.md": str(report_path),
    }


def resolve_dataset_paths(data_yaml: Path) -> dict[str, Any]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_path = config.get("path", ".")
    dataset_root = Path(raw_path)
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    names = config.get("names", [])
    if isinstance(names, dict):
        class_names = [str(names[i]) for i in sorted(names)]
    else:
        class_names = [str(name) for name in names]

    return {
        "dataset_root": dataset_root,
        "labels_root": dataset_root / "labels",
        "class_names": class_names,
    }


def normalize_export_paths(weights: Path, data: Path, run_dir: Path) -> dict[str, Path]:
    return {
        "weights": weights.resolve(),
        "data": data.resolve(),
        "run_dir": run_dir.resolve(),
    }


def _matrix_to_rows(matrix: Any, class_names: list[str]) -> list[list[Any]]:
    if matrix is None:
        return [["actual/pred", *class_names]]
    if hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    if not matrix:
        return [["actual/pred", *class_names]]

    labels = [*class_names, "background"]
    column_count = len(matrix[0])
    header_labels = labels[:column_count]
    rows = [["predicted/true", *header_labels]]
    for idx, row in enumerate(matrix):
        label = labels[idx] if idx < len(labels) else str(idx)
        normalized_row = []
        for value in row:
            number = float(value)
            normalized_row.append(int(number) if number.is_integer() else round(number, 6))
        rows.append([label, *normalized_row])
    return rows


def _extract_confusion_matrix(val_results: Any, class_names: list[str]) -> list[list[Any]]:
    matrix_obj = getattr(val_results, "confusion_matrix", None)
    if matrix_obj is None:
        metrics_obj = getattr(val_results, "metrics", None)
        matrix_obj = getattr(metrics_obj, "confusion_matrix", None)
    matrix = getattr(matrix_obj, "matrix", None)
    return _matrix_to_rows(matrix, class_names)


def run_export(
    weights: Path,
    data: Path,
    run_dir: Path,
    device: str = "",
    batch: int = 4,
    workers: int = 0,
    imgsz: int = 640,
) -> dict[str, Any]:
    from ultralytics import YOLO

    paths = normalize_export_paths(weights, data, run_dir)
    weights = paths["weights"]
    data = paths["data"]
    run_dir = paths["run_dir"]

    dataset = resolve_dataset_paths(data)
    class_support = count_yolo_label_support(dataset["labels_root"], dataset["class_names"])
    state_support = count_proxy_state_label_support(dataset["labels_root"], dataset["class_names"])

    model = YOLO(str(weights))
    val_kwargs: dict[str, Any] = {
        "data": str(data),
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "plots": True,
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "exist_ok": True,
    }
    if device:
        val_kwargs["device"] = device

    val_results = model.val(**val_kwargs)
    per_class = build_per_class_metrics(val_results, class_support.get("val", {}))
    metrics = compute_summary_metrics(val_results, per_class)
    confusion_matrix = _extract_confusion_matrix(val_results, dataset["class_names"])

    output_dir = run_dir / "evaluation"
    summary = {
        "weights": str(weights),
        "data": str(data),
        "run_dir": str(run_dir),
        "metrics": metrics,
        "artifacts": {
            "per_class_metrics_csv": "evaluation/per_class_metrics.csv",
            "class_sample_counts_csv": "evaluation/class_sample_counts.csv",
            "state_sample_counts_csv": "evaluation/state_sample_counts.csv",
            "confusion_matrix_csv": "evaluation/confusion_matrix.csv",
            "confusion_matrix_png": "confusion_matrix.png",
            "confusion_matrix_normalized_png": "confusion_matrix_normalized.png",
        },
    }
    written_paths = write_evidence_artifacts(
        output_dir=output_dir,
        summary=summary,
        per_class_rows=per_class,
        class_support=class_support,
        state_support=state_support,
        confusion_matrix=confusion_matrix,
    )
    summary["written_files"] = written_paths
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export auditable YOLO detection evaluation evidence.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_export(
        weights=Path(args.weights),
        data=Path(args.data),
        run_dir=Path(args.run_dir),
        device=args.device,
        batch=args.batch,
        workers=args.workers,
        imgsz=args.imgsz,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
