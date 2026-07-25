# Detection Evaluation Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a repeatable YOLO detection evaluation evidence pipeline that exports confusion matrices, class sample counts, per-class Precision/Recall/F1, and summary metrics so judges can audit model quality beyond one headline score.

**Architecture:** Build a focused CLI under `tools/` that loads a trained YOLO checkpoint, runs Ultralytics validation on the declared dataset, and writes review-friendly JSON/CSV/Markdown artifacts into the run directory. Keep metric extraction isolated from file writing so tests can validate calculations without launching GPU training. Reuse Ultralytics validation objects for P/R/F1 and plots, and compute dataset/state support from YOLO label files for transparent sample accounting.

**Tech Stack:** Python 3.12, Ultralytics YOLO, PyYAML, CSV/JSON standard library, pytest.

---

## Reference Notes From GitHub/Ultralytics

- Ultralytics validation already exposes aggregate detector metrics through `results.results_dict` using keys such as `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, and `metrics/mAP50-95(B)`.
- Ultralytics per-class values are available from the validation result's `box` metric object. The relevant arrays are `box.p`, `box.r`, `box.f1`, `box.ap50`, and `box.ap`.
- Ultralytics validation with `plots=True` writes image evidence such as `confusion_matrix.png`, `confusion_matrix_normalized.png`, PR/P/R/F1 curves, and prediction samples. Those plots are useful for reports, but CSV/JSON exports must come from the validation object and label files rather than OCR/parsing images.
- The project's state terminology is separate from YOLO behavior classes. This plan exports both:
  - Detection class support: `raise_hand`, `read`, `write`, `discuss`, `head_down`, `turn_head`.
  - Proxy state support: a deterministic roll-up from class labels to states, used only for dataset distribution evidence, not as detector accuracy.

## File Structure

- Create `tools/export_detection_evidence.py`: CLI and pure helpers for reading YOLO data configs, counting labels, extracting Ultralytics metrics, exporting JSON/CSV/Markdown evidence.
- Create `tests/test_export_detection_evidence.py`: unit tests for metric extraction, class/state support counting, and artifact serialization using fake validation objects.
- Modify `README.md`: add a short "Evaluation evidence" command block pointing to the generated files.
- Modify `TRAINING_SUMMARY.md`: add the one-epoch local run's evidence location and explain that one epoch is a smoke-quality baseline, not final performance.

## Output Contract

Default command:

```powershell
.\.venv\Scripts\python.exe tools\export_detection_evidence.py `
  --weights runs\detect\local_scb_hf_once\weights\best.pt `
  --data data\scb_hf_yolo\data.yaml `
  --run-dir runs\detect\local_scb_hf_once `
  --device 0 `
  --batch 4 `
  --workers 0
```

Expected output directory:

```text
runs/detect/local_scb_hf_once/evaluation/
  evaluation_summary.json
  evaluation_report.md
  per_class_metrics.csv
  class_sample_counts.csv
  state_sample_counts.csv
  confusion_matrix.csv
```

The existing Ultralytics plots remain in the run directory:

```text
runs/detect/local_scb_hf_once/
  confusion_matrix.png
  confusion_matrix_normalized.png
  BoxF1_curve.png
  BoxPR_curve.png
  BoxP_curve.png
  BoxR_curve.png
```

## Data Model

`per_class_metrics.csv`

```csv
class_id,class_name,images,instances,precision,recall,f1,map50,map50_95
0,raise_hand,863,2907,0.332,0.393,0.36,0.311,0.164
```

`class_sample_counts.csv`

```csv
split,class_id,class_name,images_with_class,instances
train,0,raise_hand,2160,8400
val,0,raise_hand,863,2907
```

`state_sample_counts.csv`

```csv
split,state,images_with_state,instances
train,focused,5200,18400
val,focused,1860,11771
```

`evaluation_summary.json`

```json
{
  "weights": "runs/detect/local_scb_hf_once/weights/best.pt",
  "data": "data/scb_hf_yolo/data.yaml",
  "run_dir": "runs/detect/local_scb_hf_once",
  "metrics": {
    "precision": 0.14434,
    "recall": 0.28932,
    "map50": 0.12234,
    "map50_95": 0.06773,
    "macro_f1": 0.16821,
    "weighted_f1": 0.19044
  },
  "artifacts": {
    "per_class_metrics_csv": "evaluation/per_class_metrics.csv",
    "class_sample_counts_csv": "evaluation/class_sample_counts.csv",
    "state_sample_counts_csv": "evaluation/state_sample_counts.csv",
    "confusion_matrix_csv": "evaluation/confusion_matrix.csv",
    "confusion_matrix_png": "../confusion_matrix.png"
  }
}
```

The numeric values above are illustrative. The implementation must write actual values from the current validation run.

---

### Task 1: Add Pure Evidence Helpers

**Files:**
- Create: `tools/export_detection_evidence.py`
- Test: `tests/test_export_detection_evidence.py`

- [ ] **Step 1: Write failing tests for metric extraction**

Create `tests/test_export_detection_evidence.py` with:

```python
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tools.export_detection_evidence import (
    CLASS_TO_PROXY_STATE,
    build_per_class_metrics,
    compute_summary_metrics,
)


class _Array:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


def test_build_per_class_metrics_reads_ultralytics_box_arrays() -> None:
    result = SimpleNamespace(
        names={0: "raise_hand", 1: "read"},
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
            "images": 3,
            "instances": 10,
            "precision": 0.8,
            "recall": 0.5,
            "f1": 0.615385,
            "map50": 0.7,
            "map50_95": 0.4,
        },
        {
            "class_id": 1,
            "class_name": "read",
            "images": 2,
            "instances": 5,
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: fail with `ModuleNotFoundError: No module named 'tools.export_detection_evidence'`.

- [ ] **Step 3: Implement minimal metric helpers**

Create `tools/export_detection_evidence.py` with:

```python
from __future__ import annotations

from typing import Any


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
    count = min(len(precision), len(recall), len(f1), len(map50), len(map50_95))
    names = getattr(val_results, "names", {})

    rows: list[dict[str, Any]] = []
    for class_id in range(count):
        support = val_support.get(class_id, {})
        rows.append({
            "class_id": class_id,
            "class_name": _class_name(names, class_id),
            "images": int(support.get("images_with_class", 0)),
            "instances": int(support.get("instances", 0)),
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit**

```powershell
git add tools/export_detection_evidence.py tests/test_export_detection_evidence.py
git commit -m "feat: add detection evidence metric helpers"
```

---

### Task 2: Add Dataset Support Counting

**Files:**
- Modify: `tools/export_detection_evidence.py`
- Modify: `tests/test_export_detection_evidence.py`

- [ ] **Step 1: Write failing tests for YOLO label support counting**

Append to `tests/test_export_detection_evidence.py`:

```python
import json

from tools.export_detection_evidence import (
    count_yolo_label_support,
    map_class_support_to_state_support,
)


def test_count_yolo_label_support_counts_images_and_instances(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    train = labels / "train"
    val = labels / "val"
    train.mkdir(parents=True)
    val.mkdir(parents=True)
    (train / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    (train / "b.txt").write_text("1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (val / "c.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    support = count_yolo_label_support(labels_root=labels, class_names=["raise_hand", "read"])

    assert support["train"][0] == {"class_id": 0, "class_name": "raise_hand", "images_with_class": 1, "instances": 2}
    assert support["train"][1] == {"class_id": 1, "class_name": "read", "images_with_class": 2, "instances": 2}
    assert support["val"][0] == {"class_id": 0, "class_name": "raise_hand", "images_with_class": 1, "instances": 1}


def test_map_class_support_to_state_support_rolls_up_instances() -> None:
    class_support = {
        "val": {
            0: {"class_id": 0, "class_name": "raise_hand", "images_with_class": 3, "instances": 10},
            4: {"class_id": 4, "class_name": "head_down", "images_with_class": 2, "instances": 5},
        }
    }

    state_support = map_class_support_to_state_support(class_support)

    assert state_support["val"]["focused"] == {"state": "focused", "images_with_state": 3, "instances": 10}
    assert state_support["val"]["distracted"] == {"state": "distracted", "images_with_state": 2, "instances": 5}
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: fail because `count_yolo_label_support` and `map_class_support_to_state_support` are not defined.

- [ ] **Step 3: Implement label support counting**

Add to `tools/export_detection_evidence.py`:

```python
from pathlib import Path


def count_yolo_label_support(
    labels_root: Path,
    class_names: list[str],
    splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, dict[int, dict[str, int | str]]]:
    support: dict[str, dict[int, dict[str, int | str]]] = {}
    for split in splits:
        split_dir = labels_root / split
        split_support = {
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
                    split_support[class_id]["images_with_class"] = int(split_support[class_id]["images_with_class"]) + 1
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: `5 passed`.

- [ ] **Step 5: Commit**

```powershell
git add tools/export_detection_evidence.py tests/test_export_detection_evidence.py
git commit -m "feat: count detector class and proxy state support"
```

---

### Task 3: Add CSV/JSON/Markdown Artifact Writers

**Files:**
- Modify: `tools/export_detection_evidence.py`
- Modify: `tests/test_export_detection_evidence.py`

- [ ] **Step 1: Write failing tests for artifact writing**

Append to `tests/test_export_detection_evidence.py`:

```python
import csv
import json

from tools.export_detection_evidence import write_evidence_artifacts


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
    assert json.loads((output_dir / "evaluation_summary.json").read_text(encoding="utf-8"))["metrics"]["macro_f1"] == 0.45
    assert "per_class_metrics.csv" in paths
    assert "Precision" in (output_dir / "evaluation_report.md").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: fail because `write_evidence_artifacts` is not defined.

- [ ] **Step 3: Implement artifact writers**

Add to `tools/export_detection_evidence.py`:

```python
import csv
import json
from pathlib import Path
from typing import Sequence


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


def _render_markdown_report(summary: dict[str, Any], per_class_rows: list[dict[str, Any]]) -> str:
    metrics = summary["metrics"]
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
        "| Class | Images | Instances | Precision | Recall | F1 | mAP50 | mAP50-95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in per_class_rows:
        lines.append(
            f"| {row['class_name']} | {row['images']} | {row['instances']} | "
            f"{row['precision']:.6f} | {row['recall']:.6f} | {row['f1']:.6f} | "
            f"{row['map50']:.6f} | {row['map50_95']:.6f} |"
        )
    lines.extend([
        "",
        "## Audit Notes",
        "",
        "- Precision/Recall/F1 are exported from Ultralytics validation metrics, not inferred from screenshots.",
        "- Class and proxy-state sample counts are computed directly from YOLO label files.",
        "- Confusion matrix images are retained for visual review; `confusion_matrix.csv` provides numeric audit data when available.",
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
        ["class_id", "class_name", "images", "instances", "precision", "recall", "f1", "map50", "map50_95"],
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
    report_path.write_text(_render_markdown_report(summary, per_class_rows), encoding="utf-8")

    return {
        "evaluation_summary.json": str(summary_path),
        "per_class_metrics.csv": str(per_class_path),
        "class_sample_counts.csv": str(class_counts_path),
        "state_sample_counts.csv": str(state_counts_path),
        "confusion_matrix.csv": str(confusion_path),
        "evaluation_report.md": str(report_path),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```powershell
git add tools/export_detection_evidence.py tests/test_export_detection_evidence.py
git commit -m "feat: export detection evaluation evidence artifacts"
```

---

### Task 4: Add CLI Validation Runner

**Files:**
- Modify: `tools/export_detection_evidence.py`
- Modify: `tests/test_export_detection_evidence.py`

- [ ] **Step 1: Write failing tests for data config resolution**

Append to `tests/test_export_detection_evidence.py`:

```python
import yaml

from tools.export_detection_evidence import resolve_dataset_paths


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: fail because `resolve_dataset_paths` is not defined.

- [ ] **Step 3: Implement config resolution and CLI entry point**

Add to `tools/export_detection_evidence.py`:

```python
import argparse
from datetime import datetime, timezone

import yaml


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


def _extract_confusion_matrix(val_results: Any, class_names: list[str]) -> list[list[Any]]:
    matrix_obj = getattr(val_results, "confusion_matrix", None)
    matrix = getattr(matrix_obj, "matrix", None)
    if matrix is None:
        return [["actual/pred", *class_names]]
    if hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    labels = [*class_names, "background"]
    rows = [["actual/pred", *labels[: len(matrix[0]) if matrix else len(labels)]]]
    for idx, row in enumerate(matrix):
        label = labels[idx] if idx < len(labels) else str(idx)
        rows.append([label, *[int(value) if float(value).is_integer() else round(float(value), 6) for value in row]])
    return rows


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

    dataset = resolve_dataset_paths(data)
    class_support = count_yolo_label_support(dataset["labels_root"], dataset["class_names"])
    state_support = map_class_support_to_state_support(class_support)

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
        "timestamp": datetime.now(timezone.utc).isoformat(),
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
    paths = write_evidence_artifacts(
        output_dir=output_dir,
        summary=summary,
        per_class_rows=per_class,
        class_support=class_support,
        state_support=state_support,
        confusion_matrix=confusion_matrix,
    )
    summary["written_files"] = paths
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
```

- [ ] **Step 4: Run helper tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Run the CLI on the local trained checkpoint**

Run:

```powershell
.\.venv\Scripts\python.exe tools\export_detection_evidence.py `
  --weights runs\detect\local_scb_hf_once\weights\best.pt `
  --data data\scb_hf_yolo\data.yaml `
  --run-dir runs\detect\local_scb_hf_once `
  --device 0 `
  --batch 4 `
  --workers 0
```

Expected:

```text
runs/detect/local_scb_hf_once/evaluation/evaluation_summary.json
runs/detect/local_scb_hf_once/evaluation/evaluation_report.md
runs/detect/local_scb_hf_once/evaluation/per_class_metrics.csv
runs/detect/local_scb_hf_once/evaluation/class_sample_counts.csv
runs/detect/local_scb_hf_once/evaluation/state_sample_counts.csv
runs/detect/local_scb_hf_once/evaluation/confusion_matrix.csv
```

- [ ] **Step 6: Commit**

```powershell
git add tools/export_detection_evidence.py tests/test_export_detection_evidence.py runs/detect/local_scb_hf_once/evaluation
git commit -m "feat: add detection evidence export CLI"
```

Do not commit binary model checkpoints unless the user explicitly requests packaging artifacts in git.

---

### Task 5: Update Documentation for Judges

**Files:**
- Modify: `README.md`
- Modify: `TRAINING_SUMMARY.md`

- [ ] **Step 1: Add README command block**

Modify `README.md` under the detector benchmarking or training notes section:

````markdown
Evaluation evidence for reports:

```powershell
.\.venv\Scripts\python.exe tools\export_detection_evidence.py `
  --weights runs\detect\local_scb_hf_once\weights\best.pt `
  --data data\scb_hf_yolo\data.yaml `
  --run-dir runs\detect\local_scb_hf_once `
  --device 0 `
  --batch 4 `
  --workers 0
```

This writes `evaluation_summary.json`, `per_class_metrics.csv`,
`class_sample_counts.csv`, `state_sample_counts.csv`,
`confusion_matrix.csv`, and `evaluation_report.md` under the run's
`evaluation/` folder. Use these files together with Ultralytics plots
(`confusion_matrix.png`, PR/F1 curves) so reports disclose per-class
support and avoid relying on a single aggregate score.
```
````

- [ ] **Step 2: Add TRAINING_SUMMARY note**

Append to `TRAINING_SUMMARY.md`:

```markdown
## Local Evidence Export

The local one-epoch smoke run at `runs/detect/local_scb_hf_once` is intended to
prove the training/evaluation pipeline, not to claim final model quality.
For judge-facing materials, export and cite the following evidence:

- `evaluation/evaluation_summary.json`
- `evaluation/per_class_metrics.csv`
- `evaluation/class_sample_counts.csv`
- `evaluation/state_sample_counts.csv`
- `evaluation/confusion_matrix.csv`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `BoxF1_curve.png`
- `BoxPR_curve.png`

Required interpretation: discuss per-class Precision/Recall/F1 and sample
support. Do not report only a headline accuracy or mAP value.
```

- [ ] **Step 3: Run docs-related checks**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py tests\test_train_detection.py -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```powershell
git add README.md TRAINING_SUMMARY.md
git commit -m "docs: document judge-facing evaluation evidence"
```

---

## Verification Checklist

- [ ] `.\.venv\Scripts\python.exe -m pytest tests\test_export_detection_evidence.py tests\test_train_detection.py -q` passes.
- [ ] `tools/export_detection_evidence.py` runs against `runs/detect/local_scb_hf_once/weights/best.pt`.
- [ ] `evaluation_summary.json` contains aggregate metrics plus macro/weighted F1.
- [ ] `per_class_metrics.csv` contains every class with Precision/Recall/F1.
- [ ] `class_sample_counts.csv` includes train and val support by detector class.
- [ ] `state_sample_counts.csv` includes train and val support by proxy state.
- [ ] `confusion_matrix.csv` exists and is paired with `confusion_matrix.png`.
- [ ] README and training summary tell readers not to rely on headline accuracy alone.

## Risks And Mitigations

- **Risk:** Ultralytics internal result attributes change between versions.
  **Mitigation:** Keep extraction helpers defensive and unit-tested with fake objects; read from `results_dict` first for aggregate metrics.
- **Risk:** Confusion matrix object shape includes a background row/column.
  **Mitigation:** Export labels including `background` when matrix dimensions exceed class count.
- **Risk:** Proxy state counts are mistaken for state accuracy.
  **Mitigation:** Label the artifact as sample/support distribution only and document that YOLO validates behavior classes, while proxy states are a rule roll-up.
- **Risk:** One-epoch metrics look weak.
  **Mitigation:** State clearly that this run verifies the pipeline; final claims require a longer training run with the same evidence export.

## Self-Review

- Spec coverage: covers confusion matrix, class/state sample counts, per-class Precision/Recall/F1, summary metrics, documentation, and verification.
- Placeholder scan: no TBD/TODO/fill-in steps remain.
- Type consistency: helper names are consistent across tasks: `build_per_class_metrics`, `compute_summary_metrics`, `count_yolo_label_support`, `map_class_support_to_state_support`, `write_evidence_artifacts`, `resolve_dataset_paths`, and `run_export`.
- Scope check: limited to detection evaluation evidence; CSL-PMNet evaluation expansion is intentionally outside this plan.
