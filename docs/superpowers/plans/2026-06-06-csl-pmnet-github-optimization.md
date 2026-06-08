# CSL-PMNet GitHub Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the SCB-dataset and related GitHub references to stabilize the classroom-behavior label contract, strengthen detector baselines, harden CSL-PMNet supervision, and keep the real-time state pipeline deployable.

**Architecture:** Keep the current two-stage path: YOLO behavior detection first, then windowed CSL-PMNet / ProxyStateEngine for state inference. Treat external GitHub projects as taxonomy, benchmarking, deployment, and engagement-model references only; do not copy code directly from repositories with restrictive or incompatible licensing. Prefer a small number of explicit dataset variants over one overloaded label space.

**Tech Stack:** Python 3.12, PyTorch, Ultralytics YOLOv8, FastAPI, pytest, JSON/JSONL, optional ONNX/TensorRT.

---

## Requirements Summary

- Make the detector dataset contract explicit and deterministic.
- Resolve the mismatch between `dataset.yaml`, `tools/prepare_scb_hf_yolo.py`, and the behavior/state label mappings.
- Add a detector benchmark that compares at least two YOLO configurations on the same prepared dataset.
- Keep CSL-PMNet weak-label generation aligned with the detector labels and the proxy state rules.
- Make the window-fusion path work from frame JSON to state predictions on CPU.
- Document the dataset license boundaries and the recommended deployment path.

## Acceptance Criteria

- `tools/prepare_scb_hf_yolo.py` produces a manifest and `data.yaml` whose class list matches the actual exported labels.
- A test fails if any label mapping drifts across `dataset.yaml`, `models/model_outputs.py`, and `models/weak_micro_labels.py`.
- `train_detection.py` can run a smoke-sized detector training job and saves `best.pt`.
- `tools/build_csl_from_scb_yolo.py` generates valid JSONL records with `action_ids`, `durations`, `confidences`, `micro_target`, `semantic_target`, `state_target`, and `trend_target`.
- `tools/fuse_yolo_csl_pmnet.py` converts frame JSON into windows and predictions without requiring CUDA.
- `api/app.py` returns stable state payloads for a sample request and preserves the existing proxy fallback.
- `README.md` and `DELIVERY.md` mention the SCB dataset non-commercial restriction and the recommended model choice.

## File Structure

- Modify: `tools/prepare_scb_hf_yolo.py`
- Modify: `dataset.yaml`
- Modify: `models/model_outputs.py`
- Modify: `models/weak_micro_labels.py`
- Modify: `tools/build_csl_from_scb_yolo.py`
- Modify: `tools/fuse_yolo_csl_pmnet.py`
- Modify: `train_detection.py`
- Modify: `infer.py`
- Modify: `api/app.py`
- Modify: `README.md`
- Modify: `DELIVERY.md`
- Create or modify tests:
  - `tests/test_prepare_scb_hf_yolo.py`
  - `tests/test_build_csl_from_scb_yolo.py`
  - `tests/test_fuse_yolo_csl_pmnet.py`
  - `tests/test_train_detection.py`
  - `tests/test_proxy_head.py`
- Create: `tools/benchmark_detection_models.py`

## Reference Repositories

- `Whiffe/SCB-dataset`: class taxonomy and dataset license boundary.
- `Enock02333/student-behavior-detection`: basic YOLO classroom detection flow and evaluation artifacts.
- `ElinLiu0/StudentBehaviorDetection`: real-time inference packaging, TensorRT, and CV-CUDA style acceleration.
- `Guigor020/Student-Attention-Analysis-YOLOv8`: attention-oriented behavior labels.
- `NB-Group/Intelligent-Classroom-System`: classroom application layout and user-facing workflow.
- `nontaphatfirm/Classroom-Behavior-Detector`: multi-model detector comparison structure.
- `ArwaASM/In-classroom-Interaction-Detection`: classroom interaction label design and detector comparison.
- `omidmnezami/Engagement-Recognition`: face-based engagement transfer-learning idea.

---

### Task 1: Lock the Dataset Contract

**Files:**
- Modify: `tools/prepare_scb_hf_yolo.py`
- Modify: `dataset.yaml`
- Modify: `models/model_outputs.py`
- Modify: `models/weak_micro_labels.py`
- Test: `tests/test_prepare_scb_hf_yolo.py`

- [x] **Step 1: Write failing tests for label drift**

Add assertions that compare the exported class list, the repository-level dataset config, and the action/state mappings.

```python
from tools.prepare_scb_hf_yolo import CLASS_NAMES
from models.model_outputs import ACTION_LABELS


def test_exported_labels_are_present_in_action_labels() -> None:
    for label in CLASS_NAMES:
        assert label in ACTION_LABELS
```

- [x] **Step 2: Run the tests and confirm the current mismatch**

Run:

```powershell
python -m pytest tests/test_prepare_scb_hf_yolo.py -q
```

Expected: fail until the taxonomy is made explicit and the repo-level dataset config stops drifting from the exported labels.

- [x] **Step 3: Make the export the source of truth**

Update `tools/prepare_scb_hf_yolo.py` so the generated `data.yaml` is treated as the canonical detector config for the SCB-HF subset. Update `dataset.yaml` to mirror that config or clearly mark it as the alternative full-label experiment config. Do not keep one file as a hidden 7-class default if the actual export is a 6-class subset.

- [x] **Step 4: Reconcile the state-side label tables**

Keep `models/model_outputs.py` and `models/weak_micro_labels.py` aligned with the detector contract. Labels that are not present in the current detector corpus should remain proxy-only or be mapped explicitly to `unknown` until a real source dataset exists.

- [x] **Step 5: Re-run the tests**

Run:

```powershell
python -m pytest tests/test_prepare_scb_hf_yolo.py -q
```

Expected: pass, with deterministic manifest and label consistency.

---

### Task 2: Add Detector Benchmarking

**Files:**
- Create: `tools/benchmark_detection_models.py`
- Modify: `train_detection.py`
- Modify: `infer.py`
- Test: `tests/test_train_detection.py`

- [x] **Step 1: Write benchmark tests for smoke runs**

Add a test that runs a tiny training configuration and asserts the run directory and `best.pt` path are produced.

```python
def test_train_detection_builds_save_dir(tmp_path):
    # Use a very small fraction and short run to validate the integration path.
    ...
```

- [x] **Step 2: Run the current smoke command**

Run:

```powershell
python train_detection.py --epochs 1 --batch 2 --imgsz 640 --fraction 0.01 --data <prepared-dataset>/data.yaml
```

Expected: a short run that produces a run directory and checkpoint path.

- [x] **Step 3: Add a benchmark script**

Create `tools/benchmark_detection_models.py` to compare at least two detector variants on the same prepared dataset, for example `yolov8n` and `yolov8s`. Save a JSON summary with per-class precision, recall, and mAP so the next run is comparable.

- [x] **Step 4: Make inference output machine-readable**

Extend `infer.py` so the JSON export is stable enough for downstream fusion and test assertions. Keep the existing image/video prediction path intact.

- [x] **Step 5: Validate benchmark output**

Run:

```powershell
python -m pytest tests/test_train_detection.py -q
```

Expected: pass, with a benchmarkable smoke path that can be repeated later.

---

### Task 3: Align CSL-PMNet Supervision

**Files:**
- Modify: `models/model_outputs.py`
- Modify: `models/weak_micro_labels.py`
- Modify: `tools/build_csl_from_scb_yolo.py`
- Modify: `evaluate_csl_pmnet.py`
- Modify: `train_csl_pmnet.py`
- Test: `tests/test_build_csl_from_scb_yolo.py`
- Test: `tests/test_csl_dataset_builder.py`
- Test: `tests/test_csl_pmnet_forward.py`
- Test: `tests/test_train_csl_pmnet_early_stopping.py`

- [x] **Step 1: Write alignment tests**

Add tests that confirm the weak-label builder emits the same label ordering and output keys as the model code expects.

```python
def test_csl_record_keys():
    record = build_example_record()
    assert set(record) >= {
        "action_ids",
        "durations",
        "confidences",
        "micro_target",
        "semantic_target",
        "state_target",
        "trend_target",
    }
```

- [x] **Step 2: Run the builder tests**

Run:

```powershell
python -m pytest tests/test_build_csl_from_scb_yolo.py tests/test_csl_dataset_builder.py -q
```

Expected: fail first if any label table is still inconsistent.

- [x] **Step 3: Tighten the weak-label mapping**

Update the mapping logic so unsupported labels are treated explicitly instead of being silently folded into a convenient proxy state. Keep the current rule-based fallback in `api/app.py`, but make it obvious which behavior labels are detector facts and which are higher-level inferences.

- [x] **Step 4: Re-evaluate on a stable holdout**

Use `evaluate_csl_pmnet.py` against a holdout that is not produced from the same weak-label heuristic. The validation target is not only loss reduction; it is consistency between the screenshot baseline and the new report.

- [x] **Step 5: Re-run the full CSL test slice**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py tests/test_train_csl_pmnet_early_stopping.py -q
```

Expected: pass, with the early-stopping branch still available as the recommended deployment checkpoint if it remains better than the resumed checkpoint.

---

### Task 4: Make the Real-Time Path Usable

**Files:**
- Modify: `tools/fuse_yolo_csl_pmnet.py`
- Modify: `api/app.py`
- Modify: `README.md`
- Modify: `DELIVERY.md`
- Modify: `tools/run_csl_after_yolo.sh` if the orchestration needs a smaller runtime contract
- Test: `tests/test_fuse_yolo_csl_pmnet.py`

- [x] **Step 1: Write a fusion test for CPU-only JSON input**

Add a test that feeds a small frame JSON payload into `build_action_windows()` and asserts the output windows and prediction envelope are stable.

```python
def test_build_action_windows_groups_tracks_by_student():
    ...
```

- [x] **Step 2: Run the fusion test**

Run:

```powershell
python -m pytest tests/test_fuse_yolo_csl_pmnet.py -q
```

Expected: fail until the windowing and prediction envelope are deterministic.

- [x] **Step 3: Keep the proxy fallback**

Preserve `ProxyStateEngine` as the fallback path in `api/app.py`. The CSL path can add richer evidence and trend outputs, but a missing or low-confidence model should still return a usable state.

- [x] **Step 4: Document the deployment path**

Update `README.md` and `DELIVERY.md` to say which checkpoint is recommended for deployment, what license limits apply to the SCB dataset, and what the real-time execution order is: detect, track, window, infer, aggregate.

- [x] **Step 5: Verify the API shape**

Run a sample request against the FastAPI service and confirm the response includes the expected state, confidence, and evidence keys.

```powershell
python -m uvicorn api.app:app --reload
```

Expected: the service starts cleanly and serves the documented endpoints.

---

## Risks and Mitigations

- License mismatch: use SCB-dataset and the other repositories as references only unless the local license posture is explicitly acceptable.
- Label drift: keep one authoritative export manifest and test it against the repository-level config.
- Class imbalance: watch rare behaviors like `raise_hand`, `stand`, `phone`, and `sleep` separately instead of hiding them in aggregate metrics.
- Runtime regression: keep the CPU path first-class and add acceleration only after the baseline pipeline is stable.
- Weak-label noise: do not judge CSL-PMNet only by training loss; verify against a manual or at least semi-manual holdout.

## Verification Steps

- `python -m pytest tests/test_prepare_scb_hf_yolo.py tests/test_build_csl_from_scb_yolo.py tests/test_fuse_yolo_csl_pmnet.py tests/test_train_detection.py -q`
- `python train_detection.py --epochs 1 --batch 2 --imgsz 640 --fraction 0.01 --data <prepared-dataset>/data.yaml`
- `python infer.py --source <sample-image-or-video> --weights <best.pt> --no-save-json`
- `python evaluate_csl_pmnet.py --checkpoint <best.pt> --dataset <jsonl> --output <report.json>`
- `python -m uvicorn api.app:app --reload`

## Notes

- The SCB-dataset repository explicitly says the dataset is for academic research and non-commercial use only.
- `ElinLiu0/StudentBehaviorDetection` is useful for acceleration ideas, but its hard-coded deployment details should not be copied as-is.
- `omidmnezami/Engagement-Recognition` is useful as a conceptual reference for engagement transfer learning, not as a modern dependency target.
