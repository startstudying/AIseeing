# Today Completed Work Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record what was completed on 2026-06-06 for the AIseeing classroom behavior / CSL-PMNet work, with completed status, changed files, verification evidence, and remaining dataset follow-up separated clearly.

**Architecture:** Today's work kept the project on the two-stage path: YOLO classroom behavior detection first, then CSL-PMNet / proxy state inference over detection windows. GitHub projects were treated as references and dataset leads; implementation stayed inside the local repository with explicit tests and docs.

**Tech Stack:** Python 3.12, PyTorch, Ultralytics YOLO, FastAPI, pytest, JSON/JSONL, Markdown.

---

## Overall Status

- [x] CSL-PMNet / GitHub optimization implementation plan completed.
- [x] Detector label contract moved to a fixed 6-class SCB-HF subset.
- [x] CSL-PMNet weak-label and YOLO-to-CSL data generation path tightened.
- [x] YOLO frame JSON to CSL-PMNet window fusion path added.
- [x] Detector benchmark tooling added.
- [x] Inference JSON output made stable for downstream fusion.
- [x] README / DELIVERY updated with dataset license boundary and deployment notes.
- [x] GitHub classroom dataset acquisition plan written.
- [ ] GitHub dataset acquisition plan has not been executed yet: no new clone/download/conversion was performed for CCNUZFW/SCBehavior in this step.

## Verification Evidence

- [x] Fresh full test run completed on 2026-06-06:

```powershell
python -m pytest -q
```

Result: exit code `0`.

- [x] The completed implementation plan has all task steps checked:

```powershell
rg -n "^- \[[ x]\]" docs/superpowers/plans/2026-06-06-csl-pmnet-github-optimization.md
```

Result: all listed steps in `2026-06-06-csl-pmnet-github-optimization.md` are `[x]`.

---

### Task 1: GitHub Reference Research

**Files:**
- Create: `docs/superpowers/plans/2026-06-06-csl-pmnet-github-optimization.md`
- Create: `docs/superpowers/plans/2026-06-06-classroom-dataset-github-acquisition.md`

- [x] **Step 1: Investigate classroom behavior / engagement GitHub projects**

Reviewed and ranked these references for dataset, detection flow, real-time deployment, system packaging, and engagement modeling:

```text
Whiffe/SCB-dataset
Enock02333/student-behavior-detection
ElinLiu0/StudentBehaviorDetection
Guigor020/Student-Attention-Analysis-YOLOv8
NB-Group/Intelligent-Classroom-System
nontaphatfirm/Classroom-Behavior-Detector
ArwaASM/In-classroom-Interaction-Detection
omidmnezami/Engagement-Recognition
CCNUZFW/SCBehavior
```

- [x] **Step 2: Convert research into an executable optimization plan**

Saved the completed implementation plan:

```text
docs/superpowers/plans/2026-06-06-csl-pmnet-github-optimization.md
```

- [x] **Step 3: Convert dataset leads into a separate acquisition plan**

Saved the dataset acquisition plan:

```text
docs/superpowers/plans/2026-06-06-classroom-dataset-github-acquisition.md
```

Status: plan is written; execution is pending.

---

### Task 2: Lock SCB-HF Detector Dataset Contract

**Files:**
- Modify: `dataset.yaml`
- Create: `tools/prepare_scb_hf_yolo.py`
- Create: `tests/test_prepare_scb_hf_yolo.py`

- [x] **Step 1: Fix detector label contract**

The detector contract is now fixed to this 6-class subset:

```text
raise_hand
read
write
discuss
head_down
turn_head
```

- [x] **Step 2: Add SCB-HF preparation script**

Created `tools/prepare_scb_hf_yolo.py` to merge selected SCB-HF zip subsets and remap their source class IDs into the unified 6-class YOLO taxonomy.

- [x] **Step 3: Add label drift tests**

Created `tests/test_prepare_scb_hf_yolo.py` to catch drift between the prepared dataset labels and the model/action label contract.

---

### Task 3: Build YOLO to CSL-PMNet Data Path

**Files:**
- Create: `tools/build_csl_from_scb_yolo.py`
- Modify: `tools/build_csl_pmnet_dataset.py`
- Create: `tests/test_build_csl_from_scb_yolo.py`
- Modify: `tests/test_csl_dataset_builder.py`

- [x] **Step 1: Generate CSL-PMNet JSONL from YOLO labels**

Created `tools/build_csl_from_scb_yolo.py` so prepared YOLO labels can produce CSL-PMNet records with:

```text
action_ids
durations
confidences
micro_target
semantic_target
state_target
trend_target
source
```

- [x] **Step 2: Reject unsupported action labels explicitly**

Updated `tools/build_csl_pmnet_dataset.py` so unsupported labels raise a `ValueError` instead of silently mapping to the wrong state.

- [x] **Step 3: Add tests for CSL record shape and label alignment**

Added tests covering generated JSONL structure and label consistency.

---

### Task 4: Add Detector Benchmark and Stable Inference Output

**Files:**
- Create: `tools/benchmark_detection_models.py`
- Modify: `train_detection.py`
- Modify: `infer.py`
- Create: `tests/test_benchmark_detection_models.py`
- Create: `tests/test_train_detection.py`
- Create: `tests/test_infer_json.py`

- [x] **Step 1: Make detector training testable**

Updated `train_detection.py` to expose a callable `train_detection(args, yolo_cls=None)` path and return:

```text
save_dir
best_pt
```

- [x] **Step 2: Add repeatable detector benchmark tooling**

Created `tools/benchmark_detection_models.py` with support for multiple YOLO weights and aggregate/per-class metric extraction.

- [x] **Step 3: Stabilize inference JSON**

Updated `infer.py` so downstream tools can rely on stable detection JSON fields such as:

```text
class_id
class_name
label
confidence
bbox
```

---

### Task 5: Add YOLO to CSL-PMNet Fusion Path

**Files:**
- Create: `tools/fuse_yolo_csl_pmnet.py`
- Create: `tests/test_fuse_yolo_csl_pmnet.py`

- [x] **Step 1: Group detection frames into action windows**

Created `build_action_windows()` to group frame-level YOLO detections by student/track and time window.

- [x] **Step 2: Load CSL-PMNet checkpoint on CPU or CUDA**

Added `load_csl_model()` for checkpoint loading and model initialization.

- [x] **Step 3: Emit state prediction envelopes**

Added `predict_windows()` so fused windows expose:

```text
window_start
window_end
state
confidence
evidence
trend
prediction
```

---

### Task 6: Keep API and Deployment Path Documented

**Files:**
- Modify: `README.md`
- Modify: `DELIVERY.md`
- Modify: `tests/test_api.py`
- Create: `tools/run_csl_after_yolo.sh`

- [x] **Step 1: Document SCB-HF and CSL-PMNet notes**

Updated README with the 6-class SCB-HF detector subset, non-commercial SCB license boundary, stable inference JSON, and CSL-PMNet deployment checkpoint selection rule.

- [x] **Step 2: Update delivery document**

Updated DELIVERY with the execution order:

```text
detect -> track -> window -> infer -> aggregate
```

- [x] **Step 3: Preserve API health and proxy fallback coverage**

Kept `/health` and existing proxy behavior covered by tests.

---

### Task 7: Dataset Search Plan Completed, Execution Pending

**Files:**
- Create: `docs/superpowers/plans/2026-06-06-classroom-dataset-github-acquisition.md`

- [x] **Step 1: Rank usable dataset sources**

Ranked likely dataset paths:

```text
1. Existing local data/scb_hf_yolo baseline
2. Whiffe/SCB-dataset / SCB5 expansion path
3. CCNUZFW/SCBehavior for lookup and stand supplement
4. nontaphatfirm/Classroom-Behavior-Detector as workflow reference
5. Engagement datasets such as DAiSEE only for state calibration
```

- [x] **Step 2: Write execution plan for acquisition and validation**

The plan includes inventory docs, source registry updates, dataset audit tool, clone validation, label mapping, conversion, smoke training, and final recommendation report.

- [ ] **Step 3: Execute acquisition**

Not done today in this step. No new GitHub dataset clone or dataset conversion has been performed from that acquisition plan.

---

## Changed / Added Files Observed

Key implementation files:

```text
dataset.yaml
infer.py
train_detection.py
train_csl_pmnet.py
tools/prepare_scb_hf_yolo.py
tools/build_csl_from_scb_yolo.py
tools/fuse_yolo_csl_pmnet.py
tools/benchmark_detection_models.py
tools/build_csl_pmnet_dataset.py
README.md
DELIVERY.md
```

Key tests:

```text
tests/test_prepare_scb_hf_yolo.py
tests/test_build_csl_from_scb_yolo.py
tests/test_fuse_yolo_csl_pmnet.py
tests/test_train_detection.py
tests/test_benchmark_detection_models.py
tests/test_infer_json.py
tests/test_csl_dataset_builder.py
tests/test_api.py
```

Key plans:

```text
docs/superpowers/plans/2026-06-06-csl-pmnet-github-optimization.md
docs/superpowers/plans/2026-06-06-classroom-dataset-github-acquisition.md
docs/superpowers/plans/2026-06-06-today-completed-work.md
```

## Remaining Work

- [ ] Execute the GitHub dataset acquisition plan.
- [ ] Clone/audit `CCNUZFW/SCBehavior` into a separate raw directory if license and file integrity are acceptable.
- [ ] Add dataset source inventory docs and source registry entries.
- [ ] Convert any usable supplemental data into a named YOLO variant without overwriting `data/scb_hf_yolo`.
- [ ] Run supplemental smoke training only after audit and conversion pass.

