# CSL-PMNet Plan Supervision Report

Generated: 2026-06-05

## Scope

Supervised plan:

- `docs/superpowers/plans/2026-06-03-csl-pmnet-model-upgrade.md`

This report tracks what is proven in the current workspace, what remains unproven, and what is blocked by environment access.

## Local Verification

Verified commands:

```powershell
python -m pytest tests/test_check_remote_training_status.py tests/test_classroom_prototypes.py tests/test_csl_losses.py tests/test_csl_pmnet_forward.py tests/test_evaluate_csl_pmnet.py tests/test_train_csl_pmnet_smoke.py -q
```

Result:

- 44 tests passed.

```powershell
python -m pytest tests/ -q
```

Result:

- 138 tests passed.

## Plan Status

Implementation objectives verified locally:

- Task 1: `prototype_semantic_matrix()` exists and is covered by tests.
- Task 2: prototype loss is semantic-target-driven and covered by tests.
- Task 3: semantic evaluation uses multi-label sigmoid/F1 logic and is covered by tests.
- Task 4: `CSLPMNet.predict()` creates tensors on the model device and is covered by tests.
- Task 5: all-False temporal masks produce zero features and are covered by tests.
- Task 6: duration/confidence inputs are sanitized before projection and are covered by tests.
- Task 7: focused model tests and full test suite pass.

Historical TDD red-phase steps were replayed with temporary pytest monkeypatches that simulate missing implementations without changing source files:

- Task 1 red replay removed `prototype_semantic_matrix`; `tests/test_classroom_prototypes.py` failed during import as expected.
- Task 2 red replay removed `CSLPMNetLoss.build_prototype_target` and `prototype_alignment_loss`; the two targeted loss tests failed as expected.
- Task 3 red replay removed `_binarize_semantic_targets` and `_macro_f1_multilabel`; `tests/test_evaluate_csl_pmnet.py` failed during import as expected.
- Task 5 red replay replaced temporal memory output with non-zero features; the all-False mask test failed as expected.

Commit steps in the plan are not completed in this supervision pass. The repository is currently on `master` with mixed uncommitted and untracked changes, so committing requires an explicit integration decision.

## Remote Training Heartbeat

Required remote target:

- Host: `10.0.219.237`
- Port: `31743`
- YOLO PID file: `/data/runs/logs/scb_behavior_yolov8m_e120.pid`
- YOLO log: `/data/runs/logs/scb_behavior_yolov8m_e120.log`
- YOLO artifact dir: `/data/runs/detect/scb_behavior_yolov8m_e120`
- CSL watcher PID file: `/data/runs/logs/csl_after_yolo.pid`
- CSL log: `/data/runs/logs/csl_after_yolo.log`
- CSL artifact dir: `/data/csl_pmnet_runs/scb_real_z100_e100_es`

Current remote status:

- Blocked: `AISEEING_SSH_PASSWORD` is not set in this thread environment.
- `tools/check_remote_training_status.py --mode full` exits with `AISEEING_SSH_PASSWORD is required`.
- Existing local heartbeat error files show previous SSH attempts failed with `Permission denied (publickey,password)`.
- No credentials were printed.

Checker status:

- `tools/check_remote_training_status.py` now reads the requested PID files instead of relying on hard-coded PIDs.
- It checks YOLO/CSL logs, artifact directories, `best.pt`, `last.pt`, YOLO `results.csv`, CSL `eval_report.json`, and anomaly keywords including OOM and Traceback.
- Local checker tests passed:

```powershell
python -m pytest tests/test_check_remote_training_status.py -q
```

Result:

- 2 tests passed.

```powershell
python -m py_compile tools/check_remote_training_status.py
```

Result:

- Passed.

Required next remote check when credentials are available:

```powershell
python tools/check_remote_training_status.py --mode full
```

The remote report must include, at minimum:

- YOLO PID, process state, current epoch/progress, log path.
- CSL watcher PID, process state, log path.
- If YOLO is complete: `results.csv`, `best.pt`, `last.pt`, per-class/mAP status.
- If CSL is complete: `eval_report.json`, `best.pt`, `last.pt`, key F1 status.
- Any OOM, Traceback, exited process, missing artifact, or failed evaluation, plus a recommended next step.

## Current Decision Needed

Local implementation is verified by tests. Remaining plan completion work is integration:

- Choose whether to commit only plan-relevant files, keep the current dirty workspace as-is, or defer commits until unrelated changes are separated.
