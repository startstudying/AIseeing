# CSL-PMNet Model Upgrade Implementation Plan

> **Execution mode:** Run this plan manually or inline in the current Codex session by default. Agentic automation is optional only when the automation launcher is available; do not block implementation on subagent startup.

**Goal:** Turn the current CSL-PMNet baseline into a stronger trainable model core by fixing prototype supervision, aligning semantic evaluation, making inference device-safe, and tightening sequence edge cases.

**Architecture:** Keep the current action-sequence-only boundary. Upgrade the model by improving training objectives and boundary behavior inside `models/`, `tools/`, `train_csl_pmnet.py`, and `evaluate_csl_pmnet.py`; do not touch API, report generation, YOLO, pose deployment, UI, or competition materials.

**Tech Stack:** Python, PyTorch, pytest, JSONL dataset pipeline.

**Supervision status (2026-06-05):** Local implementation is present and verified by focused and full pytest runs. Historical red-phase checks were replayed with temporary pytest monkeypatches that simulate missing implementations without changing source files. Plan supervision and remaining verification work were committed as `c6145f8`; unrelated workspace changes remain unstaged.

---

## File Structure

- Modify: `models/classroom_prototypes.py`
  - Add semantic prototype matrix derived from existing `BehaviorPrototype.semantic_weights`.
- Modify: `models/csl_losses.py`
  - Replace uniform prototype alignment with semantic-target-driven prototype supervision.
- Modify: `evaluate_csl_pmnet.py`
  - Make semantic evaluation match BCE multi-label training instead of single-label argmax only.
- Modify: `models/csl_pmnet.py`
  - Make `predict()` create tensors on the same device as model parameters.
- Modify: `models/temporal_memory_encoder.py`
  - Make all-False mask samples produce zero sequence features instead of dummy-token features.
- Modify: `models/action_sequence_encoder.py`
  - Clamp confidence and use log-scaled duration before projection.
- Create/Modify tests:
  - `tests/test_classroom_prototypes.py`
  - `tests/test_csl_losses.py`
  - `tests/test_csl_pmnet_forward.py`
  - `tests/test_evaluate_csl_pmnet.py`

---

### Task 1: Prototype Supervision Matrix

**Files:**
- Modify: `models/classroom_prototypes.py`
- Test: `tests/test_classroom_prototypes.py`

- [x] **Step 1: Write failing tests for semantic prototype matrix**

Add these tests to `tests/test_classroom_prototypes.py`:

```python
from models.classroom_prototypes import (
    DEFAULT_PROTOTYPES,
    prototype_semantic_matrix,
)
from models.model_outputs import SEMANTIC_BEHAVIORS


def test_prototype_semantic_matrix_shape() -> None:
    matrix = prototype_semantic_matrix()
    assert len(matrix) == len(DEFAULT_PROTOTYPES)
    assert all(len(row) == len(SEMANTIC_BEHAVIORS) for row in matrix)


def test_prototype_semantic_matrix_uses_existing_weights() -> None:
    matrix = prototype_semantic_matrix()
    assert matrix[0] == list(DEFAULT_PROTOTYPES[0].semantic_weights)
```

- [x] **Step 2: Run tests and verify failure** _(replayed via temporary pytest monkeypatch; failed as expected)_

Run:

```powershell
python -m pytest tests/test_classroom_prototypes.py -q
```

Expected: FAIL because `prototype_semantic_matrix` does not exist.

- [x] **Step 3: Add semantic matrix helper**

Add this function after `prototype_target_matrix()` in `models/classroom_prototypes.py`:

```python
def prototype_semantic_matrix() -> list[list[float]]:
    """Return semantic weights for each behavior prototype.

    Shape:
        (len(DEFAULT_PROTOTYPES), len(SEMANTIC_BEHAVIORS))
    """
    return [list(p.semantic_weights) for p in DEFAULT_PROTOTYPES]
```

- [x] **Step 4: Run tests and verify pass**

Run:

```powershell
python -m pytest tests/test_classroom_prototypes.py -q
```

Expected: PASS.

- [x] **Step 5: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add models/classroom_prototypes.py tests/test_classroom_prototypes.py
git commit -m "feat: expose semantic prototype matrix"
```

---

### Task 2: Replace Uniform Prototype Loss

**Files:**
- Modify: `models/csl_losses.py`
- Test: `tests/test_csl_losses.py`

- [x] **Step 1: Write failing tests for target-driven prototype loss**

Add these tests to `tests/test_csl_losses.py`:

```python
import torch

from models.csl_losses import CSLPMNetLoss
from models.model_outputs import SEMANTIC_BEHAVIORS


def test_build_prototype_target_is_not_uniform_for_specific_semantic_target() -> None:
    loss_fn = CSLPMNetLoss()
    semantic_target = torch.zeros(1, len(SEMANTIC_BEHAVIORS))
    semantic_target[0, list(SEMANTIC_BEHAVIORS).index("engaged_discussion")] = 1.0

    proto_target = loss_fn.build_prototype_target(semantic_target)

    assert proto_target.shape[0] == 1
    assert torch.allclose(proto_target.sum(dim=-1), torch.ones(1))
    uniform = torch.full_like(proto_target, 1.0 / proto_target.shape[-1])
    assert not torch.allclose(proto_target, uniform)


def test_prototype_loss_prefers_matching_target_distribution() -> None:
    loss_fn = CSLPMNetLoss(prototype_weight=1.0)
    target = torch.tensor([[0.85, 0.05, 0.05, 0.05]])
    good_logits = torch.tensor([[8.0, 1.0, 1.0, 1.0]])
    bad_logits = torch.tensor([[1.0, 8.0, 1.0, 1.0]])

    good_loss = loss_fn.prototype_alignment_loss(good_logits, target)
    bad_loss = loss_fn.prototype_alignment_loss(bad_logits, target)

    assert good_loss < bad_loss
```

- [x] **Step 2: Run tests and verify failure** _(replayed via temporary pytest monkeypatch; failed as expected)_

Run:

```powershell
python -m pytest tests/test_csl_losses.py -q
```

Expected: FAIL because `build_prototype_target` and `prototype_alignment_loss` do not exist.

- [x] **Step 3: Add target-driven prototype loss**

Modify `models/csl_losses.py`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.classroom_prototypes import prototype_semantic_matrix
from models.model_outputs import CSLPMNetBatchOutput
```

Add these methods inside `CSLPMNetLoss`:

```python
    def build_prototype_target(self, semantic_target: torch.Tensor) -> torch.Tensor:
        """Build prototype distribution from semantic weak targets.

        Args:
            semantic_target: FloatTensor[B, S]

        Returns:
            FloatTensor[B, P], row-normalized prototype target distribution.
        """
        proto_semantic = torch.tensor(
            prototype_semantic_matrix(),
            dtype=semantic_target.dtype,
            device=semantic_target.device,
        )
        scores = semantic_target @ proto_semantic.transpose(0, 1)
        scores = torch.clamp(scores, min=0.0)
        row_sum = scores.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(scores, 1.0 / scores.shape[-1])
        normalized = scores / row_sum.clamp(min=1e-6)
        return torch.where(row_sum > 0, normalized, uniform)

    def prototype_alignment_loss(
        self,
        prototype_logits: torch.Tensor,
        prototype_target: torch.Tensor,
    ) -> torch.Tensor:
        """KL loss from target prototype distribution to predicted logits."""
        log_probs = F.log_softmax(prototype_logits, dim=-1)
        return F.kl_div(log_probs, prototype_target, reduction="batchmean")
```

Replace the current uniform prototype block in `forward()` with:

```python
        if "prototype_target" in targets:
            prototype_target = targets["prototype_target"].to(outputs.prototype_logits.device)
        else:
            prototype_target = self.build_prototype_target(
                targets["semantic_target"].to(outputs.prototype_logits.device)
            )
        loss_prototype = self.prototype_alignment_loss(
            outputs.prototype_logits,
            prototype_target,
        )
```

- [x] **Step 4: Run focused loss tests**

Run:

```powershell
python -m pytest tests/test_csl_losses.py -q
```

Expected: PASS.

- [x] **Step 5: Run model training smoke test**

Run:

```powershell
python -m pytest tests/test_train_csl_pmnet_smoke.py -q
```

Expected: PASS.

- [x] **Step 6: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add models/csl_losses.py tests/test_csl_losses.py
git commit -m "feat: align prototypes with semantic targets"
```

---

### Task 3: Align Semantic Evaluation With BCE Training

**Files:**
- Modify: `evaluate_csl_pmnet.py`
- Create: `tests/test_evaluate_csl_pmnet.py`

- [x] **Step 1: Write failing tests for semantic multi-label metrics**

Create `tests/test_evaluate_csl_pmnet.py`:

```python
from evaluate_csl_pmnet import _binarize_semantic_targets, _macro_f1_multilabel


def test_binarize_semantic_targets_uses_threshold() -> None:
    labels = _binarize_semantic_targets([[0.0, 0.49, 0.5, 0.8]], threshold=0.5)
    assert labels == [[0, 0, 1, 1]]


def test_macro_f1_multilabel_perfect_prediction() -> None:
    y_true = [[1, 0, 1], [0, 1, 0]]
    y_pred = [[1, 0, 1], [0, 1, 0]]
    assert _macro_f1_multilabel(y_true, y_pred) == 1.0
```

- [x] **Step 2: Run tests and verify failure** _(replayed via temporary pytest monkeypatch; failed as expected)_

Run:

```powershell
python -m pytest tests/test_evaluate_csl_pmnet.py -q
```

Expected: FAIL because helper functions do not exist.

- [x] **Step 3: Add semantic metric helpers**

Add these helpers near the metric section in `evaluate_csl_pmnet.py`:

```python
def _binarize_semantic_targets(values: list[list[float]], threshold: float = 0.5) -> list[list[int]]:
    return [[1 if v >= threshold else 0 for v in row] for row in values]


def _macro_f1_multilabel(y_true: list[list[int]], y_pred: list[list[int]]) -> float:
    if not y_true:
        return 0.0
    n_labels = len(y_true[0])
    scores: list[float] = []
    for i in range(n_labels):
        tp = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 1 and label[i] == 1)
        fp = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 1 and label[i] == 0)
        fn = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 0 and label[i] == 1)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return round(sum(scores) / n_labels, 6) if n_labels else 0.0
```

In `evaluate()`, replace semantic collection with sigmoid multi-label logic:

```python
            semantic_prob = torch.sigmoid(outputs.semantic_logits).cpu()
            semantic_pred_multi = (semantic_prob >= 0.5).int().tolist()
            semantic_label_multi = (batch["semantic_target"] >= 0.5).int().tolist()
            all_semantic_preds.extend(semantic_pred_multi)
            all_semantic_labels.extend(semantic_label_multi)
```

Replace semantic macro F1 computation with:

```python
    semantic_macro_f1 = _macro_f1_multilabel(all_semantic_labels, all_semantic_preds)
```

For `per_sample`, store semantic lists instead of one string:

```python
            "semantic_pred": [
                SEMANTIC_BEHAVIORS[j]
                for j, v in enumerate(all_semantic_preds[i])
                if v == 1
            ],
            "semantic_label": [
                SEMANTIC_BEHAVIORS[j]
                for j, v in enumerate(all_semantic_labels[i])
                if v == 1
            ],
```

- [x] **Step 4: Run semantic evaluation tests**

Run:

```powershell
python -m pytest tests/test_evaluate_csl_pmnet.py -q
```

Expected: PASS.

- [x] **Step 5: Run full evaluation-related tests**

Run:

```powershell
python -m pytest tests/test_evaluate_csl_pmnet.py tests/test_train_csl_pmnet_smoke.py -q
```

Expected: PASS.

- [x] **Step 6: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add evaluate_csl_pmnet.py tests/test_evaluate_csl_pmnet.py
git commit -m "fix: evaluate semantic behavior as multi-label"
```

---

### Task 4: Device-Safe Predict

**Files:**
- Modify: `models/csl_pmnet.py`
- Test: `tests/test_csl_pmnet_forward.py`

- [x] **Step 1: Write failing test for predict tensor device**

Add this test to `tests/test_csl_pmnet_forward.py`:

```python
def test_csl_pmnet_predict_uses_model_device() -> None:
    model = CSLPMNet(embed_dim=32, hidden_dim=32, dropout=0.0)
    expected_device = next(model.parameters()).device
    seen_devices = {}
    original_forward = model.forward

    def wrapped_forward(batch):
        seen_devices["action_ids"] = batch["action_ids"].device
        seen_devices["durations"] = batch["durations"].device
        seen_devices["confidences"] = batch["confidences"].device
        seen_devices["mask"] = batch["mask"].device
        return original_forward(batch)

    model.forward = wrapped_forward
    model.predict([{"label": "read", "duration": 1.0, "confidence": 0.9}])

    assert set(seen_devices.values()) == {expected_device}
```

- [x] **Step 2: Run test and verify current behavior**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_uses_model_device -q
```

Expected: PASS on CPU after the implementation below. On current code this test may pass on CPU; it still locks the contract for CUDA-safe construction.

- [x] **Step 3: Move predict tensors to model device**

In `models/csl_pmnet.py`, add a device lookup before tensor creation:

```python
        device = next(self.parameters()).device
```

Then create the batch tensors like this:

```python
        batch = {
            "action_ids": torch.tensor([action_ids], dtype=torch.long, device=device),
            "durations": torch.tensor([durations], dtype=torch.float32, device=device),
            "confidences": torch.tensor([confidences], dtype=torch.float32, device=device),
            "mask": torch.ones(1, T, dtype=torch.bool, device=device),
        }
```

- [x] **Step 4: Run predict tests**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_returns_readable_result tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_empty_actions tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_unknown_labels tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_uses_model_device -q
```

Expected: PASS.

- [x] **Step 5: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add models/csl_pmnet.py tests/test_csl_pmnet_forward.py
git commit -m "fix: create predict tensors on model device"
```

---

### Task 5: Empty Mask Semantics

**Files:**
- Modify: `models/temporal_memory_encoder.py`
- Test: `tests/test_csl_pmnet_forward.py`

- [x] **Step 1: Write failing test for all-False mask**

Add this test to `tests/test_csl_pmnet_forward.py`:

```python
def test_temporal_memory_encoder_all_false_mask_returns_zero_features() -> None:
    B, T, H = 2, 4, 16
    encoder = TemporalMemoryEncoder(input_dim=H, hidden_dim=H, dropout=0.0)
    encoder.eval()
    x = torch.randn(B, T, H)
    mask = torch.zeros(B, T, dtype=torch.bool)

    seq_emb, ctx_tokens = encoder(x, mask)

    assert torch.allclose(seq_emb, torch.zeros_like(seq_emb))
    assert torch.allclose(ctx_tokens, torch.zeros_like(ctx_tokens))
```

- [x] **Step 2: Run test and verify failure** _(replayed via temporary pytest monkeypatch; failed as expected)_

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_temporal_memory_encoder_all_false_mask_returns_zero_features -q
```

Expected: FAIL because current implementation clamps length to 1 and uses a dummy token feature.

- [x] **Step 3: Zero out all-False samples**

In `models/temporal_memory_encoder.py`, after `contextual_tokens = self.layer_norm(contextual_tokens)`, add:

```python
        if mask is not None:
            empty_samples = mask.sum(dim=1) == 0
            if empty_samples.any():
                contextual_tokens = contextual_tokens.clone()
                contextual_tokens[empty_samples] = 0.0
```

After computing `sequence_embedding`, add:

```python
            if empty_samples.any():
                sequence_embedding = sequence_embedding.clone()
                sequence_embedding[empty_samples] = 0.0
```

- [x] **Step 4: Run temporal tests**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_temporal_memory_encoder_mask tests/test_csl_pmnet_forward.py::test_temporal_memory_encoder_all_false_mask_returns_zero_features -q
```

Expected: PASS.

- [x] **Step 5: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add models/temporal_memory_encoder.py tests/test_csl_pmnet_forward.py
git commit -m "fix: zero temporal features for empty masks"
```

---

### Task 6: Stabilize Duration And Confidence Features

**Files:**
- Modify: `models/action_sequence_encoder.py`
- Test: `tests/test_csl_pmnet_forward.py`

- [x] **Step 1: Write failing test for sanitized continuous features**

Add this test to `tests/test_csl_pmnet_forward.py`:

```python
def test_action_sequence_encoder_sanitizes_duration_and_confidence() -> None:
    encoder = ActionSequenceEncoder(embed_dim=16, dropout=0.0)
    encoder.eval()
    action_ids = torch.zeros(1, 3, dtype=torch.long)
    durations = torch.tensor([[-1.0, 0.0, 1000.0]])
    confidences = torch.tensor([[-2.0, 0.5, 3.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)

    out = encoder(action_ids, durations, confidences, mask)

    assert torch.isfinite(out).all()
```

- [x] **Step 2: Run test and verify current result**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_action_sequence_encoder_sanitizes_duration_and_confidence -q
```

Expected: PASS after implementation. This test protects against future invalid duration/confidence preprocessing regressions.

- [x] **Step 3: Clamp and scale continuous inputs**

In `models/action_sequence_encoder.py`, replace direct projection inputs with:

```python
        safe_durations = torch.log1p(torch.clamp(durations, min=0.0))
        safe_confidences = torch.clamp(confidences, min=0.0, max=1.0)

        duration_emb = self.duration_proj(safe_durations.unsqueeze(-1))
        confidence_emb = self.confidence_proj(safe_confidences.unsqueeze(-1))
```

- [x] **Step 4: Run encoder tests**

Run:

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_action_sequence_encoder_shapes tests/test_csl_pmnet_forward.py::test_action_sequence_encoder_sanitizes_duration_and_confidence -q
```

Expected: PASS.

- [x] **Step 5: Commit** _(covered by existing implementation commit `4e749c9` and supervision commit `c6145f8`)_

```powershell
git add models/action_sequence_encoder.py tests/test_csl_pmnet_forward.py
git commit -m "fix: sanitize action sequence continuous features"
```

---

### Task 7: Final Verification

**Files:**
- Modify: `docs/CSL-PMNet边界版TODO.md`

- [x] **Step 1: Run full model-focused tests**

Run:

```powershell
python -m pytest tests/test_model_outputs.py tests/test_weak_micro_labels.py tests/test_classroom_prototypes.py tests/test_csl_pmnet_forward.py tests/test_csl_losses.py tests/test_csl_dataset_builder.py tests/test_train_csl_pmnet_smoke.py tests/test_evaluate_csl_pmnet.py -q
```

Expected: PASS.

- [x] **Step 2: Run full suite**

Run:

```powershell
python -m pytest tests/ -q
```

Expected: PASS.

- [x] **Step 3: Update boundary TODO status**

In `docs/CSL-PMNet边界版TODO.md`, mark completed model-core items that are proven by tests:

```markdown
- [x] `CSLPMNet.forward()` 输出所有 logits。
- [x] `CSLPMNet.predict()` 输出可读状态。
- [x] `CSLPMNetLoss` 能 backward。
- [x] tiny dataset 能训练 1 epoch。
- [x] checkpoint 能保存。
- [x] 当前模型不依赖图片、视频、YOLO、姿态估计器、API。
```

- [ ] **Step 4: Commit verification docs** _(pending integration decision)_

```powershell
git add docs/CSL-PMNet边界版TODO.md
git commit -m "docs: mark verified CSL-PMNet model core"
```

---

## Self-Review

- Spec coverage: This plan only upgrades CSL-PMNet model core and avoids API, report generation, UI, competition artifacts, YOLO, and pose deployment.
- Prototype weakness covered by Task 1 and Task 2.
- Semantic training/evaluation mismatch covered by Task 3.
- GPU inference boundary covered by Task 4.
- Empty action and all-False mask behavior covered by Task 5.
- Continuous feature stability covered by Task 6.
- Full verification and boundary documentation covered by Task 7.
