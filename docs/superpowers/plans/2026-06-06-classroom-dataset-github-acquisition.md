# Classroom Dataset GitHub Acquisition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a vetted, reproducible dataset acquisition and conversion path for student classroom behavior detection and CSL-PMNet state inference, starting from GitHub-linked datasets closest to the current SCBehavior/SCB-HF YOLO direction.

**Architecture:** Keep `data/scb_hf_yolo` as the current baseline dataset and add new sources only as named dataset variants. Every source must pass three gates before training use: license/use boundary, label compatibility, and local structure validation. Detection labels remain separate from higher-level engagement/state labels; engagement datasets are used for calibration or weak supervision, not mixed into YOLO boxes without a conversion contract.

**Tech Stack:** Python 3.12, Ultralytics YOLO, JSON/JSONL, YAML, pytest, Git/GitHub, optional HuggingFace/Kaggle/Roboflow manual downloads.

---

## Current Local Baseline

- Existing usable detector data: `data/scb_hf_yolo`
- Current detector config: `dataset.yaml`
- Current labels: `raise_hand`, `read`, `write`, `discuss`, `head_down`, `turn_head`
- Local manifest count: 10,138 images and 10,138 YOLO label files
- Existing raw SCB-HF archives: `data/scb_hf`
- Existing CSL-PMNet JSONL: `data/csl_pmnet_scb_real`

## Ranked Dataset Candidates

| Rank | Source | Link | Role | Decision |
|---:|---|---|---|---|
| 1 | Whiffe/SCB-dataset | https://github.com/Whiffe/SCB-dataset | Main SCB family source, Baidu/HuggingFace links, license boundary | Keep as primary reference and source for SCB-HF/SCB5 variants |
| 2 | CCNUZFW/SCBehavior | https://github.com/CCNUZFW/SCBehavior | YOLO/COCO classroom images with `lookup` and `stand` | Acquire and validate as supplement if files are usable |
| 3 | nontaphatfirm/Classroom-Behavior-Detector | https://github.com/nontaphatfirm/Classroom-Behavior-Detector | SCB split links and YOLOv8/9/10 benchmark workflow | Use as training/evaluation workflow reference |
| 4 | Enock02333/student-behavior-detection | https://github.com/Enock02333/student-behavior-detection | YOLOv8 Roboflow-style 11-class behavior flow | Use for label-design comparison, not direct training until license is checked |
| 5 | ArwaASM/In-classroom-Interaction-Detection | https://github.com/ArwaASM/In-classroom-Interaction-Detection | Teacher/student interaction dataset and YOLO/COCO comparisons | Use for interaction labels and model benchmark format |
| 6 | Guigor020/Student-Attention-Analysis-YOLOv8 | https://github.com/Guigor020/Student-Attention-Analysis-YOLOv8 | Attention-oriented labels: Focused, Distracted, Sleeping, Raising Hand, Phone | Use for state-label semantics, not as box data unless dataset is accessible |
| 7 | omidmnezami/Engagement-Recognition | https://github.com/omidmnezami/Engagement-Recognition | Face-based engagement recognition | Use for CSL-PMNet state calibration ideas only |
| 8 | ElinLiu0/StudentBehaviorDetection | https://github.com/ElinLiu0/StudentBehaviorDetection | YOLOv8/CUDA/TensorRT deployment | Use later for inference optimization references |
| 9 | NB-Group/Intelligent-Classroom-System | https://github.com/NB-Group/Intelligent-Classroom-System | Application packaging and classroom workflow | Use only for app-layer structure; license is restrictive |

## Acceptance Criteria

- A dataset source inventory exists with URL, license/use status, expected labels, format, acquisition method, local path, and recommended use.
- No new data overwrites `data/scb_hf_yolo` or the existing raw archives.
- At least one supplemental GitHub dataset candidate is cloned or downloaded into a separate raw directory and validated.
- YOLO-compatible sources generate deterministic manifests with image count, label count, class list, per-class counts, and train/val/test split summary.
- Any new labels are mapped through `data/action_ontology.json` before training or CSL-PMNet JSONL generation.
- A short training smoke test can run against either the existing SCB-HF baseline or a newly converted supplemental dataset.
- The final report clearly separates usable datasets, reference-only projects, and rejected/risky sources.

## File Structure

- Create: `docs/datasets/classroom_dataset_sources.md`
- Create: `docs/datasets/classroom_dataset_decision_matrix.md`
- Modify: `data/download_sources.json`
- Modify: `data/action_ontology.json`
- Create: `tools/audit_dataset_source.py`
- Create: `tools/convert_scbehavior_yolo_variant.py`
- Create: `tests/test_dataset_source_inventory.py`
- Create: `tests/test_convert_scbehavior_yolo_variant.py`
- Modify if needed: `DATASET_DOWNLOAD.md`
- Modify if needed: `README.md`

---

### Task 1: Write the Source Inventory

**Files:**
- Create: `docs/datasets/classroom_dataset_sources.md`
- Create: `tests/test_dataset_source_inventory.py`

- [ ] **Step 1: Create the dataset docs directory**

Run:

```powershell
New-Item -ItemType Directory -Force docs/datasets
```

Expected: `docs/datasets` exists.

- [ ] **Step 2: Write the inventory file**

Create `docs/datasets/classroom_dataset_sources.md` with this structure:

```markdown
# Classroom Dataset Sources

## Primary Sources

| Source | URL | Format | Labels | Acquisition | License / Use | Local Path | Recommended Use |
|---|---|---|---|---|---|---|---|
| SCB-HF local subset | data/scb_hf_yolo | YOLO | raise_hand, read, write, discuss, head_down, turn_head | already local | SCB non-commercial boundary applies | data/scb_hf_yolo | baseline detector training |
| Whiffe/SCB-dataset | https://github.com/Whiffe/SCB-dataset | links to SCB downloads and weights | SCB family labels | manual Baidu/HuggingFace | academic/personal/non-commercial only | data/scbehavior, data/scb_hf | source reference |
| CCNUZFW/SCBehavior | https://github.com/CCNUZFW/SCBehavior | YOLO and COCO | read, write, lookup, raise_hand, turn_head, stand, discuss | git clone | verify repository license before redistribution | data/scbehavior_ccnuzfw_raw | supplement lookup/stand |

## Reference-Only Projects

| Source | URL | Reason |
|---|---|---|
| nontaphatfirm/Classroom-Behavior-Detector | https://github.com/nontaphatfirm/Classroom-Behavior-Detector | SCB split links and detector benchmark workflow |
| Enock02333/student-behavior-detection | https://github.com/Enock02333/student-behavior-detection | Roboflow 11-class YOLO workflow; dataset license must be checked separately |
| ArwaASM/In-classroom-Interaction-Detection | https://github.com/ArwaASM/In-classroom-Interaction-Detection | interaction labels and model-comparison format |
| Guigor020/Student-Attention-Analysis-YOLOv8 | https://github.com/Guigor020/Student-Attention-Analysis-YOLOv8 | state label semantics |
| omidmnezami/Engagement-Recognition | https://github.com/omidmnezami/Engagement-Recognition | engagement modeling reference |
| ElinLiu0/StudentBehaviorDetection | https://github.com/ElinLiu0/StudentBehaviorDetection | deployment acceleration reference |
| NB-Group/Intelligent-Classroom-System | https://github.com/NB-Group/Intelligent-Classroom-System | application packaging reference; do not copy code due license risk |
```

- [ ] **Step 3: Add an inventory regression test**

Create `tests/test_dataset_source_inventory.py`:

```python
from pathlib import Path


REQUIRED_SOURCES = [
    "Whiffe/SCB-dataset",
    "CCNUZFW/SCBehavior",
    "nontaphatfirm/Classroom-Behavior-Detector",
    "Enock02333/student-behavior-detection",
    "ArwaASM/In-classroom-Interaction-Detection",
    "Guigor020/Student-Attention-Analysis-YOLOv8",
    "omidmnezami/Engagement-Recognition",
]


def test_dataset_source_inventory_mentions_required_repos() -> None:
    text = Path("docs/datasets/classroom_dataset_sources.md").read_text(encoding="utf-8")
    for source in REQUIRED_SOURCES:
        assert source in text


def test_inventory_records_license_or_use_boundary() -> None:
    text = Path("docs/datasets/classroom_dataset_sources.md").read_text(encoding="utf-8").lower()
    assert "license" in text or "use" in text
    assert "non-commercial" in text or "verify" in text
```

- [ ] **Step 4: Run the inventory tests**

Run:

```powershell
python -m pytest tests/test_dataset_source_inventory.py -q
```

Expected: pass.

---

### Task 2: Update the Download Source Registry

**Files:**
- Modify: `data/download_sources.json`
- Test: `tests/test_dataset_source_inventory.py`

- [ ] **Step 1: Add structured source entries**

Extend `data/download_sources.json` with separate keys:

```json
{
  "scbehavior_ccnuzfw": {
    "name": "SCBehavior Dataset (CCNUZFW GitHub)",
    "type": "git",
    "target_dir": "data/scbehavior_ccnuzfw_raw",
    "url": "https://github.com/CCNUZFW/SCBehavior.git",
    "description": "YOLO/COCO classroom behavior dataset with read, write, lookup, raise_hand, turn_head, stand, discuss.",
    "license": "verify before redistribution",
    "recommended_use": "supplement missing lookup and stand classes"
  },
  "classroom_behavior_detector_ref": {
    "name": "Classroom Behavior Detector reference",
    "type": "reference",
    "target_dir": "data/reference_repos/Classroom-Behavior-Detector",
    "url": "https://github.com/nontaphatfirm/Classroom-Behavior-Detector.git",
    "description": "Notebook/reference project for SCB split links and YOLOv8/YOLOv9/YOLOv10 benchmark workflow.",
    "license": "MIT for code; dataset license follows linked dataset",
    "recommended_use": "benchmark workflow reference"
  }
}
```

- [ ] **Step 2: Add JSON validation coverage**

Append this test to `tests/test_dataset_source_inventory.py`:

```python
import json


def test_download_sources_include_ranked_github_datasets() -> None:
    sources = json.loads(Path("data/download_sources.json").read_text(encoding="utf-8"))
    assert sources["scbehavior_ccnuzfw"]["type"] == "git"
    assert sources["scbehavior_ccnuzfw"]["target_dir"] == "data/scbehavior_ccnuzfw_raw"
    assert "verify" in sources["scbehavior_ccnuzfw"]["license"].lower()
    assert sources["classroom_behavior_detector_ref"]["type"] == "reference"
```

- [ ] **Step 3: Run tests**

Run:

```powershell
python -m pytest tests/test_dataset_source_inventory.py -q
```

Expected: pass.

---

### Task 3: Build a Dataset Source Audit Tool

**Files:**
- Create: `tools/audit_dataset_source.py`
- Test: `tests/test_dataset_source_inventory.py`

- [ ] **Step 1: Create the audit tool**

Create `tools/audit_dataset_source.py`:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_path(path: Path) -> dict[str, object]:
    images = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(p for p in path.rglob("*.txt"))
    coco_files = sorted(p for p in path.rglob("*.json") if "annotation" in p.name.lower() or "coco" in p.name.lower())
    yaml_files = sorted(p for p in path.rglob("*.yaml")) + sorted(p for p in path.rglob("*.yml"))
    return {
        "path": str(path),
        "exists": path.exists(),
        "image_count": len(images),
        "yolo_label_count": len(labels),
        "coco_annotation_count": len(coco_files),
        "yaml_count": len(yaml_files),
        "sample_images": [str(p) for p in images[:5]],
        "sample_labels": [str(p) for p in labels[:5]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a classroom dataset source directory.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = audit_path(args.path)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add a minimal tool test**

Append this test:

```python
from tools.audit_dataset_source import audit_path


def test_audit_dataset_source_counts_files(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"fake")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = audit_path(tmp_path)

    assert report["exists"] is True
    assert report["image_count"] == 1
    assert report["yolo_label_count"] == 1
```

- [ ] **Step 3: Run tool against the local baseline**

Run:

```powershell
python tools/audit_dataset_source.py data/scb_hf_yolo --out output/dataset_audits/scb_hf_yolo.json
```

Expected: output JSON records `image_count` and `yolo_label_count` as non-zero.

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m pytest tests/test_dataset_source_inventory.py -q
```

Expected: pass.

---

### Task 4: Acquire and Validate CCNUZFW/SCBehavior

**Files:**
- Create raw directory: `data/scbehavior_ccnuzfw_raw`
- Create audit output: `output/dataset_audits/scbehavior_ccnuzfw_raw.json`
- Modify: `docs/datasets/classroom_dataset_decision_matrix.md`

- [ ] **Step 1: Clone without touching existing SCB folders**

Run:

```powershell
git clone https://github.com/CCNUZFW/SCBehavior.git data/scbehavior_ccnuzfw_raw
```

Expected: repository is cloned under `data/scbehavior_ccnuzfw_raw`.

- [ ] **Step 2: Audit local files**

Run:

```powershell
python tools/audit_dataset_source.py data/scbehavior_ccnuzfw_raw --out output/dataset_audits/scbehavior_ccnuzfw_raw.json
```

Expected: report includes image count, YOLO label count, COCO JSON count, and sample paths.

- [ ] **Step 3: Verify image readability**

Run:

```powershell
@'
from pathlib import Path
from PIL import Image

root = Path("data/scbehavior_ccnuzfw_raw")
images = [p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
bad = []
for p in images[:200]:
    try:
        with Image.open(p) as img:
            img.verify()
    except Exception as exc:
        bad.append((str(p), type(exc).__name__, str(exc)))
print({"checked": min(len(images), 200), "bad": bad[:10], "total_images": len(images)})
'@ | python -
```

Expected: if `bad` is non-empty, mark the source as risky and do not merge it into training.

- [ ] **Step 4: Write the decision matrix**

Create `docs/datasets/classroom_dataset_decision_matrix.md`:

```markdown
# Classroom Dataset Decision Matrix

| Dataset | Local Status | Image Readability | Label Match | License Risk | Training Use |
|---|---|---|---|---|---|
| SCB-HF YOLO | available | pass | 6-class baseline | non-commercial | primary baseline |
| CCNUZFW/SCBehavior | audited after clone | record audit result | adds lookup, stand | verify before redistribution | supplement only if readable |
```

- [ ] **Step 5: Do not merge yet**

Decision rule: if CCNUZFW images are damaged or license cannot be verified, keep it as reference-only and do not update `dataset.yaml`.

---

### Task 5: Define Label Mapping for Supplemental Sources

**Files:**
- Modify: `data/action_ontology.json`
- Create: `tests/test_convert_scbehavior_yolo_variant.py`

- [ ] **Step 1: Add or verify SCBehavior mapping**

Ensure `data/action_ontology.json` contains these source labels under `dataset_mappings.scbehavior_ccnuzfw`:

```json
{
  "read": "read",
  "write": "write",
  "lookup": "lookup",
  "raise_hand": "raise_hand",
  "turn_head": "turn_head",
  "stand": "stand",
  "discuss": "discuss"
}
```

- [ ] **Step 2: Add mapping tests**

Create `tests/test_convert_scbehavior_yolo_variant.py`:

```python
import json
from pathlib import Path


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
```

- [ ] **Step 3: Run mapping tests**

Run:

```powershell
python -m pytest tests/test_convert_scbehavior_yolo_variant.py -q
```

Expected: pass.

---

### Task 6: Convert Supplemental YOLO Data into a Named Variant

**Files:**
- Create: `tools/convert_scbehavior_yolo_variant.py`
- Create converted directory: `data/scbehavior_ccnuzfw_yolo`
- Test: `tests/test_convert_scbehavior_yolo_variant.py`

- [ ] **Step 1: Create converter with explicit inputs**

Create `tools/convert_scbehavior_yolo_variant.py`:

```python
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


CLASS_NAMES = ["read", "write", "lookup", "raise_hand", "turn_head", "stand", "discuss"]


def write_data_yaml(out_dir: Path) -> None:
    names = "\n".join(f"  - {name}" for name in CLASS_NAMES)
    out_dir.joinpath("data.yaml").write_text(
        f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\n\nnc: {len(CLASS_NAMES)}\nnames:\n{names}\n",
        encoding="utf-8",
    )


def convert_yolo_tree(src: Path, out_dir: Path) -> dict[str, object]:
    if not src.exists():
        raise FileNotFoundError(src)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        out_dir.joinpath("images", split).mkdir(parents=True, exist_ok=True)
        out_dir.joinpath("labels", split).mkdir(parents=True, exist_ok=True)

    copied_images = 0
    copied_labels = 0
    for image in src.rglob("*"):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        split = "val" if "val" in image.parts or "valid" in image.parts else "train"
        target_image = out_dir / "images" / split / image.name
        shutil.copy2(image, target_image)
        copied_images += 1

        candidates = list(src.rglob(f"{image.stem}.txt"))
        if candidates:
            shutil.copy2(candidates[0], out_dir / "labels" / split / f"{image.stem}.txt")
            copied_labels += 1

    write_data_yaml(out_dir)
    manifest = {
        "source": str(src),
        "output": str(out_dir),
        "class_names": CLASS_NAMES,
        "images": copied_images,
        "labels": copied_labels,
    }
    out_dir.joinpath("dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/scbehavior_ccnuzfw_raw"))
    parser.add_argument("--out", type=Path, default=Path("data/scbehavior_ccnuzfw_yolo"))
    args = parser.parse_args()
    print(json.dumps(convert_yolo_tree(args.src, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add a synthetic converter test**

Append this test:

```python
from tools.convert_scbehavior_yolo_variant import CLASS_NAMES, convert_yolo_tree


def test_convert_yolo_tree_writes_manifest_and_yaml(tmp_path: Path) -> None:
    src = tmp_path / "raw" / "SCBehavior_YOLO" / "train"
    src.mkdir(parents=True)
    (src / "sample.jpg").write_bytes(b"fake")
    (src / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    out = tmp_path / "converted"

    manifest = convert_yolo_tree(tmp_path / "raw", out)

    assert manifest["class_names"] == CLASS_NAMES
    assert manifest["images"] == 1
    assert manifest["labels"] == 1
    assert (out / "data.yaml").exists()
    assert (out / "dataset_manifest.json").exists()
```

- [ ] **Step 3: Run conversion on the real clone only after Task 4 passes**

Run:

```powershell
python tools/convert_scbehavior_yolo_variant.py --src data/scbehavior_ccnuzfw_raw --out data/scbehavior_ccnuzfw_yolo
```

Expected: `data/scbehavior_ccnuzfw_yolo/data.yaml` and `dataset_manifest.json` exist.

- [ ] **Step 4: Run converter tests**

Run:

```powershell
python -m pytest tests/test_convert_scbehavior_yolo_variant.py -q
```

Expected: pass.

---

### Task 7: Run Baseline and Supplemental Training Smoke Tests

**Files:**
- Read: `data/scb_hf_yolo/data.yaml`
- Read if available: `data/scbehavior_ccnuzfw_yolo/data.yaml`
- Write: `runs/detect/*`
- Modify if needed: `docs/datasets/classroom_dataset_decision_matrix.md`

- [ ] **Step 1: Baseline smoke train**

Run:

```powershell
python train_detection.py --data data/scb_hf_yolo/data.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 2 --project runs/detect --name scb_hf_smoke
```

Expected: training completes and reports a `best.pt`.

- [ ] **Step 2: Supplemental smoke train only if conversion passed**

Run:

```powershell
python train_detection.py --data data/scbehavior_ccnuzfw_yolo/data.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 2 --project runs/detect --name scbehavior_ccnuzfw_smoke
```

Expected: training completes. If it fails due unreadable images or invalid labels, record the error in `docs/datasets/classroom_dataset_decision_matrix.md`.

- [ ] **Step 3: Compare class coverage**

Run:

```powershell
@'
import json
from pathlib import Path

for path in ["data/scb_hf_yolo/dataset_manifest.json", "data/scbehavior_ccnuzfw_yolo/dataset_manifest.json"]:
    p = Path(path)
    if p.exists():
        manifest = json.loads(p.read_text(encoding="utf-8"))
        print(path, manifest.get("class_names"), manifest.get("images"), manifest.get("labels"))
'@ | python -
```

Expected: output shows the 6-class baseline and, if available, 7-class supplemental source separately.

---

### Task 8: Engagement and State Dataset Plan

**Files:**
- Modify: `docs/datasets/classroom_dataset_sources.md`
- Modify if needed: `data/download_sources.json`

- [ ] **Step 1: Keep engagement sources separate from detector boxes**

Add this decision to `docs/datasets/classroom_dataset_sources.md`:

```markdown
## Engagement / State Sources

Engagement datasets are not direct YOLO detector training data unless they include bounding boxes and a verified label contract. They should first feed CSL-PMNet state calibration, weak-label rules, or evaluation probes.
```

- [ ] **Step 2: Record DAiSEE as manual academic-use only**

Ensure `data/download_sources.json` keeps DAiSEE as manual acquisition:

```json
{
  "daisee": {
    "type": "manual",
    "license": "Academic Use Only"
  }
}
```

- [ ] **Step 3: Define state-label mapping review**

Use these mappings for review only:

```text
Focused -> active_engaged
Raising Hand -> active_engaged
Sleeping -> suspected_fatigued
Phone -> suspected_distracted
Distracted -> suspected_distracted
```

Expected: no detector labels are changed until an actual, accessible dataset with verified annotations is acquired.

---

### Task 9: Final Dataset Recommendation Report

**Files:**
- Create: `docs/datasets/classroom_dataset_recommendation.md`
- Modify: `README.md`
- Modify: `DATASET_DOWNLOAD.md`

- [ ] **Step 1: Create final report**

Create `docs/datasets/classroom_dataset_recommendation.md`:

```markdown
# Classroom Dataset Recommendation

## Recommended Order

1. Train and evaluate on `data/scb_hf_yolo` first.
2. Use `CCNUZFW/SCBehavior` only if audit confirms readable images and valid labels.
3. Use `Whiffe/SCB-dataset` / SCB5 links as the primary expansion path when manual download is acceptable.
4. Use Roboflow/Kaggle-linked datasets only after license and redistribution terms are verified.
5. Keep engagement-only datasets for CSL-PMNet state calibration, not detector-box training.

## Rejected or Deferred Sources

Sources with damaged files, unclear commercial rights, paid-origin risk, or missing dataset access stay reference-only.
```

- [ ] **Step 2: Update README dataset note**

Add a short pointer from `README.md` to the new dataset docs:

```markdown
For dataset acquisition decisions and GitHub source ranking, see `docs/datasets/classroom_dataset_recommendation.md`.
```

- [ ] **Step 3: Update download guide**

Add the same pointer to `DATASET_DOWNLOAD.md`, and keep the SCB non-commercial warning visible.

- [ ] **Step 4: Run documentation and test checks**

Run:

```powershell
python -m pytest tests/test_dataset_source_inventory.py tests/test_convert_scbehavior_yolo_variant.py -q
```

Expected: all tests pass.

---

## Execution Order

1. Finish Tasks 1-3 first: inventory, registry, audit tool.
2. Execute Task 4 for CCNUZFW/SCBehavior only after confirming no existing data path will be overwritten.
3. Execute Tasks 5-6 only if Task 4 audit succeeds.
4. Execute Task 7 to compare baseline vs supplemental training.
5. Execute Tasks 8-9 to document state/engagement boundaries and final recommendation.

## Risks and Decisions

- SCB-family datasets are suitable for academic research and comparison, but commercial use requires explicit permission.
- Some public classroom datasets are mirrored from paid or unclear-origin sources; treat them as risky until provenance is clear.
- `lookup`, `stand`, `sleep`, and `phone` are important for state inference, but should not be added to the detector taxonomy until a validated source exists.
- Roboflow/Kaggle exports can be convenient, but each export needs its own license and redistribution check.
- Application/reference repositories are useful for architecture and UI flow, but code copying is avoided unless license compatibility is checked.

## Verification Checklist

- [ ] `python -m pytest tests/test_dataset_source_inventory.py -q`
- [ ] `python -m pytest tests/test_convert_scbehavior_yolo_variant.py -q`
- [ ] `python tools/audit_dataset_source.py data/scb_hf_yolo --out output/dataset_audits/scb_hf_yolo.json`
- [ ] `python tools/audit_dataset_source.py data/scbehavior_ccnuzfw_raw --out output/dataset_audits/scbehavior_ccnuzfw_raw.json`
- [ ] `python train_detection.py --data data/scb_hf_yolo/data.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 2 --project runs/detect --name scb_hf_smoke`

