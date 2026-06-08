from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import yaml

from models.model_outputs import ACTION_LABELS


def _write_zip(path: Path, files: dict[str, str | bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)


def test_prepare_scb_hf_yolo_remaps_three_scb_subsets(tmp_path: Path) -> None:
    from tools.prepare_scb_hf_yolo import prepare_scb_hf_yolo

    src = tmp_path / "scb_hf"
    out = tmp_path / "prepared"
    jpg = b"\xff\xd8\xff\xd9"

    _write_zip(
        src / "SCB5-Handrise-Read-write-2024-9-17" / "SCB5-Handrise-Read-write-2024-9-17.zip",
        {
            "SCB5-Handrise-Read-write-2024-9-17/images/train/hrw.jpg": jpg,
            "SCB5-Handrise-Read-write-2024-9-17/labels/train/hrw.txt": (
                "0 0.5 0.5 0.2 0.2\n"
                "1 0.4 0.4 0.2 0.2\n"
                "2 0.3 0.3 0.2 0.2\n"
            ),
        },
    )
    _write_zip(
        src / "SCB5-Discuss-2024-9-17" / "SCB5-Discuss-2024-9-17.zip",
        {
            "SCB5-Discuss-2024-9-17/images/val/discuss.jpg": jpg,
            "SCB5-Discuss-2024-9-17/labels/val/discuss.txt": "0 0.5 0.5 0.2 0.2\n",
        },
    )
    _write_zip(
        src / "SCB_BowTurnHead_20250509" / "SCB_BowTurnHead_20250509.zip",
        {
            "SCB_BowTurnHead_20250509/SCB5-Turn-Bow-Head-2024-9-17/images/train/bow.jpg": jpg,
            "SCB_BowTurnHead_20250509/SCB5-Turn-Bow-Head-2024-9-17/labels/train/bow.txt": (
                "0 0.5 0.5 0.2 0.2\n"
                "1 0.4 0.4 0.2 0.2\n"
            ),
        },
    )

    summary = prepare_scb_hf_yolo(src, out)

    assert summary["images"]["train"] == 2
    assert summary["images"]["val"] == 1
    assert (out / "data.yaml").read_text(encoding="utf-8").splitlines()[-1] == (
        "names: ['raise_hand', 'read', 'write', 'discuss', 'head_down', 'turn_head']"
    )
    assert (out / "labels" / "train" / "hand_read_write_hrw.txt").read_text(encoding="utf-8") == (
        "0 0.5 0.5 0.2 0.2\n"
        "1 0.4 0.4 0.2 0.2\n"
        "2 0.3 0.3 0.2 0.2\n"
    )
    assert (out / "labels" / "val" / "discuss_discuss.txt").read_text(encoding="utf-8") == (
        "3 0.5 0.5 0.2 0.2\n"
    )
    assert (out / "labels" / "train" / "bow_turn_head_bow.txt").read_text(encoding="utf-8") == (
        "4 0.5 0.5 0.2 0.2\n"
        "5 0.4 0.4 0.2 0.2\n"
    )


def test_scb_export_labels_match_model_and_repo_dataset_config() -> None:
    from tools.prepare_scb_hf_yolo import CLASS_NAMES
    from models.weak_micro_labels import _BEHAVIOR_STATE_MAP, _LABEL_MICRO_MAP, label_to_micro_target

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))

    assert tuple(config["names"]) == CLASS_NAMES
    assert config["nc"] == len(CLASS_NAMES)
    assert all(label in ACTION_LABELS for label in CLASS_NAMES)
    assert set(CLASS_NAMES).issubset(_LABEL_MICRO_MAP)
    assert set(CLASS_NAMES).issubset(_BEHAVIOR_STATE_MAP)
    assert all(any(label_to_micro_target(label)) for label in CLASS_NAMES)
