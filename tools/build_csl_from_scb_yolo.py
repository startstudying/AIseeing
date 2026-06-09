"""Build CSL-PMNet JSONL samples from prepared SCB YOLO labels."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.model_outputs import ACTION_LABELS, MICRO_ACTIONS
from models.weak_micro_labels import (
    build_micro_targets,
    build_semantic_targets,
    build_state_target,
    build_trend_target,
)
from tools.prepare_scb_hf_yolo import CLASS_NAMES


LABEL_TO_ID = {label: idx for idx, label in enumerate(ACTION_LABELS)}
YOLO_ID_TO_LABEL = {idx: label for idx, label in enumerate(CLASS_NAMES)}
PREPARED_SCB_PREFIXES = (
    "hand_read_write_",
    "bow_turn_head_",
    "discuss_",
)


def _source_key(stem: str) -> str:
    for prefix in PREPARED_SCB_PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    if "_" in stem:
        return stem.split("_", 1)[0]
    digits = "".join(ch for ch in stem if ch.isdigit())
    if len(digits) >= 7:
        return digits[:4]
    if len(digits) >= 4:
        return digits[:3]
    return stem[:4]


def _frame_index(stem: str) -> int:
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


def _parse_label_file(path: Path) -> list[str]:
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.strip().split()
        if not tokens:
            continue
        class_id = int(tokens[0])
        if class_id not in YOLO_ID_TO_LABEL:
            raise ValueError(f"unknown YOLO class id {class_id} in {path}")
        labels.append(YOLO_ID_TO_LABEL[class_id])
    return labels


def _actions_from_frames(frames: list[tuple[Path, list[str]]]) -> list[dict[str, float | str]]:
    actions: list[dict[str, float | str]] = []
    order = {label: idx for idx, label in enumerate(CLASS_NAMES)}
    for _, labels in frames:
        counts = Counter(labels)
        for label, count in sorted(counts.items(), key=lambda item: order[item[0]]):
            actions.append({
                "label": label,
                "duration": float(min(max(count, 1), 5)),
                "confidence": 1.0,
            })
    return actions


def _make_record(actions: list[dict[str, float | str]], source: str) -> dict:
    micro_targets = build_micro_targets(actions, window_seconds=0.0)
    semantic_target = build_semantic_targets(micro_targets)
    avg_micro = [0.0] * len(MICRO_ACTIONS)
    for target in micro_targets:
        for idx, value in enumerate(target):
            avg_micro[idx] += value
    denom = max(len(micro_targets), 1)
    avg_micro = [value / denom for value in avg_micro]
    state_indices = [build_state_target([action]) for action in actions]
    return {
        "action_ids": [LABEL_TO_ID[str(action["label"])] for action in actions],
        "durations": [float(action["duration"]) for action in actions],
        "confidences": [float(action["confidence"]) for action in actions],
        "micro_target": avg_micro,
        "semantic_target": semantic_target,
        "state_target": build_state_target(actions),
        "trend_target": build_trend_target(state_indices),
        "source": source,
    }


def _build_split(src: Path, split: str, output_path: Path, window_size: int) -> tuple[int, Counter[str]]:
    groups: dict[str, list[tuple[Path, list[str]]]] = defaultdict(list)
    labels_dir = src / "labels" / split
    for path in sorted(labels_dir.glob("*.txt")):
        labels = _parse_label_file(path)
        if not labels:
            continue
        groups[_source_key(path.stem)].append((path, labels))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    label_counts: Counter[str] = Counter()
    with output_path.open("w", encoding="utf-8") as f:
        for key, frames in sorted(groups.items()):
            frames.sort(key=lambda item: (_frame_index(item[0].stem), item[0].stem))
            for start in range(0, len(frames), window_size):
                window = frames[start:start + window_size]
                actions = _actions_from_frames(window)
                if not actions:
                    continue
                for action in actions:
                    label_counts[str(action["label"])] += 1
                record = _make_record(actions, source=f"{split}:{key}:{start}-{start + len(window) - 1}")
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count, label_counts


def build_csl_from_yolo(
    src: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    window_size: int = 8,
) -> dict:
    """Build train/val CSL-PMNet JSONL files from a prepared YOLO dataset."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    train_count, train_labels = _build_split(src, "train", train_jsonl, window_size)
    val_count, val_labels = _build_split(src, "val", val_jsonl, window_size)
    summary = {
        "records": {"train": train_count, "val": val_count},
        "label_counts": {
            "train": dict(train_labels),
            "val": dict(val_labels),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSL-PMNet JSONL samples from prepared SCB YOLO labels.")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=8)
    args = parser.parse_args()
    summary = build_csl_from_yolo(args.src, args.train_jsonl, args.val_jsonl, args.window_size)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
