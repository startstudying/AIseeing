from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


CLASS_NAMES = ["read", "write", "lookup", "raise_hand", "turn_head", "stand", "discuss"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def _find_yolo_root(src: Path) -> Path:
    candidate = src / "SCBehavior_YOLO"
    if candidate.exists():
        return candidate
    return src


def _infer_split(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    for split in SPLITS:
        if split in parts:
            return split
    return "train"


def _label_path_for_image(yolo_root: Path, image: Path) -> Path:
    rel = image.relative_to(yolo_root)
    parts = list(rel.parts)
    try:
        image_index = next(i for i, part in enumerate(parts) if part.lower() == "images")
    except StopIteration:
        return yolo_root / "labels" / _infer_split(image) / f"{image.stem}.txt"
    parts[image_index] = "labels"
    return yolo_root.joinpath(*parts).with_suffix(".txt")


def _validate_label(label_path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number} has non-integer class id {parts[0]!r}") from exc
        if class_id < 0 or class_id >= len(CLASS_NAMES):
            raise ValueError(
                f"{label_path}:{line_number} class id {class_id} is outside the 7-class SCBehavior contract"
            )
        counts[class_id] += 1
    return counts


def write_data_yaml(out_dir: Path) -> None:
    names = "\n".join(f"  - {name}" for name in CLASS_NAMES)
    out_dir.joinpath("data.yaml").write_text(
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def convert_yolo_tree(src: Path, out_dir: Path) -> dict[str, object]:
    if not src.exists():
        raise FileNotFoundError(src)
    yolo_root = _find_yolo_root(src)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        out_dir.joinpath("images", split).mkdir(parents=True, exist_ok=True)
        out_dir.joinpath("labels", split).mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in yolo_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    copied_images = 0
    copied_labels = 0
    missing_labels: list[str] = []
    class_counts: Counter[int] = Counter()
    split_counts: Counter[str] = Counter()

    for image in images:
        split = _infer_split(image)
        label_path = _label_path_for_image(yolo_root, image)
        if not label_path.exists():
            missing_labels.append(str(image))
            continue
        label_counts = _validate_label(label_path)
        class_counts.update(label_counts)
        shutil.copy2(image, out_dir / "images" / split / image.name)
        shutil.copy2(label_path, out_dir / "labels" / split / label_path.name)
        copied_images += 1
        copied_labels += 1
        split_counts[split] += 1

    write_data_yaml(out_dir)
    summary: dict[str, object] = {
        "source": str(src),
        "yolo_root": str(yolo_root),
        "output": str(out_dir),
        "class_names": CLASS_NAMES,
        "copied_images": copied_images,
        "copied_labels": copied_labels,
        "missing_label_images": missing_labels[:50],
        "missing_label_count": len(missing_labels),
        "class_counts": {CLASS_NAMES[class_id]: class_counts[class_id] for class_id in range(len(CLASS_NAMES))},
        "split_counts": {split: split_counts[split] for split in SPLITS},
    }
    out_dir.joinpath("dataset_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CCNUZFW/SCBehavior YOLO data into a named AIseeing variant.")
    parser.add_argument("--src", type=Path, default=Path("data/scbehavior_ccnuzfw_raw"))
    parser.add_argument("--out", type=Path, default=Path("data/scbehavior_ccnuzfw_yolo"))
    args = parser.parse_args()
    summary = convert_yolo_tree(args.src, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
