from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _count_yolo_classes(label_paths: list[Path]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for label_path in label_paths:
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts:
                counts[parts[0]] += 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0]))


def _is_yolo_label_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".txt" and "labels" in {part.lower() for part in path.parts}


def audit_path(path: Path) -> dict[str, object]:
    images = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(p for p in path.rglob("*.txt") if _is_yolo_label_file(p))
    coco_files = sorted(
        p
        for p in path.rglob("*.json")
        if p.is_file() and ("annotation" in p.name.lower() or "coco" in p.name.lower())
    )
    yaml_files = sorted(p for p in path.rglob("*.yaml") if p.is_file()) + sorted(
        p for p in path.rglob("*.yml") if p.is_file()
    )
    return {
        "path": str(path),
        "exists": path.exists(),
        "image_count": len(images),
        "yolo_label_count": len(labels),
        "coco_annotation_count": len(coco_files),
        "yaml_count": len(yaml_files),
        "yolo_class_counts": _count_yolo_classes(labels),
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
