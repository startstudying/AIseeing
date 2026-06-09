"""Prepare selected SCB-HF zip subsets as one YOLO dataset."""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile


CLASS_NAMES: tuple[str, ...] = (
    "raise_hand",
    "read",
    "write",
    "discuss",
    "head_down",
    "turn_head",
)


@dataclass(frozen=True)
class SubsetSpec:
    key: str
    marker: str
    class_map: dict[int, int]


SUBSETS: tuple[SubsetSpec, ...] = (
    SubsetSpec("hand_read_write", "Handrise-Read-write", {0: 0, 1: 1, 2: 2}),
    SubsetSpec("discuss", "Discuss", {0: 3}),
    SubsetSpec("bow_turn_head", "BowTurnHead", {0: 4, 1: 5}),
)


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _spec_for_zip(path: Path) -> SubsetSpec | None:
    text = str(path)
    for spec in SUBSETS:
        if spec.marker in text:
            return spec
    return None


def _split_from_label_name(name: str) -> str | None:
    parts = Path(name).parts
    if "labels" not in parts:
        return None
    idx = parts.index("labels")
    if idx + 1 >= len(parts):
        return None
    split = parts[idx + 1]
    return split if split in {"train", "val"} else None


def _find_image_member(members: set[str], label_name: str) -> str:
    parts = list(Path(label_name).parts)
    idx = parts.index("labels")
    split = parts[idx + 1]
    stem = Path(label_name).stem
    prefix = "/".join(parts[:idx])
    for ext in IMAGE_EXTS:
        candidate = f"{prefix}/images/{split}/{stem}{ext}"
        if candidate in members:
            return candidate
    raise FileNotFoundError(f"image not found for label: {label_name}")


def _remap_label_text(text: str, spec: SubsetSpec) -> tuple[str, dict[str, int]]:
    lines: list[str] = []
    counts = {name: 0 for name in CLASS_NAMES}
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        source_id = int(parts[0])
        if source_id not in spec.class_map:
            raise ValueError(f"unknown source class id {source_id} in subset {spec.key}")
        target_id = spec.class_map[source_id]
        counts[CLASS_NAMES[target_id]] += 1
        lines.append(" ".join([str(target_id), *parts[1:]]))
    return ("\n".join(lines) + ("\n" if lines else "")), counts


def _write_data_yaml(out: Path) -> None:
    names = ", ".join(f"'{name}'" for name in CLASS_NAMES)
    (out / "data.yaml").write_text(
        "\n".join([
            "train: images/train",
            "val: images/val",
            f"nc: {len(CLASS_NAMES)}",
            f"names: [{names}]",
            "",
        ]),
        encoding="utf-8",
    )


def prepare_scb_hf_yolo(src: Path, out: Path, overwrite: bool = True) -> dict:
    """Merge selected SCB-HF zip subsets into one YOLO dataset."""
    src = Path(src)
    out = Path(out)
    if overwrite and out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "class_names": list(CLASS_NAMES),
        "images": {"train": 0, "val": 0},
        "labels": {"train": 0, "val": 0},
        "class_counts": {name: 0 for name in CLASS_NAMES},
        "subsets": [],
    }

    zip_paths = sorted(src.rglob("*.zip"))
    selected = [(path, _spec_for_zip(path)) for path in zip_paths]
    selected = [(path, spec) for path, spec in selected if spec is not None]
    if not selected:
        raise FileNotFoundError(f"no supported SCB-HF zip files found under {src}")

    for zip_path, spec in selected:
        subset_images = {"train": 0, "val": 0}
        subset_labels = {"train": 0, "val": 0}
        with ZipFile(zip_path) as zf:
            members = set(zf.namelist())
            label_names = sorted(
                name for name in members
                if "/labels/" in name and name.endswith(".txt")
            )
            for label_name in label_names:
                split = _split_from_label_name(label_name)
                if split is None:
                    continue
                image_name = _find_image_member(members, label_name)
                dst_stem = f"{spec.key}_{Path(label_name).stem}"
                dst_image = out / "images" / split / f"{dst_stem}{Path(image_name).suffix.lower()}"
                dst_label = out / "labels" / split / f"{dst_stem}.txt"

                dst_image.write_bytes(zf.read(image_name))
                remapped, counts = _remap_label_text(
                    zf.read(label_name).decode("utf-8", errors="replace"),
                    spec,
                )
                dst_label.write_text(remapped, encoding="utf-8")

                subset_images[split] += 1
                subset_labels[split] += 1
                summary["images"][split] += 1  # type: ignore[index]
                summary["labels"][split] += 1  # type: ignore[index]
                for class_name, value in counts.items():
                    summary["class_counts"][class_name] += value  # type: ignore[index]

        summary["subsets"].append({  # type: ignore[union-attr]
            "zip": str(zip_path),
            "key": spec.key,
            "images": subset_images,
            "labels": subset_labels,
        })

    _write_data_yaml(out)
    (out / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (out / "dataset_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare selected SCB-HF zip subsets as one YOLO dataset.")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    summary = prepare_scb_hf_yolo(args.src, args.out, overwrite=not args.no_overwrite)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
