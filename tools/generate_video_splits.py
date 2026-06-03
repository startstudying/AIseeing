from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.ontology import load_ontology, map_label


VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


class SplitGenerationError(ValueError):
    """Human-readable split generation error."""


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(' ', '_')


def scan_videos(video_root: Path) -> list[Path]:
    return sorted([p for p in video_root.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXTS])


def infer_label_from_path(video_path: Path) -> str:
    for part in reversed(video_path.parts[:-1]):
        if part not in {'videos', 'video', 'clips', 'clip'}:
            return normalize_label(part)
    return 'unknown'


def infer_dataset_name(video_root: Path) -> str | None:
    normalized = video_root.as_posix().lower()
    dataset_tokens = {
        'sav': '/sav/',
        'eduaction': '/eduaction/',
        'daisee_proxy': '/daisee/',
    }
    for dataset_name, token in dataset_tokens.items():
        if token in normalized:
            return dataset_name
    return None


def load_label_map(label_map_path: Path | None) -> dict[str, str] | None:
    if label_map_path is None:
        return None
    if not label_map_path.exists():
        raise SplitGenerationError(f'Label map file does not exist: {label_map_path}')

    try:
        data = json.loads(label_map_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise SplitGenerationError(f'Failed to parse label map JSON: {label_map_path}. {exc}') from exc

    if not isinstance(data, dict):
        raise SplitGenerationError('Label map must be a JSON object: {"source_label": "unified_action"}.')

    normalized = {}
    for src, dst in data.items():
        if not isinstance(src, str) or not isinstance(dst, str):
            raise SplitGenerationError('Label map keys and values must be strings.')
        normalized[normalize_label(src)] = normalize_label(dst)
    return normalized


def load_ontology_label_map(ontology_path: Path | None, dataset_name: str | None) -> dict[str, str] | None:
    if ontology_path is None or dataset_name is None:
        return None

    ontology = load_ontology(ontology_path)
    dataset_key = normalize_label(dataset_name)
    mappings = ontology['dataset_mappings']
    if dataset_key not in mappings:
        raise SplitGenerationError(f'Dataset mapping not found in ontology: {dataset_name}')
    return mappings[dataset_key]


def build_class_index(labels: list[str]) -> dict[str, int]:
    classes = sorted(set(labels))
    if not classes:
        raise SplitGenerationError('No valid classes found after scanning videos.')
    return {label: idx for idx, label in enumerate(classes)}


def write_txt_split(items: list[dict], class_index: dict[str, int], dst: Path) -> None:
    lines = ['# video_path label']
    for item in items:
        lines.append(f"{item['relative_path']} {class_index[item['label']]}")
    dst.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_json_split(items: list[dict], dst: Path) -> None:
    payload = []
    for item in items:
        payload.append(
            {
                'video_path': item['relative_path'],
                'label': item['label'],
            }
        )
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def count_per_class(items: list[dict], classes: list[str]) -> dict[str, int]:
    counts = {name: 0 for name in classes}
    for item in items:
        counts[item['label']] = counts.get(item['label'], 0) + 1
    return counts


def warn_for_data_issues(items: list[dict], label_map: dict[str, str] | None, min_videos_per_class: int) -> None:
    seen = set()
    dupes = set()
    for item in items:
        normalized_path = item['relative_path'].lower()
        if normalized_path in seen:
            dupes.add(item['relative_path'])
        seen.add(normalized_path)

    if dupes:
        warnings.warn(
            f'Found duplicated video paths ({len(dupes)}): {sorted(dupes)[:5]}',
            stacklevel=2,
        )

    total_counts: dict[str, int] = {}
    for item in items:
        total_counts[item['label']] = total_counts.get(item['label'], 0) + 1

    empty_classes: list[str] = []
    if label_map:
        mapped_classes = sorted(set(label_map.values()))
        empty_classes = [c for c in mapped_classes if total_counts.get(c, 0) == 0]

    if empty_classes:
        warnings.warn(
            f'Found empty classes after mapping: {empty_classes}',
            stacklevel=2,
        )

    if min_videos_per_class > 0:
        low_sample_classes = [k for k, v in sorted(total_counts.items()) if v < min_videos_per_class]
        if low_sample_classes:
            warnings.warn(
                f'Classes with samples < {min_videos_per_class}: {[(c, total_counts[c]) for c in low_sample_classes]}',
                stacklevel=2,
            )


def resolve_label(
    source_label: str,
    label_map: dict[str, str] | None,
    unknown_labels: dict[str, int],
    dataset_name: str | None = None,
    ontology_path: Path | None = None,
) -> str:
    if dataset_name and ontology_path:
        mapped = map_label(dataset_name, source_label, ontology_path)
        if mapped == 'unknown' and source_label != 'unknown':
            unknown_labels[source_label] = unknown_labels.get(source_label, 0) + 1
        return mapped

    if label_map is None:
        if source_label == 'unknown':
            unknown_labels[source_label] = unknown_labels.get(source_label, 0) + 1
        return source_label

    if source_label not in label_map:
        unknown_labels[source_label] = unknown_labels.get(source_label, 0) + 1
        return 'unknown'

    return label_map[source_label]


def validate_inputs(video_root: Path, train_ratio: float) -> None:
    if not video_root.exists() or not video_root.is_dir():
        raise SplitGenerationError(f'Video root does not exist or is not a directory: {video_root}')

    if not 0.0 < train_ratio < 1.0:
        raise SplitGenerationError(f'--train-ratio must be in (0, 1), got {train_ratio}.')


def generate_splits(
    video_root: Path,
    train_out: Path,
    val_out: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    output_format: str = 'txt',
    label_map_path: Path | None = None,
    ontology_path: Path | None = None,
    dataset_name: str | None = None,
    class_index_out: Path | None = None,
    stats_out: Path | None = None,
    min_videos_per_class: int = 1,
) -> None:
    validate_inputs(video_root, train_ratio)
    label_map = load_label_map(label_map_path)
    resolved_dataset_name = dataset_name or infer_dataset_name(video_root)
    ontology_label_map = load_ontology_label_map(ontology_path, resolved_dataset_name)

    videos = scan_videos(video_root)
    if not videos:
        raise SplitGenerationError(
            f'No video files found under {video_root}. Supported extensions: {sorted(VIDEO_EXTS)}'
        )

    unknown_labels: dict[str, int] = {}
    items = []
    for path in videos:
        rel = path.relative_to(video_root).as_posix()
        source_label = infer_label_from_path(path)
        label = resolve_label(
            source_label,
            ontology_label_map or label_map,
            unknown_labels,
            resolved_dataset_name,
            ontology_path,
        )
        items.append(
            {
                'path': path,
                'relative_path': rel,
                'source_label': source_label,
                'label': label,
            }
        )

    warn_for_data_issues(items, ontology_label_map or label_map, min_videos_per_class)

    rng = random.Random(seed)
    rng.shuffle(items)

    split_idx = int(len(items) * train_ratio)
    train_items = items[:split_idx]
    val_items = items[split_idx:]

    if not train_items or not val_items:
        warnings.warn(
            'Train or val split is empty. Consider adjusting --train-ratio or collecting more videos.',
            stacklevel=2,
        )

    class_index = build_class_index([item['label'] for item in items])

    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)

    if output_format == 'txt':
        write_txt_split(train_items, class_index, train_out)
        write_txt_split(val_items, class_index, val_out)
    else:
        write_json_split(train_items, train_out)
        write_json_split(val_items, val_out)

    class_index_path = class_index_out or (train_out.parent / 'class_index.json')
    class_index_path.parent.mkdir(parents=True, exist_ok=True)
    class_index_path.write_text(json.dumps(class_index, ensure_ascii=False, indent=2), encoding='utf-8')

    classes = sorted(class_index.keys())
    stats = {
        'total_videos': len(items),
        'classes': classes,
        'dataset_name': resolved_dataset_name,
        'train_count_per_class': count_per_class(train_items, classes),
        'val_count_per_class': count_per_class(val_items, classes),
        'unknown_labels': unknown_labels,
    }

    stats_path = stats_out or (train_out.parent / 'split_stats.json')
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Generate train/val manifests by scanning local classroom videos.')
    parser.add_argument('--video-root', type=Path, required=True)
    parser.add_argument('--train-out', type=Path, required=True)
    parser.add_argument('--val-out', type=Path, required=True)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--format', choices=['txt', 'json'], default='txt')
    parser.add_argument('--label-map', type=Path, default=None, help='JSON mapping: source_label -> unified_action.')
    parser.add_argument('--ontology', type=Path, default=Path('data/action_ontology.json'), help='Unified action ontology JSON path.')
    parser.add_argument('--dataset-name', type=str, default=None, help='Dataset key used in ontology, e.g. sav / eduaction / daisee_proxy.')
    parser.add_argument('--class-index-out', type=Path, default=None, help='Output path for frozen class index JSON.')
    parser.add_argument('--stats-out', type=Path, default=None, help='Output path for split stats JSON.')
    parser.add_argument('--min-videos-per-class', type=int, default=1, help='Warn when class samples are below this value.')
    return parser.parse_args()


if __name__ == '__main__':
    try:
        args = parse_args()
        generate_splits(
            video_root=args.video_root,
            train_out=args.train_out,
            val_out=args.val_out,
            train_ratio=args.train_ratio,
            seed=args.seed,
            output_format=args.format,
            label_map_path=args.label_map,
            ontology_path=args.ontology,
            dataset_name=args.dataset_name,
            class_index_out=args.class_index_out,
            stats_out=args.stats_out,
            min_videos_per_class=args.min_videos_per_class,
        )
    except SplitGenerationError as exc:
        print(f'[generate_video_splits] {exc}', file=sys.stderr)
        raise SystemExit(1)
