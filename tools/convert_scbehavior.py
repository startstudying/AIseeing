from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.ontology import get_unified_actions, map_label


VALID_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def _normalize_label(label: str) -> str:
    return label.strip().lower().replace(' ', '_')


def _resolve_class_map(ontology_path: Path | None = None) -> dict[str, int]:
    """获取类别到索引的映射（YOLO格式使用0-based索引）"""
    actions = [
        action for action in get_unified_actions(ontology_path)
        if action not in {'head_down', 'unknown'}
    ]
    # YOLO使用0-based索引
    return {action: idx for idx, action in enumerate(actions)}


def _load_raw_records(src: Path) -> list[dict]:
    raw = json.loads(src.read_text(encoding='utf-8'))
    if isinstance(raw, dict) and 'images' in raw:
        return raw['images']
    if isinstance(raw, list):
        return raw
    raise ValueError('Unsupported SCBehavior annotation format. Expected a list or an object with an images field.')


def _copy_image(src_root: Path, rel_path: str, dst_root: Path) -> str:
    src_image = src_root / rel_path
    dst_image = dst_root / Path(rel_path).name
    dst_image.parent.mkdir(parents=True, exist_ok=True)
    if src_image.exists() and src_image.resolve() != dst_image.resolve():
        shutil.copy2(src_image, dst_image)
    return dst_image.name


def _bbox_to_yolo_format(x1: float, y1: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """将COCO格式bbox [x1, y1, w, h] 转换为 YOLO格式 [x_center, y_center, w, h]（归一化）"""
    if img_w == 0 or img_h == 0:
        return 0.5, 0.5, 0.0, 0.0
    
    x_center = (x1 + w / 2) / img_w
    y_center = (y1 + h / 2) / img_h
    norm_w = w / img_w
    norm_h = h / img_h
    
    # 限制在0-1范围内
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    norm_w = max(0.0, min(1.0, norm_w))
    norm_h = max(0.0, min(1.0, norm_h))
    
    return x_center, y_center, norm_w, norm_h


def _build_yolo_labels(
    records: Iterable[dict],
    image_root: Path,
    images_dir: Path,
    labels_dir: Path,
    class_map: dict[str, int],
    ontology_path: Path | None = None,
) -> int:
    """构建YOLO格式的标签文件
    
    返回成功处理的图片数量
    """
    labels_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    
    for item in records:
        rel_path = item.get('file_name') or item.get('image') or item.get('image_path')
        if not rel_path:
            continue
        ext = Path(rel_path).suffix.lower()
        if ext and ext not in VALID_IMAGE_EXTS:
            continue
        
        # 复制图片
        copied_name = _copy_image(image_root, rel_path, images_dir)
        
        # 获取图片尺寸
        width = int(item.get('width', 0))
        height = int(item.get('height', 0))
        
        # 构建YOLO标签行
        yolo_lines = []
        for obj in item.get('annotations', item.get('instances', [])):
            label = map_label('scbehavior', obj['label'], ontology_path)
            if label not in class_map:
                continue
            
            class_id = class_map[label]
            x1, y1, w, h = obj['bbox']
            
            # 转换为YOLO格式
            x_center, y_center, norm_w, norm_h = _bbox_to_yolo_format(
                float(x1), float(y1), float(w), float(h), width, height
            )
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        
        # 写入标签文件（与图片同名，扩展名改为.txt）
        label_filename = Path(copied_name).stem + '.txt'
        label_path = labels_dir / label_filename
        label_path.write_text('\n'.join(yolo_lines), encoding='utf-8')
        
        processed += 1
    
    return processed


def _build_coco(
    records: Iterable[dict],
    image_root: Path,
    split_dir: Path,
    class_map: dict[str, int],
    ontology_path: Path | None = None,
    image_id_start: int = 1,
    ann_id_start: int = 1,
) -> tuple[dict, int, int]:
    """保留COCO格式输出用于兼容性"""
    images = []
    annotations = []
    categories = [{'id': v, 'name': k} for k, v in class_map.items()]
    image_id = image_id_start
    ann_id = ann_id_start

    for item in records:
        rel_path = item.get('file_name') or item.get('image') or item.get('image_path')
        if not rel_path:
            continue
        ext = Path(rel_path).suffix.lower()
        if ext and ext not in VALID_IMAGE_EXTS:
            continue

        width = int(item.get('width', 0))
        height = int(item.get('height', 0))
        copied_name = _copy_image(image_root, rel_path, split_dir)
        images.append({'id': image_id, 'file_name': copied_name, 'width': width, 'height': height})

        for obj in item.get('annotations', item.get('instances', [])):
            label = map_label('scbehavior', obj['label'], ontology_path)
            if label not in class_map:
                continue
            x1, y1, w, h = obj['bbox']
            annotations.append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': class_map[label],
                'bbox': [x1, y1, w, h],
                'area': float(w) * float(h),
                'iscrowd': 0,
            })
            ann_id += 1

        image_id += 1

    return {'images': images, 'annotations': annotations, 'categories': categories}, image_id, ann_id


def convert_dataset(
    src: Path,
    image_root: Path,
    out_root: Path,
    train_ratio: float,
    seed: int,
    ontology_path: Path | None = None,
    output_format: str = 'yolo',
) -> None:
    """转换数据集
    
    Args:
        src: 原始标注文件路径
        image_root: 图片根目录
        out_root: 输出根目录
        train_ratio: 训练集比例
        seed: 随机种子
        ontology_path: 本体文件路径
        output_format: 输出格式，'yolo' 或 'coco' 或 'both'
    """
    records = _load_raw_records(src)
    random.Random(seed).shuffle(records)
    split_idx = int(len(records) * train_ratio)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    # 创建目录结构
    train_img_dir = out_root / 'images' / 'train'
    val_img_dir = out_root / 'images' / 'val'
    train_lbl_dir = out_root / 'labels' / 'train'
    val_lbl_dir = out_root / 'labels' / 'val'
    
    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # 获取类别映射
    class_map = _resolve_class_map(ontology_path)
    
    # 输出YOLO格式
    if output_format in ('yolo', 'both'):
        print(f"Converting to YOLO format...")
        train_count = _build_yolo_labels(train_records, image_root, train_img_dir, train_lbl_dir, class_map, ontology_path)
        val_count = _build_yolo_labels(val_records, image_root, val_img_dir, val_lbl_dir, class_map, ontology_path)
        print(f"YOLO format: {train_count} train images, {val_count} val images")
    
    # 输出COCO格式（用于兼容性）
    if output_format in ('coco', 'both'):
        (out_root / 'annotations').mkdir(parents=True, exist_ok=True)
        train_coco, next_image_id, next_ann_id = _build_coco(
            train_records, image_root, train_img_dir, class_map, ontology_path
        )
        val_coco, _, _ = _build_coco(
            val_records, image_root, val_img_dir, class_map, ontology_path, next_image_id, next_ann_id
        )
        
        (out_root / 'annotations' / 'train.json').write_text(
            json.dumps(train_coco, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        (out_root / 'annotations' / 'val.json').write_text(
            json.dumps(val_coco, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print(f"COCO format: saved to annotations/train.json and annotations/val.json")
    
    # 输出类别名称文件（YOLO训练需要）
    names_file = out_root / 'classes.txt'
    # 按class_id排序
    sorted_names = [name for name, _ in sorted(class_map.items(), key=lambda x: x[1])]
    names_file.write_text('\n'.join(sorted_names), encoding='utf-8')
    print(f"Class names saved to {names_file}")
    
    print(f"\nDataset structure:")
    print(f"  {out_root}/")
    print(f"  ├── images/")
    print(f"  │   ├── train/  ({len(list(train_img_dir.glob('*')))} images)")
    print(f"  │   └── val/    ({len(list(val_img_dir.glob('*')))} images)")
    print(f"  ├── labels/")
    print(f"  │   ├── train/  ({len(list(train_lbl_dir.glob('*.txt')))} labels)")
    print(f"  │   └── val/    ({len(list(val_lbl_dir.glob('*.txt')))} labels)")
    print(f"  └── classes.txt")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert SCBehavior-like annotations into YOLO format.')
    parser.add_argument('--src', type=Path, required=True, help='Raw JSON annotations file.')
    parser.add_argument('--image-root', type=Path, required=True, help='Directory containing the source images.')
    parser.add_argument('--out-root', type=Path, default=Path('data/scbehavior'))
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ontology', type=Path, default=Path('data/action_ontology.json'), help='Unified action ontology JSON path.')
    parser.add_argument('--format', choices=['yolo', 'coco', 'both'], default='yolo', help='Output format.')
    args = parser.parse_args()
    convert_dataset(args.src, args.image_root, args.out_root, args.train_ratio, args.seed, args.ontology, args.format)
