"""课堂行为检测训练入口（YOLOv8）

基于 ultralytics YOLOv8 的课堂行为检测模型训练。

用法:
    python train_detection.py --epochs 50 --batch 16
    python train_detection.py --epochs 20 --device cpu

与 train.py 等价，提供语义化的命令入口。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable


YOLOFactory = Callable[[str], Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Classroom behavior YOLOv8 detection training')
    parser.add_argument('--data', type=str, default='dataset.yaml', help='Dataset config path')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--workers', type=int, default=8, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='', help='Device (cuda device index or cpu)')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Pretrained weights')
    parser.add_argument('--project', type=str, default='runs/detect', help='Output directory')
    parser.add_argument('--name', type=str, default='classroom', help='Experiment name')
    parser.add_argument('--fraction', type=float, default=1.0, help='Dataset fraction for smoke runs')
    # Augmentation
    parser.add_argument('--hsv_h', type=float, default=0.015)
    parser.add_argument('--hsv_s', type=float, default=0.7)
    parser.add_argument('--hsv_v', type=float, default=0.4)
    parser.add_argument('--degrees', type=float, default=0.0)
    parser.add_argument('--translate', type=float, default=0.1)
    parser.add_argument('--scale', type=float, default=0.5)
    parser.add_argument('--fliplr', type=float, default=0.5)
    parser.add_argument('--flipud', type=float, default=0.0)
    parser.add_argument('--mosaic', type=float, default=1.0)
    parser.add_argument('--mixup', type=float, default=0.0)
    parser.add_argument('--copy_paste', type=float, default=0.0)
    return parser.parse_args()


def _resolve_save_dir(model: object, project: str, name: str) -> Path:
    """Return the Ultralytics run directory across train result versions."""
    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    if save_dir is not None:
        return Path(save_dir)
    return Path(project) / name


def _build_train_kwargs(args: argparse.Namespace) -> dict:
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        fraction=args.fraction,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        fliplr=args.fliplr,
        flipud=args.flipud,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
    )
    if args.device:
        train_kwargs['device'] = args.device
    return train_kwargs


def train_detection(args: argparse.Namespace, yolo_cls: YOLOFactory | None = None) -> dict[str, str]:
    if yolo_cls is None:
        from ultralytics import YOLO

        yolo_cls = YOLO

    model = yolo_cls(args.weights)
    train_kwargs = _build_train_kwargs(args)
    model.train(**train_kwargs)
    save_dir = _resolve_save_dir(model, args.project, args.name)
    best_pt = save_dir / "weights" / "best.pt"
    return {"save_dir": str(save_dir), "best_pt": str(best_pt)}


def main() -> None:
    args = parse_args()
    summary = train_detection(args)
    print(f"Training complete, run directory: {summary['save_dir']}")
    print(f"Best checkpoint: {summary['best_pt']}")


if __name__ == '__main__':
    main()
