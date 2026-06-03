"""课堂行为检测训练入口（YOLOv8）

基于 ultralytics YOLOv8 的课堂行为检测模型训练。

用法:
    python train_detection.py --epochs 50 --batch 16
    python train_detection.py --epochs 20 --device cpu

与 train.py 等价，提供语义化的命令入口。
"""
from __future__ import annotations

import argparse
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Classroom behavior YOLOv8 detection training')
    parser.add_argument('--data', type=str, default='dataset.yaml', help='Dataset config path')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='', help='Device (cuda device index or cpu)')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Pretrained weights')
    parser.add_argument('--project', type=str, default='runs/detect', help='Output directory')
    parser.add_argument('--name', type=str, default='classroom', help='Experiment name')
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


def main() -> None:
    args = parse_args()

    model = YOLO(args.weights)

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        exist_ok=True,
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

    results = model.train(**train_kwargs)
    print(f'Training complete, model saved to: {results.save_dir}')


if __name__ == '__main__':
    main()
