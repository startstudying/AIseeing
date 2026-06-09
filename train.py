import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Classroom behavior YOLOv8 training')
    parser.add_argument('--data', type=str, default='dataset.yaml', help='Dataset config')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='', help='Device')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Pretrained weights')
    parser.add_argument('--project', type=str, default='runs/train', help='Output dir')
    parser.add_argument('--name', type=str, default='classroom', help='Experiment name')
    # Augmentation
    parser.add_argument('--hsv_h', type=float, default=0.015, help='HSV hue')
    parser.add_argument('--hsv_s', type=float, default=0.7, help='HSV saturation')
    parser.add_argument('--hsv_v', type=float, default=0.4, help='HSV value')
    parser.add_argument('--degrees', type=float, default=0.0, help='Rotation degrees')
    parser.add_argument('--translate', type=float, default=0.1, help='Translation')
    parser.add_argument('--scale', type=float, default=0.5, help='Scale')
    parser.add_argument('--fliplr', type=float, default=0.5, help='Flip left-right')
    parser.add_argument('--flipud', type=float, default=0.0, help='Flip up-down')
    parser.add_argument('--mosaic', type=float, default=1.0, help='Mosaic')
    parser.add_argument('--mixup', type=float, default=0.0, help='MixUp')
    parser.add_argument('--copy_paste', type=float, default=0.0, help='CopyPaste')
    return parser.parse_args()


def main():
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

    # 训练结果保存在 runs/train/{name} 目录
    save_dir = str(Path(args.project) / args.name)
    print(f'Training complete!')
    print(f'Model saved to: {save_dir}/weights/best.pt')
    print(f'Last checkpoint: {save_dir}/weights/last.pt')


if __name__ == '__main__':
    main()
