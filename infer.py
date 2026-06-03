import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="课堂行为识别推理脚本")
    parser.add_argument("--source", type=str, required=True,
                        help="输入源：图片路径、目录、视频路径或摄像头索引")
    parser.add_argument("--weights", type=str, default="runs/train/classroom/weights/best.pt",
                        help="模型权重路径")
    parser.add_argument("--imgsz", type=int, default=640, help="推理图像尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--device", type=str, default="", help="推理设备")
    parser.add_argument("--save-json", action=argparse.BooleanOptionalAction, default=True,
                        help="将每张图片的检测结果保存为 JSON (使用 --no-save-json 禁用)")
    parser.add_argument("--project", type=str, default="runs/infer", help="输出根目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)

    predict_kwargs = dict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        project=args.project,
        name=args.name,
        save=True,
        exist_ok=True,
    )
    if args.device:
        predict_kwargs["device"] = args.device

    results = model.predict(**predict_kwargs)

    if args.save_json:
        save_dir = Path(args.project) / args.name
        save_dir.mkdir(parents=True, exist_ok=True)

        for r in results:
            source_path = Path(r.path)
            stem = source_path.stem

            detections = []
            if r.boxes is not None and len(r.boxes) > 0:
                names = model.names  # {0: 'read', 1: 'write', ...}
                for box in r.boxes:
                    cls_id = int(box.cls.item())
                    conf = round(float(box.conf.item()), 4)
                    xyxy = box.xyxy.squeeze().tolist()
                    # xyxy 可能是单个框的列表
                    if isinstance(xyxy, float):
                        xyxy = [xyxy]
                    detections.append({
                        "class_id": cls_id,
                        "class_name": names[cls_id],
                        "confidence": conf,
                        "bbox_xyxy": [round(v, 2) for v in xyxy],
                    })

            out = {
                "source": str(source_path),
                "detections": detections,
            }

            json_path = save_dir / f"{stem}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            print(f"  已保存 JSON: {json_path}")

    print(f"\n推理完成，结果保存于: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
