"""YOLO classroom behavior inference CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classroom behavior inference")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input image, directory, video path, or camera index.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/classroom/weights/best.pt",
        help="YOLO checkpoint path.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="", help="Inference device")
    parser.add_argument(
        "--save-json",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write one JSON file per source item.",
    )
    parser.add_argument("--project", type=str, default="runs/infer", help="Output root")
    parser.add_argument("--name", type=str, default="exp", help="Run name")
    return parser.parse_args()


def _tensor_item(value: Any) -> float:
    """Return a scalar float from an Ultralytics tensor-like value."""
    if hasattr(value, "item"):
        return float(value.item())
    if hasattr(value, "tolist"):
        items = value.tolist()
        if isinstance(items, list):
            return float(items[0])
        return float(items)
    return float(value)


def _xyxy_list(value: Any) -> list[float]:
    """Return a flat [x1, y1, x2, y2] list from a YOLO box tensor."""
    if hasattr(value, "squeeze"):
        value = value.squeeze()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        value = [float(value)]
    return [round(float(v), 2) for v in value]


def result_to_json_payload(result: Any, names: dict[int, str] | list[str]) -> dict[str, Any]:
    """Serialize one Ultralytics result into the stable downstream JSON schema."""
    source_path = Path(result.path)
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(_tensor_item(box.cls))
            class_name = names[cls_id] if isinstance(names, list) else names.get(cls_id, str(cls_id))
            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "label": class_name,
                "confidence": round(_tensor_item(box.conf), 4),
                "bbox_xyxy": _xyxy_list(box.xyxy),
            })

    return {
        "source": str(source_path),
        "detections": detections,
    }


def main() -> None:
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)

    predict_kwargs: dict[str, Any] = {
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "project": args.project,
        "name": args.name,
        "save": True,
        "exist_ok": True,
    }
    if args.device:
        predict_kwargs["device"] = args.device

    results = model.predict(**predict_kwargs)

    if args.save_json:
        save_dir = Path(args.project) / args.name
        save_dir.mkdir(parents=True, exist_ok=True)

        for result in results:
            payload = result_to_json_payload(result, model.names)
            json_path = save_dir / f"{Path(result.path).stem}.json"
            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Saved JSON: {json_path}")

    print(f"Inference complete: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
