"""Fuse tracked YOLO behavior detections into CSL-PMNet action windows."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.csl_pmnet import CSLPMNet
from models.model_outputs import ACTION_LABELS


VALID_ACTIONS = set(ACTION_LABELS)
VALID_ACTIONS.discard("unknown")


def _frame_tracks(frame: dict) -> Iterable[dict]:
    return frame.get("tracks") or frame.get("detections") or []


def build_action_windows(
    frames: list[dict],
    window_seconds: float = 20.0,
    step_seconds: float | None = None,
) -> list[dict]:
    """Group tracked detection frames into CSL-PMNet action windows."""
    step = float(step_seconds or window_seconds)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for frame in frames:
        timestamp = float(frame.get("timestamp", frame.get("frame_index", 0.0)))
        for idx, track in enumerate(_frame_tracks(frame)):
            label = str(track.get("label", "unknown"))
            if label not in VALID_ACTIONS:
                continue
            student_id = int(track.get("track_id", idx + 1))
            grouped[student_id].append({
                "timestamp": timestamp,
                "label": label,
                "duration": float(track.get("duration", 1.0)),
                "confidence": float(track.get("confidence", track.get("score", 1.0))),
            })

    windows: list[dict] = []
    for student_id, events in sorted(grouped.items()):
        events.sort(key=lambda item: item["timestamp"])
        if not events:
            continue
        max_time = events[-1]["timestamp"]
        start = 0.0
        while start <= max_time:
            end = start + float(window_seconds)
            actions = [
                {
                    "label": event["label"],
                    "duration": event["duration"],
                    "confidence": event["confidence"],
                }
                for event in events
                if start <= event["timestamp"] <= end
            ]
            if actions:
                windows.append({
                    "student_id": student_id,
                    "start_time": round(start, 3),
                    "end_time": round(end, 3),
                    "actions": actions,
                })
            start += step
    return windows


def load_csl_model(checkpoint_path: Path, device: str = "cpu") -> CSLPMNet:
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    train_args = checkpoint.get("args", {})
    model_kwargs = {
        key: train_args[key]
        for key in ("embed_dim", "hidden_dim", "dropout", "temporal_type")
        if key in train_args
    }
    model = CSLPMNet(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_windows(model: CSLPMNet, windows: list[dict]) -> list[dict]:
    results: list[dict] = []
    for window in windows:
        prediction = model.predict(window["actions"])
        prediction_payload = asdict(prediction)
        results.append({
            **window,
            "window_start": window["start_time"],
            "window_end": window["end_time"],
            "state": prediction_payload["state"],
            "confidence": prediction_payload["state_confidence"],
            "evidence": prediction_payload["evidence"],
            "trend": prediction_payload["trend"],
            "prediction": prediction_payload,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse tracked YOLO detections into CSL-PMNet predictions.")
    parser.add_argument("--frames-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--step-seconds", type=float, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()

    frames = json.loads(args.frames_json.read_text(encoding="utf-8"))
    windows = build_action_windows(frames, args.window_seconds, args.step_seconds)
    payload: dict[str, object] = {"num_windows": len(windows), "windows": windows}
    if args.checkpoint is not None:
        device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        if device == "auto":
            device = "cpu"
        model = load_csl_model(args.checkpoint, device=device)
        payload["windows"] = predict_windows(model, windows)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"num_windows": len(windows), "output": str(args.output_json)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
