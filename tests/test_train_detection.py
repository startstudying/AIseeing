from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from train_detection import _build_train_kwargs, _resolve_save_dir, train_detection


class _FakeYOLO:
    calls: list[dict] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.trainer = SimpleNamespace(save_dir=Path("/tmp/runs/detect/smoke"))

    def train(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace()


def test_resolve_save_dir_reads_ultralytics_trainer_dir() -> None:
    model = SimpleNamespace(trainer=SimpleNamespace(save_dir="/data/runs/detect/exp"))

    assert _resolve_save_dir(model, "fallback_project", "fallback_name") == Path("/data/runs/detect/exp")


def test_resolve_save_dir_falls_back_to_project_name() -> None:
    model = SimpleNamespace()

    assert _resolve_save_dir(model, "/data/runs/detect", "classroom") == Path("/data/runs/detect/classroom")


def test_build_train_kwargs_includes_fraction_and_optional_device() -> None:
    args = argparse.Namespace(
        data="data.yaml",
        epochs=1,
        imgsz=320,
        batch=4,
        workers=0,
        project="runs/detect",
        name="smoke",
        fraction=0.05,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        device="0",
    )

    kwargs = _build_train_kwargs(args)

    assert kwargs["fraction"] == 0.05
    assert kwargs["workers"] == 0
    assert kwargs["device"] == "0"
    assert kwargs["exist_ok"] is True


def test_train_detection_returns_best_checkpoint_path() -> None:
    _FakeYOLO.calls = []
    args = argparse.Namespace(
        data="data.yaml",
        epochs=1,
        imgsz=320,
        batch=2,
        workers=0,
        project="runs/detect",
        name="smoke",
        fraction=0.01,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        device="",
        weights="yolov8n.pt",
    )

    summary = train_detection(args, yolo_cls=_FakeYOLO)

    assert summary["save_dir"] == str(Path("/tmp/runs/detect/smoke"))
    assert summary["best_pt"] == str(Path("/tmp/runs/detect/smoke/weights/best.pt"))
    assert _FakeYOLO.calls[0]["fraction"] == 0.01
