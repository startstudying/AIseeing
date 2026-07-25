"""Phase 2 ablation:GRU vs Transformer 时序编码器对照实验

在完全相同的数据 / 损失 / 头 / 原型 / 评估口径下,只换时序编码器,
对比 state / micro / semantic / trend 四项指标 + 推理延迟。

用法:
  python experiments/ablation_encoder/run_ablation.py \
      --train-jsonl data/csl_pmnet_scb_real/scb_real_train.jsonl \
      --val-jsonl data/csl_pmnet_scb_real/scb_real_val.jsonl \
      --output-dir experiments/ablation_encoder/results \
      --epochs 50 --device cpu

产出:
  results/gru/best.pt + eval_report.json
  results/transformer/best.pt + eval_report.json
  results/ablation_summary.json  (并排对比 + 推理延迟)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.fuse_yolo_csl_pmnet import load_csl_model


def _run(cmd: list[str]) -> None:
    print("[ablation] $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))


def _eval(checkpoint: Path, val_jsonl: Path, output_json: Path, device: str) -> dict:
    cmd = [
        sys.executable, "evaluate_csl_pmnet.py",
        "--checkpoint", str(checkpoint),
        "--data-jsonl", str(val_jsonl),
        "--output-json", str(output_json),
        "--device", device,
    ]
    _run(cmd)
    return json.loads(output_json.read_text(encoding="utf-8"))


def _measure_latency(checkpoint: Path, runs: int = 20) -> float:
    """单窗口推理平均延迟(ms),CPU、batch=1"""
    model = load_csl_model(checkpoint, device="cpu")
    actions = [
        {"label": "read", "duration": 2.0, "confidence": 0.9},
        {"label": "write", "duration": 1.5, "confidence": 0.85},
        {"label": "raise_hand", "duration": 0.8, "confidence": 0.7},
    ]
    # warmup
    for _ in range(3):
        model.predict(actions)
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(actions)
    return (time.perf_counter() - start) / runs * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="GRU vs Transformer ablation")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-train", action="store_true",
                        help="跳过训练,只评估已存在的 checkpoint")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"variants": {}, "config": vars(args)}

    for temporal_type in ("gru", "transformer"):
        run_dir = args.output_dir / temporal_type
        run_dir.mkdir(parents=True, exist_ok=True)
        best_pt = run_dir / "best.pt"
        eval_json = run_dir / "eval_report.json"

        if not args.skip_train or not best_pt.exists():
            train_cmd = [
                sys.executable, "train_csl_pmnet.py",
                "--train-jsonl", str(args.train_jsonl),
                "--val-jsonl", str(args.val_jsonl),
                "--output-dir", str(run_dir),
                "--embed-dim", str(args.embed_dim),
                "--hidden-dim", str(args.hidden_dim),
                "--dropout", str(args.dropout),
                "--lr", str(args.lr),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--seed", str(args.seed),
                "--device", args.device,
                "--temporal-type", temporal_type,
            ]
            _run(train_cmd)
        else:
            print(f"[ablation] 跳过 {temporal_type} 训练(checkpoint 已存在)")

        report = _eval(best_pt, args.val_jsonl, eval_json, args.device)
        latency_ms = _measure_latency(best_pt)

        summary["variants"][temporal_type] = {
            "metrics": report["metrics"],
            "num_samples": report["num_samples"],
            "latency_ms_per_window": round(latency_ms, 3),
            "checkpoint": str(best_pt),
        }
        print(f"[ablation] {temporal_type}: {report['metrics']} latency={latency_ms:.2f}ms")

    summary_path = args.output_dir / "ablation_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[ablation] 汇总写入 {summary_path}")


if __name__ == "__main__":
    main()
