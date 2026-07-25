"""跑可解释性指标:fidelity + consistency

用冻结的 baseline checkpoint 在验证集上算解释性指标,产出 JSON 报告。

用法:
  python experiments/explanation/run_explanation.py \
      --checkpoint runs/baseline_v2_1/best.pt \
      --data-jsonl data/csl_pmnet_scb_real/scb_real_val.jsonl \
      --output-json experiments/explanation/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.explanation.metrics import (
    aggregate_consistency,
    aggregate_fidelity,
    compute_consistency,
    compute_fidelity,
)
from tools.build_csl_pmnet_dataset import CSLDataset
from tools.fuse_yolo_csl_pmnet import load_csl_model


def main() -> None:
    parser = argparse.ArgumentParser(description="可解释性指标:fidelity + consistency")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="限制样本数(0=全部),fidelity 较慢,建议调试时用小值")
    args = parser.parse_args()

    model = load_csl_model(args.checkpoint, device=args.device)

    dataset = CSLDataset(str(args.data_jsonl))
    samples: list[dict] = []
    for i in range(len(dataset)):
        samples.append(dataset[i])
        if args.max_samples and len(samples) >= args.max_samples:
            break

    print(f"[explanation] 样本数: {len(samples)}")

    print("[explanation] 计算 fidelity(逐 label 移除后翻转率)...")
    fidelity = compute_fidelity(model, samples)
    fid_agg = aggregate_fidelity(fidelity)

    print("[explanation] 计算 consistency(同模式稳定性)...")
    consistency = compute_consistency(model, samples)
    cons_agg = aggregate_consistency(consistency)

    report = {
        "checkpoint": str(args.checkpoint),
        "num_samples": len(samples),
        "fidelity_per_label": fidelity,
        "fidelity_summary": fid_agg,
        "consistency_per_pattern": consistency,
        "consistency_summary": cons_agg,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[explanation] mean_flip_rate={fid_agg['mean_flip_rate']}")
    print(f"[explanation] mean_consistency={cons_agg['mean_consistency']}")
    print(f"[explanation] 报告写入 {args.output_json}")


if __name__ == "__main__":
    main()
