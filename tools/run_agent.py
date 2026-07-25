"""Run the Agent teaching-feedback chain on a fuse output file.

Usage:
  python tools/run_agent.py --fuse-json <path> --output-json <path>

Input: the JSON written by tools/fuse_yolo_csl_pmnet.py (with --checkpoint),
       i.e. {"num_windows": N, "windows": [...]}.
Output: a ClassroomReport JSON.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent import run_classroom_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Agent teaching-feedback chain on fuse output."
    )
    parser.add_argument("--fuse-json", type=Path, required=True, help="fuse output JSON")
    parser.add_argument("--output-json", type=Path, required=True, help="report output JSON")
    args = parser.parse_args()

    payload = json.loads(args.fuse_json.read_text(encoding="utf-8"))
    windows = payload.get("windows", [])
    report = run_classroom_analysis(windows)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "total_windows": report.total_windows,
                "total_students": report.total_students,
                "at_risk_students": report.at_risk_students,
                "output": str(args.output_json),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
