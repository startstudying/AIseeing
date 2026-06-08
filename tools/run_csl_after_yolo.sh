#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/AIseeing}"
LOG_DIR="${LOG_DIR:-/data/runs/logs}"
YOLO_PID_FILE="${YOLO_PID_FILE:-$LOG_DIR/scb_behavior_yolov8m_e120.pid}"
YOLO_BEST="${YOLO_BEST:-/data/runs/detect/scb_behavior_yolov8m_e120/weights/best.pt}"

TRAIN_JSONL="${TRAIN_JSONL:-/data/csl_pmnet_data/scb_real_train_from_yolo.jsonl}"
VAL_JSONL="${VAL_JSONL:-/data/csl_pmnet_data/scb_real_val_from_yolo.jsonl}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-/data/csl_pmnet_runs/scb_real_z100_e50/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/csl_pmnet_runs/scb_real_z100_e100_es}"
EVAL_JSON="${EVAL_JSON:-$OUTPUT_DIR/eval_report.json}"

export ROCM_PATH="${ROCM_PATH:-/opt/dtk-25.04}"
export LD_LIBRARY_PATH="$ROCM_PATH/hip/lib:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

if [[ -f "$YOLO_PID_FILE" ]]; then
    yolo_pid="$(cat "$YOLO_PID_FILE")"
    echo "[run_csl_after_yolo] waiting for YOLO pid=$yolo_pid"
    while kill -0 "$yolo_pid" 2>/dev/null; do
        sleep 60
    done
fi

if [[ ! -f "$YOLO_BEST" ]]; then
    echo "[run_csl_after_yolo] YOLO best checkpoint missing: $YOLO_BEST" >&2
    exit 1
fi

cd "$PROJECT_DIR"
echo "[run_csl_after_yolo] starting CSL-PMNet resume training"
python3 train_csl_pmnet.py \
    --train-jsonl "$TRAIN_JSONL" \
    --val-jsonl "$VAL_JSONL" \
    --output-dir "$OUTPUT_DIR" \
    --epochs 100 \
    --batch-size 64 \
    --lr 3e-4 \
    --embed-dim 192 \
    --hidden-dim 192 \
    --dropout 0.2 \
    --device cuda \
    --patience 12 \
    --min-delta 0.001 \
    --save-last \
    --resume-checkpoint "$RESUME_CHECKPOINT"

echo "[run_csl_after_yolo] evaluating CSL-PMNet best checkpoint"
python3 evaluate_csl_pmnet.py \
    --checkpoint "$OUTPUT_DIR/best.pt" \
    --data-jsonl "$VAL_JSONL" \
    --output-json "$EVAL_JSON" \
    --batch-size 64 \
    --device cuda

echo "[run_csl_after_yolo] done: $OUTPUT_DIR"
