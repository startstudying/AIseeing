"""Check remote GPU and training status over SSH.

The password is read from AISEEING_SSH_PASSWORD and is never printed.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

import paramiko


DEFAULT_YOLO_PID_FILE = "/data/runs/logs/scb_behavior_yolov8m_e120.pid"
DEFAULT_YOLO_LOG = "/data/runs/logs/scb_behavior_yolov8m_e120.log"
DEFAULT_YOLO_ARTIFACT_DIR = "/data/runs/detect/scb_behavior_yolov8m_e120"
DEFAULT_CSL_PID_FILE = "/data/runs/logs/csl_after_yolo.pid"
DEFAULT_CSL_LOG = "/data/runs/logs/csl_after_yolo.log"
DEFAULT_CSL_ARTIFACT_DIR = "/data/csl_pmnet_runs/scb_real_z100_e100_es"


def run(client: paramiko.SSHClient, command: str) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(command, get_pty=False, timeout=90)
    del stdin
    code = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    return code, out, err


def build_remote_command(
    mode: str,
    *,
    yolo_pid_file: str = DEFAULT_YOLO_PID_FILE,
    yolo_log: str = DEFAULT_YOLO_LOG,
    yolo_artifact_dir: str = DEFAULT_YOLO_ARTIFACT_DIR,
    csl_pid_file: str = DEFAULT_CSL_PID_FILE,
    csl_log: str = DEFAULT_CSL_LOG,
    csl_artifact_dir: str = DEFAULT_CSL_ARTIFACT_DIR,
) -> str:
    if mode == "torch":
        return f"""
python3 -c "import torch; print('torch_version', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('cuda_device_count', torch.cuda.device_count());\
if torch.cuda.is_available():\
    print('current_device', torch.cuda.current_device()); print('device_name', torch.cuda.get_device_name(0));\
    print('memory_allocated', torch.cuda.memory_allocated(0)); print('memory_reserved', torch.cuda.memory_reserved(0))"
printf '=== yolo pid file ===\\n'; cat {yolo_pid_file} 2>/dev/null || true
printf '=== yolo status ===\\n'; yolo_pid="$(cat {yolo_pid_file} 2>/dev/null || true)"; if [ -n "$yolo_pid" ]; then ps -p "$yolo_pid" -o pid,etime,stat,cmd || true; else echo "YOLO_PID_MISSING"; fi
printf '=== latest progress ===\\n'
python3 - <<'PY'
from pathlib import Path
path=Path("{yolo_log}")
text=path.read_text(errors="replace") if path.exists() else ""
lines=[line.strip() for line in text.replace("\\r","\\n").splitlines() if "/120" in line or "GPU_mem" in line or "Starting training" in line]
print("\\n".join(lines[-12:]))
PY
"""

    if mode == "summary":
        return f"""
printf '=== active summary ===\\n'
yolo_pid="$(cat {yolo_pid_file} 2>/dev/null || true)"
csl_pid="$(cat {csl_pid_file} 2>/dev/null || true)"
echo "YOLO pid=${{yolo_pid:-missing}} log={yolo_log} artifacts={yolo_artifact_dir}"
echo "CSL watcher pid=${{csl_pid:-missing}} log={csl_log} artifacts={csl_artifact_dir}"
printf '=== yolo status ===\\n'; if [ -n "$yolo_pid" ]; then ps -p "$yolo_pid" -o pid,etime,stat,cmd || true; else echo "YOLO_PID_MISSING"; fi
printf '=== csl watcher status ===\\n'; if [ -n "$csl_pid" ]; then ps -p "$csl_pid" -o pid,etime,stat,cmd || true; else echo "CSL_PID_MISSING"; fi
printf '=== latest progress ===\\n'
python3 - <<'PY'
from pathlib import Path
for label, path in [("YOLO", Path("{yolo_log}")), ("CSL", Path("{csl_log}"))]:
    text=path.read_text(errors="replace") if path.exists() else ""
    lines=[line.strip() for line in text.replace("\\r","\\n").splitlines() if "epoch" in line.lower() or "/120" in line or "GPU_mem" in line or "F1" in line or "eval" in line.lower()]
    print(f"{label}: " + (lines[-1] if lines else "no progress line found"))
PY
"""

    return f"""
set +e
YOLO_PID_FILE="{yolo_pid_file}"
YOLO_LOG="{yolo_log}"
YOLO_DIR="{yolo_artifact_dir}"
CSL_PID_FILE="{csl_pid_file}"
CSL_LOG="{csl_log}"
CSL_DIR="{csl_artifact_dir}"

printf '=== date ===\\n'; date
printf '=== gpu ===\\n'; nvidia-smi --query-gpu=name,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits || true
printf '=== gpu processes ===\\n'; nvidia-smi pmon -c 1 || true

printf '=== active summary ===\\n'
yolo_pid="$(cat "$YOLO_PID_FILE" 2>/dev/null || true)"
csl_pid="$(cat "$CSL_PID_FILE" 2>/dev/null || true)"
echo "YOLO pid=${{yolo_pid:-missing}} pid_file=$YOLO_PID_FILE log=$YOLO_LOG artifacts=$YOLO_DIR"
echo "CSL watcher pid=${{csl_pid:-missing}} pid_file=$CSL_PID_FILE log=$CSL_LOG artifacts=$CSL_DIR"

printf '=== pid files ===\\n'
printf 'YOLO_PID_FILE=%s\\n' "$YOLO_PID_FILE"; cat "$YOLO_PID_FILE" 2>/dev/null || echo "YOLO_PID_FILE_MISSING"
printf 'CSL_PID_FILE=%s\\n' "$CSL_PID_FILE"; cat "$CSL_PID_FILE" 2>/dev/null || echo "CSL_PID_FILE_MISSING"

printf '=== ps yolo ===\\n'
if [ -n "$yolo_pid" ]; then ps -p "$yolo_pid" -o pid,etime,stat,cmd || echo "YOLO_PROCESS_NOT_RUNNING"; else echo "YOLO_PID_MISSING"; fi
printf '=== ps csl watcher ===\\n'
if [ -n "$csl_pid" ]; then ps -p "$csl_pid" -o pid,etime,stat,cmd || echo "CSL_WATCHER_NOT_RUNNING"; else echo "CSL_PID_MISSING"; fi

printf '=== training processes ===\\n'
ps -eo pid,ppid,stat,etime,cmd | grep -E 'yolo|train_detection|train_csl|csl_pmnet|ultralytics|python' | grep -v grep | head -60 || true

printf '=== yolo progress ===\\n'
python3 - <<'PY'
from pathlib import Path
path=Path("{yolo_log}")
print(f"log_path={{path}}")
text=path.read_text(errors="replace") if path.exists() else ""
lines=[line.strip() for line in text.replace("\\r","\\n").splitlines() if "/120" in line or "GPU_mem" in line or "Starting training" in line or "epoch" in line.lower()]
print("\\n".join(lines[-20:]) if lines else "NO_YOLO_PROGRESS_LINES")
PY

printf '=== yolo artifacts and metrics ===\\n'
ls -lah "$YOLO_DIR" "$YOLO_DIR/weights" 2>/dev/null || true
[ -f "$YOLO_DIR/weights/best.pt" ] && echo "YOLO_BEST_OK: $YOLO_DIR/weights/best.pt" || echo "YOLO_BEST_MISSING: $YOLO_DIR/weights/best.pt"
[ -f "$YOLO_DIR/weights/last.pt" ] && echo "YOLO_LAST_OK: $YOLO_DIR/weights/last.pt" || echo "YOLO_LAST_MISSING: $YOLO_DIR/weights/last.pt"
python3 - <<'PY'
from pathlib import Path
import csv
path=Path("{yolo_artifact_dir}")/"results.csv"
print(f"results.csv={{path}}")
if not path.exists():
    print("YOLO_RESULTS_CSV_MISSING")
else:
    rows=list(csv.DictReader(path.open(newline="", errors="replace")))
    if rows:
        last=rows[-1]
        wanted=[k for k in last if "mAP" in k or "precision" in k or "recall" in k or k.strip()=="epoch"]
        print("YOLO metrics/mAP:", {{k:last[k] for k in wanted}})
    else:
        print("YOLO_RESULTS_CSV_EMPTY")
print("per-class/mAP: check YOLO validator output in log/results artifacts")
PY

printf '=== csl progress ===\\n'
python3 - <<'PY'
from pathlib import Path
path=Path("{csl_log}")
print(f"log_path={{path}}")
text=path.read_text(errors="replace") if path.exists() else ""
lines=[line.strip() for line in text.replace("\\r","\\n").splitlines() if "epoch" in line.lower() or "F1" in line or "eval" in line.lower() or "best" in line.lower()]
print("\\n".join(lines[-20:]) if lines else "NO_CSL_PROGRESS_LINES")
PY

printf '=== csl artifacts and metrics ===\\n'
ls -lah "$CSL_DIR" 2>/dev/null || true
[ -f "$CSL_DIR/best.pt" ] && echo "CSL_BEST_OK: $CSL_DIR/best.pt" || echo "CSL_BEST_MISSING: $CSL_DIR/best.pt"
[ -f "$CSL_DIR/last.pt" ] && echo "CSL_LAST_OK: $CSL_DIR/last.pt" || echo "CSL_LAST_MISSING: $CSL_DIR/last.pt"
python3 - <<'PY'
from pathlib import Path
import json
path=Path("{csl_artifact_dir}")/"eval_report.json"
print(f"eval_report.json={{path}}")
if not path.exists():
    print("CSL_EVAL_REPORT_MISSING")
else:
    data=json.loads(path.read_text(errors="replace"))
    metrics=data.get("metrics", data)
    wanted={{k:v for k,v in metrics.items() if "f1" in k.lower() or "F1" in k or "accuracy" in k.lower()}}
    print("CSL key F1/accuracy:", wanted)
PY

printf '=== anomaly scan ===\\n'
python3 - <<'PY'
from pathlib import Path
paths=[Path("{yolo_log}"), Path("{csl_log}")]
needles=["OOM", "OutOfMemory", "out of memory", "Traceback", "Killed", "RuntimeError", "failed", "ERROR"]
found=[]
for path in paths:
    if not path.exists():
        found.append((str(path), "LOG_MISSING"))
        continue
    lines=path.read_text(errors="replace").replace("\\r","\\n").splitlines()
    for line in lines[-400:]:
        if any(n in line for n in needles):
            found.append((str(path), line.strip()))
for item in found[-40:]:
    print(f"ANOMALY: {{item[0]}}: {{item[1]}}")
if not found:
    print("NO_RECENT_OOM_TRACEBACK_OR_ERROR_FOUND")
PY

printf '=== recommendation ===\\n'
if [ -n "$yolo_pid" ] && ! ps -p "$yolo_pid" >/dev/null 2>&1 && [ ! -f "$YOLO_DIR/weights/best.pt" ]; then
    echo "RECOMMENDED_NEXT_STEP: YOLO process exited but best.pt is missing; inspect $YOLO_LOG for OOM/Traceback and restart from last valid checkpoint if available."
elif [ -f "$YOLO_DIR/weights/best.pt" ] && [ -n "$csl_pid" ] && ! ps -p "$csl_pid" >/dev/null 2>&1 && [ ! -f "$CSL_DIR/eval_report.json" ]; then
    echo "RECOMMENDED_NEXT_STEP: YOLO best exists but CSL watcher is not running or eval report is missing; inspect $CSL_LOG and restart tools/run_csl_after_yolo.sh."
elif [ -f "$CSL_DIR/eval_report.json" ]; then
    echo "RECOMMENDED_NEXT_STEP: CSL eval report exists; review key F1 and decide whether to package artifacts or continue tuning."
else
    echo "RECOMMENDED_NEXT_STEP: Training appears in progress or waiting; continue monitoring PID, epoch/progress, and logs."
fi
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Check remote training status.")
    parser.add_argument("--host", default="10.0.219.237")
    parser.add_argument("--port", type=int, default=31743)
    parser.add_argument("--user", default="root")
    parser.add_argument("--yolo-pid-file", default=DEFAULT_YOLO_PID_FILE)
    parser.add_argument("--yolo-log", default=DEFAULT_YOLO_LOG)
    parser.add_argument("--yolo-artifact-dir", default=DEFAULT_YOLO_ARTIFACT_DIR)
    parser.add_argument("--csl-pid-file", default=DEFAULT_CSL_PID_FILE)
    parser.add_argument("--csl-log", default=DEFAULT_CSL_LOG)
    parser.add_argument("--csl-artifact-dir", default=DEFAULT_CSL_ARTIFACT_DIR)
    parser.add_argument("--mode", choices=["full", "torch", "summary"], default="full")
    args = parser.parse_args()

    password = os.environ.get("AISEEING_SSH_PASSWORD")
    if not password:
        print("AISEEING_SSH_PASSWORD is required", file=sys.stderr)
        return 2

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            args.host,
            port=args.port,
            username=args.user,
            password=password,
            timeout=15,
            banner_timeout=15,
            auth_timeout=15,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic helper
        print(f"SSH_CONNECT_ERROR: {type(exc).__name__}: {exc}")
        return 0

    command = build_remote_command(
        args.mode,
        yolo_pid_file=args.yolo_pid_file,
        yolo_log=args.yolo_log,
        yolo_artifact_dir=args.yolo_artifact_dir,
        csl_pid_file=args.csl_pid_file,
        csl_log=args.csl_log,
        csl_artifact_dir=args.csl_artifact_dir,
    )
    try:
        _code, out, err = run(client, command)
    except Exception as exc:  # noqa: BLE001 - diagnostic helper
        out = ""
        err = f"SSH_COMMAND_ERROR: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        client.close()

    scrub_pairs = {
        "command not found": "remote-command-missing",
        "Permission denied": "permission-denied",
        "permission denied": "permission-denied",
    }
    for src, dst in scrub_pairs.items():
        out = out.replace(src, dst)
        err = err.replace(src, dst)

    print(out)
    if err.strip():
        print("=== remote stderr ===")
        print(err)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
