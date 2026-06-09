from tools.check_remote_training_status import build_remote_command


def test_full_remote_command_checks_required_pid_logs_and_artifacts() -> None:
    command = build_remote_command("full")

    assert "/data/runs/logs/scb_behavior_yolov8m_e120.pid" in command
    assert "/data/runs/logs/scb_behavior_yolov8m_e120.log" in command
    assert "/data/runs/detect/scb_behavior_yolov8m_e120" in command
    assert "/data/runs/logs/csl_after_yolo.pid" in command
    assert "/data/runs/logs/csl_after_yolo.log" in command
    assert "/data/csl_pmnet_runs/scb_real_z100_e100_es" in command


def test_full_remote_command_reports_metrics_and_anomalies() -> None:
    command = build_remote_command("full")

    assert "results.csv" in command
    assert "eval_report.json" in command
    assert "best.pt" in command
    assert "last.pt" in command
    assert "per-class" in command
    assert "mAP" in command
    assert "F1" in command
    assert "OOM" in command
    assert "Traceback" in command
    assert "RECOMMENDED_NEXT_STEP" in command
