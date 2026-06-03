"""测试：可解释报告生成器"""
from __future__ import annotations

from pathlib import Path

from models.proxy_head import ProxyStateEngine
from pipeline.report_generator import ReportGenerator

BASE_DIR = Path(__file__).resolve().parents[1]
ENGINE = ProxyStateEngine(BASE_DIR / 'rules' / 'proxy_rules.yaml')
GEN = ReportGenerator()


def _infer(actions: list[dict], window_seconds: float = 20.0):
    return ENGINE.infer(actions=actions, window_seconds=window_seconds)


def test_report_structure() -> None:
    actions = [
        {'label': 'read', 'duration': 8.0},
        {'label': 'write', 'duration': 6.0},
    ]
    dec = _infer(actions)
    report = GEN.generate(dec, student_id=5, time_window='00:01:00-00:01:20', window_seconds=20.0)

    assert report['student_id'] == 5
    assert report['time_window'] == '00:01:00-00:01:20'
    assert report['state'] == 'active_engaged'
    assert 'state_cn' in report
    assert report['state_cn'] == '高参与'
    assert 'confidence' in report
    assert 'behavior_summary' in report
    assert 'evidence' in report
    assert 'risk_hints' in report
    assert isinstance(report['risk_hints'], list)
    assert 'window_seconds' in report  # 新增：验证时间窗字段


def test_behavior_cn_mapping() -> None:
    actions = [
        {'label': 'raise_hand', 'duration': 0.5},
        {'label': 'read', 'duration': 4.0},
    ]
    dec = _infer(actions)
    report = GEN.generate(dec, student_id=1, time_window='00:00:00-00:00:20', window_seconds=20.0)

    behaviors = report['behavior_summary']['detected_behaviors']
    labels = {b['label'] for b in behaviors}
    assert 'raise_hand' in labels
    assert 'read' in labels

    for b in behaviors:
        assert 'label_cn' in b
        assert b['label_cn'] in {'阅读', '举手', '书写', '抬头看', '扭头', '站立', '讨论'}


def test_risk_hints_active_engaged() -> None:
    actions = [
        {'label': 'read', 'duration': 8.0},
        {'label': 'write', 'duration': 6.0},
    ]
    dec = _infer(actions)
    report = GEN.generate(dec, student_id=1, time_window='00:00:00-00:00:20', window_seconds=20.0)

    hints = report['risk_hints']
    assert any('参与度高' in h or '良好' in h for h in hints)


def test_risk_hints_suspected_distracted() -> None:
    actions = [
        {'label': 'turn_head', 'duration': 1.0},
        {'label': 'turn_head', 'duration': 1.0},
        {'label': 'turn_head', 'duration': 1.0},
    ]
    dec = _infer(actions)
    report = GEN.generate(dec, student_id=1, time_window='00:00:00-00:00:20', window_seconds=20.0)

    hints = report['risk_hints']
    assert any('分散' in h or '分心' in h for h in hints)


def test_timeline_summary() -> None:
    reports = []
    for state, conf in [('active_engaged', 0.88), ('suspected_distracted', 0.74), ('suspected_distracted', 0.76)]:
        reports.append({
            'student_id': 12,
            'state': state,
            'confidence': conf,
            'window_seconds': 20.0,
        })

    summary = GEN.generate_timeline_summary(reports)
    assert summary['student_id'] == 12
    assert summary['total_windows'] == 3
    assert 'suspected_distracted' in summary['state_distribution']
    assert summary['average_confidence'] > 0.5
    assert isinstance(summary['risk_hints'], list)


def test_timeline_summary_empty() -> None:
    summary = GEN.generate_timeline_summary([])
    assert summary['total_windows'] == 0
    assert summary['risk_hints'] == ['无数据。']
