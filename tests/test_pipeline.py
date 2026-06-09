"""测试：端到端流水线

覆盖 mock / timeline 模式，以及多学生隔离。
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.image_to_report import run_mock, run_timeline
from pipeline.report_generator import ReportGenerator
from models.proxy_head import ProxyStateEngine

BASE_DIR = Path(__file__).resolve().parents[1]


def _make_args(**kwargs) -> object:
    """简易 Namespace 工厂"""
    class NS:
        pass
    ns = NS()
    for k, v in kwargs.items():
        setattr(ns, k, v)
    return ns


# ------------------------------------------------------------------
# mock 模式
# ------------------------------------------------------------------

def test_mock_single_report(tmp_path: Path) -> None:
    actions_json = tmp_path / 'mock.json'
    actions_json.write_text(json.dumps({
        'student_id': 1,
        'window_seconds': 20,
        'actions': [
            {'label': 'read', 'duration': 8.0},
            {'label': 'write', 'duration': 6.0},
        ],
    }), encoding='utf-8')

    out = tmp_path / 'report.json'
    args = _make_args(
        actions_json=str(actions_json),
        rules=BASE_DIR / 'rules' / 'proxy_rules.yaml',
        window_seconds=20.0,
        output=str(out),
    )
    result = run_mock(args)

    assert result['mode'] == 'mock'
    assert result['total_reports'] == 1
    assert result['reports'][0]['state'] == 'active_engaged'
    assert out.exists()


def test_mock_batch_with_summary(tmp_path: Path) -> None:
    actions_json = tmp_path / 'mock.json'
    actions_json.write_text(json.dumps({
        'records': [
            {
                'student_id': 1,
                'window_seconds': 20,
                'actions': [
                    {'label': 'read', 'duration': 8.0},
                ],
            },
            {
                'student_id': 1,
                'window_seconds': 20,
                'actions': [
                    {'label': 'turn_head', 'duration': 1.0},
                    {'label': 'turn_head', 'duration': 1.0},
                    {'label': 'turn_head', 'duration': 1.0},
                ],
            },
        ]
    }), encoding='utf-8')

    out = tmp_path / 'report.json'
    args = _make_args(
        actions_json=str(actions_json),
        rules=BASE_DIR / 'rules' / 'proxy_rules.yaml',
        window_seconds=20.0,
        output=str(out),
    )
    result = run_mock(args)

    assert result['total_reports'] == 2
    assert 'timeline_summary' in result
    assert result['timeline_summary']['total_windows'] == 2


# ------------------------------------------------------------------
# timeline 模式
# ------------------------------------------------------------------

def test_timeline_multi_window(tmp_path: Path) -> None:
    actions_json = tmp_path / 'timeline.json'
    actions_json.write_text(json.dumps({
        'records': [
            {
                'student_id': 1,
                'actions': [
                    {'label': 'read', 'duration': 8.0, 'timestamp': 2.0},
                    {'label': 'write', 'duration': 6.0, 'timestamp': 10.0},
                ],
            },
            {
                'student_id': 1,
                'actions': [
                    {'label': 'turn_head', 'duration': 1.2, 'timestamp': 22.0},
                    {'label': 'turn_head', 'duration': 1.1, 'timestamp': 24.0},
                    {'label': 'turn_head', 'duration': 1.0, 'timestamp': 26.0},
                ],
            },
        ]
    }), encoding='utf-8')

    out = tmp_path / 'report.json'
    args = _make_args(
        actions_json=str(actions_json),
        rules=BASE_DIR / 'rules' / 'proxy_rules.yaml',
        window_seconds=20.0,
        output=str(out),
    )
    result = run_timeline(args)

    assert result['mode'] == 'timeline'
    assert result['total_reports'] >= 1
    states = [r['state'] for r in result['reports']]
    assert 'active_engaged' in states or 'suspected_distracted' in states


def test_timeline_flat_actions(tmp_path: Path) -> None:
    """支持扁平 actions 列表（无 student_id 嵌套）"""
    actions_json = tmp_path / 'flat.json'
    actions_json.write_text(json.dumps({
        'actions': [
            {'label': 'stand', 'duration': 4.0, 'timestamp': 2.0},
            {'label': 'stand', 'duration': 3.0, 'timestamp': 8.0},
        ],
    }), encoding='utf-8')

    out = tmp_path / 'report.json'
    args = _make_args(
        actions_json=str(actions_json),
        rules=BASE_DIR / 'rules' / 'proxy_rules.yaml',
        window_seconds=20.0,
        output=str(out),
    )
    result = run_timeline(args)

    assert result['total_reports'] >= 1
    assert result['reports'][0]['state'] == 'suspected_fatigued'


# ------------------------------------------------------------------
# 多学生隔离
# ------------------------------------------------------------------

def test_multi_student_isolation(tmp_path: Path) -> None:
    actions_json = tmp_path / 'multi.json'
    actions_json.write_text(json.dumps({
        'records': [
            {
                'student_id': 1,
                'actions': [
                    {'label': 'read', 'duration': 8.0, 'timestamp': 2.0},
                ],
            },
            {
                'student_id': 2,
                'actions': [
                    {'label': 'turn_head', 'duration': 1.0, 'timestamp': 2.0},
                    {'label': 'turn_head', 'duration': 1.0, 'timestamp': 4.0},
                    {'label': 'turn_head', 'duration': 1.0, 'timestamp': 6.0},
                ],
            },
        ]
    }), encoding='utf-8')

    out = tmp_path / 'report.json'
    args = _make_args(
        actions_json=str(actions_json),
        rules=BASE_DIR / 'rules' / 'proxy_rules.yaml',
        window_seconds=20.0,
        output=str(out),
    )
    result = run_timeline(args)

    # 应该有两个学生的报告
    student_ids = {r['student_id'] for r in result['reports']}
    assert 1 in student_ids
    assert 2 in student_ids

    # 各自状态应独立
    states_by_id: dict[int, set[str]] = {}
    for r in result['reports']:
        states_by_id.setdefault(r['student_id'], set()).add(r['state'])

    assert any('active_engaged' in s for s in states_by_id.get(1, set()))
    assert any('suspected_distracted' in s for s in states_by_id.get(2, set()))


# ------------------------------------------------------------------
# 报告生成器与引擎集成
# ------------------------------------------------------------------

def test_report_generator_integration() -> None:
    engine = ProxyStateEngine(BASE_DIR / 'rules' / 'proxy_rules.yaml')
    gen = ReportGenerator()

    actions = [
        {'label': 'read', 'duration': 8.0},
        {'label': 'write', 'duration': 6.0},
    ]
    dec = engine.infer(actions, window_seconds=20.0)
    report = gen.generate(dec, student_id=1, time_window='00:00:00-00:00:20', window_seconds=20.0)

    assert report['state'] == 'active_engaged'
    assert report['state_cn'] == '高参与'
    assert '行为' in report['evidence'] or '关键证据' in report['evidence']
    assert any('参与度高' in h for h in report['risk_hints'])
