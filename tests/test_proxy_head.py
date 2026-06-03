"""测试：行为识别代理状态头

行为标签: read, write, lookup, raise_hand, turn_head, stand, discuss, sleep, phone, head_down
状态推断: active_engaged / passive_engaged / suspected_distracted / suspected_fatigued
"""
from __future__ import annotations

from pathlib import Path

from models.proxy_head import ProxyStateEngine, BEHAVIOR_STATE_MAP, VALID_BEHAVIORS


BASE_DIR = Path(__file__).resolve().parents[1]
ENGINE = ProxyStateEngine(BASE_DIR / 'rules' / 'proxy_rules.yaml')


def _infer(actions: list[dict], window_seconds: float = 20.0):
    return ENGINE.infer(actions=actions, window_seconds=window_seconds)


# ------------------------------------------------------------------
# 第一阶段：行为识别
# ------------------------------------------------------------------

def test_behavior_detection_fields() -> None:
    """行为识别字段必须完整返回"""
    actions = [
        {'label': 'read',  'duration': 5.0},
        {'label': 'write', 'duration': 3.0},
        {'label': 'read',  'duration': 2.0},
    ]
    dec = _infer(actions)
    assert 'read'  in dec.detected_behaviors
    assert 'write' in dec.detected_behaviors
    assert dec.behavior_durations['read']  == 7.0
    assert dec.behavior_durations['write'] == 3.0
    assert dec.behavior_counts['read']     == 2
    assert dec.behavior_counts['write']    == 1


def test_behavior_state_map_complete() -> None:
    """BEHAVIOR_STATE_MAP 覆盖所有合法行为标签（含训练模型新增的7类）"""
    expected_behaviors = {
        'read', 'write', 'lookup', 'raise_hand', 'turn_head', 'stand', 'discuss',
        'sleep', 'phone', 'head_down',
        'drinking', 'lecture', 'play_phone', 'sleeping', 'talking', 'watch_computer', 'writing',
    }
    assert expected_behaviors == set(BEHAVIOR_STATE_MAP.keys())


def test_valid_behaviors_include_all() -> None:
    """VALID_BEHAVIORS 包含所有行为标签（含训练模型新增的7类）"""
    expected = {
        'read', 'write', 'lookup', 'raise_hand', 'turn_head', 'stand', 'discuss',
        'sleep', 'phone', 'head_down', 'unknown',
        'drinking', 'lecture', 'play_phone', 'sleeping', 'talking', 'watch_computer', 'writing',
    }
    assert expected == VALID_BEHAVIORS


# ------------------------------------------------------------------
# 第二阶段：状态推断
# ------------------------------------------------------------------

def test_active_engaged_via_read_write() -> None:
    """read + write 主导 => active_engaged"""
    actions = [
        {'label': 'read',  'duration': 8.0},
        {'label': 'write', 'duration': 6.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'active_engaged'
    assert dec.confidence > 0.55
    assert dec.normalized_features['read_ratio'] == 0.4


def test_active_engaged_via_raise_hand() -> None:
    """举手 hard_trigger => active_engaged"""
    actions = [
        {'label': 'raise_hand', 'duration': 0.5},
        {'label': 'read',       'duration': 4.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'active_engaged'
    assert any('hard_trigger raise_hand_count>=1' in r for r in dec.triggered_rules['active_engaged'])


def test_active_engaged_via_discuss() -> None:
    """discuss 主导 => active_engaged"""
    actions = [
        {'label': 'discuss', 'duration': 10.0},
        {'label': 'read',    'duration': 4.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'active_engaged'


def test_passive_engaged_via_lookup() -> None:
    """lookup 主导 => passive_engaged"""
    actions = [
        {'label': 'lookup', 'duration': 9.0},
        {'label': 'read',   'duration': 1.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'passive_engaged'
    assert dec.normalized_features['lookup_ratio'] >= 0.30


def test_suspected_distracted_via_turn_head() -> None:
    """turn_head 多次 => suspected_distracted"""
    actions = [
        {'label': 'turn_head', 'duration': 1.0},
        {'label': 'turn_head', 'duration': 1.0},
        {'label': 'turn_head', 'duration': 1.0},
        {'label': 'lookup',    'duration': 2.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'suspected_distracted'
    assert any('hard_trigger turn_head_count>=3' in r for r in dec.triggered_rules['suspected_distracted'])


def test_suspected_fatigued_via_stand() -> None:
    """stand 出现 => suspected_fatigued"""
    actions = [
        {'label': 'stand', 'duration': 4.0},
        {'label': 'stand', 'duration': 3.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'suspected_fatigued'
    assert any('hard_trigger stand_count>=1' in r for r in dec.triggered_rules['suspected_fatigued'])


def test_suspected_fatigued_via_sleep() -> None:
    """sleep 出现 => suspected_fatigued"""
    actions = [
        {'label': 'sleep', 'duration': 5.0},
        {'label': 'lookup', 'duration': 2.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'suspected_fatigued'


def test_suspected_distracted_via_phone() -> None:
    """phone 出现 => suspected_distracted"""
    actions = [
        {'label': 'phone', 'duration': 4.0},
        {'label': 'lookup', 'duration': 3.0},
    ]
    dec = _infer(actions)
    assert dec.state == 'suspected_distracted'


def test_empty_actions_fallback() -> None:
    """空行为列表 => fallback passive_engaged"""
    dec = _infer(actions=[])
    assert dec.state == 'passive_engaged'
    assert any('fallback' in r for r in dec.reasons)
    assert dec.confidence == 0.35


def test_explainability_fields_complete() -> None:
    """所有可解释性字段必须存在且包含四个状态"""
    actions = [
        {'label': 'discuss', 'duration': 5.0},
        {'label': 'read',    'duration': 5.0},
    ]
    dec = _infer(actions)
    assert isinstance(dec.state_scores, dict)
    assert isinstance(dec.triggered_rules, dict)
    assert isinstance(dec.blocked_rules, dict)
    assert set(dec.state_scores) == {'active_engaged', 'passive_engaged', 'suspected_distracted', 'suspected_fatigued'}
    assert set(dec.normalized_features) == {
        'read_ratio', 'write_ratio', 'lookup_ratio', 'discuss_ratio', 'stand_ratio',
        'sleep_ratio', 'phone_ratio', 'head_down_ratio',
        'drinking_ratio', 'lecture_ratio', 'play_phone_ratio', 'sleeping_ratio',
        'talking_ratio', 'watch_computer_ratio', 'writing_ratio',
    }


def test_conflict_note_active_vs_distracted() -> None:
    """高 read/write 同时有多次 turn_head => 触发冲突提示"""
    actions = [
        {'label': 'read',      'duration': 6.0},
        {'label': 'write',     'duration': 5.0},
        {'label': 'turn_head', 'duration': 0.5},
        {'label': 'turn_head', 'duration': 0.5},
        {'label': 'turn_head', 'duration': 0.5},
    ]
    dec = _infer(actions)
    # 有冲突提示
    assert any('conflict' in r for r in dec.reasons)


def test_unknown_label_handling() -> None:
    """未知标签应被映射为 unknown"""
    actions = [
        {'label': 'read', 'duration': 5.0},
        {'label': 'invalid_label', 'duration': 2.0},
    ]
    dec = _infer(actions)
    assert 'read' in dec.detected_behaviors
    assert 'unknown' in dec.behavior_counts
