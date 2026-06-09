"""测试：弱监督 target 生成

覆盖场景：
  - writing / play_phone / sleeping / 未知 label 的微行为映射
  - build_micro_targets 序列处理
  - build_semantic_targets 聚合
  - build_state_target 状态推断
  - build_trend_target 趋势判断
"""
from __future__ import annotations

from models.model_outputs import MICRO_ACTIONS, SEMANTIC_BEHAVIORS, CLASSROOM_STATES
from models.weak_micro_labels import (
    label_to_micro_target,
    build_micro_targets,
    build_semantic_targets,
    build_state_target,
    build_trend_target,
)


# ======================================================================
# label_to_micro_target
# ======================================================================

def test_writing_label() -> None:
    """'writing' 应映射到 pen_in_hand, eyes_on_desk, hand_on_desk, book_open"""
    vec = label_to_micro_target('writing')
    assert len(vec) == len(MICRO_ACTIONS)
    idx = {name: i for i, name in enumerate(MICRO_ACTIONS)}
    assert vec[idx['pen_in_hand']] == 1.0
    assert vec[idx['eyes_on_desk']] == 1.0
    assert vec[idx['hand_on_desk']] == 1.0
    assert vec[idx['book_open']] == 1.0
    # 不应出现抬头和目视黑板
    assert vec[idx['head_up']] == 0.0
    assert vec[idx['eyes_on_board']] == 0.0


def test_play_phone_label() -> None:
    """'play_phone' 应映射到 hand_on_desk, eyes_on_desk"""
    vec = label_to_micro_target('play_phone')
    idx = {name: i for i, name in enumerate(MICRO_ACTIONS)}
    assert vec[idx['hand_on_desk']] == 1.0
    assert vec[idx['eyes_on_desk']] == 1.0
    assert vec[idx['head_up']] == 0.0
    assert vec[idx['hand_raise']] == 0.0


def test_sleeping_label() -> None:
    """'sleeping' 应映射到 eyes_on_desk, body_lean_back"""
    vec = label_to_micro_target('sleeping')
    idx = {name: i for i, name in enumerate(MICRO_ACTIONS)}
    assert vec[idx['eyes_on_desk']] == 1.0
    assert vec[idx['body_lean_back']] == 1.0
    assert vec[idx['head_up']] == 0.0
    assert vec[idx['standing_up']] == 0.0


def test_unknown_label_returns_zeros() -> None:
    """未知标签应返回全零向量"""
    vec = label_to_micro_target('nonexistent_action')
    assert len(vec) == len(MICRO_ACTIONS)
    assert all(v == 0.0 for v in vec)


# ======================================================================
# build_micro_targets
# ======================================================================

def test_build_micro_targets_sequence() -> None:
    """build_micro_targets 为每个 action 生成对应 target"""
    actions = [
        {'label': 'write', 'duration': 5.0},
        {'label': 'sleep', 'duration': 3.0},
        {'label': 'read', 'duration': 2.0},
    ]
    targets = build_micro_targets(actions, window_seconds=10.0)
    assert len(targets) == 3
    # 第一个应是 write 的映射
    assert targets[0] == label_to_micro_target('write')
    # 第二个应是 sleep 的映射
    assert targets[1] == label_to_micro_target('sleep')
    # 第三个应是 read 的映射
    assert targets[2] == label_to_micro_target('read')


def test_build_micro_targets_empty() -> None:
    """空行为列表返回空 targets"""
    targets = build_micro_targets([], window_seconds=10.0)
    assert targets == []


# ======================================================================
# build_semantic_targets
# ======================================================================

def test_build_semantic_targets_basic() -> None:
    """build_semantic_targets 返回正确长度的得分向量"""
    micro = [label_to_micro_target('write'), label_to_micro_target('read')]
    sem = build_semantic_targets(micro)
    assert len(sem) == len(SEMANTIC_BEHAVIORS)
    assert all(0.0 <= v <= 1.0 for v in sem)


def test_build_semantic_targets_aggregation() -> None:
    """讨论行为应使 engaged_discussion 得分高于其他"""
    micro = [label_to_micro_target('discuss')]
    sem = build_semantic_targets(micro)
    idx = {name: i for i, name in enumerate(SEMANTIC_BEHAVIORS)}
    # discuss 映射到 mouth_open, eye_contact, head_up
    # engaged_discussion = mean(mouth_open, eye_contact, nodding) = (1+1+0)/3
    # attentive = mean(head_up, eyes_on_board, body_lean_forward, eye_contact, nodding) = (1+0+0+1+0)/5
    assert sem[idx['engaged_discussion']] > 0.0


def test_build_semantic_targets_empty() -> None:
    """空微行为列表返回全零"""
    sem = build_semantic_targets([])
    assert len(sem) == len(SEMANTIC_BEHAVIORS)
    assert all(v == 0.0 for v in sem)


# ======================================================================
# build_state_target
# ======================================================================

def test_build_state_target_active() -> None:
    """read + write 主导应返回 active_engaged (index 0)"""
    actions = [
        {'label': 'read', 'duration': 5.0},
        {'label': 'write', 'duration': 5.0},
        {'label': 'read', 'duration': 3.0},
    ]
    state_idx = build_state_target(actions)
    assert state_idx == list(CLASSROOM_STATES).index('active_engaged')


def test_build_state_target_distracted() -> None:
    """play_phone 主导应返回 suspected_distracted (index 2)"""
    actions = [
        {'label': 'play_phone', 'duration': 8.0},
        {'label': 'play_phone', 'duration': 5.0},
    ]
    state_idx = build_state_target(actions)
    assert state_idx == list(CLASSROOM_STATES).index('suspected_distracted')


def test_build_state_target_empty() -> None:
    """空行为列表返回默认状态 index 0"""
    assert build_state_target([]) == 0


def test_build_state_target_unknown_label() -> None:
    """全部未知标签返回默认状态 index 0"""
    actions = [{'label': 'nonexistent', 'duration': 1.0}]
    assert build_state_target(actions) == 0


# ======================================================================
# build_trend_target
# ======================================================================

def test_build_trend_improving() -> None:
    """前半段状态差（高 index）、后半段状态好（低 index）→ improving"""
    # 前半段: fatigued(3), distracted(2) → 均值 2.5
    # 后半段: active(0), active(0) → 均值 0.0
    # diff = 2.5 > 0.3 → improving
    seq = [3, 2, 0, 0]
    assert build_trend_target(seq) == 0  # improving


def test_build_trend_declining() -> None:
    """前半段状态好（低 index）、后半段状态差（高 index）→ declining"""
    # 前半段: active(0), active(0) → 均值 0.0
    # 后半段: distracted(2), fatigued(3) → 均值 2.5
    # diff = -2.5 < -0.3 → declining
    seq = [0, 0, 2, 3]
    assert build_trend_target(seq) == 2  # declining


def test_build_trend_stable() -> None:
    """前后半段状态相近 → stable"""
    seq = [0, 1, 0, 1]
    assert build_trend_target(seq) == 1  # stable


def test_build_trend_short_sequence() -> None:
    """序列长度不足 2 → stable"""
    assert build_trend_target([0]) == 1
    assert build_trend_target([]) == 1
