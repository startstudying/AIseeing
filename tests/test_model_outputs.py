"""测试：CSL-PMNet 常量与输出结构

验证常量长度稳定、标签完整、输出结构可实例化。
"""
from __future__ import annotations

import torch

from models.model_outputs import (
    ACTION_LABELS,
    CLASSROOM_STATES,
    CSLPMNetBatchOutput,
    CSLPMNetPrediction,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)


# ------------------------------------------------------------------
# 常量长度稳定性
# ------------------------------------------------------------------

def test_action_labels_length() -> None:
    """ACTION_LABELS 长度稳定（17 类行为标签）"""
    assert len(ACTION_LABELS) == 17


def test_micro_actions_length() -> None:
    """MICRO_ACTIONS 长度稳定（14 种微行为）"""
    assert len(MICRO_ACTIONS) == 14


def test_semantic_behaviors_length() -> None:
    """SEMANTIC_BEHAVIORS 长度稳定（5 种语义行为）"""
    assert len(SEMANTIC_BEHAVIORS) == 5


def test_classroom_states_length() -> None:
    """CLASSROOM_STATES 长度稳定（4 种课堂状态）"""
    assert len(CLASSROOM_STATES) == 4


def test_trends_length() -> None:
    """TRENDS 长度稳定（3 种趋势）"""
    assert len(TRENDS) == 3


# ------------------------------------------------------------------
# 常量标签内容验证
# ------------------------------------------------------------------

def test_action_labels_contain_expected() -> None:
    """ACTION_LABELS 包含 proxy_head.py 中的核心行为标签"""
    expected_subset = {'read', 'write', 'lookup', 'raise_hand', 'turn_head',
                       'stand', 'discuss', 'sleep', 'phone', 'head_down'}
    assert expected_subset.issubset(set(ACTION_LABELS))


def test_classroom_states_match_proxy_head() -> None:
    """CLASSROOM_STATES 与 proxy_head.py 状态定义一致"""
    assert set(CLASSROOM_STATES) == {
        'active_engaged', 'passive_engaged', 'suspected_distracted', 'suspected_fatigued'
    }


def test_constants_are_tuples() -> None:
    """所有常量均为 tuple 类型（不可变）"""
    for constant in (ACTION_LABELS, MICRO_ACTIONS, SEMANTIC_BEHAVIORS,
                     CLASSROOM_STATES, TRENDS):
        assert isinstance(constant, tuple)


def test_no_duplicate_labels() -> None:
    """各常量内部无重复标签"""
    for name, constant in [('ACTION_LABELS', ACTION_LABELS),
                           ('MICRO_ACTIONS', MICRO_ACTIONS),
                           ('SEMANTIC_BEHAVIORS', SEMANTIC_BEHAVIORS),
                           ('CLASSROOM_STATES', CLASSROOM_STATES),
                           ('TRENDS', TRENDS)]:
        assert len(constant) == len(set(constant)), f'{name} contains duplicates'


# ------------------------------------------------------------------
# CSLPMNetBatchOutput 实例化
# ------------------------------------------------------------------

def test_batch_output_instantiation() -> None:
    """CSLPMNetBatchOutput 可正常实例化"""
    batch_size = 4
    embed_dim = 128
    num_prototypes = 10

    output = CSLPMNetBatchOutput(
        micro_logits=torch.randn(batch_size, len(MICRO_ACTIONS)),
        semantic_logits=torch.randn(batch_size, len(SEMANTIC_BEHAVIORS)),
        state_logits=torch.randn(batch_size, len(CLASSROOM_STATES)),
        trend_logits=torch.randn(batch_size, len(TRENDS)),
        prototype_logits=torch.randn(batch_size, num_prototypes),
        sequence_embedding=torch.randn(batch_size, embed_dim),
    )

    assert output.micro_logits.shape == (batch_size, len(MICRO_ACTIONS))
    assert output.semantic_logits.shape == (batch_size, len(SEMANTIC_BEHAVIORS))
    assert output.state_logits.shape == (batch_size, len(CLASSROOM_STATES))
    assert output.trend_logits.shape == (batch_size, len(TRENDS))
    assert output.prototype_logits.shape == (batch_size, num_prototypes)
    assert output.sequence_embedding.shape == (batch_size, embed_dim)


def test_batch_output_frozen() -> None:
    """CSLPMNetBatchOutput 为冻结 dataclass，字段不可重新赋值"""
    output = CSLPMNetBatchOutput(
        micro_logits=torch.zeros(1, len(MICRO_ACTIONS)),
        semantic_logits=torch.zeros(1, len(SEMANTIC_BEHAVIORS)),
        state_logits=torch.zeros(1, len(CLASSROOM_STATES)),
        trend_logits=torch.zeros(1, len(TRENDS)),
        prototype_logits=torch.zeros(1, 5),
        sequence_embedding=torch.zeros(1, 64),
    )
    try:
        output.micro_logits = torch.ones(1, 1)  # type: ignore[misc]
        assert False, 'Should have raised FrozenInstanceError'
    except AttributeError:
        pass


# ------------------------------------------------------------------
# CSLPMNetPrediction 实例化
# ------------------------------------------------------------------

def test_prediction_instantiation() -> None:
    """CSLPMNetPrediction 可正常实例化"""
    pred = CSLPMNetPrediction(
        state='active_engaged',
        state_confidence=0.85,
        micro_behaviors=['head_up', 'pen_in_hand'],
        semantic_behavior='attentive',
        trend='stable',
        evidence={'read_ratio': 0.6, 'write_ratio': 0.3},
        all_logits={'state': [0.1, 0.7, 0.1, 0.1]},
    )

    assert pred.state == 'active_engaged'
    assert pred.state_confidence == 0.85
    assert pred.micro_behaviors == ['head_up', 'pen_in_hand']
    assert pred.semantic_behavior == 'attentive'
    assert pred.trend == 'stable'
    assert pred.evidence['read_ratio'] == 0.6
    assert pred.all_logits['state'][1] == 0.7


def test_prediction_frozen() -> None:
    """CSLPMNetPrediction 为冻结 dataclass，字段不可重新赋值"""
    pred = CSLPMNetPrediction(
        state='passive_engaged',
        state_confidence=0.5,
        micro_behaviors=[],
        semantic_behavior='passive',
        trend='stable',
        evidence={},
        all_logits={},
    )
    try:
        pred.state = 'active_engaged'  # type: ignore[misc]
        assert False, 'Should have raised FrozenInstanceError'
    except AttributeError:
        pass
