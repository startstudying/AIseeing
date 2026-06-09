"""测试：语义原型初始化

覆盖场景：
  - prototype_target_matrix 形状正确
  - state_prior_matrix 形状正确
  - 每个原型的 micro_weights / semantic_weights 长度正确
  - 核心微行为至少在一个原型中出现
  - 所有权重非负
"""
from __future__ import annotations

from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
)
from models.classroom_prototypes import (
    DEFAULT_PROTOTYPES,
    BehaviorPrototype,
    prototype_semantic_matrix,
    prototype_target_matrix,
    state_prior_matrix,
)


# ======================================================================
# 形状验证
# ======================================================================

def test_prototype_target_matrix_shape() -> None:
    """原型目标矩阵应为 (num_prototypes, num_micro_actions)"""
    mat = prototype_target_matrix()
    assert len(mat) == len(DEFAULT_PROTOTYPES)
    for row in mat:
        assert len(row) == len(MICRO_ACTIONS)


def test_state_prior_matrix_shape() -> None:
    """课堂状态先验矩阵应为 (num_states, num_micro_actions)"""
    mat = state_prior_matrix()
    assert len(mat) == len(CLASSROOM_STATES)
    for row in mat:
        assert len(row) == len(MICRO_ACTIONS)


# ======================================================================
# 原型字段长度
# ======================================================================

def test_prototype_micro_weights_length() -> None:
    """每个原型的 micro_weights 长度应等于 len(MICRO_ACTIONS)"""
    for proto in DEFAULT_PROTOTYPES:
        assert len(proto.micro_weights) == len(MICRO_ACTIONS), \
            f'{proto.name}: micro_weights 长度 {len(proto.micro_weights)} != {len(MICRO_ACTIONS)}'


def test_prototype_semantic_weights_length() -> None:
    """每个原型的 semantic_weights 长度应等于 len(SEMANTIC_BEHAVIORS)"""
    for proto in DEFAULT_PROTOTYPES:
        assert len(proto.semantic_weights) == len(SEMANTIC_BEHAVIORS), \
            f'{proto.name}: semantic_weights 长度 {len(proto.semantic_weights)} != {len(SEMANTIC_BEHAVIORS)}'


# ======================================================================
# 核心微行为覆盖
# ======================================================================

def test_core_micro_behaviors_present() -> None:
    """每个核心微行为至少在一个原型中有显著权重 (>= 0.5)"""
    num_micro = len(MICRO_ACTIONS)
    mat = prototype_target_matrix()

    for micro_idx in range(num_micro):
        max_weight = max(mat[proto_idx][micro_idx] for proto_idx in range(len(DEFAULT_PROTOTYPES)))
        assert max_weight >= 0.5, \
            f'微行为 {MICRO_ACTIONS[micro_idx]} 在所有原型中最大权重为 {max_weight}，期望 >= 0.5'


# ======================================================================
# 权重范围验证
# ======================================================================

def test_prototype_weights_non_negative() -> None:
    """所有原型的 micro_weights 和 semantic_weights 应非负"""
    for proto in DEFAULT_PROTOTYPES:
        for i, w in enumerate(proto.micro_weights):
            assert w >= 0.0, f'{proto.name} micro_weights[{i}] = {w} < 0'
        for i, w in enumerate(proto.semantic_weights):
            assert w >= 0.0, f'{proto.name} semantic_weights[{i}] = {w} < 0'


def test_state_prior_weights_non_negative() -> None:
    """状态先验矩阵所有权重应非负"""
    mat = state_prior_matrix()
    for state_idx, row in enumerate(mat):
        for micro_idx, w in enumerate(row):
            assert w >= 0.0, \
                f'state_prior[{CLASSROOM_STATES[state_idx]}][{MICRO_ACTIONS[micro_idx]}] = {w} < 0'


def test_prototype_weights_within_unit_range() -> None:
    """所有原型权重应 <= 1.0"""
    for proto in DEFAULT_PROTOTYPES:
        for i, w in enumerate(proto.micro_weights):
            assert w <= 1.0, f'{proto.name} micro_weights[{i}] = {w} > 1.0'
        for i, w in enumerate(proto.semantic_weights):
            assert w <= 1.0, f'{proto.name} semantic_weights[{i}] = {w} > 1.0'


def test_state_prior_weights_within_unit_range() -> None:
    """状态先验矩阵所有权重应 <= 1.0"""
    mat = state_prior_matrix()
    for state_idx, row in enumerate(mat):
        for micro_idx, w in enumerate(row):
            assert w <= 1.0, \
                f'state_prior[{CLASSROOM_STATES[state_idx]}][{MICRO_ACTIONS[micro_idx]}] = {w} > 1.0'


# ======================================================================
# 数据结构
# ======================================================================

def test_behavior_prototype_frozen() -> None:
    """BehaviorPrototype 应为 frozen dataclass"""
    proto = DEFAULT_PROTOTYPES[0]
    try:
        proto.name = 'changed'  # type: ignore[misc]
        assert False, 'BehaviorPrototype 应为 frozen，不允许赋值'
    except AttributeError:
        pass


def test_default_prototypes_not_empty() -> None:
    """DEFAULT_PROTOTYPES 不应为空"""
    assert len(DEFAULT_PROTOTYPES) > 0


# ======================================================================
# prototype_semantic_matrix
# ======================================================================

def test_prototype_semantic_matrix_shape() -> None:
    """原型语义矩阵形状应为 (num_prototypes, num_semantic_behaviors)"""
    matrix = prototype_semantic_matrix()
    assert len(matrix) == len(DEFAULT_PROTOTYPES)
    assert all(len(row) == len(SEMANTIC_BEHAVIORS) for row in matrix)


def test_prototype_semantic_matrix_uses_existing_weights() -> None:
    """原型语义矩阵应直接使用 BehaviorPrototype.semantic_weights"""
    matrix = prototype_semantic_matrix()
    assert matrix[0] == list(DEFAULT_PROTOTYPES[0].semantic_weights)
