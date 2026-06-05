"""CSL-PMNet 多任务损失函数测试

覆盖场景：
  - CSLPMNetLoss 返回 total_loss 和 components 字典
  - 所有损失分量可反向传播（梯度流通验证）
  - 权重参数影响 total_loss 数值
"""
from __future__ import annotations

import torch

import models.csl_losses as csl_losses
from models.csl_losses import CSLPMNetLoss
from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
    CSLPMNetBatchOutput,
)


# ------------------------------------------------------------------
# 辅助：构造模拟输出和目标
# ------------------------------------------------------------------

def _make_dummy_outputs_and_targets(
    B: int = 4,
    num_prototypes: int = 8,
    embed_dim: int = 64,
) -> tuple[CSLPMNetBatchOutput, dict[str, torch.Tensor]]:
    """构造模拟的模型输出和训练目标"""
    outputs = CSLPMNetBatchOutput(
        micro_logits=torch.randn(B, len(MICRO_ACTIONS)),
        semantic_logits=torch.randn(B, len(SEMANTIC_BEHAVIORS)),
        state_logits=torch.randn(B, len(CLASSROOM_STATES)),
        trend_logits=torch.randn(B, len(TRENDS)),
        prototype_logits=torch.randn(B, num_prototypes),
        sequence_embedding=torch.randn(B, embed_dim),
    )

    targets = {
        'state_target': torch.randint(0, len(CLASSROOM_STATES), (B,)),
        'micro_target': torch.randint(0, 2, (B, len(MICRO_ACTIONS))).float(),
        'semantic_target': torch.randint(0, 2, (B, len(SEMANTIC_BEHAVIORS))).float(),
        'trend_target': torch.randint(0, len(TRENDS), (B,)),
    }

    return outputs, targets


# ======================================================================
# 返回格式测试
# ======================================================================

def test_csl_pmnet_loss_returns_total_and_components() -> None:
    """损失函数应返回 (total_loss, components_dict)

    components 包含 6 个键：state_ce, micro_bce, semantic_bce,
    trend_ce, prototype_alignment, total
    """
    outputs, targets = _make_dummy_outputs_and_targets()

    loss_fn = CSLPMNetLoss()
    total_loss, components = loss_fn(outputs, targets)

    # total_loss 是标量张量
    assert isinstance(total_loss, torch.Tensor), \
        f'total_loss 应为 Tensor，实际 {type(total_loss)}'
    assert total_loss.dim() == 0, \
        f'total_loss 应为标量（dim=0），实际 dim={total_loss.dim()}'

    # components 包含所有预期键
    expected_keys = {'state_ce', 'micro_bce', 'semantic_bce',
                     'trend_ce', 'prototype_alignment', 'total'}
    assert set(components.keys()) == expected_keys, \
        f'components 键应为 {expected_keys}，实际 {set(components.keys())}'

    # 每个分量都是标量张量
    for name, val in components.items():
        assert isinstance(val, torch.Tensor), \
            f'components["{name}"] 应为 Tensor，实际 {type(val)}'
        assert val.dim() == 0, \
            f'components["{name}"] 应为标量，实际 dim={val.dim()}'

    # total 应等于 total_loss
    assert torch.equal(components['total'], total_loss), \
        'components["total"] 应与返回的第一个元素相同'

    # 所有损失应为非负
    for name, val in components.items():
        assert val.item() >= 0, \
            f'components["{name}"] 应 >= 0，实际 {val.item()}'


# ======================================================================
# 反向传播测试
# ======================================================================

def test_csl_pmnet_loss_backward() -> None:
    """所有模型输出应能反向传播（requires_grad=True 的情况）"""
    B = 4
    num_prototypes = 8
    embed_dim = 64

    # 让 outputs 的 logits 需要梯度
    outputs = CSLPMNetBatchOutput(
        micro_logits=torch.randn(B, len(MICRO_ACTIONS), requires_grad=True),
        semantic_logits=torch.randn(B, len(SEMANTIC_BEHAVIORS), requires_grad=True),
        state_logits=torch.randn(B, len(CLASSROOM_STATES), requires_grad=True),
        trend_logits=torch.randn(B, len(TRENDS), requires_grad=True),
        prototype_logits=torch.randn(B, num_prototypes, requires_grad=True),
        sequence_embedding=torch.randn(B, embed_dim, requires_grad=True),
    )

    targets = {
        'state_target': torch.randint(0, len(CLASSROOM_STATES), (B,)),
        'micro_target': torch.randint(0, 2, (B, len(MICRO_ACTIONS))).float(),
        'semantic_target': torch.randint(0, 2, (B, len(SEMANTIC_BEHAVIORS))).float(),
        'trend_target': torch.randint(0, len(TRENDS), (B,)),
    }

    loss_fn = CSLPMNetLoss()
    total_loss, _ = loss_fn(outputs, targets)

    # 反向传播不应报错
    total_loss.backward()

    # 所有 logits 应有梯度
    for name in ('micro_logits', 'semantic_logits', 'state_logits',
                 'trend_logits', 'prototype_logits'):
        tensor = getattr(outputs, name)
        assert tensor.grad is not None, \
            f'{name} 应产生梯度'
        # 梯度不应全为零
        assert not torch.all(tensor.grad == 0), \
            f'{name} 梯度不应全为零'


# ======================================================================
# 权重测试
# ======================================================================

def test_csl_pmnet_loss_weights() -> None:
    """不同权重应影响 total_loss 数值"""
    outputs, targets = _make_dummy_outputs_and_targets()

    # 默认权重
    loss_fn_default = CSLPMNetLoss()
    total_default, _ = loss_fn_default(outputs, targets)

    # state_weight 极大
    loss_fn_heavy_state = CSLPMNetLoss(state_weight=100.0)
    total_heavy, _ = loss_fn_heavy_state(outputs, targets)

    # state_weight=0 应排除该分量
    loss_fn_no_state = CSLPMNetLoss(state_weight=0.0)
    total_no_state, components_no = loss_fn_no_state(outputs, targets)

    # 权重不同，总损失应不同
    assert total_heavy.item() != total_default.item(), \
        'state_weight=100 时 total_loss 应不同于默认值'

    # state_weight=0 时 total 应小于默认
    assert total_no_state.item() < total_default.item(), \
        'state_weight=0 时 total_loss 应小于默认值'

    # state_weight=0 时 state_ce 分量仍应存在（只是不计入 total）
    assert 'state_ce' in components_no, \
        'state_weight=0 时 state_ce 分量仍应存在'

    # prototype_weight=0 应排除原型对齐
    loss_fn_no_proto = CSLPMNetLoss(prototype_weight=0.0)
    total_no_proto, _ = loss_fn_no_proto(outputs, targets)
    assert total_no_proto.item() < total_default.item(), \
        'prototype_weight=0 时 total_loss 应小于默认值'


# ======================================================================
# 语义 target 驱动的原型对齐
# ======================================================================

def test_build_prototype_target_is_not_uniform_for_specific_semantic_target() -> None:
    """特定语义 target 应产生非均匀的原型分布"""
    loss_fn = CSLPMNetLoss()
    semantic_target = torch.zeros(1, len(SEMANTIC_BEHAVIORS))
    semantic_target[0, list(SEMANTIC_BEHAVIORS).index('engaged_discussion')] = 1.0

    proto_target = loss_fn.build_prototype_target(semantic_target)

    assert proto_target.shape[0] == 1
    assert torch.allclose(proto_target.sum(dim=-1), torch.ones(1))
    uniform = torch.full_like(proto_target, 1.0 / proto_target.shape[-1])
    assert not torch.allclose(proto_target, uniform)


def test_prototype_loss_prefers_matching_target_distribution() -> None:
    """匹配目标分布的 logits 应产生更小的损失"""
    loss_fn = CSLPMNetLoss(prototype_weight=1.0)
    target = torch.tensor([[0.85, 0.05, 0.05, 0.05]])
    good_logits = torch.tensor([[8.0, 1.0, 1.0, 1.0]])
    bad_logits = torch.tensor([[1.0, 8.0, 1.0, 1.0]])

    good_loss = loss_fn.prototype_alignment_loss(good_logits, target)
    bad_loss = loss_fn.prototype_alignment_loss(bad_logits, target)

    assert good_loss < bad_loss


def test_csl_losses_module_docstring_describes_current_prototype_loss() -> None:
    """模块文档应描述当前语义 target 驱动的 KL 原型损失。"""
    doc = csl_losses.__doc__ or ''

    assert 'KL' in doc
    assert '语义 target' in doc
    assert '均匀分布' not in doc
