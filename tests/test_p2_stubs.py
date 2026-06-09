"""P2 接口预留测试

覆盖场景：
  - SkeletonFeatureEncoder 输出 shape 正确
  - ConfusableMarginLoss 返回标量且可反向传播
  - CONFUSABLE_PAIRS 非空
  - SKELETON_SHAPE 定义正确
"""
from __future__ import annotations

import torch

from models.skeleton_adapter import SKELETON_SHAPE, SkeletonFeatureEncoder
from models.confusable_actions import CONFUSABLE_PAIRS, ConfusableMarginLoss


# ======================================================================
# 骨架适配器测试
# ======================================================================

def test_skeleton_shape_is_17x3() -> None:
    """SKELETON_SHAPE 应为 (17, 3) — COCO 17 关键点 + xyz"""
    assert SKELETON_SHAPE == (17, 3)


def test_skeleton_feature_encoder_output_shape() -> None:
    """SkeletonFeatureEncoder 输出 shape 应为 (B, output_dim)"""
    encoder = SkeletonFeatureEncoder()
    B = 4
    skeleton = torch.randn(B, *SKELETON_SHAPE)  # (4, 17, 3)
    features = encoder(skeleton)

    assert features.shape == (B, 128), \
        f'输出 shape 应为 ({B}, 128)，实际 {features.shape}'


def test_skeleton_feature_encoder_custom_dims() -> None:
    """自定义 input_dim / output_dim 应正常工作"""
    encoder = SkeletonFeatureEncoder(input_dim=34, output_dim=64)
    B = 2
    skeleton = torch.randn(B, 34)
    features = encoder(skeleton)

    assert features.shape == (B, 64), \
        f'输出 shape 应为 ({B}, 64)，实际 {features.shape}'


def test_skeleton_feature_encoder_backward() -> None:
    """SkeletonFeatureEncoder 应支持反向传播"""
    encoder = SkeletonFeatureEncoder()
    skeleton = torch.randn(2, *SKELETON_SHAPE, requires_grad=True)
    features = encoder(skeleton)
    loss = features.sum()
    loss.backward()

    assert skeleton.grad is not None, '输入应产生梯度'


# ======================================================================
# 易混淆行为测试
# ======================================================================

def test_confusable_pairs_non_empty() -> None:
    """CONFUSABLE_PAIRS 应非空"""
    assert len(CONFUSABLE_PAIRS) > 0, 'CONFUSABLE_PAIRS 不应为空'


def test_confusable_pairs_are_tuples_of_two() -> None:
    """CONFUSABLE_PAIRS 每项应为二元组"""
    for pair in CONFUSABLE_PAIRS:
        assert isinstance(pair, tuple) and len(pair) == 2, \
            f'每项应为 (str, str)，实际 {pair}'


def test_confusable_margin_loss_returns_scalar() -> None:
    """ConfusableMarginLoss 应返回标量 tensor"""
    loss_fn = ConfusableMarginLoss()
    logits = torch.randn(4, 17)
    labels = torch.randint(0, 17, (4,))
    loss = loss_fn(logits, labels)

    assert isinstance(loss, torch.Tensor), \
        f'返回值应为 Tensor，实际 {type(loss)}'
    assert loss.dim() == 0, \
        f'返回值应为标量（dim=0），实际 dim={loss.dim()}'


def test_confusable_margin_loss_backward() -> None:
    """ConfusableMarginLoss 应支持反向传播（即使损失为零）"""
    loss_fn = ConfusableMarginLoss()
    logits = torch.randn(4, 17, requires_grad=True)
    labels = torch.randint(0, 17, (4,))
    loss = loss_fn(logits, labels)
    loss.backward()

    assert logits.grad is not None, 'logits 应产生梯度'


def test_confusable_margin_loss_value_zero() -> None:
    """ConfusableMarginLoss 当前返回值应为 0.0"""
    loss_fn = ConfusableMarginLoss()
    logits = torch.randn(4, 17)
    labels = torch.randint(0, 17, (4,))
    loss = loss_fn(logits, labels)

    assert loss.item() == 0.0, \
        f'当前占位实现应返回 0.0，实际 {loss.item()}'
