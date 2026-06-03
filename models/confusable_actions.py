"""易混淆行为对定义与间隔损失（P2 预留接口）

定义易混淆行为对和 ConfusableMarginLoss 占位模块。
当前不强制接入主 loss，仅定义 API 表面，为后续训练优化预留接口。

常量：
  CONFUSABLE_PAIRS — 易混淆行为对列表

模块：
  ConfusableMarginLoss — 易混淆类别间隔损失（placeholder）
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import LongTensor, Tensor

from models.model_outputs import ACTION_LABELS

# 易混淆行为对 —— 视觉特征相似、易被误分类的行为标签对
# 格式: (行为A, 行为B)
CONFUSABLE_PAIRS: list[tuple[str, str]] = [
    ('read', 'lookup'),          # 低头看书 vs 抬头看黑板
    ('write', 'head_down'),      # 写字 vs 低头
    ('phone', 'play_phone'),     # 看手机 vs 玩手机
    ('sleep', 'sleeping'),       # 趴桌睡 vs 闭眼睡
]


class ConfusableMarginLoss(nn.Module):
    """易混淆类别间隔损失（placeholder）

    对易混淆行为对施加 margin 约束，使模型输出 logits 在易混淆类别之间
    保持足够间隔，从而减少误分类。
    当前为骨架实现，返回可参与反向传播的零值损失。

    参数：
        margin:      间隔阈值，默认 0.5
        num_classes: 行为类别数，默认 len(ACTION_LABELS)
    """

    def __init__(self, margin: float = 0.5, num_classes: int = len(ACTION_LABELS)) -> None:
        super().__init__()
        self.margin = margin
        self.num_classes = num_classes

    def forward(self, logits: Tensor, labels: LongTensor) -> Tensor:
        """前向传播

        参数：
            logits:  行为分类 logits, Tensor[B, C]
            labels:  行为类别标签, LongTensor[B]

        返回：
            loss: 标量 Tensor（当前返回可参与反向传播的零值占位）
        """
        # 占位：返回可参与反向传播的零值损失
        # 后续实现将基于 CONFUSABLE_PAIRS 计算 margin loss
        return logits.sum() * 0.0
