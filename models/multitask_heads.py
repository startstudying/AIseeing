"""多任务预测头

本模块实现 CSL-PMNet 的四个多任务预测头：
  - MultiLabelMicroActionHead  — 多标签微行为检测（BCE logits）
  - SemanticBehaviorHead       — 语义行为分类（CrossEntropy logits）
  - StateHead                  — 课堂状态分类（CrossEntropy logits）
  - TrendHead                  — 趋势分类（CrossEntropy logits）

所有头均为简单线性投影，forward 不含激活函数，输出原始 logits。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)


class MultiLabelMicroActionHead(nn.Module):
    """多标签微行为检测头

    对 contextual_tokens 按 mask 做加权平均后，线性投影到微行为空间。
    输出 raw logits，供 BCEWithLogitsLoss 使用。

    Args:
        embed_dim: 输入嵌入维度
        num_micro: 微行为类别数，默认 len(MICRO_ACTIONS)
    """

    def __init__(
        self,
        embed_dim: int,
        num_micro: int = len(MICRO_ACTIONS),
    ) -> None:
        super().__init__()
        self.head = nn.Linear(embed_dim, num_micro)

    def forward(
        self,
        contextual_tokens: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """前向传播

        Args:
            contextual_tokens: 上下文 token [B, T, H]
            mask:              有效位置掩码 [B, T]，True 表示有效

        Returns:
            micro_logits: 多标签 logits [B, M]
        """
        # 按 mask 加权平均，避免除零
        mask_f = mask.unsqueeze(-1).float()                     # [B, T, 1]
        summed = (contextual_tokens * mask_f).sum(dim=1)        # [B, H]
        count = mask_f.sum(dim=1).clamp(min=1.0)                # [B, 1]
        pooled = summed / count                                  # [B, H]

        return self.head(pooled)                                 # [B, M]


class SemanticBehaviorHead(nn.Module):
    """语义行为分类头

    对序列嵌入做线性投影，输出语义行为分类 logits。

    Args:
        embed_dim: 输入嵌入维度
        num_semantic: 语义行为类别数，默认 len(SEMANTIC_BEHAVIORS)
    """

    def __init__(
        self,
        embed_dim: int,
        num_semantic: int = len(SEMANTIC_BEHAVIORS),
    ) -> None:
        super().__init__()
        self.head = nn.Linear(embed_dim, num_semantic)

    def forward(self, sequence_embedding: Tensor) -> Tensor:
        """前向传播

        Args:
            sequence_embedding: 序列嵌入 [B, H]

        Returns:
            semantic_logits: 语义行为 logits [B, S]
        """
        return self.head(sequence_embedding)                     # [B, S]


class StateHead(nn.Module):
    """课堂状态分类头

    对序列嵌入做线性投影，输出课堂状态分类 logits。

    Args:
        embed_dim: 输入嵌入维度
        num_states: 课堂状态类别数，默认 len(CLASSROOM_STATES)
    """

    def __init__(
        self,
        embed_dim: int,
        num_states: int = len(CLASSROOM_STATES),
    ) -> None:
        super().__init__()
        self.head = nn.Linear(embed_dim, num_states)

    def forward(self, sequence_embedding: Tensor) -> Tensor:
        """前向传播

        Args:
            sequence_embedding: 序列嵌入 [B, H]

        Returns:
            state_logits: 课堂状态 logits [B, C]
        """
        return self.head(sequence_embedding)                     # [B, C]


class TrendHead(nn.Module):
    """趋势分类头

    对序列嵌入做线性投影，输出趋势分类 logits。

    Args:
        embed_dim: 输入嵌入维度
        num_trends: 趋势类别数，默认 len(TRENDS)
    """

    def __init__(
        self,
        embed_dim: int,
        num_trends: int = len(TRENDS),
    ) -> None:
        super().__init__()
        self.head = nn.Linear(embed_dim, num_trends)

    def forward(self, sequence_embedding: Tensor) -> Tensor:
        """前向传播

        Args:
            sequence_embedding: 序列嵌入 [B, H]

        Returns:
            trend_logits: 趋势 logits [B, R]
        """
        return self.head(sequence_embedding)                     # [B, R]
