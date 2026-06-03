"""行为序列编码器

将原始行为序列（action_ids、durations、confidences）编码为稠密向量表示。
作为 CSL-PMNet 管线的第一个 nn.Module，负责将离散标签和连续特征映射到统一的嵌入空间。

组件：
  - label_embedding    — 行为标签嵌入 (num_labels → embed_dim)
  - duration_proj      — 持续时间投影 (1 → embed_dim)
  - confidence_proj    — 置信度投影 (1 → embed_dim)
  - position_embedding — 位置嵌入 (max_seq_len → embed_dim)
  - layer_norm         — 层归一化
  - dropout            — Dropout 正则化

输入：
  action_ids  — LongTensor[B, T]  行为标签索引
  durations   — FloatTensor[B, T] 持续时间（秒）
  confidences — FloatTensor[B, T] 置信度 [0, 1]
  mask        — BoolTensor[B, T]  有效位置掩码

输出：
  Tensor[B, T, embed_dim]
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.model_outputs import ACTION_LABELS


class ActionSequenceEncoder(nn.Module):
    """行为序列编码器

    将标签、持续时间、置信度和位置信息融合为统一嵌入。
    输出 shape: [B, T, embed_dim]
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_labels: int = len(ACTION_LABELS),
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_labels = num_labels
        self.max_seq_len = max_seq_len

        # 行为标签嵌入
        self.label_embedding = nn.Embedding(num_labels, embed_dim)
        # 持续时间投影：标量 → embed_dim
        self.duration_proj = nn.Linear(1, embed_dim)
        # 置信度投影：标量 → embed_dim
        self.confidence_proj = nn.Linear(1, embed_dim)
        # 位置嵌入
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        # 层归一化
        self.layer_norm = nn.LayerNorm(embed_dim)
        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        action_ids: torch.LongTensor,
        durations: torch.FloatTensor,
        confidences: torch.FloatTensor,
        mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """前向传播

        Args:
            action_ids:  行为标签索引 [B, T]
            durations:   持续时间 [B, T]
            confidences: 置信度 [B, T]
            mask:        有效位置掩码 [B, T]（当前未用于门控，保留接口）

        Returns:
            编码后的序列表示 [B, T, embed_dim]
        """
        B, T = action_ids.shape

        # 标签嵌入 [B, T, embed_dim]
        label_emb = self.label_embedding(action_ids)

        # 持续时间：clamp 负值 + log 缩放，再投影
        durations = torch.clamp(durations, min=0.0)
        durations = torch.log1p(durations)  # log(1 + x)，对 x=0 稳定
        duration_emb = self.duration_proj(durations.unsqueeze(-1))

        # 置信度：clamp 到 [0, 1]，再投影
        confidences = torch.clamp(confidences, min=0.0, max=1.0)
        confidence_emb = self.confidence_proj(confidences.unsqueeze(-1))

        # 位置嵌入 [B, T, embed_dim]
        positions = torch.arange(T, device=action_ids.device).unsqueeze(0).expand(B, T)
        pos_emb = self.position_embedding(positions)

        # 融合
        x = label_emb + duration_emb + confidence_emb + pos_emb

        # 层归一化 + Dropout
        x = self.layer_norm(x)
        x = self.dropout(x)

        return x
