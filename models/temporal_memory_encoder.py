"""时序记忆编码器

使用 GRU 对行为序列进行时序建模，捕获序列中的时序依赖关系。
作为 CSL-PMNet 管线的第二个 nn.Module，负责将 token 级嵌入聚合为序列表示。

组件：
  - gru         — GRU 循环网络
  - layer_norm  — 层归一化

输入：
  x    — FloatTensor[B, T, input_dim]  行为序列嵌入
  mask — BoolTensor[B, T]              有效位置掩码（可选）

输出：
  sequence_embedding — FloatTensor[B, H_out]   序列嵌入（最后有效隐藏状态）
  contextual_tokens  — FloatTensor[B, T, H_out] 上下文 token（所有隐藏状态）
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class TemporalMemoryEncoder(nn.Module):
    """时序记忆编码器

    使用 GRU 对输入序列进行时序建模，输出：
      1. sequence_embedding: 最后有效时间步的隐藏状态，用于原型匹配和全局预测
      2. contextual_tokens: 所有时间步的隐藏状态，用于逐 token 预测
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.layer_norm = nn.LayerNorm(self.output_dim)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """前向传播

        Args:
            x:    输入序列 [B, T, input_dim]
            mask: 有效位置掩码 [B, T]，True 表示有效，False 表示填充

        Returns:
            sequence_embedding: 序列嵌入 [B, output_dim]（最后有效隐藏状态）
            contextual_tokens:  上下文 token [B, T, output_dim]
        """
        B, T, _ = x.shape

        if mask is not None:
            # 计算每个样本的有效长度
            lengths = mask.sum(dim=1).clamp(min=1).cpu()  # [B]

            # pack_padded_sequence 要求按长度降序排列
            sorted_lengths, sorted_indices = lengths.sort(descending=True)
            x_sorted = x[sorted_indices.long()]

            # pack -> GRU -> unpack
            packed = nn.utils.rnn.pack_padded_sequence(
                x_sorted, sorted_lengths, batch_first=True, enforce_sorted=True,
            )
            gru_out_packed, _ = self.gru(packed)
            gru_out_sorted, _ = nn.utils.rnn.pad_packed_sequence(
                gru_out_packed, batch_first=True, total_length=T,
            )  # [B, T, output_dim]

            # 恢复原始 batch 顺序
            _, restore_indices = sorted_indices.sort()
            contextual_tokens = gru_out_sorted[restore_indices]
        else:
            # 无 mask 时直接前向
            contextual_tokens, _ = self.gru(x)  # [B, T, output_dim]

        # 层归一化
        contextual_tokens = self.layer_norm(contextual_tokens)

        # 处理全 False mask 的样本：输出零特征
        empty_samples = None
        if mask is not None:
            empty_samples = mask.sum(dim=1) == 0
            if empty_samples.any():
                contextual_tokens = contextual_tokens.clone()
                contextual_tokens[empty_samples] = 0.0

        # 提取最后有效时间步的隐藏状态作为序列嵌入
        if mask is not None:
            # 每个样本取最后一个有效位置的隐藏状态
            last_idx = (mask.sum(dim=1).clamp(min=1) - 1).long()  # [B]
            batch_indices = torch.arange(B, device=x.device).long()
            sequence_embedding = contextual_tokens[batch_indices, last_idx]  # [B, output_dim]
        else:
            # 无 mask 时取最后一个时间步
            sequence_embedding = contextual_tokens[:, -1, :]  # [B, output_dim]

        # 全 False mask 的样本序列嵌入也置零
        if empty_samples is not None and empty_samples.any():
            sequence_embedding = sequence_embedding.clone()
            sequence_embedding[empty_samples] = 0.0

        return sequence_embedding, contextual_tokens
