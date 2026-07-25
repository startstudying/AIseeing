"""时序记忆编码器

CSL-PMNet 管线的第二个 nn.Module,把 token 级嵌入聚合为序列表示。

提供两种实现,共享同一 forward 签名,供 Phase 2 ablation 对照:
  - GRUTemporalEncoder   (别名 TemporalMemoryEncoder,向后兼容)
  - TransformerTemporalEncoder

两者输出:
  sequence_embedding — [B, output_dim]  最后有效时间步表示,用于原型匹配和全局预测
  contextual_tokens  — [B, T, output_dim] 上下文 token,用于逐 token 预测

全 False mask 的样本输出零特征(沿用项目 Phase 2 升级的空 mask 语义)。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch import Tensor


class TemporalEncoderBase(nn.Module, ABC):
    """时序编码器抽象基类

    约束 forward 签名,使 GRU 与 Transformer 变体可在 CSLPMNet 中互换。
    子类须设置 self.output_dim。
    """

    output_dim: int

    @abstractmethod
    def forward(
        self, x: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """返回 (sequence_embedding [B, output_dim], contextual_tokens [B, T, output_dim])"""
        raise NotImplementedError


def _empty_mask_zeroing(
    contextual_tokens: Tensor,
    sequence_embedding: Tensor,
    mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """全 False mask 的样本输出零特征。

    返回 (sequence_embedding, contextual_tokens),与 forward 契约一致。
    """
    if mask is None:
        return sequence_embedding, contextual_tokens
    empty_samples = mask.sum(dim=1) == 0
    if not empty_samples.any():
        return sequence_embedding, contextual_tokens
    contextual_tokens = contextual_tokens.clone()
    contextual_tokens[empty_samples] = 0.0
    sequence_embedding = sequence_embedding.clone()
    sequence_embedding[empty_samples] = 0.0
    return sequence_embedding, contextual_tokens


class GRUTemporalEncoder(TemporalEncoderBase):
    """GRU 时序编码器(原 TemporalMemoryEncoder 实现,state_dict 键不变)"""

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
        B, T, _ = x.shape

        if mask is not None:
            lengths = mask.sum(dim=1).clamp(min=1).cpu()
            sorted_lengths, sorted_indices = lengths.sort(descending=True)
            x_sorted = x[sorted_indices.long()]

            packed = nn.utils.rnn.pack_padded_sequence(
                x_sorted, sorted_lengths, batch_first=True, enforce_sorted=True,
            )
            gru_out_packed, _ = self.gru(packed)
            gru_out_sorted, _ = nn.utils.rnn.pad_packed_sequence(
                gru_out_packed, batch_first=True, total_length=T,
            )
            _, restore_indices = sorted_indices.sort()
            contextual_tokens = gru_out_sorted[restore_indices]
        else:
            contextual_tokens, _ = self.gru(x)

        contextual_tokens = self.layer_norm(contextual_tokens)

        if mask is not None:
            last_idx = (mask.sum(dim=1).clamp(min=1) - 1).long()
            batch_indices = torch.arange(B, device=x.device).long()
            sequence_embedding = contextual_tokens[batch_indices, last_idx]
        else:
            sequence_embedding = contextual_tokens[:, -1, :]

        return _empty_mask_zeroing(contextual_tokens, sequence_embedding, mask)


# 向后兼容别名:旧代码与旧 checkpoint 的 state_dict 路径仍为 temporal.gru.*
TemporalMemoryEncoder = GRUTemporalEncoder


class TransformerTemporalEncoder(TemporalEncoderBase):
    """Transformer 时序编码器(Phase 2 ablation 变体)

    与 GRUTemporalEncoder 同签名、同 output_dim 约定,只换时序建模方式。
    用 mean-pool(按 mask)替代 GRU 的最后隐藏状态作为 sequence_embedding。
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        nhead: int = 4,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim % nhead != 0:
            # 自动收缩 nhead 以整除 hidden_dim,避免构造时报错
            nhead = max(1, hidden_dim // max(1, hidden_dim // nhead))
            while nhead > 0 and hidden_dim % nhead != 0:
                nhead -= 1
            nhead = max(1, nhead)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.nhead = nhead
        self.bidirectional = bidirectional
        # Transformer 不使用 bidirectional(output_dim 仍为 hidden_dim)
        self.output_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 512, hidden_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        B, T, _ = x.shape

        x = self.input_proj(x)
        x = x + self.pos_embedding[:, :T, :]

        # nn.TransformerEncoder 的 src_key_padding_mask:True 表示忽略
        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask

        contextual_tokens = self.transformer(
            x, src_key_padding_mask=src_key_padding_mask
        )
        contextual_tokens = self.layer_norm(contextual_tokens)

        if mask is not None:
            # mean-pool over valid positions
            m = mask.unsqueeze(-1).float()
            summed = (contextual_tokens * m).sum(dim=1)
            counts = m.sum(dim=1).clamp(min=1.0)
            sequence_embedding = summed / counts
        else:
            sequence_embedding = contextual_tokens.mean(dim=1)

        return _empty_mask_zeroing(contextual_tokens, sequence_embedding, mask)


def build_temporal_encoder(
    temporal_type: str = "gru",
    input_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    num_layers: int = 1,
) -> TemporalEncoderBase:
    """工厂:按类型构造时序编码器"""
    t = temporal_type.lower()
    if t == "gru":
        return GRUTemporalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    if t in ("transformer", "tf"):
        return TransformerTemporalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"unknown temporal_type: {temporal_type!r}")
