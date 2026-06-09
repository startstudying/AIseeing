"""可学习原型库

基于行为原型矩阵初始化可学习原型嵌入，通过余弦相似度计算
输入序列嵌入与各原型的匹配分数。

组件：
  - prototype_proj — 线性投影层，将微行为空间映射到嵌入空间
  - prototypes     — 可学习原型参数 (num_prototypes, embed_dim)

输入：
  sequence_embedding — FloatTensor[B, H]  序列嵌入

输出：
  prototype_logits   — FloatTensor[B, num_prototypes]  原型匹配 logits
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.classroom_prototypes import DEFAULT_PROTOTYPES, prototype_target_matrix
from models.model_outputs import MICRO_ACTIONS


class LearnablePrototypeBank(nn.Module):
    """可学习原型库

    将行为原型从微行为空间投影到嵌入空间，通过余弦相似度
    计算输入序列嵌入与各原型的匹配分数。

    Args:
        embed_dim:      嵌入维度，默认 128
        num_prototypes: 原型数量，默认 len(DEFAULT_PROTOTYPES)
        temperature:    温度参数，控制 logits 的锐度，默认 0.1
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_prototypes: int = len(DEFAULT_PROTOTYPES),
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prototypes = num_prototypes
        self.temperature = temperature

        # 微行为空间 -> 嵌入空间的线性投影
        micro_dim = len(MICRO_ACTIONS)
        self.prototype_proj = nn.Linear(micro_dim, embed_dim)

        # 用原型矩阵初始化投影后的原型嵌入
        with torch.no_grad():
            target_matrix = torch.tensor(
                prototype_target_matrix(), dtype=torch.float32,
            )  # (num_prototypes, micro_dim)
            projected = self.prototype_proj(target_matrix)  # (num_prototypes, embed_dim)

        self.prototypes = nn.Parameter(projected)

    def forward(self, sequence_embedding: Tensor) -> Tensor:
        """前向传播

        Args:
            sequence_embedding: 序列嵌入 [B, H]

        Returns:
            prototype_logits: 原型匹配 logits [B, num_prototypes]
        """
        # 归一化
        emb_norm = F.normalize(sequence_embedding, dim=-1)       # [B, H]
        proto_norm = F.normalize(self.prototypes, dim=-1)         # [S, H]

        # 余弦相似度 + 温度缩放
        logits = F.linear(emb_norm, proto_norm) / self.temperature  # [B, S]

        return logits
