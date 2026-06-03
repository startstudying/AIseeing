"""CSL-PMNet 多任务损失函数

组合以下损失分量：
  - state_ce           — 交叉熵损失，用于课堂状态分类（4 类）
  - micro_bce          — 二元交叉熵损失，用于微行为多标签分类（14 维）
  - semantic_bce       — 二元交叉熵损失，用于语义行为分类（5 维）
  - trend_ce           — 交叉熵损失，用于趋势分类（3 类）
  - prototype_alignment — 原型对齐损失（MSE，softmax → 均匀分布）

预留接口（暂未实现）：
  - confusable_margin  — 易混淆类别间隔损失
  - temporal_smoothness — 时序平滑约束

使用示例：
    loss_fn = CSLPMNetLoss()
    total_loss, components = loss_fn(outputs, targets)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.classroom_prototypes import prototype_semantic_matrix
from models.model_outputs import CSLPMNetBatchOutput


class CSLPMNetLoss(nn.Module):
    """CSL-PMNet 多任务组合损失

    参数：
        state_weight:       课堂状态损失权重
        micro_weight:       微行为损失权重
        semantic_weight:    语义行为损失权重
        trend_weight:       趋势损失权重
        prototype_weight:   原型对齐损失权重
    """

    def __init__(
        self,
        state_weight: float = 1.0,
        micro_weight: float = 1.0,
        semantic_weight: float = 1.0,
        trend_weight: float = 1.0,
        prototype_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.state_weight = state_weight
        self.micro_weight = micro_weight
        self.semantic_weight = semantic_weight
        self.trend_weight = trend_weight
        self.prototype_weight = prototype_weight

        # 各任务损失函数
        self.state_ce = nn.CrossEntropyLoss()
        self.micro_bce = nn.BCEWithLogitsLoss()
        self.semantic_bce = nn.BCEWithLogitsLoss()
        self.trend_ce = nn.CrossEntropyLoss()

    def build_prototype_target(self, semantic_target: torch.Tensor) -> torch.Tensor:
        """从语义弱监督 target 构建原型分布。

        Args:
            semantic_target: FloatTensor[B, S]

        Returns:
            FloatTensor[B, P], 行归一化的原型目标分布
        """
        proto_semantic = torch.tensor(
            prototype_semantic_matrix(),
            dtype=semantic_target.dtype,
            device=semantic_target.device,
        )
        scores = semantic_target @ proto_semantic.transpose(0, 1)
        scores = torch.clamp(scores, min=0.0)
        row_sum = scores.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(scores, 1.0 / scores.shape[-1])
        normalized = scores / row_sum.clamp(min=1e-6)
        return torch.where(row_sum > 0, normalized, uniform)

    def prototype_alignment_loss(
        self,
        prototype_logits: torch.Tensor,
        prototype_target: torch.Tensor,
    ) -> torch.Tensor:
        """KL 散度损失：从目标原型分布到预测 logits。"""
        log_probs = F.log_softmax(prototype_logits, dim=-1)
        return F.kl_div(log_probs, prototype_target, reduction="batchmean")

    def forward(
        self,
        outputs: CSLPMNetBatchOutput,
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """计算多任务组合损失

        参数：
            outputs:  模型前向传播输出
            targets:  训练目标字典，键：
                - state_target:    LongTensor[B]   课堂状态类别索引
                - micro_target:    FloatTensor[B, M] 微行为多标签二值目标
                - semantic_target: FloatTensor[B, S] 语义行为二值目标
                - trend_target:    LongTensor[B]   趋势类别索引

        返回：
            (total_loss, components)
            components 包含各分量及 total
        """
        # ---- 课堂状态交叉熵 ----
        loss_state = self.state_ce(outputs.state_logits, targets['state_target'])

        # ---- 微行为二元交叉熵（多标签） ----
        loss_micro = self.micro_bce(outputs.micro_logits, targets['micro_target'])

        # ---- 语义行为二元交叉熵（多标签） ----
        loss_semantic = self.semantic_bce(outputs.semantic_logits, targets['semantic_target'])

        # ---- 趋势交叉熵 ----
        loss_trend = self.trend_ce(outputs.trend_logits, targets['trend_target'])

        # ---- 原型对齐：语义 target 驱动的 KL 散度损失 ----
        if 'prototype_target' in targets:
            prototype_target = targets['prototype_target'].to(outputs.prototype_logits.device)
        else:
            prototype_target = self.build_prototype_target(
                targets['semantic_target'].to(outputs.prototype_logits.device),
            )
        loss_prototype = self.prototype_alignment_loss(
            outputs.prototype_logits,
            prototype_target,
        )

        # ---- 加权求和 ----
        total_loss = (
            self.state_weight * loss_state
            + self.micro_weight * loss_micro
            + self.semantic_weight * loss_semantic
            + self.trend_weight * loss_trend
            + self.prototype_weight * loss_prototype
        )

        components: dict[str, torch.Tensor] = {
            'state_ce': loss_state,
            'micro_bce': loss_micro,
            'semantic_bce': loss_semantic,
            'trend_ce': loss_trend,
            'prototype_alignment': loss_prototype,
            'total': total_loss,
        }

        return total_loss, components
