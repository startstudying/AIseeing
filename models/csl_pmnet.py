"""CSL-PMNet 主模型

将编码器、时序记忆、原型库和多任务头组合为完整的前向传播管线。

组件：
  - encoder         — ActionSequenceEncoder  行为序列编码器
  - temporal        — TemporalMemoryEncoder   时序记忆编码器
  - prototype_bank  — LearnablePrototypeBank  可学习原型库
  - micro_head      — MultiLabelMicroActionHead  多标签微行为头
  - semantic_head   — SemanticBehaviorHead        语义行为头
  - state_head      — StateHead                   课堂状态头
  - trend_head      — TrendHead                   趋势头

输入（batch dict）：
  action_ids  — LongTensor[B, T]   行为标签索引
  durations   — FloatTensor[B, T]  持续时间（秒）
  confidences — FloatTensor[B, T]  置信度 [0, 1]
  mask        — BoolTensor[B, T]   有效位置掩码

输出：
  CSLPMNetBatchOutput 包含所有头的 logits 和序列嵌入
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from models.action_sequence_encoder import ActionSequenceEncoder
from models.model_outputs import (
    ACTION_LABELS,
    CLASSROOM_STATES,
    CSLPMNetBatchOutput,
    CSLPMNetPrediction,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)
from models.multitask_heads import (
    MultiLabelMicroActionHead,
    SemanticBehaviorHead,
    StateHead,
    TrendHead,
)
from models.prototype_bank import LearnablePrototypeBank
from models.temporal_memory_encoder import build_temporal_encoder


class CSLPMNet(nn.Module):
    """CSL-PMNet 主模型

    组合编码器、时序记忆、原型库和多任务预测头，
    实现从原始行为序列到多任务 logits 的完整前向传播。

    Args:
        embed_dim:  嵌入维度，默认 128
        hidden_dim: 隐藏维度，默认 128
        dropout:    Dropout 概率，默认 0.1
    """

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        temporal_type: str = "gru",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.temporal_type = temporal_type

        # 行为序列编码器
        self.encoder = ActionSequenceEncoder(embed_dim=embed_dim)
        # 时序记忆编码器(GRU / Transformer 可换,Phase 2 ablation)
        self.temporal = build_temporal_encoder(
            temporal_type=temporal_type,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        # 可学习原型库
        self.prototype_bank = LearnablePrototypeBank(embed_dim=hidden_dim)
        # 多任务预测头
        self.micro_head = MultiLabelMicroActionHead(hidden_dim)
        self.semantic_head = SemanticBehaviorHead(hidden_dim)
        self.state_head = StateHead(hidden_dim)
        self.trend_head = TrendHead(hidden_dim)

    def forward(self, batch: dict[str, Tensor]) -> CSLPMNetBatchOutput:
        """前向传播

        Args:
            batch: 输入字典，包含以下键：
                - action_ids:  LongTensor[B, T]  行为标签索引
                - durations:   FloatTensor[B, T]  持续时间
                - confidences: FloatTensor[B, T]  置信度
                - mask:        BoolTensor[B, T]   有效位置掩码

        Returns:
            CSLPMNetBatchOutput 包含：
              - micro_logits:     [B, M]  微行为 logits
              - semantic_logits:  [B, S]  语义行为 logits
              - state_logits:     [B, C]  课堂状态 logits
              - trend_logits:     [B, R]  趋势 logits
              - prototype_logits: [B, P]  原型匹配 logits
              - sequence_embedding: [B, H] 序列嵌入
        """
        # 1. 行为序列编码 [B, T, embed_dim]
        encoded = self.encoder(
            action_ids=batch['action_ids'],
            durations=batch['durations'],
            confidences=batch['confidences'],
            mask=batch['mask'],
        )

        # 2. 时序记忆编码
        #    sequence_embedding: [B, hidden_dim]
        #    contextual_tokens:  [B, T, hidden_dim]
        sequence_embedding, contextual_tokens = self.temporal(
            encoded, mask=batch['mask'],
        )

        # 3. 原型匹配 [B, num_prototypes]
        prototype_logits = self.prototype_bank(sequence_embedding)

        # 4. 多任务头
        micro_logits = self.micro_head(contextual_tokens, batch['mask'])
        semantic_logits = self.semantic_head(sequence_embedding)
        state_logits = self.state_head(sequence_embedding)
        trend_logits = self.trend_head(sequence_embedding)

        return CSLPMNetBatchOutput(
            micro_logits=micro_logits,
            semantic_logits=semantic_logits,
            state_logits=state_logits,
            trend_logits=trend_logits,
            prototype_logits=prototype_logits,
            sequence_embedding=sequence_embedding,
        )

    # ------------------------------------------------------------------
    # predict — 用户级推理接口
    # ------------------------------------------------------------------

    # 预建 label→index 映射，避免每次调用重复构建
    _LABEL_TO_INDEX: dict[str, int] = {label: i for i, label in enumerate(ACTION_LABELS)}

    def predict(
        self,
        actions: list[dict[str, float | str]],
        window_seconds: float = 20.0,
    ) -> CSLPMNetPrediction:
        """将原始行为数据转换为可读预测结果

        Args:
            actions: 行为列表，每个元素包含：
                - label (str): 行为标签，须在 ACTION_LABELS 中
                - duration (float): 持续时间（秒）
                - confidence (float, optional): 置信度，默认 1.0
            window_seconds: 时间窗口大小（秒），用于构建证据信息

        Returns:
            CSLPMNetPrediction，包含可读的预测结果
        """
        was_training = self.training
        self.eval()

        # 1. 转换为 batch tensor
        label_to_idx = self._LABEL_TO_INDEX

        if actions:
            action_ids = [
                label_to_idx.get(a.get('label', ''), 0) for a in actions
            ]
            durations = [float(a.get('duration', 0.0)) for a in actions]
            confidences = [float(a.get('confidence', 1.0)) for a in actions]
        else:
            # 空输入：使用单个 padding token
            action_ids = [0]
            durations = [0.0]
            confidences = [0.0]

        T = len(action_ids)
        device = next(self.parameters()).device
        batch = {
            'action_ids': torch.tensor([action_ids], dtype=torch.long, device=device),
            'durations': torch.tensor([durations], dtype=torch.float32, device=device),
            'confidences': torch.tensor([confidences], dtype=torch.float32, device=device),
            'mask': torch.ones(1, T, dtype=torch.bool, device=device),
        }

        # 如果原 actions 为空，mask 全部置 False
        if not actions:
            batch['mask'][:] = False

        # 2. 前向推理
        with torch.no_grad():
            output = self.forward(batch)

        # 3. 转换 logits 为可读结果
        # 状态：argmax
        state_probs = torch.softmax(output.state_logits[0], dim=-1)
        state_idx = int(torch.argmax(state_probs).item())
        state = CLASSROOM_STATES[state_idx]
        state_confidence = float(state_probs[state_idx].item())

        # 微行为：sigmoid > 0.5
        micro_probs = torch.sigmoid(output.micro_logits[0])
        micro_mask = micro_probs > 0.5
        micro_behaviors = [
            MICRO_ACTIONS[i]
            for i in range(len(MICRO_ACTIONS))
            if micro_mask[i].item()
        ]

        # 语义行为：argmax
        semantic_probs = torch.softmax(output.semantic_logits[0], dim=-1)
        semantic_idx = int(torch.argmax(semantic_probs).item())
        semantic_behavior = SEMANTIC_BEHAVIORS[semantic_idx]

        # 趋势：argmax
        trend_probs = torch.softmax(output.trend_logits[0], dim=-1)
        trend_idx = int(torch.argmax(trend_probs).item())
        trend = TRENDS[trend_idx]

        # 4. 构建 evidence
        total_duration = sum(float(a.get('duration', 0.0)) for a in actions)
        label_counts: dict[str, int] = {}
        for a in actions:
            lbl = str(a.get('label', 'unknown'))
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        evidence: dict[str, object] = {
            'window_seconds': window_seconds,
            'total_actions': len(actions),
            'total_duration': round(total_duration, 3),
            'label_distribution': label_counts,
            'top_micro_behaviors': micro_behaviors[:5],
            'state_idx': state_idx,
            'semantic_idx': semantic_idx,
            'trend_idx': trend_idx,
        }

        # 5. 收集 all_logits（纯 Python float，方便序列化）
        all_logits: dict[str, list[float]] = {
            'state': [round(v, 6) for v in output.state_logits[0].tolist()],
            'micro': [round(v, 6) for v in output.micro_logits[0].tolist()],
            'semantic': [round(v, 6) for v in output.semantic_logits[0].tolist()],
            'trend': [round(v, 6) for v in output.trend_logits[0].tolist()],
        }

        # 恢复训练模式
        if was_training:
            self.train()

        return CSLPMNetPrediction(
            state=state,
            state_confidence=state_confidence,
            micro_behaviors=micro_behaviors,
            semantic_behavior=semantic_behavior,
            trend=trend,
            evidence=evidence,
            all_logits=all_logits,
        )
