"""CSL-PMNet 输出结构与常量定义

本模块定义 CSL-PMNet 模型管线中所有模块共用的常量和输出数据结构。
所有后续模块（encoder、memory、heads、loss 等）均从本文件导入。

常量：
  ACTION_LABELS        — 行为标签顺序（17 类）
  MICRO_ACTIONS        — 微行为顺序（细粒度子动作）
  SEMANTIC_BEHAVIORS   — 语义行为顺序（高级语义类别）
  CLASSROOM_STATES     — 课堂状态顺序（4 种）
  TRENDS               — 趋势标签顺序（3 种）

输出结构：
  CSLPMNetBatchOutput  — 模型前向传播的批量输出
  CSLPMNetPrediction   — 单条预测结果（面向业务层）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

# ======================================================================
# 常量：行为标签顺序
# ======================================================================

# 行为标签（ACTION_LABELS）—— 对应 proxy_head.py VALID_BEHAVIORS 中的 17 类行为
# 排除 'unknown'，因为 unknown 仅作为兜底标签，不参与模型输出分类
ACTION_LABELS: tuple[str, ...] = (
    'read',
    'write',
    'lookup',
    'raise_hand',
    'turn_head',
    'stand',
    'discuss',
    'sleep',
    'phone',
    'head_down',
    'drinking',
    'lecture',
    'play_phone',
    'sleeping',
    'talking',
    'watch_computer',
    'writing',
)

# 微行为（MICRO_ACTIONS）—— 细粒度子动作，粒度低于行为标签
# 用于模型的微行为检测头，输出每个微行为的存在概率
MICRO_ACTIONS: tuple[str, ...] = (
    'hand_on_desk',       # 手放桌上
    'head_up',            # 抬头
    'eyes_on_board',      # 目视黑板
    'eyes_on_desk',       # 目视桌面
    'pen_in_hand',        # 握笔
    'book_open',          # 书本打开
    'hand_raise',         # 举手
    'mouth_open',         # 张嘴（发言/讨论）
    'body_lean_forward',  # 身体前倾
    'body_lean_back',     # 身体后仰
    'eye_contact',        # 眼神交流
    'nodding',            # 点头
    'body_turn',          # 身体转向
    'standing_up',        # 站起
)

# 语义行为（SEMANTIC_BEHAVIORS）—— 高级语义类别
# 聚合微行为和行为标签得到的语义级行为分类
SEMANTIC_BEHAVIORS: tuple[str, ...] = (
    'attentive',          # 专注听讲
    'distracted',         # 分心走神
    'fatigued',           # 疲劳困倦
    'engaged_discussion', # 积极讨论
    'passive',            # 被动参与
)

# 课堂状态（CLASSROOM_STATES）—— 与 proxy_head.py 保持一致
CLASSROOM_STATES: tuple[str, ...] = (
    'active_engaged',       # 主动参与
    'passive_engaged',      # 被动参与
    'suspected_distracted', # 疑似分心
    'suspected_fatigued',   # 疑似疲劳
)

# 趋势标签（TRENDS）—— 描述学生状态随时间的变化趋势
TRENDS: tuple[str, ...] = (
    'improving',  # 改善中
    'stable',     # 稳定
    'declining',  # 下降中
)


# ======================================================================
# 输出结构
# ======================================================================

@dataclass(frozen=True)
class CSLPMNetBatchOutput:
    """CSL-PMNet 模型前向传播的批量输出

    所有字段均为 torch.Tensor，形状约定：
      - *_logits: (batch_size, num_classes)
      - sequence_embedding: (batch_size, embed_dim)
    """
    micro_logits: torch.Tensor        # 微行为分类 logits (B, len(MICRO_ACTIONS))
    semantic_logits: torch.Tensor     # 语义行为分类 logits (B, len(SEMANTIC_BEHAVIORS))
    state_logits: torch.Tensor        # 课堂状态分类 logits (B, len(CLASSROOM_STATES))
    trend_logits: torch.Tensor        # 趋势分类 logits (B, len(TRENDS))
    prototype_logits: torch.Tensor    # 原型匹配 logits (B, num_prototypes)
    sequence_embedding: torch.Tensor  # 序列嵌入 (B, embed_dim)


@dataclass(frozen=True)
class CSLPMNetPrediction:
    """CSL-PMNet 单条预测结果（面向业务层）

    使用纯 Python 类型，方便序列化和业务层消费。
    """
    state: str                    # 预测课堂状态
    state_confidence: float       # 状态置信度 [0, 1]
    micro_behaviors: list[str]    # 检测到的微行为列表
    semantic_behavior: str        # 语义行为类别
    trend: str                    # 状态变化趋势
    evidence: dict[str, Any]      # 证据信息（特征、权重等）
    all_logits: dict[str, list[float]]  # 各头原始 logits（用于调试/分析）
