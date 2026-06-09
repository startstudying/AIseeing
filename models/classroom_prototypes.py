"""语义原型初始化

本模块定义行为原型配置，用于 LearnablePrototypeBank 的初始化。
仅包含纯数据定义，不包含任何可训练参数或 torch 依赖。

类：
  BehaviorPrototype   — 行为原型数据类

常量：
  DEFAULT_PROTOTYPES  — 默认行为原型列表

函数：
  prototype_target_matrix — 原型目标矩阵 (num_prototypes, num_micro_actions)
  state_prior_matrix      — 课堂状态先验矩阵 (num_states, num_micro_actions)
"""
from __future__ import annotations

from dataclasses import dataclass

from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
)


# ======================================================================
# 数据结构
# ======================================================================

@dataclass(frozen=True)
class BehaviorPrototype:
    """行为原型 —— 描述典型学生行为模式

    Attributes:
        name:           原型名称（英文标识）
        description:    原型描述（中文说明）
        micro_weights:  微行为权重向量，长度为 len(MICRO_ACTIONS)，值域 [0, 1]
        semantic_weights: 语义行为权重向量，长度为 len(SEMANTIC_BEHAVIORS)，值域 [0, 1]
    """
    name: str
    description: str
    micro_weights: tuple[float, ...]
    semantic_weights: tuple[float, ...]


# ======================================================================
# 默认原型
# ======================================================================
# 微行为索引:
#   0=hand_on_desk,  1=head_up,        2=eyes_on_board,   3=eyes_on_desk,
#   4=pen_in_hand,   5=book_open,      6=hand_raise,      7=mouth_open,
#   8=body_lean_forward, 9=body_lean_back, 10=eye_contact, 11=nodding,
#   12=body_turn,    13=standing_up
#
# 语义行为索引:
#   0=attentive, 1=distracted, 2=fatigued, 3=engaged_discussion, 4=passive

DEFAULT_PROTOTYPES: list[BehaviorPrototype] = [
    BehaviorPrototype(
        name='attentive_learner',
        description='专注听讲的学生：抬头看黑板、握笔记录、身体前倾',
        micro_weights=(
            0.3,  # hand_on_desk
            0.9,  # head_up
            0.9,  # eyes_on_board
            0.1,  # eyes_on_desk
            0.8,  # pen_in_hand
            0.7,  # book_open
            0.1,  # hand_raise
            0.1,  # mouth_open
            0.8,  # body_lean_forward
            0.0,  # body_lean_back
            0.6,  # eye_contact
            0.3,  # nodding
            0.0,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.9,  # attentive
            0.0,  # distracted
            0.0,  # fatigued
            0.2,  # engaged_discussion
            0.2,  # passive
        ),
    ),
    BehaviorPrototype(
        name='passive_listener',
        description='被动听讲的学生：看黑板但无互动、手放桌上',
        micro_weights=(
            0.8,  # hand_on_desk
            0.6,  # head_up
            0.6,  # eyes_on_board
            0.3,  # eyes_on_desk
            0.1,  # pen_in_hand
            0.3,  # book_open
            0.0,  # hand_raise
            0.0,  # mouth_open
            0.2,  # body_lean_forward
            0.1,  # body_lean_back
            0.2,  # eye_contact
            0.1,  # nodding
            0.0,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.4,  # attentive
            0.1,  # distracted
            0.1,  # fatigued
            0.0,  # engaged_discussion
            0.7,  # passive
        ),
    ),
    BehaviorPrototype(
        name='distracted_student',
        description='分心走神的学生：身体转向、低头看手机',
        micro_weights=(
            0.7,  # hand_on_desk
            0.1,  # head_up
            0.0,  # eyes_on_board
            0.8,  # eyes_on_desk
            0.0,  # pen_in_hand
            0.0,  # book_open
            0.0,  # hand_raise
            0.0,  # mouth_open
            0.1,  # body_lean_forward
            0.2,  # body_lean_back
            0.0,  # eye_contact
            0.0,  # nodding
            0.9,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.0,  # attentive
            0.9,  # distracted
            0.2,  # fatigued
            0.0,  # engaged_discussion
            0.2,  # passive
        ),
    ),
    BehaviorPrototype(
        name='fatigued_student',
        description='疲劳困倦的学生：身体后仰、目视桌面、低头',
        micro_weights=(
            0.5,  # hand_on_desk
            0.0,  # head_up
            0.0,  # eyes_on_board
            0.9,  # eyes_on_desk
            0.0,  # pen_in_hand
            0.1,  # book_open
            0.0,  # hand_raise
            0.0,  # mouth_open
            0.0,  # body_lean_forward
            0.9,  # body_lean_back
            0.0,  # eye_contact
            0.0,  # nodding
            0.0,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.0,  # attentive
            0.1,  # distracted
            0.95, # fatigued
            0.0,  # engaged_discussion
            0.3,  # passive
        ),
    ),
    BehaviorPrototype(
        name='active_discussant',
        description='积极参与讨论的学生：张嘴发言、眼神交流、点头',
        micro_weights=(
            0.2,  # hand_on_desk
            0.9,  # head_up
            0.4,  # eyes_on_board
            0.1,  # eyes_on_desk
            0.1,  # pen_in_hand
            0.2,  # book_open
            0.5,  # hand_raise
            0.9,  # mouth_open
            0.6,  # body_lean_forward
            0.0,  # body_lean_back
            0.9,  # eye_contact
            0.8,  # nodding
            0.1,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.6,  # attentive
            0.0,  # distracted
            0.0,  # fatigued
            0.95, # engaged_discussion
            0.0,  # passive
        ),
    ),
    BehaviorPrototype(
        name='compliant_sleeper',
        description='趴桌睡觉的学生：目视桌面、身体后仰',
        micro_weights=(
            0.6,  # hand_on_desk
            0.0,  # head_up
            0.0,  # eyes_on_board
            0.95, # eyes_on_desk
            0.0,  # pen_in_hand
            0.0,  # book_open
            0.0,  # hand_raise
            0.0,  # mouth_open
            0.0,  # body_lean_forward
            0.95, # body_lean_back
            0.0,  # eye_contact
            0.0,  # nodding
            0.0,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.0,  # attentive
            0.1,  # distracted
            0.95, # fatigued
            0.0,  # engaged_discussion
            0.5,  # passive
        ),
    ),
    BehaviorPrototype(
        name='engaged_notetaker',
        description='认真记笔记的学生：握笔、书本打开、目视桌面',
        micro_weights=(
            0.7,  # hand_on_desk
            0.4,  # head_up
            0.3,  # eyes_on_board
            0.7,  # eyes_on_desk
            0.95, # pen_in_hand
            0.95, # book_open
            0.0,  # hand_raise
            0.0,  # mouth_open
            0.6,  # body_lean_forward
            0.0,  # body_lean_back
            0.2,  # eye_contact
            0.2,  # nodding
            0.0,  # body_turn
            0.0,  # standing_up
        ),
        semantic_weights=(
            0.7,  # attentive
            0.0,  # distracted
            0.0,  # fatigued
            0.0,  # engaged_discussion
            0.5,  # passive
        ),
    ),
    BehaviorPrototype(
        name='stander',
        description='站起来的学生：站立状态',
        micro_weights=(
            0.0,  # hand_on_desk
            0.7,  # head_up
            0.3,  # eyes_on_board
            0.0,  # eyes_on_desk
            0.0,  # pen_in_hand
            0.0,  # book_open
            0.1,  # hand_raise
            0.2,  # mouth_open
            0.0,  # body_lean_forward
            0.0,  # body_lean_back
            0.3,  # eye_contact
            0.1,  # nodding
            0.0,  # body_turn
            1.0,  # standing_up
        ),
        semantic_weights=(
            0.4,  # attentive
            0.1,  # distracted
            0.0,  # fatigued
            0.3,  # engaged_discussion
            0.1,  # passive
        ),
    ),
]


# ======================================================================
# 矩阵构建函数
# ======================================================================

def prototype_target_matrix() -> list[list[float]]:
    """返回原型目标矩阵。

    每行为一个原型的微行为权重向量，形状为
    (len(DEFAULT_PROTOTYPES), len(MICRO_ACTIONS))。

    Returns:
        原型目标矩阵，用于 LearnablePrototypeBank 初始化
    """
    return [list(p.micro_weights) for p in DEFAULT_PROTOTYPES]


def prototype_semantic_matrix() -> list[list[float]]:
    """返回原型语义权重矩阵。

    每行为一个原型的语义行为权重向量，形状为
    (len(DEFAULT_PROTOTYPES), len(SEMANTIC_BEHAVIORS))。

    Returns:
        原型语义矩阵，用于 prototype alignment loss 的目标构建
    """
    return [list(p.semantic_weights) for p in DEFAULT_PROTOTYPES]


def state_prior_matrix() -> list[list[float]]:
    """返回课堂状态先验矩阵。

    每行为一个课堂状态下期望的微行为分布，形状为
    (len(CLASSROOM_STATES), len(MICRO_ACTIONS))。

    Returns:
        课堂状态先验矩阵，描述每种状态下各微行为的先验概率
    """
    # 微行为索引:
    #   0=hand_on_desk,  1=head_up,        2=eyes_on_board,   3=eyes_on_desk,
    #   4=pen_in_hand,   5=book_open,      6=hand_raise,      7=mouth_open,
    #   8=body_lean_forward, 9=body_lean_back, 10=eye_contact, 11=nodding,
    #   12=body_turn,    13=standing_up
    return [
        # active_engaged: 主动参与课堂 —— 抬头看黑板、握笔、前倾
        [0.3, 0.9, 0.9, 0.1, 0.7, 0.7, 0.2, 0.2, 0.7, 0.0, 0.5, 0.3, 0.0, 0.0],
        # passive_engaged: 被动参与 —— 看黑板但无互动
        [0.7, 0.6, 0.5, 0.3, 0.2, 0.3, 0.0, 0.0, 0.2, 0.2, 0.2, 0.1, 0.1, 0.0],
        # suspected_distracted: 疑似分心 —— 身体转向、低头
        [0.6, 0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.0, 0.0, 0.9, 0.0],
        # suspected_fatigued: 疑似疲劳 —— 后仰、目视桌面
        [0.5, 0.0, 0.0, 0.9, 0.0, 0.1, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0],
    ]
