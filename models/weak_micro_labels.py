"""弱监督 target 生成

本模块将行为标签转换为模型训练所需的弱监督 target 向量。
仅用于训练阶段的 target 构建，不参与模型推理，不写入文件。

函数：
  label_to_micro_target  — 行为标签 → 微行为 target 向量
  build_micro_targets    — 行为序列 → 微行为 targets 列表
  build_semantic_targets — 微行为 targets → 语义行为 target
  build_state_target     — 行为序列 → 课堂状态 target
  build_trend_target     — 状态序列 → 趋势 target
"""
from __future__ import annotations

from collections import Counter

from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
)

# ======================================================================
# 内部常量：行为标签 → 微行为映射
# ======================================================================

# 每个行为标签对应的微行为索引集合（MICRO_ACTIONS 中的索引）
# 索引: 0=hand_on_desk, 1=head_up, 2=eyes_on_board, 3=eyes_on_desk,
#        4=pen_in_hand, 5=book_open, 6=hand_raise, 7=mouth_open,
#        8=body_lean_forward, 9=body_lean_back, 10=eye_contact,
#        11=nodding, 12=body_turn, 13=standing_up
_LABEL_MICRO_MAP: dict[str, set[int]] = {
    'read':           {0, 1, 2, 5, 8},   # 手放桌上、抬头、目视黑板、书本打开、身体前倾
    'write':          {0, 3, 4, 5},       # 手放桌上、目视桌面、握笔、书本打开
    'lookup':         {1, 2},             # 抬头、目视黑板
    'raise_hand':     {1, 6, 8},          # 抬头、举手、身体前倾
    'turn_head':      {1, 12},            # 抬头、身体转向
    'stand':          {1, 13},            # 抬头、站起
    'discuss':        {1, 7, 10},         # 抬头、张嘴、眼神交流
    'sleep':          {3, 9},             # 目视桌面、身体后仰
    'phone':          {0, 3},             # 手放桌上、目视桌面
    'head_down':      {3, 8},             # 目视桌面、身体前倾
    'drinking':       {0, 7},             # 手放桌上、张嘴
    'lecture':        {1, 7, 10, 13},     # 抬头、张嘴、眼神交流、站起
    'play_phone':     {0, 3},             # 手放桌上、目视桌面
    'sleeping':       {3, 9},             # 目视桌面、身体后仰
    'talking':        {1, 7, 10},         # 抬头、张嘴、眼神交流
    'watch_computer': {0, 1, 3},          # 手放桌上、抬头、目视桌面
    'writing':        {0, 3, 4, 5},       # 手放桌上、目视桌面、握笔、书本打开
}

# 语义行为 ← 微行为聚合映射
# 每个语义行为由一组微行为的均值计算得到
_SEMANTIC_MICRO_MAP: dict[int, list[int]] = {
    0: [1, 2, 8, 10, 11],  # attentive: head_up, eyes_on_board, body_lean_forward, eye_contact, nodding
    1: [12],                # distracted: body_turn
    2: [3, 9],              # fatigued: eyes_on_desk, body_lean_back
    3: [7, 10, 11],         # engaged_discussion: mouth_open, eye_contact, nodding
    4: [0, 5],              # passive: hand_on_desk, book_open
}

# 行为标签 → 课堂状态（与 proxy_head.py 保持一致）
_BEHAVIOR_STATE_MAP: dict[str, str] = {
    'read':       'active_engaged',
    'write':      'active_engaged',
    'raise_hand': 'active_engaged',
    'discuss':    'active_engaged',
    'lecture':    'active_engaged',
    'talking':    'active_engaged',
    'writing':    'active_engaged',
    'lookup':     'passive_engaged',
    'watch_computer': 'passive_engaged',
    'drinking':   'passive_engaged',
    'turn_head':  'suspected_distracted',
    'phone':      'suspected_distracted',
    'play_phone': 'suspected_distracted',
    'sleep':      'suspected_fatigued',
    'head_down':  'suspected_fatigued',
    'stand':      'suspected_fatigued',
    'sleeping':   'suspected_fatigued',
}

# 趋势判定阈值：前后半段状态均值差异小于此值视为稳定
_STABLE_THRESHOLD: float = 0.3


def label_to_micro_target(label: str) -> list[float]:
    """将行为标签映射为微行为 target 向量。

    Args:
        label: 行为标签（如 'write', 'sleep' 等）

    Returns:
        长度为 len(MICRO_ACTIONS) 的二值向量，1.0 表示该微行为存在
    """
    n = len(MICRO_ACTIONS)
    indices = _LABEL_MICRO_MAP.get(label)
    if indices is None:
        return [0.0] * n
    return [1.0 if i in indices else 0.0 for i in range(n)]


def build_micro_targets(actions: list[dict], window_seconds: float) -> list[list[float]]:
    """从行为序列构建微行为 targets。

    Args:
        actions: 行为事件列表，每项含 'label'(str) 和 'duration'(float, 秒)
        window_seconds: 时间窗长度（秒），当前未使用，保留接口一致性

    Returns:
        每个 action 对应一个微行为 target 向量
    """
    return [label_to_micro_target(a['label']) for a in actions]


def build_semantic_targets(micro_targets: list[list[float]]) -> list[float]:
    """从微行为 targets 聚合得到语义行为 target。

    对每个语义行为，取其对应微行为值的均值作为得分。

    Args:
        micro_targets: 微行为 target 向量列表

    Returns:
        长度为 len(SEMANTIC_BEHAVIORS) 的语义行为得分向量
    """
    n_semantic = len(SEMANTIC_BEHAVIORS)
    if not micro_targets:
        return [0.0] * n_semantic

    # 将多个微行为向量按位取均值
    n_micro = len(micro_targets[0])
    avg_micro = [0.0] * n_micro
    for mt in micro_targets:
        for j in range(n_micro):
            avg_micro[j] += mt[j]
    count = len(micro_targets)
    avg_micro = [v / count for v in avg_micro]

    # 按语义行为映射聚合
    result = [0.0] * n_semantic
    for sem_idx, micro_indices in _SEMANTIC_MICRO_MAP.items():
        values = [avg_micro[mi] for mi in micro_indices]
        result[sem_idx] = sum(values) / len(values) if values else 0.0

    return result


def build_state_target(actions: list[dict]) -> int:
    """从行为序列构建课堂状态 target。

    将每个行为标签映射为课堂状态，返回出现次数最多的状态索引。

    Args:
        actions: 行为事件列表，每项含 'label'(str)

    Returns:
        CLASSROOM_STATES 中的状态索引
    """
    if not actions:
        return 0  # 默认 active_engaged

    state_counter: Counter[str] = Counter()
    for a in actions:
        state = _BEHAVIOR_STATE_MAP.get(a['label'])
        if state is not None:
            state_counter[state] += 1

    if not state_counter:
        return 0

    most_common_state = state_counter.most_common(1)[0][0]
    return CLASSROOM_STATES.index(most_common_state)


def build_trend_target(state_sequence: list[int]) -> int:
    """从状态序列构建趋势 target。

    将序列分为前后两半，比较均值判断趋势：
      - 前半均值 > 后半均值 + 阈值 → improving（数值下降=状态改善）
      - 前半均值 < 后半均值 - 阈值 → declining（数值上升=状态恶化）
      - 否则 → stable

    Args:
        state_sequence: 课堂状态索引序列

    Returns:
        TRENDS 中的趋势索引: 0=improving, 1=stable, 2=declining
    """
    n = len(state_sequence)
    if n < 2:
        return 1  # 数据不足，视为稳定

    mid = n // 2
    first_half = state_sequence[:mid]
    second_half = state_sequence[mid:]

    avg_first = sum(first_half) / len(first_half)
    avg_second = sum(second_half) / len(second_half)

    diff = avg_first - avg_second  # 正值=前半状态更差（数值大）→ 后半改善

    if diff > _STABLE_THRESHOLD:
        return 0  # improving
    elif diff < -_STABLE_THRESHOLD:
        return 2  # declining
    else:
        return 1  # stable
