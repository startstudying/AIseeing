"""CSL-PMNet 数据集构建工具

本模块提供将行为 JSON 文件转换为训练数据集的功能：
  - actions_to_jsonl  — 从 actions JSON 目录生成 JSONL 训练文件
  - CSLDataset        — PyTorch Dataset，加载 JSONL 并返回 tensor dict
  - collate_csl_batch — 自定义 collate 函数，处理变长序列 padding

边界：
  - 只处理 actions（行为标签、时长、置信度）
  - 不处理图片、视频、姿态文件
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from models.model_outputs import (
    ACTION_LABELS,
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
)
from models.weak_micro_labels import (
    build_micro_targets,
    build_semantic_targets,
    build_state_target,
    build_trend_target,
    label_to_micro_target,
)

# 行为标签 → 整数 ID 映射
_LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(ACTION_LABELS)}


def _validate_action_labels(actions: list[dict], source: Path) -> None:
    for action in actions:
        label = str(action.get('label', ''))
        if label not in _LABEL_TO_ID:
            raise ValueError(f"unsupported action label {label!r} in {source}")


# ======================================================================
# JSONL 生成
# ======================================================================

def actions_to_jsonl(actions_dir: str, output_path: str) -> int:
    """从 actions JSON 目录生成 JSONL 训练文件。

    扫描 actions_dir 下所有 *.json 文件，每个文件视为一条样本，
    生成弱监督 target 后写入 JSONL。

    Args:
        actions_dir: 包含行为 JSON 文件的目录路径
        output_path: 输出 JSONL 文件路径

    Returns:
        处理的样本数量
    """
    actions_dir_path = Path(actions_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output.open('w', encoding='utf-8') as f:
        for json_path in sorted(actions_dir_path.glob('*.json')):
            actions = json.loads(json_path.read_text(encoding='utf-8'))
            if not isinstance(actions, list) or not actions:
                continue
            _validate_action_labels(actions, json_path)

            # 提取序列特征
            action_ids = [_LABEL_TO_ID[a['label']] for a in actions]
            durations = [float(a.get('duration', 0.0)) for a in actions]
            confidences = [float(a.get('confidence', 1.0)) for a in actions]

            # 生成弱监督 targets
            micro_targets = build_micro_targets(actions, window_seconds=0.0)
            semantic_target = build_semantic_targets(micro_targets)

            # 取序列中每个 action 的微行为向量均值作为样本级 micro_target
            n_micro = len(MICRO_ACTIONS)
            avg_micro = [0.0] * n_micro
            for mt in micro_targets:
                for j in range(n_micro):
                    avg_micro[j] += mt[j]
            count_mt = len(micro_targets) if micro_targets else 1
            avg_micro = [v / count_mt for v in avg_micro]

            # 生成 state 和 trend targets
            state_indices = []
            for a in actions:
                state_idx = build_state_target([a])
                state_indices.append(state_idx)
            state_target = build_state_target(actions)
            trend_target = build_trend_target(state_indices)

            record = {
                'action_ids': action_ids,
                'durations': durations,
                'confidences': confidences,
                'micro_target': avg_micro,
                'semantic_target': semantic_target,
                'state_target': state_target,
                'trend_target': trend_target,
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            count += 1

    return count


# ======================================================================
# PyTorch Dataset
# ======================================================================

class CSLDataset(Dataset):
    """CSL-PMNet 训练数据集。

    从 JSONL 文件加载样本，每条样本包含：
      - action_ids:    行为 ID 序列
      - durations:     时长序列
      - confidences:   置信度序列
      - micro_target:  微行为 target 向量
      - semantic_target: 语义行为 target 向量
      - state_target:  课堂状态 target（标量）
      - trend_target:  趋势 target（标量）
    """

    def __init__(self, jsonl_path: str) -> None:
        """初始化数据集。

        Args:
            jsonl_path: JSONL 文件路径
        """
        self._samples: list[dict] = []
        path = Path(jsonl_path)
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self._samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """获取单条样本的 tensor dict。

        Returns:
            包含以下字段的 dict：
              - action_ids:    LongTensor (seq_len,)
              - durations:     FloatTensor (seq_len,)
              - confidences:   FloatTensor (seq_len,)
              - micro_target:  FloatTensor (14,)
              - semantic_target: FloatTensor (5,)
              - state_target:  LongTensor ()
              - trend_target:  LongTensor ()
        """
        sample = self._samples[idx]
        return {
            'action_ids': torch.tensor(sample['action_ids'], dtype=torch.long),
            'durations': torch.tensor(sample['durations'], dtype=torch.float32),
            'confidences': torch.tensor(sample['confidences'], dtype=torch.float32),
            'micro_target': torch.tensor(sample['micro_target'], dtype=torch.float32),
            'semantic_target': torch.tensor(sample['semantic_target'], dtype=torch.float32),
            'state_target': torch.tensor(sample['state_target'], dtype=torch.long),
            'trend_target': torch.tensor(sample['trend_target'], dtype=torch.long),
        }


# ======================================================================
# Collate 函数
# ======================================================================

def collate_csl_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """将变长序列 padding 到批次内最大长度。

    序列字段（action_ids, durations, confidences）按最长序列 padding：
      - action_ids  padding 值为 0
      - durations   padding 值为 0.0
      - confidences padding 值为 0.0

    非序列字段（micro_target, semantic_target, state_target, trend_target）
    直接 stack。

    Args:
        batch: 样本列表，每个样本为 dict[str, Tensor]

    Returns:
        包含 padded 张量和 mask 的 dict：
          - action_ids:    (B, max_seq_len)
          - durations:     (B, max_seq_len)
          - confidences:   (B, max_seq_len)
          - mask:          BoolTensor (B, max_seq_len)，True 表示有效位置
          - micro_target:  (B, 14)
          - semantic_target: (B, 5)
          - state_target:  (B,)
          - trend_target:  (B,)
    """
    # 序列字段：使用 pad_sequence 自动 padding
    action_ids = torch.nn.utils.rnn.pad_sequence(
        [s['action_ids'] for s in batch],
        batch_first=True,
        padding_value=0,
    )
    durations = torch.nn.utils.rnn.pad_sequence(
        [s['durations'] for s in batch],
        batch_first=True,
        padding_value=0.0,
    )
    confidences = torch.nn.utils.rnn.pad_sequence(
        [s['confidences'] for s in batch],
        batch_first=True,
        padding_value=0.0,
    )

    # 构建 mask：有效位置为 True，padding 位置为 False
    max_len = action_ids.size(1)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, s in enumerate(batch):
        seq_len = s['action_ids'].size(0)
        mask[i, :seq_len] = True

    # 非序列字段：直接 stack
    micro_target = torch.stack([s['micro_target'] for s in batch])
    semantic_target = torch.stack([s['semantic_target'] for s in batch])
    state_target = torch.stack([s['state_target'] for s in batch])
    trend_target = torch.stack([s['trend_target'] for s in batch])

    return {
        'action_ids': action_ids,
        'durations': durations,
        'confidences': confidences,
        'mask': mask,
        'micro_target': micro_target,
        'semantic_target': semantic_target,
        'state_target': state_target,
        'trend_target': trend_target,
    }
