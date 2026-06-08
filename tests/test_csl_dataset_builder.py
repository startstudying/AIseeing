"""测试：CSL-PMNet 数据集构建工具

覆盖场景：
  - CSLDataset 从 JSONL 加载样本
  - CSLDataset 返回正确的 tensor 类型和形状
  - collate_csl_batch 将变长序列 padding 到最大长度
  - collate_csl_batch 生成正确的 mask
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from models.model_outputs import MICRO_ACTIONS, SEMANTIC_BEHAVIORS
from tools.build_csl_pmnet_dataset import CSLDataset, actions_to_jsonl, collate_csl_batch


# ======================================================================
# 测试 fixtures
# ======================================================================

def _make_sample(seq_len: int = 3) -> dict:
    """生成一条测试样本。"""
    return {
        'action_ids': list(range(seq_len)),
        'durations': [1.0 * i for i in range(seq_len)],
        'confidences': [0.9] * seq_len,
        'micro_target': [0.5] * len(MICRO_ACTIONS),
        'semantic_target': [0.3] * len(SEMANTIC_BEHAVIORS),
        'state_target': 0,
        'trend_target': 1,
    }


def _write_jsonl(path: Path, samples: list[dict]) -> None:
    """将样本列表写入 JSONL 文件。"""
    with path.open('w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')


def test_actions_to_jsonl_rejects_unknown_training_labels(tmp_path: Path) -> None:
    actions_dir = tmp_path / "actions"
    actions_dir.mkdir()
    (actions_dir / "bad.json").write_text(
        json.dumps([{"label": "not_a_detector_label", "duration": 1.0}], ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        actions_to_jsonl(str(actions_dir), str(tmp_path / "out.jsonl"))
    except ValueError as exc:
        assert "unsupported action label" in str(exc)
    else:
        raise AssertionError("expected unknown training label to raise ValueError")


# ======================================================================
# CSLDataset 测试
# ======================================================================

def test_csl_dataset_loads_jsonl() -> None:
    """CSLDataset 应正确加载 JSONL 文件并返回预期长度"""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / 'test.jsonl'
        samples = [_make_sample(3), _make_sample(5), _make_sample(2)]
        _write_jsonl(jsonl_path, samples)

        dataset = CSLDataset(str(jsonl_path))
        assert len(dataset) == 3


def test_csl_dataset_returns_tensors() -> None:
    """CSLDataset 返回的样本应包含正确类型和形状的 tensor"""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / 'test.jsonl'
        samples = [_make_sample(4)]
        _write_jsonl(jsonl_path, samples)

        dataset = CSLDataset(str(jsonl_path))
        item = dataset[0]

        # 验证 tensor 类型
        assert isinstance(item['action_ids'], torch.Tensor)
        assert isinstance(item['durations'], torch.Tensor)
        assert isinstance(item['confidences'], torch.Tensor)
        assert isinstance(item['micro_target'], torch.Tensor)
        assert isinstance(item['semantic_target'], torch.Tensor)
        assert isinstance(item['state_target'], torch.Tensor)
        assert isinstance(item['trend_target'], torch.Tensor)

        # 验证 dtype
        assert item['action_ids'].dtype == torch.long
        assert item['durations'].dtype == torch.float32
        assert item['confidences'].dtype == torch.float32
        assert item['micro_target'].dtype == torch.float32
        assert item['semantic_target'].dtype == torch.float32
        assert item['state_target'].dtype == torch.long
        assert item['trend_target'].dtype == torch.long

        # 验证形状
        assert item['action_ids'].shape == (4,)
        assert item['durations'].shape == (4,)
        assert item['confidences'].shape == (4,)
        assert item['micro_target'].shape == (len(MICRO_ACTIONS),)
        assert item['semantic_target'].shape == (len(SEMANTIC_BEHAVIORS),)
        assert item['state_target'].shape == ()
        assert item['trend_target'].shape == ()


# ======================================================================
# collate_csl_batch 测试
# ======================================================================

def test_collate_csl_batch_pads() -> None:
    """collate_csl_batch 应将变长序列 padding 到批次内最大长度"""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / 'test.jsonl'
        # 三个样本：长度分别为 2, 5, 3
        samples = [_make_sample(2), _make_sample(5), _make_sample(3)]
        _write_jsonl(jsonl_path, samples)

        dataset = CSLDataset(str(jsonl_path))
        batch = [dataset[0], dataset[1], dataset[2]]
        result = collate_csl_batch(batch)

        max_len = 5  # 批次内最大长度

        # 序列字段应 padding 到 max_len
        assert result['action_ids'].shape == (3, max_len)
        assert result['durations'].shape == (3, max_len)
        assert result['confidences'].shape == (3, max_len)

        # 非序列字段应直接 stack
        assert result['micro_target'].shape == (3, len(MICRO_ACTIONS))
        assert result['semantic_target'].shape == (3, len(SEMANTIC_BEHAVIORS))
        assert result['state_target'].shape == (3,)
        assert result['trend_target'].shape == (3,)


def test_collate_csl_batch_mask() -> None:
    """collate_csl_batch 的 mask 应在有效位置为 True，padding 位置为 False"""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / 'test.jsonl'
        # 两个样本：长度分别为 2, 4
        samples = [_make_sample(2), _make_sample(4)]
        _write_jsonl(jsonl_path, samples)

        dataset = CSLDataset(str(jsonl_path))
        batch = [dataset[0], dataset[1]]
        result = collate_csl_batch(batch)

        mask = result['mask']
        assert mask.dtype == torch.bool
        assert mask.shape == (2, 4)

        # 样本 0：前 2 个位置有效，后 2 个为 padding
        assert mask[0].tolist() == [True, True, False, False]
        # 样本 1：全部 4 个位置有效
        assert mask[1].tolist() == [True, True, True, True]
