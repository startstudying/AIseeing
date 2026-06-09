"""评估脚本辅助函数测试"""
from __future__ import annotations

from evaluate_csl_pmnet import (
    _binarize_multilabel_targets,
    _binarize_semantic_targets,
    _macro_f1_multilabel,
)


def test_binarize_semantic_targets_uses_threshold() -> None:
    """二值化应使用 0.5 阈值"""
    labels = _binarize_semantic_targets([[0.0, 0.49, 0.5, 0.8]], threshold=0.5)
    assert labels == [[0, 0, 1, 1]]


def test_binarize_multilabel_targets_uses_threshold() -> None:
    """多标签软 target 二值化应使用阈值，而不是 int() 截断。"""
    labels = _binarize_multilabel_targets([[0.0, 0.49, 0.5, 0.8]], threshold=0.5)
    assert labels == [[0, 0, 1, 1]]


def test_macro_f1_multilabel_perfect_prediction() -> None:
    """完美预测应返回 F1=1.0"""
    y_true = [[1, 0, 1], [0, 1, 0]]
    y_pred = [[1, 0, 1], [0, 1, 0]]
    assert _macro_f1_multilabel(y_true, y_pred) == 1.0
