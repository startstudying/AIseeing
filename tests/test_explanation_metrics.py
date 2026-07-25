"""可解释性指标测试"""
from __future__ import annotations

from experiments.explanation.metrics import (
    _actions_from_sample,
    aggregate_consistency,
    aggregate_fidelity,
    compute_consistency,
    compute_fidelity,
)
from models.csl_pmnet import CSLPMNet
from models.model_outputs import ACTION_LABELS


def _sample(action_ids: list[int]) -> dict:
    return {
        "action_ids": action_ids,
        "durations": [1.0] * len(action_ids),
        "confidences": [0.9] * len(action_ids),
    }


def _small_model() -> CSLPMNet:
    return CSLPMNet(embed_dim=32, hidden_dim=32, dropout=0.0)


def test_actions_from_sample_restores_labels() -> None:
    sample = _sample([0, 1, 0])  # read, write, read
    actions = _actions_from_sample(sample)

    assert len(actions) == 3
    assert actions[0]["label"] == ACTION_LABELS[0]
    assert actions[1]["label"] == ACTION_LABELS[1]
    assert all("duration" in a and "confidence" in a for a in actions)


def test_compute_fidelity_returns_per_label_flip_rate() -> None:
    model = _small_model()
    samples = [
        _sample([0, 0, 1]),  # read, read, write
        _sample([0, 1, 1]),
    ]

    fidelity = compute_fidelity(model, samples, window_seconds=20.0)

    assert isinstance(fidelity, dict)
    # read 和 write 都出现在样本中
    assert "read" in fidelity
    assert "write" in fidelity
    for label, st in fidelity.items():
        assert 0.0 <= st["flip_rate"] <= 1.0
        assert st["n_samples"] >= 1


def test_compute_consistency_returns_per_pattern_score() -> None:
    model = _small_model()
    samples = [_sample([0, 0, 0]), _sample([0, 0, 1]), _sample([1, 1, 1])]

    consistency = compute_consistency(model, samples)

    assert isinstance(consistency, dict)
    for pattern, score in consistency.items():
        assert 0.0 <= score <= 1.0


def test_aggregate_fidelity_produces_mean() -> None:
    fidelity = {
        "read": {"flip_rate": 0.5, "n_samples": 10},
        "write": {"flip_rate": 0.2, "n_samples": 5},
    }
    agg = aggregate_fidelity(fidelity)

    # (0.5*10 + 0.2*5) / 15 = 6/15 = 0.4
    assert agg["mean_flip_rate"] == 0.4
    assert agg["total_covered"] == 15


def test_aggregate_consistency_produces_mean() -> None:
    consistency = {"read": 0.9, "write": 0.7}
    agg = aggregate_consistency(consistency)

    assert agg["mean_consistency"] == 0.8
    assert agg["n_patterns"] == 2


def test_fidelity_with_real_baseline_checkpoint() -> None:
    """回归:用冻结的 baseline checkpoint 跑 fidelity,确认不报错"""
    from pathlib import Path

    ckpt = Path("runs/baseline_v2_1/best.pt")
    if not ckpt.exists():
        return  # 无 checkpoint 时跳过,不强制

    from tools.fuse_yolo_csl_pmnet import load_csl_model

    model = load_csl_model(ckpt, device="cpu")
    samples = [
        _sample([0, 0, 1, 2]),
        _sample([3, 3, 4]),
        _sample([0, 1, 1, 2, 2]),
    ]
    fidelity = compute_fidelity(model, samples)
    assert len(fidelity) >= 1
    agg = aggregate_fidelity(fidelity)
    assert 0.0 <= agg["mean_flip_rate"] <= 1.0
