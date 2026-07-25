"""可解释性量化指标:fidelity 与 consistency

fidelity:移除某类行为后,状态预测的翻转率。
  高 fidelity => 该行为对决策重要(解释可依赖)。
  对每个样本,逐个 label 移除其所有出现,重跑 predict,记录 state 是否翻转。

consistency:同一学生在相似行为模式(同 dominant label)下,状态预测的稳定性。
  用 1 - 状态熵 衡量,越高越稳定。

这两个指标是论文"可解释"卖点的量化,不依赖标签,只看模型自身决策行为。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from models.csl_pmnet import CSLPMNet
from models.model_outputs import ACTION_LABELS


def _actions_from_sample(sample: dict[str, Any]) -> list[dict[str, float | str]]:
    """把 CSLDataset 的 tensor-ready 样本还原为 predict() 接受的 actions 列表"""
    action_ids = sample.get("action_ids", [])
    durations = sample.get("durations", [])
    confidences = sample.get("confidences", [])
    actions: list[dict[str, float | str]] = []
    for i, aid in enumerate(action_ids):
        idx = int(aid)
        if idx < 0 or idx >= len(ACTION_LABELS):
            continue
        actions.append(
            {
                "label": ACTION_LABELS[idx],
                "duration": float(durations[i]) if i < len(durations) else 0.0,
                "confidence": float(confidences[i]) if i < len(confidences) else 1.0,
            }
        )
    return actions


def compute_fidelity(
    model: CSLPMNet,
    samples: list[dict[str, Any]],
    window_seconds: float = 20.0,
) -> dict[str, dict[str, float]]:
    """逐 label 计算移除后翻转率

    返回 {label: {"flip_rate": float, "n_samples": int}}
    只统计含该 label 的样本(移除才有意义)。
    """
    per_label_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"flips": 0, "covered": 0}
    )

    for sample in samples:
        actions = _actions_from_sample(sample)
        if not actions:
            continue
        base_state = model.predict(actions, window_seconds=window_seconds).state

        labels_present = {a["label"] for a in actions}
        for label in labels_present:
            ablated = [a for a in actions if a["label"] != label]
            if not ablated:
                # 移除后空,仍跑 predict(模型有空 mask 语义)
                new_state = model.predict([], window_seconds=window_seconds).state
            else:
                new_state = model.predict(ablated, window_seconds=window_seconds).state

            per_label_stats[label]["covered"] += 1
            if new_state != base_state:
                per_label_stats[label]["flips"] += 1

    result: dict[str, dict[str, float]] = {}
    for label, st in per_label_stats.items():
        covered = st["covered"]
        result[label] = {
            "flip_rate": round(st["flips"] / covered, 4) if covered else 0.0,
            "n_samples": covered,
        }
    return result


def compute_consistency(
    model: CSLPMNet,
    samples: list[dict[str, Any]],
    window_seconds: float = 20.0,
) -> dict[str, float]:
    """按 dominant label 分组,计算组内状态预测的稳定性

    consistency = 1 - normalized_entropy(state_distribution)
    高 => 同模式下的预测稳定(解释一致)
    """
    by_pattern: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        actions = _actions_from_sample(sample)
        if not actions:
            continue
        label_counts = Counter(a["label"] for a in actions)
        dominant = label_counts.most_common(1)[0][0]
        state = model.predict(actions, window_seconds=window_seconds).state
        by_pattern[dominant].append(state)

    consistencies: dict[str, float] = {}
    for pattern, states in by_pattern.items():
        n = len(states)
        if n == 0:
            continue
        counts = Counter(states)
        entropy = 0.0
        for c in counts.values():
            p = c / n
            entropy -= p * math.log2(p) if p > 0 else 0.0
        # 归一化到 [0,1]:除以 log2(可能状态数),这里用 4 个课堂状态
        max_entropy = math.log2(4)
        consistencies[pattern] = round(1.0 - entropy / max_entropy, 4) if max_entropy else 0.0
    return consistencies


def aggregate_fidelity(fidelity: dict[str, dict[str, float]]) -> dict[str, float]:
    """汇总 fidelity 为单一均值(按样本数加权)"""
    total_flips = 0
    total_covered = 0
    for st in fidelity.values():
        total_flips += st["flip_rate"] * st["n_samples"]
        total_covered += st["n_samples"]
    return {
        "mean_flip_rate": round(total_flips / total_covered, 4) if total_covered else 0.0,
        "total_covered": total_covered,
    }


def aggregate_consistency(consistency: dict[str, float]) -> dict[str, float]:
    """汇总 consistency 为单一均值"""
    if not consistency:
        return {"mean_consistency": 0.0, "n_patterns": 0}
    vals = list(consistency.values())
    return {
        "mean_consistency": round(sum(vals) / len(vals), 4),
        "n_patterns": len(vals),
    }
