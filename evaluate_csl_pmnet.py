"""CSL-PMNet 评估脚本

加载训练好的 checkpoint，在 JSONL 数据集上评估模型性能。

输出指标：
  - state_accuracy:     课堂状态分类准确率
  - micro_macro_f1:     微行为多标签 macro F1（阈值 0.5）
  - semantic_macro_f1:  语义行为多标签 macro F1（阈值 0.5）
  - trend_accuracy:     趋势分类准确率

输出文件：
  - JSON 评估报告（包含指标汇总 + 逐样本预测）

边界：
  - 不做可视化
  - 不生成比赛报告

使用示例：
    python evaluate_csl_pmnet.py \
        --checkpoint runs/csl_pmnet/best.pt \
        --data-jsonl data/csl_val.jsonl \
        --output-json runs/csl_pmnet/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.csl_pmnet import CSLPMNet
from models.model_outputs import (
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)
from tools.build_csl_pmnet_dataset import CSLDataset, collate_csl_batch


# ======================================================================
# CLI 参数
# ======================================================================

def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CSL-PMNet 模型评估')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型 checkpoint 路径（best.pt）')
    parser.add_argument('--data-jsonl', type=str, required=True,
                        help='评估数据集 JSONL 文件路径')
    parser.add_argument('--output-json', type=str, default='eval_report.json',
                        help='评估报告输出路径（JSON）')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='评估批大小')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='设备选择：auto / cpu / cuda')
    return parser.parse_args()


# ======================================================================
# 指标计算
# ======================================================================

_MODEL_INPUT_KEYS = ('action_ids', 'durations', 'confidences', 'mask')


def _binarize_semantic_targets(values: list[list[float]], threshold: float = 0.5) -> list[list[int]]:
    """将连续值语义 target 二值化。"""
    return _binarize_multilabel_targets(values, threshold=threshold)


def _binarize_multilabel_targets(values: list[list[float]], threshold: float = 0.5) -> list[list[int]]:
    """将连续值多标签 target 按阈值二值化。"""
    return [[1 if v >= threshold else 0 for v in row] for row in values]


def _macro_f1_multilabel(y_true: list[list[int]], y_pred: list[list[int]]) -> float:
    """计算多标签 macro F1（逐标签计算再取均值）。"""
    if not y_true:
        return 0.0
    n_labels = len(y_true[0])
    scores: list[float] = []
    for i in range(n_labels):
        tp = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 1 and label[i] == 1)
        fp = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 1 and label[i] == 0)
        fn = sum(1 for pred, label in zip(y_pred, y_true) if pred[i] == 0 and label[i] == 1)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return round(sum(scores) / n_labels, 6) if n_labels else 0.0


def _try_sklearn() -> bool:
    """检查 sklearn 是否可用"""
    try:
        import sklearn.metrics  # noqa: F401
        return True
    except ImportError:
        return False


def evaluate(
    model: CSLPMNet,
    dataloader: DataLoader,
    device: str,
) -> dict:
    """在数据集上评估模型，返回指标和逐样本预测。

    Args:
        model:      已加载权重的 CSL-PMNet 模型
        dataloader: 评估数据加载器
        device:     计算设备

    Returns:
        包含指标汇总和逐样本预测的字典
    """
    model.eval()

    # 收集所有预测和标签
    all_state_preds: list[int] = []
    all_state_labels: list[int] = []
    all_micro_preds: list[list[int]] = []
    all_micro_labels: list[list[int]] = []
    all_semantic_preds: list[list[int]] = []
    all_semantic_labels: list[list[int]] = []
    all_trend_preds: list[int] = []
    all_trend_labels: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            # 分离模型输入
            model_input = {k: batch[k].to(device) for k in _MODEL_INPUT_KEYS}
            outputs = model(model_input)

            # --- state: argmax ---
            state_pred = outputs.state_logits.argmax(dim=-1).cpu().tolist()
            state_label = batch['state_target'].tolist()
            all_state_preds.extend(state_pred)
            all_state_labels.extend(state_label)

            # --- micro: sigmoid > 0.5 (multi-label) ---
            micro_prob = torch.sigmoid(outputs.micro_logits).cpu()
            micro_pred = (micro_prob > 0.5).int().tolist()
            micro_label = _binarize_multilabel_targets(batch['micro_target'].tolist())
            all_micro_preds.extend(micro_pred)
            all_micro_labels.extend(micro_label)

            # --- semantic: sigmoid multi-label (与 BCE 训练一致) ---
            semantic_prob = torch.sigmoid(outputs.semantic_logits).cpu()
            semantic_pred_multi = (semantic_prob >= 0.5).int().tolist()
            semantic_label_multi = (batch['semantic_target'] >= 0.5).int().tolist()
            all_semantic_preds.extend(semantic_pred_multi)
            all_semantic_labels.extend(semantic_label_multi)

            # --- trend: argmax ---
            trend_pred = outputs.trend_logits.argmax(dim=-1).cpu().tolist()
            trend_label = batch['trend_target'].tolist()
            all_trend_preds.extend(trend_pred)
            all_trend_labels.extend(trend_label)

    total = len(all_state_labels)

    # --- state accuracy ---
    state_correct = sum(p == l for p, l in zip(all_state_preds, all_state_labels))
    state_accuracy = state_correct / total if total > 0 else 0.0

    # --- trend accuracy ---
    trend_correct = sum(p == l for p, l in zip(all_trend_preds, all_trend_labels))
    trend_accuracy = trend_correct / total if total > 0 else 0.0

    # --- micro macro F1 (multi-label, threshold 0.5) ---
    use_sklearn = _try_sklearn()
    if use_sklearn:
        from sklearn.metrics import f1_score
        micro_macro_f1 = float(f1_score(
            all_micro_labels, all_micro_preds,
            average='macro', zero_division=0,
        ))
    else:
        # 手动计算 macro F1：逐标签计算再取均值
        n_micro = len(MICRO_ACTIONS)
        f1_per_label: list[float] = []
        for i in range(n_micro):
            tp = sum(1 for pl, ll in zip(all_micro_preds, all_micro_labels)
                     if pl[i] == 1 and ll[i] == 1)
            fp = sum(1 for pl, ll in zip(all_micro_preds, all_micro_labels)
                     if pl[i] == 1 and ll[i] == 0)
            fn = sum(1 for pl, ll in zip(all_micro_preds, all_micro_labels)
                     if pl[i] == 0 and ll[i] == 1)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)
            f1_per_label.append(f1)
        micro_macro_f1 = sum(f1_per_label) / n_micro if n_micro > 0 else 0.0

    # --- semantic macro F1 (multi-label) ---
    semantic_macro_f1 = _macro_f1_multilabel(all_semantic_labels, all_semantic_preds)

    # --- 构建逐样本预测列表 ---
    per_sample: list[dict] = []
    for i in range(total):
        per_sample.append({
            'index': i,
            'state_pred': CLASSROOM_STATES[all_state_preds[i]],
            'state_label': CLASSROOM_STATES[all_state_labels[i]],
            'micro_pred': [MICRO_ACTIONS[j] for j, v in enumerate(all_micro_preds[i]) if v == 1],
            'micro_label': [MICRO_ACTIONS[j] for j, v in enumerate(all_micro_labels[i]) if v == 1],
            'semantic_pred': [
                SEMANTIC_BEHAVIORS[j]
                for j, v in enumerate(all_semantic_preds[i])
                if v == 1
            ],
            'semantic_label': [
                SEMANTIC_BEHAVIORS[j]
                for j, v in enumerate(all_semantic_labels[i])
                if v == 1
            ],
            'trend_pred': TRENDS[all_trend_preds[i]],
            'trend_label': TRENDS[all_trend_labels[i]],
        })

    # --- 指标汇总 ---
    metrics: dict[str, float] = {
        'state_accuracy': round(state_accuracy, 6),
        'micro_macro_f1': round(micro_macro_f1, 6),
        'semantic_macro_f1': round(semantic_macro_f1, 6),
        'trend_accuracy': round(trend_accuracy, 6),
    }

    return {
        'metrics': metrics,
        'num_samples': total,
        'per_sample_predictions': per_sample,
    }


# ======================================================================
# 主函数
# ======================================================================

def main() -> None:
    """评估主入口"""
    args = parse_args()

    # ---- 设备选择 ----
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print(f'[evaluate_csl_pmnet] 设备: {device}')

    # ---- 加载 checkpoint ----
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f'[evaluate_csl_pmnet] checkpoint 不存在: {checkpoint_path}',
              file=sys.stderr)
        raise SystemExit(1)

    print(f'[evaluate_csl_pmnet] 加载 checkpoint: {checkpoint_path}')
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    # 从训练参数中提取模型构造参数
    train_args = checkpoint.get('args', {})
    model_kwargs: dict = {}
    for key in ('embed_dim', 'hidden_dim', 'dropout', 'temporal_type'):
        if key in train_args:
            model_kwargs[key] = train_args[key]

    model = CSLPMNet(**model_kwargs).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f'[evaluate_csl_pmnet] 模型参数: {model_kwargs}')

    # ---- 加载数据集 ----
    data_jsonl = Path(args.data_jsonl)
    if not data_jsonl.exists():
        print(f'[evaluate_csl_pmnet] 数据集不存在: {data_jsonl}',
              file=sys.stderr)
        raise SystemExit(1)

    dataset = CSLDataset(str(data_jsonl))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_csl_batch,
        drop_last=False,
    )

    print(f'[evaluate_csl_pmnet] 评估样本数: {len(dataset)}')

    # ---- 评估 ----
    results = evaluate(model, dataloader, device)

    # ---- 打印指标 ----
    metrics = results['metrics']
    print(f'[evaluate_csl_pmnet] state_accuracy:     {metrics["state_accuracy"]:.4f}')
    print(f'[evaluate_csl_pmnet] micro_macro_f1:     {metrics["micro_macro_f1"]:.4f}')
    print(f'[evaluate_csl_pmnet] semantic_macro_f1:  {metrics["semantic_macro_f1"]:.4f}')
    print(f'[evaluate_csl_pmnet] trend_accuracy:     {metrics["trend_accuracy"]:.4f}')

    # ---- 保存 JSON 报告 ----
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'checkpoint': str(checkpoint_path),
        'data_jsonl': str(data_jsonl),
        'device': device,
        'num_samples': results['num_samples'],
        'metrics': results['metrics'],
        'per_sample_predictions': results['per_sample_predictions'],
    }

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(f'[evaluate_csl_pmnet] 评估报告已保存 -> {output_path}')


if __name__ == '__main__':
    main()
