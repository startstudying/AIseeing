"""CSL-PMNet 训练脚本

使用 JSONL 数据集训练 CSL-PMNet 多任务模型。

功能：
  - 支持 train/val JSONL 数据集
  - 支持 CPU/GPU 自动选择
  - 固定随机种子（torch / numpy / random）
  - 保存 best.pt（最优模型 checkpoint）
  - 保存 history.json（训练历史）
  - 保存 train_args.json（训练参数）

边界：
  - 只训练 CSL-PMNet
  - 不训练 YOLO
  - 不训练姿态模型

使用示例：
    python train_csl_pmnet.py \
        --train-jsonl data/csl_train.jsonl \
        --val-jsonl data/csl_val.jsonl \
        --output-dir runs/csl_pmnet \
        --epochs 50 --batch-size 16 --lr 1e-3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from models.csl_losses import CSLPMNetLoss
from models.csl_pmnet import CSLPMNet
from tools.build_csl_pmnet_dataset import CSLDataset, collate_csl_batch


# ======================================================================
# 工具函数
# ======================================================================

def set_seed(seed: int) -> None:
    """固定所有随机种子，保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CSL-PMNet 多任务模型训练')
    parser.add_argument('--train-jsonl', type=str, required=True,
                        help='训练集 JSONL 文件路径')
    parser.add_argument('--val-jsonl', type=str, default='',
                        help='验证集 JSONL 文件路径（可选）')
    parser.add_argument('--output-dir', type=str, default='runs/csl_pmnet',
                        help='输出目录（checkpoint、历史记录）')
    parser.add_argument('--embed-dim', type=int, default=128,
                        help='嵌入维度')
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='隐藏维度')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout 概率')
    parser.add_argument('--temporal-type', type=str, default='gru',
                        choices=['gru', 'transformer'],
                        help='时序编码器类型(gru / transformer),Phase 2 ablation')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='学习率')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='批大小')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='设备选择：auto / cpu / cuda')
    parser.add_argument('--patience', type=int, default=0,
                        help='Early stopping patience; 0 disables early stopping')
    parser.add_argument('--min-delta', type=float, default=0.0,
                        help='Minimum loss improvement required by early stopping')
    parser.add_argument('--save-last', action='store_true',
                        help='Save last.pt after each epoch')
    parser.add_argument('--resume-checkpoint', type=str, default='',
                        help='Optional CSL-PMNet checkpoint to initialize weights from')
    return parser.parse_args()


# ======================================================================
# 训练与验证
# ======================================================================

# 模型输入字段（不含 target）
_MODEL_INPUT_KEYS = ('action_ids', 'durations', 'confidences', 'mask')
# 训练目标字段
_TARGET_KEYS = ('state_target', 'micro_target', 'semantic_target', 'trend_target')


@dataclass
class EarlyStopping:
    """Small validation-loss early stopping helper."""

    patience: int = 0
    min_delta: float = 0.0
    best_loss: float | None = None
    bad_epochs: int = 0
    should_stop: bool = False

    def update(self, loss: float) -> bool:
        """Update state and return True when training should stop."""
        if self.patience <= 0:
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss = loss
            return False

        if self.best_loss is None or loss < (self.best_loss - self.min_delta):
            self.best_loss = loss
            self.bad_epochs = 0
            self.should_stop = False
            return False

        self.bad_epochs += 1
        self.should_stop = self.bad_epochs >= self.patience
        return self.should_stop


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    args: argparse.Namespace,
    epoch: int,
) -> None:
    """Save a training checkpoint with model weights and CLI args."""
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': vars(args),
        'epoch': epoch,
    }, path)


def _load_resume_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    device: str,
) -> dict:
    """Load model weights from a CSL-PMNet checkpoint and return metadata."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        metadata = {key: value for key, value in checkpoint.items() if key != 'model_state_dict'}
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        metadata = {}
    else:
        raise ValueError(f"unsupported checkpoint format: {checkpoint_path}")

    model.load_state_dict(state_dict)
    return metadata


def _split_batch(batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """将 collate 输出拆分为模型输入和训练目标"""
    model_input = {k: batch[k] for k in _MODEL_INPUT_KEYS}
    targets = {k: batch[k] for k in _TARGET_KEYS}
    return model_input, targets


def train_one_epoch(
    model: nn.Module,
    loss_fn: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """训练一个 epoch

    Args:
        model:      CSL-PMNet 模型
        loss_fn:    多任务损失函数
        dataloader: 训练数据加载器
        optimizer:  优化器
        device:     设备（cpu / cuda）

    Returns:
        平均训练损失
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        # 将数据移到目标设备
        model_input, targets = _split_batch(batch)
        model_input = {k: v.to(device) for k, v in model_input.items()}
        targets = {k: v.to(device) for k, v in targets.items()}

        # 前向传播
        outputs = model(model_input)
        loss, _ = loss_fn(outputs, targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate(
    model: nn.Module,
    loss_fn: nn.Module,
    dataloader: DataLoader,
    device: str,
) -> float:
    """验证模型

    Args:
        model:      CSL-PMNet 模型
        loss_fn:    多任务损失函数
        dataloader: 验证数据加载器
        device:     设备（cpu / cuda）

    Returns:
        平均验证损失
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            model_input, targets = _split_batch(batch)
            model_input = {k: v.to(device) for k, v in model_input.items()}
            targets = {k: v.to(device) for k, v in targets.items()}

            outputs = model(model_input)
            loss, _ = loss_fn(outputs, targets)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


# ======================================================================
# 主函数
# ======================================================================

def main() -> None:
    """训练主入口"""
    args = parse_args()

    # ---- 固定随机种子 ----
    set_seed(args.seed)

    # ---- 设备选择 ----
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print(f'[train_csl_pmnet] 设备: {device}')
    print(f'[train_csl_pmnet] 种子: {args.seed}')

    # ---- 输出目录 ----
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 加载数据集 ----
    train_jsonl = Path(args.train_jsonl)
    if not train_jsonl.exists():
        print(f'[train_csl_pmnet] 训练集不存在: {train_jsonl}', file=sys.stderr)
        raise SystemExit(1)

    train_dataset = CSLDataset(str(train_jsonl))
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_csl_batch,
        drop_last=False,
    )

    val_loader: DataLoader | None = None
    if args.val_jsonl:
        val_jsonl = Path(args.val_jsonl)
        if val_jsonl.exists():
            val_dataset = CSLDataset(str(val_jsonl))
            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collate_csl_batch,
                drop_last=False,
            )
        else:
            print(f'[train_csl_pmnet] 验证集不存在，跳过: {val_jsonl}', file=sys.stderr)

    print(f'[train_csl_pmnet] 训练样本数: {len(train_dataset)}')
    if val_loader is not None:
        print(f'[train_csl_pmnet] 验证样本数: {len(val_loader.dataset)}')

    # ---- 创建模型和损失 ----
    model = CSLPMNet(
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        temporal_type=args.temporal_type,
    ).to(device)
    if args.resume_checkpoint:
        resume_path = Path(args.resume_checkpoint)
        try:
            resume_metadata = _load_resume_checkpoint(model, resume_path, device)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f'[train_csl_pmnet] 加载 resume checkpoint 失败: {exc}', file=sys.stderr)
            raise SystemExit(1) from exc
        resume_epoch = resume_metadata.get('epoch', 'unknown')
        print(f'[train_csl_pmnet] 加载初始 checkpoint: {resume_path} epoch={resume_epoch}')

    loss_fn = CSLPMNetLoss()

    optimizer = Adam(model.parameters(), lr=args.lr)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'[train_csl_pmnet] 模型参数量: {param_count:.2f}M')

    # ---- 保存训练参数 ----
    train_args_path = output_dir / 'train_args.json'
    train_args_path.write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    # ---- 训练循环 ----
    best_val_loss = float('inf')
    history: list[dict] = []
    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=args.min_delta,
    )

    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = train_one_epoch(model, loss_fn, train_loader, optimizer, device)

        # 验证
        val_loss: float | None = None
        if val_loader is not None:
            val_loss = validate(model, loss_fn, val_loader, device)

        # 记录历史
        epoch_record: dict[str, object] = {
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'val_loss': round(val_loss, 6) if val_loss is not None else None,
        }
        history.append(epoch_record)

        # 日志
        log_msg = f'[train_csl_pmnet] Epoch {epoch}/{args.epochs}  train_loss={train_loss:.6f}'
        if val_loss is not None:
            log_msg += f'  val_loss={val_loss:.6f}'
        print(log_msg)

        # 保存最优模型
        current_loss = val_loss if val_loss is not None else train_loss
        if current_loss < best_val_loss:
            best_val_loss = current_loss
            best_path = output_dir / 'best.pt'
            _save_checkpoint(best_path, model, args, epoch)
            print(f'[train_csl_pmnet] 保存最优模型 -> {best_path}')

        if args.save_last:
            _save_checkpoint(output_dir / 'last.pt', model, args, epoch)

        if early_stopping.update(current_loss):
            epoch_record['early_stopped'] = True
            print(
                '[train_csl_pmnet] Early stopping: '
                f'patience={args.patience} min_delta={args.min_delta} '
                f'best_loss={early_stopping.best_loss:.6f}'
            )
            break

    # ---- 保存训练历史 ----
    history_path = output_dir / 'history.json'
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    print(f'[train_csl_pmnet] 训练完成，best_val_loss={best_val_loss:.6f}')
    print(f'[train_csl_pmnet] 输出目录: {output_dir}')


if __name__ == '__main__':
    main()
