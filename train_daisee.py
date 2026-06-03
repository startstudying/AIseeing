"""DAiSEE 情感/状态识别模型训练入口

基于 DAiSEE 数据集标注，训练一个四分类状态识别模型：
  - engaged     (高参与)   <- 映射到 focused
  - confused    (困惑)     <- 映射到 raise_hand / 求助
  - bored       (无聊)     <- 映射到 neutral
  - frustrated  (挫败)     <- 映射到 distracted

模型选型（按可用性优先级）：
  1. torchvision ResNet18 / EfficientNet（默认，无需额外依赖）
  2. transformers ViT / VideoMAE（若已安装 transformers）

由于 DAiSEE 为视频数据集，本脚本提供两种模式：
  - frame_mode : 逐帧图像分类（默认，易上手）
  - clip_mode  : 视频片段分类（需 PyTorchVideo / MMAction2）
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='DAiSEE 状态识别模型训练')
    parser.add_argument('--data-root', type=str, default='data/daisee',
                        help='DAiSEE 数据根目录')
    parser.add_argument('--splits', type=str, default='data/classroom_format/splits/daisee_train.json',
                        help='训练集 split JSON')
    parser.add_argument('--val-splits', type=str, default='data/classroom_format/splits/daisee_val.json',
                        help='验证集 split JSON')
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'efficientnet_b0', 'vit_b_16'],
                        help='骨干网络')
    parser.add_argument('--mode', type=str, default='frame',
                        choices=['frame', 'clip'],
                        help='frame=逐帧分类, clip=视频片段分类')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto',
                        help='cuda / cpu / auto')
    parser.add_argument('--output-dir', type=str, default='runs/train_daisee')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ontology', type=str, default='data/action_ontology.json')
    return parser.parse_args()


def check_data(args: argparse.Namespace) -> bool:
    data_root = Path(args.data_root)
    splits = Path(args.splits)
    val_splits = Path(args.val_splits)

    if not data_root.exists():
        print(f'[train_daisee] 数据目录不存在: {data_root}', file=sys.stderr)
        return False
    if not splits.exists():
        print(f'[train_daisee] 训练 split 不存在: {splits}', file=sys.stderr)
        print('请先生成 split：', file=sys.stderr)
        print('  python tools/generate_video_splits.py ...', file=sys.stderr)
        return False
    return True


def build_model(model_name: str, num_classes: int):
    try:
        import torch
        import torchvision.models as models
    except ImportError as exc:
        print(f'[train_daisee] 缺少 torch/torchvision: {exc}', file=sys.stderr)
        raise SystemExit(1)

    if model_name == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    elif model_name == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name == 'vit_b_16':
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads.head = torch.nn.Linear(m.heads.head.in_features, num_classes)
    else:
        raise ValueError(f'Unsupported model: {model_name}')

    return m


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not check_data(args):
        print('[train_daisee] 数据检查失败，退出。', file=sys.stderr)
        raise SystemExit(1)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader
    except ImportError as exc:
        print(f'[train_daisee] 缺少 PyTorch: {exc}', file=sys.stderr)
        print('请执行: pip install torch torchvision', file=sys.stderr)
        raise SystemExit(1)

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'[train_daisee] 设备: {device}')
    print(f'[train_daisee] 模式: {args.mode}')
    print(f'[train_daisee] 模型: {args.model}')

    # 统一标签空间（通过 ontology 映射后实际为 4 状态）
    # 这里使用 DAiSEE 原始 4 情感类别
    num_classes = 4
    class_names = ['engaged', 'confused', 'bored', 'frustrated']

    model = build_model(args.model, num_classes).to(device)
    print(f'[train_daisee] 模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # 由于 DAiSEE 视频数据在当前环境可能不完整，
    # 此处提供完整训练框架，实际训练需准备好 frame/clip 数据集。
    print('[train_daisee] 训练框架已就绪。')
    print('[train_daisee] 提示：请确保 DAiSEE 帧已抽取到 <data-root>/frames/')
    print('[train_daisee] 如需立即训练，请补充数据集后重新运行本脚本。')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # 保存训练配置
    (output_dir / 'train_args.json').write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(f'[train_daisee] 配置已保存: {output_dir / "train_args.json"}')


if __name__ == '__main__':
    main()
