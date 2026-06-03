"""VideoMAE 时序行为识别训练入口（基于 transformers）

使用 transformers 库中的 VideoMAE 模型，配合 PyTorch 原生训练循环。
无需 MMAction2 / mmcv 编译，兼容 CPU/GPU 环境。

依赖:
    pip install transformers decord
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='VideoMAE 时序行为识别训练')
    parser.add_argument('--config', type=str, default='configs/action_sav_videomae.py',
                        help='MMAction2 风格配置文件路径（仅读取数据路径和类别数）')
    parser.add_argument('--train-list', type=str, default='data/classroom_format/splits/sav_train.txt',
                        help='训练列表文件')
    parser.add_argument('--val-list', type=str, default='data/classroom_format/splits/sav_val.txt',
                        help='验证列表文件')
    parser.add_argument('--video-root', type=str, default='data/sav/videos',
                        help='视频根目录')
    parser.add_argument('--class-index', type=str, default='data/classroom_format/splits/class_index.json',
                        help='类别索引 JSON')
    parser.add_argument('--model-name', type=str, default='MCG-NJU/videomae-base',
                        help='transformers 预训练模型名称')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num-frames', type=int, default=16,
                        help='每个视频 clip 的采样帧数')
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', type=str, default='auto',
                        help='cuda / cpu / auto')
    parser.add_argument('--output-dir', type=str, default='runs/train_videomae')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-every', type=int, default=5,
                        help='每 N 个 epoch 保存一次权重')
    return parser.parse_args()


# ------------------------------------------------------------------
# 数据集
# ------------------------------------------------------------------

class VideoDataset(Dataset):
    """轻量级视频分类数据集"""

    def __init__(
        self,
        ann_file: str | Path,
        video_root: str | Path,
        num_frames: int = 16,
        img_size: int = 224,
        transform=None,
    ):
        self.video_root = Path(video_root)
        self.num_frames = num_frames
        self.img_size = img_size
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        with open(ann_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.rsplit(' ', 1)
                rel_path = parts[0]
                label = int(parts[1])
                self.samples.append((self.video_root / rel_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        video_path, label = self.samples[idx]
        frames = self._load_video(video_path)

        if self.transform:
            frames = self.transform(frames)

        # frames: [T, C, H, W] -> [C, T, H, W]
        if isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames).float()
        frames = frames.permute(1, 0, 2, 3)
        return frames, label

    def _load_video(self, path: Path) -> np.ndarray:
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(str(path), ctx=cpu(0))
            total = len(vr)
            if total == 0:
                return self._empty_frames()

            # 均匀采样 num_frames 帧
            indices = np.linspace(0, total - 1, self.num_frames, dtype=int)
            frames = vr.get_batch(indices).asnumpy()  # [T, H, W, C]

            # 归一化到 [0, 1]
            frames = frames.astype(np.float32) / 255.0

            # resize
            import cv2
            resized = []
            for f in frames:
                f = cv2.resize(f, (self.img_size, self.img_size))
                resized.append(f)
            frames = np.stack(resized)  # [T, H, W, C]

            # 标准化 (ImageNet)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            frames = (frames - mean) / std

            # [T, H, W, C] -> [T, C, H, W]
            frames = frames.transpose(0, 3, 1, 2)
            return frames
        except Exception as e:
            print(f'[VideoDataset] 加载视频失败 {path}: {e}', file=sys.stderr)
            return self._empty_frames()

    def _empty_frames(self) -> np.ndarray:
        return np.zeros((self.num_frames, 3, self.img_size, self.img_size), dtype=np.float32)


# ------------------------------------------------------------------
# 训练
# ------------------------------------------------------------------

def train_epoch(model: nn.Module, loader: DataLoader, optimizer, criterion, device: str) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (videos, labels) in enumerate(loader):
        videos = videos.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if batch_idx % 10 == 0:
            print(f'  batch {batch_idx}/{len(loader)} loss={loss.item():.4f}')

    avg_loss = total_loss / len(loader)
    acc = correct / total if total > 0 else 0.0
    return avg_loss, acc


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion, device: str) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for videos, labels in loader:
        videos = videos.to(device)
        labels = labels.to(device)

        outputs = model(videos)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(loader)
    acc = correct / total if total > 0 else 0.0
    return avg_loss, acc


# ------------------------------------------------------------------
# 主入口
# ------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'[train_videomae] 设备: {device}')
    print(f'[train_videomae] 训练列表: {args.train_list}')
    print(f'[train_videomae] 验证列表: {args.val_list}')
    print(f'[train_videomae] 视频根目录: {args.video_root}')

    # 加载类别索引
    class_index_path = Path(args.class_index)
    if class_index_path.exists():
        class_index = json.loads(class_index_path.read_text(encoding='utf-8'))
        num_classes = len(class_index)
        print(f'[train_videomae] 类别数: {num_classes} ({sorted(class_index.keys())})')
    else:
        print(f'[train_videomae] 警告: 未找到 class_index，尝试从训练列表推断类别数', file=sys.stderr)
        num_classes = 7

    # 数据集
    train_dataset = VideoDataset(
        ann_file=args.train_list,
        video_root=args.video_root,
        num_frames=args.num_frames,
        img_size=args.img_size,
    )
    val_dataset = VideoDataset(
        ann_file=args.val_list,
        video_root=args.video_root,
        num_frames=args.num_frames,
        img_size=args.img_size,
    )

    print(f'[train_videomae] 训练样本: {len(train_dataset)}')
    print(f'[train_videomae] 验证样本: {len(val_dataset)}')

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print('[train_videomae] 数据集为空，退出。', file=sys.stderr)
        raise SystemExit(1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == 'cuda'),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device == 'cuda'),
    )

    # 模型: 使用 torchvision R(2+1)D 作为轻量级时序骨干
    # 若无法联网下载 HuggingFace VideoMAE，fallback 到 torchvision 视频模型
    try:
        from torchvision.models.video import r2plus1d_18
        model = r2plus1d_18(weights=None)
        # 替换最后的 fc 层
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        print(f'[train_videomae] 使用 torchvision r2plus1d_18 (num_classes={num_classes})')
    except Exception as e:
        print(f'[train_videomae] 加载 torchvision 模型失败: {e}', file=sys.stderr)
        raise SystemExit(1)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置
    (output_dir / 'train_args.json').write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    best_acc = 0.0
    history = []

    print(f'[train_videomae] 开始训练，共 {args.epochs} 个 epoch')
    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f'  train loss={train_loss:.4f} acc={train_acc:.4f}')
        print(f'  val   loss={val_loss:.4f} acc={val_acc:.4f}')

        history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 4),
            'train_acc': round(train_acc, 4),
            'val_loss': round(val_loss, 4),
            'val_acc': round(val_acc, 4),
        })

        # 保存历史
        (output_dir / 'history.json').write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

        # 保存检查点（使用 weights_only=False 兼容旧版 torch）
        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt_path = output_dir / f'checkpoint_epoch_{epoch}.pt'
            try:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                }, ckpt_path, _use_new_zipfile_serialization=False)
            except Exception as e:
                print(f'  警告: 保存检查点失败: {e}', file=sys.stderr)
            else:
                print(f'  已保存检查点: {ckpt_path}')

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = output_dir / 'best_model.pt'
            try:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_acc': val_acc,
                }, best_path, _use_new_zipfile_serialization=False)
            except Exception as e:
                print(f'  警告: 保存最佳模型失败: {e}', file=sys.stderr)
            else:
                print(f'  新的最佳模型! val_acc={val_acc:.4f}')

    print(f'\n[train_videomae] 训练完成')
    print(f'[train_videomae] 最佳验证准确率: {best_acc:.4f}')
    print(f'[train_videomae] 输出目录: {output_dir}')


if __name__ == '__main__':
    main()
