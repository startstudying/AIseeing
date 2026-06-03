"""课堂时序行为识别训练入口（VideoMAE / r2plus1d）

基于 PyTorch + torchvision 的视频行为分类模型训练。
支持 CPU 与 GPU（若环境兼容）。

改进:
    1. 数据增强: 随机水平翻转、颜色抖动、随机裁剪、高斯模糊
    2. 预训练权重: 自动尝试加载 IMAGENET1K_V1 权重

用法:
    python train_action.py --epochs 20 --batch-size 1 --num-frames 8 --img-size 112
    python train_action.py --epochs 20 --batch-size 4 --img-size 224 --num-frames 16 --device cuda

依赖:
    pip install decord opencv-python-headless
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
    parser = argparse.ArgumentParser(description='课堂时序行为识别训练（增强版）')
    parser.add_argument('--train-list', type=str,
                        default='data/classroom_format/splits/sav_train.txt')
    parser.add_argument('--val-list', type=str,
                        default='data/classroom_format/splits/sav_val.txt')
    parser.add_argument('--video-root', type=str, default='data/sav/videos')
    parser.add_argument('--class-index', type=str,
                        default='data/classroom_format/splits/class_index.json')
    parser.add_argument('--epochs', type=int, default=20,
                        help='训练轮数，建议 20+')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='学习率，使用预训练权重时建议更低（5e-5）')
    parser.add_argument('--num-frames', type=int, default=8)
    parser.add_argument('--img-size', type=int, default=112)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto',
                        help='cuda / cpu / auto')
    parser.add_argument('--output-dir', type=str, default='runs/train_action_v2')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-every', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='全连接层 dropout 比率（缓解过拟合）')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='AdamW weight decay')
    parser.add_argument('--no-pretrained', action='store_true',
                        help='不使用预训练权重')
    return parser.parse_args()


class VideoDataset(Dataset):
    """带数据增强的视频分类数据集"""

    def __init__(
        self,
        ann_file: str | Path,
        video_root: str | Path,
        num_frames: int = 8,
        img_size: int = 112,
        augment: bool = False,
    ):
        self.video_root = Path(video_root)
        self.num_frames = num_frames
        self.img_size = img_size
        self.augment = augment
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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int] | None:
        video_path, label = self.samples[idx]
        frames = self._load_video(video_path)

        # 如果加载失败，返回 None，由 collate_fn 过滤
        if frames is None:
            return None

        if self.augment:
            frames = self._augment(frames)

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

            indices = np.linspace(0, total - 1, self.num_frames, dtype=int)
            frames = vr.get_batch(indices).asnumpy()
            frames = frames.astype(np.float32) / 255.0

            import cv2
            resized = []
            for f in frames:
                f = cv2.resize(f, (self.img_size, self.img_size))
                resized.append(f)
            frames = np.stack(resized)

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            frames = (frames - mean) / std
            frames = frames.transpose(0, 3, 1, 2)
            return frames
        except Exception as e:
            print(f'[VideoDataset] 加载视频失败 {path}: {e}', file=sys.stderr)
            return None

    def _empty_frames(self) -> np.ndarray:
        return np.zeros((self.num_frames, 3, self.img_size, self.img_size), dtype=np.float32)

    def _augment(self, frames: np.ndarray) -> np.ndarray:
        """对视频帧进行数据增强

        Args:
            frames: [T, C, H, W] 已标准化的帧
        """
        # 1. 随机水平翻转 (50%)
        if random.random() < 0.5:
            frames = np.flip(frames, axis=3).copy()

        # 2. 随机裁剪 (50%): resize 到稍大 -> 随机 crop
        if random.random() < 0.5:
            import cv2
            larger = int(self.img_size * 1.125)
            resized = []
            for f in frames:
                f = np.transpose(f, (1, 2, 0))
                f = cv2.resize(f, (larger, larger))
                f = np.transpose(f, (2, 0, 1))
                resized.append(f)
            frames = np.stack(resized)
            top = random.randint(0, larger - self.img_size)
            left = random.randint(0, larger - self.img_size)
            frames = frames[:, :, top:top + self.img_size, left:left + self.img_size]

        # 3. 颜色抖动 (50%): 亮度/对比度微调
        if random.random() < 0.5:
            scale = random.uniform(0.85, 1.15)
            frames = np.clip(frames * scale, -3.0, 3.0)

        # 4. 高斯模糊 (20%): 轻微模糊，增强鲁棒性
        if random.random() < 0.2:
            import cv2
            blurred = []
            for f in frames:
                f = np.transpose(f, (1, 2, 0))
                f = cv2.GaussianBlur(f, (3, 3), 0.5)
                f = np.transpose(f, (2, 0, 1))
                blurred.append(f)
            frames = np.stack(blurred)

        return frames


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, batch in enumerate(loader):
        if batch is None:
            continue
        videos, labels = batch
        videos, labels = videos.to(device), labels.to(device)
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
    return total_loss / max(len(loader), 1), correct / total if total > 0 else 0.0


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        if batch is None:
            continue
        videos, labels = batch
        videos, labels = videos.to(device), labels.to(device)
        outputs = model(videos)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(len(loader), 1), correct / total if total > 0 else 0.0


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'[train_action] 设备: {device}')
    print(f'[train_action] 数据增强: 启用')
    print(f'[train_action] 预训练权重: {"禁用" if args.no_pretrained else "启用"}')

    class_index_path = Path(args.class_index)
    if class_index_path.exists():
        class_index = json.loads(class_index_path.read_text(encoding='utf-8'))
        num_classes = len(class_index)
    else:
        print('[train_action] 警告: 未找到 class_index，使用默认 7 类', file=sys.stderr)
        num_classes = 7

    train_ds = VideoDataset(
        args.train_list, args.video_root, args.num_frames, args.img_size, augment=True
    )
    val_ds = VideoDataset(
        args.val_list, args.video_root, args.num_frames, args.img_size, augment=False
    )
    print(f'[train_action] 训练样本: {len(train_ds)} | 验证样本: {len(val_ds)}')

    def collate_filter_none(batch):
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None
        return torch.utils.data.default_collate(batch)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device == 'cuda'),
        collate_fn=collate_filter_none
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device == 'cuda'),
        collate_fn=collate_filter_none
    )

    # 加载模型: 尝试预训练权重
    from torchvision.models.video import r2plus1d_18
    if args.no_pretrained:
        model = r2plus1d_18(weights=None)
        print('[train_action] 使用 torchvision r2plus1d_18 (随机初始化)')
    else:
        try:
            model = r2plus1d_18(weights='IMAGENET1K_V1')
            print('[train_action] 使用 torchvision r2plus1d_18 (预训练权重: IMAGENET1K_V1)')
        except Exception as e1:
            try:
                model = r2plus1d_18(weights='DEFAULT')
                print('[train_action] 使用 torchvision r2plus1d_18 (预训练权重: DEFAULT)')
            except Exception as e2:
                model = r2plus1d_18(weights=None)
                print(f'[train_action] 预训练权重加载失败，回退到随机初始化: {e2}')

    in_features = model.fc.in_features
    # 替换 FC 层，加入 Dropout 缓解过拟合
    model.fc = nn.Sequential(
        nn.Dropout(p=args.dropout),
        nn.Linear(in_features, num_classes),
    )
    print(f'[train_action] FC 层: {in_features} -> {num_classes} (dropout={args.dropout})')

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'train_args.json').write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding='utf-8')

    best_acc = 0.0
    history = []
    print(f'[train_action] 开始训练，共 {args.epochs} 个 epoch')

    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f'  train loss={train_loss:.4f} acc={train_acc:.4f}')
        print(f'  val   loss={val_loss:.4f} acc={val_acc:.4f}')

        history.append({
            'epoch': epoch, 'train_loss': round(train_loss, 4),
            'train_acc': round(train_acc, 4), 'val_loss': round(val_loss, 4),
            'val_acc': round(val_acc, 4),
        })
        (output_dir / 'history.json').write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt_path = output_dir / f'checkpoint_epoch_{epoch}.pt'
            try:
                torch.save(
                    {'epoch': epoch, 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict(), 'val_acc': val_acc},
                    ckpt_path, _use_new_zipfile_serialization=False
                )
                print(f'  已保存检查点: {ckpt_path}')
            except Exception as e:
                print(f'  警告: 保存检查点失败: {e}', file=sys.stderr)

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = output_dir / 'best_model.pt'
            try:
                torch.save(
                    {'epoch': epoch, 'model_state_dict': model.state_dict(), 'val_acc': val_acc},
                    best_path, _use_new_zipfile_serialization=False
                )
                print(f'  新的最佳模型! val_acc={val_acc:.4f}')
            except Exception as e:
                print(f'  警告: 保存最佳模型失败: {e}', file=sys.stderr)

    print(f'\n[train_action] 训练完成')
    print(f'[train_action] 最佳验证准确率: {best_acc:.4f}')
    print(f'[train_action] 输出目录: {output_dir}')


if __name__ == '__main__':
    main()
