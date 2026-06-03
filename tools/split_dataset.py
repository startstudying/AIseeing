"""数据集划分工具

将标注好的图片划分为训练集和验证集。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def split_dataset(
    input_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
):
    """划分数据集为训练集和验证集
    
    Args:
        input_dir: 输入目录（包含图片和标签）
        output_dir: 输出目录
        train_ratio: 训练集比例
        seed: 随机种子
    """
    random.seed(seed)
    
    # 查找所有图片
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in image_exts]
    
    if not images:
        print(f"错误: 在 {input_dir} 中没有找到图片")
        return False
    
    print(f"找到 {len(images)} 张图片")
    
    # 随机打乱
    random.shuffle(images)
    
    # 划分
    split_idx = int(len(images) * train_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    print(f"训练集: {len(train_images)} 张")
    print(f"验证集: {len(val_images)} 张")
    
    # 创建目录
    train_img_dir = output_dir / 'images' / 'train'
    val_img_dir = output_dir / 'images' / 'val'
    train_lbl_dir = output_dir / 'labels' / 'train'
    val_lbl_dir = output_dir / 'labels' / 'val'
    
    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # 复制训练集
    train_count = 0
    for img in train_images:
        # 复制图片
        shutil.copy2(img, train_img_dir / img.name)
        
        # 复制标签（如果存在）
        label_file = input_dir / (img.stem + '.txt')
        if label_file.exists():
            shutil.copy2(label_file, train_lbl_dir / label_file.name)
            train_count += 1
    
    # 复制验证集
    val_count = 0
    for img in val_images:
        # 复制图片
        shutil.copy2(img, val_img_dir / img.name)
        
        # 复制标签（如果存在）
        label_file = input_dir / (img.stem + '.txt')
        if label_file.exists():
            shutil.copy2(label_file, val_lbl_dir / label_file.name)
            val_count += 1
    
    print(f"\n已复制:")
    print(f"  训练集: {len(train_images)} 图片, {train_count} 标签")
    print(f"  验证集: {len(val_images)} 图片, {val_count} 标签")
    
    # 创建 data.yaml
    yaml_content = f"""# Dataset configuration
train: {train_img_dir.absolute()}
val: {val_img_dir.absolute()}

nc: 10
names: ['read', 'write', 'lookup', 'raise_hand', 'turn_head', 
        'stand', 'discuss', 'sleep', 'phone', 'head_down']
"""
    
    yaml_path = output_dir / 'data.yaml'
    yaml_path.write_text(yaml_content, encoding='utf-8')
    print(f"\n配置文件: {yaml_path}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='划分数据集为训练集和验证集')
    parser.add_argument('--input', type=Path, required=True, help='输入目录（包含图片和标签）')
    parser.add_argument('--output', type=Path, required=True, help='输出目录')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='训练集比例 (默认: 0.8)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    if not args.input.exists():
        print(f"错误: 输入目录不存在: {args.input}")
        return 1
    
    success = split_dataset(
        args.input,
        args.output,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
