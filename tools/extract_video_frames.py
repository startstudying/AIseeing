"""视频帧提取工具

用于从视频中提取帧，支持优酷视频下载后的处理。
提取的帧可用于人工标注或伪标签训练。

特性：
- 按指定间隔提取帧
- 自动去重（基于帧相似度）
- 支持批量处理
- 训练完自动删除视频（节省存储）
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def compute_frame_hash(frame: np.ndarray) -> str:
    """计算帧的感知哈希，用于去重"""
    # 缩小尺寸并转灰度
    small = cv2.resize(frame, (64, 64))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # 计算平均哈希
    avg = gray.mean()
    hash_bits = (gray > avg).flatten().astype(int)
    return ''.join(map(str, hash_bits))


def frame_similarity(hash1: str, hash2: str) -> float:
    """计算两个帧哈希的相似度"""
    if len(hash1) != len(hash2):
        return 0.0
    matches = sum(c1 == c2 for c1, c2 in zip(hash1, hash2))
    return matches / len(hash1)


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval_sec: float = 2.0,
    dedup_threshold: float = 0.95,
    delete_after: bool = False,
) -> list[Path]:
    """从视频中提取帧
    
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        interval_sec: 提取间隔（秒）
        dedup_threshold: 去重阈值（相似度高于此值视为重复）
        delete_after: 提取完成后是否删除原视频
        
    Returns:
        提取的帧文件路径列表
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        return []
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval_frames = int(fps * interval_sec)
    
    print(f"[信息] 视频: {video_path.name}")
    print(f"[信息] FPS: {fps:.2f}, 总帧数: {total_frames}, 提取间隔: {interval_sec}s")
    
    extracted = []
    prev_hash = None
    frame_idx = 0
    
    with tqdm(total=total_frames, desc="提取帧") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % interval_frames == 0:
                # 计算帧哈希
                frame_hash = compute_frame_hash(frame)
                
                # 去重检查
                if prev_hash is not None:
                    sim = frame_similarity(frame_hash, prev_hash)
                    if sim >= dedup_threshold:
                        pbar.update(1)
                        frame_idx += 1
                        continue
                
                # 保存帧
                output_name = f"{video_path.stem}_frame_{frame_idx:06d}.jpg"
                output_path = output_dir / output_name
                cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                extracted.append(output_path)
                prev_hash = frame_hash
            
            pbar.update(1)
            frame_idx += 1
    
    cap.release()
    
    print(f"[信息] 提取完成: {len(extracted)} 帧")
    
    # 删除原视频（如果需要）
    if delete_after:
        video_path.unlink()
        print(f"[信息] 已删除视频: {video_path.name}")
    
    return extracted


def batch_extract(
    video_dir: Path,
    output_dir: Path,
    interval_sec: float = 2.0,
    delete_after: bool = False,
) -> dict[str, list[Path]]:
    """批量提取目录中所有视频的帧
    
    Args:
        video_dir: 视频目录
        output_dir: 输出目录
        interval_sec: 提取间隔（秒）
        delete_after: 提取完成后是否删除原视频
        
    Returns:
        按类别组织的提取帧路径字典
    """
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    results = {}
    
    # 查找所有视频文件
    video_files = [
        f for f in video_dir.rglob('*')
        if f.is_file() and f.suffix.lower() in video_extensions
    ]
    
    print(f"[信息] 找到 {len(video_files)} 个视频文件")
    
    for video_path in video_files:
        # 根据子目录确定类别
        relative = video_path.relative_to(video_dir)
        category = relative.parts[0] if len(relative.parts) > 1 else 'unknown'
        
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        
        extracted = extract_frames(
            video_path,
            category_dir,
            interval_sec=interval_sec,
            delete_after=delete_after,
        )
        
        if category not in results:
            results[category] = []
        results[category].extend(extracted)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='从视频中提取帧用于训练')
    parser.add_argument('--video', type=Path, help='单个视频文件路径')
    parser.add_argument('--video-dir', type=Path, help='视频目录（批量处理）')
    parser.add_argument('--output', type=Path, required=True, help='输出目录')
    parser.add_argument('--interval', type=float, default=2.0, help='提取间隔（秒）')
    parser.add_argument('--delete-after', action='store_true', help='提取后删除原视频（节省存储）')
    args = parser.parse_args()
    
    if args.video:
        # 单视频处理
        extract_frames(
            args.video,
            args.output,
            interval_sec=args.interval,
            delete_after=args.delete_after,
        )
    elif args.video_dir:
        # 批量处理
        results = batch_extract(
            args.video_dir,
            args.output,
            interval_sec=args.interval,
            delete_after=args.delete_after,
        )
        
        print("\n[汇总]")
        for category, frames in results.items():
            print(f"  {category}: {len(frames)} 帧")
    else:
        parser.error("请指定 --video 或 --video-dir")


if __name__ == '__main__':
    main()
