#!/usr/bin/env python3
"""流式视频处理脚本 V2 - 简化版

直接使用 yt-dlp 命令，避免子进程问题。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.extract_video_frames import extract_frames


def download_with_ytdlp_direct(url: str, output_dir: Path, filename: str) -> Path | None:
    """直接使用 yt-dlp 下载"""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{filename}.mp4"
    
    cmd = [
        'yt-dlp',
        '-o', str(output_path),
        '--no-playlist',
        '--format', 'best[height<=1080]',
        '--no-warnings',
        url,
    ]
    
    print(f"[下载] {url}")
    
    # 直接运行，不捕获输出（让 yt-dlp 正常显示进度）
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print(f"[错误] 下载失败")
        return None
    
    if output_path.exists():
        print(f"[成功] 下载完成: {output_path}")
        return output_path
    
    # 查找下载的文件（yt-dlp 可能使用不同文件名）
    video_files = list(output_dir.glob('*.mp4')) + list(output_dir.glob('*.mkv'))
    if video_files:
        latest = max(video_files, key=lambda f: f.stat().st_mtime)
        print(f"[成功] 下载完成: {latest}")
        return latest
    
    return None


def stream_process(
    link_file: Path,
    output_dir: Path,
    interval: float = 2.0,
    limit: int | None = None,
):
    """流式处理视频链接"""
    
    # 检查 yt-dlp
    result = subprocess.run(['which', 'yt-dlp'], capture_output=True)
    if result.returncode != 0:
        print("错误: 未找到 yt-dlp")
        print("请运行: pip install yt-dlp")
        return False
    
    print("使用下载工具: yt-dlp")
    
    # 读取链接
    with open(link_file, 'r') as f:
        urls = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    if limit:
        urls = urls[:limit]
    
    total = len(urls)
    print(f"共 {total} 个视频待处理\n")
    
    # 创建目录
    video_dir = output_dir / 'temp_videos'
    frames_dir = output_dir / 'frames'
    video_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    # 处理统计
    stats = {'success': 0, 'failed': 0, 'frames': 0, 'saved_mb': 0}
    
    for i, url in enumerate(urls, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{total}] 处理: {url[:50]}...")
        print('='*60)
        
        # 1. 下载
        print(f"\n>> 1. 下载视频...")
        video_path = download_with_ytdlp_direct(url, video_dir, f"video_{i:04d}")
        
        if not video_path:
            print("下载失败，跳过")
            stats['failed'] += 1
            continue
        
        video_size = video_path.stat().st_size / (1024 ** 2)
        print(f"视频大小: {video_size:.1f} MB")
        
        # 2. 提取帧
        print(f"\n>> 2. 提取帧 (间隔 {interval}s)...")
        frame_output = frames_dir / f"video_{i:04d}"
        frames = extract_frames(
            video_path,
            frame_output,
            interval_sec=interval,
            delete_after=False,
        )
        
        frame_count = len(frames)
        print(f"提取帧数: {frame_count}")
        
        # 3. 删除视频
        print(f"\n>> 3. 删除视频...")
        video_path.unlink()
        stats['saved_mb'] += video_size
        print(f"已删除，节省 {video_size:.1f} MB")
        
        # 更新统计
        stats['success'] += 1
        stats['frames'] += frame_count
        
        # 显示进度
        print(f"\n[进度] 成功: {stats['success']} | 失败: {stats['failed']} | "
              f"总帧: {stats['frames']} | 节省: {stats['saved_mb']:.1f} MB")
    
    # 清理空目录
    if video_dir.exists() and not any(video_dir.iterdir()):
        video_dir.rmdir()
    
    # 最终报告
    print(f"\n{'='*60}")
    print("处理完成!")
    print('='*60)
    print(f"成功视频: {stats['success']}/{total}")
    print(f"失败视频: {stats['failed']}")
    print(f"总帧数: {stats['frames']}")
    print(f"节省存储: {stats['saved_mb']:.1f} MB ({stats['saved_mb']/1024:.2f} GB)")
    print(f"帧保存位置: {frames_dir}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='流式视频处理（下载→提取→删除）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('-f', '--links', type=Path, required=True,
                        help='视频链接文件')
    parser.add_argument('-o', '--output', type=Path,
                        default=Path('data/youku_frames'),
                        help='输出目录')
    parser.add_argument('-i', '--interval', type=float, default=2.0,
                        help='帧提取间隔（秒）')
    parser.add_argument('-l', '--limit', type=int,
                        help='限制处理数量（测试用）')
    
    args = parser.parse_args()
    
    if not args.links.exists():
        print(f"错误: 文件不存在 {args.links}")
        return 1
    
    success = stream_process(
        args.links,
        args.output,
        interval=args.interval,
        limit=args.limit,
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
