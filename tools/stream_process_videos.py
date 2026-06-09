#!/usr/bin/env python3
"""流式视频处理脚本

极简版优酷视频处理流程：
下载一个视频 → 提取帧 → 立即删除视频 → 下一个

确保存储不会爆掉，适合处理大量视频。

使用方法:
    python tools/stream_process_videos.py \
        --links /root/video_link.txt \
        --output data/youku_frames \
        --limit 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.download_youku_videos import download_video, check_downloader
from tools.extract_video_frames import extract_frames


def stream_process(
    link_file: Path,
    output_dir: Path,
    interval: float = 2.0,
    limit: int | None = None,
    downloader: str | None = None,
):
    """流式处理视频链接"""
    
    # 检查下载工具
    if downloader is None:
        downloader = check_downloader()
        if downloader is None:
            print("错误: 未找到 you-get 或 yt-dlp")
            print("请运行: pip install you-get")
            return False
    
    print(f"使用下载工具: {downloader}")
    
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
        video_path = download_video(url, video_dir, downloader=downloader)
        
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
    parser.add_argument('-d', '--downloader', choices=['you-get', 'yt-dlp'],
                        help='指定下载工具')
    
    args = parser.parse_args()
    
    if not args.links.exists():
        print(f"错误: 文件不存在 {args.links}")
        return 1
    
    success = stream_process(
        args.links,
        args.output,
        interval=args.interval,
        limit=args.limit,
        downloader=args.downloader,
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
