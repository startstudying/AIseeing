"""自动训练流水线

整合优酷视频下载、帧提取、存储管理和训练的全自动流程。

工作流程:
1. 从链接文件读取待下载视频
2. 下载单个视频
3. 提取帧（用于训练/标注）
4. 删除视频（释放存储）
5. 循环处理下一个视频
6. 积累足够数据后启动训练

存储管理策略:
- 限制同时存在的视频数量（默认1个）
- 提取帧后立即删除原视频
- 可设置存储上限自动清理

使用示例:
    python tools/auto_training_pipeline.py \
        --links /root/video_link.txt \
        --output data/training_data \
        --batch-size 100 \
        --train-interval 500
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.download_youku_videos import download_video, extract_video_id, check_downloader
from tools.extract_video_frames import extract_frames


class AutoTrainingPipeline:
    """自动训练流水线管理器"""
    
    def __init__(
        self,
        output_dir: Path,
        frame_interval: float = 2.0,
        max_videos_keep: int = 1,
        max_storage_gb: float | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.frame_interval = frame_interval
        self.max_videos_keep = max_videos_keep
        self.max_storage_gb = max_storage_gb
        
        # 创建目录结构
        self.video_dir = self.output_dir / 'videos'
        self.frames_dir = self.output_dir / 'frames'
        self.labels_dir = self.output_dir / 'labels'
        self.checkpoints_dir = self.output_dir / 'checkpoints'
        
        for d in [self.video_dir, self.frames_dir, self.labels_dir, self.checkpoints_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # 统计信息
        self.stats = {
            'downloaded': 0,
            'failed': 0,
            'frames_extracted': 0,
            'storage_saved_mb': 0,
        }
    
    def get_storage_usage(self) -> float:
        """获取当前存储使用量（GB）"""
        total = 0
        for path in self.output_dir.rglob('*'):
            if path.is_file():
                total += path.stat().st_size
        return total / (1024 ** 3)
    
    def cleanup_videos(self, keep: int = 0):
        """清理视频文件，只保留指定数量"""
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.f4v'}
        videos = [
            f for f in self.video_dir.iterdir()
            if f.is_file() and f.suffix.lower() in video_extensions
        ]
        
        # 按修改时间排序，保留最新的
        videos.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        
        to_delete = videos[keep:]
        for video in to_delete:
            size_mb = video.stat().st_size / (1024 ** 2)
            video.unlink()
            self.stats['storage_saved_mb'] += size_mb
            print(f"[清理] 删除视频: {video.name} ({size_mb:.1f} MB)")
    
    def process_single_video(
        self,
        url: str,
        index: int,
        downloader: str | None = None,
        delete_after: bool = True,
    ) -> tuple[int, bool]:
        """处理单个视频：下载→提取帧→(删除)
        
        Returns:
            (提取帧数, 是否成功)
        """
        video_id = extract_video_id(url)
        filename = f"video_{index:04d}_{video_id}"
        
        print(f"\n{'='*70}")
        print(f"[处理] #{index}: {url[:60]}...")
        print('='*70)
        
        # 1. 下载视频
        print("\n[1/3] 下载视频...")
        video_path = download_video(
            url,
            self.video_dir,
            filename=filename,
            downloader=downloader,
            max_retries=2,
        )
        
        if video_path is None:
            self.stats['failed'] += 1
            return 0, False
        
        self.stats['downloaded'] += 1
        video_size_mb = video_path.stat().st_size / (1024 ** 2)
        print(f"[信息] 视频大小: {video_size_mb:.1f} MB")
        
        # 2. 提取帧
        print("\n[2/3] 提取帧...")
        frames_output = self.frames_dir / f"video_{index:04d}"
        extracted_frames = extract_frames(
            video_path,
            frames_output,
            interval_sec=self.frame_interval,
            dedup_threshold=0.95,
            delete_after=False,  # 我们在后面手动删除
        )
        
        frame_count = len(extracted_frames)
        self.stats['frames_extracted'] += frame_count
        print(f"[成功] 提取 {frame_count} 帧")
        
        # 3. 删除视频（节省存储）
        if delete_after:
            print("\n[3/3] 清理视频文件...")
            video_path.unlink()
            self.stats['storage_saved_mb'] += video_size_mb
            print(f"[清理] 已删除视频，节省 {video_size_mb:.1f} MB")
        
        # 检查存储限制
        if self.max_storage_gb:
            current_usage = self.get_storage_usage()
            if current_usage > self.max_storage_gb:
                print(f"[警告] 存储使用 ({current_usage:.1f}GB) 超过限制 ({self.max_storage_gb}GB)")
                self.cleanup_videos(keep=self.max_videos_keep)
        
        return frame_count, True
    
    def run(
        self,
        link_file: Path,
        downloader: str | None = None,
        batch_size: int = 100,
        train_interval: int = 500,
        max_videos: int | None = None,
    ):
        """运行完整流水线
        
        Args:
            link_file: 视频链接文件
            downloader: 下载工具
            batch_size: 每批处理的视频数
            train_interval: 多少帧后触发训练
            max_videos: 最大处理视频数（None=全部）
        """
        # 检查下载工具
        if downloader is None:
            downloader = check_downloader()
        
        if downloader is None:
            print("[错误] 未找到可用的下载工具")
            print("请安装 you-get 或 yt-dlp:")
            print("  pip install you-get")
            print("  pip install yt-dlp")
            return False
        
        print(f"[信息] 使用下载工具: {downloader}")
        
        # 读取链接
        urls = []
        with open(link_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    urls.append(line)
        
        if max_videos:
            urls = urls[:max_videos]
        
        total = len(urls)
        print(f"[信息] 共 {total} 个视频待处理")
        print(f"[配置] 提取间隔: {self.frame_interval}s")
        print(f"[配置] 训练触发: 每 {train_interval} 帧")
        
        # 处理循环
        accumulated_frames = 0
        batch_frames = 0
        
        for i, url in enumerate(urls, 1):
            frame_count, success = self.process_single_video(
                url,
                i,
                downloader=downloader,
                delete_after=True,
            )
            
            accumulated_frames += frame_count
            batch_frames += frame_count
            
            # 显示进度
            print(f"\n[进度] 视频: {i}/{total} | "
                  f"本次帧: {frame_count} | "
                  f"累计帧: {accumulated_frames}")
            
            # 检查是否需要训练
            if accumulated_frames >= train_interval:
                print(f"\n{'='*70}")
                print(f"[训练触发] 已积累 {accumulated_frames} 帧")
                print('='*70)
                self.trigger_training()
                accumulated_frames = 0
            
            # 批处理间隔
            if i % batch_size == 0:
                print(f"\n[批次完成] 已处理 {i} 个视频，暂停 5s...")
                time.sleep(5)
        
        # 最终汇总
        print(f"\n{'='*70}")
        print("[流水线完成]")
        print('='*70)
        print(f"  下载成功: {self.stats['downloaded']}/{total}")
        print(f"  下载失败: {self.stats['failed']}")
        print(f"  总提取帧: {self.stats['frames_extracted']}")
        print(f"  节省存储: {self.stats['storage_saved_mb']:.1f} MB")
        print(f"  帧保存于: {self.frames_dir}")
        
        # 保存统计
        self.save_stats()
        
        return True
    
    def trigger_training(self):
        """触发训练（简化版，实际可调用 train.py）"""
        print("\n[训练] 准备训练数据...")
        
        # 这里可以整合 train.py 的调用
        # 简化版本：只打印信息
        print(f"[训练] 数据目录: {self.frames_dir}")
        print("[训练] 提示: 请使用以下命令启动训练:")
        print(f"  python train.py --data dataset.yaml --epochs 50")
        
        # 可选：自动创建标注提示
        self.create_annotation_guide()
    
    def create_annotation_guide(self):
        """创建标注指南"""
        guide_file = self.output_dir / 'ANNOTATION_GUIDE.txt'
        
        content = f"""
标注指南
========

1. 已提取的帧保存在: {self.frames_dir}

2. 使用 LabelImg 进行标注:
   pip install labelImg
   labelImg {self.frames_dir} data/classes.txt

3. 标注完成后，将标签文件放入: {self.labels_dir}

4. 支持的类别:
   0: read (阅读)
   1: write (书写)
   2: lookup (抬头看)
   3: raise_hand (举手)
   4: turn_head (扭头)
   5: stand (站立)
   6: discuss (讨论)
   7: sleep (睡觉)
   8: phone (玩手机)
   9: head_down (低头)

5. 训练命令:
   python train.py --data dataset.yaml --epochs 50
"""
        with open(guide_file, 'w') as f:
            f.write(content)
        
        print(f"[信息] 标注指南已保存: {guide_file}")
    
    def save_stats(self):
        """保存统计信息"""
        stats_file = self.output_dir / 'pipeline_stats.txt'
        with open(stats_file, 'w') as f:
            f.write(f"下载成功: {self.stats['downloaded']}\n")
            f.write(f"下载失败: {self.stats['failed']}\n")
            f.write(f"总提取帧: {self.stats['frames_extracted']}\n")
            f.write(f"节省存储: {self.stats['storage_saved_mb']:.1f} MB\n")
        
        print(f"[信息] 统计已保存: {stats_file}")


def main():
    parser = argparse.ArgumentParser(
        description='AIseeing 自动训练流水线',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基础使用（处理所有视频）
  python tools/auto_training_pipeline.py -f /root/video_link.txt
  
  # 限制处理数量（测试用）
  python tools/auto_training_pipeline.py -f links.txt --max-videos 10
  
  # 调整提取间隔和训练触发
  python tools/auto_training_pipeline.py -f links.txt \
      --interval 1.0 --train-interval 1000
  
  # 指定下载工具
  python tools/auto_training_pipeline.py -f links.txt --downloader you-get
        """
    )
    parser.add_argument('-f', '--file', type=Path, required=True,
                        help='视频链接文件路径')
    parser.add_argument('-o', '--output', type=Path,
                        default=Path('data/training_data'),
                        help='输出目录 (默认: data/training_data)')
    parser.add_argument('--downloader', choices=['you-get', 'yt-dlp'],
                        help='下载工具 (默认自动检测)')
    parser.add_argument('--interval', type=float, default=2.0,
                        help='帧提取间隔（秒）(默认: 2.0)')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='每批处理视频数 (默认: 100)')
    parser.add_argument('--train-interval', type=int, default=500,
                        help='多少帧后触发训练 (默认: 500)')
    parser.add_argument('--max-videos', type=int,
                        help='最大处理视频数（默认全部）')
    parser.add_argument('--max-storage', type=float,
                        help='存储上限（GB），超过时自动清理')
    
    args = parser.parse_args()
    
    if not args.file.exists():
        print(f"[错误] 链接文件不存在: {args.file}")
        return 1
    
    # 创建流水线并运行
    pipeline = AutoTrainingPipeline(
        output_dir=args.output,
        frame_interval=args.interval,
        max_storage_gb=args.max_storage,
    )
    
    success = pipeline.run(
        link_file=args.file,
        downloader=args.downloader,
        batch_size=args.batch_size,
        train_interval=args.train_interval,
        max_videos=args.max_videos,
    )
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
