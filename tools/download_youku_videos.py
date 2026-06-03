"""优酷视频下载工具

用于从优酷链接批量下载视频，支持流式处理以节省存储空间。
使用 you-get 或 yt-dlp 作为下载后端。

特性：
- 从链接列表批量下载
- 支持单视频流式处理（下载→提取→删除）
- 自动重试机制
- 存储管理（限制同时存在的视频数量）
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse


def extract_video_id(url: str) -> str:
    """从优酷URL中提取视频ID"""
    # 优酷链接格式: https://v.youku.com/v_show/id_XXXXXX.html
    parsed = urlparse(url)
    path = parsed.path
    
    # 提取 id_XXXXXX 部分
    if 'id_' in path:
        video_id = path.split('id_')[1].split('.')[0]
        return video_id
    return "unknown"


def check_downloader() -> str | None:
    """检查可用的下载工具"""
    for cmd in ['you-get', 'yt-dlp', 'youtube-dl']:
        result = subprocess.run(
            ['which', cmd],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return cmd
    return None


def download_with_youget(
    url: str,
    output_dir: Path,
    filename: str | None = None,
    timeout: int = 300,
) -> Path | None:
    """使用 you-get 下载视频
    
    Args:
        url: 视频链接
        output_dir: 输出目录
        filename: 指定文件名（不含扩展名）
        timeout: 下载超时（秒）
        
    Returns:
        下载的文件路径，失败返回None
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = ['you-get', '-o', str(output_dir)]
    if filename:
        cmd.extend(['-O', filename])
    cmd.append(url)
    
    print(f"[下载] {url}")
    print(f"[命令] {' '.join(cmd)}")
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        
        if result.returncode != 0:
            print(f"[错误] you-get 失败: {result.stderr}")
            return None
        
        # 查找下载的文件
        video_extensions = ['.mp4', '.flv', '.f4v', '.mkv', '.avi']
        
        # 如果指定了文件名，优先查找
        if filename:
            for ext in video_extensions:
                candidate = output_dir / f"{filename}{ext}"
                if candidate.exists():
                    print(f"[成功] 下载完成: {candidate}")
                    return candidate
        
        # 否则查找最新的视频文件
        video_files = [
            f for f in output_dir.iterdir()
            if f.is_file() and f.suffix.lower() in video_extensions
        ]
        
        if video_files:
            # 按修改时间排序，取最新的
            latest = max(video_files, key=lambda f: f.stat().st_mtime)
            print(f"[成功] 下载完成: {latest}")
            return latest
        
        print("[错误] 未找到下载的文件")
        return None
        
    except subprocess.TimeoutExpired:
        print(f"[错误] 下载超时 ({timeout}s)")
        return None
    except Exception as e:
        print(f"[错误] 下载异常: {e}")
        return None


def download_with_ytdlp(
    url: str,
    output_dir: Path,
    filename: str | None = None,
    timeout: int = 300,
) -> Path | None:
    """使用 yt-dlp 下载视频"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_template = str(output_dir / (filename or '%(title)s'))
    
    cmd = [
        'yt-dlp',
        '-o', output_template,
        '--no-playlist',
        '--format', 'best[height<=1080]',  # 限制最高1080p以节省带宽
        url,
    ]
    
    print(f"[下载] {url}")
    print(f"[命令] {' '.join(cmd)}")
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        
        if result.returncode != 0:
            print(f"[错误] yt-dlp 失败: {result.stderr}")
            return None
        
        # 查找下载的文件
        video_extensions = ['.mp4', '.mkv', '.webm', '.avi']
        
        if filename:
            for ext in video_extensions:
                candidate = output_dir / f"{filename}{ext}"
                if candidate.exists():
                    print(f"[成功] 下载完成: {candidate}")
                    return candidate
        
        # 查找最新的视频文件
        video_files = [
            f for f in output_dir.iterdir()
            if f.is_file() and f.suffix.lower() in video_extensions
        ]
        
        if video_files:
            latest = max(video_files, key=lambda f: f.stat().st_mtime)
            print(f"[成功] 下载完成: {latest}")
            return latest
        
        return None
        
    except subprocess.TimeoutExpired:
        print(f"[错误] 下载超时 ({timeout}s)")
        return None
    except Exception as e:
        print(f"[错误] 下载异常: {e}")
        return None


def download_video(
    url: str,
    output_dir: Path,
    filename: str | None = None,
    downloader: str | None = None,
    max_retries: int = 3,
) -> Path | None:
    """下载视频（自动选择下载工具）
    
    Args:
        url: 视频链接
        output_dir: 输出目录
        filename: 指定文件名
        downloader: 指定下载工具 ('you-get', 'yt-dlp')
        max_retries: 最大重试次数
        
    Returns:
        下载的文件路径，失败返回None
    """
    # 如果没有指定下载工具，自动检测
    if downloader is None:
        downloader = check_downloader()
        if downloader is None:
            print("[错误] 未找到可用的下载工具，请安装 you-get 或 yt-dlp:")
            print("  pip install you-get")
            print("  pip install yt-dlp")
            return None
    
    # 重试循环
    for attempt in range(max_retries):
        if attempt > 0:
            wait_time = 2 ** attempt  # 指数退避
            print(f"[重试] 第 {attempt + 1} 次尝试，等待 {wait_time}s...")
            time.sleep(wait_time)
        
        result = None
        if downloader == 'you-get':
            result = download_with_youget(url, output_dir, filename)
        elif downloader in ['yt-dlp', 'youtube-dl']:
            result = download_with_ytdlp(url, output_dir, filename)
        
        if result is not None:
            return result
    
    print(f"[失败] 下载失败，已达最大重试次数 ({max_retries})")
    return None


def batch_download_from_file(
    link_file: Path,
    output_dir: Path,
    max_concurrent: int = 1,  # 默认单视频流式处理
    downloader: str | None = None,
) -> list[tuple[str, Path | None]]:
    """从文件批量下载视频
    
    Args:
        link_file: 包含视频链接的文本文件（每行一个）
        output_dir: 输出目录
        max_concurrent: 同时下载的最大视频数（默认为1，流式处理）
        downloader: 指定下载工具
        
    Returns:
        (url, downloaded_path) 列表
    """
    # 读取链接
    urls = []
    with open(link_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                urls.append(line)
    
    print(f"[信息] 读取到 {len(urls)} 个视频链接")
    print(f"[模式] {'流式处理（推荐）' if max_concurrent == 1 else f'批量下载（并发: {max_concurrent}）'}")
    
    results = []
    
    for i, url in enumerate(urls, 1):
        print(f"\n{'='*60}")
        print(f"[进度] {i}/{len(urls)}: {url[:60]}...")
        print('='*60)
        
        video_id = extract_video_id(url)
        filename = f"youku_{i:04d}_{video_id}"
        
        downloaded = download_video(
            url,
            output_dir,
            filename=filename,
            downloader=downloader,
        )
        
        results.append((url, downloaded))
        
        # 流式处理模式：返回路径供调用者立即处理并删除
        if max_concurrent == 1 and downloaded:
            print(f"[提示] 流式模式：请及时处理并删除视频以释放空间")
    
    # 汇总
    success_count = sum(1 for _, path in results if path is not None)
    print(f"\n{'='*60}")
    print(f"[汇总] 成功: {success_count}/{len(urls)}")
    print('='*60)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='下载优酷视频用于AIseeing训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 下载单个视频
  python tools/download_youku_videos.py -u "https://v.youku.com/v_show/id_Xxx.html"
  
  # 从文件批量下载（流式处理）
  python tools/download_youku_videos.py -f video_links.txt -o data/youku_videos
  
  # 指定下载工具
  python tools/download_youku_videos.py -f links.txt --downloader you-get
        """
    )
    parser.add_argument('-u', '--url', help='单个视频链接')
    parser.add_argument('-f', '--file', type=Path, help='包含视频链接的文件（每行一个）')
    parser.add_argument('-o', '--output', type=Path, default=Path('data/youku_videos'),
                        help='输出目录 (默认: data/youku_videos)')
    parser.add_argument('--filename', help='指定输出文件名（不含扩展名）')
    parser.add_argument('--downloader', choices=['you-get', 'yt-dlp'],
                        help='指定下载工具（默认自动检测）')
    parser.add_argument('--max-retries', type=int, default=3,
                        help='下载失败时的最大重试次数 (默认: 3)')
    
    args = parser.parse_args()
    
    if args.url:
        # 单视频下载
        result = download_video(
            args.url,
            args.output,
            filename=args.filename,
            downloader=args.downloader,
            max_retries=args.max_retries,
        )
        if result:
            print(f"\n下载成功: {result}")
        else:
            print("\n下载失败")
            return 1
    
    elif args.file:
        # 批量下载
        if not args.file.exists():
            print(f"[错误] 链接文件不存在: {args.file}")
            return 1
        
        results = batch_download_from_file(
            args.file,
            args.output,
            downloader=args.downloader,
        )
        
        # 保存下载结果日志
        log_file = args.output / 'download_log.txt'
        with open(log_file, 'w') as f:
            f.write(f"# 下载日志\n")
            f.write(f"# 成功: {sum(1 for _, p in results if p)}/{len(results)}\n\n")
            for url, path in results:
                status = "成功" if path else "失败"
                f.write(f"[{status}] {url}\n")
                if path:
                    f.write(f"  -> {path}\n")
        
        print(f"\n日志已保存: {log_file}")
    
    else:
        parser.error("请指定 -u/--url 或 -f/--file")
    
    return 0


if __name__ == '__main__':
    exit(main())
