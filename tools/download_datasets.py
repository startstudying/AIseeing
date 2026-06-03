from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent.parent
SOURCES_PATH = ROOT / 'data' / 'download_sources.json'
CHUNK_SIZE = 1024 * 1024


def load_sources() -> dict:
    return json.loads(SOURCES_PATH.read_text(encoding='utf-8'))


def dir_is_non_empty(path: Path) -> bool:
    return path.exists() and path.is_dir() and any(path.iterdir())


def sanitize_name(name: str) -> str:
    return ''.join(ch if ch.isalnum() else '_' for ch in name)


def source_marker_path(target_dir: Path, source_name: str) -> Path:
    marker_dir = target_dir / '.download_state'
    return marker_dir / f'{sanitize_name(source_name)}.done'


def mark_source_done(target_dir: Path, source_name: str, dry_run: bool) -> None:
    if dry_run:
        return
    marker = source_marker_path(target_dir, source_name)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text('ok\n', encoding='utf-8')


def should_skip_source(target_dir: Path, source_name: str, skip_existing: bool) -> bool:
    if not skip_existing:
        return False
    marker = source_marker_path(target_dir, source_name)
    if marker.exists():
        return True
    return False


def download_file(url: str, dst: Path, dry_run: bool = False) -> None:
    if dry_run:
        print(f'[dry-run] would download {url} -> {dst}')
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url) as response, dst.open('wb') as f:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            f.write(chunk)


def extract_zip(archive_path: Path, target_dir: Path, strip_top_level: bool, dry_run: bool = False) -> None:
    if dry_run:
        print(f'[dry-run] would extract {archive_path} -> {target_dir}')
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(archive_path, 'r') as zf:
            zf.extractall(tmp_dir)

        extracted_root = tmp_dir
        children = [p for p in tmp_dir.iterdir()]
        if strip_top_level and len(children) == 1 and children[0].is_dir():
            extracted_root = children[0]

        for item in extracted_root.iterdir():
            dst = target_dir / item.name
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.move(str(item), str(dst))


def clone_repo(url: str, target_dir: Path, dry_run: bool = False) -> None:
    if dry_run:
        print(f'[dry-run] would clone {url} -> {target_dir}')
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--depth', '1', url, str(target_dir)], check=True)


def extract_drive_file_id(url: str) -> str:
    parsed = urlparse(url)
    if 'id=' in parsed.query:
        return parse_qs(parsed.query)['id'][0]
    parts = [part for part in parsed.path.split('/') if part]
    if 'd' in parts:
        idx = parts.index('d')
        if idx + 1 < len(parts):
            return parts[idx + 1]
    raise ValueError(f'Unable to parse Google Drive file id from: {url}')


def download_gdrive(url: str, dst: Path, dry_run: bool = False) -> None:
    errors: list[str] = []

    if shutil.which('gdown'):
        if dry_run:
            print(f'[dry-run] would use gdown {url} -O {dst}')
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(['gdown', '--fuzzy', url, '--output', str(dst)], check=True)
            return
        except subprocess.CalledProcessError as exc:
            errors.append(f'gdown failed: {exc}')
    else:
        errors.append('gdown not available in current environment')

    try:
        file_id = extract_drive_file_id(url)
        direct_url = f'https://drive.google.com/uc?export=download&id={file_id}'
        download_file(direct_url, dst, dry_run=dry_run)
        return
    except Exception as exc:
        errors.append(f'direct download failed: {exc}')

    raise RuntimeError('; '.join(errors))


def print_manual_hint(dataset_name: str, dataset_cfg: dict) -> None:
    manual_message = dataset_cfg.get('manual_message')
    if manual_message:
        print(f'[{dataset_name}] 手动处理建议: {manual_message}')
    if dataset_cfg.get('url'):
        print(f'[{dataset_name}] 参考链接: {dataset_cfg["url"]}')
    if dataset_cfg.get('form_url'):
        print(f'[{dataset_name}] 申请链接: {dataset_cfg["form_url"]}')


def install_single_source(
    dataset_name: str,
    source_name: str,
    cfg: dict,
    base_target: Path,
    skip_existing: bool,
    dry_run: bool,
) -> None:
    source_type = cfg['type']
    target_dir = base_target / cfg.get('target_subdir', '')

    if should_skip_source(target_dir, source_name, skip_existing):
        print(f'[{source_name}] skip-existing: already marked as installed')
        return

    if source_type == 'git':
        if target_dir.exists():
            print(f'[{source_name}] target exists, skip to avoid deleting existing data: {target_dir}')
            print(f'[{source_name}] 如需重新拉取，请手动备份并删除目录后重试。')
            mark_source_done(target_dir, source_name, dry_run)
            return
        print(f'[{source_name}] cloning {cfg["url"]} -> {target_dir}')
        clone_repo(cfg['url'], target_dir, dry_run=dry_run)
        mark_source_done(target_dir, source_name, dry_run)
        return

    if source_type in {'archive', 'gdrive'}:
        if skip_existing and dir_is_non_empty(target_dir):
            print(f'[{source_name}] skip-existing: target dir already has files: {target_dir}')
            mark_source_done(target_dir, source_name, dry_run)
            return

        downloads_dir = ROOT / 'data' / '_downloads'
        archive_path = downloads_dir / cfg['archive_name']
        if source_type == 'gdrive':
            print(f'[{source_name}] downloading Google Drive file -> {archive_path}')
            download_gdrive(cfg['url'], archive_path, dry_run=dry_run)
        else:
            print(f'[{source_name}] downloading {cfg["url"]} -> {archive_path}')
            download_file(cfg['url'], archive_path, dry_run=dry_run)

        print(f'[{source_name}] extracting to {target_dir}')
        extract_zip(archive_path, target_dir, cfg.get('strip_top_level', False), dry_run=dry_run)
        mark_source_done(target_dir, source_name, dry_run)
        return

    raise ValueError(f'Unsupported source type: {source_type}')


def install_dataset(name: str, cfg: dict, skip_existing: bool, dry_run: bool) -> None:
    target_dir = ROOT / cfg['target_dir']

    if cfg['type'] == 'manual':
        print(f'[{name}] manual setup required: {cfg["manual_message"]}')
        print_manual_hint(name, cfg)
        return

    if cfg['type'] == 'multi':
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
        for source in cfg['sources']:
            source_name = f'{name}:{source["name"]}'
            install_single_source(name, source_name, source, target_dir, skip_existing, dry_run)
        return

    # 对于 git 类型，不要提前创建目录
    if cfg['type'] == 'git':
        install_single_source(name, name, cfg, target_dir, skip_existing, dry_run)
        return

    # 其他类型提前创建目录
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
    else:
        print(f'[dry-run] would ensure dataset dir exists: {target_dir}')

    install_single_source(name, name, cfg, target_dir, skip_existing, dry_run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='One-click dataset downloader with git/GDrive/manual support.')
    parser.add_argument('--dataset', choices=['all', 'scbehavior', 'sav', 'eduaction', 'daisee'], default='all')
    parser.add_argument('--skip-existing', action='store_true', help='Skip sources that already exist.')
    parser.add_argument('--dry-run', action='store_true', help='Print actions without modifying local files.')
    args = parser.parse_args()

    sources = load_sources()
    selected = sources.keys() if args.dataset == 'all' else [args.dataset]
    for name in selected:
        try:
            install_dataset(name, sources[name], skip_existing=args.skip_existing, dry_run=args.dry_run)
        except Exception as exc:
            print(f'[{name}] failed: {exc}')
            print_manual_hint(name, sources[name])
