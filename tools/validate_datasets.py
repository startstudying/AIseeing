from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / 'data' / 'manifest.json'
DATA_DIR = ROOT / 'data'
SPLITS_DIR = DATA_DIR / 'classroom_format' / 'splits'


def load_manifest() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not MANIFEST_PATH.exists():
        return {}, [f'missing manifest: {MANIFEST_PATH}']

    try:
        content = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
        if not isinstance(content, dict):
            return {}, [f'invalid manifest content: expected object, got {type(content).__name__}']
        return content, []
    except Exception as exc:
        errors.append(f'failed to parse manifest: {exc}')
        return {}, errors


def expected_splits_for_dataset(dataset_name: str) -> list[Path]:
    if dataset_name == 'scbehavior':
        return []
    if dataset_name == 'sav':
        return [SPLITS_DIR / 'sav_train.txt', SPLITS_DIR / 'sav_val.txt']
    if dataset_name == 'eduaction':
        return [SPLITS_DIR / 'eduaction_train.txt', SPLITS_DIR / 'eduaction_val.txt']
    if dataset_name == 'daisee':
        return [SPLITS_DIR / 'daisee_train.json', SPLITS_DIR / 'daisee_val.json']
    return []


def check_dataset_yaml(dataset_name: str) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []
    yaml_path = DATA_DIR / dataset_name / 'dataset.yaml'
    if not yaml_path.exists():
        errors.append(f'missing dataset.yaml: {yaml_path}')
        return warnings, errors

    try:
        parsed = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    except Exception as exc:
        errors.append(f'invalid yaml in {yaml_path}: {exc}')
        return warnings, errors

    if not isinstance(parsed, dict):
        errors.append(f'invalid dataset.yaml structure at {yaml_path}: expected mapping')
        return warnings, errors

    expected_layout = parsed.get('expected_layout')
    if not isinstance(expected_layout, dict):
        errors.append(f'missing or invalid expected_layout in {yaml_path}')
        return warnings, errors

    for key, rel_path in expected_layout.items():
        if not isinstance(rel_path, str):
            warnings.append(f'{yaml_path}: expected_layout.{key} is not string')
            continue
        abs_path = ROOT / rel_path
        if not abs_path.exists():
            warnings.append(f'missing expected path from dataset.yaml: {rel_path}')

    return warnings, errors


def validate(dataset: str) -> int:
    print('=== 数据集校验报告 ===')
    print(f'项目根目录: {ROOT}')

    manifest, manifest_errors = load_manifest()
    all_errors: list[str] = list(manifest_errors)
    all_warnings: list[str] = []

    selected = list(manifest.keys()) if dataset == 'all' else [dataset]
    if dataset != 'all' and dataset not in manifest:
        all_errors.append(f'dataset `{dataset}` not found in manifest.json')

    print('\n[1/3] 目录结构检查')
    for name in selected:
        cfg = manifest.get(name)
        if not isinstance(cfg, dict):
            all_errors.append(f'{name}: invalid manifest item')
            continue
        paths = cfg.get('paths')
        if not isinstance(paths, list):
            all_errors.append(f'{name}: manifest.paths must be a list')
            continue

        for rel in paths:
            abs_path = ROOT / rel
            if not abs_path.exists():
                all_errors.append(f'{name}: missing required path {rel}')
                continue
            if not abs_path.is_dir():
                all_errors.append(f'{name}: required path is not directory {rel}')
                continue
            if not any(abs_path.iterdir()):
                all_warnings.append(f'{name}: required directory is empty {rel}')

        warnings, errors = check_dataset_yaml(name)
        all_warnings.extend([f'{name}: {w}' for w in warnings])
        all_errors.extend([f'{name}: {e}' for e in errors])

    print('\n[2/3] manifest 检查')
    if manifest_errors:
        for err in manifest_errors:
            print(f'  [ERR] {err}')
    else:
        print(f'  [OK] manifest found: {MANIFEST_PATH}')
        print(f'  [OK] dataset entries: {len(manifest)}')

    print('\n[3/3] splits 检查')
    for name in selected:
        for split_path in expected_splits_for_dataset(name):
            rel = split_path.relative_to(ROOT)
            if not split_path.exists():
                all_errors.append(f'{name}: missing split file {rel}')
                continue
            if split_path.stat().st_size == 0:
                all_warnings.append(f'{name}: split file is empty {rel}')
            print(f'  [OK] {rel}')

    print('\n=== 结果汇总 ===')
    if all_errors:
        print(f'错误: {len(all_errors)}')
        for msg in all_errors:
            print(f'  - {msg}')
    else:
        print('错误: 0')

    if all_warnings:
        print(f'警告: {len(all_warnings)}')
        for msg in all_warnings:
            print(f'  - {msg}')
    else:
        print('警告: 0')

    if all_errors:
        print('\n状态: FAILED')
        return 1

    print('\n状态: PASSED')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate dataset layout, manifest, and split files.')
    parser.add_argument('--dataset', choices=['all', 'scbehavior', 'sav', 'eduaction', 'daisee'], default='all')
    args = parser.parse_args()

    raise SystemExit(validate(args.dataset))
