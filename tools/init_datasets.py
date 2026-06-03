from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DATASET_TEMPLATES = {
    'scbehavior': {
        'readme': 'Place original SCBehavior images and annotations here before conversion.',
        'required_paths': [
            ROOT / 'data' / 'scbehavior' / 'images',
            ROOT / 'data' / 'scbehavior' / 'annotations',
        ],
    },
    'sav': {
        'readme': 'Place SAV classroom video clips and annotation files here.',
        'required_paths': [
            ROOT / 'data' / 'sav' / 'videos',
            ROOT / 'data' / 'sav' / 'annotations',
        ],
    },
    'eduaction': {
        'readme': 'Place EduAction video clips and labels here.',
        'required_paths': [
            ROOT / 'data' / 'eduaction' / 'videos',
            ROOT / 'data' / 'eduaction' / 'annotations',
        ],
    },
    'daisee': {
        'readme': 'Place DAiSEE videos and labels here. Do not redistribute this dataset.',
        'required_paths': [
            ROOT / 'data' / 'daisee' / 'videos',
            ROOT / 'data' / 'daisee' / 'annotations',
        ],
    },
}


def init_dataset(name: str) -> None:
    template = DATASET_TEMPLATES[name]
    for path in template['required_paths']:
        path.mkdir(parents=True, exist_ok=True)
    note_path = ROOT / 'data' / name / 'README.txt'
    note_path.write_text(template['readme'] + '\n', encoding='utf-8')


def write_manifest() -> None:
    manifest = {
        name: {
            'paths': [str(path.relative_to(ROOT)) for path in cfg['required_paths']],
            'note': cfg['readme'],
        }
        for name, cfg in DATASET_TEMPLATES.items()
    }
    (ROOT / 'data' / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')


def is_empty_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return True
    return not any(path.iterdir())


def write_dataset_status() -> None:
    status = {}
    for name, cfg in DATASET_TEMPLATES.items():
        entries = []
        all_exist = True
        all_empty = True
        for path in cfg['required_paths']:
            exists = path.exists() and path.is_dir()
            empty = is_empty_dir(path)
            entries.append(
                {
                    'path': str(path.relative_to(ROOT)),
                    'exists': exists,
                    'empty': empty,
                }
            )
            all_exist = all_exist and exists
            all_empty = all_empty and empty

        status[name] = {
            'all_required_paths_exist': all_exist,
            'all_required_paths_empty': all_empty,
            'paths': entries,
        }

    (ROOT / 'data' / 'dataset_status.json').write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Initialize local dataset folders and notes.')
    parser.add_argument('--dataset', choices=sorted(DATASET_TEMPLATES.keys()) + ['all'], default='all')
    args = parser.parse_args()

    targets = DATASET_TEMPLATES.keys() if args.dataset == 'all' else [args.dataset]
    for name in targets:
        init_dataset(name)
    write_manifest()
    write_dataset_status()
    (ROOT / 'data' / '_downloads').mkdir(parents=True, exist_ok=True)
