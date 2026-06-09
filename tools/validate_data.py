from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding='utf-8'))


def validate() -> int:
    required_json_files = [
        ROOT / 'data' / 'action_ontology.json',
        ROOT / 'data' / 'download_sources.json',
        ROOT / 'data' / 'manifest.json',
        ROOT / 'examples' / 'infer_single.json',
        ROOT / 'examples' / 'infer_batch.json',
        ROOT / 'examples' / 'timeline.json',
    ]

    missing = [path for path in required_json_files if not path.exists()]
    if missing:
        for path in missing:
            print(f'[missing] {path.relative_to(ROOT)}')
        return 1

    for path in required_json_files:
        _load_json(path)

    print('data validation passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(validate())
