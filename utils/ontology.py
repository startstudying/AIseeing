from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_ONTOLOGY_PATH = Path(__file__).resolve().parents[1] / 'data' / 'action_ontology.json'


def _normalize_key(value: str) -> str:
    return value.strip().lower().replace('-', '_').replace(' ', '_')


@lru_cache(maxsize=None)
def _load_ontology_cached(ontology_path: str) -> dict[str, Any]:
    path = Path(ontology_path)
    payload = json.loads(path.read_text(encoding='utf-8'))

    unified_actions = payload.get('unified_actions', [])
    dataset_mappings = payload.get('dataset_mappings', {})
    normalized_mappings: dict[str, dict[str, str]] = {}

    for dataset_name, mapping in dataset_mappings.items():
        normalized_mappings[_normalize_key(dataset_name)] = {
            _normalize_key(source_label): _normalize_key(target_label)
            for source_label, target_label in mapping.items()
        }

    return {
        'path': str(path),
        'unified_actions': [_normalize_key(action) for action in unified_actions],
        'dataset_mappings': normalized_mappings,
    }


def load_ontology(ontology_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(ontology_path) if ontology_path else DEFAULT_ONTOLOGY_PATH
    return _load_ontology_cached(str(path.resolve()))


def map_label(dataset_name: str, source_label: str, ontology_path: str | Path | None = None) -> str:
    ontology = load_ontology(ontology_path)
    dataset_key = _normalize_key(dataset_name)
    label_key = _normalize_key(source_label)
    mapping = ontology['dataset_mappings'].get(dataset_key, {})
    return mapping.get(label_key, 'unknown')


def get_unified_actions(ontology_path: str | Path | None = None) -> list[str]:
    ontology = load_ontology(ontology_path)
    return list(ontology['unified_actions'])
