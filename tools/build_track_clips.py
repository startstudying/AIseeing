from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def build_clips(src: Path, dst: Path, min_frames: int = 16) -> None:
    records = json.loads(src.read_text(encoding='utf-8'))
    grouped: dict[int, list[dict]] = defaultdict(list)
    for frame in records:
        for track in frame.get('tracks', []):
            grouped[track['track_id']].append({
                'frame_index': frame['frame_index'],
                'bbox': track['bbox'],
                'label': track.get('label', 'unknown'),
            })

    clips = []
    for track_id, seq in grouped.items():
        if len(seq) < min_frames:
            continue
        clips.append({
            'track_id': track_id,
            'start_frame': seq[0]['frame_index'],
            'end_frame': seq[-1]['frame_index'],
            'frames': seq,
        })

    dst.write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build temporal clips from tracked classroom detections.')
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--dst', type=Path, required=True)
    parser.add_argument('--min-frames', type=int, default=16)
    args = parser.parse_args()
    build_clips(args.src, args.dst, args.min_frames)
