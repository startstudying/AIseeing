from __future__ import annotations

from typing import Iterable


class ByteTrackAdapter:
    def __init__(self, tracker=None):
        self.tracker = tracker

    def update(self, detections: Iterable[dict]) -> list[dict]:
        if self.tracker is None:
            return [
                {
                    'track_id': idx + 1,
                    'bbox': det['bbox'],
                    'score': det.get('score', 1.0),
                    'label': det.get('label', 'student'),
                }
                for idx, det in enumerate(detections)
            ]

        return self.tracker.update(detections)
