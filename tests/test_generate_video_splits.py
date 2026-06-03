from pathlib import Path

from tools.generate_video_splits import generate_splits


VIDEO_FILES = [
    ('writing', 'a.mp4'),
    ('writing', 'b.mov'),
    ('phone', 'c.mp4'),
    ('phone', 'd.avi'),
]


def _prepare_videos(video_root: Path) -> None:
    for label, filename in VIDEO_FILES:
        path = video_root / label / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')


def test_generate_txt_splits(tmp_path: Path) -> None:
    video_root = tmp_path / 'videos'
    _prepare_videos(video_root)

    train_out = tmp_path / 'splits' / 'train.txt'
    val_out = tmp_path / 'splits' / 'val.txt'

    generate_splits(video_root, train_out, val_out, train_ratio=0.5, seed=7, output_format='txt')

    train_lines = train_out.read_text(encoding='utf-8').strip().splitlines()
    val_lines = val_out.read_text(encoding='utf-8').strip().splitlines()

    assert train_lines[0] == '# video_path label'
    assert val_lines[0] == '# video_path label'
    assert len(train_lines) + len(val_lines) - 2 == 4


def test_generate_json_splits(tmp_path: Path) -> None:
    video_root = tmp_path / 'videos'
    _prepare_videos(video_root)

    train_out = tmp_path / 'splits' / 'train.json'
    val_out = tmp_path / 'splits' / 'val.json'

    generate_splits(video_root, train_out, val_out, train_ratio=0.75, seed=42, output_format='json')

    train_text = train_out.read_text(encoding='utf-8')
    val_text = val_out.read_text(encoding='utf-8')

    assert 'video_path' in train_text
    assert 'label' in train_text
    assert 'video_path' in val_text
