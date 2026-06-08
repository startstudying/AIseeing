from tools.download_youku_videos import check_downloader


def test_check_downloader_returns_none_when_path_has_no_downloaders(monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")

    assert check_downloader() is None
