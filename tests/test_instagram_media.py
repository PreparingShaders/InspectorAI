import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import instagram_media


def _fake_ytdlp(monkeypatch, *, info=None, write=True, filename="reel.mp4"):
    captured = {}

    class FakeYDL:
        def __init__(self, opts):
            captured["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            if write:
                dest = Path(captured["opts"]["outtmpl"].replace("%(ext)s", "mp4"))
                if filename != dest.name:
                    dest = dest.with_name(filename)
                dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)
            result = {
                "width": 720,
                "height": 1280,
                "vcodec": "avc1",
                "acodec": None,
                "webpage_url": url,
            }
            if info:
                result.update(info)
            return result

    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = FakeYDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)
    return captured


def test_download_sync_picks_progressive_mp4(monkeypatch, tmp_path):
    captured = _fake_ytdlp(monkeypatch)

    media = instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/", str(tmp_path)
    )

    path = Path(media["path"])
    assert path.is_file()
    assert media["width"] == 720
    assert media["webpage_url"] == "https://www.instagram.com/reel/ABC/"
    opts = captured["opts"]
    assert "format_id!^=dash" in opts["format"]
    assert opts["max_filesize"] == 45 * 1024 * 1024
    assert opts["noplaylist"] is True


def test_download_sync_respects_cookies_file(monkeypatch, tmp_path):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setenv("INSTAGRAM_COOKIES_FILE", str(cookies))
    captured = _fake_ytdlp(monkeypatch)

    instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/", str(tmp_path)
    )

    assert captured["opts"]["cookiefile"] == str(cookies)


def test_download_sync_rejects_bad_or_missing_file(monkeypatch, tmp_path):
    _fake_ytdlp(monkeypatch, write=False)
    with pytest.raises(instagram_media.InstagramMediaError):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )

    _fake_ytdlp(monkeypatch, filename="reel.txt")
    with pytest.raises(instagram_media.InstagramMediaError):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path / "sub")
            if (tmp_path / "sub").mkdir() is None else str(tmp_path)
        )


def test_download_sync_rejects_video_only_dash_and_oversize(monkeypatch, tmp_path):
    _fake_ytdlp(monkeypatch, info={"acodec": "none"})
    with pytest.raises(instagram_media.InstagramMediaError, match="ffmpeg"):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )

    d = tmp_path / "big"
    d.mkdir()
    _fake_ytdlp(monkeypatch)
    monkeypatch.setattr(instagram_media, "_max_video_bytes", lambda: 50)
    with pytest.raises(instagram_media.InstagramMediaError, match="большое"):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(d)
        )


def test_download_sync_without_ytdlp_raises(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "yt_dlp", None)
    with pytest.raises(instagram_media.InstagramMediaError, match="yt-dlp"):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )


def test_download_sync_handles_playlist_and_audio_only(monkeypatch, tmp_path):
    _fake_ytdlp(monkeypatch, info={"_type": "playlist", "entries": []})
    with pytest.raises(instagram_media.InstagramMediaError):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )

    _fake_ytdlp(monkeypatch, info={"vcodec": "none"})
    with pytest.raises(instagram_media.InstagramMediaError, match="аудио"):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )
