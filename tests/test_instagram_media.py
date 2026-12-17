import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import instagram_media


def _box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", len(payload) + 8, box_type) + payload


def _make_mp4(
    width: int = 576,
    height: int = 1024,
    duration_sec: int = 71,
    matrix=None,
) -> bytes:
    mvhd = bytearray(100)
    struct.pack_into(">I", mvhd, 12, 1000)
    struct.pack_into(">I", mvhd, 16, duration_sec * 1000)
    tkhd = bytearray(84)
    struct.pack_into(">I", tkhd, 12, 1)
    struct.pack_into(">I", tkhd, 20, duration_sec * 1000)
    struct.pack_into(
        ">9i",
        tkhd,
        40,
        *(matrix or (65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824)),
    )
    struct.pack_into(">II", tkhd, 76, width << 16, height << 16)
    hdlr = bytearray(24)
    hdlr[8:12] = b"vide"
    trak = _box(b"tkhd", bytes(tkhd)) + _box(b"mdia", _box(b"hdlr", bytes(hdlr)))
    moov = _box(b"moov", _box(b"mvhd", bytes(mvhd)) + _box(b"trak", trak))
    return _box(b"ftyp", b"isom" + b"\x00" * 8) + moov


def test_probe_mp4_metadata_reads_dimensions_and_duration(tmp_path):
    path = tmp_path / "reel.mp4"
    path.write_bytes(_make_mp4(width=576, height=1024, duration_sec=71))

    assert instagram_media._probe_mp4_metadata(str(path)) == {
        "duration": 71,
        "width": 576,
        "height": 1024,
    }


def test_probe_mp4_metadata_swaps_rotated_track(tmp_path):
    path = tmp_path / "rotated.mp4"
    rotated_matrix = (0, 65536, 0, -65536, 0, 0, 0, 0, 1073741824)
    path.write_bytes(
        _make_mp4(width=1024, height=576, duration_sec=10, matrix=rotated_matrix)
    )

    meta = instagram_media._probe_mp4_metadata(str(path))
    assert meta["width"] == 576 and meta["height"] == 1024


def test_probe_mp4_metadata_handles_garbage(tmp_path):
    path = tmp_path / "bad.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    assert instagram_media._probe_mp4_metadata(str(path)) == {}
    assert instagram_media._probe_mp4_metadata(str(tmp_path / "missing.mp4")) == {}


def _fake_ytdlp(
    monkeypatch,
    *,
    info=None,
    write=True,
    filename="reel.mp4",
    events=None,
    fail_times=0,
):
    captured = {"attempts": 0}

    class FakeYDL:
        def __init__(self, opts):
            captured["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            captured["attempts"] += 1
            if captured["attempts"] <= fail_times:
                raise RuntimeError("empty media response")
            if write:
                dest = Path(captured["opts"]["outtmpl"].replace("%(ext)s", "mp4"))
                if filename != dest.name:
                    dest = dest.with_name(filename)
                dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)
            for event in events or []:
                for hook in captured["opts"].get("progress_hooks") or []:
                    hook(event)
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
    assert opts["compat_opts"] == ["no-certifi"]


def test_download_sync_fills_missing_dims_from_mp4(monkeypatch, tmp_path):
    mp4 = _make_mp4(width=576, height=1024, duration_sec=71)
    captured = _fake_ytdlp(
        monkeypatch,
        info={"width": None, "height": None, "duration": None},
    )

    class FakeYDLWithRealMp4:
        def __init__(self, opts):
            captured["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            dest = Path(captured["opts"]["outtmpl"].replace("%(ext)s", "mp4"))
            dest.write_bytes(mp4)
            return {
                "width": None,
                "height": None,
                "duration": None,
                "vcodec": "avc1",
                "acodec": None,
                "webpage_url": url,
            }

    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = FakeYDLWithRealMp4
    monkeypatch.setitem(sys.modules, "yt_dlp", module)

    media = instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/", str(tmp_path)
    )

    assert media["width"] == 576
    assert media["height"] == 1024
    assert media["duration"] == 71


def test_download_sync_retries_transient_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(instagram_media, "_sleep", lambda seconds: None)
    captured = _fake_ytdlp(monkeypatch, fail_times=2)

    media = instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/", str(tmp_path)
    )

    assert captured["attempts"] == 3
    assert Path(media["path"]).is_file()


def test_download_sync_gives_up_after_max_attempts(monkeypatch, tmp_path):
    monkeypatch.setattr(instagram_media, "_sleep", lambda seconds: None)
    captured = _fake_ytdlp(monkeypatch, fail_times=10)

    with pytest.raises(instagram_media.InstagramMediaError, match="empty media"):
        instagram_media._download_sync(
            "https://www.instagram.com/reel/ABC/", str(tmp_path)
        )

    assert captured["attempts"] == instagram_media.DEFAULT_MAX_ATTEMPTS


def test_download_sync_reports_progress_percent(monkeypatch, tmp_path):
    events = [
        {"status": "downloading", "downloaded_bytes": 50, "total_bytes": 200},
        {
            "status": "downloading",
            "downloaded_bytes": 150,
            "total_bytes_estimate": 200,
        },
        {"status": "downloading", "downloaded_bytes": 10},
        {"status": "finished"},
    ]
    _fake_ytdlp(monkeypatch, events=events)
    seen = []

    instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/",
        str(tmp_path),
        progress_callback=seen.append,
    )

    assert seen[0]["status"] == "downloading"
    assert seen[0]["percent"] == 25
    assert seen[0]["downloaded_bytes"] == 50
    assert seen[0]["total_bytes"] == 200
    assert seen[1]["percent"] == 75
    assert seen[2]["percent"] is None
    assert seen[3] == {"status": "finished", "percent": 100}


def test_progress_callback_errors_do_not_break_download(monkeypatch, tmp_path):
    _fake_ytdlp(monkeypatch, events=[{"status": "finished"}])

    def broken_callback(info):
        raise RuntimeError("boom")

    media = instagram_media._download_sync(
        "https://www.instagram.com/reel/ABC/",
        str(tmp_path),
        progress_callback=broken_callback,
    )
    assert Path(media["path"]).is_file()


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
