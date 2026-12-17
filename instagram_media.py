"""Скачивание видео из Instagram Reels через yt-dlp.

Нужно, чтобы бот мог отправить ролик в Telegram как обычное видео, которое
проигрывается прямо в чате, а не полагаться на превью ссылки.
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Отдельная ссылка на sleep, чтобы тесты могли не ждать реальные паузы.
_sleep = time.sleep

DEFAULT_MAX_VIDEO_MB = 45
DEFAULT_MAX_CONCURRENT = 2
DEFAULT_MAX_ATTEMPTS = 3

# Ограничиваем число одновременных загрузок, чтобы не забивать канал/CPU.
_SEMAPHORE = threading.BoundedSemaphore(
    max(1, int(os.getenv("INSTAGRAM_MAX_CONCURRENT", str(DEFAULT_MAX_CONCURRENT))))
)


class InstagramMediaError(RuntimeError):
    """Не удалось получить видео из Instagram."""


def _max_video_bytes() -> int:
    try:
        mb = int(os.getenv("INSTAGRAM_MAX_VIDEO_MB", str(DEFAULT_MAX_VIDEO_MB)))
    except ValueError:
        mb = DEFAULT_MAX_VIDEO_MB
    return max(1, mb) * 1024 * 1024


_MP4_CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}


def _iter_mp4_boxes(buf: bytes, start: int = 0, end: int | None = None):
    """Итерирует ISO BMFF-боксы (mp4) в диапазоне [start, end)."""
    end = len(buf) if end is None else end
    i = start
    while i + 8 <= end:
        size, box_type = struct.unpack(">I4s", buf[i:i + 8])
        header = 8
        if size == 1:
            if i + 16 > end:
                break
            size = struct.unpack(">Q", buf[i + 8:i + 16])[0]
            header = 16
        elif size == 0:
            size = end - i
        if size < header or i + size > end:
            break
        yield box_type, i + header, i + size
        i += size


def _find_mp4_boxes(buf: bytes, start: int, end: int, target: bytes):
    for box_type, payload_start, box_end in _iter_mp4_boxes(buf, start, end):
        if box_type == target:
            yield payload_start, box_end
        if box_type in _MP4_CONTAINER_BOXES:
            yield from _find_mp4_boxes(buf, payload_start, box_end, target)


def _parse_tkhd_dims(payload: bytes) -> tuple[int, int] | None:
    if len(payload) < 84:
        return None
    version = payload[0]
    if version == 1:
        if len(payload) < 96:
            return None
        matrix_off, dims_off = 52, 88
    else:
        matrix_off, dims_off = 40, 76
    matrix = struct.unpack(">9i", payload[matrix_off:matrix_off + 36])
    width_raw, height_raw = struct.unpack(">II", payload[dims_off:dims_off + 8])
    width, height = width_raw / 65536.0, height_raw / 65536.0
    if width <= 0 or height <= 0:
        return None
    # Если дорожка повёрнута на 90/270 градусов, реальные пропорции меняются местами.
    a, b, c, d = matrix[0], matrix[1], matrix[3], matrix[4]
    half = 65536 * 0.5
    rotated = abs(a) < half and abs(d) < half and abs(b) > half and abs(c) > half
    w, h = int(round(width)), int(round(height))
    if rotated:
        w, h = h, w
    return w, h


def _probe_mp4_metadata(path: str) -> dict[str, Any]:
    """Достаёт реальные ширину, высоту и длительность из mp4.

    yt-dlp для progressive-форматов Instagram (format_id 1/2/3) не отдаёт
    width/height/duration, а без них Telegram на телефоне может растянуть
    вертикальный ролик в квадрат.
    """
    result: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            pos = 0
            moov: bytes | None = None
            while pos + 8 <= file_size:
                f.seek(pos)
                header = f.read(8)
                if len(header) < 8:
                    break
                size, box_type = struct.unpack(">I4s", header)
                header_size = 8
                if size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    size = struct.unpack(">Q", ext)[0]
                    header_size = 16
                elif size == 0:
                    size = file_size - pos
                if size < header_size or pos + size > file_size:
                    break
                if box_type == b"moov":
                    f.seek(pos + header_size)
                    moov = f.read(size - header_size)
                    break
                pos += size

        if not moov:
            return result

        for payload_start, box_end in _find_mp4_boxes(moov, 0, len(moov), b"mvhd"):
            payload = moov[payload_start:box_end]
            if len(payload) >= 20:
                if payload[0] == 1 and len(payload) >= 32:
                    timescale = struct.unpack(">I", payload[20:24])[0]
                    duration = struct.unpack(">Q", payload[24:32])[0]
                else:
                    timescale = struct.unpack(">I", payload[12:16])[0]
                    duration = struct.unpack(">I", payload[16:20])[0]
                if timescale > 0 and duration > 0:
                    result["duration"] = int(round(duration / timescale))
            break

        for box_type, trak_start, trak_end in _iter_mp4_boxes(moov):
            if box_type != b"trak":
                continue
            is_video = False
            for hs, he in _find_mp4_boxes(moov, trak_start, trak_end, b"hdlr"):
                handler = moov[hs:he]
                if len(handler) >= 12 and handler[8:12] == b"vide":
                    is_video = True
                    break
            if not is_video:
                continue
            for ts, te in _find_mp4_boxes(moov, trak_start, trak_end, b"tkhd"):
                dims = _parse_tkhd_dims(moov[ts:te])
                if dims:
                    result["width"], result["height"] = dims
                    return result
    except Exception:
        logger.debug("Не удалось прочитать метаданные mp4: %s", path, exc_info=True)
    return result


def _format_selector() -> str:
    """Выбирает скачиваемый одним файлом mp4 (видео+звук), без DASH-дорожек.

    Для DASH-форматов нужен ffmpeg, чтобы склеить видео и аудио, а на сервере
    его может не быть. Progressive-форматы Instagram (format_id 1/2/3) уже
    содержат и видео, и звук.
    """
    return (
        "best[format_id!^=dash][ext=mp4]/"
        "best[format_id!^=dash]/"
        "best[ext=mp4]/"
        "best"
    )


def _download_sync(
    url: str,
    dest_dir: str,
    progress_callback=None,
) -> dict[str, Any]:
    try:
        import yt_dlp
    except ImportError as e:
        raise InstagramMediaError("yt-dlp не установлен") from e

    if not _SEMAPHORE.acquire(timeout=90):
        raise InstagramMediaError("слишком много одновременных загрузок")
    try:
        max_bytes = _max_video_bytes()
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "noplaylist": True,
            "outtmpl": os.path.join(dest_dir, "reel.%(ext)s"),
            "format": _format_selector(),
            "max_filesize": max_bytes,
            "retries": 2,
            "fragment_retries": 2,
            "socket_timeout": 20,
            "restrictfilenames": True,
            "overwrites": True,
            # yt-dlp по умолчанию проверяет TLS только по certifi и игнорирует
            # системные сертификаты и SSL_CERT_FILE. На машинах с Kaspersky
            # (или другим TLS-прокси) это даёт CERTIFICATE_VERIFY_FAILED.
            "compat_opts": ["no-certifi"],
        }
        if progress_callback is not None:
            def _progress_hook(data: dict[str, Any]) -> None:
                try:
                    status = data.get("status")
                    if status == "downloading":
                        total = data.get("total_bytes") or data.get("total_bytes_estimate")
                        downloaded = data.get("downloaded_bytes") or 0
                        percent = (
                            min(99, int(downloaded * 100 / total))
                            if total
                            else None
                        )
                        progress_callback({
                            "status": "downloading",
                            "percent": percent,
                            "downloaded_bytes": downloaded,
                            "total_bytes": total,
                        })
                    elif status == "finished":
                        progress_callback({"status": "finished", "percent": 100})
                except Exception:
                    logger.debug("progress hook error", exc_info=True)

            opts["progress_hooks"] = [_progress_hook]
        cookies = (os.getenv("INSTAGRAM_COOKIES_FILE") or "").strip()
        if cookies:
            cookie_path = Path(cookies).expanduser()
            if cookie_path.is_file():
                opts["cookiefile"] = str(cookie_path)
            else:
                logger.warning("INSTAGRAM_COOKIES_FILE не найден: %s", cookie_path)

        info = None
        last_error: Exception | None = None
        for attempt in range(1, DEFAULT_MAX_ATTEMPTS + 1):
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                last_error = None
                break
            except Exception as e:
                last_error = e
                # Частично скачанный файл от неудачной попытки не должен
                # смешиваться со следующей попыткой.
                for leftover in Path(dest_dir).glob("reel.*"):
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
                if attempt < DEFAULT_MAX_ATTEMPTS:
                    logger.warning(
                        "Instagram Reels: попытка %s/%s не удалась (%s), пробую ещё раз",
                        attempt,
                        DEFAULT_MAX_ATTEMPTS,
                        (str(e) or type(e).__name__).splitlines()[0][:200],
                    )
                    _sleep(0.8 * attempt)
        if last_error is not None:
            raise InstagramMediaError(
                str(last_error) or type(last_error).__name__
            ) from last_error
        if info is None:
            raise InstagramMediaError("Instagram не вернул данные видео")

        if not isinstance(info, dict):
            raise InstagramMediaError("Instagram не вернул данные видео")
        if info.get("_type") == "playlist":
            entries = [e for e in (info.get("entries") or []) if isinstance(e, dict)]
            if not entries:
                raise InstagramMediaError("в публикации нет видео")
            info = entries[0]

        if info.get("vcodec") == "none":
            raise InstagramMediaError("Instagram вернул только аудио")
        if info.get("acodec") == "none":
            # Видео без звука из DASH-дорожки — лучше показать превью ссылки,
            # чем отправить обрезанный ролик.
            raise InstagramMediaError("нет видео со звуком (нужен ffmpeg)")

        files = [
            p
            for p in Path(dest_dir).iterdir()
            if p.is_file()
            and p.suffix.lower() in (".mp4", ".m4v", ".mov", ".webm")
            and p.stat().st_size > 0
        ]
        if not files:
            raise InstagramMediaError("файл видео не найден")

        path = max(files, key=lambda p: p.stat().st_size)
        size = path.stat().st_size
        if size > max_bytes:
            raise InstagramMediaError(f"видео слишком большое ({size} байт)")

        with open(path, "rb") as f:
            head = f.read(12)
        is_mp4 = len(head) >= 8 and head[4:8] == b"ftyp"
        is_webm = len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3"
        if not (is_mp4 or is_webm):
            raise InstagramMediaError("файл не похож на видео")

        probe = _probe_mp4_metadata(str(path))
        return {
            "path": str(path),
            "width": info.get("width") or probe.get("width"),
            "height": info.get("height") or probe.get("height"),
            "duration": info.get("duration") or probe.get("duration"),
            "uploader": info.get("uploader") or info.get("channel"),
            "title": info.get("title"),
            "webpage_url": info.get("webpage_url") or url,
        }
    finally:
        _SEMAPHORE.release()


async def download_instagram_reel(
    url: str,
    dest_dir: str,
    progress_callback=None,
) -> dict[str, Any]:
    """Скачивает Reels в dest_dir, не блокируя event loop бота.

    progress_callback вызывается из рабочего потока с dict вида
    {"status": "downloading", "percent": int | None, ...} или
    {"status": "finished", "percent": 100}.
    """
    return await asyncio.to_thread(
        _download_sync, url, dest_dir, progress_callback
    )
