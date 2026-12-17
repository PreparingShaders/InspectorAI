"""Скачивание видео из Instagram Reels через yt-dlp.

Нужно, чтобы бот мог отправить ролик в Telegram как обычное видео, которое
проигрывается прямо в чате, а не полагаться на превью ссылки.
"""
from __future__ import annotations

import asyncio
import logging
import os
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

        return {
            "path": str(path),
            "width": info.get("width"),
            "height": info.get("height"),
            "duration": info.get("duration"),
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
