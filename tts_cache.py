"""Персистентный кэш озвученных ответов (OGG/Opus) по хэшу текста и голоса."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import config
from paths import TTS_CACHE_DB

DB_FILE: Path = TTS_CACHE_DB
CACHE_TTL_SECONDS = config.TTS_CACHE_TTL_SECONDS
MAX_ENTRIES = 1000


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS tts_audio (
               cache_key TEXT PRIMARY KEY,
               ogg BLOB NOT NULL,
               duration INTEGER NOT NULL,
               provider TEXT,
               created_at REAL NOT NULL
           )"""
    )
    return conn


def get_cached_audio(cache_key: str, *, ttl_seconds: int | None = None) -> tuple[bytes, int] | None:
    """Возвращает (ogg_bytes, duration_sec), если запись ещё не устарела."""
    if not cache_key:
        return None
    ttl = CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    with _connect() as conn:
        row = conn.execute(
            "SELECT ogg, duration, created_at FROM tts_audio WHERE cache_key = ?",
            (str(cache_key),),
        ).fetchone()
        if not row:
            return None
        if time.time() - float(row["created_at"]) > ttl:
            conn.execute("DELETE FROM tts_audio WHERE cache_key = ?", (str(cache_key),))
            conn.commit()
            return None
        data = bytes(row["ogg"])
        if not data:
            return None
        return data, int(row["duration"] or 1)


def save_cached_audio(cache_key: str, ogg_bytes: bytes, duration: int,
                      provider: str = "") -> None:
    """Сохраняет озвученный ответ и подчищает самые старые записи."""
    if not cache_key or not ogg_bytes:
        return
    with _connect() as conn:
        conn.execute(
            """INSERT INTO tts_audio (cache_key, ogg, duration, provider, created_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   ogg = excluded.ogg,
                   duration = excluded.duration,
                   provider = excluded.provider,
                   created_at = excluded.created_at""",
            (str(cache_key), sqlite3.Binary(ogg_bytes), max(1, int(duration)),
             provider, time.time()),
        )
        conn.execute(
            "DELETE FROM tts_audio WHERE cache_key NOT IN ("
            "SELECT cache_key FROM tts_audio ORDER BY created_at DESC LIMIT ?)",
            (MAX_ENTRIES,),
        )
        conn.commit()


def cleanup_expired(ttl_seconds: int | None = None) -> int:
    """Удаляет устаревшие записи кэша."""
    ttl = CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM tts_audio WHERE created_at < ?",
            (time.time() - ttl,),
        )
        conn.commit()
        return cur.rowcount
