"""Персистентный кэш расшифровок по file_unique_id."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import config
from paths import TRANSCRIPTION_CACHE_DB
from transcription import TranscriptionResult

DB_FILE: Path = TRANSCRIPTION_CACHE_DB
CACHE_TTL_SECONDS = config.TRANSCRIPTION_CACHE_TTL_SECONDS


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS transcriptions (
               file_unique_id TEXT PRIMARY KEY,
               payload TEXT NOT NULL,
               created_at REAL NOT NULL
           )"""
    )
    return conn


def get_cached_transcription(file_unique_id: str, *, ttl_seconds: int | None = None) -> TranscriptionResult | None:
    """Возвращает сохранённую расшифровку, если она ещё не устарела."""
    if not file_unique_id:
        return None
    ttl = CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    with _connect() as conn:
        row = conn.execute(
            "SELECT payload, created_at FROM transcriptions WHERE file_unique_id = ?",
            (str(file_unique_id),),
        ).fetchone()
        if not row:
            return None
        if time.time() - float(row["created_at"]) > ttl:
            conn.execute(
                "DELETE FROM transcriptions WHERE file_unique_id = ?",
                (str(file_unique_id),),
            )
            conn.commit()
            return None
    try:
        data = json.loads(row["payload"])
    except (TypeError, ValueError):
        return None
    original = str(data.get("original") or "").strip()
    if not original:
        return None
    return TranscriptionResult(
        original=original,
        translation=data.get("translation"),
        language=data.get("language"),
        model=data.get("model"),
    )


def save_cached_transcription(file_unique_id: str, result: TranscriptionResult) -> None:
    """Сохраняет успешную расшифровку (пустые результаты не кэшируем)."""
    if not file_unique_id or not result or not result.original:
        return
    payload = json.dumps({
        "original": result.original,
        "translation": result.translation,
        "language": result.language,
        "model": result.model,
    }, ensure_ascii=False)
    with _connect() as conn:
        conn.execute(
            """INSERT INTO transcriptions (file_unique_id, payload, created_at)
               VALUES (?, ?, ?)
               ON CONFLICT(file_unique_id) DO UPDATE SET
                   payload = excluded.payload,
                   created_at = excluded.created_at""",
            (str(file_unique_id), payload, time.time()),
        )
        conn.commit()


def cleanup_expired(ttl_seconds: int | None = None) -> int:
    """Удаляет устаревшие записи кэша."""
    ttl = CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM transcriptions WHERE created_at < ?",
            (time.time() - ttl,),
        )
        conn.commit()
        return cur.rowcount
