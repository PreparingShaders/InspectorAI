"""Персистентные настройки пользователей (выбранные модели) в SQLite."""
from __future__ import annotations

import sqlite3

from paths import SETTINGS_DB

DB_FILE = SETTINGS_DB
FIELDS = (
    "selected_model",
    "selected_nutrition_model",
    "selected_provider",
    "character",
    "voice_replies",
    "tts_voice",
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS user_settings (
               user_id INTEGER PRIMARY KEY,
               selected_model TEXT,
               selected_nutrition_model TEXT,
               selected_provider TEXT,
               character TEXT,
               voice_replies TEXT,
               tts_voice TEXT
           )"""
    )
    # Миграция старых БД, где ещё нет новых колонок.
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(user_settings)")}
    missing = [field for field in FIELDS if field not in columns]
    if missing:
        for field in missing:
            conn.execute(f"ALTER TABLE user_settings ADD COLUMN {field} TEXT")
        conn.commit()
    return conn


def load_all_settings() -> dict[int, dict[str, str | None]]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM user_settings").fetchall()
    return {
        int(row["user_id"]): {field: row[field] for field in FIELDS}
        for row in rows
    }


def save_setting(user_id: int, field: str, value: str | None) -> None:
    if field not in FIELDS:
        raise ValueError(f"Unknown setting: {field}")
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO user_settings (user_id, {field}) VALUES (?, ?) "
            f"ON CONFLICT(user_id) DO UPDATE SET {field} = excluded.{field}",
            (int(user_id), value),
        )
        conn.commit()


def delete_user_settings(user_id: int) -> None:
    """Удаляет сохранённые настройки пользователя (выбранные модели)."""
    with _connect() as conn:
        conn.execute("DELETE FROM user_settings WHERE user_id = ?", (int(user_id),))
        conn.commit()
