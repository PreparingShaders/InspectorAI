"""Единые пути к файлам данных проекта.

Все базы и файлы состояния лежат рядом с кодом и не зависят от текущей
рабочей директории (CWD), из которой запущен бот.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

NUTRITION_DB = BASE_DIR / "nutrition.db"
WORKOUTS_DB = BASE_DIR / "workouts.db"
FINANCE_DB = BASE_DIR / "finance.db"
SETTINGS_DB = BASE_DIR / "settings.db"
ACCESS_DB = BASE_DIR / "access.db"
TRANSCRIPTION_CACHE_DB = BASE_DIR / "transcription_cache.db"
TTS_CACHE_DB = BASE_DIR / "tts_cache.db"
FINANCE_LEGACY_JSON = BASE_DIR / "finance_db.json"

BACKUP_DIR = BASE_DIR / "backups"
