"""Резервное копирование SQLite-баз и legacy JSON (roadmap §3.6)."""
from __future__ import annotations

import logging
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import paths

logger = logging.getLogger(__name__)


def backup_file(path: Path, backup_dir: Path, stamp: str) -> Path | None:
    path = Path(path)
    if not path.exists():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / f"{path.stem}_{stamp}{path.suffix}"
    if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        src = sqlite3.connect(path)
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    else:
        shutil.copy2(path, target)
    return target


def make_backups(backup_dir: Path | None = None) -> list[Path]:
    backup_dir = Path(backup_dir or paths.BACKUP_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    created = []
    for path in (paths.NUTRITION_DB, paths.WORKOUTS_DB, paths.FINANCE_DB, paths.SETTINGS_DB,
                 paths.FINANCE_LEGACY_JSON):
        try:
            result = backup_file(path, backup_dir, stamp)
            if result:
                created.append(result)
        except Exception as e:
            logger.error("Не удалось сделать бэкап %s: %s", path, e)
    return created
