"""Доступ пользователей к боту: роли, статусы и дневные лимиты в SQLite.

Любой новый пользователь автоматически становится обычным (role='user',
status='active') при первом сообщении боту и получает базовый дневной лимит.
ID из config.ALLOWED_USER_IDS при первом запуске становятся администраторами.
Заблокированные, удалённые и навсегда очищенные ID автоматически не возвращаются.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Iterator

from paths import ACCESS_DB

DB_FILE = ACCESS_DB
ROLES = ("admin", "pro", "user")
STATUSES = ("active", "blocked", "removed")
# added_by=0 означает «зарегистрировался сам» (не путать с NULL — это стартовые
# админы из config.ALLOWED_USER_IDS).
SELF_REGISTERED = 0

# Живой set активных ID: тот же объект отдаётся в handlers.state.authorized_users,
# поэтому старые проверки `user_id in authorized_users` работают без изменений
# и сразу видят результат админ-команд.
_active_ids: set[int] = set()

# Кэш пользователей, чтобы не ходить в SQLite по несколько раз за один апдейт.
# Все изменения через функции этого модуля сбрасывают запись из кэша.
_USER_CACHE_TTL = 30.0
_user_cache: dict[int, tuple[float, User | None]] = {}


def invalidate_user_cache(user_id: int | None = None) -> None:
    """Сбрасывает кэш пользователя (или весь кэш, если user_id не указан)."""
    if user_id is None:
        _user_cache.clear()
    else:
        _user_cache.pop(int(user_id), None)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@dataclass(frozen=True)
class User:
    user_id: int
    role: str
    status: str
    daily_limit: int | None
    username: str | None
    first_name: str | None
    added_by: int | None
    created_at: str


def _row_to_user(row: sqlite3.Row) -> User:
    return User(
        user_id=int(row["user_id"]),
        role=row["role"] or "user",
        status=row["status"] or "active",
        daily_limit=row["daily_limit"],
        username=row["username"],
        first_name=row["first_name"],
        added_by=row["added_by"],
        created_at=row["created_at"],
    )


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
               user_id INTEGER PRIMARY KEY,
               username TEXT,
               first_name TEXT,
               role TEXT NOT NULL DEFAULT 'user',
               status TEXT NOT NULL DEFAULT 'active',
               daily_limit INTEGER,
               added_by INTEGER,
               created_at TEXT NOT NULL
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS bootstrap_seen (
               user_id INTEGER PRIMARY KEY
           )"""
    )
    # ID, навсегда удалённые через «Удалить навсегда»: не должны автоматически
    # регистрироваться заново при следующем сообщении боту.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS denied_users (
               user_id INTEGER PRIMARY KEY,
               created_at TEXT NOT NULL
           )"""
    )
    # Ожидающие рассмотрения заявки на подписку PRO (по одной на пользователя).
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pro_requests (
               user_id INTEGER PRIMARY KEY,
               created_at TEXT NOT NULL
           )"""
    )


def init(allowed_user_ids: Iterable[int]) -> set[int]:
    """Создаёт таблицу, бутстрапит стартовых админов и возвращает set активных ID.

    config.ALLOWED_USER_IDS — источник только для ПЕРВИЧНОЙ выдачи админки
    (bootstrap_seen запоминает уже выданных). Дальше роль/статус меняются через
    панель и переживают рестарт: пониженный или удалённый админ из конфига
    автоматически админом не становится. Если ID убрали из конфига, его
    bootstrap-запись (added_by IS NULL) удаляется отовсюду. Админы, выданные
    через панель (added_by заполнен), синхронизация не трогает.
    """
    ids = sorted({int(uid) for uid in allowed_user_ids})
    now = _now_iso()
    removed_ids: list[int] = []
    with _db() as conn:
        _ensure_schema(conn)
        # Миграция со старой схемы: уже существующие стартовые админы считаются
        # обработанными, чтобы обновление не перевыдало права пониженным.
        conn.execute(
            "INSERT OR IGNORE INTO bootstrap_seen (user_id) "
            "SELECT user_id FROM users WHERE added_by IS NULL"
        )
        seen = {
            int(r["user_id"])
            for r in conn.execute("SELECT user_id FROM bootstrap_seen").fetchall()
        }
        if ids:
            placeholders = ",".join("?" for _ in ids)
            stale_rows = conn.execute(
                f"SELECT user_id FROM bootstrap_seen WHERE user_id NOT IN ({placeholders})",
                ids,
            ).fetchall()
        else:
            stale_rows = conn.execute("SELECT user_id FROM bootstrap_seen").fetchall()
        stale_ids = [int(r["user_id"]) for r in stale_rows]
        for uid in stale_ids:
            cur = conn.execute(
                "DELETE FROM users WHERE user_id = ? AND added_by IS NULL", (uid,)
            )
            if cur.rowcount > 0:
                removed_ids.append(uid)
                # Подчищаем также расход/журнал, если таблицы уже созданы.
                for table in ("usage_daily", "usage_log"):
                    exists = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                        (table,),
                    ).fetchone()
                    if exists:
                        conn.execute(
                            f"DELETE FROM {table} WHERE user_id = ?", (uid,)
                        )
            conn.execute("DELETE FROM pro_requests WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM bootstrap_seen WHERE user_id = ?", (uid,))
        for uid in ids:
            if uid in seen:
                # Уже когда-то выдан конфигом: уважаем текущие роль и статус,
                # в том числе понижение/блокировку/полное удаление через панель.
                continue
            conn.execute(
                "INSERT OR IGNORE INTO bootstrap_seen (user_id) VALUES (?)", (uid,)
            )
            conn.execute("DELETE FROM denied_users WHERE user_id = ?", (uid,))
            conn.execute(
                "INSERT INTO users (user_id, role, status, created_at, added_by) "
                "VALUES (?, 'admin', 'active', ?, NULL) "
                "ON CONFLICT(user_id) DO UPDATE SET role = 'admin', added_by = NULL",
                (uid, now),
            )
        rows = conn.execute(
            "SELECT user_id FROM users WHERE status = 'active'"
        ).fetchall()
    if removed_ids:
        try:
            import settings_store
            for uid in removed_ids:
                settings_store.delete_user_settings(uid)
        except Exception:
            pass
    _active_ids.clear()
    _active_ids.update(int(r["user_id"]) for r in rows)
    invalidate_user_cache()
    return _active_ids


def get_user(user_id: int) -> User | None:
    uid = int(user_id)
    now = time.monotonic()
    cached = _user_cache.get(uid)
    if cached is not None and now - cached[0] < _USER_CACHE_TTL:
        return cached[1]
    with _db() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (uid,)
        ).fetchone()
    user = _row_to_user(row) if row else None
    _user_cache[uid] = (now, user)
    return user


def is_authorized(user_id: int) -> bool:
    user = get_user(user_id)
    return bool(user and user.status == "active")


def is_admin(user_id: int) -> bool:
    user = get_user(user_id)
    return bool(user and user.status == "active" and user.role == "admin")


def is_pro(user_id: int) -> bool:
    user = get_user(user_id)
    return bool(user and user.status == "active" and user.role == "pro")


def has_unlimited_access(user_id: int) -> bool:
    """Безлимитный доступ ко всем функциям бота: активный PRO или админ."""
    user = get_user(user_id)
    return bool(
        user and user.status == "active" and user.role in ("admin", "pro")
    )


def is_blocked(user_id: int) -> bool:
    user = get_user(user_id)
    return bool(user and user.status == "blocked")


def create_pro_request(user_id: int) -> bool:
    """Создаёт заявку на PRO. False — заявка уже отправлена и ждёт ответа."""
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute(
            "INSERT OR IGNORE INTO pro_requests (user_id, created_at) VALUES (?, ?)",
            (int(user_id), _now_iso()),
        )
        return cur.rowcount > 0


def has_pro_request(user_id: int) -> bool:
    with _db() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT 1 FROM pro_requests WHERE user_id = ?", (int(user_id),)
        ).fetchone()
    return row is not None


def delete_pro_request(user_id: int) -> bool:
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute(
            "DELETE FROM pro_requests WHERE user_id = ?", (int(user_id),)
        )
        return cur.rowcount > 0


def count_pro_requests() -> int:
    with _db() as conn:
        _ensure_schema(conn)
        row = conn.execute("SELECT COUNT(*) AS cnt FROM pro_requests").fetchone()
    return int(row["cnt"]) if row else 0


def ensure_user(user_id: int, *, username: str | None = None,
                first_name: str | None = None) -> User | None:
    """Регистрирует любого нового пользователя как обычного (роль user, active).

    Существующие записи не меняет: заблокированные/удалённые/пониженные остаются
    как есть. Навсегда удалённые (denied_users) не регистрируются повторно.
    Возвращает User либо None, если ID в чёрном списке.
    """
    uid = int(user_id)
    with _db() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (uid,)
        ).fetchone()
        if row is None:
            denied = conn.execute(
                "SELECT 1 FROM denied_users WHERE user_id = ?", (uid,)
            ).fetchone()
            if denied:
                user = None
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO users "
                    "(user_id, username, first_name, role, status, added_by, created_at) "
                    "VALUES (?, ?, ?, 'user', 'active', ?, ?)",
                    (uid, username, first_name, SELF_REGISTERED, _now_iso()),
                )
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (uid,)
                ).fetchone()
                user = _row_to_user(row) if row else None
        else:
            # Обновляем имя/username, если появились или изменились.
            if ((username and row["username"] != username)
                    or (first_name and row["first_name"] != first_name)):
                conn.execute(
                    "UPDATE users SET username = COALESCE(?, username), "
                    "first_name = COALESCE(?, first_name) WHERE user_id = ?",
                    (username, first_name, uid),
                )
                row = conn.execute(
                    "SELECT * FROM users WHERE user_id = ?", (uid,)
                ).fetchone()
            user = _row_to_user(row)
    invalidate_user_cache(uid)
    if user is None:
        _active_ids.discard(uid)
        return None
    if user.status == "active":
        _active_ids.add(uid)
    else:
        _active_ids.discard(uid)
    return user


def auth_denied_text(user_id: int) -> str:
    from config import AUTH_QUESTION

    user = get_user(user_id)
    if user and user.status == "blocked":
        return (
            "🚫 Ваш доступ к боту заблокирован. Обратитесь к администратору.\n"
            f"Ваш ID: {user_id}"
        )
    if user and user.status == "removed":
        return (
            "🚫 Ваш доступ к боту отозван. Обратитесь к администратору.\n"
            f"Ваш ID: {user_id}"
        )
    return f"{AUTH_QUESTION}\nВаш ID: {user_id}"


def list_users(include_removed: bool = False) -> list[User]:
    query = "SELECT * FROM users"
    if not include_removed:
        query += " WHERE status != 'removed'"
    query += (
        " ORDER BY CASE role WHEN 'admin' THEN 0 WHEN 'pro' THEN 1 ELSE 2 END, "
        "user_id"
    )
    with _db() as conn:
        _ensure_schema(conn)
        rows = conn.execute(query).fetchall()
    return [_row_to_user(r) for r in rows]


def add_user(user_id: int, *, role: str = "user", username: str | None = None,
             first_name: str | None = None,
             added_by: int | None = SELF_REGISTERED,
             daily_limit: int | None = None) -> None:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    with _db() as conn:
        _ensure_schema(conn)
        conn.execute("DELETE FROM denied_users WHERE user_id = ?", (int(user_id),))
        conn.execute("DELETE FROM pro_requests WHERE user_id = ?", (int(user_id),))
        conn.execute(
            """INSERT INTO users
                   (user_id, username, first_name, role, status, daily_limit, added_by, created_at)
               VALUES (?, ?, ?, ?, 'active', ?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET
                   role = excluded.role,
                   status = 'active',
                   username = COALESCE(excluded.username, users.username),
                   first_name = COALESCE(excluded.first_name, users.first_name),
                   daily_limit = COALESCE(excluded.daily_limit, users.daily_limit)""",
            (int(user_id), username, first_name, role, daily_limit, added_by, _now_iso()),
        )
    _active_ids.add(int(user_id))
    invalidate_user_cache(user_id)


def remove_user(user_id: int) -> bool:
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute(
            "UPDATE users SET status = 'removed' WHERE user_id = ? AND status != 'removed'",
            (int(user_id),),
        )
        changed = cur.rowcount > 0
        conn.execute("DELETE FROM pro_requests WHERE user_id = ?", (int(user_id),))
    _active_ids.discard(int(user_id))
    invalidate_user_cache(user_id)
    return changed


def set_blocked(user_id: int, blocked: bool, *,
                added_by: int | None = SELF_REGISTERED) -> None:
    uid = int(user_id)
    now = _now_iso()
    with _db() as conn:
        _ensure_schema(conn)
        if blocked:
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, role, status, added_by, created_at) "
                "VALUES (?, 'user', 'blocked', ?, ?)",
                (uid, added_by, now),
            )
            conn.execute("UPDATE users SET status = 'blocked' WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM pro_requests WHERE user_id = ?", (uid,))
        else:
            conn.execute("DELETE FROM denied_users WHERE user_id = ?", (uid,))
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, role, status, added_by, created_at) "
                "VALUES (?, 'user', 'active', ?, ?)",
                (uid, added_by, now),
            )
            conn.execute("UPDATE users SET status = 'active' WHERE user_id = ?", (uid,))
    if blocked:
        _active_ids.discard(uid)
    else:
        _active_ids.add(uid)
    invalidate_user_cache(uid)


def set_role(user_id: int, role: str) -> bool:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute(
            "UPDATE users SET role = ? WHERE user_id = ?", (role, int(user_id))
        )
        changed = cur.rowcount > 0
        if changed:
            conn.execute(
                "DELETE FROM pro_requests WHERE user_id = ?", (int(user_id),)
            )
    invalidate_user_cache(user_id)
    return changed


def set_daily_limit(user_id: int, limit: int | None) -> bool:
    if limit is not None and limit < 0:
        raise ValueError("Лимит не может быть отрицательным")
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute(
            "UPDATE users SET daily_limit = ? WHERE user_id = ?",
            (limit, int(user_id)),
        )
        changed = cur.rowcount > 0
    invalidate_user_cache(user_id)
    return changed


def delete_user(user_id: int) -> bool:
    """Полностью удаляет запись пользователя из access.db.

    ID попадает в denied_users, чтобы автоматическая регистрация не создала
    его заново при следующем сообщении боту.
    """
    uid = int(user_id)
    with _db() as conn:
        _ensure_schema(conn)
        cur = conn.execute("DELETE FROM users WHERE user_id = ?", (uid,))
        changed = cur.rowcount > 0
        conn.execute("DELETE FROM pro_requests WHERE user_id = ?", (uid,))
        if changed:
            conn.execute(
                "INSERT OR REPLACE INTO denied_users (user_id, created_at) VALUES (?, ?)",
                (uid, _now_iso()),
            )
    _active_ids.discard(uid)
    invalidate_user_cache(uid)
    return changed
