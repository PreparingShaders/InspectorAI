"""Дневные лимиты расхода LLM-кредитов на пользователя и общий предохранитель.

Схема работы: перед дорогим запросом вызывающий код делает `begin(...)` —
проверяются блокировка, cooldown, параллельные запросы, личный и общий
дневной лимит, после чего кредиты резервируются в SQLite. После успешного
ответа вызывается `ticket.commit()`, при ошибке — `ticket.refund()`.
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

import access
import config
from paths import ACCESS_DB

DB_FILE = ACCESS_DB


class UsageDenied(Exception):
    """Запрос отклонён лимитом, кулдауном или блокировкой."""


_lock = asyncio.Lock()
_inflight: dict[int, int] = {}
_last_request: dict[int, float] = {}
_tables_ready = False


def reset_state() -> None:
    """Сброс кешей и флага схемы (используется в тестах)."""
    global _tables_ready
    _inflight.clear()
    _last_request.clear()
    _tables_ready = False


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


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


def _ensure_tables() -> None:
    global _tables_ready
    if _tables_ready:
        return
    with _db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS usage_daily (
                   user_id INTEGER NOT NULL,
                   day TEXT NOT NULL,
                   credits INTEGER NOT NULL DEFAULT 0,
                   requests INTEGER NOT NULL DEFAULT 0,
                   updated_at TEXT NOT NULL,
                   PRIMARY KEY (user_id, day)
               )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS usage_log (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   user_id INTEGER,
                   chat_id INTEGER,
                   kind TEXT,
                   credits INTEGER NOT NULL DEFAULT 0,
                   status TEXT NOT NULL DEFAULT 'reserved',
                   created_at TEXT NOT NULL
               )"""
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_daily_day ON usage_daily(day)")
    _tables_ready = True


def get_user_limit(user_id: int) -> int | None:
    """Дневной лимит кредитов; None — без лимита (активный PRO или админ)."""
    user = access.get_user(user_id)
    if user and user.status == "active" and user.role in ("admin", "pro"):
        return None
    if user and user.daily_limit is not None:
        return int(user.daily_limit)
    return int(config.DAILY_CREDIT_LIMIT)


def get_user_used(user_id: int, day: str | None = None) -> tuple[int, int]:
    """Возвращает (кредиты, запросы) пользователя за день."""
    _ensure_tables()
    day = day or today_str()
    with _db() as conn:
        row = conn.execute(
            "SELECT credits, requests FROM usage_daily WHERE user_id = ? AND day = ?",
            (int(user_id), day),
        ).fetchone()
    if not row:
        return 0, 0
    return int(row["credits"]), int(row["requests"])


def get_global_used(day: str | None = None) -> int:
    _ensure_tables()
    day = day or today_str()
    with _db() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(credits), 0) AS total FROM usage_daily WHERE day = ?",
            (day,),
        ).fetchone()
    return int(row["total"]) if row else 0


def get_today_totals() -> tuple[int, int]:
    """(кредиты, запросы) за сегодня по всем пользователям."""
    _ensure_tables()
    with _db() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(credits), 0) AS credits, "
            "COALESCE(SUM(requests), 0) AS requests "
            "FROM usage_daily WHERE day = ?",
            (today_str(),),
        ).fetchone()
    if not row:
        return 0, 0
    return int(row["credits"]), int(row["requests"])


def get_today_usage_by_user() -> list[tuple[int, int, int]]:
    """Список (user_id, кредиты, запросы) за сегодня, по убыванию кредитов."""
    _ensure_tables()
    with _db() as conn:
        rows = conn.execute(
            "SELECT user_id, credits, requests FROM usage_daily WHERE day = ? "
            "ORDER BY credits DESC, requests DESC",
            (today_str(),),
        ).fetchall()
    return [(int(r["user_id"]), int(r["credits"]), int(r["requests"])) for r in rows]


def delete_user_usage(user_id: int) -> None:
    """Удаляет статистику расхода пользователя (дневную и журнал)."""
    _ensure_tables()
    with _db() as conn:
        conn.execute("DELETE FROM usage_daily WHERE user_id = ?", (int(user_id),))
        conn.execute("DELETE FROM usage_log WHERE user_id = ?", (int(user_id),))


def _release_inflight(user_id: int) -> None:
    count = _inflight.get(user_id, 0)
    if count <= 1:
        _inflight.pop(user_id, None)
    else:
        _inflight[user_id] = count - 1


@dataclass
class UsageTicket:
    user_id: int
    kind: str
    credits: int
    day: str
    chat_id: int | None
    log_id: int
    uses_inflight: bool = True
    _done: bool = False

    async def commit(self) -> None:
        if self._done:
            return
        self._done = True
        async with _lock:
            if self.uses_inflight:
                _release_inflight(self.user_id)
            with _db() as conn:
                conn.execute(
                    "UPDATE usage_log SET status = 'ok' WHERE id = ?", (self.log_id,)
                )

    async def refund(self) -> None:
        if self._done:
            return
        self._done = True
        async with _lock:
            if self.uses_inflight:
                _release_inflight(self.user_id)
            with _db() as conn:
                conn.execute(
                    "UPDATE usage_daily SET credits = MAX(0, credits - ?), "
                    "requests = MAX(0, requests - 1), updated_at = ? "
                    "WHERE user_id = ? AND day = ?",
                    (self.credits, _now_iso(), self.user_id, self.day),
                )
                conn.execute(
                    "UPDATE usage_log SET status = 'refunded' WHERE id = ?",
                    (self.log_id,),
                )


async def begin(user_id: int, kind: str, *, credits: int | None = None,
                chat_id: int | None = None,
                skip_cooldown: bool = False,
                skip_inflight: bool = False) -> UsageTicket:
    """Проверяет лимиты и резервирует кредиты. Бросает UsageDenied.

    skip_inflight — для внутренних доплат в рамках уже идущего запроса
    (например, озвучка ответа), чтобы не упираться в лимит одновременных
    запросов пользователя и не сбрасывать его счётчик при commit/refund.
    """
    _ensure_tables()
    cost = int(credits if credits is not None else config.CREDIT_COSTS.get(kind, 1))
    cost = max(0, cost)
    async with _lock:
        account = access.get_user(user_id)
        if account is None:
            raise UsageDenied(
                "🚫 Ваш доступ к боту отозван. Обратитесь к администратору."
            )
        if account.status == "blocked":
            raise UsageDenied(
                "🚫 Ваш доступ к боту заблокирован. Обратитесь к администратору."
            )
        if account.status == "removed":
            raise UsageDenied(
                "🚫 Ваш доступ к боту отозван. Обратитесь к администратору."
            )
        max_inflight = max(1, int(config.MAX_INFLIGHT_PER_USER))
        if not skip_inflight and _inflight.get(user_id, 0) >= max_inflight:
            raise UsageDenied("⏳ Дождитесь ответа на предыдущий запрос.")
        now = time.monotonic()
        cooldown = float(config.REQUEST_COOLDOWN_SECONDS)
        if not skip_cooldown and cooldown > 0:
            last = _last_request.get(user_id)
            if last is not None and now - last < cooldown:
                wait = cooldown - (now - last)
                raise UsageDenied(
                    f"⏳ Слишком часто. Повторите через {wait:.1f} сек."
                )
        day = today_str()
        limit = get_user_limit(user_id)
        if limit is not None:
            used, _ = get_user_used(user_id, day)
            if used + cost > limit:
                remaining = max(0, limit - used)
                if remaining <= 0:
                    raise UsageDenied(
                        f"🚫 Дневной лимит исчерпан: {used}/{limit} кредитов. "
                        "Лимит обновится в 00:00."
                    )
                raise UsageDenied(
                    f"🚫 Недостаточно кредитов: осталось {remaining} из {limit}, "
                    f"а запрос стоит {cost}. Лимит обновится в 00:00."
                )
            global_limit = int(config.GLOBAL_DAILY_CREDIT_LIMIT)
            if global_limit > 0:
                global_used = get_global_used(day)
                if global_used + cost > global_limit:
                    raise UsageDenied(
                        "⚠️ Общий дневной лимит бота исчерпан. Попробуйте завтра."
                    )
        now_iso = _now_iso()
        with _db() as conn:
            conn.execute(
                """INSERT INTO usage_daily (user_id, day, credits, requests, updated_at)
                   VALUES (?, ?, ?, 1, ?)
                   ON CONFLICT(user_id, day) DO UPDATE SET
                       credits = credits + excluded.credits,
                       requests = requests + 1,
                       updated_at = excluded.updated_at""",
                (int(user_id), day, cost, now_iso),
            )
            cur = conn.execute(
                "INSERT INTO usage_log (user_id, chat_id, kind, credits, status, created_at) "
                "VALUES (?, ?, ?, ?, 'reserved', ?)",
                (int(user_id), chat_id, kind, cost, now_iso),
            )
            log_id = int(cur.lastrowid)
        if not skip_inflight:
            _inflight[user_id] = _inflight.get(user_id, 0) + 1
        _last_request[user_id] = now
        return UsageTicket(
            user_id=int(user_id), kind=kind, credits=cost, day=day,
            chat_id=chat_id, log_id=log_id, uses_inflight=not skip_inflight,
        )
