# finance.py
"""
Общий журнал расходов и долгов (append-only ledger) на SQLite.

- Все суммы хранятся в целых копейках (целое число), чтобы избежать ошибок float.
- Балансы (кто кому должен) вычисляются из журнала транзакций.
- Данные привязаны к chat_id.
- Черновики диалогов хранятся в БД с TTL и защищены токеном.
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import secrets
import sqlite3
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from paths import FINANCE_DB, FINANCE_LEGACY_JSON

DB_FILE = FINANCE_DB
LEGACY_JSON = FINANCE_LEGACY_JSON
LEGACY_CHAT_ID = os.getenv("LEGACY_FINANCE_CHAT_ID", "legacy")
DRAFT_TTL_SECONDS = 900
MAX_AMOUNT_KOPECKS = 10**13  # 100 млрд рублей — защита от абсурдных сумм


def _connect() -> sqlite3.Connection:
    Path(DB_FILE).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    chat_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, user_id)
);
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    type TEXT NOT NULL CHECK(type IN ('expense', 'settlement', 'adjustment', 'reversal')),
    amount INTEGER NOT NULL CHECK(amount > 0),
    counterparty_id TEXT,
    description TEXT,
    source_message_id INTEGER,
    reverses_id INTEGER,
    idempotency_key TEXT UNIQUE
);
CREATE TABLE IF NOT EXISTS expense_shares (
    transaction_id INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    share INTEGER NOT NULL CHECK(share >= 0),
    PRIMARY KEY (transaction_id, user_id),
    FOREIGN KEY (transaction_id) REFERENCES transactions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS drafts (
    token TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    amount_kopecks INTEGER,
    participants TEXT NOT NULL DEFAULT '[]',
    shares TEXT NOT NULL DEFAULT '{}',
    creditor_id TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tx_chat ON transactions(chat_id, id);
"""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _ensure_db() -> None:
    with _connect() as conn:
        conn.executescript(SCHEMA)
        # Миграция старых баз: в drafts появилась колонка shares (доли в копейках).
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(drafts)").fetchall()}
        if "shares" not in columns:
            conn.execute("ALTER TABLE drafts ADD COLUMN shares TEXT NOT NULL DEFAULT '{}'")
        conn.commit()
    _migrate_legacy_if_needed()


def init_db() -> None:
    """Инициализирует схему и при необходимости переносит старый JSON."""
    _ensure_db()


def _migrate_legacy_if_needed() -> None:
    if not LEGACY_JSON or not os.path.exists(LEGACY_JSON):
        return
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'legacy_migrated'"
            ).fetchone()
            if row:
                return
            with open(LEGACY_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
            now = _now_iso()
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute(
                "SELECT value FROM meta WHERE key = 'legacy_migrated'"
            ).fetchone():
                conn.rollback()
                return
            for uid, info in data.items():
                name = info.get("name") or str(uid)
                conn.execute(
                    """INSERT INTO users (chat_id, user_id, name, updated_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(chat_id, user_id) DO UPDATE SET name = excluded.name, updated_at = excluded.updated_at""",
                    (LEGACY_CHAT_ID, str(uid), str(name), now),
                )
            for debtor_id, info in data.items():
                for creditor_id, amount in (info.get("debts") or {}).items():
                    try:
                        kop = int((Decimal(str(amount)) * 100).quantize(Decimal("1")))
                    except (InvalidOperation, ValueError):
                        continue
                    if kop <= 0:
                        continue
                    conn.execute(
                        """INSERT INTO transactions
                           (chat_id, created_at, actor_id, type, amount, counterparty_id, description)
                           VALUES (?, ?, ?, 'adjustment', ?, ?, ?)""",
                        (LEGACY_CHAT_ID, now, str(debtor_id), kop, str(creditor_id),
                         "Перенос из finance_db.json"),
                    )
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('legacy_migrated', ?)",
                (now,),
            )
            conn.commit()
            logging.info("Финансы: старый finance_db.json перенесён в SQLite (chat_id=%s).", LEGACY_CHAT_ID)
    except Exception as e:
        logging.error("Финансы: не удалось перенести legacy JSON: %s", e)


# ─── Деньги ──────────────────────────────────────────────

def rubles_to_kopecks(amount) -> int:
    try:
        value = Decimal(str(amount).replace(",", ".")).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError, AttributeError) as e:
        raise ValueError("Некорректная сумма.") from e
    kop = int(value * 100)
    if kop <= 0:
        raise ValueError("Сумма должна быть больше нуля.")
    if kop > MAX_AMOUNT_KOPECKS:
        raise ValueError("Слишком большая сумма.")
    return kop


_AMOUNT_RE = re.compile(
    r"(?<![\d.,])"
    r"(\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
    r"(?:\s*(к|тыс\.?|тысяч[а-яё]*)(?!\w))?",
    re.IGNORECASE,
)


def parse_amount(text: str) -> int | None:
    """Находит первую сумму в тексте и возвращает её в копейках.

    Понимает разделители тысяч («1 500», «1 500 000»), десятичную запятую
    («1,5») и сокращения тысяч («1,5к», «2 тыс.», «3 тысячи»).
    """
    match = _AMOUNT_RE.search(text or "")
    if not match:
        return None
    raw = (
        match.group(1)
        .replace(" ", "")
        .replace("\u00a0", "")
        .replace("\u202f", "")
        .replace(",", ".")
    )
    multiplier = Decimal("1000") if match.group(2) else Decimal("1")
    try:
        return rubles_to_kopecks(Decimal(raw) * multiplier)
    except (ValueError, InvalidOperation):
        return None


def format_rubles(kopecks: int) -> str:
    return f"{kopecks / 100:.2f}".rstrip("0").rstrip(".") if kopecks % 100 else str(kopecks // 100)


def _parse_share_decimal(token: str) -> Decimal:
    cleaned = token.strip().replace(" ", "").replace("\u00a0", "").replace(",", ".")
    if not cleaned:
        raise ValueError("Пустое значение доли.")
    try:
        value = Decimal(cleaned)
    except (InvalidOperation, ValueError) as e:
        raise ValueError(f"Не похоже на число: «{token.strip()}».") from e
    if not value.is_finite() or value < 0:
        raise ValueError(f"Доля должна быть неотрицательным числом: «{token.strip()}».")
    return value


def parse_share_input(text: str, total_kopecks: int, people_count: int) -> list[int]:
    """Разбирает пользовательский ввод долей в порядке участников.

    Поддерживает два формата:
    - точные суммы в рублях через пробел/точку с запятой: «500 700 300»
      (в сумме должны дать total_kopecks);
    - веса через двоеточие: «1:2:1» (делит сумму пропорционально, остаток
      в копейках распределяется по наибольшим дробным частям).

    Возвращает список долей в копейках длиной people_count.
    Бросает ValueError с понятным пользователю текстом.
    """
    if people_count < 1:
        raise ValueError("Некому делить сумму.")
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Пустой ввод. Укажи суммы или веса долей.")

    if ":" in raw:
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) != people_count:
            raise ValueError(
                f"Нужно {people_count} веса через двоеточие, а получилось {len(parts)}. "
                "Например: 1:2:1"
            )
        weights = [_parse_share_decimal(p) for p in parts]
        total_weight = sum(weights, Decimal(0))
        if total_weight <= 0:
            raise ValueError("Сумма весов должна быть больше нуля.")
        exact = [Decimal(total_kopecks) * w / total_weight for w in weights]
        floors = [int(v) for v in exact]
        remainder = total_kopecks - sum(floors)
        order = sorted(
            range(people_count),
            key=lambda i: (exact[i] - floors[i], -i),
            reverse=True,
        )
        for i in order[:remainder]:
            floors[i] += 1
        return floors

    # Точные суммы: разделяем пробелами/точками с запятой; запятая может быть
    # как десятичным разделителем, так и разделителем списка («500, 700»).
    tokens: list[str] = []
    for chunk in re.split(r"[\s;]+", raw):
        chunk = chunk.strip().strip(",")
        if not chunk:
            continue
        if "," in chunk and not re.fullmatch(r"\d+,\d{1,2}", chunk):
            tokens.extend(part for part in chunk.split(",") if part)
        else:
            tokens.append(chunk)
    if len(tokens) != people_count:
        raise ValueError(
            f"Нужно {people_count} сумм (по одной на каждого участника), "
            f"а получилось {len(tokens)}. Например: 500 700 300"
        )
    amounts: list[int] = []
    for token in tokens:
        value = _parse_share_decimal(token) * 100
        if value != value.to_integral_value():
            raise ValueError(f"Слишком много знаков после запятой: «{token}».")
        amounts.append(int(value))
    total = sum(amounts)
    if total != total_kopecks:
        raise ValueError(
            f"Сумма долей {format_rubles(total)} ₽ не совпадает с общей суммой "
            f"{format_rubles(total_kopecks)} ₽."
        )
    return amounts


# ─── Пользователи ────────────────────────────────────────

def register_user(chat_id, user_id, name: str) -> None:
    _ensure_db()
    now = _now_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO users (chat_id, user_id, name, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(chat_id, user_id) DO UPDATE
               SET name = excluded.name, updated_at = excluded.updated_at""",
            (str(chat_id), str(user_id), name or str(user_id), now),
        )
        conn.commit()


def get_all_users_except(chat_id, exclude_id) -> dict[str, str]:
    _ensure_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT user_id, name FROM users WHERE chat_id = ? AND user_id != ? ORDER BY name",
            (str(chat_id), str(exclude_id)),
        ).fetchall()
        return {row["user_id"]: row["name"] for row in rows}


def get_user_names(chat_id) -> dict[str, str]:
    """Все известные пользователи чата: {user_id: name}."""
    _ensure_db()
    with _connect() as conn:
        return _get_names(conn, str(chat_id))


def _get_names(conn: sqlite3.Connection, chat_id: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT user_id, name FROM users WHERE chat_id = ?", (str(chat_id),)
    ).fetchall()
    return {row["user_id"]: row["name"] for row in rows}


# ─── Журнал и балансы ────────────────────────────────────

def _check_participants(conn: sqlite3.Connection, chat_id: str, payer_id: str, participant_ids) -> list[str]:
    names = _get_names(conn, chat_id)
    if str(payer_id) not in names:
        raise ValueError("Плательщик не найден в базе этого чата.")
    result: list[str] = []
    for p in participant_ids or []:
        p = str(p)
        if p == str(payer_id) or p in result:
            continue
        if p not in names:
            raise ValueError("Один из участников не найден в базе этого чата.")
        result.append(p)
    if not result:
        raise ValueError("Выбери хотя бы одного участника.")
    return result


def _calculate_balances(conn: sqlite3.Connection, chat_id: str) -> dict[str, dict[str, int]]:
    """Возвращает net-долги: {должник: {кредитор: копейки}}."""
    rows = conn.execute(
        "SELECT id, actor_id, type, amount, counterparty_id, reverses_id FROM transactions WHERE chat_id = ? ORDER BY id",
        (str(chat_id),),
    ).fetchall()
    reversed_ids = {row["reverses_id"] for row in rows if row["type"] == "reversal" and row["reverses_id"]}

    shares_by_tx: dict[int, list[sqlite3.Row]] = {}
    tx_ids = [row["id"] for row in rows if row["type"] == "expense" and row["id"] not in reversed_ids]
    if tx_ids:
        placeholders = ",".join("?" for _ in tx_ids)
        share_rows = conn.execute(
            f"SELECT transaction_id, user_id, share FROM expense_shares WHERE transaction_id IN ({placeholders})",
            tx_ids,
        ).fetchall()
        for sr in share_rows:
            shares_by_tx.setdefault(sr["transaction_id"], []).append(sr)

    raw: dict[tuple[str, str], int] = {}

    def add(a: str, b: str, amount: int) -> None:
        raw[(a, b)] = raw.get((a, b), 0) + amount

    for row in rows:
        if row["type"] == "reversal":
            continue
        if row["id"] in reversed_ids:
            continue
        if row["type"] == "expense":
            payer = row["actor_id"]
            for sr in shares_by_tx.get(row["id"], []):
                if sr["user_id"] != payer and sr["share"] > 0:
                    add(sr["user_id"], payer, sr["share"])
        elif row["type"] == "settlement":
            if row["counterparty_id"]:
                add(row["actor_id"], row["counterparty_id"], -row["amount"])
        elif row["type"] == "adjustment":
            if row["counterparty_id"]:
                add(row["actor_id"], row["counterparty_id"], row["amount"])

    balances: dict[str, dict[str, int]] = {}
    seen: set[tuple[str, str]] = set()
    for (a, b) in list(raw.keys()):
        if (a, b) in seen or (b, a) in seen:
            continue
        seen.add((a, b))
        net = raw.get((a, b), 0) - raw.get((b, a), 0)
        if net > 0:
            balances.setdefault(a, {})[b] = net
        elif net < 0:
            balances.setdefault(b, {})[a] = -net
    return balances


def get_balances(chat_id) -> dict[str, dict[str, int]]:
    _ensure_db()
    with _connect() as conn:
        return _calculate_balances(conn, str(chat_id))


def get_debts_for_user(chat_id, user_id) -> dict[str, int]:
    """Сколько пользователь должен каждому кредитору (в копейках)."""
    return dict(get_balances(chat_id).get(str(user_id), {}))


def apply_expense(chat_id, payer_id, participant_ids, total_amount, description: str | None = None,
                  source_message_id: int | None = None, idempotency_key: str | None = None,
                  custom_shares: dict[str, int] | None = None) -> dict:
    """
    Записывает расход: плательщик оплатил общий чек, участники (без плательщика)
    делят его поровну вместе с плательщиком. Возвращает dict с id транзакции и долями.

    custom_shares — необязательные доли в копейках для каждого участника
    (включая плательщика): должны покрывать всех people и в сумме давать total_kop.
    """
    _ensure_db()
    payer_id = str(payer_id)
    total_kop = rubles_to_kopecks(total_amount)

    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if idempotency_key:
            existing = conn.execute(
                "SELECT id FROM transactions WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                conn.rollback()
                return {"transaction_id": existing["id"], "duplicate": True}
        participants = _check_participants(conn, str(chat_id), payer_id, participant_ids)
        people = [payer_id] + participants
        base, remainder = divmod(total_kop, len(people))
        if custom_shares is not None:
            if not isinstance(custom_shares, dict):
                raise ValueError("Некорректный формат долей.")
            normalized = {str(uid): share for uid, share in custom_shares.items()}
            if set(normalized) != set(people):
                raise ValueError("Доли не соответствуют выбранным участникам.")
            shares: dict[str, int] = {}
            for uid in people:
                share = normalized[uid]
                if isinstance(share, bool) or not isinstance(share, int) or share < 0:
                    raise ValueError("Некорректная доля участника.")
                shares[uid] = share
            if sum(shares.values()) != total_kop:
                raise ValueError("Сумма долей должна совпадать с общей суммой.")
            unequal = True
        else:
            shares = {}
            for idx, uid in enumerate(people):
                shares[uid] = base + (1 if idx < remainder else 0)
            unequal = False

        cur = conn.execute(
            """INSERT INTO transactions
               (chat_id, created_at, actor_id, type, amount, description, source_message_id, idempotency_key)
               VALUES (?, ?, ?, 'expense', ?, ?, ?, ?)""",
            (str(chat_id), _now_iso(), payer_id, total_kop, description, source_message_id, idempotency_key),
        )
        tx_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO expense_shares (transaction_id, user_id, share) VALUES (?, ?, ?)",
            [(tx_id, uid, share) for uid, share in shares.items()],
        )
        conn.commit()
        return {
            "transaction_id": tx_id,
            "total_kopecks": total_kop,
            "share_kopecks": None if unequal else base,
            "unequal": unequal,
            "shares": shares,
        }


def apply_loan(chat_id, creditor_id, debtor_id, total_amount, description: str | None = None,
               source_message_id: int | None = None, idempotency_key: str | None = None) -> dict:
    """
    Записывает долг без деления: кредитор дал должнику всю сумму,
    должник должен её полностью. Плательщик в долях получает 0.
    """
    _ensure_db()
    creditor_id, debtor_id = str(creditor_id), str(debtor_id)
    if creditor_id == debtor_id:
        raise ValueError("Нельзя дать в долг самому себе.")
    total_kop = rubles_to_kopecks(total_amount)

    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if idempotency_key:
            existing = conn.execute(
                "SELECT id FROM transactions WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                conn.rollback()
                return {"transaction_id": existing["id"], "duplicate": True}
        _check_participants(conn, str(chat_id), creditor_id, [debtor_id])
        shares = {creditor_id: 0, debtor_id: total_kop}

        cur = conn.execute(
            """INSERT INTO transactions
               (chat_id, created_at, actor_id, type, amount, description, source_message_id, idempotency_key)
               VALUES (?, ?, ?, 'expense', ?, ?, ?, ?)""",
            (str(chat_id), _now_iso(), creditor_id, total_kop, description, source_message_id, idempotency_key),
        )
        tx_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO expense_shares (transaction_id, user_id, share) VALUES (?, ?, ?)",
            [(tx_id, uid, share) for uid, share in shares.items()],
        )
        conn.commit()
        return {
            "transaction_id": tx_id,
            "mode": "loan",
            "total_kopecks": total_kop,
            "share_kopecks": total_kop,
            "shares": shares,
        }


def settle_debt(chat_id, debtor_id, creditor_id, amount) -> tuple[bool, str]:
    """Фиксирует возврат долга (частичный или полный) как запись в журнале."""
    _ensure_db()
    debtor_id, creditor_id = str(debtor_id), str(creditor_id)
    try:
        amount_kop = rubles_to_kopecks(amount)
    except ValueError as e:
        return False, html.escape(str(e))

    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        names = _get_names(conn, str(chat_id))
        if debtor_id not in names or creditor_id not in names:
            conn.rollback()
            return False, "Один из пользователей не найден в базе."
        balances = _calculate_balances(conn, str(chat_id))
        current = balances.get(debtor_id, {}).get(creditor_id, 0)
        debtor_name = html.escape(names[debtor_id])
        creditor_name = html.escape(names[creditor_id])
        if current <= 0:
            conn.rollback()
            return False, f"<b>{debtor_name}</b> ничего не должен <b>{creditor_name}</b>."
        if amount_kop > current:
            conn.rollback()
            return False, (f"Сумма (<code>{format_rubles(amount_kop)}</code>) больше долга "
                           f"(<code>{format_rubles(current)}</code>). Ланистеры не платят лишнего!")
        conn.execute(
            """INSERT INTO transactions
               (chat_id, created_at, actor_id, type, amount, counterparty_id, description)
               VALUES (?, ?, ?, 'settlement', ?, ?, ?)""",
            (str(chat_id), _now_iso(), debtor_id, amount_kop, creditor_id, "Возврат долга"),
        )
        conn.commit()
        new_debt = current - amount_kop
        return True, (f"✅ <b>{debtor_name}</b> вернул <b>{creditor_name}</b> "
                      f"<code>{format_rubles(amount_kop)}</code> р.\n"
                      f"Остаток долга: <code>{format_rubles(new_debt)}</code> р.")


def get_detailed_report(chat_id) -> str:
    _ensure_db()
    with _connect() as conn:
        balances = _calculate_balances(conn, str(chat_id))
        names = _get_names(conn, str(chat_id))
    lines = []
    for debtor_id in sorted(balances):
        for creditor_id, kop in balances[debtor_id].items():
            if kop <= 0:
                continue
            debtor_name = html.escape(names.get(debtor_id, "Unknown"))
            creditor_name = html.escape(names.get(creditor_id, "Unknown"))
            lines.append(
                f"• <b>{debtor_name}</b> ➡️ <b>{creditor_name}</b>: "
                f"<code>{format_rubles(kop)}</code> р."
            )
    if not lines:
        return "✨ <b>Все в расчете!</b> Долгов нет."
    return "<b>💸 Список долгов:</b>\n\n" + "\n".join(lines)


def _format_short_date(iso: str) -> str:
    """Короткая дата для истории: «16.12 21:06» (с годом, если он не текущий)."""
    raw = (iso or "").strip()
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return raw[:16].replace("T", " ")
    if dt.year == datetime.now().year:
        return dt.strftime("%d.%m %H:%M")
    return dt.strftime("%d.%m.%y %H:%M")


def get_history(chat_id, limit: int = 10) -> str:
    _ensure_db()
    limit = max(1, min(int(limit), 30))
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM transactions WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (str(chat_id), limit),
        ).fetchall()
        names = _get_names(conn, str(chat_id))
        shares_by_tx: dict[int, list[tuple[str, int]]] = {}
        expense_ids = [r["id"] for r in rows if r["type"] == "expense"]
        if expense_ids:
            placeholders = ",".join("?" for _ in expense_ids)
            share_rows = conn.execute(
                f"SELECT transaction_id, user_id, share FROM expense_shares "
                f"WHERE transaction_id IN ({placeholders}) ORDER BY rowid",
                expense_ids,
            ).fetchall()
            for sr in share_rows:
                shares_by_tx.setdefault(sr["transaction_id"], []).append(
                    (sr["user_id"], sr["share"])
                )
    if not rows:
        return "📜 Журнал операций пока пуст."

    def person(uid) -> str:
        uid = str(uid)
        return f"<b>{html.escape(names.get(uid, uid))}</b>"

    blocks: list[str] = []
    for r in reversed(rows):
        date = f"<code>{html.escape(_format_short_date(r['created_at']))}</code>"
        actor = person(r["actor_id"])
        amount = f"<code>{format_rubles(r['amount'])} ₽</code>"
        description = f" · {html.escape(r['description'])}" if r["description"] else ""
        tx_type = r["type"]
        if tx_type == "expense":
            shares = shares_by_tx.get(r["id"], [])
            others = [(uid, share) for uid, share in shares if str(uid) != str(r["actor_id"])]
            payer_share = next(
                (share for uid, share in shares if str(uid) == str(r["actor_id"])), 0
            )
            if payer_share == 0 and len(others) == 1 and others[0][1] > 0:
                debtor = person(others[0][0])
                lines = [f"💸 {date} · {actor} дал в долг {amount} → {debtor}{description}"]
            else:
                lines = [f"🧾 {date} · {actor} оплатил {amount}{description}"]
                participants = [
                    f"{person(uid)} — {format_rubles(share)} ₽"
                    for uid, share in others
                ]
                if participants:
                    lines.append("👥 Участники: " + ", ".join(participants))
        elif tx_type == "settlement":
            creditor = person(r["counterparty_id"]) if r["counterparty_id"] else "—"
            if r["description"] == "Возврат долга":
                description = ""
            lines = [f"💰 {date} · {actor} вернул {amount} → {creditor}{description}"]
        elif tx_type == "adjustment":
            target = person(r["counterparty_id"]) if r["counterparty_id"] else "—"
            lines = [f"📝 {date} · {actor} → {target}: {amount}{description}"]
        elif tx_type == "reversal":
            description = ""
            lines = [f"↩️ {date} · отмена операции · {actor} · {amount}"]
        else:
            lines = [f"• {date} · {actor} · {amount}{description}"]
        blocks.append("\n".join(lines))
    return "<b>📜 История операций</b>\n\n" + "\n\n".join(blocks)


def undo_last(chat_id, actor_id=None) -> tuple[bool, str]:
    """Отменяет последнюю не отменённую операцию (добавляет reversal в журнал)."""
    _ensure_db()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT id, actor_id, type, amount, description, reverses_id FROM transactions WHERE chat_id = ? ORDER BY id",
            (str(chat_id),),
        ).fetchall()
        reversed_ids = {r["reverses_id"] for r in rows if r["type"] == "reversal" and r["reverses_id"]}
        last = None
        for r in reversed(rows):
            if r["type"] in ("reversal",) or r["id"] in reversed_ids:
                continue
            last = r
            break
        if not last:
            conn.rollback()
            return False, "Отменять нечего — журнал пуст."
        conn.execute(
            """INSERT INTO transactions
               (chat_id, created_at, actor_id, type, amount, description, reverses_id)
               VALUES (?, ?, ?, 'reversal', ?, ?, ?)""",
            (str(chat_id), _now_iso(), str(actor_id or last["actor_id"]), last["amount"],
             f"Отмена операции #{last['id']}", last["id"]),
        )
        conn.commit()
        return True, f"↩️ Операция #{last['id']} отменена."


# ─── Черновики диалогов ──────────────────────────────────

def _draft_row_to_dict(row: sqlite3.Row) -> dict:
    try:
        participants = json.loads(row["participants"] or "[]")
    except json.JSONDecodeError:
        participants = []
    try:
        raw_shares = json.loads(row["shares"] or "{}")
    except (json.JSONDecodeError, KeyError, TypeError):
        raw_shares = {}
    shares: dict[str, int] = {}
    if isinstance(raw_shares, dict):
        for uid, value in raw_shares.items():
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                shares[str(uid)] = value
    return {
        "token": row["token"],
        "chat_id": row["chat_id"],
        "owner_id": row["owner_id"],
        "kind": row["kind"],
        "amount_kopecks": row["amount_kopecks"],
        "participants": participants,
        "shares": shares,
        "creditor_id": row["creditor_id"],
        "expires_at": row["expires_at"],
    }


def create_draft(chat_id, owner_id, kind: str, amount_kopecks: int | None = None,
                 participants: list | None = None, creditor_id=None,
                 shares: dict | None = None,
                 ttl_seconds: int = DRAFT_TTL_SECONDS) -> str:
    _ensure_db()
    now = time.time()
    token = secrets.token_hex(6)
    with _connect() as conn:
        conn.execute(
            "DELETE FROM drafts WHERE chat_id = ? AND owner_id = ?",
            (str(chat_id), str(owner_id)),
        )
        conn.execute(
            """INSERT INTO drafts
               (token, chat_id, owner_id, kind, amount_kopecks, participants, shares,
                creditor_id, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (token, str(chat_id), str(owner_id), kind, amount_kopecks,
             json.dumps([str(p) for p in (participants or [])]),
             json.dumps({str(k): int(v) for k, v in (shares or {}).items()}),
             str(creditor_id) if creditor_id is not None else None,
             now, now + ttl_seconds),
        )
        conn.commit()
    return token


def get_draft(token: str) -> dict | None:
    _ensure_db()
    now = time.time()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM drafts WHERE token = ?", (str(token),)).fetchone()
        if not row:
            return None
        if row["expires_at"] < now:
            conn.execute("DELETE FROM drafts WHERE token = ?", (str(token),))
            conn.commit()
            return None
        return _draft_row_to_dict(row)


def get_active_draft(chat_id, owner_id, kind: str | None = None) -> dict | None:
    _ensure_db()
    now = time.time()
    with _connect() as conn:
        if kind:
            row = conn.execute(
                """SELECT * FROM drafts WHERE chat_id = ? AND owner_id = ? AND kind = ?
                   ORDER BY created_at DESC LIMIT 1""",
                (str(chat_id), str(owner_id), kind),
            ).fetchone()
        else:
            row = conn.execute(
                """SELECT * FROM drafts WHERE chat_id = ? AND owner_id = ?
                   ORDER BY created_at DESC LIMIT 1""",
                (str(chat_id), str(owner_id)),
            ).fetchone()
        if not row:
            return None
        if row["expires_at"] < now:
            conn.execute("DELETE FROM drafts WHERE token = ?", (row["token"],))
            conn.commit()
            return None
        return _draft_row_to_dict(row)


def update_draft(token: str, **fields) -> bool:
    _ensure_db()
    allowed = {"kind", "amount_kopecks", "participants", "shares", "creditor_id"}
    updates, values = [], []
    for key, value in fields.items():
        if key not in allowed:
            continue
        if key == "participants":
            value = json.dumps([str(p) for p in (value or [])])
        elif key == "shares":
            value = json.dumps({str(k): int(v) for k, v in (value or {}).items()})
        elif key in ("creditor_id",) and value is not None:
            value = str(value)
        updates.append(f"{key} = ?")
        values.append(value)
    if not updates:
        return False
    values.append(str(token))
    with _connect() as conn:
        cur = conn.execute(
            f"UPDATE drafts SET {', '.join(updates)} WHERE token = ?", values
        )
        conn.commit()
        return cur.rowcount > 0


def delete_draft(token: str) -> None:
    _ensure_db()
    with _connect() as conn:
        conn.execute("DELETE FROM drafts WHERE token = ?", (str(token),))
        conn.commit()


def claim_draft(token: str, chat_id, owner_id) -> dict | None:
    """Атомарно забирает черновик (защита от двойного нажатия)."""
    _ensure_db()
    now = time.time()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM drafts WHERE token = ?", (str(token),)).fetchone()
        if (
            not row
            or row["expires_at"] < now
            or row["chat_id"] != str(chat_id)
            or row["owner_id"] != str(owner_id)
        ):
            if row and row["expires_at"] < now:
                conn.execute("DELETE FROM drafts WHERE token = ?", (str(token),))
            conn.commit()
            return None
        conn.execute("DELETE FROM drafts WHERE token = ?", (str(token),))
        conn.commit()
        return _draft_row_to_dict(row)


def cleanup_expired_drafts() -> int:
    _ensure_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM drafts WHERE expires_at < ?", (time.time(),))
        conn.commit()
        return cur.rowcount
