"""Фактчек: извлечение дат утверждения, JSON-вердикт, валидация и рендер."""
from __future__ import annotations

import html
import json
import logging
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit, urlunsplit

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.error import BadRequest

from utils import to_html

logger = logging.getLogger(__name__)

FRESH_CLAIM_WINDOW = timedelta(days=7)
_MAX_EVIDENCE = 5
_FC_TTL = 86400.0
_FC_MAX_ENTRIES = 1000

VERDICT_LABELS = {
    "confirmed": "Подтверждено",
    "refuted": "Опровергнуто",
    "partial": "Частично подтверждено",
    "insufficient": "Недостаточно данных",
}
VERDICT_EMOJI = {
    "confirmed": "✅",
    "refuted": "❌",
    "partial": "⚠️",
    "insufficient": "❓",
}
_VERDICT_ALIASES = {
    "confirmed": "confirmed",
    "подтверждено": "confirmed",
    "правда": "confirmed",
    "true": "confirmed",
    "refuted": "refuted",
    "опровергнуто": "refuted",
    "фейк": "refuted",
    "ложь": "refuted",
    "false": "refuted",
    "partial": "partial",
    "частично подтверждено": "partial",
    "частично": "partial",
    "partially_true": "partial",
    "insufficient": "insufficient",
    "недостаточно данных": "insufficient",
    "недостаточно": "insufficient",
    "unverified": "insufficient",
    "unknown": "insufficient",
    "unknown/unverified": "insufficient",
}

_MONTHS = {
    "января": 1, "январь": 1,
    "февраля": 2, "февраль": 2,
    "марта": 3, "март": 3,
    "апреля": 4, "апрель": 4,
    "мая": 5, "май": 5,
    "июня": 6, "июнь": 6,
    "июля": 7, "июль": 7,
    "августа": 8, "август": 8,
    "сентября": 9, "сентябрь": 9,
    "октября": 10, "октябрь": 10,
    "ноября": 11, "ноябрь": 11,
    "декабря": 12, "декабрь": 12,
}


def _as_utc(dt: datetime | None) -> datetime | None:
    if not isinstance(dt, datetime):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _claim_datetime_info(
    text: str,
    *,
    now: datetime | None = None,
    reference: datetime | None = None,
) -> tuple[datetime | None, bool]:
    """Возвращает (дата утверждения, была ли дата явно в тексте)."""
    raw = (text or "").strip()
    lower = raw.lower().replace("ё", "е")
    base = _as_utc(reference) or _as_utc(now) or datetime.now(timezone.utc)
    explicit: datetime | None = None

    m = re.search(
        r"(\d+)\s*(сек[а-я]*|мин[а-я]*|час[а-я]*|дн[а-я]*|день|недел[а-я]*|"
        r"месяц[а-я]*|год[а-я]*|лет)\s*назад",
        lower,
    )
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("сек"):
            delta = timedelta(seconds=amount)
        elif unit.startswith("мин"):
            delta = timedelta(minutes=amount)
        elif unit.startswith("час"):
            delta = timedelta(hours=amount)
        elif unit.startswith("недел"):
            delta = timedelta(weeks=amount)
        elif unit.startswith("месяц"):
            delta = timedelta(days=30 * amount)
        elif unit.startswith("год") or unit == "лет":
            delta = timedelta(days=365 * amount)
        else:
            delta = timedelta(days=amount)
        explicit = base - delta
    elif re.search(r"полчас[а-я]*\s*назад", lower):
        explicit = base - timedelta(minutes=30)
    elif re.search(r"полдн[а-я]*\s*назад", lower):
        explicit = base - timedelta(hours=12)
    elif re.search(r"\b(только что|прямо сейчас|сию минуту)\b", lower):
        explicit = base
    elif "позавчера" in lower:
        explicit = base.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=2)
    elif "вчера" in lower:
        explicit = base.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    elif "сегодня" in lower:
        explicit = base.replace(hour=0, minute=0, second=0, microsecond=0)

    if explicit is None:
        m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", lower)
        if m:
            try:
                explicit = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
            except ValueError:
                explicit = None
    if explicit is None:
        m = re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", lower)
        if m:
            try:
                explicit = datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)), tzinfo=timezone.utc)
            except ValueError:
                explicit = None
    if explicit is None:
        months_re = "|".join(_MONTHS.keys())
        m = re.search(rf"\b(\d{{1,2}})\s+({months_re})\s+(\d{{4}})", lower)
        if m:
            try:
                explicit = datetime(
                    int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)), tzinfo=timezone.utc
                )
            except ValueError:
                explicit = None

    if explicit is not None:
        return _as_utc(explicit), True
    return _as_utc(reference), False


def extract_claim_datetime(
    text: str,
    *,
    now: datetime | None = None,
    reference: datetime | None = None,
) -> datetime | None:
    """Определяет дату/время утверждения.

    Приоритет:
    1. относительная дата в тексте («2 часа назад», «сегодня», «вчера», ...):
       отсчёт идёт от reference (дата пересылки/сообщения), иначе от now;
    2. абсолютная дата в тексте (16.12.2026, 2026-12-16, «16 декабря 2026»);
    3. reference (дата пересланного/цитируемого сообщения);
    4. None (дата утверждения неизвестна).
    """
    dt, _explicit = _claim_datetime_info(text, now=now, reference=reference)
    return dt


def message_reference_datetime(message) -> datetime | None:
    """Дата пересылки/цитируемого сообщения, если она известна."""
    reply = getattr(message, "reply_to_message", None)
    target = reply or message
    origin = getattr(target, "forward_origin", None)
    if origin is not None:
        dt = _as_utc(getattr(origin, "date", None))
        if dt:
            return dt
        dt = _as_utc(getattr(target, "forward_date", None))
        if dt:
            return dt
    if reply is not None:
        dt = _as_utc(getattr(reply, "date", None))
        if dt:
            return dt
    return None


def claim_datetime_info_for_message(message, text: str) -> tuple[datetime | None, bool]:
    """Дата утверждения и признак того, что она взята из текста, а не из даты пересылки."""
    now = _as_utc(getattr(message, "date", None)) or datetime.now(timezone.utc)
    reference = message_reference_datetime(message)
    return _claim_datetime_info(text, now=now, reference=reference)


def claim_datetime_for_message(message, text: str) -> datetime | None:
    dt, _explicit = claim_datetime_info_for_message(message, text)
    return dt


def parse_factcheck_json(text: str) -> dict | None:
    """Достаёт JSON-объект из ответа модели (в т.ч. из ```json ... ```)."""
    if not text:
        return None
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1].strip())

    for candidate in candidates:
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and any(k in data for k in ("verdict", "summary", "evidence")):
            return data
    return None


def _normalize_verdict(value) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower().replace("ё", "е")
    key = re.sub(r"[*_`]", "", key).strip(" .:—-")
    if key in _VERDICT_ALIASES:
        return _VERDICT_ALIASES[key]
    for alias, canonical in _VERDICT_ALIASES.items():
        if alias in key:
            return canonical
    return None


def _parse_confidence(value) -> int:
    if value is None:
        return 0
    raw = str(value).strip().replace(",", ".").replace("%", "")
    try:
        num = float(raw)
    except (TypeError, ValueError):
        return 0
    if 0 < num <= 1.0 and ("." in raw or isinstance(value, float)):
        num *= 100
    return max(0, min(100, int(round(num))))


def _norm_url(value) -> str:
    if not value:
        return ""
    try:
        parts = urlsplit(str(value).strip())
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return ""
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def _norm_url_path(value) -> str:
    """URL без query/fragment: помогает сопоставить источник, если модель сократила ссылку."""
    if not value:
        return ""
    try:
        parts = urlsplit(str(value).strip())
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return ""
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


def _normalize_source_id(value) -> str:
    sid = str(value or "").strip().lower().strip("[]")
    if not sid:
        return ""
    if sid.isdigit():
        return f"s{sid}"
    return sid


def _format_dt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass
class ValidatedFactCheck:
    verdict: str
    confidence: int
    summary: str
    evidence: list[dict] = field(default_factory=list)
    claim_at: datetime | None = None
    fresh: bool = False
    downgraded: bool = False
    reasons: list[str] = field(default_factory=list)
    sources_count: int = 0


def _insufficient_result(
    summary: str,
    reason: str,
    *,
    claim_at: datetime | None,
    fresh: bool,
    sources_count: int,
    confidence: int = 0,
) -> ValidatedFactCheck:
    return ValidatedFactCheck(
        verdict="insufficient",
        confidence=min(confidence, 30),
        summary=summary,
        evidence=[],
        claim_at=claim_at,
        fresh=fresh,
        downgraded=True,
        reasons=[reason],
        sources_count=sources_count,
    )


def validate_factcheck(
    raw,
    sources: list[dict] | None = None,
    *,
    claim_at: datetime | None = None,
    now: datetime | None = None,
    claim_explicit: bool = True,
) -> ValidatedFactCheck:
    """Парсит и валидирует вердикт. Невалидный/недоказанный вердикт понижается."""
    sources = sources or []
    now_utc = _as_utc(now) or datetime.now(timezone.utc)
    claim_utc = _as_utc(claim_at)
    fresh = bool(
        claim_utc is not None
        and timedelta(seconds=-300) <= (now_utc - claim_utc) <= FRESH_CLAIM_WINDOW
    )

    data = raw if isinstance(raw, dict) else parse_factcheck_json(raw)
    if not isinstance(data, dict):
        return _insufficient_result(
            "Модель вернула ответ не в формате JSON — вывод сделать нельзя.",
            "Ответ модели не удалось разобрать как JSON.",
            claim_at=claim_utc,
            fresh=fresh,
            sources_count=len(sources),
        )

    reasons: list[str] = []
    raw_verdict = data.get("verdict")
    verdict = _normalize_verdict(raw_verdict)
    if verdict is None:
        verdict = "insufficient"
        if raw_verdict not in (None, ""):
            reasons.append("Модель вернула неизвестный или неразборчивый вердикт.")
    confidence = _parse_confidence(data.get("confidence"))
    summary = str(data.get("summary") or "").strip()
    if not summary:
        summary = "Краткий вывод модели отсутствует."

    # Индекс источников: по [S#], по точному URL и по source_url.
    by_id: dict[str, dict] = {}
    by_url: dict[str, dict] = {}
    by_url_path: dict[str, dict] = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        sid = _normalize_source_id(src.get("id"))
        if sid:
            by_id[sid] = src
        for candidate in (src.get("href"), src.get("url"), src.get("source_url")):
            norm = _norm_url(candidate)
            if norm and norm not in by_url:
                by_url[norm] = src
            path_key = _norm_url_path(candidate)
            if path_key and path_key not in by_url_path:
                by_url_path[path_key] = src

    raw_evidence = data.get("evidence") or []
    if isinstance(raw_evidence, dict):
        raw_evidence = [raw_evidence]
    if not isinstance(raw_evidence, list):
        raw_evidence = []

    evidence: list[dict] = []
    seen_urls: set[str] = set()
    for item in raw_evidence[:10]:
        if not isinstance(item, dict):
            continue
        source_item = None
        sid_key = _normalize_source_id(item.get("source_id") or item.get("id"))
        if sid_key and sid_key in by_id:
            source_item = by_id[sid_key]

        url_norm = _norm_url(item.get("url"))
        if source_item is None and url_norm:
            source_item = by_url.get(url_norm) or by_url_path.get(_norm_url_path(item.get("url")))
        if source_item is None:
            continue

        canonical_url = _norm_url(source_item.get("href") or source_item.get("url")) or url_norm
        if not canonical_url or canonical_url in seen_urls:
            continue

        quote = str(item.get("quote") or "").strip()
        if not quote:
            continue

        published_dt = _as_utc(source_item.get("published_dt"))
        if published_dt is None:
            published_dt = _as_utc(parse_dt_value(
                source_item.get("published_dt") or source_item.get("published_at")
            ))
        if published_dt is None:
            published_dt = _as_utc(parse_dt_value(item.get("published_at")))
        published_at = _format_dt(published_dt) if published_dt else "не указана"

        source_name = (
            str(source_item.get("source") or "").strip()
            or str(item.get("source") or "").strip()
        )
        title = str(source_item.get("title") or "").strip()
        if not source_name:
            try:
                source_name = urlsplit(canonical_url).hostname or ""
            except ValueError:
                source_name = ""

        seen_urls.add(canonical_url)
        evidence.append({
            "quote": quote[:600],
            "url": canonical_url,
            "source": source_name or title or "источник",
            "source_id": str(source_item.get("id") or "").strip(),
            "title": title,
            "published_at": published_at,
            "published_dt": published_dt,
        })

    strong_verdicts = {"confirmed", "refuted", "partial"}
    strong_evidence = [e for e in evidence if e["url"] and e["quote"] and e["published_dt"]]

    if verdict in strong_verdicts and not strong_evidence:
        reasons.append("Недостаточно источников с ссылкой, цитатой и датой публикации.")
        verdict = "insufficient"
    elif verdict in strong_verdicts and fresh and claim_utc is not None and claim_explicit:
        if not any(e["published_dt"] >= claim_utc for e in strong_evidence):
            reasons.append(
                "Нет источников, опубликованных после даты утверждения (утверждение свежее)."
            )
            verdict = "insufficient"

    if verdict not in VERDICT_LABELS:
        verdict = "insufficient"

    if verdict == "insufficient":
        # У вердикта «Недостаточно данных» нет осмысленного процента уверенности.
        confidence = 0

    return ValidatedFactCheck(
        verdict=verdict,
        confidence=confidence,
        summary=summary[:4000],
        evidence=evidence[:_MAX_EVIDENCE],
        claim_at=claim_utc,
        fresh=fresh,
        downgraded=bool(reasons),
        reasons=reasons,
        sources_count=len(sources),
    )


def parse_dt_value(value) -> datetime | None:
    # Импорт локально, чтобы не дублировать парсер дат из web_utils.
    from web_utils import parse_published_datetime
    return parse_published_datetime(value)


def validate_factcheck_reply(
    raw,
    sources: list[dict] | None = None,
    *,
    claim_at: datetime | None = None,
    now: datetime | None = None,
) -> ValidatedFactCheck:
    return validate_factcheck(raw, sources, claim_at=claim_at, now=now)


# ─── Хранилище источников для кнопки «Показать источники» ──

_fc_store: OrderedDict[str, dict] = OrderedDict()


def _prune_store(now: float | None = None) -> None:
    now = now or time.time()
    expired = [tok for tok, entry in _fc_store.items() if now - entry["created_at"] > _FC_TTL]
    for tok in expired:
        _fc_store.pop(tok, None)
    while len(_fc_store) > _FC_MAX_ENTRIES:
        _fc_store.popitem(last=False)


def _safe_url_for_html(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return ""
    return url


def _confidence_line(result: ValidatedFactCheck) -> str:
    if result.verdict == "insufficient":
        return "📊 <b>Уверенность:</b> — <i>(недостаточно доказательств)</i>"
    return f"📊 <b>Уверенность:</b> <code>{result.confidence}%</code>"


def render_main_html(result: ValidatedFactCheck, model_header: str) -> str:
    label = VERDICT_LABELS.get(result.verdict, VERDICT_LABELS["insufficient"])
    emoji = VERDICT_EMOJI.get(result.verdict, "❓")
    parts = [
        model_header,
        "",
        f"{emoji} <b>Вердикт:</b> {html.escape(label)}",
        _confidence_line(result),
        "",
        "<b>Разбор:</b>",
        to_html(result.summary[:2600]),
    ]
    if result.evidence:
        parts.append("")
        parts.append(f"📚 <b>Источников:</b> {len(result.evidence)}")
    else:
        parts.append("")
        parts.append("📚 <b>Источников:</b> нет")
    if result.reasons:
        parts.append("")
        for reason in result.reasons:
            parts.append(f"⚠️ <i>{html.escape(reason)}</i>")
    return "\n".join(parts)


def render_sources_html(result: ValidatedFactCheck, model_header: str) -> str:
    """Развёрнутый вид: разбор остаётся на месте, источники добавляются ниже."""
    label = VERDICT_LABELS.get(result.verdict, VERDICT_LABELS["insufficient"])
    emoji = VERDICT_EMOJI.get(result.verdict, "❓")
    header_parts = [
        model_header,
        "",
        f"{emoji} <b>Вердикт:</b> {html.escape(label)}",
        _confidence_line(result),
        "",
        "<b>Разбор:</b>",
        to_html(result.summary[:2600]),
    ]
    if result.reasons:
        header_parts.append("")
        for reason in result.reasons:
            header_parts.append(f"⚠️ <i>{html.escape(reason)}</i>")
    header = "\n".join(header_parts)

    sources_heading = "📚 <b>Источники:</b>"
    if not result.evidence:
        return f"{header}\n\n{sources_heading}\nПодходящих источников не найдено."

    blocks: list[str] = []
    # Ограничение Telegram — 4096 символов; оставляем запас под разметку.
    total = len(header) + len(sources_heading) + 6
    for i, ev in enumerate(result.evidence, start=1):
        url = _safe_url_for_html(ev.get("url", ""))
        title = html.escape((ev.get("title") or ev.get("source") or "Источник")[:160])
        source = html.escape((ev.get("source") or "")[:100])
        published = html.escape((ev.get("published_at") or "не указана")[:60])
        quote = html.escape((ev.get("quote") or "")[:300])
        if url:
            link = f'<a href="{html.escape(url, quote=True)}">{title}</a>'
        else:
            link = title
        line = [f"{i}. {link}"]
        meta = ", ".join(x for x in (source, published) if x)
        if meta:
            line.append(f"<i>{meta}</i>")
        if quote:
            line.append(f"<blockquote>{quote}</blockquote>")
        block = "\n".join(line)
        if total + len(block) + 2 > 3800:
            if blocks:
                blocks.append("<i>…и ещё источники</i>")
            else:
                # Не влезает даже первый блок с цитатой — оставляем хотя бы ссылку.
                short = f"{i}. {link}"
                if total + len(short) + 2 <= 3800:
                    blocks.append(short)
            break
        blocks.append(block)
        total += len(block) + 2

    if not blocks:
        return header
    return f"{header}\n\n{sources_heading}\n\n" + "\n\n".join(blocks)


def _show_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("📚 Показать источники", callback_data=f"fcs:{token}")
    ]])


def _hide_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("🔼 Скрыть источники", callback_data=f"fch:{token}")
    ]])


def build_factcheck_message(
    result: ValidatedFactCheck,
    model_header: str,
    *,
    chat_id: int,
    author_id: int | None = None,
) -> tuple[str, InlineKeyboardMarkup | None]:
    """Возвращает HTML основного сообщения и клавиатуру с кнопкой источников."""
    main_html = render_main_html(result, model_header)
    if not result.evidence:
        return main_html, None

    sources_html = render_sources_html(result, model_header)
    now = time.time()
    _prune_store(now)
    token = secrets.token_urlsafe(8)
    _fc_store[token] = {
        "chat_id": chat_id,
        "author_id": author_id,
        "main_html": main_html,
        "sources_html": sources_html,
        "evidence": result.evidence,
        "created_at": now,
    }
    return main_html, _show_keyboard(token)


async def handle_factcheck_callback(update, context) -> bool:
    """Кнопки «Показать/Скрыть источники»."""
    query = getattr(update, "callback_query", None)
    if not query:
        return False
    data = query.data or ""
    if data.startswith("fcs:"):
        expand = True
    elif data.startswith("fch:"):
        expand = False
    else:
        return False

    token = data.split(":", 1)[1]
    now = time.time()
    entry = _fc_store.get(token)
    if not entry or now - entry["created_at"] > _FC_TTL:
        _fc_store.pop(token, None)
        try:
            await query.answer("Кнопка устарела, отправьте сообщение заново.", show_alert=True)
        except Exception:
            pass
        return True

    message = getattr(query, "message", None)
    query_chat_id = getattr(getattr(message, "chat", None), "id", None)
    if query_chat_id is not None and query_chat_id != entry["chat_id"]:
        try:
            await query.answer("Это кнопка из другого чата.", show_alert=True)
        except Exception:
            pass
        return True

    try:
        if expand:
            await query.edit_message_text(
                text=entry["sources_html"],
                parse_mode="HTML",
                reply_markup=_hide_keyboard(token),
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
            await query.answer("Источники показаны")
        else:
            await query.edit_message_text(
                text=entry["main_html"],
                parse_mode="HTML",
                reply_markup=_show_keyboard(token),
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
            await query.answer()
    except BadRequest as e:
        logger.warning("Не удалось переключить источники фактчека: %s", e)
        try:
            await query.answer("Не удалось открыть источники.")
        except Exception:
            pass
    return True
