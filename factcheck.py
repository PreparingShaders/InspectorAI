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
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit, urlunsplit

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.error import BadRequest

from concurrency import spawn_background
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


def _extract_json_dicts(text: str) -> list[dict]:
    if not text:
        return []
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1].strip())

    dicts: list[dict] = []
    for candidate in candidates:
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            dicts.append(data)
    return dicts


def parse_factcheck_json(text: str) -> dict | None:
    """Достаёт JSON-объект из ответа модели (в т.ч. из ```json ... ```)."""
    for data in _extract_json_dicts(text):
        if any(k in data for k in ("verdict", "summary", "evidence")):
            return data
    return None


_PLAN_MAX_CLAIMS = 3
_PLAN_MAX_QUERIES = 4


def parse_factcheck_plan(text: str) -> dict | None:
    """Разбирает ответ модели-планировщика: проверяемые утверждения и запросы."""
    for data in _extract_json_dicts(text):
        if "claims" not in data and "queries" not in data:
            continue
        raw_claims = data.get("claims") or []
        if isinstance(raw_claims, str):
            raw_claims = [raw_claims]
        claims: list[str] = []
        if isinstance(raw_claims, list):
            for item in raw_claims:
                if isinstance(item, dict):
                    item = item.get("claim") or item.get("text") or ""
                clean = re.sub(r"\s+", " ", str(item or "")).strip()
                if clean and clean not in claims:
                    claims.append(clean[:300])
                if len(claims) >= _PLAN_MAX_CLAIMS:
                    break

        raw_queries = data.get("queries") or []
        if isinstance(raw_queries, str):
            raw_queries = [raw_queries]
        queries: list[str] = []
        seen: set[str] = set()
        if isinstance(raw_queries, list):
            for item in raw_queries:
                if isinstance(item, dict):
                    item = item.get("query") or item.get("text") or ""
                clean = re.sub(r"\s+", " ", str(item or "")).strip()
                key = clean.lower()
                if clean and key not in seen:
                    seen.add(key)
                    queries.append(clean[:200])
                if len(queries) >= _PLAN_MAX_QUERIES:
                    break

        if claims or queries:
            return {"claims": claims, "queries": queries}
    return None


def fallback_factcheck_plan(text: str) -> dict:
    """Запасной план без LLM: само утверждение + фактчек/опровержение."""
    claim = re.sub(r"\s+", " ", (text or "").strip())[:300]
    if not claim:
        return {"claims": [], "queries": []}
    short = claim[:120]
    queries = [claim[:200], f"{short} фактчек", f"{short} опровержение"]
    return {"claims": [claim], "queries": list(dict.fromkeys(queries))}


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


_ASSESSMENT_ALIASES = {
    "supported": "supported",
    "подтверждено": "supported",
    "подтверждается": "supported",
    "верно": "supported",
    "true": "supported",
    "refuted": "refuted",
    "опровергнуто": "refuted",
    "опровергается": "refuted",
    "ложь": "refuted",
    "фейк": "refuted",
    "false": "refuted",
    "partial": "partial",
    "частично": "partial",
    "частично подтверждено": "partial",
    "частично верно": "partial",
    "unclear": "unclear",
    "unknown": "unclear",
    "unverified": "unclear",
    "неясно": "unclear",
    "непонятно": "unclear",
    "недостаточно данных": "unclear",
}


def _normalize_assessment(value) -> str:
    key = str(value or "").strip().lower().replace("ё", "е")
    key = re.sub(r"[*_`]", "", key).strip(" .:—-")
    if not key:
        return ""
    if key in _ASSESSMENT_ALIASES:
        return _ASSESSMENT_ALIASES[key]
    for alias, canonical in _ASSESSMENT_ALIASES.items():
        if alias in key:
            return canonical
    return "unclear"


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
    analysis: str = ""
    claims: list[dict] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)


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
    analysis = str(data.get("analysis") or "").strip()[:4000]

    claims: list[dict] = []
    raw_claims = data.get("claims") or []
    if isinstance(raw_claims, dict):
        raw_claims = [raw_claims]
    if isinstance(raw_claims, list):
        for item in raw_claims[:6]:
            if isinstance(item, dict):
                claim_text = str(item.get("claim") or item.get("text") or "").strip()
                assessment = _normalize_assessment(item.get("assessment"))
                comment = str(item.get("comment") or item.get("explanation") or "").strip()
            elif isinstance(item, str):
                claim_text, assessment, comment = item.strip(), "", ""
            else:
                continue
            if not claim_text and not comment:
                continue
            claims.append({
                "claim": claim_text[:400],
                "assessment": assessment,
                "comment": comment[:600],
            })

    missing_info: list[str] = []
    raw_missing = data.get("missing_info") or []
    if isinstance(raw_missing, str):
        raw_missing = [raw_missing]
    if isinstance(raw_missing, list):
        for item in raw_missing[:6]:
            text = re.sub(r"\s+", " ", str(item or "")).strip()
            if text:
                missing_info.append(text[:300])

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
        analysis=analysis,
        claims=claims,
        missing_info=missing_info,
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

# Ожидание уточнения после кнопки «Добавить контекст»: (chat_id, user_id) -> запись.
_PENDING_TTL = 600.0
_pending_context: dict[tuple[int, int], dict] = {}


def _prune_store(now: float | None = None) -> None:
    now = now or time.time()
    expired = [tok for tok, entry in _fc_store.items() if now - entry["created_at"] > _FC_TTL]
    for tok in expired:
        _fc_store.pop(tok, None)
    while len(_fc_store) > _FC_MAX_ENTRIES:
        _fc_store.popitem(last=False)


def set_pending_context(chat_id: int, user_id: int, query: str) -> None:
    now = time.time()
    for key in [k for k, v in _pending_context.items() if now - v["created_at"] > _PENDING_TTL]:
        _pending_context.pop(key, None)
    _pending_context[(int(chat_id), int(user_id))] = {
        "query": query or "",
        "created_at": now,
    }


def pop_pending_context(chat_id: int, user_id: int) -> str | None:
    """Возвращает исходный запрос, если пользователь ждал ввода уточнения."""
    key = (int(chat_id), int(user_id))
    entry = _pending_context.pop(key, None)
    if not entry:
        return None
    if time.time() - entry["created_at"] > _PENDING_TTL:
        return None
    return entry.get("query") or ""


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


_ASSESSMENT_ICON = {
    "supported": "✅",
    "refuted": "❌",
    "partial": "⚠️",
    "unclear": "❓",
}


def _render_claim_lines(claims, *, max_claims: int, claim_len: int, comment_len: int) -> list[str]:
    items = [c for c in (claims or []) if isinstance(c, dict)]
    lines: list[str] = []
    for item in items[:max_claims]:
        icon = _ASSESSMENT_ICON.get(item.get("assessment") or "", "•")
        claim = html.escape(str(item.get("claim") or "").strip()[:claim_len])
        comment = html.escape(str(item.get("comment") or "").strip()[:comment_len])
        if claim and comment:
            lines.append(f"{icon} <b>{claim}</b> — {comment}")
        elif claim:
            lines.append(f"{icon} <b>{claim}</b>")
        elif comment:
            lines.append(f"{icon} {comment}")
    if len(items) > max_claims:
        lines.append("<i>…и ещё пункты</i>")
    return lines


def _factcheck_header_parts(
    result: ValidatedFactCheck, model_header: str, *, compact: bool = False,
) -> list[str]:
    label = VERDICT_LABELS.get(result.verdict, VERDICT_LABELS["insufficient"])
    emoji = VERDICT_EMOJI.get(result.verdict, "❓")
    if compact:
        max_analysis, max_summary = 800, 350
        max_claims, claim_len, comment_len, max_missing = 2, 100, 120, 2
    else:
        max_analysis, max_summary = 1300, 500
        max_claims, claim_len, comment_len, max_missing = 4, 110, 150, 3

    parts = [
        model_header,
        "",
        f"{emoji} <b>Вердикт:</b> {html.escape(label)}",
        _confidence_line(result),
    ]
    summary = (result.summary or "").strip()
    analysis = (result.analysis or "").strip()
    if analysis and summary and analysis != summary:
        parts += [
            "", "<b>Вывод:</b>", to_html(summary[:max_summary]),
            "", "<b>Разбор:</b>", to_html(analysis[:max_analysis]),
        ]
    else:
        body = analysis or summary
        parts += ["", "<b>Разбор:</b>", to_html(body[:max_analysis])]

    claim_lines = _render_claim_lines(
        result.claims, max_claims=max_claims, claim_len=claim_len, comment_len=comment_len,
    )
    if claim_lines:
        parts += ["", "<b>По пунктам:</b>"] + claim_lines

    missing = [
        re.sub(r"\s+", " ", str(m or "")).strip()
        for m in (result.missing_info or [])
    ]
    missing = [m for m in missing if m][:max_missing]
    if missing:
        parts += ["", "<b>Чего не хватает:</b>"]
        for item in missing:
            parts.append(f"• {html.escape(item[:(150 if compact else 200)])}")
    return parts


def render_main_html(result: ValidatedFactCheck, model_header: str) -> str:
    parts = _factcheck_header_parts(result, model_header, compact=False)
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
    header_parts = _factcheck_header_parts(result, model_header, compact=True)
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


def _factcheck_keyboard(
    token: str, *, sources_visible: bool = False, has_evidence: bool = True,
) -> InlineKeyboardMarkup:
    rows = []
    if has_evidence:
        if sources_visible:
            rows.append([InlineKeyboardButton("🔼 Скрыть источники", callback_data=f"fch:{token}")])
        else:
            rows.append([InlineKeyboardButton("📚 Показать источники", callback_data=f"fcs:{token}")])
    rows.append([
        InlineKeyboardButton("🔄 Перепроверить", callback_data=f"fcr:{token}"),
        InlineKeyboardButton("❓ Объясни проще", callback_data=f"fce:{token}"),
    ])
    rows.append([InlineKeyboardButton("➕ Добавить контекст", callback_data=f"fca:{token}")])
    return InlineKeyboardMarkup(rows)


def _show_keyboard(token: str) -> InlineKeyboardMarkup:
    return _factcheck_keyboard(token)


def _hide_keyboard(token: str) -> InlineKeyboardMarkup:
    return _factcheck_keyboard(token, sources_visible=True)


def build_factcheck_message(
    result: ValidatedFactCheck,
    model_header: str,
    *,
    chat_id: int,
    author_id: int | None = None,
    query: str | None = None,
    thread_id: int | None = None,
) -> tuple[str, InlineKeyboardMarkup]:
    """Возвращает HTML основного сообщения и клавиатуру действий."""
    main_html = render_main_html(result, model_header)
    sources_html = render_sources_html(result, model_header) if result.evidence else main_html
    now = time.time()
    _prune_store(now)
    token = secrets.token_urlsafe(8)
    _fc_store[token] = {
        "chat_id": chat_id,
        "author_id": author_id,
        "main_html": main_html,
        "sources_html": sources_html,
        "evidence": result.evidence,
        "result": result,
        "query": query or "",
        "thread_id": thread_id,
        "created_at": now,
    }
    return main_html, _factcheck_keyboard(token, has_evidence=bool(result.evidence))


def factcheck_speech_text(result: ValidatedFactCheck) -> str:
    """Текст вердикта для озвучки (не JSON и не HTML)."""
    label = VERDICT_LABELS.get(result.verdict, VERDICT_LABELS["insufficient"])
    parts = [f"Вердикт: {label}."]
    if result.summary:
        parts.append(result.summary)
    if result.analysis:
        parts.append(result.analysis)
    return "\n".join(parts)


def _explain_prompt(entry: dict) -> str:
    result = entry.get("result")
    parts = [f"Исходное утверждение: {entry.get('query') or '—'}"]
    if result is not None:
        parts.append(f"Вердикт: {VERDICT_LABELS.get(result.verdict, result.verdict)}")
        if result.summary:
            parts.append(f"Кратко: {result.summary[:1200]}")
        if result.analysis:
            parts.append(f"Разбор: {result.analysis[:2500]}")
        if result.claims:
            claims = "; ".join(
                f"{c.get('claim', '')} — {c.get('comment', '')}"
                for c in result.claims[:5] if isinstance(c, dict)
            )
            if claims:
                parts.append(f"Утверждения: {claims[:1500]}")
    return (
        "Объясни этот результат фактчека максимально простыми словами, как для человека, "
        "который не понял формулировку. Без канцелярита, коротко (до 1500 символов): "
        "что проверяли, что выяснилось, насколько можно верить и что стоит уточнить.\n\n"
        + "\n".join(parts)
    )


async def handle_factcheck_callback(update, context) -> bool:
    """Кнопки фактчека: источники, перепроверить, объяснить проще, добавить контекст."""
    query = getattr(update, "callback_query", None)
    if not query:
        return False
    data = query.data or ""
    prefix = data.split(":", 1)[0]
    if prefix not in ("fcs", "fch", "fcr", "fce", "fca"):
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

    has_evidence = bool(entry.get("evidence"))
    if prefix in ("fcs", "fch"):
        expand = prefix == "fcs"
        try:
            if expand:
                await query.edit_message_text(
                    text=entry["sources_html"],
                    parse_mode="HTML",
                    reply_markup=_factcheck_keyboard(
                        token, sources_visible=True, has_evidence=has_evidence,
                    ),
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                )
                await query.answer("Источники показаны")
            else:
                await query.edit_message_text(
                    text=entry["main_html"],
                    parse_mode="HTML",
                    reply_markup=_factcheck_keyboard(
                        token, sources_visible=False, has_evidence=has_evidence,
                    ),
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

    if prefix == "fca":
        user_id = getattr(getattr(query, "from_user", None), "id", None)
        if message is not None and isinstance(user_id, int):
            set_pending_context(entry["chat_id"], user_id, entry.get("query") or "")
            try:
                await query.answer("Напишите уточнение следующим сообщением", show_alert=True)
            except Exception:
                pass
            try:
                await message.reply_text(
                    "✍️ Отправьте уточнение или дополнительный контекст одним сообщением — "
                    "я перепроверю утверждение с его учётом (в течение 10 минут).",
                    message_thread_id=entry.get("thread_id"),
                )
            except Exception as e:
                logger.warning("Не удалось попросить контекст для фактчека: %s", e)
        return True

    # fcr — перепроверить, fce — объяснить проще.
    from llm_service import process_llm

    if prefix == "fcr":
        original = entry.get("query") or ""
        if not original:
            try:
                await query.answer("Нет исходного запроса для перепроверки.", show_alert=True)
            except Exception:
                pass
            return True
        try:
            await query.answer("🔄 Перепроверяю по свежим источникам…")
        except Exception:
            pass
        spawn_background(
            process_llm(
                update, context, original, mode="inspector",
                thread_id=entry.get("thread_id"),
                skip_cooldown=True,
            ),
            name="factcheck-recheck",
        )
        return True

    # fce
    try:
        await query.answer("❓ Объясняю проще…")
    except Exception:
        pass
    await process_llm(
        update, context, _explain_prompt(entry), mode="chat",
        thread_id=entry.get("thread_id"),
        skip_cooldown=True,
    )
    return True
