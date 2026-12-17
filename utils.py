import asyncio
import html
import logging
import os
import re
import secrets
import tempfile
import time
from collections import OrderedDict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.ext import ApplicationHandlerStop

from handlers.state import authorized_users
from instagram_media import download_instagram_reel

def to_html(text: str) -> str:
    """
    Преобразует Markdown от LLM в безопасный HTML для Telegram,
    правильно обрабатывая вложенность и экранирование.
    """
    if not text:
        return ""

    # Обрабатываем блочные элементы, такие как код, чтобы их содержимое не форматировалось
    code_blocks = {}
    def extract_code_blocks(m):
        key = f"__CODE_BLOCK_{len(code_blocks)}__"
        lang = html.escape(m.group(1) or "")
        code = html.escape(m.group(2))
        code_blocks[key] = f'<pre><code class="language-{lang}">{code}</code></pre>'
        return key

    processed_text = re.sub(r'```(\w*)\n(.*?)\n```', extract_code_blocks, text, flags=re.DOTALL)

    # Экранируем весь остальной текст, чтобы предотвратить HTML-инъекции
    processed_text = html.escape(processed_text)

    # Теперь применяем inline-форматирование к уже экранированному тексту.
    # Теги <b>, <i> и т.д. не будут экранированы, т.к. мы их добавляем после.
    replacements = {
        r'\*\*(.*?)\*\*': r'<b>\1</b>',
        r'\*(.*?)\*': r'<i>\1</i>',
        r'~~(.*?)~~': r'<s>\1</s>',
        r'`(.*?)`': r'<code>\1</code>',
    }
    for pattern, replacement in replacements.items():
        processed_text = re.sub(pattern, replacement, processed_text)

    # Списки (должны идти после inline, чтобы не конфликтовать с `*`)
    processed_text = re.sub(r'^\s*•\s+', '• ', processed_text, flags=re.MULTILINE) # Восстанавливаем, если было экранировано
    processed_text = re.sub(r'^\s*[\*\-]\s+', '• ', processed_text, flags=re.MULTILINE)
    processed_text = re.sub(r'^\s*\d+\.\s+', '• ', processed_text, flags=re.MULTILINE)

    # Возвращаем на место блоки кода
    for key, block in code_blocks.items():
        processed_text = processed_text.replace(html.escape(key), block)

    return processed_text

def get_model_short_name(model_path: str, provider: str) -> str:
    if not model_path: return "Auto"
    if provider == "gemini":
        return model_path.replace("models/", "")
    return model_path.split("/")[-1].split(":")[0]


# ─── LinkFixer ───────────────────────────────────────────
# Публичные фронтенды для превью в Telegram. Список настраивается через .env,
# порядок = приоритет; кнопка «Другой прокси» появляется, только если вариантов > 1.
# По умолчанию оставлены только проверенные в живом Telegram:
# - Instagram: toinstagram.com (adamlikes.men и instagram7.com превью не дают);
# - X: fxtwitter/fixupx/vxtwitter;
# - TikTok: tnktok (tiktokez — резерв).
def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


INSTAGRAM_FRONTENDS = _env_list("INSTAGRAM_PROXIES", "toinstagram.com")
TWITTER_FRONTENDS = _env_list("TWITTER_PROXIES", "fxtwitter.com,fixupx.com,vxtwitter.com")
TIKTOK_FRONTENDS = _env_list("TIKTOK_PROXIES", "tnktok.com,tiktokez.com")

# Хосты Instagram: обычные + старые/текущие прокси, чтобы чинить уже
# пересланные ссылки (dlinstagram, ddinstagram, kkinstagram и т.п.).
INSTAGRAM_HOSTS = {
    "instagram.com", "www.instagram.com", "m.instagram.com",
    "instagr.am", "www.instagr.am",
    "dlinstagram.com", "www.dlinstagram.com",
    "ddinstagram.com", "www.ddinstagram.com", "d.ddinstagram.com", "g.ddinstagram.com",
    "kkinstagram.com", "www.kkinstagram.com",
    "fkinstagram.com", "www.fkinstagram.com",
    "toinstagram.com", "www.toinstagram.com",
    "adamlikes.men", "www.adamlikes.men",
    "instagram7.com", "www.instagram7.com",
}
TWITTER_HOSTS = {
    "x.com", "www.x.com", "mobile.x.com",
    "twitter.com", "www.twitter.com", "mobile.twitter.com",
    "fxtwitter.com", "www.fxtwitter.com",
    "fixupx.com", "www.fixupx.com",
    "vxtwitter.com", "www.vxtwitter.com",
}
TIKTOK_HOSTS = {
    "tiktok.com", "www.tiktok.com", "m.tiktok.com",
    "vm.tiktok.com", "vt.tiktok.com",
    "tnktok.com", "www.tnktok.com",
    "tfxktok.com", "www.tfxktok.com",
    "tiktokez.com", "www.tiktokez.com",
    "kktiktok.com", "vxtiktok.com",
}

URL_RE = re.compile(r'https?://[^\s<>"\']+')
IG_CONTENT_PATH_RE = re.compile(
    r"^/(?:[A-Za-z0-9_.]+/)?(?:p|reel|reels|tv)/[A-Za-z0-9_-]+/?$"
    r"|^/stories/[A-Za-z0-9_.]+/\d+/?$"
)
_LINKFIX_TTL = 86400.0
_LINKFIX_MAX_ENTRIES = 2000
_linkfix_store: "OrderedDict[str, dict]" = OrderedDict()


def _prune_linkfix_store(now: float) -> None:
    for token in [t for t, e in _linkfix_store.items() if now - e["created_at"] > _LINKFIX_TTL]:
        _linkfix_store.pop(token, None)
    while len(_linkfix_store) > _LINKFIX_MAX_ENTRIES:
        _linkfix_store.popitem(last=False)


def _instagram_query(path: str, query: str) -> str:
    """Для постов/reels оставляем только img_index карусели, остальное — трекинг."""
    if re.search(r"(?:^|/)p/[A-Za-z0-9_-]+/?$", path):
        for key, value in parse_qsl(query, keep_blank_values=False):
            if key.lower() == "img_index" and value.isdigit() and int(value) > 0:
                return urlencode({"img_index": value})
    return ""


def build_url_variants(url: str) -> tuple[str, list[str]] | None:
    """Возвращает (платформа, список URL через разные прокси) или None."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if not host:
        return None
    path = parts.path or "/"

    if host in INSTAGRAM_HOSTS:
        if not IG_CONTENT_PATH_RE.match(path):
            return None
        query = _instagram_query(path, parts.query)
        return "instagram", [
            urlunsplit(("https", frontend, path, query, ""))
            for frontend in INSTAGRAM_FRONTENDS
        ]

    if host in TWITTER_HOSTS:
        if "/status/" not in path and "/statuses/" not in path and "/i/web/status/" not in path:
            return None
        return "twitter", [
            urlunsplit(("https", frontend, path, "", ""))
            for frontend in TWITTER_FRONTENDS
        ]

    if host in TIKTOK_HOSTS:
        if path in ("", "/"):
            return None
        return "tiktok", [
            urlunsplit(("https", frontend, path, "", ""))
            for frontend in TIKTOK_FRONTENDS
        ]

    return None


def rewrite_links(text: str) -> tuple[list[str], int] | None:
    """Строит варианты текста с заменёнными ссылками.

    Возвращает (варианты_текста, число_фронтендов) или None, если чинить нечего.
    """
    matches = list(URL_RE.finditer(text))
    replacements = []
    max_variants = 0
    for match in matches:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;:!?)")
        trailing = raw[len(trimmed):]
        built = build_url_variants(trimmed)
        if not built:
            continue
        platform, urls = built
        if not urls:
            continue
        replacements.append((match.start(), match.end(), trimmed, trailing, platform, urls))
        max_variants = max(max_variants, len(urls))

    if not replacements:
        return None

    variants_text = []
    for idx in range(max_variants):
        pieces = []
        last = 0
        for start, end, trimmed, trailing, platform, urls in replacements:
            pieces.append(text[last:start])
            pieces.append(urls[idx % len(urls)] + trailing)
            last = end
        pieces.append(text[last:])
        variants_text.append("".join(pieces))
    return variants_text, max_variants


_INSTAGRAM_REEL_PATH_RE = re.compile(
    r"^/(?:[A-Za-z0-9_.]+/)?(?:reel|reels|tv)/[A-Za-z0-9_-]+/?$"
)
_INVISIBLE_URL_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_URL_TRAILING_CHARS = ".,;:!?)]}>\"'»…"


def _clean_url_token(raw: str) -> str:
    """Убирает невидимые символы и хвостовую пунктуацию, которые могут прилипнуть к ссылке."""
    return _INVISIBLE_URL_CHARS_RE.sub("", raw).rstrip(_URL_TRAILING_CHARS)


def _single_instagram_reel_url(text: str) -> str | None:
    """Возвращает очищенную ссылку, если в тексте ровно одна ссылка на Instagram Reels."""
    matches = list(URL_RE.finditer(text))
    if not matches:
        return None
    unique_urls: list[str] = []
    for match in matches:
        cleaned = _clean_url_token(match.group(0))
        if cleaned and cleaned not in unique_urls:
            unique_urls.append(cleaned)
    if len(unique_urls) != 1:
        return None
    trimmed = unique_urls[0]
    built = build_url_variants(trimmed)
    if not built:
        return None
    platform, urls = built
    if platform != "instagram" or not urls:
        return None
    path = urlsplit(trimmed).path or "/"
    if not _INSTAGRAM_REEL_PATH_RE.match(path):
        return None
    return urlunsplit(("https", "www.instagram.com", path, "", ""))


def _instagram_reel_caption(user_name: str, text: str, reel_url: str) -> str:
    extra = re.sub(r"\s+", " ", URL_RE.sub("", text)).strip()
    lines = [f"✅ <b>От {user_name}:</b>"]
    if extra:
        lines.append(html.escape(extra[:700]))
    lines.append(
        f'<a href="{html.escape(reel_url, quote=True)}">🎬 Instagram Reels</a>'
    )
    return "\n".join(lines)


async def _update_reel_status(
    context, chat_id: int, message_id, text: str
) -> None:
    if message_id is None:
        return
    try:
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id, text=text
        )
    except Exception as e:
        logging.debug("Не удалось обновить статус Reels: %s", e)


async def _delete_reel_status(context, chat_id: int, message_id) -> None:
    if message_id is None:
        return
    try:
        await context.bot.delete_message(chat_id=chat_id, message_id=message_id)
    except Exception as e:
        logging.debug("Не удалось удалить статус Reels: %s", e)


_REEL_PROGRESS_INTERVAL = 1.2


async def _send_instagram_reel_video(
    context, message, reel_url: str, text: str, user_name: str
) -> bool:
    """Скачивает Reels и отправляет его в чат как обычное воспроизводимое видео."""
    thread_id = getattr(message, "message_thread_id", None)

    # Показываем пользователю, что бот действительно начал работу.
    status_message_id = None
    try:
        status_msg = await context.bot.send_message(
            chat_id=message.chat_id,
            text="⏳ Скачиваю Reels из Instagram…",
            message_thread_id=thread_id,
        )
        status_message_id = getattr(status_msg, "message_id", None)
    except Exception as e:
        logging.debug("Не удалось показать статус Reels: %s", e)

    latest_progress: dict[str, int | None] = {"percent": None}

    def on_progress(info: dict) -> None:
        if info.get("status") == "downloading":
            latest_progress["percent"] = info.get("percent")

    async def progress_updater() -> None:
        last_shown = None
        while True:
            await asyncio.sleep(_REEL_PROGRESS_INTERVAL)
            pct = latest_progress["percent"]
            if pct is None or pct == last_shown:
                continue
            last_shown = pct
            await _update_reel_status(
                context,
                message.chat_id,
                status_message_id,
                f"⏳ Скачиваю Reels из Instagram… {pct}%",
            )

    updater_task = (
        asyncio.create_task(progress_updater())
        if status_message_id is not None
        else None
    )

    async def stop_updater() -> None:
        nonlocal updater_task
        if updater_task is None:
            return
        updater_task.cancel()
        try:
            await updater_task
        except asyncio.CancelledError:
            pass
        updater_task = None

    try:
        with tempfile.TemporaryDirectory(prefix="ig_reel_") as tmp:
            try:
                media = await download_instagram_reel(
                    reel_url, tmp, progress_callback=on_progress
                )
            except Exception as e:
                logging.warning(
                    "⚠️ Не удалось скачать Instagram Reel %s: %s", reel_url, e
                )
                return False

            # Сначала гарантированно останавливаем прогресс скачивания,
            # иначе он может перезаписать статус отправки обратно на «Скачиваю…».
            latest_progress["percent"] = None
            await stop_updater()
            await _update_reel_status(
                context,
                message.chat_id,
                status_message_id,
                "📤 Отправляю видео в Telegram…",
            )
            caption = _instagram_reel_caption(user_name, text, reel_url)
            video_kwargs = {
                "chat_id": message.chat_id,
                "video": media["path"],
                "caption": caption,
                "parse_mode": "HTML",
                "supports_streaming": True,
                "message_thread_id": thread_id,
                "write_timeout": 120,
                "read_timeout": 120,
            }
            # Явно передаём размеры и длительность: без них Telegram на
            # телефоне иногда растягивает вертикальный ролик в квадрат.
            width, height = media.get("width"), media.get("height")
            if width and height:
                video_kwargs["width"] = int(width)
                video_kwargs["height"] = int(height)
            duration = media.get("duration")
            if duration:
                video_kwargs["duration"] = int(round(float(duration)))
            try:
                await context.bot.send_video(**video_kwargs)
            except Exception as e:
                logging.error("⚠️ Не удалось отправить Instagram Reel: %s", e)
                return False

            try:
                await message.delete()
            except Exception as e:
                logging.debug("Не удалось удалить исходное сообщение с Reel: %s", e)
            return True
    finally:
        await stop_updater()
        await _delete_reel_status(context, message.chat_id, status_message_id)


def _linkfix_keyboard(token: str, show_button: bool) -> InlineKeyboardMarkup | None:
    if not show_button:
        return None
    return InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Другой прокси", callback_data=f"lfx:{token}")]])


async def link_fixer_logic(update, context):
    message = update.message or update.edited_message
    if not message or not message.from_user:
        return
    if message.from_user.id not in authorized_users:
        return

    text = message.text or message.caption or ""
    if not text:
        return

    rewritten = rewrite_links(text)
    if not rewritten:
        return
    variants_text, count = rewritten

    user_name = html.escape(message.from_user.first_name or "")
    reel_url = _single_instagram_reel_url(text)
    if reel_url is None and re.search(
        r"instagram\.com/(?:reel|reels|tv)/", text, re.IGNORECASE
    ):
        logging.warning(
            "LinkFixer: Reels не распознан как одиночная ссылка (ссылок: %d) — отправляю превью",
            len(list(URL_RE.finditer(text))),
        )
    if reel_url and await _send_instagram_reel_video(
        context, message, reel_url, text, user_name
    ):
        raise ApplicationHandlerStop

    final_messages = [
        f"✅ <b>От {user_name}:</b>\n{html.escape(v)}" for v in variants_text
    ]
    token = secrets.token_urlsafe(8)
    show_button = count > 1
    reply_markup = _linkfix_keyboard(token, show_button)

    try:
        await message.delete()
        sent = await context.bot.send_message(
            chat_id=message.chat_id,
            text=final_messages[0],
            parse_mode="HTML",
            message_thread_id=getattr(message, "message_thread_id", None),
            link_preview_options=LinkPreviewOptions(is_disabled=False, prefer_large_media=True),
            reply_markup=reply_markup,
        )
        if show_button:
            now = time.time()
            _linkfix_store[token] = {
                "chat_id": message.chat_id,
                "message_id": getattr(sent, "message_id", None),
                "author_id": message.from_user.id,
                "messages": final_messages,
                "index": 0,
                "created_at": now,
                "platforms": [v for v in variants_text],
            }
            _prune_linkfix_store(now)
    except Exception as e:
        logging.error(f"⚠️ Ошибка LinkFixer: {e}")

    raise ApplicationHandlerStop


async def handle_linkfix_callback(update, context):
    """Кнопка «Другой прокси»: переключает фронтенд и редактирует сообщение."""
    query = update.callback_query
    if not query or not (query.data or "").startswith("lfx:"):
        return False
    token = query.data.split(":", 1)[1]
    now = time.time()
    entry = _linkfix_store.get(token)
    if not entry or now - entry["created_at"] > _LINKFIX_TTL:
        _linkfix_store.pop(token, None)
        try:
            await query.answer("Кнопка устарела, отправьте ссылку заново.", show_alert=True)
        except Exception:
            pass
        return True

    if query.from_user.id != entry["author_id"] and query.from_user.id not in authorized_users:
        try:
            await query.answer("Переключить может автор ссылки или админ.", show_alert=True)
        except Exception:
            pass
        return True

    entry["index"] = (entry["index"] + 1) % len(entry["messages"])
    idx = entry["index"]
    try:
        await query.edit_message_text(
            entry["messages"][idx],
            parse_mode="HTML",
            link_preview_options=LinkPreviewOptions(is_disabled=False, prefer_large_media=True),
            reply_markup=_linkfix_keyboard(token, True),
        )
        await query.answer(f"Прокси {idx + 1}/{len(entry['messages'])}")
    except Exception as e:
        logging.error(f"⚠️ Ошибка переключения прокси: {e}")
    return True
