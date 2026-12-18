"""Фактчек изображений: буферизация фото, выбор нужного, запуск проверки."""
from __future__ import annotations

import asyncio
import html
import logging
import re
import secrets
import time

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

import config

logger = logging.getLogger(__name__)

_BATCH_TTL = 600.0
_FOOD_GROUP_TTL = 180.0

# (chat_id, user_id) -> {"items": [...], "task": Task}
_pending_buffers: dict[tuple[int, int], dict] = {}
# token -> {"chat_id", "user_id", "items", "hint", "created_at"}
_pending_batches: dict[str, dict] = {}
# (chat_id, user_id, media_group_id) -> expires_at: альбомы с триггером еды
_food_groups: dict[tuple[int, int, str], float] = {}
_tasks: set[asyncio.Task] = set()

_CAPTION_PREFIX_RE = re.compile(
    r"^(?:(?:"
    + "|".join(map(re.escape, config.TRIGGERS + config.CHECK_WORDS))
    + r")\b[\s,:;\-]*)+",
    re.IGNORECASE,
)


def clear_pending() -> None:
    """Сбрасывает буферы и отложенные задачи (используется в тестах)."""
    for entry in list(_pending_buffers.values()):
        task = entry.get("task")
        if task and not task.done():
            task.cancel()
    _pending_buffers.clear()
    _pending_batches.clear()
    _food_groups.clear()


def _prune(now: float | None = None) -> None:
    now = now or time.time()
    for token, batch in list(_pending_batches.items()):
        if now - batch["created_at"] > _BATCH_TTL:
            _pending_batches.pop(token, None)
    for key, expires in list(_food_groups.items()):
        if now > expires:
            _food_groups.pop(key, None)


def _clean_caption(caption: str) -> str:
    text = re.sub(r"\s+", " ", (caption or "").strip())
    text = _CAPTION_PREFIX_RE.sub("", text).strip(" .,:;-—")
    return text


def _caption_snippet(caption: str, limit: int = 22) -> str:
    clean = _clean_caption(caption)
    if not clean:
        return ""
    return clean if len(clean) <= limit else clean[:limit - 1].rstrip() + "…"


def _ids(update: Update) -> tuple[int | None, int | None]:
    chat = getattr(update, "effective_chat", None)
    user = getattr(update, "effective_user", None)
    chat_id = getattr(chat, "id", None)
    user_id = getattr(user, "id", None)
    return (
        chat_id if isinstance(chat_id, int) else None,
        user_id if isinstance(user_id, int) else None,
    )


def _media_group_id(update: Update) -> str | None:
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    group_id = getattr(message, "media_group_id", None)
    return str(group_id) if group_id else None


def mark_food_photo(update: Update) -> None:
    """Запоминает альбом с триггером еды, чтобы не запускать по нему фактчек."""
    chat_id, user_id = _ids(update)
    group_id = _media_group_id(update)
    if chat_id is None or user_id is None or not group_id:
        return
    _prune()
    _food_groups[(chat_id, user_id, group_id)] = time.time() + _FOOD_GROUP_TTL
    entry = _pending_buffers.get((chat_id, user_id))
    if not entry:
        return
    remaining = [it for it in entry["items"] if it.get("media_group_id") != group_id]
    if remaining:
        entry["items"] = remaining
        return
    task = entry.get("task")
    if task and not task.done():
        task.cancel()
    _pending_buffers.pop((chat_id, user_id), None)


def is_food_photo_group(update: Update) -> bool:
    chat_id, user_id = _ids(update)
    group_id = _media_group_id(update)
    if chat_id is None or user_id is None or not group_id:
        return False
    _prune()
    return (chat_id, user_id, group_id) in _food_groups


def has_pending_photo(update: Update) -> bool:
    """Есть ли у пользователя открытый буфер фото (альбом/несколько фото подряд)."""
    chat_id, user_id = _ids(update)
    if chat_id is None or user_id is None:
        return False
    entry = _pending_buffers.get((chat_id, user_id))
    return bool(entry and entry.get("items"))


async def handle_photo_factcheck(update: Update, context: ContextTypes.DEFAULT_TYPE,
                                 photo, caption: str = "") -> None:
    """Ставит фото в буфер: одиночное проверит сразу, несколько — предложит выбор."""
    chat_id, user_id = _ids(update)
    if chat_id is None or user_id is None:
        return
    if is_food_photo_group(update):
        return
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    item = {
        "update": update,
        "context": context,
        "photo": photo,
        "caption": caption or "",
        "hint": _clean_caption(caption or ""),
        "message": message,
        "message_id": getattr(message, "message_id", None),
        "thread_id": getattr(message, "message_thread_id", None),
        "media_group_id": _media_group_id(update),
    }
    key = (chat_id, user_id)
    entry = _pending_buffers.get(key)
    if entry is None:
        entry = {"items": [], "task": None}
        _pending_buffers[key] = entry
    entry["items"].append(item)

    old_task = entry.get("task")
    if old_task and not old_task.done():
        old_task.cancel()
    delay = max(0.0, float(getattr(config, "PHOTO_FACTCHECK_BATCH_DELAY", 1.5)))
    task = asyncio.create_task(_delayed_flush(key, delay))
    entry["task"] = task
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def _delayed_flush(key: tuple[int, int], delay: float) -> None:
    try:
        if delay > 0:
            await asyncio.sleep(delay)
    except asyncio.CancelledError:
        return
    try:
        await flush_pending_photos(key)
    except Exception as e:
        logger.exception("Ошибка обработки фото для фактчека: %s", e)


async def flush_pending_photos(key: tuple[int, int]) -> None:
    """Завершает сбор фото: одно запускает сразу, несколько — спрашивают какое."""
    entry = _pending_buffers.pop(key, None)
    if not entry or not entry["items"]:
        return
    items = entry["items"]
    if len(items) == 1:
        await _run_photo_factcheck(items[0])
        return

    _prune()
    token = secrets.token_urlsafe(8)
    hint = next((it["hint"] for it in items if it.get("hint")), "")
    _pending_batches[token] = {
        "chat_id": key[0],
        "user_id": key[1],
        "items": items,
        "hint": hint,
        "created_at": time.time(),
    }

    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for idx, item in enumerate(items):
        label = f"Фото {idx + 1}"
        snippet = _caption_snippet(item.get("caption") or "")
        if snippet:
            label += f": {snippet}"
        if len(label) > 40:
            label = label[:39] + "…"
        row.append(InlineKeyboardButton(label, callback_data=f"ifc:{token}:{idx}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton("❌ Отмена", callback_data=f"ifc:{token}:cancel")])

    text = (
        f"📸 <b>Получено фото: {len(items)}</b>\n\n"
        "Какое проверить? Нажми на нужное фото — запущу фактчек только по нему."
    )
    first = items[0]
    message = first.get("message")
    markup = InlineKeyboardMarkup(rows)
    try:
        if message is not None and hasattr(message, "reply_text"):
            await message.reply_text(
                text, reply_markup=markup, parse_mode="HTML",
                message_thread_id=first.get("thread_id"),
            )
        else:
            context = first.get("context")
            if context is not None:
                await context.bot.send_message(
                    chat_id=key[0], text=text, reply_markup=markup,
                    parse_mode="HTML", message_thread_id=first.get("thread_id"),
                )
    except Exception as e:
        logger.error("Не удалось предложить выбор фото: %s", e)


async def _run_photo_factcheck(item: dict, *, hint_override: str | None = None) -> None:
    update = item.get("update")
    context = item.get("context")
    photo = item.get("photo")
    file_id = getattr(photo, "file_id", None)
    if update is None or context is None or not file_id:
        return
    try:
        tg_file = await context.bot.get_file(file_id)
        image_data = bytes(await tg_file.download_as_bytearray())
    except Exception as e:
        logger.error("Не удалось скачать фото для фактчека: %s", e)
        await _reply_error(context, item, "😔 Не удалось скачать фото. Попробуйте ещё раз.")
        return
    if not image_data:
        await _reply_error(context, item, "😔 Пустое фото. Попробуйте ещё раз.")
        return

    hint = hint_override if hint_override is not None else (item.get("hint") or "")
    user_id = _ids(update)[1]
    selected_model = None
    if isinstance(user_id, int):
        try:
            from handlers.state import get_selected_model
            selected_model = get_selected_model(user_id)
        except Exception:
            selected_model = None

    from llm_service import process_llm
    try:
        await process_llm(
            update, context, hint or "",
            selected_model=selected_model,
            mode="inspector",
            image_data=image_data,
            thread_id=item.get("thread_id"),
            skip_cooldown=True,
        )
    except Exception as e:
        logger.exception("Ошибка фактчека по фото: %s", e)
        await _reply_error(context, item, "😔 Не удалось проверить фото. Попробуйте ещё раз.")


async def _reply_error(context, item: dict, text: str) -> None:
    message = item.get("message")
    try:
        if message is not None and hasattr(message, "reply_text"):
            await message.reply_text(text, message_thread_id=item.get("thread_id"))
        else:
            await context.bot.send_message(
                chat_id=_ids(item["update"])[0], text=text,
                message_thread_id=item.get("thread_id"),
            )
    except Exception as e:
        logger.debug("Не удалось сообщить об ошибке по фото: %s", e)


async def handle_image_factcheck_callback(update: Update,
                                          context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Нажатие «Фото N» или «Отмена» после получения нескольких изображений."""
    query = getattr(update, "callback_query", None)
    if not query:
        return False
    data = query.data or ""
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "ifc":
        return False
    token, choice = parts[1], parts[2]

    async def _safe_answer(text: str | None = None, *, alert: bool = False):
        try:
            await query.answer(text, show_alert=alert)
        except Exception:
            return None

    _prune()
    batch = _pending_batches.get(token)
    if not batch:
        await _safe_answer("Кнопка устарела, отправьте фото заново.", alert=True)
        return True
    clicker = getattr(getattr(query, "from_user", None), "id", None)
    if clicker != batch["user_id"]:
        await _safe_answer("Эта кнопка для другого пользователя.", alert=True)
        return True

    if choice == "cancel":
        _pending_batches.pop(token, None)
        await _safe_answer("Отменено")
        try:
            await query.edit_message_text("❌ Фактчек отменён.")
        except Exception:
            pass
        return True

    try:
        idx = int(choice)
    except ValueError:
        await _safe_answer("Некорректный выбор.", alert=True)
        return True
    if idx < 0 or idx >= len(batch["items"]):
        _pending_batches.pop(token, None)
        await _safe_answer("Это фото уже недоступно, отправьте заново.", alert=True)
        try:
            await query.edit_message_text("❌ Выбор фото устарел.")
        except Exception:
            pass
        return True

    _pending_batches.pop(token, None)
    item = batch["items"][idx]
    await _safe_answer(f"Проверяю фото {idx + 1}…")
    try:
        await query.edit_message_text(
            f"📸 Проверяю выбранное фото {html.escape(str(idx + 1))}…"
        )
    except Exception:
        pass
    hint = item.get("hint") or batch.get("hint") or ""
    await _run_photo_factcheck(item, hint_override=hint)
    return True
