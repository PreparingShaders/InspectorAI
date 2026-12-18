"""Команда /bug и кнопка «Сообщить о проблеме»: пересылка обращений админам."""
from __future__ import annotations

import html
import logging
import time

from telegram import InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

import access
from handlers.state import get_selected_model, get_selected_provider, get_user_character

logger = logging.getLogger(__name__)

_PENDING_TTL = 600.0
_pending_bug: dict[tuple[int, int], float] = {}


def _prune_pending(now: float | None = None) -> None:
    now = now or time.time()
    for key in [k for k, ts in _pending_bug.items() if now - ts > _PENDING_TTL]:
        _pending_bug.pop(key, None)


def set_pending_bug(chat_id: int, user_id: int) -> None:
    _prune_pending()
    _pending_bug[(int(chat_id), int(user_id))] = time.time()


def pop_pending_bug(chat_id: int, user_id: int) -> bool:
    """True, если пользователь сейчас описывает проблему после /bug."""
    _prune_pending()
    entry = _pending_bug.pop((int(chat_id), int(user_id)), None)
    if entry is None:
        return False
    return time.time() - entry <= _PENDING_TTL


def _back_keyboard() -> InlineKeyboardMarkup | None:
    try:
        from handlers.menu_handlers import back_to_menu_keyboard
        return back_to_menu_keyboard()
    except Exception:
        return None


def _report_context(update: Update, description: str) -> str:
    user = getattr(update, "effective_user", None)
    chat = getattr(update, "effective_chat", None)
    message = getattr(update, "effective_message", None)

    uid = getattr(user, "id", None)
    username = getattr(user, "username", None)
    first_name = getattr(user, "first_name", None)
    name_parts = []
    if first_name:
        name_parts.append(html.escape(str(first_name)))
    if username:
        name_parts.append(f"@{html.escape(str(username))}")
    name = " ".join(name_parts) or "—"

    chat_type = getattr(chat, "type", None) or "—"
    chat_id = getattr(chat, "id", None)
    chat_title = getattr(chat, "title", None)

    lines = [
        "🐞 <b>Сообщение о проблеме</b>",
        "",
        f"👤 Пользователь: {name} (ID: <code>{html.escape(str(uid))}</code>)",
        f"💬 Чат: <code>{html.escape(str(chat_id))}</code> ({html.escape(str(chat_type))})",
    ]
    if chat_title:
        lines.append(f"🏷 Название чата: {html.escape(str(chat_title))}")
    if isinstance(uid, int):
        model = get_selected_model(uid) or "авто"
        provider = get_selected_provider(uid)
        model_line = f"🤖 Модель: <code>{html.escape(str(model))}</code>"
        if provider:
            model_line += f" ({html.escape(str(provider))})"
        lines.append(model_line)
        lines.append(f"🎭 Стиль: {html.escape(get_user_character(uid))}")
    lines.extend(["", "📝 <b>Описание:</b>", html.escape(description[:3000])])

    reply = getattr(message, "reply_to_message", None)
    reply_text = getattr(reply, "text", None) or getattr(reply, "caption", None) if reply else None
    if reply_text:
        lines.extend(["", "↩️ <b>Сообщение, на которое ответили:</b>", html.escape(reply_text[:800])])
    return "\n".join(lines)


async def submit_bug_report(update: Update, context: ContextTypes.DEFAULT_TYPE, description: str) -> bool:
    """Отправляет обращение всем активным администраторам."""
    user = getattr(update, "effective_user", None)
    message = getattr(update, "effective_message", None)
    if user is None or message is None or not description.strip():
        return False

    report = _report_context(update, description.strip())
    sent = 0
    for admin in access.list_users():
        if admin.role != "admin" or admin.status != "active":
            continue
        try:
            await context.bot.send_message(
                chat_id=admin.user_id,
                text=report,
                parse_mode="HTML",
            )
            sent += 1
        except Exception as e:
            logger.warning("Не удалось отправить обращение админу %s: %s", admin.user_id, e)

    if sent:
        await message.reply_text(
            "✅ Спасибо! Сообщение о проблеме отправлено администраторам."
        )
    else:
        await message.reply_text(
            "⚠️ Не удалось отправить обращение: активные администраторы не найдены. "
            "Попробуйте позже."
        )
    return True


async def request_bug_report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Показывает подсказку и ждёт следующее сообщение с описанием проблемы."""
    user = getattr(update, "effective_user", None)
    message = getattr(update, "effective_message", None)
    chat = getattr(update, "effective_chat", None)
    query = getattr(update, "callback_query", None)
    if user is None:
        return

    if not access.is_authorized(user.id):
        if message is not None:
            await message.reply_text(access.auth_denied_text(user.id))
        return

    args = getattr(context, "args", None) or []
    description = " ".join(str(a) for a in args).strip()
    if description and not query:
        await submit_bug_report(update, context, description)
        return

    chat_id = getattr(chat, "id", None)
    if isinstance(chat_id, int):
        set_pending_bug(chat_id, user.id)

    prompt = (
        "🐞 <b>Сообщить о проблеме</b>\n\n"
        "Опишите проблему одним следующим сообщением: что вы делали, что ожидали "
        "и что получилось. Я перешлю обращение администраторам.\n\n"
        "<i>Просто отправьте следующее сообщение с описанием. В группе, если бот не видит "
        "обычные сообщения, ответьте на это сообщение.</i>"
    )
    if query is not None:
        try:
            await query.edit_message_text(
                prompt, parse_mode="HTML", reply_markup=_back_keyboard(),
            )
        except Exception as e:
            logger.debug("Не удалось показать подсказку /bug в меню: %s", e)
    elif message is not None:
        try:
            await message.reply_text(prompt, parse_mode="HTML")
        except Exception as e:
            logger.debug("Не удалось показать подсказку /bug: %s", e)


async def bug_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик /bug и /bug <описание>."""
    await request_bug_report(update, context)


async def handle_bug_text(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> bool:
    """Если пользователь ждал ввод описания бага — отправляет обращение и возвращает True."""
    user = getattr(update, "effective_user", None)
    chat = getattr(update, "effective_chat", None)
    uid = getattr(user, "id", None)
    chat_id = getattr(chat, "id", None)
    if not isinstance(uid, int) or not isinstance(chat_id, int):
        return False
    if not pop_pending_bug(chat_id, uid):
        return False
    description = (text or "").strip()
    if not description:
        set_pending_bug(chat_id, uid)
        return False
    return await submit_bug_report(update, context, description)
