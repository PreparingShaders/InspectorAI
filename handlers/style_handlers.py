"""Переключение стиля общения (характера) бота в личном чате."""
from __future__ import annotations

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest
from telegram.ext import ContextTypes

import access
import config
from settings_store import save_setting
from handlers.state import authorized_users, user_character


def _current_style(user_id: int) -> str:
    return config.normalize_character(user_character.get(int(user_id)))


def _style_keyboard(current: str) -> InlineKeyboardMarkup:
    rows = []
    for key, meta in config.PROMPT_CHARACTERS.items():
        mark = "✅ " if key == current else ""
        rows.append([
            InlineKeyboardButton(
                f"{mark}{meta['emoji']} {meta['title']}",
                callback_data=f"sty:{key}",
            )
        ])
    rows.append([InlineKeyboardButton("⬅️ В меню", callback_data="menu:home")])
    return InlineKeyboardMarkup(rows)


def _style_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    current = _current_style(user_id)
    meta = config.PROMPT_CHARACTERS[current]
    text = (
        "🎭 <b>Стиль общения</b>\n\n"
        f"Текущий: {meta['emoji']} <b>{meta['title']}</b>\n"
        f"<i>{meta['description']}</i>\n\n"
        "Выбери стиль — он сохранится для тебя:"
    )
    return text, _style_keyboard(current)


async def show_style_selection(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not user:
        return
    if user.id not in authorized_users:
        await update.effective_message.reply_text(access.auth_denied_text(user.id))
        return
    text, kb = _style_view(user.id)
    if update.callback_query:
        await update.callback_query.edit_message_text(text, reply_markup=kb, parse_mode="HTML")
    else:
        await update.effective_message.reply_text(text, reply_markup=kb, parse_mode="HTML")


async def handle_style_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Обрабатывает выбор стиля (callback_data = sty:<key>)."""
    query = update.callback_query
    data = query.data or ""
    if not data.startswith("sty:"):
        return False
    key = data.split(":", 1)[1]
    user_id = query.from_user.id
    if user_id not in authorized_users:
        await query.answer(access.auth_denied_text(user_id), show_alert=True)
        return True
    if key not in config.PROMPT_CHARACTERS:
        await query.answer("Неизвестный стиль.", show_alert=True)
        return True
    user_character[user_id] = key
    save_setting(user_id, "character", key)
    title = config.PROMPT_CHARACTERS[key]["title"]
    await query.answer(f"Стиль: {title}")
    text, kb = _style_view(user_id)
    try:
        await query.edit_message_text(text, reply_markup=kb, parse_mode="HTML")
    except BadRequest as e:
        if "not modified" not in str(e).lower():
            raise
    return True
