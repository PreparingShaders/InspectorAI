"""Настройки озвучки ответов: вкл/выкл и выбор голоса Gemini TTS."""
from __future__ import annotations

import math

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest
from telegram.ext import ContextTypes

import access
import config
from handlers.state import (
    authorized_users,
    can_use_tts,
    get_tts_voice,
    get_voice_replies,
    set_tts_voice,
    set_voice_replies,
)

_VOICE_PAGE_SIZE = 10


def _tts_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    enabled = get_voice_replies(user_id)
    voice = get_tts_voice(user_id)
    voices = config.get_tts_voices()
    desc = voices.get(voice, "")
    cost = int(config.CREDIT_COSTS.get("tts", 2))
    status = "включена" if enabled else "выключена"
    text = (
        "🔊 <b>Озвучка ответов</b>\n\n"
        f"Статус: <b>{status}</b>\n"
        f"Голос: <b>{voice}</b> — {desc}\n"
        f"Стоимость: {cost} кредита за озвученный ответ.\n\n"
        "Если озвучка включена, к каждому ответу бота добавляется голосовое сообщение. "
        "Если выключена — приходит только текст. Настройка личная и сохраняется после "
        "перезапуска бота."
    )
    toggle_label = "🔇 Выключить озвучку" if enabled else "🔊 Включить озвучку"
    kb = InlineKeyboardMarkup([
        [InlineKeyboardButton(toggle_label, callback_data="tts:toggle")],
        [InlineKeyboardButton("🎙 Выбрать голос", callback_data="tts:voices:0")],
        [InlineKeyboardButton("⬅️ В меню", callback_data="menu:home")],
    ])
    return text, kb


def _voices_view(user_id: int, page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    voices_map = config.get_tts_voices()
    voices = list(voices_map.items())
    current = get_tts_voice(user_id)
    page_size = _VOICE_PAGE_SIZE
    pages = max(1, math.ceil(len(voices) / page_size))
    page = max(0, min(int(page), pages - 1))
    chunk = voices[page * page_size:(page + 1) * page_size]

    rows: list[list[InlineKeyboardButton]] = []
    for i in range(0, len(chunk), 2):
        row = []
        for name, desc in chunk[i:i + 2]:
            mark = "✅ " if name == current else ""
            row.append(InlineKeyboardButton(
                f"{mark}{name}", callback_data=f"tts:set:{name}",
            ))
        rows.append(row)

    if pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton("◀️", callback_data=f"tts:voices:{page - 1}"))
        nav.append(InlineKeyboardButton(f"{page + 1}/{pages}", callback_data="dummy"))
        if page < pages - 1:
            nav.append(InlineKeyboardButton("▶️", callback_data=f"tts:voices:{page + 1}"))
        rows.append(nav)
    rows.append([InlineKeyboardButton("⬅️ Назад", callback_data="menu:tts")])

    desc = voices_map.get(current, "")
    text = (
        "🎙 <b>Голос озвучки</b>\n\n"
        f"Текущий: <b>{current}</b> — {desc}\n"
        f"Всего голосов: {len(voices)}. Выбери голос — он сохранится для тебя."
    )
    return text, InlineKeyboardMarkup(rows)


async def _edit_or_send(update: Update, text: str, kb: InlineKeyboardMarkup) -> None:
    if update.callback_query:
        try:
            await update.callback_query.edit_message_text(
                text, reply_markup=kb, parse_mode="HTML",
            )
        except BadRequest as e:
            if "not modified" not in str(e).lower():
                raise
    else:
        await update.effective_message.reply_text(
            text, reply_markup=kb, parse_mode="HTML",
        )


async def show_tts_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Показывает настройки озвучки (команда /tts или кнопка меню)."""
    user = getattr(update, "effective_user", None)
    if not user:
        return
    if user.id not in authorized_users:
        await update.effective_message.reply_text(access.auth_denied_text(user.id))
        return
    if not can_use_tts(user.id):
        if not config.TTS_ENABLED:
            await update.effective_message.reply_text(
                "🔇 Озвучка ответов сейчас отключена."
            )
        else:
            await update.effective_message.reply_text(
                "🔇 Озвучка ответов — экспериментальная функция только для администраторов."
            )
        return
    text, kb = _tts_view(user.id)
    await _edit_or_send(update, text, kb)


async def handle_tts_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Обрабатывает callback_data = tts:... (вкл/выкл, список голосов, выбор)."""
    query = getattr(update, "callback_query", None)
    if not query:
        return False
    data = query.data or ""
    if not data.startswith("tts:"):
        return False
    user_id = query.from_user.id
    if user_id not in authorized_users:
        await query.answer(access.auth_denied_text(user_id), show_alert=True)
        return True
    if not can_use_tts(user_id):
        msg = (
            "🔇 Озвучка ответов сейчас отключена."
            if not config.TTS_ENABLED
            else "🔇 Озвучка ответов доступна только администраторам."
        )
        await query.answer(msg, show_alert=True)
        return True

    action = data.split(":", 2)[1] if ":" in data else ""
    if action == "toggle":
        enabled = not get_voice_replies(user_id)
        set_voice_replies(user_id, enabled)
        await query.answer("🔊 Озвучка включена" if enabled else "🔇 Озвучка выключена")
        text, kb = _tts_view(user_id)
        await _edit_or_send(update, text, kb)
        return True

    if action == "voices":
        parts = data.split(":")
        try:
            page = int(parts[2]) if len(parts) > 2 else 0
        except ValueError:
            page = 0
        await query.answer()
        text, kb = _voices_view(user_id, page)
        await _edit_or_send(update, text, kb)
        return True

    if action == "set":
        parts = data.split(":", 2)
        name = parts[2] if len(parts) > 2 else ""
        voices_map = config.get_tts_voices()
        if name not in voices_map:
            await query.answer("Неизвестный голос.", show_alert=True)
            return True
        set_tts_voice(user_id, name)
        await query.answer(f"Голос: {name} — {voices_map[name]}")
        names = list(voices_map)
        page = names.index(name) // _VOICE_PAGE_SIZE
        text, kb = _voices_view(user_id, page)
        await _edit_or_send(update, text, kb)
        return True

    await query.answer()
    return True
