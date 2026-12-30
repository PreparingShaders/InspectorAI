"""Главное меню бота в чате: одна кнопка внизу + навигация инлайн-кнопками."""
from __future__ import annotations

import html

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update, WebAppInfo
from telegram.error import BadRequest
from telegram.ext import ContextTypes

import access
import config
from handlers.state import (
    authorized_users,
    can_use_tts,
    get_tts_voice,
    get_user_character,
    get_voice_replies,
)

MENU_BUTTON_TEXT = "📋 Меню"


def back_to_menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("⬅️ В меню", callback_data="menu:home"),
    ]])


def _chat_is_private(update) -> bool:
    chat = getattr(update, "effective_chat", None)
    if chat is None:
        query = getattr(update, "callback_query", None)
        message = getattr(query, "message", None) if query else None
        chat = getattr(message, "chat", None) if message else None
    return getattr(chat, "type", "private") == "private"


def main_menu_view(user_id: int, include_web_app: bool = True) -> tuple[str, InlineKeyboardMarkup]:
    rows = [
        [
            InlineKeyboardButton("🥗 Нутрициолог", callback_data="menu:nutrition"),
            InlineKeyboardButton("🏋️ Тренировки", callback_data="menu:workouts"),
        ],
        [
            InlineKeyboardButton("📊 Полный анализ", callback_data="menu:analysis"),
            InlineKeyboardButton("🤖 Сменить модель", callback_data="menu:model"),
        ],
        [
            InlineKeyboardButton("🎭 Стиль общения", callback_data="menu:style"),
            InlineKeyboardButton("👤 Мой статус", callback_data="menu:status"),
        ],
        [InlineKeyboardButton("🐞 Сообщить о проблеме", callback_data="menu:bug")],
    ]
    # Озвучка временно отключена глобально (TTS_ENABLED=0): не показываем пункт
    # меню и не запускаем фоновые задачи даже администраторам.
    show_tts = bool(config.TTS_ENABLED) and can_use_tts(user_id)
    if show_tts:
        rows.insert(3, [
            InlineKeyboardButton(
                "🔊 Озвучка ответов: "
                + ("вкл" if get_voice_replies(user_id) else "выкл"),
                callback_data="menu:tts",
            ),
        ])
    if include_web_app:
        rows.append([
            InlineKeyboardButton(
                "🌐 Открыть MyLofi",
                web_app=WebAppInfo(url=config.MYLOFI_WEBAPP_URL),
            ),
        ])
    if access.is_admin(user_id):
        rows.append([InlineKeyboardButton("🛠 Админ-панель", callback_data="menu:admin")])
    elif not access.is_pro(user_id):
        rows.append([InlineKeyboardButton("⭐ Запросить PRO", callback_data="menu:pro")])

    account = access.get_user(user_id)
    name = ""
    if account:
        name = account.first_name or (f"@{account.username}" if account.username else "")
    style_key = get_user_character(user_id)
    style_meta = config.PROMPT_CHARACTERS[style_key]
    greeting = f"Привет, {html.escape(name)}! " if name else ""
    text = (
        "<b>📋 Главное меню</b>\n\n"
        f"{greeting}Выбери раздел:\n"
        f"🎭 Стиль общения: {style_meta['emoji']} {style_meta['title']}"
    )
    if show_tts:
        voice_line = (
            f"🔊 Озвучка ответов: включена (голос {html.escape(get_tts_voice(user_id))})"
            if get_voice_replies(user_id)
            else "🔊 Озвучка ответов: выключена"
        )
        text += f"\n{voice_line}"
    return text, InlineKeyboardMarkup(rows)


async def _edit_or_send(update: Update, text: str, kb: InlineKeyboardMarkup) -> None:
    if update.callback_query:
        try:
            await update.callback_query.edit_message_text(
                text, reply_markup=kb, parse_mode="HTML"
            )
        except BadRequest as e:
            if "not modified" not in str(e).lower():
                raise
    else:
        await update.effective_message.reply_text(
            text, reply_markup=kb, parse_mode="HTML"
        )


async def show_main_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Показывает главное меню (по кнопке «📋 Меню» или /menu)."""
    user = update.effective_user
    if not user:
        return
    if user.id not in authorized_users:
        await update.effective_message.reply_text(access.auth_denied_text(user.id))
        return
    text, kb = main_menu_view(user.id, include_web_app=_chat_is_private(update))
    await _edit_or_send(update, text, kb)


async def handle_menu_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Навигация по инлайн-меню (callback_data = menu:<раздел>)."""
    query = update.callback_query
    data = query.data or ""
    if not data.startswith("menu:"):
        return False
    action = data.split(":", 1)[1]
    try:
        await query.answer()
    except BadRequest:
        pass

    if action == "home":
        text, kb = main_menu_view(query.from_user.id, include_web_app=_chat_is_private(update))
        await _edit_or_send(update, text, kb)
    elif action == "nutrition":
        from handlers.nutrition_handlers import show_nutrition_menu
        await show_nutrition_menu(update, context)
    elif action == "workouts":
        from handlers.workouts_handlers import show_workouts_menu
        await show_workouts_menu(update, context)
    elif action == "model":
        from handlers.common_handlers import show_model_selection
        await show_model_selection(update, context)
    elif action == "style":
        from handlers.style_handlers import show_style_selection
        await show_style_selection(update, context)
    elif action == "tts":
        from handlers.tts_handlers import show_tts_settings
        await show_tts_settings(update, context)
    elif action == "status":
        from handlers.admin_handlers import _user_status_text
        text = _user_status_text(query.from_user.id) or access.auth_denied_text(query.from_user.id)
        await _edit_or_send(update, text, back_to_menu_keyboard())
    elif action == "pro":
        from handlers.pro_handlers import pro_request_command
        await pro_request_command(update, context)
    elif action == "bug":
        from handlers.bug_handlers import request_bug_report
        await request_bug_report(update, context)
    elif action == "admin":
        if not access.is_admin(query.from_user.id):
            await _edit_or_send(update, "⛔ Только для администраторов.", back_to_menu_keyboard())
            return True
        from handlers.admin_handlers import _panel_home_view
        text, kb = _panel_home_view()
        await _edit_or_send(update, text, kb)
    return True
