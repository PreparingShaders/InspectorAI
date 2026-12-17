"""Заявка пользователя на подписку PRO."""
from __future__ import annotations

import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

import access

logger = logging.getLogger(__name__)


async def pro_request_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /pro: отправляет заявку на PRO всем активным администраторам."""
    user = update.effective_user
    message = update.effective_message
    chat = update.effective_chat
    if not user or not message:
        return
    if chat is not None and getattr(chat, "type", None) != "private":
        await message.reply_text("Команду /pro можно использовать в личном чате с ботом.")
        return

    uid = user.id
    if access.is_admin(uid):
        await message.reply_text("👑 У вас уже безлимитный доступ администратора.")
        return
    if access.is_pro(uid):
        await message.reply_text(
            "⭐ У вас уже есть подписка PRO — безлимитный доступ ко всем функциям."
        )
        return
    if not access.is_authorized(uid):
        await message.reply_text(access.auth_denied_text(uid))
        return
    if not access.create_pro_request(uid):
        await message.reply_text(
            "Заявка на PRO уже отправлена администраторам. Ожидайте ответа."
        )
        return

    username = getattr(user, "username", None)
    first_name = getattr(user, "first_name", None)
    name = f"@{username}" if username else (first_name or "—")
    text = (
        "📨 <b>Заявка на PRO</b>\n\n"
        f"Пользователь: {html.escape(name)}\n"
        f"ID: <code>{uid}</code>\n\n"
        "Выдать безлимитный доступ PRO?"
    )
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Выдать PRO", callback_data=f"adm:role:{uid}:pro"),
        InlineKeyboardButton("❌ Отклонить", callback_data=f"adm:proreject:{uid}"),
    ]])

    sent = 0
    for admin in access.list_users():
        if admin.role != "admin" or admin.status != "active":
            continue
        try:
            await context.bot.send_message(
                chat_id=admin.user_id,
                text=text,
                reply_markup=keyboard,
                parse_mode="HTML",
            )
            sent += 1
        except Exception as e:
            logger.warning(
                "Не удалось отправить заявку PRO админу %s: %s", admin.user_id, e
            )

    if sent:
        await message.reply_text(
            "✅ Заявка на PRO отправлена администраторам. Ожидайте ответа."
        )
    else:
        access.delete_pro_request(uid)
        await message.reply_text(
            "⚠️ Не удалось отправить заявку: активные администраторы не найдены. "
            "Попробуйте позже."
        )
