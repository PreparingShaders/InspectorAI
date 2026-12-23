import html
import json
import logging
import re
from urllib.parse import quote
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.ext import ContextTypes, ConversationHandler

from handlers.state import authorized_users
import access
import config
from utils import to_html, get_model_short_name


def get_main_keyboard(is_admin: bool = False, is_pro: bool = False) -> ReplyKeyboardMarkup:
    """Одна кнопка внизу: всё остальное — в инлайн-меню внутри чата."""
    return ReplyKeyboardMarkup(
        [[KeyboardButton("📋 Меню")]],
        resize_keyboard=True,
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if user_id in authorized_users:
        args = getattr(context, "args", None) or []
        payload = str(args[0]).strip() if args else ""
        chat_type = getattr(getattr(update, "effective_chat", None), "type", "private")
        if chat_type == "private" and payload.startswith("link_"):
            code = payload[5:]
            if re.fullmatch(r"[A-Za-z0-9_-]{4,64}", code):
                url = f"{config.MYLOFI_WEBAPP_URL}/?link_code={quote(code, safe='')}"
                await update.effective_message.reply_text(
                    "🔗 Нажмите кнопку ниже, чтобы привязать Telegram к аккаунту MyLofi.",
                    reply_markup=InlineKeyboardMarkup([[
                        InlineKeyboardButton(
                            "🔗 Привязать Telegram",
                            web_app=WebAppInfo(url=url),
                        )
                    ]]),
                )
                return
        await update.effective_message.reply_text(
            "📋 <b>Меню под рукой</b> — кнопка внизу экрана. Нажми её в любой момент, "
            "чтобы открыть меню заново.",
            reply_markup=get_main_keyboard(
                is_admin=access.is_admin(user_id),
                is_pro=access.is_pro(user_id),
            ),
            parse_mode="HTML",
        )
        from handlers.menu_handlers import show_main_menu
        await show_main_menu(update, context)
    else:
        await update.effective_message.reply_text(access.auth_denied_text(user_id))


async def cancel_conversation(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = getattr(update, "effective_user", None)
    is_admin = bool(user and access.is_admin(user.id))
    is_pro = bool(user and access.is_pro(user.id))
    await update.effective_message.reply_text(
        'Действие отменено.',
        reply_markup=get_main_keyboard(is_admin=is_admin, is_pro=is_pro)
    )
    # context.user_data.clear() # Удаляем очистку, чтобы сохранить user_selected_model и другие данные
    return ConversationHandler.END


def parse_llm_json(response_text: str) -> dict | None:
    if not response_text:
        return None
    match = re.search(r'(.*?)```json\n(.*?)\n```', response_text, re.DOTALL)
    if match:
        comment_text, json_text = match.group(1).strip(), match.group(2)
        try:
            data = json.loads(json_text)
            if comment_text:
                data['comment'] = to_html(comment_text)
            return data
        except json.JSONDecodeError:
            logging.warning("Found JSON block but failed to parse.")
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        logging.error(f"Failed to parse as JSON: {response_text}")
        return None


def format_meal_data_for_display(meal_data: dict, model_name: str | None) -> str:
    if not meal_data:
        return "Не удалось распознать данные о еде."
    
    comment = meal_data.get('comment', '')
    text = ""
    if model_name:
        short_model_name = get_model_short_name(model_name, "gemini" if "gemini" in model_name else "openrouter")
        text += f"🤖 <b>Модель:</b> <code>{html.escape(short_model_name)}</code>\n\n"
    if comment:
        text += f"{comment}\n\n"
    text += (
        f"<b>📊 Оценка КБЖУ:</b>\n"
        f"🔥 Калории: <code>{meal_data.get('calories', 0)}</code>\n"
        f"🥩 Белки: <code>{meal_data.get('proteins', 0)} г</code>\n"
        f"🥑 Жиры: <code>{meal_data.get('fats', 0)} г</code>\n"
        f"🍞 Углеводы: <code>{meal_data.get('carbs', 0)} г</code>"
    )
    return text