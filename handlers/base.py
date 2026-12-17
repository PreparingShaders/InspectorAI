import html
import json
import logging
import re
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import ContextTypes, ConversationHandler

from handlers.state import authorized_users
import access
from config import AUTH_QUESTION
from utils import to_html, get_model_short_name


def get_main_keyboard(is_admin: bool = False, is_pro: bool = False) -> ReplyKeyboardMarkup:
    keyboard = [
        [KeyboardButton("🥗 Нутрициолог"), KeyboardButton("🏋️ Тренировки")],
        [KeyboardButton("📊 Полный анализ"), KeyboardButton("🤖 Сменить модель")]
    ]
    if is_admin:
        keyboard.append([KeyboardButton("🛠 Админ-панель")])
        keyboard.append([KeyboardButton("👤 Мой статус")])
    elif is_pro:
        keyboard.append([KeyboardButton("👤 Мой статус")])
    else:
        keyboard.append([
            KeyboardButton("👤 Мой статус"),
            KeyboardButton("⭐ Запросить PRO"),
        ])
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if user_id in authorized_users:
        await update.effective_message.reply_text(
            "Клавиатура на месте! Чем займемся?",
            reply_markup=get_main_keyboard(
                is_admin=access.is_admin(user_id),
                is_pro=access.is_pro(user_id),
            )
        )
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