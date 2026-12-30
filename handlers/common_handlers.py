import asyncio
import html
import logging
import math
import re
import time

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import ContextTypes

import config
from config import (
    CHECK_WORDS, NUTRITION_TRIGGERS,
    GEMINI_MODELS, NUTRITION_MODELS, TRIGGERS
)
import access
import llm_service
import usage_limits
from llm_service import process_llm, update_model_mappings
from transcription import get_transcription_service
from transcription_cache import get_cached_transcription, save_cached_transcription
from factcheck import handle_factcheck_callback, pop_pending_context
from concurrency import spawn_background
from handlers.bug_handlers import handle_bug_text
from utils import get_model_short_name, handle_linkfix_callback
from handlers.state import (
    authorized_users, user_selected_model, user_selected_nutrition_model,
    get_selected_model, set_selected_model, set_selected_nutrition_model,
)
from handlers.finance_handlers import handle_group_finance, handle_finance_callback
from handlers.style_handlers import handle_style_callback
from handlers.tts_handlers import handle_tts_callback
from handlers.menu_handlers import handle_menu_callback
from handlers.nutrition_handlers import handle_nutrition_photo, confirm_meal_callback, handle_nutrition_callback
from handlers.workouts_handlers import handle_workouts_callback # Новый импорт
from handlers import image_factcheck

logger = logging.getLogger(__name__)

_voice_semaphore = asyncio.Semaphore(max(1, config.MAX_CONCURRENT_TRANSCRIPTIONS))
_recent_voice_ids: dict[str, float] = {}
_voice_dedup_lock = asyncio.Lock()


async def hide_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message:
        await update.message.reply_text(
            "⌨️ Меню скрыто. Чтобы вернуть его, нажми /start",
            reply_markup=ReplyKeyboardRemove(selective=True),
            message_thread_id=update.message.message_thread_id
        )

async def show_model_selection(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if user_id not in authorized_users:
        await update.effective_message.reply_text(access.auth_denied_text(user_id))
        return

    await asyncio.to_thread(update_model_mappings)
    keyboard = []

    def create_buttons(models, prefix, start_idx, selected_model_dict):
        buttons = []
        for i, model in enumerate(models):
            name = get_model_short_name(model, "gemini" if "gemini" in model else "openrouter")
            current_selection = selected_model_dict.get(user_id)
            is_selected = current_selection == model
            button_prefix = "✅ " if is_selected else ""
            callback_data = f"sel:{prefix}:{i + start_idx}"
            buttons.append(InlineKeyboardButton(f"{button_prefix}{name}", callback_data=callback_data))
        return [buttons[i:i + 2] for i in range(0, len(buttons), 2)]

    keyboard.append([InlineKeyboardButton("💬 Модели для общения:", callback_data="dummy")])
    # Сначала провайдер по умолчанию — Google Gemini, затем бесплатные OpenRouter.
    keyboard.extend(create_buttons(GEMINI_MODELS, "g", 0, user_selected_model))
    keyboard.extend(create_buttons(llm_service.current_free_or_models, "o", 100, user_selected_model))
    
    keyboard.append([InlineKeyboardButton("──────────────", callback_data="dummy")])
    
    keyboard.append([InlineKeyboardButton("🥗 Модели для анализа еды:", callback_data="dummy")])
    keyboard.extend(create_buttons(NUTRITION_MODELS, "n", 200, user_selected_nutrition_model))

    keyboard.append([InlineKeyboardButton("🤖 Автовыбор для чата", callback_data="sel:auto_chat")])
    keyboard.append([InlineKeyboardButton("🥗 Автовыбор для еды", callback_data="sel:auto_nutrition")])
    keyboard.append([InlineKeyboardButton("⬅️ В меню", callback_data="menu:home")])

    reply_markup = InlineKeyboardMarkup(keyboard)
    text = "<b>Выбор модели ИИ</b>"
    if update.callback_query:
        await update.callback_query.edit_message_text(text, reply_markup=reply_markup, parse_mode="HTML")
    else:
        await update.effective_message.reply_text(text, reply_markup=reply_markup, parse_mode="HTML")


async def handle_private(update: Update, context: ContextTypes.DEFAULT_TYPE, voice_text: str = None):
    user_id = update.effective_user.id
    message = update.message
    if not message:
        return
    if user_id not in authorized_users:
        await message.reply_text(access.auth_denied_text(user_id))
        return

    raw_text = voice_text or message.text or message.caption or ""
    chat_id = update.effective_chat.id
    photo = message.photo[-1] if message.photo else None

    if raw_text and await handle_bug_text(update, context, raw_text):
        return

    # Фото из альбома, который уже ушёл нутрициологу, фактчеку не отдаём.
    if photo and image_factcheck.is_food_photo_group(update):
        return

    pending_query = pop_pending_context(chat_id, user_id) if raw_text else None
    if pending_query is not None and raw_text:
        # Полный фактчек может идти десятки секунд — запускаем в фоне, чтобы
        # не держать per-chat блокировку апдейтов и не «вешать» весь чат.
        spawn_background(
            process_llm(
                update, context,
                f"Исходное утверждение: {pending_query}\nУточнение/контекст: {raw_text}",
                selected_model=get_selected_model(user_id),
                mode="inspector",
                thread_id=message.message_thread_id,
                skip_cooldown=True,
            ),
            name="factcheck-context",
        )
        return

    # Приоритет фото №1: Нутрициолог — если в подписи есть триггер еды,
    # не спрашиваем, какое фото проверять, а сразу обрабатываем как еду.
    if photo and any(word in raw_text.lower() for word in NUTRITION_TRIGGERS):
        image_factcheck.mark_food_photo(update)
        await handle_nutrition_photo(update, context)
        return

    final_prompt = raw_text
    mode = "chat"

    # Приоритет №2: Режим "Инспектор"
    is_inspector_trigger = bool(message.forward_origin) or \
                           any(word in raw_text.lower() for word in CHECK_WORDS)

    # Фото: запускаем фактчек, если это триггер инспектора или продолжение
    # уже собираемого альбома/серии фото (тогда покажем выбор фото).
    if photo and (is_inspector_trigger or image_factcheck.has_pending_photo(update)):
        await image_factcheck.handle_photo_factcheck(update, context, photo, raw_text)
        return

    if is_inspector_trigger:
        mode = "inspector"
        if message.reply_to_message:
            reply_text = message.reply_to_message.text or message.reply_to_message.caption or ""
            final_prompt = f"Контекст: {reply_text}\nВопрос: {raw_text}"
        # Если это форвард или обычное сообщение с триггером, final_prompt уже raw_text
    else:
        # Приоритет №3: Режим "Чат" (если не Инспектор и не Нутрициолог)
        if message.reply_to_message:
            context_text = message.reply_to_message.text or message.reply_to_message.caption or ""
            final_prompt = f"КОНТЕКСТ ПРЕДЫДУЩЕГО СООБЩЕНИЯ:\n{context_text}\n\nТЕКУЩИЙ ЗАПРОС:\n{raw_text}"

    if final_prompt:
        coro = process_llm(
            update, context, final_prompt,
            selected_model=get_selected_model(user_id),
            mode=mode,
            skip_cooldown=bool(voice_text),
        )
        if mode == "inspector":
            spawn_background(coro, name="factcheck")
        else:
            await coro


async def handle_group(update: Update, context: ContextTypes.DEFAULT_TYPE, voice_text: str = None):
    message = update.message
    if not message: return
    user = update.effective_user
    # В группах бот открыт для всех, но заблокированные/удалённые/очищенные
    # пользователи игнорируются (обычные регистрируются автоматически).
    if user is None or user.id not in authorized_users:
        return
    
    raw_text = voice_text or message.text or message.caption or ""
    photo = message.photo[-1] if message.photo else None

    if raw_text and await handle_bug_text(update, context, raw_text):
        return

    # Фото из «еда»-альбома не должно попадать в фактчек.
    if photo and image_factcheck.is_food_photo_group(update):
        return

    trigger_pattern = rf"^({'|'.join(map(re.escape, TRIGGERS))})\b"

    pending_query = pop_pending_context(update.effective_chat.id, user.id) if raw_text else None
    if pending_query is not None and raw_text:
        clarification = raw_text
        if re.search(trigger_pattern, raw_text.lower()):
            clarification = re.sub(trigger_pattern, '', raw_text, flags=re.IGNORECASE).strip().lstrip(',. ') or raw_text
        spawn_background(
            process_llm(
                update, context,
                f"Исходное утверждение: {pending_query}\nУточнение/контекст: {clarification}",
                selected_model=get_selected_model(user.id),
                mode="inspector",
                thread_id=message.message_thread_id,
                skip_cooldown=True,
            ),
            name="factcheck-context",
        )
        return

    # Продолжение серии фото (в следующих фото альбома обычно нет подписи).
    if photo and image_factcheck.has_pending_photo(update):
        await image_factcheck.handle_photo_factcheck(update, context, photo, raw_text)
        return

    # Финансы: активные черновики (ожидание суммы, своих долей, возврата долга)
    # принимают ответ без триггера; новые команды внутри сами проверяют триггер.
    if not photo and await handle_group_finance(update, context, raw_text):
        return

    if not re.search(trigger_pattern, raw_text.lower()):
        return

    user_query = re.sub(trigger_pattern, '', raw_text, flags=re.IGNORECASE).strip().lstrip(',. ')

    # Приоритет фото №1: триггер еды — сразу нутрициологу, без вопроса.
    if photo and any(word in raw_text.lower() for word in NUTRITION_TRIGGERS):
        image_factcheck.mark_food_photo(update)
        await handle_nutrition_photo(update, context)
        return

    is_factcheck = any(word in user_query.lower() for word in CHECK_WORDS)
    if photo:
        if is_factcheck:
            await image_factcheck.handle_photo_factcheck(update, context, photo, raw_text)
        # Фото с обычным чат-триггером без фактчека не обрабатываем:
        # модель без изображения ответила бы вслепую.
        return

    mode = "inspector" if is_factcheck else "chat"

    if message.reply_to_message:
        reply_text = message.reply_to_message.text or message.reply_to_message.caption or ""
        final_prompt = f"Контекст: {reply_text}\nВопрос: {user_query}"
    else:
        final_prompt = user_query
        
    if final_prompt:
        coro = process_llm(
            update, context, final_prompt,
            selected_model=get_selected_model(update.effective_user.id),
            mode=mode,
            thread_id=message.message_thread_id,
            skip_cooldown=bool(voice_text),
        )
        if mode == "inspector":
            spawn_background(coro, name="factcheck")
        else:
            await coro


_bot_admin_cache: dict[int, tuple[bool, float]] = {}
_ADMIN_CACHE_TTL = 300.0
_NOT_ADMIN_CACHE_TTL = 60.0


async def _is_bot_admin(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> bool:
    """Проверяет, что бот — администратор/владелец чата (с кешем)."""
    now = time.time()
    cached = _bot_admin_cache.get(chat_id)
    if cached:
        cached_ok, cached_at = cached
        ttl = _ADMIN_CACHE_TTL if cached_ok else _NOT_ADMIN_CACHE_TTL
        if now - cached_at < ttl:
            return cached_ok
    try:
        bot = context.bot
        bot_id = getattr(bot, "id", None)
        if bot_id is None:
            me = await bot.get_me()
            bot_id = getattr(me, "id", None)
        member = await bot.get_chat_member(chat_id, bot_id)
        status = getattr(member, "status", None)
        status_value = getattr(status, "value", status)
        is_admin = str(status_value).lower() in ("administrator", "creator", "owner")
    except Exception as e:
        logger.warning("Не удалось проверить права бота в чате %s: %s", chat_id, e)
        is_admin = False
    _bot_admin_cache[chat_id] = (is_admin, now)
    return is_admin


async def _can_process_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    chat = update.effective_chat
    user = update.effective_user
    if user is None or user.id not in authorized_users:
        return False
    if chat.type == "private":
        return True
    # В группах доступ определяется автоматически: бот должен быть админом.
    # ALLOWED_GROUP_IDS можно указать вручную как исключение/принудительное разрешение.
    if chat.id in config.ALLOWED_GROUP_IDS:
        return True
    return await _is_bot_admin(context, chat.id)


async def _is_duplicate_voice(file_unique_id: str) -> bool:
    now = time.time()
    async with _voice_dedup_lock:
        for fid in [k for k, ts in _recent_voice_ids.items() if now - ts > 120]:
            _recent_voice_ids.pop(fid, None)
        if file_unique_id in _recent_voice_ids:
            return True
        _recent_voice_ids[file_unique_id] = now
        return False


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Голосовые и аудио: качаем в память, транскрибируем и отвечаем реплаем."""
    message = update.message
    if not message:
        return
    media = message.voice or message.audio
    if not media:
        return

    chat = update.effective_chat
    user = update.effective_user
    if not await _can_process_voice(update, context):
        if chat.type == "private" and user:
            await message.reply_text(access.auth_denied_text(user.id))
        elif chat.type in ("group", "supergroup"):
            if user is not None and not access.is_authorized(user.id):
                logger.info(
                    "Голосовое от пользователя id=%s в чате %s пропущено: нет доступа",
                    user.id, chat.id,
                )
            else:
                logger.info(
                    "Голосовое из чата %s (id=%s) пропущено: бот не администратор чата",
                    getattr(chat, "title", "?"), chat.id,
                )
        return

    duration = getattr(media, "duration", 0) or 0
    if duration > config.MAX_VOICE_DURATION:
        await message.reply_text(
            f"🎤 Слишком длинное аудио: {int(duration)} сек. Лимит — {config.MAX_VOICE_DURATION} сек.",
            reply_to_message_id=message.message_id,
            allow_sending_without_reply=True,
            message_thread_id=message.message_thread_id,
        )
        return

    file_size = getattr(media, "file_size", 0) or 0
    if file_size > config.MAX_AUDIO_BYTES:
        await message.reply_text(
            "🎤 Файл слишком большой для расшифровки.",
            reply_to_message_id=message.message_id,
            allow_sending_without_reply=True,
            message_thread_id=message.message_thread_id,
        )
        return

    if message.voice:
        mime_type = "audio/ogg"
    else:
        mime_type = getattr(media, "mime_type", None) or "audio/mpeg"

    file_uid = getattr(media, "file_unique_id", None) or str(media.file_id)
    if await _is_duplicate_voice(file_uid):
        return

    # Расшифровка кэшируется по file_unique_id: повторное/пересланное аудио
    # не скачиваем и не тарифицируем заново, пока запись не устарела.
    result = await asyncio.to_thread(get_cached_transcription, file_uid)

    user_id = getattr(user, "id", None) if user else None
    if result is None:
        # Расшифровка тарифицируется отдельно: 1 кредит за каждую начатую минуту аудио.
        ticket = None
        if isinstance(user_id, int):
            duration_credits = max(1, math.ceil((duration or 0) / 60.0))
            try:
                ticket = await usage_limits.begin(
                    user_id, "voice", credits=duration_credits, chat_id=chat.id,
                )
            except usage_limits.UsageDenied as e:
                await message.reply_text(
                    str(e),
                    reply_to_message_id=message.message_id,
                    allow_sending_without_reply=True,
                    message_thread_id=message.message_thread_id,
                )
                return

        try:
            async with _voice_semaphore:
                tg_file = await context.bot.get_file(media.file_id)
                audio_bytes = bytes(await tg_file.download_as_bytearray())
                result = await get_transcription_service().transcribe(audio_bytes, mime_type)
        except Exception as e:
            logger.error("Ошибка обработки голосового: %s", e)
            result = None

        if ticket is not None:
            if result and result.original:
                await ticket.commit()
            else:
                await ticket.refund()

        if result and result.original:
            try:
                await asyncio.to_thread(save_cached_transcription, file_uid, result)
            except Exception as e:
                logger.warning("Не удалось сохранить расшифровку в кэш: %s", e)

    if not result or not result.original:
        await message.reply_text(
            "😔 Не удалось распознать аудио.",
            reply_to_message_id=message.message_id,
            allow_sending_without_reply=True,
            message_thread_id=message.message_thread_id,
        )
        return

    header_parts = ["<b>Расшифровка</b>"]
    if chat.type != "private" and user and user.first_name:
        header_parts.append(html.escape(user.first_name))
    if result.model:
        header_parts.append(f"<code>{html.escape(result.model)}</code>")
    parts = [
        " · ".join(header_parts),
        f"🎤 <blockquote>{html.escape(result.original)}</blockquote>",
    ]
    if result.translation:
        parts.append(f"🌐 {html.escape(result.translation)}")

    await message.reply_text(
        "\n".join(parts),
        parse_mode="HTML",
        reply_to_message_id=message.message_id,
        allow_sending_without_reply=True,
        message_thread_id=message.message_thread_id,
    )

    if chat.type in ("group", "supergroup"):
        await handle_group(update, context, voice_text=result.original)
    else:
        await handle_private(update, context, voice_text=result.original)


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    data = query.data

    if data and data.startswith("lfx:"):
        await handle_linkfix_callback(update, context)
        return

    if data and data.startswith(("fcs:", "fch:", "fcr:", "fce:", "fca:")):
        await handle_factcheck_callback(update, context)
        return

    if data and data.startswith("ifc:"):
        if await image_factcheck.handle_image_factcheck_callback(update, context):
            return

    user_id = query.from_user.id

    if user_id not in authorized_users:
        await query.answer(text=access.auth_denied_text(user_id), show_alert=True)
        return

    if data and data.startswith("sty:"):
        await handle_style_callback(update, context)
        return

    if data and data.startswith("tts:"):
        await handle_tts_callback(update, context)
        return

    if data and data.startswith("menu:"):
        await handle_menu_callback(update, context)
        return

    await query.answer()

    if await handle_finance_callback(update, context):
        return

    if await confirm_meal_callback(update, context):
        return

    if await handle_nutrition_callback(update, context):
        return

    if await handle_workouts_callback(update, context): # Новый обработчик для тренировок
        return

    if data.startswith("sel:"):
        parts = data.split(":")
        action = parts[1]

        if action == "auto_chat":
            set_selected_model(user_id, None, None)
            await query.edit_message_text("🤖 Автовыбор для чата включен.")
            return
        if action == "auto_nutrition":
            set_selected_nutrition_model(user_id, None)
            await query.edit_message_text("🥗 Автовыбор для еды включен.")
            return

        prov_code, idx = parts[1], int(parts[2])

        model_path, provider, name_prefix = None, None, ""

        if prov_code == 'g':
            model_path = GEMINI_MODELS[idx]
            provider = "gemini"
            name_prefix = "💬"
        elif prov_code == 'o':
            model_path = llm_service.current_free_or_models[idx - 100]
            provider = "openrouter"
            name_prefix = "💬"
        elif prov_code == 'n':
            model_path = NUTRITION_MODELS[idx - 200]
            provider = "gemini" if "gemini" in model_path else "openrouter"
            name_prefix = "🥗"

        if model_path:
            if prov_code == 'n':
                set_selected_nutrition_model(user_id, model_path)
            else:
                set_selected_model(user_id, model_path, provider)
            name = get_model_short_name(model_path, provider)
            await query.edit_message_text(f"{name_prefix} Выбрана модель: <b>{html.escape(name)}</b>", parse_mode="HTML")
    
    elif data == "open_menu":
        await show_model_selection(update, context)