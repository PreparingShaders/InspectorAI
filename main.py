#main
import os
from pathlib import Path

# На рабочих машинах с Kaspersky Traffic Security TLS-трафик подменяется корпоративным
# сертификатом. Если рядом лежит собранный CA-bundle (certifi + корневой сертификат
# Kaspersky), подключаем его до создания HTTP-клиентов (httpx/openai/requests/PTB).
_ca_bundle = Path(__file__).resolve().parent / "certs" / "ca-bundle.pem"
if _ca_bundle.is_file():
    os.environ.setdefault("SSL_CERT_FILE", str(_ca_bundle))
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_ca_bundle))

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='telegram.ext')

import logging
import asyncio
from telegram import BotCommand, MenuButtonWebApp, Update, WebAppInfo
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    TypeHandler,
    filters,
    ContextTypes
)

import access
import config
from config import BOT_TOKEN
from handlers.base import start # Импортируем напрямую start
from handlers.help_handler import help_command
from handlers.pro_handlers import pro_request_command
from handlers.bug_handlers import bug_command
from handlers.style_handlers import show_style_selection
from handlers.tts_handlers import show_tts_settings
from handlers.menu_handlers import show_main_menu
from handlers.common_handlers import (
    show_model_selection, handle_private,
    handle_group, callback_handler, handle_voice,
)
from handlers.nutrition_handlers import profile_setup_handler
from handlers.workouts_handlers import (
    add_workout_conversation_handler,
    edit_workout_conversation_handler,
    run_workout_conversation_handler
)
# Новый импорт для полного анализа
from handlers.stats_handlers import full_stat_conversation_handler

from llm_service import update_model_mappings
from utils import link_fixer_logic
from nutrition import init_db as init_nutrition_db
from workouts import init_db as init_workouts_db
from finance import init_db as init_finance_db
from concurrency import PerChatUpdateProcessor
from backup import make_backups
from handlers.state import load_user_settings
from handlers.common_handlers import hide_menu
from handlers.admin_handlers import (
    admin_add_command,
    admin_block_command,
    admin_callback,
    admin_input_handler,
    admin_panel_command,
    admin_pending_input_filter,
    admin_remove_command,
    admin_role_command,
    admin_setlimit_command,
    admin_stats_command,
    admin_unblock_command,
    admin_users_command,
    limit_command,
)

# Настройка логгирования
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("apscheduler").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logging.getLogger("primp").setLevel(logging.WARNING)
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=getattr(logging, os.getenv("LOG_LEVEL", "WARNING").upper(), logging.WARNING)
)

# Удаляем start_command, так как теперь используем start напрямую
# async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
#     await start(update, context)

async def update_models_job(context: ContextTypes.DEFAULT_TYPE):
    await asyncio.to_thread(update_model_mappings)
    logging.info("🔄 Динамический список моделей обновлен.")


async def backup_job(context: ContextTypes.DEFAULT_TYPE):
    created = await asyncio.to_thread(make_backups)
    if created:
        logging.info("💾 Создано резервных копий: %s", len(created))

async def register_visitor(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Любой, кто написал боту, автоматически становится обычным пользователем.

    Работает в группе -2, то есть до всех остальных обработчиков. Существующие
    записи (админы, заблокированные, удалённые) не меняются.
    """
    user = update.effective_user
    if not user or getattr(user, "is_bot", False):
        return
    try:
        access.ensure_user(
            user.id,
            username=getattr(user, "username", None),
            first_name=getattr(user, "first_name", None),
        )
    except Exception as e:
        logging.warning("Не удалось авто-зарегистрировать %s: %s", user.id, e)


async def post_init(application):
    """Публикует список команд в меню Telegram (кнопка «Меню»)."""
    try:
        await application.bot.set_my_commands([
            BotCommand("start", "Главное меню"),
            BotCommand("menu", "Открыть меню"),
            BotCommand("help", "Все команды и подсказки"),
            BotCommand("model", "Выбрать модель ИИ"),
            BotCommand("style", "Стиль общения"),
            BotCommand("profile", "Настроить профиль питания"),
            BotCommand("cancel", "Отменить текущее действие"),
            BotCommand("status", "Мой статус и остаток лимита"),
            BotCommand("limit", "Остаток дневного лимита"),
            BotCommand("pro", "Запросить подписку PRO"),
            BotCommand("bug", "Сообщить о проблеме"),
            BotCommand("admin", "Админ-панель"),
        ])
    except Exception as e:
        logging.warning("Не удалось установить меню команд: %s", e)
    try:
        await application.bot.set_chat_menu_button(
            menu_button=MenuButtonWebApp(
                text="MyLofi",
                web_app=WebAppInfo(url=config.MYLOFI_WEBAPP_URL),
            )
        )
    except Exception as e:
        logging.warning("Не удалось установить кнопку меню MyLofi: %s", e)


def main():
    if not BOT_TOKEN:
        logging.error("❌ BOT_TOKEN не найден!")
        return
    
    init_nutrition_db()
    init_workouts_db()
    init_finance_db()
    load_user_settings()

    app = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        .concurrent_updates(PerChatUpdateProcessor(8))
        .post_init(post_init)
        .build()
    )

    jq = app.job_queue
    if jq:
        # Запас misfire_grace_time: старт приложения может занять несколько секунд,
        # и без него первый запуск задачи считается «пропущенным».
        job_opts = {"misfire_grace_time": 120, "coalesce": True}
        jq.run_once(update_models_job, when=0, job_kwargs=job_opts)
        jq.run_repeating(update_models_job, interval=1800, job_kwargs=job_opts)
        jq.run_repeating(backup_job, interval=86400, first=3600, job_kwargs=job_opts)

    # --- РЕГИСТРАЦИЯ ХЕНДЛЕРОВ ---

    # 0. Авторегистрация любого написавшего (обычный пользователь с базовым лимитом).
    app.add_handler(TypeHandler(Update, register_visitor), group=-2)

    # 1. Диалоги
    app.add_handler(profile_setup_handler)
    app.add_handler(add_workout_conversation_handler)
    app.add_handler(edit_workout_conversation_handler)
    app.add_handler(run_workout_conversation_handler)
    app.add_handler(full_stat_conversation_handler)

    # 2. Основные команды и кнопки. Внизу экрана — только кнопка «📋 Меню»,
    # все разделы открываются из инлайн-меню (без дублирующих текстовых кнопок).
    app.add_handler(CommandHandler("start", start)) # Используем start напрямую
    app.add_handler(CommandHandler("menu", show_main_menu))
    app.add_handler(MessageHandler(filters.Regex(r'^📋 Меню$'), show_main_menu))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("hide_menu", hide_menu))
    app.add_handler(CommandHandler("model", show_model_selection))
    app.add_handler(CommandHandler("style", show_style_selection))
    app.add_handler(CommandHandler("tts", show_tts_settings))

    # 2.1. Лимиты, PRO и админ-панель
    app.add_handler(CommandHandler("status", limit_command))
    app.add_handler(CommandHandler("limit", limit_command))
    app.add_handler(CommandHandler("pro", pro_request_command))
    app.add_handler(CommandHandler("bug", bug_command))
    app.add_handler(CommandHandler("admin", admin_panel_command))
    app.add_handler(CommandHandler("users", admin_users_command))
    app.add_handler(CommandHandler("add", admin_add_command))
    app.add_handler(CommandHandler("remove", admin_remove_command))
    app.add_handler(CommandHandler("block", admin_block_command))
    app.add_handler(CommandHandler("unblock", admin_unblock_command))
    app.add_handler(CommandHandler("role", admin_role_command))
    app.add_handler(CommandHandler("setlimit", admin_setlimit_command))
    app.add_handler(CommandHandler("stats", admin_stats_command))

    # 3. Обработчики сообщений
    # Админ-панель: ввод текста после «Добавить»/«Лимит» и инлайн-кнопки (adm:...).
    # Должны идти раньше общих обработчиков.
    app.add_handler(MessageHandler(
        filters.ChatType.PRIVATE & ~filters.COMMAND & admin_pending_input_filter,
        admin_input_handler,
    ))
    app.add_handler(CallbackQueryHandler(admin_callback, pattern=r"^adm:"))
    app.add_handler(CallbackQueryHandler(callback_handler))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(
        (filters.Entity("url") | filters.Entity("text_link")) & ~filters.COMMAND,
        link_fixer_logic
    ), group=-1)
    app.add_handler(MessageHandler(
        filters.ChatType.PRIVATE
        & (filters.TEXT | filters.FORWARDED | filters.CAPTION | filters.PHOTO)
        & ~filters.COMMAND,
        handle_private
    ))
    app.add_handler(MessageHandler(
        filters.ChatType.GROUPS & (filters.TEXT | filters.PHOTO) & ~filters.COMMAND,
        handle_group
    ))

    logging.info("🚀 Бот запущен!")
    app.run_polling()

if __name__ == "__main__":
    main()
