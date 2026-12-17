"""Админ-команды управления доступом и дневными лимитами пользователей."""
from __future__ import annotations

import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardRemove, Update
from telegram.error import BadRequest
from telegram.ext import ContextTypes, filters

import access
import config
import settings_store
import usage_limits

logger = logging.getLogger(__name__)


async def _require_admin(update: Update, *, private_only: bool = True) -> bool:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat
    if private_only and chat is not None and getattr(chat, "type", None) != "private":
        return False
    if not user or not access.is_admin(user.id):
        if message is not None:
            await message.reply_text("Команда доступна только администраторам.")
        return False
    return True


async def _notify_user(context, uid: int, text: str, *, is_admin: bool | None = None,
                       remove_keyboard: bool = False) -> None:
    """Сообщает пользователю об изменении доступа и сразу обновляет его клавиатуру.

    Reply-клавиатура живёт на клиенте Telegram, поэтому просто изменить роль в БД
    недостаточно: кнопка «Админ-панель» пропадёт только после отправки новой
    клавиатуры (или ReplyKeyboardRemove) в чат пользователя.
    """
    bot = getattr(context, "bot", None)
    send = getattr(bot, "send_message", None)
    if not callable(send):
        return
    kwargs: dict = {}
    try:
        if remove_keyboard:
            kwargs["reply_markup"] = ReplyKeyboardRemove()
        elif is_admin is not None:
            from handlers.base import get_main_keyboard
            kwargs["reply_markup"] = get_main_keyboard(is_admin=is_admin)
    except Exception:
        pass
    try:
        await send(chat_id=uid, text=text, **kwargs)
    except Exception:
        # Пользователь мог заблокировать бота — это не должно ломать действие.
        pass


async def _resolve_user(context: ContextTypes.DEFAULT_TYPE, token: str):
    """Возвращает (user_id, username, first_name) по числовому ID или @username."""
    token = (token or "").strip()
    if not token:
        return None, None, None
    if token.lstrip("-").isdigit():
        uid = int(token)
        username = first_name = None
        try:
            chat = await context.bot.get_chat(uid)
            username = getattr(chat, "username", None)
            first_name = getattr(chat, "first_name", None) or getattr(chat, "title", None)
        except Exception:
            pass
        return uid, username, first_name
    username = token if token.startswith("@") else "@" + token
    try:
        chat = await context.bot.get_chat(username)
        return (
            int(chat.id),
            getattr(chat, "username", None) or username.lstrip("@"),
            getattr(chat, "first_name", None),
        )
    except Exception:
        return None, None, None


def _fmt_user_line(user: access.User) -> str:
    used, reqs = usage_limits.get_user_used(user.user_id)
    limit = usage_limits.get_user_limit(user.user_id)
    limit_part = "∞" if limit is None else str(limit)
    if user.username:
        name = "@" + user.username
    else:
        name = user.first_name or "—"
    icon = "👑" if user.role == "admin" else "👤"
    status = {"active": "", "blocked": " 🚫", "removed": " ❌"}.get(user.status, " " + user.status)
    return (
        f"{icon} <code>{user.user_id}</code> {html.escape(name)} — "
        f"{used}/{limit_part} кр. ({reqs} зап.){status}"
    )


def _trim(text: str, limit: int = 3900) -> str:
    return text if len(text) <= limit else text[:limit] + "\n…"


async def admin_users_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    users = access.list_users()
    lines = ["<b>👥 Пользователи</b>"]
    for user in users:
        lines.append(_fmt_user_line(user))
    if not users:
        lines.append("Список пуст.")
    lines.append("")
    lines.append(
        f"Сегодня всего: {usage_limits.get_global_used()} / "
        f"{config.GLOBAL_DAILY_CREDIT_LIMIT} кр."
    )
    await update.effective_message.reply_text(_trim("\n".join(lines)), parse_mode="HTML")


async def admin_add_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if not args:
        await update.effective_message.reply_text(
            "Использование: <code>/add &lt;user_id|@username&gt; [admin]</code>",
            parse_mode="HTML",
        )
        return
    role = "admin" if len(args) > 1 and args[1].lower() == "admin" else "user"
    uid, username, first_name = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text(
            "Не удалось найти пользователя. Укажите числовой ID: его можно узнать, "
            "если человек напишет /start боту."
        )
        return
    if uid == update.effective_user.id and role != "admin":
        await update.effective_message.reply_text("Вы уже администратор.")
        return
    access.add_user(
        uid, role=role, username=username, first_name=first_name,
        added_by=update.effective_user.id,
    )
    if role == "admin":
        await _notify_user(
            context, uid, "👑 Вам выданы права администратора.", is_admin=True
        )
    else:
        await _notify_user(context, uid, "✅ Вам открыт доступ к боту.", is_admin=False)
    label = "администратора" if role == "admin" else "пользователя"
    await update.effective_message.reply_text(
        f"✅ <code>{uid}</code> добавлен(а) как {label}.", parse_mode="HTML"
    )


def _is_self(update: Update, uid: int) -> bool:
    user = update.effective_user
    return bool(user and user.id == uid)


async def admin_remove_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if not args:
        await update.effective_message.reply_text("Использование: /remove <user_id|@username>")
        return
    uid, _, _ = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text("Не удалось найти пользователя.")
        return
    if _is_self(update, uid):
        await update.effective_message.reply_text(
            "Нельзя убрать доступ у самого себя. Сделайте это из другого аккаунта администратора."
        )
        return
    ok = access.remove_user(uid)
    if ok:
        await _notify_user(
            context, uid, "❌ Ваш доступ к боту отозван.", remove_keyboard=True
        )
        await update.effective_message.reply_text(
            f"❌ <code>{uid}</code> удалён(а) из доступа.", parse_mode="HTML"
        )
    else:
        await update.effective_message.reply_text(
            f"Пользователь <code>{uid}</code> не найден в списке доступа.",
            parse_mode="HTML",
        )


async def admin_block_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if not args:
        await update.effective_message.reply_text("Использование: /block <user_id|@username>")
        return
    uid, _, _ = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text("Не удалось найти пользователя.")
        return
    if _is_self(update, uid):
        await update.effective_message.reply_text("Нельзя заблокировать самого себя.")
        return
    access.set_blocked(uid, True, added_by=update.effective_user.id)
    await _notify_user(
        context, uid, "🚫 Ваш доступ к боту заблокирован.", remove_keyboard=True
    )
    await update.effective_message.reply_text(
        f"🚫 <code>{uid}</code> заблокирован(а): бот не будет отвечать ни в личке, ни в группах.",
        parse_mode="HTML",
    )


async def admin_unblock_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if not args:
        await update.effective_message.reply_text("Использование: /unblock <user_id|@username>")
        return
    uid, _, _ = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text("Не удалось найти пользователя.")
        return
    access.set_blocked(uid, False, added_by=update.effective_user.id)
    await _notify_user(
        context, uid, "✅ Доступ к боту восстановлен.",
        is_admin=access.is_admin(uid),
    )
    await update.effective_message.reply_text(
        f"✅ <code>{uid}</code> разблокирован(а) и снова имеет доступ.",
        parse_mode="HTML",
    )


async def admin_role_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if len(args) < 2 or args[1].lower() not in access.ROLES:
        await update.effective_message.reply_text(
            "Использование: /role <user_id|@username> <admin|user>"
        )
        return
    uid, _, _ = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text("Не удалось найти пользователя.")
        return
    role = args[1].lower()
    if _is_self(update, uid) and role != "admin":
        await update.effective_message.reply_text(
            "Нельзя снять роль администратора с самого себя."
        )
        return
    previous = access.get_user(uid)
    if not access.set_role(uid, role):
        await update.effective_message.reply_text(
            f"Пользователь <code>{uid}</code> не найден. Сначала добавьте его через /add.",
            parse_mode="HTML",
        )
        return
    if previous is None or previous.role != role:
        if role == "admin":
            await _notify_user(
                context, uid, "👑 Вам выданы права администратора.", is_admin=True
            )
        else:
            await _notify_user(
                context, uid, "ℹ️ Права администратора сняты.", is_admin=False
            )
    await update.effective_message.reply_text(
        f"✅ Роль <code>{uid}</code>: <b>{role}</b>.", parse_mode="HTML"
    )


async def admin_setlimit_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args or []
    if len(args) < 2:
        await update.effective_message.reply_text(
            "Использование: /setlimit <user_id|@username> <кредитов в день | default>"
        )
        return
    raw = args[1].strip().lower()
    if raw in ("default", "reset", "сброс", "по-умолчанию"):
        limit = None
    else:
        try:
            limit = int(raw)
        except ValueError:
            await update.effective_message.reply_text("Лимит должен быть целым числом или словом default.")
            return
        if limit < 0:
            await update.effective_message.reply_text("Лимит не может быть отрицательным.")
            return
    uid, _, _ = await _resolve_user(context, args[0])
    if uid is None:
        await update.effective_message.reply_text("Не удалось найти пользователя.")
        return
    if not access.set_daily_limit(uid, limit):
        await update.effective_message.reply_text(
            f"Пользователь <code>{uid}</code> не найден. Сначала добавьте его через /add.",
            parse_mode="HTML",
        )
        return
    if limit is None:
        text = f"✅ Для <code>{uid}</code> установлен лимит по умолчанию ({config.DAILY_CREDIT_LIMIT} кр./день)."
    else:
        text = f"✅ Для <code>{uid}</code> установлен лимит {limit} кр./день."
    await update.effective_message.reply_text(text, parse_mode="HTML")


async def admin_stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    credits, requests = usage_limits.get_today_totals()
    by_user = usage_limits.get_today_usage_by_user()
    users = {u.user_id: u for u in access.list_users(include_removed=True)}
    lines = [
        "<b>📈 Расход за сегодня</b>",
        f"Всего: {credits} / {config.GLOBAL_DAILY_CREDIT_LIMIT} кр., {requests} запросов.",
        "",
    ]
    for uid, c, r in by_user[:30]:
        user = users.get(uid)
        if user and user.username:
            name = html.escape("@" + user.username)
        elif user and user.first_name:
            name = html.escape(user.first_name)
        else:
            name = "—"
        lines.append(f"<code>{uid}</code> {name}: {c} кр. / {r} зап.")
    if not by_user:
        lines.append("Пока никто не тратил кредиты.")
    await update.effective_message.reply_text(_trim("\n".join(lines)), parse_mode="HTML")


async def limit_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Показывает пользователю остаток дневного лимита."""
    user = update.effective_user
    message = update.effective_message
    if not user or not message:
        return
    uid = user.id
    if access.is_blocked(uid):
        await message.reply_text("🚫 Ваш доступ к боту заблокирован. Обратитесь к администратору.")
        return
    if not access.is_authorized(uid):
        await message.reply_text(access.auth_denied_text(uid))
        return
    used, reqs = usage_limits.get_user_used(uid)
    limit = usage_limits.get_user_limit(uid)
    if limit is None:
        await message.reply_text(
            f"👑 У вас безлимитный доступ (администратор).\n"
            f"Сегодня использовано: {used} кр. ({reqs} зап.)."
        )
        return
    remaining = max(0, limit - used)
    await message.reply_text(
        f"📊 Дневной лимит: использовано {used} из {limit} кр. ({reqs} зап.).\n"
        f"Осталось: {remaining} кр. Сброс — в 00:00."
    )


# ─── Админ-панель с инлайн-кнопками ──────────────────────────────────────────

_PANEL_BUTTON_TEXT = "🛠 Админ-панель"
_USERS_PER_PAGE = 8
# Ожидание текстового ввода от админа: {user_id: {"action": "add"|"limit", "uid": ...}}
_pending_input: dict[int, dict] = {}


class AdminPendingInputFilter(filters.MessageFilter):
    """Пропускает только текст от админа, который сейчас ждёт ввода с панели."""

    def filter(self, message):
        user = getattr(message, "from_user", None)
        if not user or not _pending_input.get(user.id):
            return False
        chat = getattr(message, "chat", None)
        if chat is not None and getattr(chat, "type", None) != "private":
            return False
        return access.is_admin(user.id)


admin_pending_input_filter = AdminPendingInputFilter()


async def _safe_edit(query, text: str, reply_markup=None) -> None:
    try:
        await query.edit_message_text(text, reply_markup=reply_markup, parse_mode="HTML")
    except BadRequest as e:
        if "not modified" not in str(e).lower():
            raise


def _panel_home_view() -> tuple[str, InlineKeyboardMarkup]:
    credits, requests = usage_limits.get_today_totals()
    users = access.list_users(include_removed=True)
    admins = sum(1 for u in users if u.role == "admin" and u.status == "active")
    active = sum(1 for u in users if u.status == "active")
    text = (
        "🛠 <b>Админ-панель</b>\n\n"
        f"Сегодня: <b>{credits}</b> / {config.GLOBAL_DAILY_CREDIT_LIMIT} кр., "
        f"{requests} запросов.\n"
        f"Активных пользователей: {active}, админов: {admins}.\n"
        f"Лимит по умолчанию: {config.DAILY_CREDIT_LIMIT} кр./день."
    )
    keyboard = InlineKeyboardMarkup([
        [InlineKeyboardButton("👥 Пользователи", callback_data="adm:users:0"),
         InlineKeyboardButton("➕ Добавить", callback_data="adm:add")],
        [InlineKeyboardButton("📈 Статистика", callback_data="adm:stats"),
         InlineKeyboardButton("🔄 Обновить", callback_data="adm:home")],
        [InlineKeyboardButton("✖ Закрыть", callback_data="adm:close")],
    ])
    return text, keyboard


def _users_view(page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    users = access.list_users(include_removed=True)
    pages = max(1, (len(users) + _USERS_PER_PAGE - 1) // _USERS_PER_PAGE)
    page = max(0, min(page, pages - 1))
    chunk = users[page * _USERS_PER_PAGE:(page + 1) * _USERS_PER_PAGE]
    rows = []
    for u in chunk:
        used, _ = usage_limits.get_user_used(u.user_id)
        limit = usage_limits.get_user_limit(u.user_id)
        lim = "∞" if limit is None else str(limit)
        icon = "👑" if u.role == "admin" else "👤"
        if u.status == "blocked":
            icon += "🚫"
        elif u.status == "removed":
            icon += "❌"
        name = f"@{u.username}" if u.username else (u.first_name or str(u.user_id))
        label = f"{icon} {name} — {used}/{lim}"
        rows.append([InlineKeyboardButton(label[:60], callback_data=f"adm:u:{u.user_id}")])
    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton("◀️", callback_data=f"adm:users:{page - 1}"))
    nav.append(InlineKeyboardButton("🏠 В панель", callback_data="adm:home"))
    if page < pages - 1:
        nav.append(InlineKeyboardButton("▶️", callback_data=f"adm:users:{page + 1}"))
    rows.append(nav)
    text = f"👥 <b>Пользователи</b> ({page + 1}/{pages})\n\nВыберите пользователя:"
    return text, InlineKeyboardMarkup(rows)


def _user_card_view(uid: int) -> tuple[str, InlineKeyboardMarkup]:
    user = access.get_user(uid)
    if not user:
        text = f"Пользователь <code>{uid}</code> не найден."
        kb = InlineKeyboardMarkup([[
            InlineKeyboardButton("⬅️ К списку", callback_data="adm:users:0"),
            InlineKeyboardButton("🏠 В панель", callback_data="adm:home"),
        ]])
        return text, kb
    used, reqs = usage_limits.get_user_used(uid)
    limit = usage_limits.get_user_limit(uid)
    if limit is None:
        limit_text = "∞ (администратор)"
    elif user.daily_limit is not None:
        limit_text = f"{limit} кр./день (личный)"
    else:
        limit_text = f"{limit} кр./день (по умолчанию)"
    role_text = "👑 Администратор" if user.role == "admin" else "👤 Пользователь"
    status_text = {
        "active": "✅ Активен",
        "blocked": "🚫 Заблокирован",
        "removed": "❌ Удалён из доступа",
    }.get(user.status, user.status)
    name = f"@{user.username}" if user.username else (user.first_name or "—")
    lines = [
        f"<b>{html.escape(name)}</b>",
        f"ID: <code>{user.user_id}</code>",
        f"Роль: {role_text}",
        f"Статус: {status_text}",
        f"Лимит: {limit_text}",
        f"Сегодня: {used} кр., {reqs} зап.",
    ]
    if user.added_by:
        lines.append(f"Добавил: <code>{user.added_by}</code>")

    rows = []
    if user.role == "admin":
        rows.append([InlineKeyboardButton("👤 Сделать пользователем",
                                          callback_data=f"adm:role:{uid}:user")])
    else:
        rows.append([InlineKeyboardButton("👑 Сделать админом",
                                          callback_data=f"adm:role:{uid}:admin")])
    row2 = [InlineKeyboardButton("✏️ Лимит", callback_data=f"adm:limit:{uid}")]
    if user.status == "blocked":
        row2.append(InlineKeyboardButton("✅ Разблокировать",
                                         callback_data=f"adm:unblock:{uid}"))
    else:
        row2.append(InlineKeyboardButton("🚫 Заблокировать",
                                         callback_data=f"adm:block:{uid}"))
    rows.append(row2)
    row3 = []
    if user.status == "removed":
        row3.append(InlineKeyboardButton("♻️ Вернуть доступ",
                                         callback_data=f"adm:unblock:{uid}"))
    else:
        row3.append(InlineKeyboardButton("❌ Убрать доступ",
                                         callback_data=f"adm:remove:{uid}"))
    row3.append(InlineKeyboardButton("🗑 Удалить навсегда",
                                     callback_data=f"adm:purge:{uid}"))
    rows.append(row3)
    rows.append([
        InlineKeyboardButton("⬅️ К списку", callback_data="adm:users:0"),
        InlineKeyboardButton("🏠 В панель", callback_data="adm:home"),
    ])
    return "\n".join(lines), InlineKeyboardMarkup(rows)


def _stats_view() -> tuple[str, InlineKeyboardMarkup]:
    credits, requests = usage_limits.get_today_totals()
    by_user = usage_limits.get_today_usage_by_user()
    users = {u.user_id: u for u in access.list_users(include_removed=True)}
    lines = [
        "📈 <b>Расход за сегодня</b>",
        f"Всего: {credits} / {config.GLOBAL_DAILY_CREDIT_LIMIT} кр., {requests} запросов.",
        "",
    ]
    for uid, c, r in by_user[:25]:
        user = users.get(uid)
        if user and user.username:
            name = html.escape("@" + user.username)
        elif user and user.first_name:
            name = html.escape(user.first_name)
        else:
            name = "—"
        lines.append(f"<code>{uid}</code> {name}: {c} кр. / {r} зап.")
    if not by_user:
        lines.append("Пока никто не тратил кредиты.")
    kb = InlineKeyboardMarkup([
        [InlineKeyboardButton("🔄 Обновить", callback_data="adm:stats")],
        [InlineKeyboardButton("🏠 В панель", callback_data="adm:home")],
    ])
    return _trim("\n".join(lines)), kb


def _add_prompt_view() -> tuple[str, InlineKeyboardMarkup]:
    text = (
        "➕ <b>Добавить пользователя</b>\n\n"
        "Отправьте числовой ID или @username.\n"
        "Чтобы сразу выдать права администратора: <code>ID admin</code>.\n"
        "ID можно узнать, если человек напишет боту /start."
    )
    kb = InlineKeyboardMarkup([[
        InlineKeyboardButton("⬅️ Назад", callback_data="adm:home"),
        InlineKeyboardButton("✖ Закрыть", callback_data="adm:close"),
    ]])
    return text, kb


def _limit_prompt_view(uid: int) -> tuple[str, InlineKeyboardMarkup]:
    user = access.get_user(uid)
    if user and user.username:
        name = "@" + user.username
    elif user and user.first_name:
        name = user.first_name
    else:
        name = str(uid)
    text = (
        f"✏️ <b>Лимит для {html.escape(name)}</b> (<code>{uid}</code>)\n\n"
        "Отправьте число кредитов в день (например, <code>20</code>) или "
        f"<code>default</code>, чтобы вернуть значение по умолчанию "
        f"({config.DAILY_CREDIT_LIMIT})."
    )
    kb = InlineKeyboardMarkup([[
        InlineKeyboardButton("⬅️ Назад", callback_data=f"adm:u:{uid}"),
        InlineKeyboardButton("✖ Закрыть", callback_data="adm:close"),
    ]])
    return text, kb


def _purge_confirm_view(uid: int) -> tuple[str, InlineKeyboardMarkup]:
    text = (
        f"🗑 <b>Удалить пользователя <code>{uid}</code> навсегда?</b>\n\n"
        "Будут удалены запись доступа, настройки выбранных моделей и статистика "
        "расхода. Данные питания/тренировок/финансов останутся.\n"
        "Действие необратимо."
    )
    kb = InlineKeyboardMarkup([
        [InlineKeyboardButton("🗑 Да, удалить", callback_data=f"adm:purge_yes:{uid}")],
        [InlineKeyboardButton("⬅️ Отмена", callback_data=f"adm:u:{uid}")],
    ])
    return text, kb


async def admin_panel_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """ /admin — открыть админ-панель. """
    if not await _require_admin(update):
        return
    _pending_input.pop(update.effective_user.id, None)
    text, kb = _panel_home_view()
    await update.effective_message.reply_text(text, reply_markup=kb, parse_mode="HTML")


async def admin_panel_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Нажатие кнопки «🛠 Админ-панель» на главной клавиатуре."""
    chat = update.effective_chat
    user = update.effective_user
    if not chat or getattr(chat, "type", None) != "private" or not user:
        return
    if not access.is_admin(user.id):
        return
    _pending_input.pop(user.id, None)
    text, kb = _panel_home_view()
    await update.effective_message.reply_text(text, reply_markup=kb, parse_mode="HTML")


async def admin_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка всех инлайн-кнопок админ-панели (callback_data начинается с adm:)."""
    query = update.callback_query
    if not query:
        return
    user = query.from_user
    if not access.is_admin(user.id):
        await query.answer("Только для администраторов.", show_alert=True)
        return
    chat = getattr(getattr(query, "message", None), "chat", None)
    if chat is not None and getattr(chat, "type", None) != "private":
        await query.answer("Панель доступна только в личке с ботом.", show_alert=True)
        return

    data = query.data or ""
    parts = data.split(":")
    action = parts[1] if len(parts) > 1 else ""

    # Защита от блокировки/удаления/разжалования самого себя.
    self_actions = {"block", "remove", "purge", "purge_yes"}
    if action in self_actions and len(parts) > 2 and parts[2].isdigit() and int(parts[2]) == user.id:
        await query.answer("Нельзя применить это действие к самому себе.", show_alert=True)
        return
    if action == "role" and len(parts) >= 4 and parts[2].isdigit() and int(parts[2]) == user.id and parts[3] != "admin":
        await query.answer("Нельзя снять роль администратора с самого себя.", show_alert=True)
        return

    await query.answer()
    _pending_input.pop(user.id, None)

    try:
        if action == "home":
            text, kb = _panel_home_view()
            await _safe_edit(query, text, kb)
        elif action == "close":
            await _safe_edit(query, "🛠 Админ-панель закрыта.")
        elif action == "users":
            page = int(parts[2]) if len(parts) > 2 and parts[2].lstrip("-").isdigit() else 0
            text, kb = _users_view(page)
            await _safe_edit(query, text, kb)
        elif action == "u":
            uid = int(parts[2])
            text, kb = _user_card_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "role" and len(parts) >= 4:
            uid, role = int(parts[2]), parts[3]
            previous = access.get_user(uid)
            if role in access.ROLES:
                access.set_role(uid, role)
                if previous is None or previous.role != role:
                    if role == "admin":
                        await _notify_user(
                            context, uid, "👑 Вам выданы права администратора.",
                            is_admin=True,
                        )
                    else:
                        await _notify_user(
                            context, uid, "ℹ️ Права администратора сняты.",
                            is_admin=False,
                        )
            text, kb = _user_card_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "block":
            uid = int(parts[2])
            access.set_blocked(uid, True, added_by=user.id)
            await _notify_user(
                context, uid, "🚫 Ваш доступ к боту заблокирован.",
                remove_keyboard=True,
            )
            text, kb = _user_card_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "unblock":
            uid = int(parts[2])
            access.set_blocked(uid, False, added_by=user.id)
            await _notify_user(
                context, uid, "✅ Доступ к боту восстановлен.",
                is_admin=access.is_admin(uid),
            )
            text, kb = _user_card_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "remove":
            uid = int(parts[2])
            access.remove_user(uid)
            await _notify_user(
                context, uid, "❌ Ваш доступ к боту отозван.",
                remove_keyboard=True,
            )
            text, kb = _user_card_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "limit":
            uid = int(parts[2])
            _pending_input[user.id] = {"action": "limit", "uid": uid}
            text, kb = _limit_prompt_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "add":
            _pending_input[user.id] = {"action": "add"}
            text, kb = _add_prompt_view()
            await _safe_edit(query, text, kb)
        elif action == "stats":
            text, kb = _stats_view()
            await _safe_edit(query, text, kb)
        elif action == "purge":
            uid = int(parts[2])
            text, kb = _purge_confirm_view(uid)
            await _safe_edit(query, text, kb)
        elif action == "purge_yes":
            uid = int(parts[2])
            access.delete_user(uid)
            settings_store.delete_user_settings(uid)
            usage_limits.delete_user_usage(uid)
            await _notify_user(
                context, uid, "❌ Ваш доступ к боту удалён.",
                remove_keyboard=True,
            )
            kb = InlineKeyboardMarkup([[
                InlineKeyboardButton("👥 К списку", callback_data="adm:users:0"),
                InlineKeyboardButton("🏠 В панель", callback_data="adm:home"),
            ]])
            await _safe_edit(
                query,
                f"🗑 Пользователь <code>{uid}</code> удалён отовсюду "
                "(доступ, настройки, статистика).",
                kb,
            )
    except Exception as e:
        logger.exception("Ошибка обработки кнопки админ-панели %r: %s", data, e)
        try:
            await query.message.reply_text("Не удалось выполнить действие. Попробуйте открыть /admin заново.")
        except Exception:
            pass


async def admin_input_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Текстовый ввод после нажатия «Добавить» или «Лимит» в админ-панели."""
    message = update.message
    user = update.effective_user
    if not message or not user:
        return
    if not access.is_admin(user.id):
        _pending_input.pop(user.id, None)
        return
    pending = _pending_input.get(user.id)
    if not pending:
        return
    text = (message.text or "").strip()
    if text.lower() in ("отмена", "cancel"):
        _pending_input.pop(user.id, None)
        await message.reply_text("Отменено. Открыть панель: /admin")
        return
    action = pending.get("action")
    if action == "add":
        tokens = text.split()
        if not tokens:
            return
        target = tokens[0]
        role = "admin" if len(tokens) > 1 and tokens[1].lower() == "admin" else "user"
        uid, username, first_name = await _resolve_user(context, target)
        if uid is None:
            await message.reply_text(
                "Не удалось найти пользователя. Отправьте числовой ID или @username "
                "ещё раз (или «отмена»)."
            )
            return
        if uid == user.id and role != "admin":
            await message.reply_text("Вы уже администратор.")
            return
        access.add_user(
            uid, role=role, username=username, first_name=first_name,
            added_by=user.id,
        )
        if role == "admin":
            await _notify_user(
                context, uid, "👑 Вам выданы права администратора.", is_admin=True
            )
        else:
            await _notify_user(
                context, uid, "✅ Вам открыт доступ к боту.", is_admin=False
            )
        _pending_input.pop(user.id, None)
        card_text, kb = _user_card_view(uid)
        label = "администратора" if role == "admin" else "пользователя"
        await message.reply_text(
            f"✅ <code>{uid}</code> добавлен(а) как {label}.\n\n{card_text}",
            reply_markup=kb, parse_mode="HTML",
        )
    elif action == "limit":
        uid = pending.get("uid")
        raw = text.lower()
        if raw in ("default", "reset", "сброс", "по-умолчанию", "по умолчанию"):
            limit = None
        else:
            try:
                limit = int(raw)
            except ValueError:
                await message.reply_text(
                    "Нужно целое число кредитов или слово default. "
                    "Попробуйте ещё раз (или «отмена»)."
                )
                return
            if limit < 0:
                await message.reply_text("Лимит не может быть отрицательным. Попробуйте ещё раз.")
                return
        if not access.set_daily_limit(uid, limit):
            _pending_input.pop(user.id, None)
            await message.reply_text("Пользователь не найден.")
            return
        _pending_input.pop(user.id, None)
        card_text, kb = _user_card_view(uid)
        note = (
            "Лимит по умолчанию"
            if limit is None else f"Лимит: {limit} кр./день"
        )
        await message.reply_text(
            f"✅ {note}.\n\n{card_text}", reply_markup=kb, parse_mode="HTML"
        )
