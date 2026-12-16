import html
import logging
import re
from decimal import Decimal

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, error
from telegram.ext import ContextTypes

from finance import (
    register_user,
    apply_expense,
    get_detailed_report,
    get_all_users_except,
    settle_debt,
    get_debts_for_user,
    get_history,
    undo_last,
    create_draft,
    get_draft,
    get_active_draft,
    update_draft,
    delete_draft,
    claim_draft,
    parse_amount,
    format_rubles,
)
from config import TRIGGERS, FINANCE_WORDS

CANCEL_WORDS = ("отмена", "отменить", "cancel")


def _kopecks_to_rubles(kopecks: int) -> Decimal:
    return Decimal(kopecks) / Decimal(100)


async def _safe_answer(query, text: str | None = None, show_alert: bool = False):
    try:
        await query.answer(text=text, show_alert=show_alert)
    except error.BadRequest:
        pass


async def send_participant_selector(update: Update, context: ContextTypes.DEFAULT_TYPE,
                                    token: str, chat_id, payer_id, amount_kopecks: int):
    draft = get_draft(token)
    if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(payer_id):
        return
    selected = draft["participants"]
    all_known_users = get_all_users_except(chat_id, payer_id)
    keyboard = []

    for uid, name in all_known_users.items():
        try:
            member = await context.bot.get_chat_member(chat_id, int(uid))
            if member.status not in ['left', 'kicked']:
                label = f"✅ {name}" if uid in selected else name
                keyboard.append([InlineKeyboardButton(label, callback_data=f"f_toggle:{token}:{uid}")])
        except error.BadRequest as e:
            if "participant_id_invalid" in str(e).lower():
                continue
            logging.error(f"Ошибка проверки юзера {uid} в чате {chat_id}: {e}")
        except Exception as e:
            logging.error(f"Неожиданная ошибка проверки юзера {uid}: {e}")
            continue

    amount_text = format_rubles(amount_kopecks)
    if not keyboard:
        text = f"💰 <b>Сумма: {amount_text} р.</b>\n\n❌ В базе нет других участников этой группы."
        keyboard.append([InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}")])
    else:
        text = f"💰 <b>Сумма: {amount_text} р.</b>\n\nВыбери тех, кто скидывается:"
        keyboard.append([
            InlineKeyboardButton("🚀 РАССЧИТАТЬ", callback_data=f"f_confirm:{token}"),
            InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}"),
        ])

    reply_markup = InlineKeyboardMarkup(keyboard)
    try:
        if update.callback_query:
            await update.callback_query.edit_message_text(text, reply_markup=reply_markup, parse_mode="HTML")
        else:
            await update.message.reply_text(text, reply_markup=reply_markup, parse_mode="HTML")
    except Exception as e:
        logging.error(f"Ошибка отправки кнопок выбора участников: {e}")


async def handle_group_finance(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> bool:
    """
    Handles finance-related messages in a group chat.
    Returns True if the message was handled, False otherwise.
    """
    message = update.message
    if not message:
        return False
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    register_user(chat_id, user_id, update.effective_user.first_name)

    text = text or ""
    text_lower = text.lower()
    draft = get_active_draft(chat_id, user_id)

    # ─── Ожидание суммы / возврата ───────────────────────────
    if draft and draft["kind"] in ('await_amount', 'await_payback'):
        if text_lower.strip() in CANCEL_WORDS:
            delete_draft(draft["token"])
            await message.reply_text("❌ Отменено.")
            return True
        amount_kop = parse_amount(text)
        if amount_kop is not None:
            if draft["kind"] == 'await_amount':
                update_draft(draft["token"], kind='select_participants', amount_kopecks=amount_kop, participants=[])
                await send_participant_selector(update, context, draft["token"], chat_id, user_id, amount_kop)
            else:
                creditor_id = draft["creditor_id"]
                success, response_text = settle_debt(
                    chat_id, user_id, creditor_id, _kopecks_to_rubles(amount_kop)
                )
                if success:
                    delete_draft(draft["token"])
                    await message.reply_text(response_text, parse_mode="HTML")
                else:
                    await message.reply_text(f"❌ {response_text}\nПопробуй еще раз или напиши 'отмена'.", parse_mode="HTML")
            return True
        # Если в сообщении нет числа — пробуем обработать как обычную команду ниже

    # ─── Триггерная логика ───────────────────────────────────
    trigger_pattern = rf"^({'|'.join(map(re.escape, TRIGGERS))})\b"
    if not re.search(trigger_pattern, text_lower):
        return False

    user_query = re.sub(trigger_pattern, '', text, flags=re.IGNORECASE).strip().lstrip(',. ')
    query_lower = user_query.lower()

    if any(w in query_lower for w in ["баланс", "задолжность", "кто кому"]):
        await message.reply_text(get_detailed_report(chat_id), parse_mode="HTML")
        return True

    if any(w in query_lower for w in ["история", "журнал", "операции"]):
        await message.reply_text(get_history(chat_id), parse_mode="HTML")
        return True

    if any(w in query_lower for w in ["отмени последнее", "отмена операции", "откат"]):
        ok, msg = undo_last(chat_id, user_id)
        await message.reply_text(msg, parse_mode="HTML")
        return True

    if any(word in query_lower for word in FINANCE_WORDS):
        create_draft(chat_id, user_id, 'await_amount')
        await message.reply_text("💵 <b>Введите сумму расхода:</b> (или напиши 'отмена')", parse_mode="HTML")
        return True

    if any(w in query_lower for w in ["час расплаты", "вернуть долг", "отдать долг", 'ланистеры платят долги']):
        debts = get_debts_for_user(chat_id, user_id)
        if not debts:
            await message.reply_text("✨ Ты никому ничего не должен.")
            return True

        if len(debts) == 1:
            creditor_id = next(iter(debts.keys()))
            token = create_draft(chat_id, user_id, 'await_payback', creditor_id=creditor_id)
            names = get_all_users_except(chat_id, user_id)
            creditor_name = names.get(creditor_id, "Друг")
            await message.reply_text(
                f"💰 Сколько возвращаем для <b>{html.escape(creditor_name)}</b>? (или напиши 'отмена')",
                parse_mode="HTML",
            )
            # токен уже сохранён в БД; при вводе суммы найдём активный черновик
            _ = token
        else:
            token = create_draft(chat_id, user_id, 'select_creditor')
            names = get_all_users_except(chat_id, user_id)
            keyboard = []
            for c_id, amount_kop in debts.items():
                c_name = names.get(c_id, "Unknown")
                keyboard.append([
                    InlineKeyboardButton(
                        f"{c_name} (долг: {format_rubles(amount_kop)} р.)",
                        callback_data=f"pay_select:{token}:{c_id}",
                    )
                ])
            keyboard.append([InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}")])
            await message.reply_text("Кому именно ты возвращаешь долг?", reply_markup=InlineKeyboardMarkup(keyboard))
        return True

    return False


async def handle_finance_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """
    Handles finance-related callback queries.
    Returns True if the callback was handled, False otherwise.
    """
    query = update.callback_query
    data = query.data or ""
    user_id = query.from_user.id
    chat_id = update.effective_chat.id

    if data.startswith("f_toggle:"):
        parts = data.split(":")
        if len(parts) != 3:
            return True
        token, uid = parts[1], parts[2]
        draft = get_draft(token)
        if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id):
            await _safe_answer(query, "Эта кнопка устарела или принадлежит другому пользователю.", show_alert=True)
            return True
        participants = list(draft["participants"])
        if uid in participants:
            participants.remove(uid)
        else:
            participants.append(uid)
        update_draft(token, participants=participants)
        await send_participant_selector(update, context, token, chat_id, user_id, draft["amount_kopecks"])
        return True

    if data.startswith("pay_select:"):
        parts = data.split(":")
        if len(parts) != 3:
            return True
        token, creditor_id = parts[1], parts[2]
        draft = get_draft(token)
        if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id):
            await _safe_answer(query, "Эта кнопка устарела.", show_alert=True)
            return True
        update_draft(token, kind='await_payback', creditor_id=creditor_id)
        names = get_all_users_except(chat_id, user_id)
        creditor_name = names.get(creditor_id, "Друг")
        await query.edit_message_text(
            f"💰 Сколько возвращаем для <b>{html.escape(creditor_name)}</b>? (или напиши 'отмена')",
            parse_mode="HTML",
        )
        return True

    if data.startswith("f_confirm:"):
        token = data.split(":", 1)[1]
        pending = get_draft(token)
        if not pending or pending["chat_id"] != str(chat_id) or pending["owner_id"] != str(user_id):
            await _safe_answer(query, "Расчёт уже устарел или был подтверждён.", show_alert=True)
            return True
        if not pending["participants"]:
            await _safe_answer(query, "Выбери хотя бы одного!", show_alert=True)
            return True
        draft = claim_draft(token, chat_id, user_id)
        if not draft:
            await _safe_answer(query, "Расчёт уже устарел или был подтверждён.", show_alert=True)
            return True
        participants = draft["participants"]
        try:
            result = apply_expense(
                chat_id, user_id, participants, _kopecks_to_rubles(draft["amount_kopecks"]),
                idempotency_key=f"draft:{token}",
            )
        except ValueError as e:
            await query.edit_message_text(f"❌ {html.escape(str(e))}", parse_mode="HTML")
            return True
        shares = result.get("shares", {})
        share_text = format_rubles(result.get("share_kopecks", 0))
        names = get_all_users_except(chat_id, user_id)
        details = []
        for uid, kop in shares.items():
            if str(uid) == str(user_id):
                uname = "Ты"
            else:
                uname = html.escape(names.get(str(uid), str(uid)))
            details.append(f"• {uname}: <code>{format_rubles(kop)}</code> р.")
        await query.edit_message_text(
            f"✅ Записано! Всего <code>{format_rubles(result.get('total_kopecks', 0))}</code> р.\n"
            f"Доли (ориентир по {share_text} р.):\n" + "\n".join(details),
            parse_mode="HTML",
        )
        return True

    if data.startswith("f_cancel:"):
        token = data.split(":", 1)[1]
        draft = get_draft(token)
        if draft and (draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id)):
            await _safe_answer(query, "Эта кнопка принадлежит другому пользователю.", show_alert=True)
            return True
        delete_draft(token)
        await query.edit_message_text("❌ Расчет отменен.")
        return True

    return False
