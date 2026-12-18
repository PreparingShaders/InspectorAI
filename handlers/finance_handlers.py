import html
import logging
import re
from decimal import Decimal

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, error
from telegram.ext import ContextTypes

from finance import (
    register_user,
    apply_expense,
    apply_loan,
    get_detailed_report,
    get_balances,
    get_all_users_except,
    get_user_names,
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
    parse_share_input,
    format_rubles,
)
from config import TRIGGERS, FINANCE_WORDS

CANCEL_WORDS = ("отмена", "отменить", "отмени", "cancel")
UNDO_WORDS = (
    "отмени последнее", "отменить последнее", "отмени последнюю",
    "отмена операции", "откат", "undo",
)


def _kopecks_to_rubles(kopecks: int) -> Decimal:
    return Decimal(kopecks) / Decimal(100)


async def _safe_answer(query, text: str | None = None, show_alert: bool = False):
    try:
        await query.answer(text=text, show_alert=show_alert)
    except error.BadRequest:
        pass


def _custom_shares_valid(draft: dict, payer_id, amount_kopecks: int) -> bool:
    if draft.get("kind") != "select_participants":
        return False
    shares = draft.get("shares") or {}
    participants = draft.get("participants") or []
    if not shares or not participants:
        return False
    people = {str(payer_id)} | {str(p) for p in participants}
    try:
        return set(shares) == people and sum(int(v) for v in shares.values()) == int(amount_kopecks)
    except (TypeError, ValueError):
        return False


def _ordered_people_names(chat_id, payer_id, participants) -> list[tuple[str, str]]:
    names = get_user_names(chat_id)
    people = [str(payer_id)] + [str(p) for p in participants]
    result = []
    for uid in people:
        label = names.get(uid, str(uid))
        if uid == str(payer_id):
            label = f"{label} (вы)"
        result.append((uid, label))
    return result


def _shares_input_prompt(chat_id, payer_id, draft: dict) -> str:
    amount_text = format_rubles(draft.get("amount_kopecks") or 0)
    people = _ordered_people_names(chat_id, payer_id, draft.get("participants") or [])
    lines = [f"{i}. {html.escape(name)}" for i, (_, name) in enumerate(people, start=1)]
    return (
        "✏️ <b>Свои доли</b>\n\n"
        f"💰 Сумма: <b>{amount_text} ₽</b>\n"
        "Участники по порядку:\n" + "\n".join(lines) + "\n\n"
        "Отправь одним сообщением:\n"
        "• <b>суммы в рублях</b> через пробел — например, <code>500 700 300</code> "
        f"(в сумме должно быть {amount_text} ₽);\n"
        "• или <b>веса</b> через двоеточие — например, <code>1:2:1</code> "
        "(разделю пропорционально).\n\n"
        "Напиши «отмена», чтобы прервать."
    )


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
    is_loan = draft["kind"] == "select_loan"
    has_custom_shares = _custom_shares_valid(draft, payer_id, amount_kopecks)
    if not keyboard:
        if is_loan:
            text = (f"💰 <b>Сумма: {amount_text} ₽</b>\n\n"
                    "❌ В базе нет других участников этой группы.")
        else:
            text = f"💰 <b>Сумма: {amount_text} ₽</b>\n\n❌ В базе нет других участников этой группы."
        keyboard.append([InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}")])
    elif is_loan:
        text = (f"💰 <b>Сумма: {amount_text} ₽</b>\n\n"
                "💸 <b>В долг без деления</b>\n"
                "Выбери одного человека — он будет должен всю сумму:")
        keyboard.append([
            InlineKeyboardButton("🚀 ЗАПИСАТЬ ДОЛГ", callback_data=f"f_confirm:{token}"),
        ])
        keyboard.append([
            InlineKeyboardButton("⚖️ Поделить поровну", callback_data=f"f_mode:{token}:split"),
            InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}"),
        ])
    elif has_custom_shares:
        people = _ordered_people_names(chat_id, payer_id, selected)
        share_lines = [
            f"• {html.escape(name)} — <code>{format_rubles(draft['shares'][uid])} ₽</code>"
            for uid, name in people
        ]
        text = (f"💰 <b>Сумма: {amount_text} ₽</b>\n\n"
                "👥 <b>Свои доли:</b>\n" + "\n".join(share_lines) + "\n\n"
                "Проверь доли и нажми «Рассчитать».")
        keyboard.append([
            InlineKeyboardButton("✏️ Изменить доли", callback_data=f"f_custom:{token}"),
            InlineKeyboardButton("⚖️ Поровну", callback_data=f"f_even:{token}"),
        ])
        keyboard.append([
            InlineKeyboardButton("🚀 РАССЧИТАТЬ", callback_data=f"f_confirm:{token}"),
            InlineKeyboardButton("💸 В долг", callback_data=f"f_mode:{token}:loan"),
        ])
        keyboard.append([InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}")])
    else:
        text = (f"💰 <b>Сумма: {amount_text} ₽</b>\n\n"
                "Выбери тех, кто скидывается (сумма делится поровну с тобой).\n"
                "Нужны неравные доли? Выбери участников и нажми «✏️ Свои доли».")
        keyboard.append([InlineKeyboardButton("✏️ Свои доли", callback_data=f"f_custom:{token}")])
        keyboard.append([
            InlineKeyboardButton("🚀 РАССЧИТАТЬ", callback_data=f"f_confirm:{token}"),
            InlineKeyboardButton("💸 В долг", callback_data=f"f_mode:{token}:loan"),
        ])
        keyboard.append([InlineKeyboardButton("❌ ОТМЕНА", callback_data=f"f_cancel:{token}")])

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
    if draft and draft["kind"] in ('await_amount', 'await_loan_amount', 'await_payback'):
        if text_lower.strip() in CANCEL_WORDS:
            delete_draft(draft["token"])
            await message.reply_text("❌ Отменено.")
            return True
        amount_kop = parse_amount(text)
        if amount_kop is not None:
            if draft["kind"] == 'await_amount':
                update_draft(draft["token"], kind='select_participants', amount_kopecks=amount_kop, participants=[])
                await send_participant_selector(update, context, draft["token"], chat_id, user_id, amount_kop)
            elif draft["kind"] == 'await_loan_amount':
                update_draft(draft["token"], kind='select_loan', amount_kopecks=amount_kop, participants=[])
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

    # ─── Ожидание своих долей ────────────────────────────────
    if draft and draft["kind"] == 'await_shares':
        if text_lower.strip() in CANCEL_WORDS:
            delete_draft(draft["token"])
            await message.reply_text("❌ Отменено.")
            return True
        if not draft["participants"] or draft["amount_kopecks"] is None:
            delete_draft(draft["token"])
            await message.reply_text("❌ Черновик устарел. Начни расчёт заново.")
            return True
        people = _ordered_people_names(chat_id, user_id, draft["participants"])
        try:
            shares_list = parse_share_input(
                text, int(draft["amount_kopecks"]), len(people),
            )
        except ValueError as e:
            names_list = ", ".join(f"{i}) {html.escape(name)}" for i, (_, name) in enumerate(people, start=1))
            await message.reply_text(
                f"❌ {html.escape(str(e))}\n\n"
                f"Участники по порядку: {names_list}.\n"
                "Отправь суммы через пробел или веса через двоеточие. "
                "Например: 500 700 300 или 1:2:1. Или напиши 'отмена'.",
                parse_mode="HTML",
            )
            return True
        shares = {uid: kop for (uid, _), kop in zip(people, shares_list)}
        update_draft(draft["token"], kind='select_participants', shares=shares)
        await send_participant_selector(
            update, context, draft["token"], chat_id, user_id, draft["amount_kopecks"],
        )
        return True

    # ─── Триггерная логика ───────────────────────────────────
    trigger_pattern = rf"^({'|'.join(map(re.escape, TRIGGERS))})\b"
    if not re.search(trigger_pattern, text_lower):
        return False

    user_query = re.sub(trigger_pattern, '', text, flags=re.IGNORECASE).strip().lstrip(',. ')
    query_lower = user_query.lower()

    if (
        any(w in query_lower for w in ["баланс", "кто кому", "кто должен", "долги"])
        or re.search(r"задолж", query_lower)
    ):
        await message.reply_text(get_detailed_report(chat_id), parse_mode="HTML")
        return True

    if any(w in query_lower for w in ["история", "журнал", "операции"]):
        await message.reply_text(get_history(chat_id), parse_mode="HTML")
        return True

    if any(w in query_lower for w in UNDO_WORDS) or query_lower.strip() in ("отмени", "отменить"):
        ok, msg = undo_last(chat_id, user_id)
        await message.reply_text(msg, parse_mode="HTML")
        return True

    if "в долг" in query_lower:
        create_draft(chat_id, user_id, 'await_loan_amount')
        await message.reply_text(
            "💸 <b>Новый долг.</b> Введи сумму, которую даёшь в долг:\n"
            "(потом выберешь должника; или напиши 'отмена')",
            parse_mode="HTML",
        )
        return True

    query_norm = query_lower.replace("ё", "е")
    if any(word.replace("ё", "е") in query_norm for word in FINANCE_WORDS):
        amount_kop = parse_amount(user_query)
        if amount_kop is not None:
            # Сумма уже есть в сообщении («счёт 1500») — сразу выбираем участников.
            token = create_draft(
                chat_id, user_id, 'select_participants',
                amount_kopecks=amount_kop, participants=[],
            )
            await send_participant_selector(
                update, context, token, chat_id, user_id, amount_kop,
            )
        else:
            create_draft(chat_id, user_id, 'await_amount')
            await message.reply_text(
                "💵 <b>Введите сумму расхода:</b> (или напиши 'отмена')",
                parse_mode="HTML",
            )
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
        if draft["kind"] == "select_loan":
            participants = [] if uid in participants else [uid]
        elif uid in participants:
            participants.remove(uid)
        else:
            participants.append(uid)
        # При смене состава участников старые свои доли больше не актуальны.
        update_draft(token, participants=participants, shares={})
        await send_participant_selector(update, context, token, chat_id, user_id, draft["amount_kopecks"])
        return True

    if data.startswith("f_mode:"):
        parts = data.split(":")
        if len(parts) != 3:
            return True
        token, mode = parts[1], parts[2]
        draft = get_draft(token)
        if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id):
            await _safe_answer(query, "Эта кнопка устарела или принадлежит другому пользователю.", show_alert=True)
            return True
        if draft["kind"] not in ("select_participants", "select_loan"):
            return True
        kind = "select_loan" if mode == "loan" else "select_participants"
        participants = list(draft["participants"])
        if kind == "select_loan" and len(participants) > 1:
            participants = []
        update_draft(token, kind=kind, participants=participants, shares={})
        await send_participant_selector(update, context, token, chat_id, user_id, draft["amount_kopecks"])
        return True

    if data.startswith("f_custom:"):
        token = data.split(":", 1)[1]
        draft = get_draft(token)
        if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id):
            await _safe_answer(query, "Эта кнопка устарела или принадлежит другому пользователю.", show_alert=True)
            return True
        if draft["kind"] not in ("select_participants", "select_loan"):
            return True
        if draft["kind"] == "select_loan":
            update_draft(token, kind="select_participants", shares={})
            draft = get_draft(token) or draft
        if not draft["participants"]:
            await _safe_answer(query, "Сначала выбери хотя бы одного участника!", show_alert=True)
            return True
        update_draft(token, kind="await_shares", shares={})
        await _safe_answer(query)
        try:
            await query.edit_message_text(
                _shares_input_prompt(chat_id, user_id, draft), parse_mode="HTML",
            )
        except Exception as e:
            logging.error(f"Ошибка отправки запроса долей: {e}")
        return True

    if data.startswith("f_even:"):
        token = data.split(":", 1)[1]
        draft = get_draft(token)
        if not draft or draft["chat_id"] != str(chat_id) or draft["owner_id"] != str(user_id):
            await _safe_answer(query, "Эта кнопка устарела или принадлежит другому пользователю.", show_alert=True)
            return True
        if draft["kind"] not in ("select_participants", "select_loan"):
            return True
        update_draft(token, kind="select_participants", shares={})
        await _safe_answer(query)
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
        if pending["kind"] == "select_loan" and len(pending["participants"]) != 1:
            await _safe_answer(query, "В режиме долга выбери ровно одного человека!", show_alert=True)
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
            if draft["kind"] == "select_loan":
                result = apply_loan(
                    chat_id, user_id, participants[0], _kopecks_to_rubles(draft["amount_kopecks"]),
                    idempotency_key=f"draft:{token}",
                )
            else:
                raw_shares = draft.get("shares") or {}
                custom_shares = raw_shares if _custom_shares_valid(
                    draft, user_id, draft["amount_kopecks"],
                ) else None
                result = apply_expense(
                    chat_id, user_id, participants, _kopecks_to_rubles(draft["amount_kopecks"]),
                    idempotency_key=f"draft:{token}",
                    custom_shares=custom_shares,
                )
        except ValueError as e:
            await query.edit_message_text(f"❌ {html.escape(str(e))}", parse_mode="HTML")
            return True
        shares = result.get("shares", {})
        is_unequal = bool(result.get("unequal"))
        share_text = format_rubles(result.get("share_kopecks") or 0)
        total_text = format_rubles(result.get("total_kopecks", 0))
        names = get_user_names(chat_id)
        is_loan = result.get("mode") == "loan"

        def display_name(uid) -> str:
            return html.escape(names.get(str(uid), str(uid)))

        details = []
        for uid, kop in shares.items():
            details.append(f"• {display_name(uid)} — <code>{format_rubles(kop)} ₽</code>")

        balances = get_balances(chat_id)
        balance_lines = []
        for debtor_id in sorted(balances, key=lambda uid: display_name(uid).lower()):
            for creditor_id, kop in balances[debtor_id].items():
                if kop <= 0:
                    continue
                balance_lines.append(
                    f"• <b>{display_name(debtor_id)}</b> ➡️ <b>{display_name(creditor_id)}</b> "
                    f"— <code>{format_rubles(kop)} ₽</code>"
                )
        balance_block = "\n".join(balance_lines) if balance_lines else "✨ Все в расчёте — долгов нет!"

        payer_label = display_name(user_id)
        if is_loan:
            text = (
                "✅ <b>Долг записан!</b>\n\n"
                f"💳 <b>Дал в долг:</b> {payer_label}\n"
                f"🙋 <b>Должник:</b> {display_name(participants[0])}\n"
                f"💸 <b>Сумма:</b> <code>{total_text} ₽</code>\n\n"
                "📊 <b>Баланс после операции</b>\n"
                + balance_block
                + "\n\n<i>Ошиблись? Напиши «отмени последнее».</i>"
            )
        else:
            if is_unequal:
                shares_header = "👥 <b>Доли:</b>"
            else:
                shares_header = f"👥 <b>Доли</b> (ориентир по {share_text} ₽):"
            text = (
                "✅ <b>Расход записан!</b>\n\n"
                f"💳 <b>Плательщик:</b> {payer_label}\n"
                f"💸 <b>Сумма:</b> <code>{total_text} ₽</code>\n"
                + shares_header + "\n"
                + "\n".join(details)
                + "\n\n📊 <b>Баланс после операции</b>\n"
                + balance_block
                + "\n\n<i>Ошиблись? Напиши «отмени последнее».</i>"
            )
        await query.edit_message_text(text, parse_mode="HTML")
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
