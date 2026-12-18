from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
import usage_limits
from handlers import admin_handlers as ah

ADMIN_ID = config.ALLOWED_USER_IDS[0]
TARGET_ID = 555000222


@pytest.fixture(autouse=True)
def _clear_pending():
    ah._pending_input.clear()
    yield
    ah._pending_input.clear()


def _query(user_id: int, data: str, chat_type: str = "private"):
    return SimpleNamespace(
        from_user=SimpleNamespace(id=user_id),
        data=data,
        message=SimpleNamespace(
            chat=SimpleNamespace(type=chat_type),
            reply_text=AsyncMock(),
        ),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )


def test_panel_and_views_render_callbacks():
    text, kb = ah._panel_home_view()
    assert "Админ-панель" in text
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "adm:users:0" in callbacks and "adm:add" in callbacks

    text, kb = ah._users_view(0)
    assert f"{ADMIN_ID}" in " ".join(
        btn.callback_data for row in kb.inline_keyboard for btn in row
    )

    text, kb = ah._user_card_view(TARGET_ID)
    assert "не найден" in text


@pytest.mark.asyncio
async def test_callback_block_unblock_remove_and_purge():
    access.add_user(TARGET_ID, username="target")
    usage_limits.today_str()  # прогреваем схему
    ticket = await usage_limits.begin(TARGET_ID, "chat", skip_cooldown=True)
    await ticket.commit()

    # Карточка пользователя
    q = _query(ADMIN_ID, f"adm:u:{TARGET_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    q.edit_message_text.assert_awaited()
    assert "@target" in q.edit_message_text.await_args.args[0]

    # Блокировка / разблокировка / удаление
    for action, expected in (
        ("block", "blocked"),
        ("unblock", "active"),
        ("remove", "removed"),
    ):
        q = _query(ADMIN_ID, f"adm:{action}:{TARGET_ID}")
        await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
        assert access.get_user(TARGET_ID).status == expected

    # Полное удаление
    q = _query(ADMIN_ID, f"adm:purge_yes:{TARGET_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    assert access.get_user(TARGET_ID) is None
    assert usage_limits.get_user_used(TARGET_ID) == (0, 0)


@pytest.mark.asyncio
async def test_pending_add_and_limit_input():
    context = SimpleNamespace(bot=SimpleNamespace(get_chat=AsyncMock(side_effect=Exception("no"))))

    # «Добавить» -> ввод ID
    q = _query(ADMIN_ID, "adm:add")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert ah._pending_input[ADMIN_ID]["action"] == "add"

    message = SimpleNamespace(text=str(TARGET_ID), reply_text=AsyncMock())
    update = SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=ADMIN_ID),
    )
    await ah.admin_input_handler(update, context)
    assert access.is_authorized(TARGET_ID)
    assert ADMIN_ID not in ah._pending_input
    assert "добавлен" in message.reply_text.await_args.args[0]

    # «Лимит» -> ввод числа, затем default
    q = _query(ADMIN_ID, f"adm:limit:{TARGET_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    message = SimpleNamespace(text="15", reply_text=AsyncMock())
    await ah.admin_input_handler(
        SimpleNamespace(message=message, effective_user=SimpleNamespace(id=ADMIN_ID)), context
    )
    assert access.get_user(TARGET_ID).daily_limit == 15

    q = _query(ADMIN_ID, f"adm:limit:{TARGET_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    message = SimpleNamespace(text="default", reply_text=AsyncMock())
    await ah.admin_input_handler(
        SimpleNamespace(message=message, effective_user=SimpleNamespace(id=ADMIN_ID)), context
    )
    assert access.get_user(TARGET_ID).daily_limit is None


@pytest.mark.asyncio
async def test_role_change_notifies_target_and_updates_keyboard():
    access.add_user(TARGET_ID, username="target")
    access.set_role(TARGET_ID, "admin")
    bot = SimpleNamespace(send_message=AsyncMock())
    context = SimpleNamespace(bot=bot)

    # Понижаем админа -> меню без раздела админ-панели, появляется заявка PRO.
    q = _query(ADMIN_ID, f"adm:role:{TARGET_ID}:user")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert not access.is_admin(TARGET_ID)
    sent = bot.send_message.await_args
    assert sent.kwargs["chat_id"] == TARGET_ID
    kb = sent.kwargs["reply_markup"]
    assert [btn.text for row in kb.keyboard for btn in row] == ["📋 Меню"]
    from handlers.menu_handlers import main_menu_view

    menu_cb = [btn.callback_data for row in main_menu_view(TARGET_ID)[1].inline_keyboard for btn in row]
    assert "menu:admin" not in menu_cb and "menu:pro" in menu_cb

    # Пониженный не может вернуть права через панель/команду.
    q = _query(TARGET_ID, f"adm:role:{TARGET_ID}:admin")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert not access.is_admin(TARGET_ID)
    q.edit_message_text.assert_not_awaited()

    # Возвращаем админа -> в меню снова есть админ-панель.
    bot.send_message.reset_mock()
    q = _query(ADMIN_ID, f"adm:role:{TARGET_ID}:admin")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert access.is_admin(TARGET_ID)
    kb = bot.send_message.await_args.kwargs["reply_markup"]
    assert [btn.text for row in kb.keyboard for btn in row] == ["📋 Меню"]
    menu_cb = [btn.callback_data for row in main_menu_view(TARGET_ID)[1].inline_keyboard for btn in row]
    assert "menu:admin" in menu_cb


@pytest.mark.asyncio
async def test_pro_role_assignment_and_no_user_management():
    access.add_user(TARGET_ID, username="target")
    bot = SimpleNamespace(send_message=AsyncMock())
    context = SimpleNamespace(bot=bot)

    # Админ выдаёт PRO по заявке — заявка закрывается.
    assert access.create_pro_request(TARGET_ID)
    q = _query(ADMIN_ID, f"adm:role:{TARGET_ID}:pro")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert access.is_pro(TARGET_ID)
    assert not access.has_pro_request(TARGET_ID)
    assert not access.is_admin(TARGET_ID)
    sent = bot.send_message.await_args
    assert sent.kwargs["chat_id"] == TARGET_ID
    assert "PRO" in sent.kwargs["text"]
    labels = [btn.text for row in sent.kwargs["reply_markup"].keyboard for btn in row]
    assert labels == ["📋 Меню"]
    from handlers.menu_handlers import main_menu_view

    menu_cb = [btn.callback_data for row in main_menu_view(TARGET_ID)[1].inline_keyboard for btn in row]
    assert "menu:admin" not in menu_cb and "menu:pro" not in menu_cb

    # Карточка показывает PRO и безлимит.
    text, kb = ah._user_card_view(TARGET_ID)
    assert "PRO" in text and "∞" in text
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert f"adm:role:{TARGET_ID}:admin" in callbacks
    assert f"adm:role:{TARGET_ID}:user" in callbacks

    # PRO не может редактировать пользователей, в т.ч. выдать админа себе.
    q = _query(TARGET_ID, f"adm:role:{TARGET_ID}:admin")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert not access.is_admin(TARGET_ID)
    q.edit_message_text.assert_not_awaited()
    assert q.answer.await_args.kwargs.get("show_alert") is True

    # Отключение PRO уведомляет и убирает безлимит.
    bot.send_message.reset_mock()
    q = _query(ADMIN_ID, f"adm:role:{TARGET_ID}:user")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)
    assert not access.is_pro(TARGET_ID)
    assert "PRO" in bot.send_message.await_args.kwargs["text"]
    assert usage_limits.get_user_limit(TARGET_ID) == config.DAILY_CREDIT_LIMIT


@pytest.mark.asyncio
async def test_pro_request_reject_callback():
    access.ensure_user(TARGET_ID, username="target")
    assert access.create_pro_request(TARGET_ID)
    bot = SimpleNamespace(send_message=AsyncMock())
    context = SimpleNamespace(bot=bot)

    q = _query(ADMIN_ID, f"adm:proreject:{TARGET_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), context)

    assert not access.has_pro_request(TARGET_ID)
    assert "отклонена" in q.edit_message_text.await_args.args[0].lower()
    sent = bot.send_message.await_args
    assert sent.kwargs["chat_id"] == TARGET_ID
    assert "отклонена" in sent.kwargs["text"].lower()


@pytest.mark.asyncio
async def test_non_admin_and_self_protection():
    q = _query(TARGET_ID, "adm:home")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    q.edit_message_text.assert_not_awaited()
    assert q.answer.await_args.kwargs.get("show_alert") is True

    q = _query(ADMIN_ID, f"adm:purge_yes:{ADMIN_ID}")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    q.edit_message_text.assert_not_awaited()
    assert access.is_admin(ADMIN_ID)

    q = _query(ADMIN_ID, f"adm:role:{ADMIN_ID}:user")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    assert access.is_admin(ADMIN_ID)

    # Кнопки панели не работают в группах.
    q = _query(ADMIN_ID, "adm:home", chat_type="group")
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    q.edit_message_text.assert_not_awaited()
