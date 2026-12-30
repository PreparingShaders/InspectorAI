from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
from handlers.pro_handlers import pro_request_command

ADMIN_ID = config.ALLOWED_USER_IDS[0]
USER_ID = 555000333


def _update(user_id: int, username: str | None = "vasya",
            chat_type: str = "private"):
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(
            id=user_id, username=username, first_name="Вася"
        ),
        effective_message=message,
        effective_chat=SimpleNamespace(type=chat_type),
    )
    return update, message


def _context():
    bot = SimpleNamespace(send_message=AsyncMock())
    return SimpleNamespace(bot=bot), bot


def test_main_keyboard_has_single_menu_button_for_all_roles(monkeypatch):
    from handlers.base import get_main_keyboard
    from handlers.menu_handlers import main_menu_view

    def labels(kb):
        return [btn.text for row in kb.keyboard for btn in row]

    for is_admin, is_pro in ((False, False), (False, True), (True, False)):
        assert labels(get_main_keyboard(is_admin=is_admin, is_pro=is_pro)) == ["📋 Меню"]

    def callbacks(kb):
        return [btn.callback_data for row in kb.inline_keyboard for btn in row]

    regular = callbacks(main_menu_view(USER_ID)[1])
    assert "menu:pro" in regular and "menu:status" in regular
    assert "menu:admin" not in regular
    assert "menu:tts" not in regular
    admin_cb = callbacks(main_menu_view(ADMIN_ID)[1])
    assert "menu:admin" in admin_cb and "menu:pro" not in admin_cb
    # Озвучка выключена глобально, поэтому пункта меню нет даже у админа.
    assert "menu:tts" not in admin_cb
    monkeypatch.setattr(config, "TTS_ENABLED", True)
    admin_cb_enabled = callbacks(main_menu_view(ADMIN_ID)[1])
    assert "menu:tts" in admin_cb_enabled


def test_pro_request_lifecycle_and_role_change_clears_it():
    access.ensure_user(USER_ID)
    assert access.create_pro_request(USER_ID)
    assert access.has_pro_request(USER_ID)
    assert access.count_pro_requests() == 1
    # Повторная заявка не создаётся.
    assert not access.create_pro_request(USER_ID)

    # Выдача роли закрывает заявку.
    assert access.set_role(USER_ID, "pro")
    assert not access.has_pro_request(USER_ID)
    assert access.count_pro_requests() == 0


def test_blocking_and_removing_clear_pro_request():
    access.ensure_user(USER_ID)
    assert access.create_pro_request(USER_ID)
    access.set_blocked(USER_ID, True)
    assert not access.has_pro_request(USER_ID)

    access.set_blocked(USER_ID, False)
    assert access.create_pro_request(USER_ID)
    access.remove_user(USER_ID)
    assert not access.has_pro_request(USER_ID)


@pytest.mark.asyncio
async def test_pro_command_sends_request_to_admins_with_buttons():
    access.ensure_user(USER_ID, username="vasya", first_name="Вася")
    update, message = _update(USER_ID)
    context, bot = _context()

    await pro_request_command(update, context)

    assert access.has_pro_request(USER_ID)
    assert "отправлена" in message.reply_text.await_args.args[0].lower()

    admin_ids = [
        u.user_id for u in access.list_users()
        if u.role == "admin" and u.status == "active"
    ]
    assert bot.send_message.await_count == len(admin_ids)
    sent_ids = {c.kwargs["chat_id"] for c in bot.send_message.await_args_list}
    assert sent_ids == set(admin_ids)

    first = bot.send_message.await_args_list[0].kwargs
    assert str(USER_ID) in first["text"] and "@vasya" in first["text"]
    callbacks = [
        btn.callback_data
        for row in first["reply_markup"].inline_keyboard
        for btn in row
    ]
    assert f"adm:role:{USER_ID}:pro" in callbacks
    assert f"adm:proreject:{USER_ID}" in callbacks

    # Повторная /pro не спамит админов.
    bot.send_message.reset_mock()
    await pro_request_command(update, context)
    bot.send_message.assert_not_awaited()
    assert "уже отправлена" in message.reply_text.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_pro_command_for_admin_pro_and_blocked():
    context, bot = _context()

    update, message = _update(ADMIN_ID)
    await pro_request_command(update, context)
    assert "администратора" in message.reply_text.await_args.args[0].lower()

    access.ensure_user(USER_ID)
    access.set_role(USER_ID, "pro")
    update, message = _update(USER_ID)
    await pro_request_command(update, context)
    assert "PRO" in message.reply_text.await_args.args[0]

    access.set_role(USER_ID, "user")
    access.set_blocked(USER_ID, True)
    update, message = _update(USER_ID)
    await pro_request_command(update, context)
    assert "заблокирован" in message.reply_text.await_args.args[0].lower()
    bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_pro_command_private_only():
    access.ensure_user(USER_ID)
    update, message = _update(USER_ID, chat_type="group")
    context, bot = _context()
    await pro_request_command(update, context)
    assert "личном чате" in message.reply_text.await_args.args[0].lower()
    assert not access.has_pro_request(USER_ID)
    bot.send_message.assert_not_awaited()
