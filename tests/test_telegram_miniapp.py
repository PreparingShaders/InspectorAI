from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config

USER_ID = 555000444


def _update(user_id: int):
    message = SimpleNamespace(reply_text=AsyncMock())
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, username="vasya", first_name="Вася"),
        effective_message=message,
        effective_chat=SimpleNamespace(type="private"),
        callback_query=None,
    ), message


def _start_context(*args):
    return SimpleNamespace(args=list(args))


def _web_app_buttons(kb):
    return [
        btn for row in kb.inline_keyboard for btn in row
        if getattr(btn, "web_app", None) is not None
    ]


def test_main_menu_has_mylofi_web_app_button():
    from handlers.menu_handlers import main_menu_view

    for user_id in (USER_ID, config.ALLOWED_USER_IDS[0]):
        _, kb = main_menu_view(user_id)
        buttons = _web_app_buttons(kb)
        assert len(buttons) == 1
        assert buttons[0].text == "🌐 Открыть MyLofi"
        assert buttons[0].web_app.url == config.MYLOFI_WEBAPP_URL


def test_main_menu_omits_web_app_button_in_group_chat():
    from handlers.menu_handlers import main_menu_view

    _, kb = main_menu_view(USER_ID, include_web_app=False)
    assert _web_app_buttons(kb) == []


@pytest.mark.asyncio
async def test_start_link_payload_replies_with_web_app_button():
    from handlers.base import start

    access.ensure_user(USER_ID, username="vasya", first_name="Вася")
    update, message = _update(USER_ID)

    await start(update, _start_context("link_ABC123"))

    message.reply_text.assert_awaited_once()
    args, kwargs = message.reply_text.await_args
    assert "привязать telegram" in args[0].lower()
    kb = kwargs["reply_markup"]
    buttons = _web_app_buttons(kb)
    assert len(buttons) == 1
    assert buttons[0].web_app.url == f"{config.MYLOFI_WEBAPP_URL}/?link_code=ABC123"


@pytest.mark.asyncio
async def test_start_invalid_link_payload_falls_back_to_menu():
    from handlers.base import start

    access.ensure_user(USER_ID, username="vasya", first_name="Вася")
    update, message = _update(USER_ID)

    await start(update, _start_context("link_!bad"))

    assert message.reply_text.await_count >= 2
    first = message.reply_text.await_args_list[0]
    assert "Меню под рукой" in first.args[0]


@pytest.mark.asyncio
async def test_start_link_payload_for_unauthorized_user_does_not_show_web_app():
    from handlers.base import start

    update, message = _update(999000111)
    await start(update, _start_context("link_ABC123"))
    assert message.reply_text.await_count == 1
    assert "reply_markup" not in message.reply_text.await_args.kwargs


@pytest.mark.asyncio
async def test_post_init_sets_chat_menu_button_web_app():
    import main

    bot = SimpleNamespace(
        set_my_commands=AsyncMock(),
        set_chat_menu_button=AsyncMock(),
    )
    application = SimpleNamespace(bot=bot)
    await main.post_init(application)

    bot.set_chat_menu_button.assert_awaited_once()
    menu_button = bot.set_chat_menu_button.await_args.kwargs["menu_button"]
    assert menu_button.text == "MyLofi"
    assert menu_button.web_app.url == config.MYLOFI_WEBAPP_URL
