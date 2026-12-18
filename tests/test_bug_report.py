from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
from handlers import bug_handlers
from handlers.menu_handlers import main_menu_view


def _make_update(user_id=777, text=None, args=None):
    message = SimpleNamespace(
        text=text,
        caption=None,
        reply_to_message=None,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, first_name="Тестер", username="tester"),
        effective_chat=SimpleNamespace(id=user_id, type="private", title=None),
        effective_message=message,
        message=message,
    )
    context = SimpleNamespace(
        args=list(args or []),
        bot=SimpleNamespace(send_message=AsyncMock()),
    )
    return update, context


@pytest.mark.asyncio
async def test_bug_command_with_description_notifies_admins_with_context():
    bug_handlers._pending_bug.clear()
    user_id = 777001
    access.ensure_user(user_id, username="tester", first_name="Тестер")
    update, context = _make_update(user_id=user_id, args=["Не", "работает", "кнопка"])

    await bug_handlers.bug_command(update, context)

    assert context.bot.send_message.await_count >= 1
    calls = context.bot.send_message.await_args_list
    sent_to = {call.kwargs["chat_id"] for call in calls}
    assert config.ALLOWED_USER_IDS[0] in sent_to
    report = next(call.kwargs["text"] for call in calls if call.kwargs["chat_id"] == config.ALLOWED_USER_IDS[0])
    assert "Тестер" in report
    assert str(user_id) in report
    assert "Не работает кнопка" in report
    assert "авто" in report
    update.message.reply_text.assert_awaited_once()
    assert "отправлено" in update.message.reply_text.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_bug_command_waits_for_next_message_and_forwards_it():
    bug_handlers._pending_bug.clear()
    user_id = 777002
    access.ensure_user(user_id, username="tester", first_name="Тестер")
    update, context = _make_update(user_id=user_id)

    await bug_handlers.bug_command(update, context)
    context.bot.send_message.reset_mock()
    update.message.reply_text.reset_mock()

    assert await bug_handlers.handle_bug_text(update, context, "кнопка не нажимается") is True
    assert context.bot.send_message.await_count >= 1
    assert "кнопка не нажимается" in context.bot.send_message.await_args_list[0].kwargs["text"]
    assert await bug_handlers.handle_bug_text(update, context, "просто текст") is False


def test_main_menu_has_bug_report_button():
    callbacks = [
        btn.callback_data
        for row in main_menu_view(config.ALLOWED_USER_IDS[0])[1].inline_keyboard
        for btn in row
    ]
    assert "menu:bug" in callbacks
