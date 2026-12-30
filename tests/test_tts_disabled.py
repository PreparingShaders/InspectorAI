"""Озвучка ответов глобально отключена (TTS_ENABLED=0): меню, /tts и фоновые задачи недоступны."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
import llm_service
import tts_service
import usage_limits
from handlers import state as state_handlers
from handlers import tts_handlers as th
from handlers.help_handler import build_help_text
from handlers.menu_handlers import main_menu_view

USER_ID = 901101


@pytest.fixture(autouse=True)
def _tts_off(monkeypatch):
    monkeypatch.setattr(config, "TTS_ENABLED", False)
    state_handlers.user_voice_replies.clear()
    state_handlers.user_tts_voice.clear()
    yield
    state_handlers.user_voice_replies.clear()
    state_handlers.user_tts_voice.clear()


def test_tts_is_disabled_globally_by_default():
    assert config.TTS_ENABLED is False
    admin_id = config.ALLOWED_USER_IDS[0]
    assert state_handlers.can_use_tts(admin_id) is False
    state_handlers.user_voice_replies[admin_id] = True  # старый флаг из памяти
    assert state_handlers.get_voice_replies(admin_id) is False
    with pytest.raises(PermissionError):
        state_handlers.set_voice_replies(admin_id, True)


def test_disabled_tts_hidden_from_menu_and_admin_help():
    admin_id = config.ALLOWED_USER_IDS[0]
    text, kb = main_menu_view(admin_id)
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "menu:tts" not in callbacks
    assert "Озвучка ответов" not in text

    admin_help = build_help_text(is_admin=True)
    assert "/tts" not in admin_help
    assert "Озвучка ответов" not in admin_help


@pytest.mark.asyncio
async def test_tts_command_and_callbacks_report_disabled():
    admin_id = config.ALLOWED_USER_IDS[0]
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=admin_id),
        effective_message=message,
        callback_query=None,
    )
    await th.show_tts_settings(update, SimpleNamespace())
    message.reply_text.assert_awaited_once()
    assert "отключена" in message.reply_text.await_args.args[0]

    q = SimpleNamespace(
        from_user=SimpleNamespace(id=admin_id),
        data="tts:toggle",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    assert await th.handle_tts_callback(SimpleNamespace(callback_query=q), SimpleNamespace()) is True
    q.answer.assert_awaited_once()
    assert q.answer.await_args.kwargs.get("show_alert") is True
    assert "отключена" in q.answer.await_args.args[0]
    q.edit_message_text.assert_not_awaited()
    assert state_handlers.get_voice_replies(admin_id) is False


@pytest.mark.asyncio
async def test_disabled_tts_does_not_schedule_voice_even_with_stale_flag(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.user_voice_replies[USER_ID] = True
    context = SimpleNamespace(
        bot=SimpleNamespace(send_voice=AsyncMock(), send_message=AsyncMock()),
    )
    assert tts_service.schedule_voice_reply(
        SimpleNamespace(effective_user=SimpleNamespace(id=USER_ID),
                        effective_chat=SimpleNamespace(id=777)),
        context, "Привет",
    ) is None
    assert not tts_service._background_tasks
    assert await tts_service.maybe_send_voice_reply(
        SimpleNamespace(effective_user=SimpleNamespace(id=USER_ID),
                        effective_chat=SimpleNamespace(id=777)),
        context, "Привет",
    ) is False
    context.bot.send_voice.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_llm_does_not_send_voice_when_tts_disabled(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.user_voice_replies[USER_ID] = True
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(
        llm_service, "_try_complete", AsyncMock(return_value="Ответ бота"),
    )
    send_voice = AsyncMock()
    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=1)),
            edit_message_text=AsyncMock(),
            send_voice=send_voice,
        ),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=USER_ID),
        effective_chat=SimpleNamespace(id=777, type="private"),
        effective_message=None,
    )
    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")
    await asyncio.sleep(0)
    assert reply == "Ответ бота"
    send_voice.assert_not_awaited()
    assert usage_limits.get_user_used(USER_ID) == (config.CREDIT_COSTS["chat"], 1)
