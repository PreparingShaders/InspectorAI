from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import config
from handlers.help_handler import build_help_text, help_command


def test_help_contains_commands_and_triggers():
    text = build_help_text()
    for cmd in ("/start", "/help", "/model", "/profile", "/cancel"):
        assert cmd in text
    # Озвучка — экспериментальная админская фича, обычным пользователям не показывается.
    assert "/tts" not in text
    assert "Озвучка ответов" not in text
    assert config.TRIGGERS[0] in text
    assert config.FINANCE_WORDS[0] in text
    assert config.NUTRITION_TRIGGERS[0] in text
    assert "баланс" in text and "история" in text and "вернуть долг" in text
    assert "голосов" in text.lower()


def test_help_pro_section(monkeypatch):
    plain = build_help_text()
    assert "/pro" in plain
    pro = build_help_text(is_pro=True)
    assert "Подписка PRO" in pro and "безлимит" in pro.lower()
    admin = build_help_text(is_admin=True, is_pro=True)
    assert "pro" in admin
    # Озвучка выключена глобально — админу она тоже не рекламируется.
    assert "/tts" not in admin
    monkeypatch.setattr(config, "TTS_ENABLED", True)
    admin_enabled = build_help_text(is_admin=True, is_pro=True)
    assert "/tts" in admin_enabled and "Озвучка ответов" in admin_enabled


@pytest.mark.asyncio
async def test_help_command_replies_html():
    message = SimpleNamespace(message_thread_id=None, reply_text=AsyncMock())
    update = SimpleNamespace(effective_message=message)
    await help_command(update, SimpleNamespace())
    message.reply_text.assert_awaited_once()
    kwargs = message.reply_text.await_args.kwargs
    assert kwargs["parse_mode"] == "HTML"
    assert "/help" in message.reply_text.await_args.args[0]
