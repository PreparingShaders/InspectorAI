import pytest
from unittest.mock import AsyncMock, MagicMock

from streaming import StreamingResponder, split_text
from telegram.error import BadRequest


def test_split_text():
    assert split_text("abc", limit=10) == ["abc"]
    parts = split_text("a\nb\nc", limit=3)
    assert "".join(p.replace("\n", "") for p in parts) == "abc"
    long = "x" * 25
    parts = split_text(long, limit=10)
    assert all(len(p) <= 10 for p in parts)
    assert "".join(parts) == long


@pytest.mark.asyncio
async def test_streaming_responder_edits_message():
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=99))
    bot.edit_message_text = AsyncMock()
    responder = StreamingResponder(bot, chat_id=1, throttle_interval=0, min_chars_delta=1)
    await responder.start()
    assert responder.message_id == 99
    await responder.add_text("Привет ")
    await responder.add_text("мир")
    assert bot.edit_message_text.await_count >= 1
    ids = await responder.finalize("<b>Привет мир</b>")
    assert ids == [99]
    final_call = bot.edit_message_text.call_args_list[-1]
    assert final_call.kwargs.get("parse_mode") == "HTML"


@pytest.mark.asyncio
async def test_streaming_responder_ignores_not_modified():
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=5))
    bot.edit_message_text = AsyncMock()
    responder = StreamingResponder(bot, chat_id=1, message_id=5, throttle_interval=0, min_chars_delta=1)
    await responder.start()
    calls = {"n": 0}

    def flaky_edit(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BadRequest("Message is not modified")

    bot.edit_message_text.side_effect = flaky_edit
    await responder.add_text("abc")
    await responder.add_text("def")
    ids = await responder.finalize("abcdef")
    assert ids == [5]


@pytest.mark.asyncio
async def test_streaming_responder_draft_clears_after_final_message():
    events = []
    bot = MagicMock()

    async def send_message(**kwargs):
        events.append(("final", kwargs["text"]))
        return MagicMock(message_id=3)

    async def send_message_draft(**kwargs):
        events.append(("draft", kwargs.get("text")))
        return True

    bot.send_message = AsyncMock(side_effect=send_message)
    bot.send_message_draft = AsyncMock(side_effect=send_message_draft)
    responder = StreamingResponder(
        bot, chat_id=1, use_draft=True, draft_id=42,
        throttle_interval=0, min_chars_delta=1,
    )
    await responder.start()
    await responder.add_text("Привет")
    ids = await responder.finalize("<b>Привет</b>")

    assert ids == [3]
    assert events[0] == ("draft", "⚡️ Думаю...")
    assert events[-2] == ("final", "<b>Привет</b>")
    assert events[-1] == ("draft", "")
