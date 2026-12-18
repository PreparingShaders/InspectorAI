from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
import transcription_cache
from handlers import common_handlers
from transcription import TranscriptionResult


@pytest.fixture(autouse=True)
def clear_admin_cache():
    common_handlers._bot_admin_cache.clear()
    yield
    common_handlers._bot_admin_cache.clear()


def make_update(chat_type="supergroup", chat_id=-100, user_id=1, voice=None, audio=None,
                bot_status="administrator"):
    # В реальном боте любой написавший регистрируется в access до обработчиков.
    access.ensure_user(user_id)
    message = SimpleNamespace(
        message_id=10,
        message_thread_id=None,
        voice=voice,
        audio=audio,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        message=message,
        effective_chat=SimpleNamespace(type=chat_type, id=chat_id),
        effective_user=SimpleNamespace(id=user_id, first_name="Вася"),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(
            id=999,
            get_chat_member=AsyncMock(return_value=SimpleNamespace(status=bot_status)),
            get_file=AsyncMock(return_value=SimpleNamespace(
                download_as_bytearray=AsyncMock(return_value=bytearray(b"oggdata"))
            ))
        )
    )
    return update, context


@pytest.mark.asyncio
async def test_group_voice_transcribed_and_replied(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", set())
    monkeypatch.setattr(common_handlers, "get_transcription_service",
                        lambda: SimpleNamespace(transcribe=AsyncMock(
                            return_value=TranscriptionResult("hello <world>", "привет <мир>", "en", "gemini-2.5-flash"))))
    handle_group = AsyncMock()
    monkeypatch.setattr(common_handlers, "handle_group", handle_group)

    voice = SimpleNamespace(file_id="f1", file_unique_id="u1", duration=30, file_size=1000)
    update, context = make_update(voice=voice)
    await common_handlers.handle_voice(update, context)

    update.message.reply_text.assert_awaited_once()
    text = update.message.reply_text.await_args.args[0]
    assert "hello &lt;world&gt;" in text
    assert "привет &lt;мир&gt;" in text
    assert "gemini-2.5-flash" in text
    assert update.message.reply_text.await_args.kwargs["reply_to_message_id"] == 10
    handle_group.assert_awaited_once()
    assert handle_group.await_args.kwargs["voice_text"] == "hello <world>"


@pytest.mark.asyncio
async def test_voice_limits_and_whitelist(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", {-100})
    transcribe = AsyncMock()
    monkeypatch.setattr(common_handlers, "get_transcription_service",
                        lambda: SimpleNamespace(transcribe=transcribe))

    long_voice = SimpleNamespace(file_id="f2", file_unique_id="u2", duration=301, file_size=100)
    update, context = make_update(voice=long_voice)
    await common_handlers.handle_voice(update, context)
    assert "лимит" in update.message.reply_text.await_args.args[0].lower() or "Лимит" in update.message.reply_text.await_args.args[0]
    assert not transcribe.called

    big_voice = SimpleNamespace(file_id="f3", file_unique_id="u3", duration=10, file_size=config.MAX_AUDIO_BYTES + 1)
    update, context = make_update(voice=big_voice)
    await common_handlers.handle_voice(update, context)
    assert "большой" in update.message.reply_text.await_args.args[0].lower()
    assert not transcribe.called

    # бот не админ в чате — молчим
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", set())
    voice = SimpleNamespace(file_id="f4", file_unique_id="u4", duration=10, file_size=100)
    update, context = make_update(chat_id=-999, voice=voice, bot_status="member")
    await common_handlers.handle_voice(update, context)
    assert not update.message.reply_text.called
    assert not transcribe.called


@pytest.mark.asyncio
async def test_group_voice_allowed_when_bot_is_creator(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", set())
    transcribe = AsyncMock(return_value=TranscriptionResult("ok"))
    monkeypatch.setattr(common_handlers, "get_transcription_service",
                        lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(common_handlers, "handle_group", AsyncMock())
    voice = SimpleNamespace(file_id="f5", file_unique_id="u5", duration=10, file_size=100)
    update, context = make_update(chat_id=-888, voice=voice, bot_status="creator")
    await common_handlers.handle_voice(update, context)
    assert transcribe.called
    assert update.message.reply_text.await_count == 1


@pytest.mark.asyncio
async def test_audio_file_supported(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", set())
    transcribe = AsyncMock(return_value=TranscriptionResult("audio text"))
    monkeypatch.setattr(common_handlers, "get_transcription_service",
                        lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(common_handlers, "handle_group", AsyncMock())

    audio = SimpleNamespace(file_id="a1", file_unique_id="au1", duration=20, file_size=1000,
                            mime_type="audio/mpeg")
    update, context = make_update(chat_type="group", chat_id=123, audio=audio)
    await common_handlers.handle_voice(update, context)

    assert transcribe.await_args.args[1] == "audio/mpeg"
    assert "audio text" in update.message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_voice_uses_cached_transcription_without_download(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_GROUP_IDS", set())
    transcription_cache.save_cached_transcription(
        "cached-voice-1",
        TranscriptionResult("из кэша", "from cache", "ru", "gemini-2.5-flash"),
    )
    transcribe = AsyncMock()
    monkeypatch.setattr(
        common_handlers, "get_transcription_service",
        lambda: SimpleNamespace(transcribe=transcribe),
    )
    handle_group = AsyncMock()
    monkeypatch.setattr(common_handlers, "handle_group", handle_group)

    voice = SimpleNamespace(
        file_id="cached-file-1", file_unique_id="cached-voice-1",
        duration=10, file_size=100,
    )
    update, context = make_update(voice=voice)
    await common_handlers.handle_voice(update, context)

    assert not transcribe.called
    assert not context.bot.get_file.called
    assert "из кэша" in update.message.reply_text.await_args.args[0]
    handle_group.assert_awaited_once()
