import asyncio
import io
import math
import struct
import sys
import time
import types
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import pytest

import access
import config
import llm_service
import settings_store
import tts_cache
import tts_service
import usage_limits
from handlers import state as state_handlers
from handlers import tts_handlers as th
from handlers.menu_handlers import main_menu_view


USER_ID = 901001


@pytest.fixture(autouse=True)
def _clean_voice_state(monkeypatch):
    # Эти тесты проверяют саму механику TTS (в проде она выключена
    # глобальным TTS_ENABLED=0; выключенное состояние тестируется отдельно).
    monkeypatch.setattr(config, "TTS_ENABLED", True)
    state_handlers.user_voice_replies.clear()
    state_handlers.user_tts_voice.clear()
    tts_service._provider_retry_at.clear()
    yield
    state_handlers.user_voice_replies.clear()
    state_handlers.user_tts_voice.clear()
    tts_service._provider_retry_at.clear()


def _pcm_sine(seconds: float = 0.25, rate: int = 24000) -> bytes:
    count = int(seconds * rate)
    samples = [
        int(12000 * math.sin(2 * math.pi * 440 * i / rate))
        for i in range(count)
    ]
    return struct.pack(f"<{count}h", *samples)


def _pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _pcm_to_mp3(pcm: bytes, rate: int = 24000) -> bytes:
    out = io.BytesIO()
    with av.open(io.BytesIO(_pcm_to_wav(pcm, rate))) as inp:
        container = av.open(out, mode="w", format="mp3")
        encoder = container.add_stream("libmp3lame", rate=rate)
        encoder.layout = "mono"
        resampler = av.AudioResampler(format="s16p", layout="mono", rate=rate)
        for frame in inp.decode(audio=0):
            frame.pts = None
            for resampled in resampler.resample(frame):
                for packet in encoder.encode(resampled):
                    container.mux(packet)
        for resampled in resampler.resample(None):
            for packet in encoder.encode(resampled):
                container.mux(packet)
        for packet in encoder.encode(None):
            container.mux(packet)
        container.close()
    return out.getvalue()


def _make_update(user_id: int = USER_ID, chat_id: int = 555):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_chat=SimpleNamespace(id=chat_id, type="private"),
        effective_message=SimpleNamespace(reply_text=AsyncMock()),
    )


def test_default_tts_provider_is_free_edge_with_offline_fallbacks():
    assert config.TTS_ADMIN_ONLY is True
    assert config.TTS_PROVIDER == "edge"
    assert "gtts" in config.TTS_FALLBACK_PROVIDERS
    assert "sapi" in config.TTS_FALLBACK_PROVIDERS
    assert list(config.get_tts_voices().keys()) == ["Svetlana", "Dmitry"]
    assert list(config.get_tts_voices("sapi").keys()) == ["Irina"]
    assert config.normalize_tts_voice("dmitry") == "Dmitry"
    assert config.normalize_tts_voice("Kore") == "Svetlana"
    assert config.normalize_tts_voice("Kore", provider="gemini") == "Kore"
    assert len(config.get_tts_voices("gemini")) == 30


def test_prepare_tts_text_strips_markup_links_and_code():
    raw = (
        "**Жирный** и <b>HTML</b>\n"
        "- пункт [ссылка](https://example.com/page)\n"
        "```python\nprint('hi')\n```\n"
        "Подробнее: https://example.com 🔥"
    )
    text = tts_service.prepare_tts_text(raw)
    assert "Жирный" in text and "HTML" in text
    assert "*" not in text and "<" not in text
    assert "https://" not in text
    assert "print" not in text
    assert "🔥" not in text
    assert "Код в сообщении." in text
    assert "ссылка" in text and "example" not in text


def test_prepare_tts_text_truncates_at_word_boundary():
    text = tts_service.prepare_tts_text("слово " * 100, max_chars=100)
    assert len(text) <= 180
    assert text.endswith("Полный ответ смотрите в текстовом сообщении.")
    assert "слов" in text


def test_audio_to_ogg_opus_from_pcm_wav_and_mp3():
    pcm = _pcm_sine(0.3)
    ogg, duration = tts_service.audio_to_ogg_opus(pcm, "audio/l16; rate=24000; channels=1")
    assert ogg[:4] == b"OggS"
    assert duration >= 1
    with av.open(io.BytesIO(ogg)) as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.name == "opus"
        assert stream.codec_context.sample_rate == 48000

    ogg2, duration2 = tts_service.audio_to_ogg_opus(_pcm_to_wav(pcm), "audio/wav")
    assert ogg2[:4] == b"OggS"
    assert duration2 >= 1

    mp3 = _pcm_to_mp3(pcm)
    ogg3, duration3 = tts_service.audio_to_ogg_opus(mp3, "audio/mpeg")
    assert ogg3[:4] == b"OggS"
    assert duration3 >= 1
    with av.open(io.BytesIO(ogg3)) as container:
        assert container.streams.audio[0].codec_context.name == "opus"


def test_tts_cache_roundtrip_ttl_and_cleanup():
    tts_cache.save_cached_audio("k1", b"OggS-data", 3, "edge:Svetlana")
    assert tts_cache.get_cached_audio("k1") == (b"OggS-data", 3)
    # Устаревшая запись не отдаётся и удаляется.
    assert tts_cache.get_cached_audio("k1", ttl_seconds=-1) is None
    assert tts_cache.get_cached_audio("k1") is None
    tts_cache.save_cached_audio("k2", b"OggS-data-2", 1, "gtts:Google")
    assert tts_cache.cleanup_expired(ttl_seconds=3600) == 0
    assert tts_cache.cleanup_expired(ttl_seconds=-1) == 1


def test_tts_settings_persist_and_survive_reload():
    admin_id = config.ALLOWED_USER_IDS[0]
    settings_store.save_setting(admin_id, "voice_replies", "1")
    settings_store.save_setting(admin_id, "tts_voice", "dmitry")
    rows = settings_store.load_all_settings()
    assert rows[admin_id]["voice_replies"] == "1"
    assert rows[admin_id]["tts_voice"] == "dmitry"

    state_handlers.load_user_settings()
    assert state_handlers.get_voice_replies(admin_id) is True
    assert state_handlers.get_tts_voice(admin_id) == "Dmitry"


def test_loaded_voice_flag_ignored_for_regular_users():
    regular_id = 987650
    access.add_user(regular_id)
    settings_store.save_setting(regular_id, "voice_replies", "1")
    state_handlers.load_user_settings()
    assert state_handlers.get_voice_replies(regular_id) is False
    assert regular_id not in state_handlers.user_voice_replies


def test_settings_migration_adds_voice_columns(tmp_path, monkeypatch):
    import sqlite3
    db = tmp_path / "old_settings.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE user_settings (user_id INTEGER PRIMARY KEY, selected_model TEXT, "
        "selected_nutrition_model TEXT, selected_provider TEXT, character TEXT)"
    )
    conn.execute("INSERT INTO user_settings (user_id, character) VALUES (42, 'jarvis')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(settings_store, "DB_FILE", db)
    rows = settings_store.load_all_settings()
    assert rows[42]["character"] == "jarvis"
    assert rows[42]["voice_replies"] is None and rows[42]["tts_voice"] is None
    settings_store.save_setting(42, "voice_replies", "1")
    assert settings_store.load_all_settings()[42]["voice_replies"] == "1"


def test_synth_edge_maps_voice_and_text(monkeypatch):
    calls = {}

    class FakeCommunicate:
        def __init__(self, text, voice, **kwargs):
            calls["text"] = text
            calls["voice"] = voice
            calls["kwargs"] = kwargs

        async def stream(self):
            yield {"type": "audio", "data": b"mp3-part-1"}
            yield {"type": "audio", "data": b"mp3-part-2"}
            yield {"type": "WordBoundary", "data": b""}

    fake_module = types.ModuleType("edge_tts")
    fake_module.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", fake_module)
    monkeypatch.setattr(tts_service, "audio_to_ogg_opus", lambda data, mime: (b"OggS-" + data, 4))

    ogg, duration, label = asyncio.run(tts_service._synth_edge("Привет", "Dmitry"))
    assert ogg == b"OggS-mp3-part-1mp3-part-2"
    assert duration == 4
    assert label == "edge:Dmitry"
    assert calls["text"] == "Привет"
    assert calls["voice"] == "ru-RU-DmitryNeural"
    assert calls["kwargs"]["max_retries"] == 0
    assert calls["kwargs"]["receive_timeout"] <= 8


def test_synth_gtts_uses_russian_voice_and_mp3(monkeypatch):
    captured = {}

    def fake_render(text, timeout=8.0):
        captured["text"] = text
        captured["timeout"] = timeout
        return b"fake-mp3"

    monkeypatch.setattr(tts_service, "_render_gtts", fake_render)
    monkeypatch.setattr(
        tts_service, "audio_to_ogg_opus",
        lambda data, mime: (b"OggS-" + data, 3),
    )
    ogg, duration, label = asyncio.run(tts_service._synth_gtts("Привет", "Svetlana"))
    assert captured["text"] == "Привет"
    assert 2.0 <= captured["timeout"] <= 8.0
    assert ogg == b"OggS-fake-mp3"
    assert duration == 3
    assert label == "gtts:Google"


def test_synth_sapi_uses_local_voice_and_wav(monkeypatch):
    captured = {}

    def fake_render(text, voice_key, timeout=10.0):
        captured["text"] = text
        captured["voice"] = voice_key
        return b"fake-wav"

    monkeypatch.setattr(tts_service, "_render_sapi", fake_render)
    monkeypatch.setattr(
        tts_service, "audio_to_ogg_opus",
        lambda data, mime: (b"OggS-" + data, 4),
    )
    ogg, duration, label = asyncio.run(tts_service._synth_sapi("Привет", "Irina"))
    assert captured == {"text": "Привет", "voice": "Irina"}
    assert ogg == b"OggS-fake-wav"
    assert duration == 4
    assert label == "sapi:Irina"


def test_sapi_render_rejects_non_windows(monkeypatch):
    monkeypatch.setattr(tts_service.sys, "platform", "linux")
    with pytest.raises(tts_service.TTSError, match="Windows"):
        tts_service._render_sapi("Привет", "Irina")


@pytest.mark.asyncio
async def test_synthesize_prepared_prefers_offline_sapi_after_edge_failure(monkeypatch):
    monkeypatch.setattr(config, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(config, "TTS_FALLBACK_PROVIDERS", ["sapi", "gtts"])
    edge = AsyncMock(side_effect=tts_service.TTSError("edge timed out"))
    sapi = AsyncMock(return_value=(b"OggS-sapi", 2, "sapi:Irina"))
    gtts = AsyncMock(return_value=(b"OggS-gtts", 2, "gtts:Google"))
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "edge", edge)
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "sapi", sapi)
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "gtts", gtts)

    ogg, duration, label = await tts_service._synthesize_prepared("Офлайн текст", "Svetlana")
    assert (ogg, duration, label) == (b"OggS-sapi", 2, "sapi:Irina")
    assert edge.await_count == 1 and sapi.await_count == 1
    gtts.assert_not_awaited()
    # Сетевой таймаут уводит edge в долгий cooldown, чтобы не ждать его каждый раз.
    assert tts_service._provider_retry_at["edge"] > time.monotonic() + 60


@pytest.mark.asyncio
async def test_synthesize_prepared_falls_back_to_gtts_and_caches(monkeypatch):
    monkeypatch.setattr(config, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(config, "TTS_FALLBACK_PROVIDERS", ["gtts"])
    edge = AsyncMock(side_effect=tts_service.TTSError("edge down"))
    gtts = AsyncMock(return_value=(b"OggS-gtts", 2, "gtts:Google"))
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "edge", edge)
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "gtts", gtts)

    ogg, duration, label = await tts_service._synthesize_prepared("Привет", "Svetlana")
    assert (ogg, duration, label) == (b"OggS-gtts", 2, "gtts:Google")
    assert edge.await_count == 1 and gtts.await_count == 1
    assert tts_service._provider_retry_at["edge"] > time.monotonic()

    # Повтор того же текста и голоса берётся из кэша и не зовёт движки заново.
    ogg2, duration2, label2 = await tts_service._synthesize_prepared("Привет", "Svetlana")
    assert (ogg2, duration2, label2) == (b"OggS-gtts", 2, "cache")
    assert edge.await_count == 1 and gtts.await_count == 1

    # Другой текст: edge в коротком cooldown, сразу идёт gTTS.
    await tts_service._synthesize_prepared("Другой текст", "Svetlana")
    assert edge.await_count == 1 and gtts.await_count == 2


@pytest.mark.asyncio
async def test_hanging_provider_times_out_and_switches_to_fallback(monkeypatch):
    monkeypatch.setattr(config, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(config, "TTS_FALLBACK_PROVIDERS", ["gtts"])
    monkeypatch.setattr(config, "TTS_PROVIDER_TIMEOUT_SECONDS", 0.05)

    async def slow_edge(text, voice):
        await asyncio.sleep(2.0)
        return b"OggS-too-late", 1, "edge:Svetlana"

    gtts = AsyncMock(return_value=(b"OggS-gtts", 2, "gtts:Google"))
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "edge", slow_edge)
    monkeypatch.setitem(tts_service._SYNTHESIZERS, "gtts", gtts)

    ogg, duration, label = await tts_service._synthesize_prepared("Медленный провайдер", "Svetlana")
    assert (ogg, duration, label) == (b"OggS-gtts", 2, "gtts:Google")
    gtts.assert_awaited_once()
    assert tts_service._provider_retry_at["edge"] > time.monotonic()


@pytest.mark.asyncio
async def test_tts_admin_only_blocks_regular_users_and_spends_nothing(monkeypatch):
    regular_id = 987601
    access.add_user(regular_id)
    assert state_handlers.can_use_tts(regular_id) is False
    with pytest.raises(PermissionError):
        state_handlers.set_voice_replies(regular_id, True)

    # Даже если флаг остался в памяти от прошлых версий — озвучка не включается.
    state_handlers.user_voice_replies[regular_id] = True
    assert state_handlers.get_voice_replies(regular_id) is False

    q = SimpleNamespace(
        from_user=SimpleNamespace(id=regular_id),
        data="tts:toggle",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    await th.handle_tts_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    assert q.answer.await_args.kwargs.get("show_alert") is True
    q.edit_message_text.assert_not_awaited()

    context = SimpleNamespace(bot=SimpleNamespace(send_voice=AsyncMock(), send_message=AsyncMock()))
    assert tts_service.schedule_voice_reply(_make_update(regular_id), context, "Привет") is None
    assert not tts_service._background_tasks


@pytest.mark.asyncio
async def test_schedule_voice_reply_does_not_block_caller(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.set_voice_replies(USER_ID, True)
    gate = asyncio.Event()

    async def slow_maybe_send(*args, **kwargs):
        await gate.wait()
        return True

    monkeypatch.setattr(tts_service, "maybe_send_voice_reply", slow_maybe_send)
    task = tts_service.schedule_voice_reply(
        _make_update(), SimpleNamespace(bot=SimpleNamespace()), "Привет",
    )
    assert task is not None
    assert not task.done()  # вызывающий код уже свободен, хотя синтез ещё идёт
    gate.set()
    await tts_service.wait_background_tasks(timeout=2)
    assert task.done() and task.result() is True


@pytest.mark.asyncio
async def test_maybe_send_voice_reply_disabled_does_nothing(monkeypatch):
    access.add_user(USER_ID, role="admin")
    synth = AsyncMock()
    monkeypatch.setattr(tts_service, "_synthesize_prepared", synth)
    context = SimpleNamespace(bot=SimpleNamespace(send_voice=AsyncMock(), send_message=AsyncMock()))
    sent = await tts_service.maybe_send_voice_reply(_make_update(), context, "Привет")
    assert sent is False
    synth.assert_not_awaited()
    assert usage_limits.get_user_used(USER_ID) == (0, 0)


@pytest.mark.asyncio
async def test_maybe_send_voice_reply_charges_two_credits_and_sends_ogg(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.set_voice_replies(USER_ID, True)
    state_handlers.set_tts_voice(USER_ID, "Dmitry")
    synth = AsyncMock(return_value=(b"OggS-fake", 3, "edge:Dmitry"))
    monkeypatch.setattr(tts_service, "_synthesize_prepared", synth)
    send_voice = AsyncMock()
    context = SimpleNamespace(bot=SimpleNamespace(send_voice=send_voice, send_message=AsyncMock()))

    sent = await tts_service.maybe_send_voice_reply(
        _make_update(), context, "Привет, это ответ", thread_id=7,
    )
    assert sent is True
    synth.assert_awaited_once_with("Привет, это ответ", voice="Dmitry")
    send_voice.assert_awaited_once()
    kwargs = send_voice.await_args.kwargs
    assert kwargs["chat_id"] == 555
    assert kwargs["duration"] == 3
    assert kwargs["message_thread_id"] == 7
    assert usage_limits.get_user_used(USER_ID) == (config.CREDIT_COSTS["tts"], 1)
    assert usage_limits._inflight.get(USER_ID) is None


@pytest.mark.asyncio
async def test_maybe_send_voice_reply_refunds_on_failure(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.set_voice_replies(USER_ID, True)
    monkeypatch.setattr(
        tts_service, "_synthesize_prepared",
        AsyncMock(side_effect=tts_service.TTSError("boom")),
    )
    send_voice = AsyncMock()
    send_message = AsyncMock()
    context = SimpleNamespace(bot=SimpleNamespace(send_voice=send_voice, send_message=send_message))

    sent = await tts_service.maybe_send_voice_reply(_make_update(), context, "Привет")
    assert sent is False
    send_voice.assert_not_awaited()
    assert usage_limits.get_user_used(USER_ID) == (0, 0)
    assert "Не удалось озвучить" in send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_maybe_send_voice_reply_reports_when_voice_hits_daily_limit(monkeypatch):
    monkeypatch.setattr(config, "TTS_ADMIN_ONLY", False)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 1)
    state_handlers.set_voice_replies(USER_ID, True)
    synth = AsyncMock()
    monkeypatch.setattr(tts_service, "_synthesize_prepared", synth)
    send_voice = AsyncMock()
    send_message = AsyncMock()
    context = SimpleNamespace(bot=SimpleNamespace(send_voice=send_voice, send_message=send_message))

    sent = await tts_service.maybe_send_voice_reply(_make_update(), context, "Привет")
    assert sent is False
    synth.assert_not_awaited()
    assert "Озвучка недоступна" in send_message.await_args.kwargs["text"]
    assert usage_limits.get_user_used(USER_ID) == (0, 0)


@pytest.mark.asyncio
async def test_tts_menu_callbacks_toggle_and_select_voice():
    uid = config.ALLOWED_USER_IDS[0]
    q = SimpleNamespace(
        from_user=SimpleNamespace(id=uid),
        data="tts:toggle",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    assert await th.handle_tts_callback(SimpleNamespace(callback_query=q), SimpleNamespace()) is True
    assert state_handlers.get_voice_replies(uid) is True
    assert "включена" in q.edit_message_text.await_args.args[0].lower()
    assert settings_store.load_all_settings()[uid]["voice_replies"] == "1"

    # Список голосов: Светлана + Дмитрий, текущий отмечен.
    qv = SimpleNamespace(
        from_user=SimpleNamespace(id=uid),
        data="tts:voices:0",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    await th.handle_tts_callback(SimpleNamespace(callback_query=qv), SimpleNamespace())
    kb = qv.edit_message_text.await_args.kwargs["reply_markup"]
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "tts:set:Svetlana" in callbacks and "tts:set:Dmitry" in callbacks
    labels = [btn.text for row in kb.inline_keyboard for btn in row]
    assert any(label.startswith("✅ Svetlana") for label in labels)

    q2 = SimpleNamespace(
        from_user=SimpleNamespace(id=uid),
        data="tts:set:Dmitry",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    await th.handle_tts_callback(SimpleNamespace(callback_query=q2), SimpleNamespace())
    assert state_handlers.get_tts_voice(uid) == "Dmitry"
    assert "Dmitry" in q2.edit_message_text.await_args.args[0]

    # Неизвестный голос не меняет выбор.
    q3 = SimpleNamespace(
        from_user=SimpleNamespace(id=uid),
        data="tts:set:Kore",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    await th.handle_tts_callback(SimpleNamespace(callback_query=q3), SimpleNamespace())
    assert state_handlers.get_tts_voice(uid) == "Dmitry"
    assert q3.answer.await_args.kwargs.get("show_alert") is True


def test_main_menu_shows_tts_only_for_admins():
    uid = config.ALLOWED_USER_IDS[0]
    text, kb = main_menu_view(uid)
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "menu:tts" in callbacks
    assert "Озвучка ответов: выключена" in text

    state_handlers.set_voice_replies(uid, True)
    state_handlers.set_tts_voice(uid, "Svetlana")
    text2, kb2 = main_menu_view(uid)
    callbacks2 = [btn.callback_data for row in kb2.inline_keyboard for btn in row]
    assert "menu:tts" in callbacks2
    assert "Озвучка ответов: включена" in text2

    regular_id = 987602
    access.add_user(regular_id)
    regular_text, regular_kb = main_menu_view(regular_id)
    regular_cb = [btn.callback_data for row in regular_kb.inline_keyboard for btn in row]
    assert "menu:tts" not in regular_cb
    assert "Озвучка ответов" not in regular_text


@pytest.mark.asyncio
async def test_tts_subcharge_does_not_conflict_with_inflight_main_request(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    main_ticket = await usage_limits.begin(USER_ID, "chat")
    # Внутренняя доплата за озвучку не упирается в MAX_INFLIGHT_PER_USER=1...
    tts_ticket = await usage_limits.begin(
        USER_ID, "tts", skip_cooldown=True, skip_inflight=True,
    )
    await tts_ticket.commit()
    # ...и не сбрасывает счётчик активного основного запроса.
    assert usage_limits._inflight.get(USER_ID) == 1
    await main_ticket.commit()
    assert usage_limits._inflight.get(USER_ID) is None
    assert usage_limits.get_user_used(USER_ID)[0] == 1 + config.CREDIT_COSTS["tts"]


@pytest.mark.asyncio
async def test_process_llm_sends_voice_reply_when_enabled(monkeypatch):
    access.add_user(USER_ID, role="admin")
    access.set_daily_limit(USER_ID, 10)
    state_handlers.set_voice_replies(USER_ID, True)
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(
        llm_service, "_try_complete",
        AsyncMock(return_value="Ответ бота"),
    )
    synth = AsyncMock(return_value=(b"OggS-fake", 2, "edge:Svetlana"))
    monkeypatch.setattr(tts_service, "_synthesize_prepared", synth)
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
    assert reply == "Ответ бота"
    # Текст пришёл сразу, озвучка догоняет в фоне.
    await tts_service.wait_background_tasks(timeout=2)
    synth.assert_awaited_once()
    assert synth.await_args.args[0] == "Ответ бота"
    send_voice.assert_awaited_once()
    assert send_voice.await_args.kwargs["chat_id"] == 777
    # 1 кредит за чат + 2 за озвучку.
    assert usage_limits.get_user_used(USER_ID) == (1 + config.CREDIT_COSTS["tts"], 2)
