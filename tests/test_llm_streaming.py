import pytest
from unittest.mock import AsyncMock, MagicMock

import llm_service


class FakeStreamProvider:
    async def complete(self, *args, **kwargs):
        return None

    async def stream(self, *args, **kwargs):
        for chunk in ("Привет, ", "мир!"):
            yield chunk


@pytest.mark.asyncio
async def test_process_llm_streaming_edits_and_finalizes(monkeypatch):
    monkeypatch.setenv("STREAMING_ENABLED", "1")
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: FakeStreamProvider())

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 999

    reply = await llm_service.process_llm(
        update, context, "Привет", selected_model="gemini-2.5-flash", mode="chat"
    )
    assert reply == "Привет, мир!"
    # финальный HTML-рендер дошёл до edit_message_text
    final_texts = [c.kwargs.get("text", "") for c in context.bot.edit_message_text.await_args_list]
    assert any("Привет, мир!" in t and c.kwargs.get("parse_mode") == "HTML"
               for t, c in zip(final_texts, context.bot.edit_message_text.await_args_list))


@pytest.mark.asyncio
async def test_process_llm_private_chat_uses_draft(monkeypatch):
    monkeypatch.setenv("STREAMING_ENABLED", "1")
    monkeypatch.setenv("STREAMING_PRIVATE_DRAFT", "1")
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: FakeStreamProvider())

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=77))
    context.bot.send_message_draft = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 555
    update.effective_chat.type = "private"

    reply = await llm_service.process_llm(
        update, context, "Привет", selected_model="gemini-3.5-flash-lite", mode="chat"
    )
    assert reply == "Привет, мир!"
    # В личке промежуточный текст идёт черновиком, а не обычными сообщениями/edit
    assert context.bot.send_message_draft.await_count >= 1
    assert context.bot.edit_message_text.await_count == 0
    # Финальный ответ сохранён обычным сообщением с HTML
    context.bot.send_message.assert_awaited_once()
    final_kwargs = context.bot.send_message.await_args.kwargs
    assert final_kwargs.get("parse_mode") == "HTML"
    assert "Привет, мир!" in final_kwargs["text"]
    # После финального сообщения live-черновик явно очищается тем же draft_id
    last_draft = context.bot.send_message_draft.await_args_list[-1].kwargs
    assert last_draft["draft_id"] == context.bot.send_message_draft.await_args_list[0].kwargs["draft_id"]
    assert last_draft["text"] == ""


class FlakyStreamProvider:
    def __init__(self, fail_model):
        self.fail_model = fail_model
        self.seen = []

    async def complete(self, *args, **kwargs):
        return None

    async def stream(self, model, *args, **kwargs):
        self.seen.append(model)
        if model == self.fail_model:
            yield "Частичный "
            raise RuntimeError("503 UNAVAILABLE")
        yield "Готовый "
        yield "ответ"


@pytest.mark.asyncio
async def test_streaming_failover_after_midstream_error(monkeypatch):
    monkeypatch.setenv("STREAMING_ENABLED", "1")
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "current_free_or_models", [])
    provider = FlakyStreamProvider("gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 101
    update.effective_chat.type = "group"

    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")

    assert reply == "Готовый ответ"
    assert provider.seen == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert not llm_service.model_health.is_available("gemini-3.5-flash-lite")
    edits = [c.kwargs.get("text", "") for c in context.bot.edit_message_text.await_args_list]
    assert any("Готовый ответ" in t for t in edits)
    assert not any("оборвался" in t.lower() for t in edits)


@pytest.mark.asyncio
async def test_streaming_failover_private_reuses_draft(monkeypatch):
    monkeypatch.setenv("STREAMING_ENABLED", "1")
    monkeypatch.setenv("STREAMING_PRIVATE_DRAFT", "1")
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "current_free_or_models", [])
    provider = FlakyStreamProvider("gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=8))
    context.bot.send_message_draft = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 102
    update.effective_chat.type = "private"

    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")

    assert reply == "Готовый ответ"
    assert provider.seen == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    draft_ids = {
        c.kwargs.get("draft_id")
        for c in context.bot.send_message_draft.await_args_list
    }
    assert len(draft_ids) == 1
    send_calls = context.bot.send_message.await_args_list
    assert len(send_calls) == 1
    assert "Готовый ответ" in send_calls[0].kwargs["text"]


@pytest.mark.asyncio
async def test_process_llm_private_default_edits_single_message(monkeypatch):
    monkeypatch.setenv("STREAMING_ENABLED", "1")
    monkeypatch.delenv("STREAMING_PRIVATE_DRAFT", raising=False)
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "current_free_or_models", [])
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: FakeStreamProvider())

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=21))
    context.bot.send_message_draft = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 556
    update.effective_chat.type = "private"

    reply = await llm_service.process_llm(
        update, context, "Привет", selected_model="gemini-3.5-flash-lite", mode="chat"
    )

    assert reply == "Привет, мир!"
    # В личке по умолчанию черновик не используется: одно сообщение создаётся и редактируется.
    context.bot.send_message_draft.assert_not_awaited()
    context.bot.send_message.assert_awaited_once()
    edits = context.bot.edit_message_text.await_args_list
    assert edits
    assert all(c.kwargs.get("message_id") == 21 for c in edits)
    final = edits[-1].kwargs
    assert final["parse_mode"] == "HTML"
    assert "Привет, мир!" in final["text"]


@pytest.mark.asyncio
async def test_process_llm_survives_telegram_status_timeout(monkeypatch):
    from telegram.error import TimedOut

    monkeypatch.setenv("STREAMING_ENABLED", "0")
    monkeypatch.setattr(llm_service.asyncio, "sleep", AsyncMock())
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "current_free_or_models", [])
    provider = FlakyStreamProvider("__never__")

    async def complete(*args, **kwargs):
        return "Ответ после таймаута Telegram"

    provider.complete = complete
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)

    context = MagicMock()
    # Первые две попытки отправить статус падают, третья (финальный ответ) проходит.
    context.bot.send_message = AsyncMock(side_effect=[
        TimedOut("Timed out"), TimedOut("Timed out"), MagicMock(message_id=55),
    ])
    context.bot.edit_message_text = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 2001
    update.effective_chat.type = "private"

    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")

    assert "Ответ после таймаута Telegram" in reply
    assert context.bot.send_message.await_count == 3
    final = context.bot.send_message.await_args.kwargs
    assert final.get("parse_mode") == "HTML"
    assert "Ответ после таймаута Telegram" in final["text"]


@pytest.mark.asyncio
async def test_streaming_telegram_failure_does_not_retry_model(monkeypatch):
    from telegram.error import TimedOut

    monkeypatch.setenv("STREAMING_ENABLED", "1")
    monkeypatch.delenv("STREAMING_PRIVATE_DRAFT", raising=False)
    monkeypatch.setattr(llm_service.asyncio, "sleep", AsyncMock())
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    monkeypatch.setattr(llm_service, "current_free_or_models", [])

    class OneModelProvider(FakeStreamProvider):
        def __init__(self):
            self.calls = 0

        async def stream(self, *args, **kwargs):
            self.calls += 1
            for chunk in ("Привет, ", "мир!"):
                yield chunk

    provider = OneModelProvider()
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)

    context = MagicMock()
    context.bot.send_message = AsyncMock(side_effect=TimedOut("Timed out"))
    context.bot.edit_message_text = AsyncMock(side_effect=TimedOut("Timed out"))
    context.bot.send_message_draft = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 2002
    update.effective_chat.type = "group"

    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")

    assert reply == "Привет, мир!"
    # Модель вызвана один раз: сбой Telegram не должен запускать fallback и жечь токены.
    assert provider.calls == 1
