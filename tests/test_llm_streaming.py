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
    context.bot.send_message.assert_awaited()
    final_kwargs = context.bot.send_message.await_args.kwargs
    assert final_kwargs.get("parse_mode") == "HTML"
    assert "Привет, мир!" in final_kwargs["text"]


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
