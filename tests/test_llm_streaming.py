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
