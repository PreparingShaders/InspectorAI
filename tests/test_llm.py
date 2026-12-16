import pytest
from unittest.mock import AsyncMock, MagicMock

import llm_service


@pytest.mark.asyncio
async def test_llm_fallback(mocker):
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    context.bot.edit_message_text = AsyncMock()
    context.bot.delete_message = AsyncMock()

    update = MagicMock()
    update.effective_chat.id = 12345

    mocker.patch.object(
        llm_service.or_client.chat.completions, "create",
        side_effect=Exception("API Error"),
    )
    mock_gemini = mocker.patch.object(
        llm_service.gemini_client.aio.models, "generate_content",
        new=AsyncMock(return_value=MagicMock(text="Ответ от Gemini")),
    )

    reply = await llm_service.process_llm(update, context, "Привет", mode="chat")

    assert reply == "Ответ от Gemini"
    assert mock_gemini.called
