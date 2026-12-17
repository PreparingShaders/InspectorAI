import pytest
from unittest.mock import AsyncMock, MagicMock

import transcription
from transcription import (
    TranscriptionResult, TranscriptionService, _extract_json,
    GeminiTranscriptionProvider,
)


def test_extract_json_variants():
    assert _extract_json('{"original": "привет"}')["original"] == "привет"
    assert _extract_json('```json\n{"original": "hi", "translation": "привет"}\n```')["original"] == "hi"
    assert _extract_json("Вот ответ: {\"original\": \"ok\"} спасибо")["original"] == "ok"
    assert _extract_json("not json") is None
    assert _extract_json(None) is None


@pytest.mark.asyncio
async def test_gemini_provider_parses_json_and_translation():
    resp = MagicMock()
    resp.text = '{"language": "en", "original": "hello world", "translation": "привет мир"}'
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=resp)
    provider = GeminiTranscriptionProvider(client=client, model="gemini-2.5-flash")

    result = await provider.transcribe(b"ogg-bytes", "audio/ogg")
    assert result == TranscriptionResult(original="hello world", translation="привет мир", language="en", model="gemini-2.5-flash")
    called_kwargs = client.aio.models.generate_content.call_args.kwargs
    assert called_kwargs["model"] == "gemini-2.5-flash"
    parts = called_kwargs["contents"][0].parts
    assert parts[0].inline_data.mime_type == "audio/ogg"
    assert parts[0].inline_data.data == b"ogg-bytes"


@pytest.mark.asyncio
async def test_gemini_provider_drops_translation_for_russian_and_silence():
    resp = MagicMock()
    resp.text = '{"language": "ru", "original": "привет", "translation": "привет"}'
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=resp)
    provider = GeminiTranscriptionProvider(client=client, model="m")
    result = await provider.transcribe(b"x")
    assert result.original == "привет"
    assert result.translation is None

    resp.text = '{"language": "", "original": "", "translation": ""}'
    assert await provider.transcribe(b"x") is None


@pytest.mark.asyncio
async def test_service_falls_back_to_second_provider():
    failing = MagicMock()
    failing.transcribe = AsyncMock(return_value=None)
    working = MagicMock()
    working.transcribe = AsyncMock(return_value=TranscriptionResult(original="ok"))
    service = TranscriptionService(
        provider_name="gemini", fallback_name="whisper",
        gemini_provider=failing, whisper_provider=working,
    )
    result = await service.transcribe(b"data")
    assert result.original == "ok"
    assert failing.transcribe.called and working.transcribe.called
