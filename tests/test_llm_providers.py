from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_providers import GeminiProvider, OpenRouterProvider


@pytest.mark.asyncio
async def test_gemini_stream_iterates_async_generator(monkeypatch):
    async def inner():
        yield SimpleNamespace(text="Привет, ")
        yield SimpleNamespace(text="мир!")

    async def fake_stream(**kwargs):
        # Как в google-genai: корутина, возвращающая async-итератор
        return inner()

    client = MagicMock()
    client.aio.models.generate_content_stream = fake_stream
    provider = GeminiProvider(client)
    chunks = [chunk async for chunk in provider.stream("gemini-3.5-flash-lite", "sys", [], "hi")]
    assert chunks == ["Привет, ", "мир!"]


@pytest.mark.asyncio
async def test_gemini_complete_uses_generate_content():
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=SimpleNamespace(text="ok"))
    provider = GeminiProvider(client)
    assert await provider.complete("m", "sys", [], "hi") == "ok"


@pytest.mark.asyncio
async def test_openrouter_stream_reads_deltas():
    async def async_iter():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="A"))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="B"))])

    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=async_iter())
    provider = OpenRouterProvider(client)
    chunks = [c async for c in provider.stream("some/model:free", "sys", [], "hi")]
    assert chunks == ["A", "B"]
    assert client.chat.completions.create.await_args.kwargs["stream"] is True
