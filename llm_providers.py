"""Асинхронные LLM-провайдеры: OpenRouter (OpenAI-совместимый) и Gemini."""
from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterator

from google.genai import types

logger = logging.getLogger(__name__)


def _history_to_gemini(history: list[dict]) -> list[types.Content]:
    contents = []
    for item in history:
        role = "user" if item.get("role") == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=item.get("text", ""))]))
    return contents


def _user_parts_gemini(user_text: str, image_data: bytes | None):
    parts = []
    if image_data:
        parts.append(types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=image_data)))
    parts.append(types.Part(text=user_text))
    return parts


def _messages_openrouter(system_instruction: str, history: list[dict], user_text: str,
                         image_data: bytes | None) -> list[dict]:
    messages = [{"role": "system", "content": system_instruction}]
    for h in history:
        messages.append({
            "role": "user" if h.get("role") == "user" else "assistant",
            "content": h.get("text", ""),
        })
    user_content: list[dict] | str = [{"type": "text", "text": user_text}]
    if image_data:
        img_b64 = base64.b64encode(image_data).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
        })
    messages.append({"role": "user", "content": user_content})
    return messages


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, client):
        self.client = client

    async def complete(self, model: str, system_instruction: str, history: list[dict],
                       user_text: str, image_data: bytes | None = None) -> str | None:
        messages = _messages_openrouter(system_instruction, history, user_text, image_data)
        resp = await self.client.chat.completions.create(
            model=model, messages=messages, temperature=0.7
        )
        return resp.choices[0].message.content

    async def stream(self, model: str, system_instruction: str, history: list[dict],
                     user_text: str, image_data: bytes | None = None) -> AsyncIterator[str]:
        messages = _messages_openrouter(system_instruction, history, user_text, image_data)
        stream = await self.client.chat.completions.create(
            model=model, messages=messages, temperature=0.7, stream=True
        )
        async for chunk in stream:
            try:
                delta = chunk.choices[0].delta.content
            except (AttributeError, IndexError):
                delta = None
            if delta:
                yield delta


class GeminiProvider:
    name = "gemini"

    def __init__(self, client):
        self.client = client

    async def complete(self, model: str, system_instruction: str, history: list[dict],
                       user_text: str, image_data: bytes | None = None) -> str | None:
        contents = _history_to_gemini(history)
        contents.append(types.Content(role="user", parts=_user_parts_gemini(user_text, image_data)))
        resp = await self.client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_instruction),
        )
        return getattr(resp, "text", None)

    async def stream(self, model: str, system_instruction: str, history: list[dict],
                     user_text: str, image_data: bytes | None = None) -> AsyncIterator[str]:
        contents = _history_to_gemini(history)
        contents.append(types.Content(role="user", parts=_user_parts_gemini(user_text, image_data)))
        # В google-genai это корутина, которая возвращает асинхронный итератор.
        stream = await self.client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_instruction),
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text
