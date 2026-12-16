"""Сервис транскрибации голосовых и аудио (roadmap §3.5).

Основной провайдер — Gemini audio через существующий Cloudflare Worker.
Локальный faster-whisper используется как ленивый фолбэк (не грузится при импорте).
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import types

import config

logger = logging.getLogger(__name__)

TRANSCRIBE_PROMPT = (
    "Расшифруй это голосовое сообщение дословно на языке оригинала. "
    "Если речи или полезного звука нет — верни пустые строки. "
    "Если язык оригинала не русский — переведи сказанное на русский язык. "
    "Ответь строго одним JSON-объектом без пояснений и без Markdown: "
    '{"language": "код или название языка", "original": "дословная расшифровка", '
    '"translation": "перевод на русский; пустая строка, если оригинал уже на русском"}'
)


@dataclass
class TranscriptionResult:
    original: str
    translation: str | None = None
    language: str | None = None
    model: str | None = None


class TranscriptionProvider(Protocol):
    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/ogg") -> TranscriptionResult | None: ...


def _extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _is_russian(language: str | None) -> bool:
    if not language:
        return False
    lang = language.strip().lower()
    return lang.startswith("ru") or "рус" in lang or lang == "russian"


class GeminiTranscriptionProvider:
    def __init__(self, client=None, model: str | None = None):
        self._client = client
        self.model = model or config.TRANSCRIBE_MODEL

    @property
    def client(self):
        if self._client is None:
            self._client = genai.Client(
                api_key=config.GEMINI_API_KEY,
                http_options=types.HttpOptions(
                    base_url=config.WORKER_URL,
                    timeout=int(config.API_TIMEOUT * 1000),
                ),
            )
        return self._client

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/ogg") -> TranscriptionResult | None:
        if not audio_bytes:
            return None
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part(inline_data=types.Blob(mime_type=mime_type or "audio/ogg", data=audio_bytes)),
                    types.Part(text=TRANSCRIBE_PROMPT),
                ],
            )
        ]
        for attempt in range(2):
            try:
                resp = await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=contents,
                )
            except Exception as e:
                logger.error("Gemini transcription error (attempt %s): %s", attempt + 1, e)
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                return None

            text = getattr(resp, "text", None)
            data = _extract_json(text)
            if not data:
                logger.warning("Gemini transcription returned non-JSON: %r", (text or "")[:200])
                if attempt == 0:
                    continue
                return None

            original = str(data.get("original") or "").strip()
            if not original:
                return None
            language = str(data.get("language") or "").strip() or None
            translation = str(data.get("translation") or "").strip() or None
            if translation and (translation == original or _is_russian(language)):
                translation = None
            return TranscriptionResult(
                original=original, translation=translation,
                language=language, model=self.model,
            )
        return None


class WhisperTranscriptionProvider:
    """Ленивый локальный faster-whisper (модель создаётся только при первом использовании)."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.WHISPER_MODEL
        self._model = None
        self._lock = asyncio.Lock()

    def _load_model_sync(self):
        from faster_whisper import WhisperModel  # локальный импорт: не грузим при старте
        logger.info("Загружаю локальную модель Whisper '%s'...", self.model_name)
        return WhisperModel(self.model_name, device="cpu", compute_type="int8")

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/ogg") -> TranscriptionResult | None:
        if not audio_bytes:
            return None
        async with self._lock:
            if self._model is None:
                try:
                    self._model = await asyncio.to_thread(self._load_model_sync)
                except Exception as e:
                    logger.error("Не удалось загрузить Whisper: %s", e)
                    return None

            def _run():
                segments, info = self._model.transcribe(io.BytesIO(audio_bytes), beam_size=5)
                text = "".join(seg.text for seg in segments).strip()
                return text, getattr(info, "language", None)

            try:
                text, language = await asyncio.to_thread(_run)
            except Exception as e:
                logger.error("Ошибка локальной транскрибации: %s", e)
                return None
        if not text:
            return None
        return TranscriptionResult(
            original=text, translation=None, language=language,
            model=f"whisper-{self.model_name}",
        )


class TranscriptionService:
    def __init__(self, provider_name: str | None = None, fallback_name: str | None = None,
                 gemini_provider: TranscriptionProvider | None = None,
                 whisper_provider: TranscriptionProvider | None = None):
        self.provider_name = (provider_name or config.TRANSCRIPTION_PROVIDER or "gemini").lower()
        self.fallback_name = (fallback_name if fallback_name is not None else config.TRANSCRIPTION_FALLBACK or "").lower()
        self._gemini = gemini_provider
        self._whisper = whisper_provider

    def _get_provider(self, name: str) -> TranscriptionProvider | None:
        if name in ("gemini", "gemini_audio"):
            if self._gemini is None:
                self._gemini = GeminiTranscriptionProvider()
            return self._gemini
        if name in ("whisper", "faster_whisper", "local"):
            if self._whisper is None:
                self._whisper = WhisperTranscriptionProvider()
            return self._whisper
        return None

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/ogg") -> TranscriptionResult | None:
        names = [self.provider_name]
        if self.fallback_name and self.fallback_name not in names:
            names.append(self.fallback_name)
        for name in names:
            provider = self._get_provider(name)
            if provider is None:
                logger.warning("Неизвестный провайдер транскрибации: %s", name)
                continue
            try:
                result = await provider.transcribe(audio_bytes, mime_type)
            except Exception as e:
                logger.error("Провайдер транскрибации %s упал: %s", name, e)
                result = None
            if result:
                return result
            logger.warning("Провайдер транскрибации %s не дал результата", name)
        return None


_transcription_service: TranscriptionService | None = None


def get_transcription_service() -> TranscriptionService:
    global _transcription_service
    if _transcription_service is None:
        _transcription_service = TranscriptionService()
    return _transcription_service
