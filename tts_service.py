"""Озвучка ответов бота.

Основной движок — edge-tts (бесплатные нейроголоса Microsoft, без ключа),
запасной — gTTS (Google Translate TTS, без ключа). Gemini TTS остаётся
опциональным (TTS_PROVIDER=gemini / TTS_FALLBACK_PROVIDERS=...,gemini).
Любое аудио (MP3, WAV, сырой PCM L16) конвертируется в OGG/Opus через PyAV
(без внешнего ffmpeg) и кэшируется по хэшу текста и голоса.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import io
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import av

import config
import tts_cache
import usage_limits
from handlers.state import get_tts_voice, get_voice_replies

logger = logging.getLogger(__name__)

_client = None
# Короткий cooldown для TTS-провайдеров, которые не сработали (например,
# кончилась дневная квота Gemini), чтобы следующие запросы сразу шли в fallback.
_provider_retry_at: dict[str, float] = {}
# Фоновые задачи озвучки: держим ссылки, чтобы их не собрал GC.
_background_tasks: set[asyncio.Task] = set()

_EDGE_VOICE_NAMES = {
    "Svetlana": "ru-RU-SvetlanaNeural",
    "Dmitry": "ru-RU-DmitryNeural",
}

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


class TTSError(Exception):
    """Ошибка синтеза или конвертации речи."""


def _get_client():
    """Ленивый клиент Gemini для TTS: всегда напрямую, не через WORKER_URL."""
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise TTSError("GEMINI_API_KEY не задан")
        from google import genai
        from google.genai import types

        _client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=int(float(config.TTS_TIMEOUT_SECONDS) * 1000)
            ),
        )
    return _client


def _gemini_models() -> list[str]:
    models: list[str] = []
    for model in [config.TTS_MODEL, *config.TTS_FALLBACK_MODELS]:
        name = (model or "").strip()
        if name and name not in models:
            models.append(name)
    return models


def _tts_providers() -> list[str]:
    providers: list[str] = []
    for raw in [config.TTS_PROVIDER, *config.TTS_FALLBACK_PROVIDERS]:
        name = (raw or "").strip().lower()
        if name in ("edge", "sapi", "gtts", "gemini") and name not in providers:
            providers.append(name)
    return providers or ["edge"]


def _candidate_providers() -> list[str]:
    now = time.monotonic()
    providers = _tts_providers()
    available = [p for p in providers if _provider_retry_at.get(p, 0) <= now]
    # Если временно отключены все — пробуем заново весь список.
    return available or providers


def prepare_tts_text(text: str, max_chars: int | None = None) -> str:
    """Готовит текст ответа к чтению вслух: убирает разметку, ссылки и код."""
    raw = html.unescape(str(text or ""))
    raw = re.sub(r"```.*?```", " Код в сообщении. ", raw, flags=re.DOTALL)
    raw = re.sub(r"`([^`]+)`", r"\1", raw)
    raw = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r"https?://\S+", " ", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"(?m)^\s{0,3}(?:#{1,6}|>+)\s*", "", raw)
    raw = re.sub(r"(?m)^\s*[-*•]\s+", "", raw)
    raw = raw.replace("**", "").replace("__", "")
    raw = raw.replace("*", "").replace("~", "").replace("|", " ")
    raw = _EMOJI_RE.sub(" ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return ""
    limit = max(100, int(max_chars if max_chars is not None else config.TTS_MAX_CHARS))
    if len(raw) > limit:
        cut = raw[:limit]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        raw = cut.rstrip(" ,.;:—-") + ". Полный ответ смотрите в текстовом сообщении."
    return raw


def _build_gemini_prompt(text: str) -> str:
    # Формат «Say: <транскрипт>» понимают все TTS-модели Gemini, включая
    # gemini-2.5-flash-preview-tts (иначе она пытается отвечать текстом и падает).
    return "Say: " + text


def _is_quota_error(error: Exception) -> bool:
    text = (str(error) or type(error).__name__).lower()
    return any(m in text for m in ("429", "resource_exhausted", "quota", "rate limit"))


def _provider_cooldown_seconds(error: Exception) -> float:
    """Дольше не долбим провайдер, если он недоступен по сети/таймауту."""
    if _is_quota_error(error):
        return 1800.0
    text = (str(error) or type(error).__name__).lower()
    network_markers = (
        "timeout", "timed out", "connect", "connection", "1006", "closed",
        "network", "ssl", "dns", "probable cause", "unreachable",
    )
    if isinstance(error, (TimeoutError, ConnectionError, OSError)) or any(
        m in text for m in network_markers
    ):
        return 300.0
    return 30.0


def _extract_audio(response) -> tuple[bytes, str]:
    """Достаёт аудио и mime-type из ответа Gemini."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            inline = getattr(part, "inline_data", None)
            if inline is None:
                continue
            data = getattr(inline, "data", None)
            if not data:
                continue
            if isinstance(data, str):
                try:
                    data = base64.b64decode(data)
                except Exception as e:
                    raise TTSError(f"Некорректные аудиоданные TTS: {e}") from e
            mime_type = str(getattr(inline, "mime_type", "") or "")
            return bytes(data), mime_type
    raise TTSError("Ответ TTS не содержит аудио")


def _wrap_pcm_as_wav(pcm: bytes, mime_type: str) -> bytes:
    """Оборачивает сырой PCM L16 от Gemini в WAV, чтобы декодировать PyAV."""
    mime = (mime_type or "").lower()
    rate_match = re.search(r"rate=(\d+)", mime)
    channels_match = re.search(r"channels=(\d+)", mime)
    rate = int(rate_match.group(1)) if rate_match else 24000
    channels = int(channels_match.group(1)) if channels_match else 1
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def audio_to_ogg_opus(audio_bytes: bytes, mime_type: str = "") -> tuple[bytes, int]:
    """Конвертирует MP3, WAV или PCM L16 в OGG/Opus для Telegram voice."""
    if not audio_bytes:
        raise TTSError("Пустой аудиофайл TTS")
    mime = (mime_type or "").lower()
    if "wav" in mime or audio_bytes[:4] == b"RIFF":
        source = audio_bytes
    elif "l16" in mime or "pcm" in mime or "rate=" in mime:
        source = _wrap_pcm_as_wav(audio_bytes, mime_type)
    else:
        # MP3 и прочие контейнеры PyAV определяет сам по сигнатуре.
        source = audio_bytes

    out = io.BytesIO()
    duration = 0.0
    try:
        with av.open(io.BytesIO(source)) as inp:
            container = av.open(out, mode="w", format="ogg")
            try:
                encoder = container.add_stream("libopus", rate=48000)
                encoder.layout = "mono"
                encoder.bit_rate = 32000
                resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
                for frame in inp.decode(audio=0):
                    if frame.samples and frame.sample_rate:
                        duration += frame.samples / float(frame.sample_rate)
                    frame.pts = None
                    for resampled in resampler.resample(frame):
                        for packet in encoder.encode(resampled):
                            container.mux(packet)
                for resampled in resampler.resample(None):
                    for packet in encoder.encode(resampled):
                        container.mux(packet)
                for packet in encoder.encode(None):
                    container.mux(packet)
            finally:
                container.close()
    except Exception as e:
        raise TTSError(f"Не удалось конвертировать аудио в OGG/Opus: {e}") from e

    data = out.getvalue()
    if not data:
        raise TTSError("Конвертация OGG/Opus дала пустой файл")
    return data, max(1, int(round(duration)))


async def _synth_edge(text: str, voice: str | None) -> tuple[bytes, int, str]:
    """Синтез через edge-tts (нейроголоса Microsoft, бесплатно, без ключа)."""
    try:
        import edge_tts
    except ImportError as e:
        raise TTSError("edge-tts не установлен") from e

    voice_key = config.normalize_tts_voice(voice or config.TTS_VOICE, provider="edge")
    short_name = _EDGE_VOICE_NAMES.get(voice_key, _EDGE_VOICE_NAMES["Svetlana"])
    http_timeout = max(2, min(8, int(config.TTS_PROVIDER_TIMEOUT_SECONDS)))
    buf = bytearray()
    last_error: Exception | None = None
    for attempt in range(2):
        buf = bytearray()
        try:
            # max_retries=0: свои ограниченные попытки вместо долгих внутренних ретраев
            # edge-tts (по умолчанию 2 ретрая с receive_timeout=60с каждый).
            communicate = edge_tts.Communicate(
                text, voice=short_name,
                connect_timeout=min(5, http_timeout),
                receive_timeout=http_timeout,
                max_retries=0,
            )
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    data = chunk.get("data")
                    if data:
                        buf.extend(data)
            if buf:
                break
            last_error = TTSError("edge-tts не вернул аудио")
        except Exception as e:
            last_error = e
        if attempt == 0:
            # Соединение с сервисом иногда рвётся (код 1006) — одна быстрая повторная попытка.
            await asyncio.sleep(0.3)
    if not buf:
        raise TTSError(f"edge-tts: {last_error}")
    ogg_bytes, duration = await asyncio.to_thread(
        audio_to_ogg_opus, bytes(buf), "audio/mpeg",
    )
    return ogg_bytes, duration, f"edge:{voice_key}"


def _render_gtts(text: str, timeout: float = 8.0) -> bytes:
    from gtts import gTTS

    buf = io.BytesIO()
    # У gTTS по умолчанию timeout=None (может висеть вечно) — обязательно ограничиваем.
    gTTS(text=text, lang="ru", timeout=timeout).write_to_fp(buf)
    return buf.getvalue()


async def _synth_gtts(text: str, voice: str | None) -> tuple[bytes, int, str]:
    """Запасной синтез через gTTS (Google Translate TTS, без ключа)."""
    http_timeout = max(2.0, min(8.0, float(config.TTS_PROVIDER_TIMEOUT_SECONDS)))
    try:
        mp3_bytes = await asyncio.to_thread(_render_gtts, text, http_timeout)
    except ImportError as e:
        raise TTSError("gTTS не установлен") from e
    except Exception as e:
        raise TTSError(f"gTTS: {e}") from e
    if not mp3_bytes:
        raise TTSError("gTTS не вернул аудио")
    ogg_bytes, duration = await asyncio.to_thread(
        audio_to_ogg_opus, mp3_bytes, "audio/mpeg",
    )
    return ogg_bytes, duration, "gtts:Google"


def _render_sapi(text: str, voice_key: str, timeout: float = 10.0) -> bytes:
    """Озвучивает текст локальным голосом Windows (SAPI5) в WAV, без интернета."""
    if sys.platform != "win32":
        raise TTSError("SAPI доступен только в Windows")
    voice_name = config.SAPI_VOICE_NAMES.get(voice_key, "Microsoft Irina Desktop")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice($env:TTS_SAPI_VOICE); "
        "$s.SetOutputToWaveFile($env:TTS_SAPI_OUT); "
        "try { $s.Speak($env:TTS_SAPI_TEXT) } finally { $s.Dispose() }"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        env = dict(os.environ)
        env["TTS_SAPI_TEXT"] = text
        env["TTS_SAPI_VOICE"] = voice_name
        env["TTS_SAPI_OUT"] = str(tmp_path)
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            env=env, capture_output=True, timeout=timeout,
        )
        if completed.returncode != 0:
            err = completed.stderr.decode("cp866", errors="ignore").strip()
            raise TTSError(f"SAPI: {err[:200] or 'ошибка PowerShell'}")
        data = tmp_path.read_bytes()
    except subprocess.TimeoutExpired as e:
        raise TTSError("SAPI: таймаут синтеза") from e
    except FileNotFoundError as e:
        raise TTSError("SAPI: powershell не найден") from e
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    if not data:
        raise TTSError("SAPI не вернул аудио")
    return data


async def _synth_sapi(text: str, voice: str | None) -> tuple[bytes, int, str]:
    """Локальная офлайн-озвучка голосом Windows (SAPI5)."""
    voice_key = config.normalize_tts_voice(voice or config.TTS_VOICE, provider="sapi")
    timeout = max(2.0, min(10.0, float(config.TTS_PROVIDER_TIMEOUT_SECONDS)))
    wav_bytes = await asyncio.to_thread(_render_sapi, text, voice_key, timeout)
    ogg_bytes, duration = await asyncio.to_thread(
        audio_to_ogg_opus, wav_bytes, "audio/wav",
    )
    return ogg_bytes, duration, f"sapi:{voice_key}"


async def _synth_gemini(text: str, voice: str | None) -> tuple[bytes, int, str]:
    """Опциональный синтез через Gemini TTS (напрямую по GEMINI_API_KEY)."""
    from google.genai import types

    client = _get_client()
    voice_name = config.normalize_tts_voice(voice or "Kore", provider="gemini")
    errors: list[str] = []
    for model in _gemini_models():
        try:
            response = await client.aio.models.generate_content(
                model=model,
                contents=_build_gemini_prompt(text),
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice_name
                            )
                        )
                    ),
                ),
            )
            audio_bytes, mime_type = _extract_audio(response)
            ogg_bytes, duration = await asyncio.to_thread(
                audio_to_ogg_opus, audio_bytes, mime_type,
            )
            return ogg_bytes, duration, f"gemini:{model}"
        except Exception as e:
            logger.warning("Gemini TTS модель %s не сработала: %s", model, e)
            errors.append(f"{model}: {e}")
    last_error = errors[-1][:200] if errors else "нет доступных моделей"
    raise TTSError(f"Gemini TTS: {last_error}")


_SYNTHESIZERS = {
    "edge": _synth_edge,
    "sapi": _synth_sapi,
    "gtts": _synth_gtts,
    "gemini": _synth_gemini,
}


def _cache_key(text: str, voice: str | None) -> str:
    payload = f"{config.TTS_PROVIDER}|{voice or ''}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def _synthesize_prepared(text: str, voice: str | None = None) -> tuple[bytes, int, str]:
    """Синтезирует уже подготовленный текст; возвращает (ogg, сек, движок)."""
    if not text:
        raise TTSError("Пустой текст для озвучки")
    requested_voice = voice or config.TTS_VOICE
    key = _cache_key(text, requested_voice)

    try:
        cached = await asyncio.to_thread(tts_cache.get_cached_audio, key)
    except Exception as e:
        logger.debug("Не удалось прочитать кэш TTS: %s", e)
        cached = None
    if cached is not None:
        logger.info("TTS: кэш-хит (%d символов, голос %s)", len(text), requested_voice)
        return cached[0], cached[1], "cache"

    errors: list[str] = []
    for provider in _candidate_providers():
        synth = _SYNTHESIZERS[provider]
        started = time.perf_counter()
        try:
            ogg_bytes, duration, label = await asyncio.wait_for(
                synth(text, requested_voice),
                timeout=float(config.TTS_PROVIDER_TIMEOUT_SECONDS),
            )
            logger.info(
                "TTS %s: %d символов → OGG %d байт (~%d с) за %.2f с",
                label, len(text), len(ogg_bytes), duration,
                time.perf_counter() - started,
            )
            try:
                await asyncio.to_thread(
                    tts_cache.save_cached_audio, key, ogg_bytes, duration, label,
                )
            except Exception as e:
                logger.debug("Не удалось сохранить TTS в кэш: %s", e)
            return ogg_bytes, duration, label
        except Exception as e:
            _provider_retry_at[provider] = time.monotonic() + _provider_cooldown_seconds(e)
            reason = str(e) or type(e).__name__
            logger.warning("TTS провайдер %s не сработал: %s", provider, reason)
            errors.append(f"{provider}: {reason}")

    last_error = errors[-1][:200] if errors else "нет доступных TTS-провайдеров"
    raise TTSError(f"Не удалось синтезировать речь ({last_error})")


async def synthesize_speech(text: str, voice: str | None = None) -> tuple[bytes, int, str]:
    """Синтезирует текст в OGG/Opus. Возвращает (ogg_bytes, duration_sec, model)."""
    prepared = prepare_tts_text(text)
    if not prepared:
        raise TTSError("Пустой текст для озвучки")
    return await _synthesize_prepared(prepared, voice=voice)


async def _safe_send_text(context, chat_id: int, text: str, thread_id: int | None) -> None:
    try:
        await context.bot.send_message(
            chat_id=chat_id, text=text, message_thread_id=thread_id,
        )
    except Exception as e:
        logger.debug("Не удалось отправить служебное сообщение TTS: %s", e)


async def maybe_send_voice_reply(update, context, text: str, *,
                                 thread_id: int | None = None) -> bool:
    """Если у пользователя включена озвучка — синтезирует и шлёт голосовое.

    Списывает CREDIT_COSTS["tts"] (2 кредита) отдельным тикетом; при ошибке
    синтеза/отправки кредиты возвращаются. Возвращает True, если голосовое
    отправлено.
    """
    if not config.TTS_ENABLED:
        return False
    user = getattr(update, "effective_user", None)
    user_id = getattr(user, "id", None)
    if not isinstance(user_id, int):
        return False
    if not get_voice_replies(user_id):
        return False

    chat = getattr(update, "effective_chat", None)
    chat_id = getattr(chat, "id", None)
    if not isinstance(chat_id, int):
        return False

    prepared = prepare_tts_text(text)
    if not prepared:
        return False

    ticket = None
    try:
        ticket = await usage_limits.begin(
            user_id, "tts", chat_id=chat_id,
            skip_cooldown=True, skip_inflight=True,
        )
    except usage_limits.UsageDenied as e:
        await _safe_send_text(context, chat_id, f"🔇 Озвучка недоступна: {e}", thread_id)
        return False

    try:
        ogg_bytes, duration, _model = await _synthesize_prepared(
            prepared, voice=get_tts_voice(user_id),
        )
        await asyncio.wait_for(
            context.bot.send_voice(
                chat_id=chat_id,
                voice=io.BytesIO(ogg_bytes),
                filename="reply.ogg",
                duration=duration,
                message_thread_id=thread_id,
            ),
            timeout=float(config.TTS_SEND_TIMEOUT_SECONDS),
        )
    except Exception as e:
        if ticket is not None:
            await ticket.refund()
        reason = str(e) or type(e).__name__
        logger.error("Не удалось озвучить ответ: %s", reason)
        await _safe_send_text(context, chat_id, "🔇 Не удалось озвучить ответ.", thread_id)
        return False

    if ticket is not None:
        await ticket.commit()
    return True


def schedule_voice_reply(update, context, text: str, *, thread_id: int | None = None) -> asyncio.Task | None:
    """Запускает озвучку в фоне, чтобы она не задерживала ответ и не блокировала чат."""
    if not config.TTS_ENABLED:
        return None
    user = getattr(update, "effective_user", None)
    user_id = getattr(user, "id", None)
    if not isinstance(user_id, int) or not get_voice_replies(user_id):
        return None
    chat = getattr(update, "effective_chat", None)
    if not isinstance(getattr(chat, "id", None), int):
        return None
    task = asyncio.create_task(
        maybe_send_voice_reply(update, context, text, thread_id=thread_id),
        name="tts-voice-reply",
    )
    _background_tasks.add(task)

    def _done(finished: asyncio.Task) -> None:
        _background_tasks.discard(finished)
        if finished.cancelled():
            return
        exc = finished.exception()
        if exc is not None:
            logger.warning("Фоновая озвучка завершилась с ошибкой: %s", exc)

    task.add_done_callback(_done)
    return task


async def wait_background_tasks(timeout: float | None = None) -> None:
    """Дожидается фоновых озвучек (используется в тестах/при остановке)."""
    pending = list(_background_tasks)
    if not pending:
        return
    await asyncio.wait(pending, timeout=timeout)
