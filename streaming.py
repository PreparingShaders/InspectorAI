"""Стриминг ответа LLM в Telegram (roadmap §3.1, этап 1).

Черновик/промежуточные обновления отправляются как обычный текст,
финальный ответ — с HTML-разметкой через to_html.
"""
from __future__ import annotations

import asyncio
import logging
import time

from telegram.constants import MessageLimit
from telegram.error import BadRequest, RetryAfter

logger = logging.getLogger(__name__)


def split_text(text: str, limit: int = MessageLimit.MAX_TEXT_LENGTH) -> list[str]:
    """Разбивает текст на части не длиннее лимита Telegram."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit and current:
            parts.append(current)
            current = line
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts or [""]


class StreamingResponder:
    def __init__(self, bot, chat_id: int, thread_id: int | None = None,
                 message_id: int | None = None, initial_text: str = "⚡️ Думаю...",
                 throttle_interval: float = 1.0, min_chars_delta: int = 30,
                 use_draft: bool = False, draft_id: int | None = None):
        self.bot = bot
        self.chat_id = chat_id
        self.thread_id = thread_id
        self.message_id = message_id
        self.throttle_interval = throttle_interval
        self.min_chars_delta = min_chars_delta
        self.use_draft = use_draft and hasattr(bot, "send_message_draft")
        self.draft_id = draft_id or abs(hash((chat_id, thread_id, time.time()))) % 2_000_000_000 + 1
        self._text = ""
        self._last_sent_text = initial_text
        self._last_sent_at = 0.0
        self._lock = asyncio.Lock()
        self._sent_initial = False
        self._draft_cleared = False

    async def start(self) -> None:
        if self.message_id is not None:
            self._sent_initial = True
            return
        if self.use_draft:
            await self._safe_draft(self._last_sent_text)
            self._sent_initial = True
            return
        msg = await self.bot.send_message(
            chat_id=self.chat_id, text=self._last_sent_text,
            message_thread_id=self.thread_id,
        )
        self.message_id = getattr(msg, "message_id", None)
        self._sent_initial = True

    async def _safe_draft(self, text: str) -> None:
        try:
            await self.bot.send_message_draft(
                chat_id=self.chat_id, draft_id=self.draft_id,
                text=text[:MessageLimit.MAX_TEXT_LENGTH],
                message_thread_id=self.thread_id,
            )
        except Exception as e:
            logger.warning("send_message_draft упал, переключаюсь на edit: %s", e)
            self.use_draft = False
            if self.message_id is None:
                msg = await self.bot.send_message(
                    chat_id=self.chat_id, text=text[:MessageLimit.MAX_TEXT_LENGTH],
                    message_thread_id=self.thread_id,
                )
                self.message_id = getattr(msg, "message_id", None)

    async def clear_draft(self) -> None:
        """Явно убирает live-черновик после отправки финального сообщения.

        Telegram-клиенты могут на мгновение оставлять preview-пузырь рядом с
        настоящим сообщением. Пустой draft с тем же draft_id очищает его.
        """
        if not self.use_draft or self._draft_cleared:
            return
        self._draft_cleared = True
        try:
            await self.bot.send_message_draft(
                chat_id=self.chat_id, draft_id=self.draft_id,
                text="", message_thread_id=self.thread_id,
            )
        except Exception as e:
            logger.debug("Не удалось очистить черновик: %s", e)

    async def _edit(self, text: str) -> None:
        if self.message_id is None:
            msg = await self.bot.send_message(
                chat_id=self.chat_id, text=text, message_thread_id=self.thread_id,
            )
            self.message_id = getattr(msg, "message_id", None)
            return
        try:
            await self.bot.edit_message_text(
                chat_id=self.chat_id, message_id=self.message_id, text=text,
            )
        except BadRequest as e:
            if "not modified" in str(e).lower():
                return
            raise
        except RetryAfter as e:
            retry_after = getattr(e, "retry_after", 1)
            if hasattr(retry_after, "total_seconds"):
                retry_after = retry_after.total_seconds()
            await asyncio.sleep(float(retry_after))
            await self.bot.edit_message_text(
                chat_id=self.chat_id, message_id=self.message_id, text=text,
            )

    async def add_text(self, chunk: str) -> None:
        if not chunk:
            return
        self._text += chunk
        await self._maybe_flush()

    async def _maybe_flush(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delta = len(self._text) - len(self._last_sent_text)
            if (now - self._last_sent_at >= self.throttle_interval
                    or delta >= self.min_chars_delta):
                await self._flush_locked()

    async def _flush_locked(self) -> None:
        display = self._text[:MessageLimit.MAX_TEXT_LENGTH - 20]
        if self.use_draft:
            await self._safe_draft(display)
        else:
            await self._edit(display)
        self._last_sent_text = self._text
        self._last_sent_at = time.monotonic()

    async def finalize(self, final_html: str) -> list[int]:
        """Отправляет финальный HTML (разбивая на части). Возвращает id сообщений."""
        ids: list[int] = []
        parts = split_text(final_html)
        if self.use_draft:
            # Черновик не является сообщением — отправляем финальный текст обычным сообщением,
            # затем явно очищаем live-черновик, чтобы не висело два пузыря.
            try:
                for i, part in enumerate(parts):
                    msg = await self.bot.send_message(
                        chat_id=self.chat_id, text=part, parse_mode="HTML",
                        message_thread_id=self.thread_id,
                    )
                    ids.append(getattr(msg, "message_id", None))
            finally:
                await self.clear_draft()
            return ids

        for i, part in enumerate(parts):
            if i == 0 and self.message_id is not None:
                try:
                    await self.bot.edit_message_text(
                        chat_id=self.chat_id, message_id=self.message_id,
                        text=part, parse_mode="HTML",
                    )
                except BadRequest as e:
                    msg = str(e).lower()
                    if "not modified" not in msg:
                        logger.warning("Не удалось отредактировать финал с HTML: %s", e)
                        await self._edit(part)
                except RetryAfter as e:
                    retry_after = getattr(e, "retry_after", 1)
                    if hasattr(retry_after, "total_seconds"):
                        retry_after = retry_after.total_seconds()
                    await asyncio.sleep(float(retry_after))
                    await self.bot.edit_message_text(
                        chat_id=self.chat_id, message_id=self.message_id,
                        text=part, parse_mode="HTML",
                    )
                ids.append(self.message_id)
            else:
                msg = await self.bot.send_message(
                    chat_id=self.chat_id, text=part, parse_mode="HTML",
                    message_thread_id=self.thread_id,
                )
                ids.append(getattr(msg, "message_id", None))
        return ids
