"""Обработчик обновлений: параллельно между чатами, последовательно внутри чата.

Позволяет боту отвечать на сообщения в других чатах, пока в одном идёт
долгий запрос к LLM/транскрибация, и при этом не ломает ConversationHandler
внутри одного чата.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any

from telegram import Update
from telegram.ext import BaseUpdateProcessor


class PerChatUpdateProcessor(BaseUpdateProcessor):
    def __init__(self, max_concurrent_updates: int = 8):
        super().__init__(max_concurrent_updates)
        self._locks: dict[Any, tuple[asyncio.Lock, int]] = {}

    @staticmethod
    def _key(update: object) -> Any:
        if isinstance(update, Update):
            try:
                chat = update.effective_chat
                if chat is not None:
                    return ("chat", chat.id)
            except Exception:
                pass
        return ("update", id(update))

    async def do_process_update(self, update: object, coroutine: "Awaitable[Any]") -> None:
        key = self._key(update)
        lock, refs = self._locks.get(key, (asyncio.Lock(), 0))
        self._locks[key] = (lock, refs + 1)
        try:
            async with lock:
                await coroutine
        finally:
            lock, refs = self._locks.get(key, (lock, 1))
            if refs <= 1:
                self._locks.pop(key, None)
            else:
                self._locks[key] = (lock, refs - 1)

    async def initialize(self) -> None:
        self._locks = {}

    async def shutdown(self) -> None:
        self._locks.clear()
