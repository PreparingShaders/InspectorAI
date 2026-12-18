import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import access
import config
import llm_service
from handlers import common_handlers, image_factcheck
from handlers import state as state_handlers


@pytest.fixture(autouse=True)
def clean_image_factcheck():
    image_factcheck.clear_pending()
    yield
    image_factcheck.clear_pending()


async def _wait_until(predicate, timeout: float = 1.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate() and loop.time() < deadline:
        await asyncio.sleep(0.01)


def make_update(
    *,
    text=None,
    caption=None,
    photos=("file1",),
    media_group_id=None,
    forward_origin=None,
    reply_to_message=None,
    user_id=801,
    chat_id=-1001,
    chat_type="private",
    message_id=1,
    thread_id=None,
    file_bytes=b"imgdata",
):
    access.ensure_user(user_id)
    photo_list = [SimpleNamespace(file_id=fid) for fid in (photos or ())]
    message = SimpleNamespace(
        message_id=message_id,
        message_thread_id=thread_id,
        text=text,
        caption=caption,
        photo=photo_list or None,
        forward_origin=forward_origin,
        reply_to_message=reply_to_message,
        media_group_id=media_group_id,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        message=message,
        effective_message=message,
        effective_user=SimpleNamespace(id=user_id, first_name="Тест"),
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(
            get_file=AsyncMock(return_value=SimpleNamespace(
                download_as_bytearray=AsyncMock(return_value=bytearray(file_bytes)),
            )),
            send_message=AsyncMock(),
        ),
    )
    return update, context


def _selection_call(message):
    for call in message.reply_text.await_args_list:
        if call.args and "Получено фото" in call.args[0]:
            return call
    return None


@pytest.mark.asyncio
async def test_private_single_photo_runs_factcheck(monkeypatch):
    monkeypatch.setattr(config, "PHOTO_FACTCHECK_BATCH_DELAY", 0.005)
    monkeypatch.setattr(state_handlers, "get_selected_model", lambda uid: "gemini-2.5-flash")
    process_mock = AsyncMock(return_value="")
    monkeypatch.setattr(llm_service, "process_llm", process_mock)

    update, context = make_update(caption="проверь: курс доллара вырос до 100 рублей")
    await common_handlers.handle_private(update, context)
    await _wait_until(lambda: process_mock.await_count >= 1)

    process_mock.assert_awaited_once()
    args, kwargs = process_mock.await_args
    assert args[0] is update and args[1] is context
    # Служебное слово «проверь» в запрос к модели не попадает.
    assert args[2] == "курс доллара вырос до 100 рублей"
    assert kwargs["mode"] == "inspector"
    assert kwargs["image_data"] == b"imgdata"
    assert kwargs["selected_model"] == "gemini-2.5-flash"
    assert kwargs["skip_cooldown"] is True


@pytest.mark.asyncio
async def test_multiple_photos_album_asks_which_one_and_checks_selected(monkeypatch):
    monkeypatch.setattr(config, "PHOTO_FACTCHECK_BATCH_DELAY", 0.005)
    process_mock = AsyncMock(return_value="")
    monkeypatch.setattr(llm_service, "process_llm", process_mock)

    update1, context = make_update(
        caption="проверь: курс доллара 100", photos=("f1",),
        media_group_id="album-1", message_id=11,
    )
    await common_handlers.handle_private(update1, context)
    # В следующем фото альбома подписи уже нет — оно должно попасть в тот же буфер.
    update2, _ = make_update(
        caption=None, photos=("f2",), media_group_id="album-1", message_id=12,
    )
    await common_handlers.handle_private(update2, context)
    await _wait_until(lambda: bool(image_factcheck._pending_batches))

    process_mock.assert_not_awaited()
    call = _selection_call(update1.message)
    assert call is not None
    markup = call.kwargs["reply_markup"]
    buttons = [btn for row in markup.inline_keyboard for btn in row]
    data = [btn.callback_data for btn in buttons]
    assert len(data) == 3
    assert data[0].startswith("ifc:") and data[1].startswith("ifc:")
    token = data[0].split(":")[1]

    # Чужое нажатие отклоняем, выбор владельца запускает фактчек выбранного фото.
    stranger = SimpleNamespace(
        data=f"ifc:{token}:1",
        from_user=SimpleNamespace(id=999999),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    assert await image_factcheck.handle_image_factcheck_callback(
        SimpleNamespace(callback_query=stranger), context,
    ) is True
    assert stranger.answer.await_args.kwargs.get("show_alert") is True
    process_mock.assert_not_awaited()

    owner = SimpleNamespace(
        data=f"ifc:{token}:1",
        from_user=SimpleNamespace(id=801),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    assert await image_factcheck.handle_image_factcheck_callback(
        SimpleNamespace(callback_query=owner), context,
    ) is True
    process_mock.assert_awaited_once()
    args, kwargs = process_mock.await_args
    # Подпись альбома используется как подсказка для выбранного фото без подписи.
    assert args[2] == "курс доллара 100"
    assert kwargs["mode"] == "inspector"
    assert kwargs["image_data"] == b"imgdata"
    assert kwargs["skip_cooldown"] is True
    assert f"ifc:{token}:0" not in image_factcheck._pending_batches


@pytest.mark.asyncio
async def test_separate_photos_in_a_row_are_grouped(monkeypatch):
    monkeypatch.setattr(config, "PHOTO_FACTCHECK_BATCH_DELAY", 0.005)
    process_mock = AsyncMock(return_value="")
    monkeypatch.setattr(llm_service, "process_llm", process_mock)

    update1, context = make_update(caption="проверь новость", photos=("f1",), message_id=31)
    await common_handlers.handle_private(update1, context)
    update2, _ = make_update(caption=None, photos=("f2",), message_id=32)
    await common_handlers.handle_private(update2, context)
    await _wait_until(lambda: bool(image_factcheck._pending_batches))

    process_mock.assert_not_awaited()
    call = _selection_call(update1.message)
    assert call is not None
    buttons = [btn for row in call.kwargs["reply_markup"].inline_keyboard for btn in row]
    assert len(buttons) == 3


@pytest.mark.asyncio
async def test_food_trigger_photo_goes_to_nutrition_without_question(monkeypatch):
    nutrition = AsyncMock()
    monkeypatch.setattr(common_handlers, "handle_nutrition_photo", nutrition)
    monkeypatch.setattr(state_handlers, "get_selected_model", lambda uid: None)
    process_mock = AsyncMock()
    monkeypatch.setattr(llm_service, "process_llm", process_mock)

    # В подписи есть и слово проверки, и триггер еды — приоритет у еды.
    update1, context = make_update(
        caption="проверь обед", photos=("f1",), media_group_id="food-1", message_id=41,
    )
    await common_handlers.handle_private(update1, context)
    nutrition.assert_awaited_once_with(update1, context)
    assert image_factcheck.is_food_photo_group(update1)
    assert not image_factcheck.has_pending_photo(update1)

    # Продолжение того же альбома не должно ни спрашивать выбор, ни запускать фактчек.
    update2, _ = make_update(
        caption=None, photos=("f2",), media_group_id="food-1", message_id=42,
    )
    await common_handlers.handle_private(update2, context)
    nutrition.assert_awaited_once()
    process_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_photo_with_inspector_trigger_is_factchecked(monkeypatch):
    monkeypatch.setattr(config, "PHOTO_FACTCHECK_BATCH_DELAY", 0.005)
    monkeypatch.setattr(state_handlers, "get_selected_model", lambda uid: None)
    process_mock = AsyncMock(return_value="")
    monkeypatch.setattr(llm_service, "process_llm", process_mock)

    update, context = make_update(
        chat_type="supergroup", chat_id=-2002, user_id=802,
        caption="инспектор проверь: курс доллара 100",
        photos=("f1",), message_id=51,
    )
    await common_handlers.handle_group(update, context)
    await _wait_until(lambda: process_mock.await_count >= 1)

    process_mock.assert_awaited_once()
    args, kwargs = process_mock.await_args
    assert args[2] == "курс доллара 100"
    assert kwargs["mode"] == "inspector"
    assert kwargs["image_data"] == b"imgdata"


class RecordingProvider:
    def __init__(self):
        self.calls = []

    async def complete(self, model, system_instruction, history, query, image_data):
        self.calls.append({
            "model": model,
            "system": system_instruction,
            "query": query,
            "image_data": image_data,
        })
        if image_data:
            return "Курс доллара вырос до 100 рублей"
        if "планирования" in system_instruction:
            return json.dumps({
                "claims": ["Курс доллара вырос до 100 рублей"],
                "queries": ["курс доллара 100 рублей"],
            }, ensure_ascii=False)
        return json.dumps({
            "verdict": "insufficient", "confidence": 10,
            "summary": "Источников нет", "evidence": [],
        }, ensure_ascii=False)

    async def stream(self, *args, **kwargs):
        raise AssertionError("streaming disabled in test")
        yield ""


@pytest.mark.asyncio
async def test_process_llm_extracts_claim_from_image_then_searches(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()
    provider = RecordingProvider()
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)
    search_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(llm_service, "get_web_evidence", search_mock)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    context.bot.edit_message_text = AsyncMock()
    context.bot.delete_message = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 780
    update.effective_chat.type = "private"
    update.effective_user.id = None

    await llm_service.process_llm(
        update, context, "проверь", mode="inspector", image_data=b"photo-bytes",
    )

    # Первый вызов — vision-модель с картинкой; дальше картинка не пересылается.
    assert provider.calls[0]["image_data"] == b"photo-bytes"
    assert all(call["image_data"] is None for call in provider.calls[1:])
    search_mock.assert_awaited_once()
    assert search_mock.await_args.args[0] == ["курс доллара 100 рублей"]
    judge_query = provider.calls[-1]["query"]
    assert "Курс доллара вырос до 100 рублей" in judge_query
    assert "ДОКАЗАТЕЛЬСТВА ИЗ СЕТИ" in judge_query


@pytest.mark.asyncio
async def test_process_llm_image_without_claim_reports_error(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    llm_service.chat_histories._data.clear()

    class NoClaimProvider(RecordingProvider):
        async def complete(self, model, system_instruction, history, query, image_data):
            self.calls.append({"query": query, "image_data": image_data})
            if image_data:
                return "НЕТ_УТВЕРЖДЕНИЯ"
            raise AssertionError("без утверждения фактчек не должен продолжаться")

    provider = NoClaimProvider()
    monkeypatch.setattr(llm_service, "_get_provider", lambda prov: provider)
    search_mock = AsyncMock()
    monkeypatch.setattr(llm_service, "get_web_evidence", search_mock)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    context.bot.edit_message_text = AsyncMock()
    context.bot.delete_message = AsyncMock()
    update = MagicMock()
    update.effective_chat.id = 781
    update.effective_chat.type = "private"
    update.effective_user.id = None

    result = await llm_service.process_llm(
        update, context, "проверь", mode="inspector", image_data=b"empty-photo",
    )
    assert result == ""
    search_mock.assert_not_awaited()
    last_edit = context.bot.edit_message_text.await_args.kwargs
    assert "Не удалось найти проверяемое утверждение" in last_edit["text"]


def test_clean_image_claim_strips_service_wrappers():
    assert llm_service._clean_image_claim("Утверждение: «ЦБ сохранил ставку»") == "ЦБ сохранил ставку"
    assert llm_service._clean_image_claim("```\nНЕТ_УТВЕРЖДЕНИЯ\n```") == ""
    assert llm_service._clean_image_claim("  ") == ""
