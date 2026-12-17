import pytest

import llm_service


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_fetch_dynamic_models_uses_only_api_free_models(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    payload = {"data": [
        {"id": "paid/model", "pricing": {"prompt": "0.001", "completion": "0.002"}},
        {"id": "free/model-a:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "free/model-b:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}},
    ]}
    monkeypatch.setattr(llm_service.requests, "get", lambda *a, **k: FakeResponse(200, payload))
    result = llm_service.fetch_dynamic_models()
    assert result == ["free/model-a:free", "free/model-b:free"]


def test_update_mappings_keeps_old_list_on_api_failure(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    payload = {"data": [
        {"id": "free/one:free", "pricing": {"prompt": "0", "completion": "0"}},
    ]}
    monkeypatch.setattr(llm_service.requests, "get", lambda *a, **k: FakeResponse(200, payload))
    llm_service.update_model_mappings()
    assert llm_service.current_free_or_models == ["free/one:free"]

    import requests
    def fail(*a, **k):
        raise requests.exceptions.ConnectionError("no net")
    monkeypatch.setattr(llm_service.requests, "get", fail)
    llm_service.update_model_mappings()
    assert llm_service.current_free_or_models == ["free/one:free"]


def test_fetch_dynamic_models_filters_non_chat_and_prefers_fast(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    payload = {"data": [
        {"id": "scaledown/toolcall-fast:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "google/lyria-4:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "some/thinking:free", "name": "Thinking Model", "pricing": {"prompt": "0", "completion": "0"}, "created": 200},
        {"id": "meta/fast-chat:free", "name": "Fast Chat", "pricing": {"prompt": "0", "completion": "0"}, "created": 100},
        {"id": "qwen/image-gen:free", "architecture": {"output_modalities": ["image"]}, "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "openai/gpt-4o-mini:free", "architecture": {"output_modalities": ["text"]}, "pricing": {"prompt": "0", "completion": "0"}, "created": 300},
    ]}
    monkeypatch.setattr(llm_service.requests, "get", lambda *a, **k: FakeResponse(200, payload))
    result = llm_service.fetch_dynamic_models()
    assert "scaledown/toolcall-fast:free" not in result
    assert "google/lyria-4:free" not in result
    assert "qwen/image-gen:free" not in result
    # быстрые модели раньше thinking
    assert result.index("meta/fast-chat:free") < result.index("some/thinking:free")
    assert result[0] == "openai/gpt-4o-mini:free"


def test_build_model_list_puts_gemini_first(monkeypatch):
    monkeypatch.setattr(llm_service, "current_free_or_models", ["fast/chat:free"])
    models = llm_service._build_model_list(None, "chat")
    providers = [p for p, _ in models]
    gemini = [m for p, m in models if p == "gemini"]
    assert gemini == list(llm_service.GEMINI_MODELS)
    first_openrouter = providers.index("openrouter")
    assert all(p == "gemini" for p in providers[:first_openrouter])
    assert models[first_openrouter] == ("openrouter", "fast/chat:free")


def test_update_mappings_mutates_shared_list_reference(monkeypatch):
    monkeypatch.setattr(llm_service, "current_free_or_models", ["old/model:free"])
    shared_ref = llm_service.current_free_or_models
    monkeypatch.setattr(
        llm_service, "fetch_dynamic_models", lambda: ["new/model:free"]
    )
    llm_service.update_model_mappings()
    assert shared_ref == ["new/model:free"]


@pytest.mark.asyncio
async def test_show_model_selection_uses_dynamic_openrouter_models(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    from handlers import common_handlers
    from handlers.state import authorized_users

    monkeypatch.setattr(llm_service, "current_free_or_models", ["free/chat-model:free"])
    monkeypatch.setattr(common_handlers, "update_model_mappings", lambda: None)

    user_id = next(iter(authorized_users))
    update = MagicMock()
    update.effective_user.id = user_id
    update.callback_query = None
    update.effective_message.reply_text = AsyncMock()
    context = MagicMock()

    await common_handlers.show_model_selection(update, context)

    markup = update.effective_message.reply_text.await_args.kwargs["reply_markup"]
    buttons = [btn for row in markup.inline_keyboard for btn in row]
    labels = [btn.text for btn in buttons]
    callbacks = [btn.callback_data for btn in buttons]
    assert any("chat-model" in label for label in labels)
    assert "sel:o:100" in callbacks
    # Google Gemini должен идти первым, OpenRouter — после него.
    assert callbacks.index("sel:g:0") < callbacks.index("sel:o:100")
    assert callbacks.index("sel:g:2") < callbacks.index("sel:o:100")
