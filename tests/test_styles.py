from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import access
import config
import settings_store
from handlers import admin_handlers as ah
from handlers import style_handlers as sh
from handlers.state import user_character
import llm_service


@pytest.fixture(autouse=True)
def _clean_characters():
    user_character.clear()
    yield
    user_character.clear()


def test_default_character_is_mentor_and_prompts_differ():
    assert config.DEFAULT_CHARACTER == "mentor"
    assert set(config.PROMPT_CHARACTERS) == {"mentor", "jarvis", "friend", "analyst"}
    default_prompt = config.get_system_prompt("chat")
    assert "наставник" in default_prompt
    assert "полезным" in default_prompt
    assert "правильный, точный" in default_prompt
    assert default_prompt != config.get_system_prompt("chat", "jarvis")
    assert "аналитик" in config.get_system_prompt("chat", "analyst")
    # Неизвестный ключ безопасно падает на стиль по умолчанию
    assert config.normalize_character("nope") == "mentor"


def test_character_persists_in_settings():
    settings_store.save_setting(101, "character", "friend")
    assert settings_store.load_all_settings()[101]["character"] == "friend"


def test_llm_uses_user_character():
    update = SimpleNamespace(effective_user=SimpleNamespace(id=42))
    assert llm_service._get_user_character(update) is None
    user_character[42] = "analyst"
    assert llm_service._get_user_character(update) == "analyst"


@pytest.mark.asyncio
async def test_private_style_callback_saves_selection():
    uid = config.ALLOWED_USER_IDS[0]
    q = SimpleNamespace(
        from_user=SimpleNamespace(id=uid),
        data="sty:jarvis",
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    ok = await sh.handle_style_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    assert ok
    assert user_character[uid] == "jarvis"
    assert settings_store.load_all_settings()[uid]["character"] == "jarvis"
    q.edit_message_text.assert_awaited()
    assert "Джарвис" in q.edit_message_text.await_args.args[0]


@pytest.mark.asyncio
async def test_admin_can_switch_style_for_user():
    admin_id = config.ALLOWED_USER_IDS[0]
    target_id = 555000333
    access.add_user(target_id, username="target_style")
    q = SimpleNamespace(
        from_user=SimpleNamespace(id=admin_id),
        data=f"adm:style:{target_id}:analyst",
        message=SimpleNamespace(chat=SimpleNamespace(type="private"), reply_text=AsyncMock()),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    await ah.admin_callback(SimpleNamespace(callback_query=q), SimpleNamespace())
    assert settings_store.load_all_settings()[target_id]["character"] == "analyst"
    assert user_character[target_id] == "analyst"
    text = q.edit_message_text.await_args.args[0]
    assert "Аналитик" in text
    kb_callbacks = [
        btn.callback_data for row in q.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard
        for btn in row
    ]
    assert f"adm:style:{target_id}:jarvis" in kb_callbacks
