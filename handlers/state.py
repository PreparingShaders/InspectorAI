import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ALLOWED_USER_IDS, normalize_character, normalize_tts_voice, TTS_VOICE
import access
from settings_store import load_all_settings, save_setting

# Global state for the application
# Живой set активных пользователей из access.db (стартовые админы — ALLOWED_USER_IDS).
authorized_users = access.init(ALLOWED_USER_IDS)
user_selected_model = {}
user_selected_nutrition_model = {}
user_selected_provider = {}
# Выбранный стиль общения (характер): {user_id: "mentor"|"jarvis"|"friend"|"analyst"}.
# Отсутствие записи означает стиль по умолчанию (config.DEFAULT_CHARACTER).
user_character: dict[int, str] = {}
# Озвучка ответов (TTS): включена ли у пользователя и каким голосом.
user_voice_replies: dict[int, bool] = {}
user_tts_voice: dict[int, str] = {}


def load_user_settings() -> None:
    """Загружает сохранённые выборы моделей и стиля из БД (переживают рестарт)."""
    try:
        rows = load_all_settings()
    except Exception:
        return
    for uid, row in rows.items():
        if row.get("selected_model"):
            user_selected_model[uid] = row["selected_model"]
        if row.get("selected_nutrition_model"):
            user_selected_nutrition_model[uid] = row["selected_nutrition_model"]
        if row.get("selected_provider"):
            user_selected_provider[uid] = row["selected_provider"]
        if row.get("character"):
            user_character[uid] = normalize_character(row["character"])
        if str(row.get("voice_replies") or "").lower() in ("1", "true", "yes", "on"):
            user_voice_replies[uid] = True
        if row.get("tts_voice"):
            user_tts_voice[uid] = normalize_tts_voice(row["tts_voice"])


# ─── Единый слой доступа к настройкам пользователя ───────────────────────────
# in-memory словари выше — кэш; все изменения сохраняются в settings.db.

def get_selected_model(user_id: int) -> str | None:
    return user_selected_model.get(int(user_id))


def set_selected_model(user_id: int, model: str | None, provider: str | None = None) -> None:
    uid = int(user_id)
    if model:
        user_selected_model[uid] = model
    else:
        user_selected_model.pop(uid, None)
    save_setting(uid, "selected_model", model)
    if model is None or provider is not None:
        if provider:
            user_selected_provider[uid] = provider
        else:
            user_selected_provider.pop(uid, None)
        save_setting(uid, "selected_provider", provider)


def get_selected_provider(user_id: int) -> str | None:
    return user_selected_provider.get(int(user_id))


def get_selected_nutrition_model(user_id: int) -> str | None:
    return user_selected_nutrition_model.get(int(user_id))


def set_selected_nutrition_model(user_id: int, model: str | None) -> None:
    uid = int(user_id)
    if model:
        user_selected_nutrition_model[uid] = model
    else:
        user_selected_nutrition_model.pop(uid, None)
    save_setting(uid, "selected_nutrition_model", model)


def get_user_character(user_id: int, *, default: bool = True) -> str | None:
    value = user_character.get(int(user_id))
    if value is None and not default:
        return None
    return normalize_character(value)


def set_user_character(user_id: int, key: str) -> None:
    uid = int(user_id)
    normalized = normalize_character(key)
    user_character[uid] = normalized
    save_setting(uid, "character", normalized)


def get_voice_replies(user_id: int) -> bool:
    return bool(user_voice_replies.get(int(user_id), False))


def set_voice_replies(user_id: int, enabled: bool) -> None:
    uid = int(user_id)
    if enabled:
        user_voice_replies[uid] = True
    else:
        user_voice_replies.pop(uid, None)
    save_setting(uid, "voice_replies", "1" if enabled else "0")


def get_tts_voice(user_id: int) -> str:
    return normalize_tts_voice(user_tts_voice.get(int(user_id)) or TTS_VOICE)


def set_tts_voice(user_id: int, voice: str) -> str:
    uid = int(user_id)
    normalized = normalize_tts_voice(voice)
    user_tts_voice[uid] = normalized
    save_setting(uid, "tts_voice", normalized)
    return normalized
