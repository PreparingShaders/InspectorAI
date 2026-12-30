import os
import sys
import tempfile
from pathlib import Path

import pytest

# Гарантируем корень проекта в sys.path (B3): тесты запускаются из InspectorAI/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Модули тестов импортируют handlers.state/common_handlers ещё на этапе сбора,
# а state вызывает access.init() при импорте. Уводим его во временный файл,
# чтобы прогон тестов не трогал боевую access.db.
import access as _access  # noqa: E402
_access.DB_FILE = Path(tempfile.mkdtemp(prefix="inspectorgpt_tests_")) / "access.db"

# Фейковые переменные окружения, чтобы импорт модулей не зависел от .env/CI
os.environ.setdefault("InspectorGPT", "123456:TEST_TOKEN")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("OPEN_ROUTER_API_KEY", "test-openrouter-key")
os.environ.setdefault("ALLOWED_GROUP_IDS", "")
os.environ.setdefault("STREAMING_ENABLED", "0")
os.environ.setdefault("TTS_ENABLED", "0")


@pytest.fixture(autouse=True)
def isolate_storage(tmp_path, monkeypatch):
    """Все тесты работают только с временными файлами в tmp_path (B1/B2)."""
    import access
    import config
    import finance
    import nutrition
    import settings_store
    import transcription_cache
    import tts_cache
    import usage_limits
    import workouts

    monkeypatch.setattr(finance, "DB_FILE", tmp_path / "finance.db")
    monkeypatch.setattr(finance, "LEGACY_JSON", tmp_path / "finance_db.json")
    monkeypatch.setattr(nutrition, "DB_NAME", tmp_path / "nutrition.db")
    monkeypatch.setattr(workouts, "DB_NAME", tmp_path / "workouts.db")
    monkeypatch.setattr(settings_store, "DB_FILE", tmp_path / "settings.db")
    monkeypatch.setattr(access, "DB_FILE", tmp_path / "access.db")
    monkeypatch.setattr(transcription_cache, "DB_FILE", tmp_path / "transcription_cache.db")
    monkeypatch.setattr(tts_cache, "DB_FILE", tmp_path / "tts_cache.db")
    monkeypatch.setattr(usage_limits, "DB_FILE", tmp_path / "access.db")
    usage_limits.reset_state()
    access.init(config.ALLOWED_USER_IDS)
    yield tmp_path
