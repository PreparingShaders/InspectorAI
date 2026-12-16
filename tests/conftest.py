import os
import sys
from pathlib import Path

import pytest

# Гарантируем корень проекта в sys.path (B3): тесты запускаются из InspectorAI/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Фейковые переменные окружения, чтобы импорт модулей не зависел от .env/CI
os.environ.setdefault("InspectorGPT", "123456:TEST_TOKEN")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("OPEN_ROUTER_API_KEY", "test-openrouter-key")
os.environ.setdefault("ALLOWED_GROUP_IDS", "")
os.environ.setdefault("STREAMING_ENABLED", "0")


@pytest.fixture(autouse=True)
def isolate_storage(tmp_path, monkeypatch):
    """Все тесты работают только с временными файлами в tmp_path (B1/B2)."""
    import finance
    import nutrition
    import settings_store
    import workouts

    monkeypatch.setattr(finance, "DB_FILE", tmp_path / "finance.db")
    monkeypatch.setattr(finance, "LEGACY_JSON", tmp_path / "finance_db.json")
    monkeypatch.setattr(nutrition, "DB_NAME", tmp_path / "nutrition.db")
    monkeypatch.setattr(workouts, "DB_NAME", tmp_path / "workouts.db")
    monkeypatch.setattr(settings_store, "DB_FILE", tmp_path / "settings.db")
    yield tmp_path
