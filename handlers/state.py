import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ALLOWED_USER_IDS
from settings_store import load_all_settings

# Global state for the application
authorized_users = set(ALLOWED_USER_IDS)
user_selected_model = {}
user_selected_nutrition_model = {}
user_selected_provider = {}


def load_user_settings() -> None:
    """Загружает сохранённые выборы моделей из БД (переживают рестарт)."""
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
