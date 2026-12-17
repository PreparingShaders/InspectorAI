import sqlite3

import backup
import paths
import settings_store


def test_settings_persist_between_restarts():
    settings_store.save_setting(101, "selected_model", "gemini-2.5-flash")
    settings_store.save_setting(101, "selected_provider", "gemini")
    data = settings_store.load_all_settings()
    assert data[101]["selected_model"] == "gemini-2.5-flash"
    assert data[101]["selected_provider"] == "gemini"

    settings_store.save_setting(101, "selected_model", None)
    assert settings_store.load_all_settings()[101]["selected_model"] is None


def test_backup_creates_db_copies(tmp_path, monkeypatch):
    db_path = tmp_path / "finance.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()

    monkeypatch.setattr(paths, "FINANCE_DB", db_path)
    monkeypatch.setattr(paths, "NUTRITION_DB", tmp_path / "missing_nutrition.db")
    monkeypatch.setattr(paths, "WORKOUTS_DB", tmp_path / "missing_workouts.db")
    monkeypatch.setattr(paths, "SETTINGS_DB", tmp_path / "missing_settings.db")
    monkeypatch.setattr(paths, "FINANCE_LEGACY_JSON", tmp_path / "missing.json")

    created = backup.make_backups(tmp_path / "backups")
    assert len(created) == 1
    assert created[0].exists()
    check = sqlite3.connect(created[0])
    assert check.execute("SELECT x FROM t").fetchone()[0] == 1
    check.close()
