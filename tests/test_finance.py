import json
import time
import pytest

import finance


def test_apply_expense_logic_and_exact_shares():
    chat = 100
    finance.register_user(chat, "1", "Payer")
    finance.register_user(chat, "2", "User B")
    finance.register_user(chat, "3", "User C")

    result = finance.apply_expense(chat, "1", ["2", "3"], 1500)
    # 1500 / 3 = по 500 руб = 50000 копеек
    assert result["total_kopecks"] == 150000
    assert result["share_kopecks"] == 50000
    assert result["shares"]["1"] == 50000
    assert result["shares"]["2"] == 50000
    assert result["shares"]["3"] == 50000

    balances = finance.get_balances(chat)
    assert balances["2"]["1"] == 50000
    assert balances["3"]["1"] == 50000


def test_uneven_split_keeps_exact_total():
    chat = 100
    for uid in ("1", "2", "3"):
        finance.register_user(chat, uid, f"U{uid}")
    result = finance.apply_expense(chat, "1", ["2", "3"], 100)
    shares = result["shares"]
    assert sum(shares.values()) == 10000
    assert sorted(shares.values()) == [3333, 3333, 3334]


def test_mutual_offset_between_two_expenses():
    chat = 100
    finance.register_user(chat, "1", "User A")
    finance.register_user(chat, "2", "User B")

    finance.apply_expense(chat, "1", ["2"], 1000)  # B должен A 500
    assert finance.get_balances(chat)["2"]["1"] == 50000

    finance.apply_expense(chat, "2", ["1"], 400)   # A должен B 200 → нетто 300
    balances = finance.get_balances(chat)
    assert balances["2"]["1"] == 30000
    assert "1" not in balances or "2" not in balances.get("1", {})


def test_settle_debt_partial_and_validation():
    chat = 100
    finance.register_user(chat, "1", "A")
    finance.register_user(chat, "2", "B")
    finance.apply_expense(chat, "1", ["2"], 1000)

    ok, msg = finance.settle_debt(chat, "2", "1", -10)
    assert not ok
    ok, msg = finance.settle_debt(chat, "2", "1", 9999)
    assert not ok

    ok, msg = finance.settle_debt(chat, "2", "1", 200)
    assert ok
    assert finance.get_balances(chat)["2"]["1"] == 30000

    ok, msg = finance.settle_debt(chat, "2", "1", 300)
    assert ok
    assert finance.get_balances(chat) == {}


def test_history_undo_and_reversal():
    chat = 100
    finance.register_user(chat, "1", "A")
    finance.register_user(chat, "2", "B<test>")
    finance.apply_expense(chat, "1", ["2"], 1000, description="пицца")
    report = finance.get_detailed_report(chat)
    assert "B&lt;test&gt;" in report

    history = finance.get_history(chat)
    assert "пицца" in history

    ok, _ = finance.undo_last(chat, "1")
    assert ok
    assert finance.get_balances(chat) == {}
    history = finance.get_history(chat)
    assert "отмена" in history.lower()


def test_chats_are_isolated():
    finance.register_user(1, "1", "A")
    finance.register_user(1, "2", "B")
    finance.register_user(2, "1", "A")
    finance.register_user(2, "2", "B")
    finance.apply_expense(1, "1", ["2"], 100)
    assert finance.get_balances(1)["2"]["1"] == 5000
    assert finance.get_balances(2) == {}


def test_loan_without_split():
    chat = 100
    finance.register_user(chat, "1", "A")
    finance.register_user(chat, "2", "B")
    result = finance.apply_loan(chat, "1", "2", 10)
    assert result["mode"] == "loan"
    assert result["shares"] == {"1": 0, "2": 1000}
    assert finance.get_balances(chat) == {"2": {"1": 1000}}

    history = finance.get_history(chat)
    assert "дал в долг" in history
    assert "10 ₽" in history

    ok, _ = finance.undo_last(chat, "1")
    assert ok
    assert finance.get_balances(chat) == {}

    with pytest.raises(ValueError):
        finance.apply_loan(chat, "1", "1", 5)


def test_idempotency_key_prevents_double_charge():
    chat = 1
    finance.register_user(chat, "1", "A")
    finance.register_user(chat, "2", "B")
    first = finance.apply_expense(chat, "1", ["2"], 100, idempotency_key="k1")
    second = finance.apply_expense(chat, "1", ["2"], 100, idempotency_key="k1")
    assert second.get("duplicate") is True
    assert finance.get_balances(chat)["2"]["1"] == 5000


def test_drafts_ttl_and_claim():
    chat = 42
    token = finance.create_draft(chat, "1", "await_amount", ttl_seconds=60)
    draft = finance.get_active_draft(chat, "1", "await_amount")
    assert draft and draft["token"] == token

    # чужой не может забрать черновик
    assert finance.claim_draft(token, chat, "2") is None
    claimed = finance.claim_draft(token, chat, "1")
    assert claimed and claimed["token"] == token
    # повторно забрать нельзя
    assert finance.claim_draft(token, chat, "1") is None

    expired = finance.create_draft(chat, "1", "await_amount", ttl_seconds=-1)
    assert finance.get_draft(expired) is None


def test_legacy_json_migration(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({
        "10": {"name": "A", "debts": {}},
        "20": {"name": "B", "debts": {"10": 0.5}},
    }), encoding="utf-8")
    monkeypatch.setattr(finance, "LEGACY_JSON", legacy)
    monkeypatch.setattr(finance, "DB_FILE", tmp_path / "migrated.db")
    finance.init_db()
    assert finance.get_balances(finance.LEGACY_CHAT_ID)["20"]["10"] == 50
    # повторная инициализация не дублирует
    finance.init_db()
    assert finance.get_balances(finance.LEGACY_CHAT_ID)["20"]["10"] == 50
