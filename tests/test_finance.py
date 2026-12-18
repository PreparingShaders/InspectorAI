import json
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


@pytest.mark.parametrize("text,expected", [
    ("счёт 1500", 150000),
    ("1 500", 150000),
    ("1,5к", 150000),
    ("2 тыс.", 200000),
    ("3 тысячи", 300000),
    ("1500,50", 150050),
])
def test_parse_amount_understands_spaces_and_thousands(text, expected):
    assert finance.parse_amount(text) == expected


@pytest.mark.asyncio
async def test_invoice_message_with_amount_immediately_opens_participants(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from handlers import finance_handlers as fh
    import config

    selector = AsyncMock()
    monkeypatch.setattr(fh, "send_participant_selector", selector)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=1, first_name="A"),
        effective_chat=SimpleNamespace(id=999),
    )
    handled = await fh.handle_group_finance(update, SimpleNamespace(), f"{config.TRIGGERS[0]} счёт 1500")
    assert handled is True
    selector.assert_awaited_once()
    assert selector.await_args.args[5] == 150000
    draft = finance.get_active_draft(999, 1)
    assert draft["kind"] == "select_participants"
    assert draft["amount_kopecks"] == 150000
    message.reply_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_debt_report_accepts_debt_spellings(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from handlers import finance_handlers as fh
    import config

    from unittest.mock import MagicMock
    report = MagicMock(return_value="<b>Долги</b>")
    monkeypatch.setattr(fh, "get_detailed_report", report)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=1, first_name="A"),
        effective_chat=SimpleNamespace(id=998),
    )
    for word in ("задолженность", "задолжность", "кто должен"):
        message.reply_text.reset_mock()
        handled = await fh.handle_group_finance(update, SimpleNamespace(), f"{config.TRIGGERS[0]} {word}")
        assert handled is True
        message.reply_text.assert_awaited_once_with("<b>Долги</b>", parse_mode="HTML")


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


def test_parse_share_input_amounts_and_weights():
    assert finance.parse_share_input("500 700 300", 150000, 3) == [50000, 70000, 30000]
    assert finance.parse_share_input("500; 700; 300", 150000, 3) == [50000, 70000, 30000]
    assert finance.parse_share_input("500, 700, 300", 150000, 3) == [50000, 70000, 30000]
    assert finance.parse_share_input("500,50 700,50 300", 150100, 3) == [50050, 70050, 30000]
    assert finance.parse_share_input("1:2:1", 150000, 3) == [37500, 75000, 37500]
    assert finance.parse_share_input("0,5:1:0,5", 150000, 3) == [37500, 75000, 37500]
    # Остаток в копейках уходит первым участникам с наибольшей дробной частью.
    assert finance.parse_share_input("1:1:1", 10000, 3) == [3334, 3333, 3333]


@pytest.mark.parametrize("text,total,people", [
    ("", 150000, 3),
    ("500 700", 150000, 3),
    ("500 700 400", 150000, 3),
    ("500 700 300 1", 150000, 3),
    ("500 abc 300", 150000, 3),
    ("500,123 700 300", 150050, 3),
    ("1:2", 150000, 3),
    ("0:0:0", 150000, 3),
    ("-1:2:1", 150000, 3),
    ("1:abc:1", 150000, 3),
    ("100 100 100", 150000, 2),
])
def test_parse_share_input_rejects_invalid_input(text, total, people):
    with pytest.raises(ValueError):
        finance.parse_share_input(text, total, people)


def test_apply_expense_with_custom_shares():
    chat = 100
    for uid, name in (("1", "A"), ("2", "B"), ("3", "C")):
        finance.register_user(chat, uid, name)

    result = finance.apply_expense(
        chat, "1", ["2", "3"], 1500,
        custom_shares={"1": 50000, "2": 70000, "3": 30000},
    )
    assert result["unequal"] is True
    assert result["share_kopecks"] is None
    assert result["shares"] == {"1": 50000, "2": 70000, "3": 30000}

    balances = finance.get_balances(chat)
    assert balances["2"]["1"] == 70000
    assert balances["3"]["1"] == 30000
    history = finance.get_history(chat)
    assert "B</b> — 700 ₽" in history
    assert "C</b> — 300 ₽" in history


@pytest.mark.parametrize("shares", [
    {"1": 50000, "2": 50000, "3": 40000},          # сумма не сходится
    {"1": 100000, "2": 50000},                     # не хватает участника
    {"1": 50000, "2": 50000, "3": 50000, "4": 0},  # лишний участник
    {"1": 50000, "2": 70000, "3": -1},             # отрицательная доля
    {"1": 50000, "2": 70000, "3": "30000"},        # не число
    {"1": 50000, "2": 70000, "3": True},           # bool — не доля
])
def test_apply_expense_rejects_invalid_custom_shares(shares):
    chat = 101
    for uid, name in (("1", "A"), ("2", "B"), ("3", "C")):
        finance.register_user(chat, uid, name)
    with pytest.raises(ValueError):
        finance.apply_expense(chat, "1", ["2", "3"], 1500, custom_shares=shares)
    assert finance.get_balances(chat) == {}


@pytest.mark.asyncio
async def test_await_shares_message_updates_draft(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from handlers import finance_handlers as fh

    chat = 555
    for uid, name in (("1", "A"), ("2", "B"), ("3", "C")):
        finance.register_user(chat, uid, name)
    token = finance.create_draft(
        chat, "1", "select_participants", amount_kopecks=150000,
        participants=["2", "3"],
    )
    finance.update_draft(token, kind="await_shares")
    selector = AsyncMock()
    monkeypatch.setattr(fh, "send_participant_selector", selector)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=1, first_name="A"),
        effective_chat=SimpleNamespace(id=chat),
    )

    # Ошибка ввода не теряет черновик и не даёт подтвердить расход.
    assert await fh.handle_group_finance(update, SimpleNamespace(), "500 700") is True
    assert finance.get_active_draft(chat, 1)["kind"] == "await_shares"
    assert "Нужно 3 сумм" in message.reply_text.await_args.args[0]
    selector.assert_not_awaited()

    message.reply_text.reset_mock()
    assert await fh.handle_group_finance(update, SimpleNamespace(), "500 700 300") is True
    selector.assert_awaited_once()
    draft = finance.get_draft(token)
    assert draft["kind"] == "select_participants"
    assert draft["shares"] == {"1": 50000, "2": 70000, "3": 30000}


@pytest.mark.asyncio
async def test_confirm_applies_custom_shares_from_draft():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from handlers import finance_handlers as fh

    chat = 556
    for uid, name in (("1", "A"), ("2", "B"), ("3", "C")):
        finance.register_user(chat, uid, name)
    token = finance.create_draft(
        chat, "1", "select_participants", amount_kopecks=150000,
        participants=["2", "3"], shares={"1": 50000, "2": 70000, "3": 30000},
    )
    query = SimpleNamespace(
        data=f"f_confirm:{token}",
        from_user=SimpleNamespace(id=1),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_chat=SimpleNamespace(id=chat),
    )
    assert await fh.handle_finance_callback(update, SimpleNamespace()) is True
    text = query.edit_message_text.await_args.args[0]
    assert "Доли:" in text
    assert "700 ₽" in text and "300 ₽" in text
    assert finance.get_balances(chat)["2"]["1"] == 70000
    assert finance.get_balances(chat)["3"]["1"] == 30000


@pytest.mark.asyncio
async def test_group_finance_draft_input_works_without_trigger(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from handlers import common_handlers
    import access

    access.ensure_user(1)
    finance_handler = AsyncMock(return_value=True)
    process_mock = AsyncMock()
    monkeypatch.setattr(common_handlers, "handle_group_finance", finance_handler)
    monkeypatch.setattr(common_handlers, "process_llm", process_mock)
    message = SimpleNamespace(
        text="500 700 300", caption=None, photo=None,
        forward_origin=None, reply_to_message=None,
        message_thread_id=None, reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=1, first_name="A"),
        effective_chat=SimpleNamespace(id=-100, type="group"),
    )
    await common_handlers.handle_group(update, SimpleNamespace())
    finance_handler.assert_awaited_once()
    assert finance_handler.await_args.args[2] == "500 700 300"
    process_mock.assert_not_awaited()


def test_idempotency_key_prevents_double_charge():
    chat = 1
    finance.register_user(chat, "1", "A")
    finance.register_user(chat, "2", "B")
    finance.apply_expense(chat, "1", ["2"], 100, idempotency_key="k1")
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
