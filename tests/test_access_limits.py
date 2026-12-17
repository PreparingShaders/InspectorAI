from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import access
import config
import llm_service
import usage_limits


ADMIN_ID = config.ALLOWED_USER_IDS[0]
USER_ID = 555000111


def test_bootstrap_admins_from_allowed_ids():
    assert access.is_admin(ADMIN_ID)
    assert ADMIN_ID in access.init(config.ALLOWED_USER_IDS)
    assert not access.is_authorized(USER_ID)


def test_ensure_user_self_registers_regular_with_base_limit():
    active = access.init(config.ALLOWED_USER_IDS)
    assert not access.is_authorized(USER_ID)

    user = access.ensure_user(USER_ID, username="vasya", first_name="Вася")
    assert user is not None
    assert user.role == "user"
    assert user.status == "active"
    assert user.added_by == access.SELF_REGISTERED
    assert access.is_authorized(USER_ID)
    assert not access.is_admin(USER_ID)
    assert USER_ID in active
    assert usage_limits.get_user_limit(USER_ID) == config.DAILY_CREDIT_LIMIT

    # Повторный вызов не меняет роль, но обновляет имя.
    access.set_role(USER_ID, "admin")
    updated = access.ensure_user(USER_ID, username="vasya2", first_name="Вася")
    assert updated.role == "admin"
    assert updated.username == "vasya2"


def test_ensure_user_respects_blocked_removed_and_purged():
    active = access.init(config.ALLOWED_USER_IDS)
    access.ensure_user(USER_ID)
    assert access.is_authorized(USER_ID)

    access.set_blocked(USER_ID, True)
    blocked = access.ensure_user(USER_ID, username="x")
    assert blocked.status == "blocked"
    assert not access.is_authorized(USER_ID)
    assert USER_ID not in active

    access.set_blocked(USER_ID, False)
    access.remove_user(USER_ID)
    removed = access.ensure_user(USER_ID, username="x")
    assert removed.status == "removed"
    assert not access.is_authorized(USER_ID)
    assert USER_ID not in active

    access.delete_user(USER_ID)
    assert access.ensure_user(USER_ID, username="x") is None
    assert access.get_user(USER_ID) is None
    assert USER_ID not in active

    # Админ может вернуть доступ вручную.
    access.add_user(USER_ID, added_by=ADMIN_ID)
    assert access.is_authorized(USER_ID)


def test_register_visitor_auto_registers_and_ignores_bots():
    from types import SimpleNamespace
    import asyncio
    import main

    update = SimpleNamespace(
        effective_user=SimpleNamespace(
            id=USER_ID, username="newbie", first_name="Новичок", is_bot=False
        )
    )
    asyncio.run(main.register_visitor(update, SimpleNamespace()))
    user = access.get_user(USER_ID)
    assert user and user.role == "user" and user.status == "active"
    assert access.is_authorized(USER_ID)

    bot_id = USER_ID + 1
    asyncio.run(main.register_visitor(SimpleNamespace(
        effective_user=SimpleNamespace(
            id=bot_id, username="bot", first_name="Bot", is_bot=True
        )
    ), SimpleNamespace()))
    assert access.get_user(bot_id) is None


def test_add_block_unblock_remove_updates_active_set():
    active = access.init(config.ALLOWED_USER_IDS)

    access.add_user(USER_ID, username="vasya", first_name="Вася", added_by=ADMIN_ID)
    assert access.is_authorized(USER_ID)
    assert not access.is_admin(USER_ID)
    assert USER_ID in active

    access.set_blocked(USER_ID, True)
    assert access.is_blocked(USER_ID)
    assert not access.is_authorized(USER_ID)
    assert USER_ID not in active

    access.set_blocked(USER_ID, False)
    assert access.is_authorized(USER_ID)
    assert USER_ID in active

    assert access.remove_user(USER_ID)
    assert not access.is_authorized(USER_ID)
    assert USER_ID not in active


def test_config_admin_sync_removes_stale_bootstrapped_admins():
    active = access.init([1001, 1002, 1003])
    assert {1001, 1002, 1003} <= active

    # Админ, выданный через панель (added_by заполнен), не привязан к конфигу.
    access.add_user(2001, role="admin", added_by=1001)
    assert 2001 in active

    # Стартовый админ, разжалованный в пользователя, всё равно управляется конфигом.
    access.set_role(1003, "user")

    access.init([1001])
    assert access.get_user(1002) is None
    assert access.get_user(1003) is None
    assert 1002 not in active and 1003 not in active
    assert access.is_admin(1001)
    assert 2001 in active and access.is_admin(2001)


def test_delete_user_hard_removes_access():
    access.add_user(USER_ID)
    assert access.delete_user(USER_ID)
    assert access.get_user(USER_ID) is None
    assert USER_ID not in access.init(config.ALLOWED_USER_IDS)


@pytest.mark.asyncio
async def test_begin_denies_removed_and_unregistered(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    with pytest.raises(usage_limits.UsageDenied):
        await usage_limits.begin(USER_ID + 77, "chat")

    access.ensure_user(USER_ID)
    access.remove_user(USER_ID)
    with pytest.raises(usage_limits.UsageDenied) as exc:
        await usage_limits.begin(USER_ID, "chat")
    assert "отозван" in str(exc.value).lower()


def test_demoted_config_admin_stays_user_after_restart():
    access.init([1001, 1002])
    assert access.is_admin(1002)

    access.set_role(1002, "user")
    # Рестарт с тем же конфигом не должен возвращать права.
    active = access.init([1001, 1002])
    assert not access.is_admin(1002)
    assert access.is_authorized(1002)
    assert 1002 in active


def test_blocked_config_admin_stays_blocked_after_restart():
    access.init([1001, 1002])
    access.set_blocked(1002, True)
    active = access.init([1001, 1002])
    assert access.is_blocked(1002)
    assert not access.is_authorized(1002)
    assert 1002 not in active


def test_purged_config_admin_is_not_resurrected_after_restart():
    access.init([1001, 1002])
    assert access.delete_user(1002)
    active = access.init([1001, 1002])
    assert access.get_user(1002) is None
    assert 1002 not in active


def test_config_admin_removed_from_config_then_readded_gets_bootstrap_again():
    access.init([1001, 1002])
    access.init([1001])
    assert access.get_user(1002) is None
    # Если ID убрали из конфига и позже вернули — он снова стартовый админ.
    access.init([1001, 1002])
    assert access.is_admin(1002)


def test_pro_role_is_unlimited_but_not_admin():
    access.add_user(USER_ID, role="pro")
    assert access.is_pro(USER_ID)
    assert access.has_unlimited_access(USER_ID)
    assert not access.is_admin(USER_ID)
    assert usage_limits.get_user_limit(USER_ID) is None

    # Рестарт не должен менять роль PRO.
    active = access.init(config.ALLOWED_USER_IDS)
    assert access.is_pro(USER_ID)
    assert USER_ID in active

    access.set_role(USER_ID, "user")
    assert not access.is_pro(USER_ID)
    assert usage_limits.get_user_limit(USER_ID) == config.DAILY_CREDIT_LIMIT


@pytest.mark.asyncio
async def test_pro_ignores_daily_limit_and_global_fuse(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(config, "GLOBAL_DAILY_CREDIT_LIMIT", 1)
    access.add_user(USER_ID, role="pro")
    access.set_daily_limit(USER_ID, 0)

    ticket = await usage_limits.begin(USER_ID, "full_analysis")
    await ticket.commit()
    assert usage_limits.get_user_used(USER_ID)[0] == config.CREDIT_COSTS["full_analysis"]


@pytest.mark.asyncio
async def test_user_status_text_shows_remaining_for_user_and_unlimited_for_pro(monkeypatch):
    from handlers import admin_handlers as ah

    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    access.ensure_user(USER_ID)
    text = ah._user_status_text(USER_ID)
    assert "Пользователь" in text and "Активен" in text
    assert "Кредит — это внутренний балл бота" in text
    assert f"Лимит на сегодня: {config.DAILY_CREDIT_LIMIT} кредитов" in text
    assert f"Осталось: <b>{config.DAILY_CREDIT_LIMIT}</b> кредитов" in text
    assert "0 кредитов на 0 запросов" in text
    assert " кр." not in text and " зап." not in text
    assert "/pro" in text and "Обычный чат" in text

    access.set_daily_limit(USER_ID, 10)
    ticket = await usage_limits.begin(USER_ID, "inspector")
    await ticket.commit()
    text = ah._user_status_text(USER_ID)
    assert "Лимит на сегодня: 10 кредитов" in text
    assert "Вы потратили сегодня: 3 кредита на 1 запрос" in text
    assert "Осталось: <b>7</b> кредитов" in text

    access.set_role(USER_ID, "pro")
    pro_text = ah._user_status_text(USER_ID)
    assert "PRO" in pro_text and "без ограничений" in pro_text.lower()
    assert "Осталось:" not in pro_text

    admin_text = ah._user_status_text(ADMIN_ID)
    assert "Администратор" in admin_text and "без ограничений" in admin_text.lower()

    assert ah._user_status_text(USER_ID + 999) is None


@pytest.mark.asyncio
async def test_status_command_replies_and_denies_blocked():
    from handlers import admin_handlers as ah

    access.ensure_user(USER_ID)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=USER_ID),
        effective_message=message,
    )
    await ah.limit_command(update, SimpleNamespace())
    kwargs = message.reply_text.await_args.kwargs
    assert kwargs["parse_mode"] == "HTML"
    assert "Ваш статус" in message.reply_text.await_args.args[0]

    access.set_blocked(USER_ID, True)
    message.reply_text.reset_mock()
    await ah.limit_command(update, SimpleNamespace())
    assert "заблокирован" in message.reply_text.await_args.args[0].lower()


def test_role_and_daily_limit_override():
    access.add_user(USER_ID, role="user")
    assert access.set_role(USER_ID, "admin")
    assert access.is_admin(USER_ID)
    assert usage_limits.get_user_limit(USER_ID) is None

    assert access.set_role(USER_ID, "user")
    assert access.set_daily_limit(USER_ID, 7)
    assert usage_limits.get_user_limit(USER_ID) == 7
    assert access.set_daily_limit(USER_ID, None)
    assert usage_limits.get_user_limit(USER_ID) == config.DAILY_CREDIT_LIMIT


@pytest.mark.asyncio
async def test_begin_commit_charges_and_refund_returns(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 10)

    ticket = await usage_limits.begin(USER_ID, "chat")
    await ticket.commit()
    assert usage_limits.get_user_used(USER_ID) == (1, 1)

    # Пока идёт запрос, второй параллельный запрещён.
    t2 = await usage_limits.begin(USER_ID, "inspector", skip_cooldown=True)
    with pytest.raises(usage_limits.UsageDenied):
        await usage_limits.begin(USER_ID, "chat", skip_cooldown=True)
    await t2.refund()
    assert usage_limits.get_user_used(USER_ID) == (1, 1)


@pytest.mark.asyncio
async def test_daily_limit_exceeded_and_admin_unlimited(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(config, "GLOBAL_DAILY_CREDIT_LIMIT", 0)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 3)

    t1 = await usage_limits.begin(USER_ID, "inspector")
    await t1.commit()  # 3 кредита
    with pytest.raises(usage_limits.UsageDenied) as exc:
        await usage_limits.begin(USER_ID, "chat", skip_cooldown=True)
    assert "лимит" in str(exc.value).lower()
    assert usage_limits.get_user_used(USER_ID) == (3, 1)

    # Администратор не ограничивается личным лимитом.
    t_admin = await usage_limits.begin(ADMIN_ID, "full_analysis")
    await t_admin.commit()
    assert usage_limits.get_user_used(ADMIN_ID)[0] == config.CREDIT_COSTS["full_analysis"]


@pytest.mark.asyncio
async def test_global_limit_and_blocked(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(config, "GLOBAL_DAILY_CREDIT_LIMIT", 1)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 100)

    t1 = await usage_limits.begin(USER_ID, "chat")
    await t1.commit()  # глобально 1/1

    other = USER_ID + 1
    access.add_user(other)
    with pytest.raises(usage_limits.UsageDenied) as exc:
        await usage_limits.begin(other, "chat", skip_cooldown=True)
    assert "общий" in str(exc.value).lower()

    access.set_blocked(other, True)
    with pytest.raises(usage_limits.UsageDenied) as exc:
        await usage_limits.begin(other, "chat", skip_cooldown=True)
    assert "заблокирован" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_cooldown(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 10.0)
    access.add_user(USER_ID)
    t1 = await usage_limits.begin(USER_ID, "chat")
    await t1.commit()
    with pytest.raises(usage_limits.UsageDenied) as exc:
        await usage_limits.begin(USER_ID, "chat")
    assert "часто" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_process_llm_denies_when_limit_is_zero(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 0)

    inner = AsyncMock(return_value="ответ")
    monkeypatch.setattr(llm_service, "_process_llm_inner", inner)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=USER_ID),
        effective_chat=SimpleNamespace(id=100, type="private"),
    )
    reply = await llm_service.process_llm(update, context, "привет", mode="chat")
    assert reply == ""
    inner.assert_not_awaited()
    sent_text = context.bot.send_message.await_args.kwargs["text"]
    assert "лимит" in sent_text.lower()
    assert usage_limits.get_user_used(USER_ID) == (0, 0)


@pytest.mark.asyncio
async def test_process_llm_charges_once_and_refunds_on_failure(monkeypatch):
    monkeypatch.setattr(config, "REQUEST_COOLDOWN_SECONDS", 0.0)
    access.add_user(USER_ID)
    access.set_daily_limit(USER_ID, 10)

    context = MagicMock()
    context.bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=USER_ID),
        effective_chat=SimpleNamespace(id=100, type="private"),
    )

    monkeypatch.setattr(llm_service, "_process_llm_inner", AsyncMock(return_value="ответ"))
    assert await llm_service.process_llm(update, context, "привет", mode="chat") == "ответ"
    assert usage_limits.get_user_used(USER_ID) == (1, 1)

    monkeypatch.setattr(llm_service, "_process_llm_inner", AsyncMock(return_value=""))
    assert await llm_service.process_llm(update, context, "привет", mode="chat", skip_cooldown=True) == ""
    assert usage_limits.get_user_used(USER_ID) == (1, 1)
    assert usage_limits._inflight.get(USER_ID) is None
