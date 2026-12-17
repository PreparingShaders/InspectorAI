import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import utils


@pytest.fixture(autouse=True)
def _no_real_instagram_download(monkeypatch):
    """В тестах не ходим в Instagram: по умолчанию скачивание недоступно."""
    async def fail(url, dest_dir):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(utils, "download_instagram_reel", fail)


def test_single_instagram_reel_url_detection():
    url = "https://www.instagram.com/reel/Dg8X35Gq3VH/?igsh=abc"
    assert utils._single_instagram_reel_url(url) == (
        "https://www.instagram.com/reel/Dg8X35Gq3VH/"
    )
    assert utils._single_instagram_reel_url("Смотри " + url + " и всё") == (
        "https://www.instagram.com/reel/Dg8X35Gq3VH/"
    )
    assert utils._single_instagram_reel_url(
        "https://www.instagram.com/p/ABC123/"
    ) is None
    assert utils._single_instagram_reel_url(
        url + " https://x.com/user/status/1"
    ) is None
    assert utils._single_instagram_reel_url(
        "https://x.com/user/status/1"
    ) is None


def test_single_instagram_reel_url_handles_duplicates_and_invisible_chars():
    url = "https://www.instagram.com/reel/Dg8X35Gq3VH/?igsh=abc"
    duplicate = f"{url}\n{url}"
    assert utils._single_instagram_reel_url(duplicate) == (
        "https://www.instagram.com/reel/Dg8X35Gq3VH/"
    )
    with_invisible = f"\u200b{url}\u200b"
    assert utils._single_instagram_reel_url(with_invisible) == (
        "https://www.instagram.com/reel/Dg8X35Gq3VH/"
    )


@pytest.mark.asyncio
async def test_instagram_reel_sends_native_video(tmp_path, monkeypatch):
    utils._linkfix_store.clear()
    video_path = tmp_path / "reel.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)
    calls = {}

    async def fake_download(url, dest_dir, progress_callback=None):
        calls["url"] = url
        calls["dest_dir"] = dest_dir
        calls["progress_callback"] = progress_callback
        if progress_callback is not None:
            progress_callback({"status": "finished", "percent": 100})
        return {
            "path": str(video_path),
            "width": 720,
            "height": 1280,
            "duration": 12,
            "uploader": None,
            "title": "Reel",
            "webpage_url": url,
        }

    monkeypatch.setattr(utils, "download_instagram_reel", fake_download)
    message = SimpleNamespace(
        text=(
            "Смотри https://www.instagram.com/reel/Dg8X35Gq3VH/"
            "?igsh=abc и всё"
        ),
        caption=None,
        from_user=SimpleNamespace(id=list(utils.authorized_users)[0], first_name="Алексей"),
        chat_id=123,
        message_thread_id=55,
        delete=AsyncMock(),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_video=AsyncMock(return_value=SimpleNamespace(message_id=88)),
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=99)),
            edit_message_text=AsyncMock(),
            delete_message=AsyncMock(),
        )
    )
    update = SimpleNamespace(message=message, edited_message=None)

    with pytest.raises(Exception) as exc_info:
        await utils.link_fixer_logic(update, context)
    assert exc_info.value.__class__.__name__ == "ApplicationHandlerStop"

    assert calls["url"] == "https://www.instagram.com/reel/Dg8X35Gq3VH/"
    assert calls["dest_dir"]
    assert callable(calls["progress_callback"])
    kwargs = context.bot.send_video.await_args.kwargs
    assert kwargs["chat_id"] == 123
    assert kwargs["video"] == str(video_path)
    assert kwargs["parse_mode"] == "HTML"
    assert kwargs["supports_streaming"] is True
    assert kwargs["message_thread_id"] == 55
    assert kwargs["width"] == 720
    assert kwargs["height"] == 1280
    assert kwargs["duration"] == 12
    assert "От" in kwargs["caption"] and "Алексей" in kwargs["caption"]
    assert "Смотри" in kwargs["caption"] and "и всё" in kwargs["caption"]
    assert (
        'href="https://www.instagram.com/reel/Dg8X35Gq3VH/"'
        in kwargs["caption"]
    )
    assert "igsh" not in kwargs["caption"]
    message.delete.assert_awaited_once()
    # Индикация: сначала статус скачивания, затем смена на отправку, затем удаление.
    status_kwargs = context.bot.send_message.await_args.kwargs
    assert "⏳" in status_kwargs["text"]
    assert status_kwargs["chat_id"] == 123
    assert status_kwargs["message_thread_id"] == 55
    edits = [c.kwargs for c in context.bot.edit_message_text.await_args_list]
    assert edits and edits[-1]["text"].startswith("📤")
    assert edits[-1]["chat_id"] == 123
    assert edits[-1]["message_id"] == 99
    delete_kwargs = context.bot.delete_message.await_args.kwargs
    assert delete_kwargs == {"chat_id": 123, "message_id": 99}


@pytest.mark.asyncio
async def test_reel_progress_does_not_overwrite_upload_status(tmp_path, monkeypatch):
    utils._linkfix_store.clear()
    monkeypatch.setattr(utils, "_REEL_PROGRESS_INTERVAL", 0.01)
    video_path = tmp_path / "reel.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)

    async def fake_download(url, dest_dir, progress_callback=None):
        progress_callback({"status": "downloading", "percent": 40})
        await asyncio.sleep(0.04)
        progress_callback({"status": "downloading", "percent": 80})
        return {"path": str(video_path)}

    monkeypatch.setattr(utils, "download_instagram_reel", fake_download)
    edits: list[str] = []

    async def edit_message_text(**kwargs):
        edits.append(kwargs["text"])

    async def slow_send_video(**kwargs):
        # Пока видео загружается в Telegram, фоновый прогресс не должен
        # возвращать статус «Скачиваю…».
        await asyncio.sleep(0.08)
        return SimpleNamespace(message_id=88)

    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=99)),
            send_video=AsyncMock(side_effect=slow_send_video),
            edit_message_text=AsyncMock(side_effect=edit_message_text),
            delete_message=AsyncMock(),
        )
    )
    message = SimpleNamespace(
        text="https://www.instagram.com/reel/Dg8X35Gq3VH/?igsh=abc",
        caption=None,
        from_user=SimpleNamespace(id=list(utils.authorized_users)[0], first_name="Алексей"),
        chat_id=123,
        message_thread_id=None,
        delete=AsyncMock(),
    )
    update = SimpleNamespace(message=message, edited_message=None)

    with pytest.raises(Exception) as exc_info:
        await utils.link_fixer_logic(update, context)
    assert exc_info.value.__class__.__name__ == "ApplicationHandlerStop"

    # Прогресс во время скачивания показывался...
    assert any(t.startswith("⏳") and t.endswith("%") for t in edits)
    # ...но после перехода к отправке статус «Скачиваю…» больше не появлялся.
    upload_idx = next(i for i, t in enumerate(edits) if t.startswith("📤"))
    assert all("⏳" not in t for t in edits[upload_idx + 1:])
    assert edits[-1].startswith("📤")


@pytest.mark.asyncio
async def test_instagram_reel_send_failure_falls_back_to_link(tmp_path, monkeypatch):
    utils._linkfix_store.clear()
    video_path = tmp_path / "reel.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128)

    async def fake_download(url, dest_dir, progress_callback=None):
        return {"path": str(video_path)}

    monkeypatch.setattr(utils, "download_instagram_reel", fake_download)
    message = SimpleNamespace(
        text="https://www.instagram.com/reel/Dg8X35Gq3VH/?igsh=abc",
        caption=None,
        from_user=SimpleNamespace(id=list(utils.authorized_users)[0], first_name="Алексей"),
        chat_id=123,
        message_thread_id=None,
        delete=AsyncMock(),
    )
    sent = SimpleNamespace(message_id=77)
    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_video=AsyncMock(side_effect=RuntimeError("too big")),
            send_message=AsyncMock(return_value=sent),
            edit_message_text=AsyncMock(),
            delete_message=AsyncMock(),
        )
    )
    update = SimpleNamespace(message=message, edited_message=None)

    with pytest.raises(Exception) as exc_info:
        await utils.link_fixer_logic(update, context)
    assert exc_info.value.__class__.__name__ == "ApplicationHandlerStop"

    context.bot.send_video.assert_awaited_once()
    # Последнее send_message — уже ссылка-превью (первое — статус скачивания).
    assert context.bot.send_message.await_count == 2
    kwargs = context.bot.send_message.await_args.kwargs
    assert "toinstagram.com" in kwargs["text"]
    assert "igsh" not in kwargs["text"]
    message.delete.assert_awaited_once()
    # Статус удалён, мусора в чате не осталось.
    context.bot.delete_message.assert_awaited_once_with(
        chat_id=123, message_id=77
    )


def test_instagram_reel_cleans_query_and_uses_working_proxy():
    url = (
        "https://www.instagram.com/reel/Df2Ztt0oRgU/"
        "?utm_source=ig_web_copy_link&fqnt=NTc4MTIwNjQ2YQ=="
    )
    variants = utils.build_url_variants(url)
    assert variants is not None
    platform, urls = variants
    assert platform == "instagram"
    assert urls[0] == "https://toinstagram.com/reel/Df2Ztt0oRgU/"
    # все варианты без трекинговых параметров
    assert all("utm_source" not in u and "fqnt" not in u for u in urls)
    assert len(urls) == 1


def test_legacy_dlinstagram_link_is_migrated():
    url = (
        "https://www.dlinstagram.com/reel/Df2Ztt0oRgU/"
        "?utm_source=ig_web_copy_link&fqnt=NTc4MTIwNjQ2YQ=="
    )
    platform, urls = utils.build_url_variants(url)
    assert platform == "instagram"
    assert urls[0] == "https://toinstagram.com/reel/Df2Ztt0oRgU/"


def test_instagram_carousel_keeps_only_img_index():
    url = "https://www.instagram.com/p/ABC123/?igsh=xyz&img_index=2&stkn=abc"
    _, urls = utils.build_url_variants(url)
    assert urls[0].endswith("/p/ABC123/?img_index=2")


def test_twitter_link_clean_and_no_false_positive_for_netflix():
    platform, urls = utils.build_url_variants(
        "https://x.com/user/status/12345?s=20&t=abcdef"
    )
    assert platform == "twitter"
    assert urls[0] == "https://fxtwitter.com/user/status/12345"
    assert utils.build_url_variants("https://netflix.com/title/1") is None


def test_rewrite_links_builds_variants_for_each_proxy():
    text = "Смотри https://www.instagram.com/reel/Df2Ztt0oRgU/?igsh=1 и всё"
    variants, count = utils.rewrite_links(text)
    assert count == len(utils.INSTAGRAM_FRONTENDS)
    assert len(variants) == count
    assert variants[0].startswith("Смотри https://toinstagram.com/reel/Df2Ztt0oRgU/ и всё")
    assert "igsh" not in variants[0]


def test_tiktok_vxtiktok_replaced_with_working_proxy():
    platform, urls = utils.build_url_variants(
        "https://www.tiktok.com/@tiktok/video/7106594312292453675?is_from_webapp=1"
    )
    assert platform == "tiktok"
    assert urls[0] == "https://tnktok.com/@tiktok/video/7106594312292453675"


@pytest.mark.asyncio
async def test_linkfixer_default_single_proxy_has_no_retry_button():
    utils._linkfix_store.clear()
    message = SimpleNamespace(
        text="https://www.instagram.com/reel/Df2Ztt0oRgU/?igsh=abc",
        caption=None,
        from_user=SimpleNamespace(id=list(utils.authorized_users)[0], first_name="Вася"),
        chat_id=-100,
        message_thread_id=None,
        delete=AsyncMock(),
    )
    sent = SimpleNamespace(message_id=77)
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=sent)))
    update = SimpleNamespace(message=message, edited_message=None)

    with pytest.raises(Exception) as exc_info:
        await utils.link_fixer_logic(update, context)
    assert exc_info.value.__class__.__name__ == "ApplicationHandlerStop"
    kwargs = context.bot.send_message.await_args.kwargs
    assert "toinstagram.com" in kwargs["text"]
    assert kwargs["reply_markup"] is None


@pytest.mark.asyncio
async def test_linkfixer_reposts_with_retry_button(monkeypatch):
    utils._linkfix_store.clear()
    monkeypatch.setattr(utils, "INSTAGRAM_FRONTENDS", ["toinstagram.com", "adamlikes.men"])
    message = SimpleNamespace(
        text="https://www.instagram.com/reel/Df2Ztt0oRgU/?igsh=abc",
        caption=None,
        from_user=SimpleNamespace(id=list(utils.authorized_users)[0], first_name="Вася"),
        chat_id=-100,
        message_thread_id=None,
        delete=AsyncMock(),
    )
    sent = SimpleNamespace(message_id=77)
    context = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=sent)))
    update = SimpleNamespace(message=message, edited_message=None)

    with pytest.raises(Exception) as exc_info:
        await utils.link_fixer_logic(update, context)
    assert exc_info.value.__class__.__name__ == "ApplicationHandlerStop"

    message.delete.assert_awaited_once()
    kwargs = context.bot.send_message.await_args.kwargs
    assert "toinstagram.com" in kwargs["text"]
    assert "igsh" not in kwargs["text"]
    assert kwargs["reply_markup"] is not None
    token = kwargs["reply_markup"].inline_keyboard[0][0].callback_data.split(":", 1)[1]
    assert token in utils._linkfix_store


@pytest.mark.asyncio
async def test_linkfix_callback_switches_proxy():
    utils._linkfix_store.clear()
    utils._linkfix_store["tok"] = {
        "chat_id": -100,
        "message_id": 5,
        "author_id": 1,
        "messages": ["msg0", "msg1"],
        "index": 0,
        "created_at": utils.time.time(),
    }
    query = SimpleNamespace(
        data="lfx:tok",
        from_user=SimpleNamespace(id=1),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(callback_query=query)
    handled = await utils.handle_linkfix_callback(update, SimpleNamespace())
    assert handled is True
    assert utils._linkfix_store["tok"]["index"] == 1
    query.edit_message_text.assert_awaited_once()
    assert query.edit_message_text.await_args.args[0] == "msg1"


def test_only_verified_proxies_in_defaults():
    assert utils.INSTAGRAM_FRONTENDS == ["toinstagram.com"]
    assert "tfxktok.com" not in utils.TIKTOK_FRONTENDS
    assert "instagram7.com" not in utils.INSTAGRAM_FRONTENDS
    assert "adamlikes.men" not in utils.INSTAGRAM_FRONTENDS
