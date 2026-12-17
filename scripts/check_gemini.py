#!/usr/bin/env python3
"""Проверка моделей Gemini, доступных по ключу GEMINI_API_KEY из .env.

Скрипт:
1. запрашивает список моделей у API (через WORKER_URL, как сам бот);
2. печатает все доступные модели и их поддерживаемые действия;
3. для текстовых моделей с generateContent делает реальный запрос
   «Reply with exactly one word: OK» и показывает, ответила ли модель.

Примеры запуска из корня проекта:
    .venv/bin/python scripts/check_gemini.py
    .venv/bin/python scripts/check_gemini.py --only gemini-3.5
    .venv/bin/python scripts/check_gemini.py --all
    .venv/bin/python scripts/check_gemini.py --json-out gemini_report.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (загружает .env и настройки)
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

TEST_PROMPT = "Reply with exactly one word: OK"
NON_CHAT_RE = re.compile(
    r"(tts|image|lyria|nano-banana|transcribe|robotics|computer-use|deep-research|"
    r"embedding|aqa|live|native-audio|decision|antigravity|genie|omni|veo|imagen)",
    re.IGNORECASE,
)


def sanitize(text: str, secret: str | None) -> str:
    value = str(text)
    if secret:
        value = value.replace(secret, "***")
    # Ошибки 502/504 от прокси могут приходить HTML-страницей — оставляем только
    # начало с кодом и сообщением, без разметки.
    if "<!DOCTYPE" in value or "<html" in value:
        value = value.split("<!DOCTYPE", 1)[0].split("<html", 1)[0]
    value = re.sub(r"\s+", " ", value).strip()
    return value[:300]


def model_actions(model) -> list[str]:
    actions = getattr(model, "supported_actions", None)
    if actions:
        return list(actions)
    methods = getattr(model, "supported_generation_methods", None)
    return list(methods or [])


def list_available_models(client) -> list[dict]:
    """Возвращает все модели, которые API отдал для этого ключа."""
    result: list[dict] = []
    for model in client.models.list():
        name = str(getattr(model, "name", "") or "")
        model_id = name.removeprefix("models/")
        if not model_id:
            continue
        result.append({
            "id": model_id,
            "display_name": str(getattr(model, "display_name", "") or model_id),
            "actions": model_actions(model),
            "input_token_limit": getattr(model, "input_token_limit", None),
            "output_token_limit": getattr(model, "output_token_limit", None),
        })
    result.sort(key=lambda m: m["id"])
    return result


def is_chat_candidate(model: dict, include_media: bool) -> bool:
    if "generateContent" not in (model.get("actions") or []):
        return False
    if include_media:
        return True
    return not NON_CHAT_RE.search(model.get("id", ""))


def test_model(client, model_id: str, *, max_output_tokens: int, secret: str | None) -> dict:
    started = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=TEST_PROMPT,
            config=types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                temperature=0,
            ),
        )
    except Exception as e:  # noqa: BLE001 - ошибка конкретной модели не должна ронять весь тест
        elapsed = round(time.perf_counter() - started, 2)
        return {
            "model": model_id,
            "ok": False,
            "elapsed": elapsed,
            "answer": None,
            "error": sanitize(f"{type(e).__name__}: {e}", secret),
        }

    elapsed = round(time.perf_counter() - started, 2)
    text = getattr(response, "text", None)
    answer = str(text).strip() if text is not None else ""
    if not answer:
        return {
            "model": model_id,
            "ok": False,
            "elapsed": elapsed,
            "answer": "",
            "error": "пустой текстовый ответ",
        }
    return {
        "model": model_id,
        "ok": True,
        "elapsed": elapsed,
        "answer": answer[:120],
        "error": None,
    }


def build_client(*, base_url: str | None, timeout_seconds: float):
    http_options = types.HttpOptions(timeout=int(timeout_seconds * 1000))
    if base_url:
        http_options = types.HttpOptions(
            base_url=base_url.rstrip("/"),
            timeout=int(timeout_seconds * 1000),
        )
    return genai.Client(api_key=config.GEMINI_API_KEY, http_options=http_options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка доступных моделей Gemini по ключу из .env")
    parser.add_argument("--only", action="append", default=[], help="Проверять только модели, содержащие подстроку (можно несколько раз)")
    parser.add_argument("--all", action="store_true", help="Проверять и медиа-модели (TTS/image/lyria/audio и т.п.)")
    parser.add_argument("--max-output-tokens", type=int, default=64, help="Лимит токенов ответа при проверке (по умолчанию 64)")
    parser.add_argument("--timeout", type=float, default=12.0, help="Таймаут одного запроса, сек (по умолчанию 12)")
    parser.add_argument("--delay", type=float, default=0.3, help="Пауза между проверками моделей, сек")
    parser.add_argument("--direct", action="store_true", help="Обращаться напрямую к Google, а не через WORKER_URL")
    parser.add_argument("--json-out", type=Path, default=None, help="Сохранить полный отчёт в JSON-файл")
    args = parser.parse_args(argv)

    key = config.GEMINI_API_KEY
    if not key:
        print("❌ GEMINI_API_KEY не найден в .env / переменных окружения.")
        return 2

    base_url = None if args.direct else config.WORKER_URL
    where = base_url or "https://generativelanguage.googleapis.com (direct)"
    print(f"Проверка моделей Gemini | endpoint: {where}\n")

    client = build_client(base_url=base_url, timeout_seconds=args.timeout)
    try:
        models = list_available_models(client)
    except Exception as e:  # noqa: BLE001
        print(f"❌ Не удалось получить список моделей: {sanitize(f'{type(e).__name__}: {e}', key)}")
        return 1

    print(f"✅ Доступно моделей по ключу: {len(models)}\n")
    print("📋 Список моделей:")
    for i, m in enumerate(models, start=1):
        actions = ", ".join(m["actions"]) or "—"
        print(f"{i:2}. {m['id']} — {actions}")

    candidates = [m for m in models if is_chat_candidate(m, args.all)]
    if args.only:
        candidates = [
            m for m in candidates
            if any(part.lower() in m["id"].lower() for part in args.only)
        ]
    if not candidates:
        print("\nНет моделей для проверки (попробуй --all или --only).")
        report = {"generated_at": datetime.now(timezone.utc).isoformat(), "models": models, "results": []}
        if args.json_out:
            args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    print(f"\n🧪 Проверяю ответ моделей ({len(candidates)} шт.), промпт: {TEST_PROMPT!r}\n")
    results: list[dict] = []
    for i, model in enumerate(candidates, start=1):
        model_id = model["id"]
        print(f"[{i:2}/{len(candidates)}] {model_id:<42}", end=" ", flush=True)
        result = test_model(
            client, model_id,
            max_output_tokens=args.max_output_tokens,
            secret=key,
        )
        results.append(result)
        if result["ok"]:
            print(f"✅ ответила за {result['elapsed']}s: {result['answer']!r}")
        else:
            print(f"❌ {result['error']} ({result['elapsed']}s)")
        if args.delay > 0 and i < len(candidates):
            time.sleep(args.delay)

    working = [r for r in results if r["ok"]]
    print("\n" + "=" * 60)
    print(f"ИТОГО: ответили {len(working)} из {len(results)} проверенных моделей")
    print("=" * 60)
    if working:
        print("\n✅ Модели, которые реально ответили:")
        for i, r in enumerate(working, start=1):
            print(f"{i:2}. {r['model']}  (ответ: {r['answer']!r}, {r['elapsed']}s)")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": where,
        "prompt": TEST_PROMPT,
        "models": models,
        "tested": len(results),
        "working": [r["model"] for r in working],
        "results": results,
    }
    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n💾 Отчёт сохранён: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
