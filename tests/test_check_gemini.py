import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_gemini", SCRIPTS_DIR / "check_gemini.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_gemini = _load_script()


class FakeModels:
    def __init__(self):
        self.items = [
            SimpleNamespace(
                name="models/gemini-3.5-flash-lite",
                display_name="Gemini 3.5 Flash Lite",
                supported_actions=["generateContent", "countTokens"],
                input_token_limit=100000,
                output_token_limit=1000,
            ),
            SimpleNamespace(
                name="models/gemini-2.5-flash-preview-tts",
                display_name="TTS",
                supported_actions=["generateContent", "countTokens"],
                input_token_limit=1000,
                output_token_limit=1000,
            ),
        ]

    def list(self):
        return iter(self.items)


class FakeClient:
    def __init__(self, answer="OK", error=None):
        self.models = FakeModels()
        self.answer = answer
        self.error = error
        self.calls = []
        self.models.generate_content = self._generate_content

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.answer)


def test_list_available_models_sorted_and_has_actions():
    models = check_gemini.list_available_models(FakeClient())
    assert [m["id"] for m in models] == [
        "gemini-2.5-flash-preview-tts", "gemini-3.5-flash-lite",
    ]
    assert models[1]["display_name"] == "Gemini 3.5 Flash Lite"
    assert "generateContent" in models[1]["actions"]


def test_is_chat_candidate_skips_media_by_default():
    models = {m["id"]: m for m in check_gemini.list_available_models(FakeClient())}
    assert check_gemini.is_chat_candidate(models["gemini-3.5-flash-lite"], include_media=False)
    assert not check_gemini.is_chat_candidate(models["gemini-2.5-flash-preview-tts"], include_media=False)
    assert check_gemini.is_chat_candidate(models["gemini-2.5-flash-preview-tts"], include_media=True)


def test_test_model_reports_real_text_answer():
    client = FakeClient(answer="OK")
    result = check_gemini.test_model(client, "gemini-3.5-flash-lite", max_output_tokens=32, secret="secret")
    assert result["ok"] is True
    assert result["answer"] == "OK"
    assert result["error"] is None
    call = client.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["contents"] == check_gemini.TEST_PROMPT


def test_test_model_handles_empty_and_error_without_leaking_key():
    empty = check_gemini.test_model(FakeClient(answer="  "), "m", max_output_tokens=32, secret="k")
    assert empty["ok"] is False
    assert "пустой" in empty["error"]

    failed = check_gemini.test_model(
        FakeClient(error=RuntimeError("quota failed for secret-key")),
        "m", max_output_tokens=32, secret="secret-key",
    )
    assert failed["ok"] is False
    assert "secret-key" not in failed["error"]
    assert "***" in failed["error"]
