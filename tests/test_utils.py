from utils import to_html, get_model_short_name


def test_to_html():
    formatted = to_html("**bold**")
    assert "<b>bold</b>" in formatted

    formatted_code = to_html("`code`")
    assert "<code>code</code>" in formatted_code


def test_to_html_escapes_user_html():
    formatted = to_html("<script>alert(1)</script> **ok**")
    assert "<script>" not in formatted
    assert "&lt;script&gt;" in formatted
    assert "<b>ok</b>" in formatted


def test_model_names():
    assert get_model_short_name("openai/gpt-4o:free", "openrouter") == "gpt-4o"
    assert get_model_short_name("models/gemini-2.5-flash", "gemini") == "gemini-2.5-flash"
    assert get_model_short_name("gemini-2.0-flash", "gemini") == "gemini-2.0-flash"
