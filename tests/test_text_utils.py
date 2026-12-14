"""Script detection, model-output parsing and translation sanity checks."""
import pytest

import translator_core as tc


@pytest.mark.parametrize(
    "text,expected",
    [("こんにちは", "ja"), ("漢字だけ", "ja"), ("你好世界", "zh"), ("안녕하세요", "ko"), ("hello", "")],
)
def test_language_detection(text, expected):
    assert tc._detect_cjk_language(text) == expected


def test_preferred_language_wins():
    assert tc._detect_cjk_language("漢字", preferred="zh_tra") == "zh"


def test_extract_json_from_fenced_list_and_wrapped_object():
    assert tc._extract_json('```json\n[{"translation": "Hi"}, 3]\n```') == [{"translation": "Hi"}]
    assert tc._extract_json('{"regions": [{"translation": "Yo"}]}') == [{"translation": "Yo"}]
    assert tc._extract_json('{"translation": "single"}') == [{"translation": "single"}]
    assert tc._extract_json("no json") == []


def test_sanitize_strips_model_preambles():
    assert tc._sanitize_translation_text("Here is the translation: \"I'm home.\"") == "I'm home."
    assert tc._sanitize_translation_text("Translation: Good morning, everyone.") == "Good morning, everyone."


@pytest.mark.parametrize(
    "translation,bad",
    [
        ("", True),
        ("まだ日本語", True),
        ("Okay", True),  # one word for a long source line
        ("The user wants me to translate this", True),
        ("I didn't expect the angel to live next door.", False),
    ],
)
def test_bad_translation_detector(translation, bad):
    assert tc._looks_bad_translation("お隣の天使様にいつの間にか駄目人間にされていた件", translation) is bad


def test_leading_chapter_number_is_kept():
    assert tc._preserve_leading_number("12. 雨の日", "Twelve. A rainy day").startswith("12 ")


def test_model_resolution_and_vision_detection():
    assert tc.resolve_model_name(["Qwen3-VL-2B", "gemma-3-4b"], "qwen3-vl-2b") == "Qwen3-VL-2B"
    assert tc.resolve_model_name(["a"], "b") == ""
    assert tc.is_likely_vision_model("qwen2.5-vl-3b")
    assert tc.is_likely_vision_model("anything", lmstudio_type="vlm")
    assert not tc.is_likely_vision_model("llama-3.1-8b")
