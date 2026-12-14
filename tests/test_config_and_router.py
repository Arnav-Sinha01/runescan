"""Config coercion (bad user edits never crash the app) and the manga/novel content router."""
import json

from PIL import Image, ImageDraw

import translator_core as tc


def test_missing_config_writes_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "LEGACY_CONFIG_PATH", tmp_path / "legacy.json")
    path = tmp_path / "runescan_config.json"
    cfg = tc.load_config(path)
    assert cfg == tc.AppConfig()
    assert json.loads(path.read_text(encoding="utf-8"))["translator_model"] == cfg.translator_model


def test_invalid_values_are_coerced(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "LEGACY_CONFIG_PATH", tmp_path / "legacy.json")
    path = tmp_path / "runescan_config.json"
    path.write_text(json.dumps({"scan_interval_sec": 0.01, "max_tokens": "lots", "scan_mode": "sideways",
                                "region_cache_max": 1, "translator_model": "qwen3-vl-2b"}), encoding="utf-8")
    cfg = tc.load_config(path)
    assert cfg.scan_interval_sec == 1.0  # clamped to the 1 s minimum
    assert cfg.max_tokens == tc.AppConfig().max_tokens
    assert cfg.scan_mode == tc.AppConfig().scan_mode  # unknown modes fall back to the default
    assert cfg.region_cache_max == 8


def test_corrupt_config_falls_back_to_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "LEGACY_CONFIG_PATH", tmp_path / "legacy.json")
    path = tmp_path / "runescan_config.json"
    path.write_text("{not json", encoding="utf-8")
    assert tc.load_config(path) == tc.AppConfig()


def _novel_page() -> Image.Image:
    img = Image.new("RGB", (800, 1000), "white")
    d = ImageDraw.Draw(img)
    for y in range(60, 940, 28):  # regular dark text lines on a uniform page
        for x in range(60, 740, 14):
            d.rectangle([x, y, x + 9, y + 14], fill="black")
    return img


def _manga_page() -> Image.Image:
    img = Image.new("RGB", (800, 1000))
    d = ImageDraw.Draw(img)
    for i in range(0, 1000, 4):  # gradients and irregular blobs, no dominant background
        d.line([(0, i), (800, i)], fill=(i % 256, (i * 3) % 256, (i * 7) % 256))
    d.ellipse([200, 200, 600, 500], fill=(30, 30, 30))
    return img


def test_router_classifies_prose_and_artwork():
    assert tc._classify_content_type(_novel_page()) == "novel"
    assert tc._classify_content_type(_manga_page()) == "manga"


def test_tiny_capture_defaults_to_manga():
    assert tc._classify_content_type(Image.new("RGB", (120, 90), "white")) == "manga"
