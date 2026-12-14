"""HTTP contract of the local service. LM Studio is faked; the real gate and eval checks run."""
import pytest
from fastapi.testclient import TestClient

import api
import translator_core as tc


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api.tc, "load_config", lambda *a, **k: tc.AppConfig())
    monkeypatch.setattr(api.tc, "is_lmstudio_server_reachable", lambda: True)
    monkeypatch.setattr(api.tc, "pre_flight_vram_check", lambda model, **k: None)
    monkeypatch.setattr(tc.LMStudioVisionTranslator, "_translate_text_only",
                        lambda self, text, **k: "Until I met the angel, soaked in the rain.")
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["configured_model"] == tc.AppConfig().translator_model
    assert set(body["ocr_backends"]) == {"easyocr", "manga_ocr"}


def test_translate_text_happy_path(client):
    resp = client.post("/v1/translate/text", json={"text": "雨の中、ずぶ濡れになった天使と出会うまでは。"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source_lang"] == "ja"
    assert body["checks"] == {"passed": True, "failures": []}
    assert resp.headers["x-request-id"]


def test_quality_checks_flag_bad_output(client, monkeypatch):
    monkeypatch.setattr(tc.LMStudioVisionTranslator, "_translate_text_only", lambda self, text, **k: "天使")
    body = client.post("/v1/translate/text", json={"text": "天使"}).json()
    assert body["checks"]["passed"] is False
    assert "contains_cjk" in body["checks"]["failures"]


def test_language_hint_and_detection(client):
    assert client.post("/v1/translate/text", json={"text": "안녕하세요"}).json()["source_lang"] == "ko"
    assert client.post("/v1/translate/text", json={"text": "hello world"}).status_code == 422


def test_vram_gate_maps_to_409(client, monkeypatch):
    def refuse(model, **k):
        raise tc.VramBudgetExceededError("VRAM Check Failed: needs 5.1 GB")

    monkeypatch.setattr(api.tc, "pre_flight_vram_check", refuse)
    resp = client.post("/v1/translate/text", json={"text": "天使", "model": "huge-vl-14b"})
    assert resp.status_code == 409 and "VRAM" in resp.json()["detail"]


def test_backend_down_is_503(client, monkeypatch):
    monkeypatch.setattr(api.tc, "is_lmstudio_server_reachable", lambda: False)
    assert client.post("/v1/translate/text", json={"text": "天使"}).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_input_limits(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_TEXT_CHARS", 5)
    assert client.post("/v1/translate/text", json={"text": "天使" * 10}).status_code == 413
    assert client.post("/v1/translate/text", json={"text": ""}).status_code == 422


def test_image_endpoint_rejects_wrong_type(client):
    resp = client.post("/v1/translate/image", files={"image": ("page.gif", b"GIF89a", "image/gif")})
    assert resp.status_code == 415


def test_image_endpoint_without_ocr_is_501(client, monkeypatch):
    monkeypatch.setattr(api, "_ocr_status", lambda: {"easyocr": False, "manga_ocr": False})
    resp = client.post("/v1/translate/image", files={"image": ("page.png", b"\x89PNG", "image/png")})
    assert resp.status_code == 501


def test_vram_endpoint(client, monkeypatch):
    monkeypatch.setattr(api.tc, "lookup_model_size_bytes", lambda m: int(1.9 * 1024**3))
    body = client.get("/v1/vram/qwen3-vl-2b").json()
    assert body["fits"] is True and body["budget_gb"] == 4.0
