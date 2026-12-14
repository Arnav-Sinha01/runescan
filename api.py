"""
api.py: RuneScan as a local HTTP service.

The desktop app (main.py) captures the screen and draws overlays; this service exposes the same
translation core to other programs: a browser extension, a reader app, an automation workflow, or a
batch job. Inference still runs on the machine through LM Studio's OpenAI-compatible server, so
nothing leaves the box.

    uvicorn api:app --host 127.0.0.1 --port 8765        # docs at http://127.0.0.1:8765/docs

Every translation passes the same 4 GB VRAM pre-flight gate as the desktop app, and the response
carries the layer-1 eval checks (empty output, leftover CJK, source echo, refusals...) so callers can
reject bad output without a second model.
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

import ocr_backends
import translator_core as tc

sys.path.insert(0, str(Path(__file__).resolve().parent / "AI Evals"))
from evaluators import code_assertions

__version__ = "1.0.0"
logger = logging.getLogger("runescan.api")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_TEXT_CHARS = int(os.environ.get("RUNESCAN_MAX_TEXT_CHARS", "4000"))
MAX_IMAGE_BYTES = int(float(os.environ.get("RUNESCAN_MAX_IMAGE_MB", "12")) * 1024 * 1024)
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

app = FastAPI(
    title="RuneScan API",
    version=__version__,
    description="Offline JP/KR/CN → English translation for text and screenshots, backed by a local VLM in LM Studio.",
)


# ── Schemas ──────────────────────────────────────────────────────────────────

Lang = Literal["auto", "ja", "ko", "zh"]


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Japanese, Korean or Chinese source text")
    source_lang: Lang = "auto"
    model: str | None = Field(None, description="LM Studio model id; defaults to runescan_config.json")


class QualityChecks(BaseModel):
    passed: bool
    failures: list[str]


class TextResponse(BaseModel):
    request_id: str
    model: str
    source_lang: str
    translation: str
    checks: QualityChecks
    latency_ms: float


class Region(BaseModel):
    x: int
    y: int
    width: int
    height: int
    kind: str
    source_language: str
    source_text: str
    translation: str
    confidence: float


class ImageResponse(BaseModel):
    request_id: str
    model: str
    content_type: str
    regions: list[Region]
    latency_ms: float


class VramResponse(BaseModel):
    model: str
    fits: bool
    total_gb: float
    budget_gb: float
    breakdown: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    lmstudio_reachable: bool
    configured_model: str
    ocr_backends: dict[str, bool]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _config(model: str | None) -> tc.AppConfig:
    cfg = tc.load_config()
    if model:
        cfg.translator_model = model.strip()
    return cfg


def _preflight(model: str) -> None:
    """Refuse before loading anything: 503 if LM Studio is down, 409 if the model can't fit in 4 GB."""
    if not tc.is_lmstudio_server_reachable():
        raise HTTPException(503, "LM Studio's local server is not reachable. Start it (Developer tab → Start Server).")
    try:
        tc.pre_flight_vram_check(model)
    except tc.VramBudgetExceededError as exc:
        raise HTTPException(409, str(exc)) from exc


def _ocr_status() -> dict[str, bool]:
    return {"easyocr": ocr_backends.easyocr is not None, "manga_ocr": ocr_backends.MangaOcr is not None}


# ── Middleware ───────────────────────────────────────────────────────────────

@app.middleware("http")
async def request_context(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    response.headers["x-process-time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=Health, tags=["ops"])
def health() -> Health:
    reachable = tc.is_lmstudio_server_reachable()
    return Health(
        status="ok" if reachable else "degraded",
        version=__version__,
        lmstudio_reachable=reachable,
        configured_model=tc.load_config().translator_model,
        ocr_backends=_ocr_status(),
    )


@app.get("/v1/models", tags=["models"])
def models() -> list[dict]:
    if not tc.is_lmstudio_server_reachable():
        raise HTTPException(503, "LM Studio's local server is not reachable.")
    out = []
    for m in tc.lmstudio_list_models_with_metadata():
        model_id = str(m.get("id") or m.get("model") or "")
        out.append({"id": model_id, "type": m.get("type"),
                    "vision": tc.is_likely_vision_model(model_id, lmstudio_type=str(m.get("type") or ""))})
    return out


@app.get("/v1/vram/{model}", response_model=VramResponse, tags=["models"])
def vram_estimate(model: str, num_ctx: int = 2048) -> VramResponse:
    """Itemised VRAM estimate for a model id (weights + KV cache + vision tower + runtime + margin)."""
    size = tc.lookup_model_size_bytes(model)
    if size <= 0:
        raise HTTPException(404, f"Cannot size '{model}': not reported by LM Studio, not on disk, no '-3b'-style suffix.")
    est = tc.estimate_vram_footprint(model_name=model, model_size_bytes=size, num_ctx=num_ctx,
                                     is_vision_model=tc.is_likely_vision_model(model))
    return VramResponse(model=model, fits=est.fits(), total_gb=round(est.total_gb, 3),
                        budget_gb=round(est.budget_gb, 3), breakdown=est.breakdown())


@app.post("/v1/translate/text", response_model=TextResponse, tags=["translate"])
async def translate_text(req: TextRequest, request: Request) -> TextResponse:
    text = req.text.strip()
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"Text is longer than {MAX_TEXT_CHARS} characters; split it into passages.")
    lang = tc._detect_cjk_language(text, "" if req.source_lang == "auto" else req.source_lang)
    if not lang:
        raise HTTPException(422, "No Japanese, Korean or Chinese characters found in the input.")
    cfg = _config(req.model)
    _preflight(cfg.translator_model)

    translator = tc.LMStudioVisionTranslator(config=cfg)
    started = time.perf_counter()
    translation = await run_in_threadpool(translator._translate_text_only, text, language_hint=lang)
    latency = (time.perf_counter() - started) * 1000
    checks = code_assertions(translation, text)
    return TextResponse(request_id=request.state.request_id, model=cfg.translator_model, source_lang=lang,
                        translation=translation, checks=QualityChecks(passed=checks["score"] == 1.0, failures=checks["failures"]),
                        latency_ms=round(latency, 1))


@app.post("/v1/translate/image", response_model=ImageResponse, tags=["translate"])
async def translate_image(request: Request, image: UploadFile = File(...), model: str | None = Form(None)) -> ImageResponse:
    """Screenshot in, positioned translations out (the same regions the desktop overlay draws)."""
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in IMAGE_TYPES:
        raise HTTPException(415, f"Unsupported image type '{suffix or '?'}'. Allowed: {', '.join(sorted(IMAGE_TYPES))}.")
    if not any(_ocr_status().values()):
        raise HTTPException(501, "No OCR backend installed. Install the full requirements.txt (EasyOCR / MangaOCR).")
    cfg = _config(model)
    _preflight(cfg.translator_model)

    workdir = Path(tempfile.mkdtemp(prefix="runescan-"))
    try:
        path = workdir / f"capture{suffix}"
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"Image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
        path.write_bytes(data)
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            content_type = tc._classify_content_type(im.convert("RGB"))
        started = time.perf_counter()
        regions = await run_in_threadpool(tc.translate_image, str(path), None, cfg)
        latency = (time.perf_counter() - started) * 1000
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    return ImageResponse(
        request_id=request.state.request_id,
        model=cfg.translator_model,
        content_type=content_type,
        regions=[Region(x=r.x, y=r.y, width=r.width, height=r.height, kind=r.kind, source_language=r.source_language,
                        source_text=r.source_text, translation=r.translation, confidence=r.confidence) for r in regions],
        latency_ms=round(latency, 1),
    )
