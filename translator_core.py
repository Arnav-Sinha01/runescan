"""
translator_core.py - Configurable VLM translation pipeline for RuneScan.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
from PIL import Image

from mangalens_types import CaptureBounds, TextRegion, TextStyle
from ocr_backends import (
    OcrBox,
    detect_text_boxes,
    has_ocr_support,
    recognize_text,
    recognize_text_balanced,
    recognize_text_fast,
    recognize_text_quality,
    warm_ocr_support,
)

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore
except ImportError:
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None

# Marian-specific classes — newer transformers releases dropped MarianMT from
# AutoTokenizer's registry, so we have to import the dedicated classes and
# bypass AutoTokenizer when they're available.
try:
    from transformers import MarianMTModel, MarianTokenizer  # type: ignore
except ImportError:
    MarianMTModel = None
    MarianTokenizer = None

CONFIG_PATH = Path("runescan_config.json")
LEGACY_CONFIG_PATH = Path("mangalens_config.json")


@dataclass(slots=True)
class AppConfig:
    translator_model: str = "qwen3-vl-2b"
    target_language: str = "English"
    scan_interval_sec: float = 1.25
    capture_max_width: int = 1120
    temperature: float = 0.1
    max_tokens: int = 640
    num_ctx: int = 2048
    # Overlay opacity is applied via Tkinter `-alpha` on the whole Toplevel,
    # so any value below 1.0 leaks the source pixels through. Default 1.0
    # ensures the Japanese text under the overlay is fully masked. Tuned via
    # Settings if a partial-transparency look is desired.
    overlay_alpha: float = 1.0
    font_family: str = "Segoe UI"
    dedupe_grid: int = 12
    request_timeout_sec: int = 45
    # Latency knobs (Phase 1). force_ocr_only=True keeps the steady-state hot
    # path on EasyOCR + text-only LM batches and skips the whole-page VLM
    # fallback; flip to False if accuracy on stylized SFX drops too far.
    force_ocr_only: bool = True
    # Upper bound on the per-region translation cache that lets already-
    # translated bubbles persist across scroll ticks.
    region_cache_max: int = 128
    # When True the corner HUD renders in its 220x56 icon-only layout. When
    # False it uses the 352x124 expanded layout with status/detail labels.
    hud_compact: bool = False
    # Content-type router: "auto" picks per-capture, "manga" forces the OCR
    # bubble pipeline, "novel" forces the whole-page VLM novel pipeline.
    # Web novels / light novels translate poorly through MangaOCR (trained on
    # speech bubbles) so the router lets the VLM handle dense prose directly.
    content_type_mode: str = "auto"
    # Scan UX mode:
    #   "live"  — continuous scan + screen overlays (the original behaviour).
    #   "snap"  — no continuous loop; user presses a hotkey/button to capture
    #             once, overlays persist until cleared. Avoids the scroll-
    #             tracking problem entirely.
    #   "panel" — continuous scan but translations render into a docked side
    #             panel instead of pixel-positioned overlays. Best for dense
    #             scrolling content where overlay-on-text alignment is fragile.
    scan_mode: str = "live"
    # OCR quality tier for the novel pipeline's per-block recognition.
    #   "quality"  — 3 preprocessing variants + MangaOCR fallback on small
    #                or low-confidence crops. Best recognition of similar
    #                kanji; cold scan ~15-30 s on a dense page, warm-cache
    #                scans still near-instant.
    #   "balanced" — 2 variants (autocontrast + contrast), crops up to
    #                1400 px wide, no MangaOCR. Cold ~8-12 s.
    #   "fast"     — 1 variant, 900 px max, no MangaOCR. Cold ~3-5 s but
    #                hits accuracy on dense prose hardest.
    ocr_quality: str = "quality"


@dataclass(slots=True)
class LMStudioBackendStatus:
    """Snapshot of the LM Studio server state for the model the user picked."""

    server_reachable: bool
    selected_model: str
    selected_model_present: bool
    selected_model_loaded: bool
    available_models: list[str]
    message: str

    @property
    def ready(self) -> bool:
        return (
            self.server_reachable
            and self.selected_model_present
            and self.selected_model_loaded
        )


# Backwards-compatible alias for any callers still using the Ollama name.
OllamaBackendStatus = LMStudioBackendStatus


class TranslationBackendError(RuntimeError):
    pass


class LMStudioUnavailableError(TranslationBackendError):
    """The LM Studio local server could not be reached."""


class LMStudioModelNotLoadedError(TranslationBackendError):
    """The selected model is not currently loaded in LM Studio (no auto-load)."""


# Aliases so legacy imports do not crash during the migration window.
OllamaUnavailableError = LMStudioUnavailableError
OllamaModelNotFoundError = LMStudioModelNotLoadedError


class VramBudgetExceededError(TranslationBackendError):
    """Pre-flight VRAM estimate exceeded the 4 GB hardware budget in the project spec."""


# === VRAM PRE-FLIGHT CONSTANTS ===
# HARD CONSTRAINT: 4 GB GPU VRAM cap is non-negotiable.
# 4 * 1024 * 1024 * 1024 = 4_294_967_296 bytes.
VRAM_BUDGET_BYTES: int = 4_294_967_296

# Per-token FP16 KV cache budget. Modern small VLMs with grouped-query attention
# (Gemma 3 4B, Qwen2.5-VL 3B/7B) land between ~50-100 KB/token; 64 KB is a
# conservative middle estimate that does not require parsing GGUF metadata.
_KV_CACHE_BYTES_PER_TOKEN: int = 64_000

# Vision tower activations + mmproj projector for VLMs running image-conditioned
# inference. Empirically ~120-200 MB for current VLM family at batch=1.
_VLM_VISION_OVERHEAD_BYTES: int = 150 * 1024 * 1024

# Ollama runtime, CUDA context, cuBLAS workspace, sampling buffers. Lighter than
# torch+transformers; ~150 MB observed on Windows with CUDA 12.x.
_RUNTIME_OVERHEAD_BYTES: int = 150 * 1024 * 1024

# Fractional margin on top of weights to absorb fragmentation and the variance
# of the KV/activation heuristic.
_SAFETY_MARGIN_RATIO: float = 0.05

# Short TTL cache so a tight scan loop does not re-hit /api/tags per cycle while
# still picking up a fresh `ollama pull` within a few seconds.
_VRAM_REGISTRY_TTL_SEC: float = 5.0
_VRAM_REGISTRY_CACHE_LOCK = threading.Lock()
_VRAM_REGISTRY_CACHE: dict[str, Any] = {"timestamp": 0.0, "models": []}


@dataclass(slots=True, frozen=True)
class VramEstimate:
    """Itemized pre-flight VRAM footprint, all values in bytes.

    Latency vs. quality note
    ------------------------
    The 4 GB cap forces a trade-off between (a) parameter count, (b) quantization
    aggressiveness, and (c) `num_ctx`. Larger weights produce more accurate
    translations on stylized SFX and proper nouns but consume the budget before
    activations are allocated; smaller `num_ctx` reduces the KV cache linearly
    and is the cheapest lever for fitting a stronger model when capturing dense
    novel pages. Below Q4 quantization the loader will *fit* almost any model,
    but accuracy collapses on names and onomatopoeia, so Q4_K_M is the practical
    floor for RuneScan use.
    """

    model_name: str
    weights_bytes: int
    kv_cache_bytes: int
    vision_overhead_bytes: int
    runtime_overhead_bytes: int
    safety_margin_bytes: int
    num_ctx: int
    is_vision_model: bool

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.kv_cache_bytes
            + self.vision_overhead_bytes
            + self.runtime_overhead_bytes
            + self.safety_margin_bytes
        )

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024.0 ** 3)

    @property
    def budget_gb(self) -> float:
        return VRAM_BUDGET_BYTES / (1024.0 ** 3)

    def fits(self) -> bool:
        return self.total_bytes <= VRAM_BUDGET_BYTES

    def headroom_bytes(self) -> int:
        return VRAM_BUDGET_BYTES - self.total_bytes

    def breakdown(self) -> str:
        def gb(value: int) -> str:
            return f"{value / (1024.0 ** 3):.2f} GB"

        return (
            f"weights={gb(self.weights_bytes)}, "
            f"kv_cache@{self.num_ctx}={gb(self.kv_cache_bytes)}, "
            f"vision={gb(self.vision_overhead_bytes)}, "
            f"runtime={gb(self.runtime_overhead_bytes)}, "
            f"safety={gb(self.safety_margin_bytes)}"
        )


MODEL = AppConfig().translator_model
MAX_TOKENS = AppConfig().max_tokens
SYSTEM_PROMPT = (
    "You are RuneScan.\n"
    "Find non-English text in this image and translate it into natural English.\n"
    "Return JSON only. No markdown. No explanation.\n"
    "Return a JSON array using this exact schema:\n"
    "[{\"source_text\":\"...\",\"translation\":\"...\",\"x\":0,\"y\":0,\"width\":0,\"height\":0,"
    "\"kind\":\"speech_bubble|narration|sfx|novel_text\",\"alignment\":\"center|left\","
    "\"source_language\":\"ja|ko|zh|unknown\",\"confidence\":0.0}]\n"
    "Use image pixel coordinates for x/y/width/height.\n"
    "Keep translations concise and publication-ready.\n"
    "If no readable non-English text is present, return []"
)

FALLBACK_TRANSLATION_PROMPT = (
    "Translate all readable non-English text in this image into concise natural English.\n"
    "Return plain English only. No JSON. No markdown. Preserve meaning and tone."
)

_IMAGE_REGION_CACHE: OrderedDict[str, list[TextRegion]] = OrderedDict()
_IMAGE_REGION_CACHE_LOCK = threading.Lock()
_IMAGE_REGION_CACHE_LIMIT = 24

# Per-region (spatial) cache. The full-image cache above hits only when the
# entire screenshot matches a prior frame; this one persists individual bubble
# translations across scroll ticks so an unchanged bubble in the previous
# capture skips OCR-batch + LM work on the next.
_REGION_CELL_CACHE: OrderedDict[str, TextRegion] = OrderedDict()
_REGION_CELL_CACHE_LOCK = threading.Lock()
_REGION_CELL_CACHE_LIMIT_DEFAULT = 128
_SOURCE_TEXT_CACHE: OrderedDict[str, str] = OrderedDict()
_SOURCE_TEXT_CACHE_LOCK = threading.Lock()
_SOURCE_TEXT_CACHE_LIMIT = 256


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _coerce_content_mode(value: Any, default: str) -> str:
    """Constrain content_type_mode to the supported router options."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("auto", "manga", "novel"):
            return normalized
    return default


def _coerce_scan_mode(value: Any, default: str) -> str:
    """Constrain scan_mode to the supported UX modes."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("live", "snap", "panel"):
            return normalized
    return default


def _coerce_ocr_quality(value: Any, default: str) -> str:
    """Constrain ocr_quality to one of the three tiers."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("quality", "balanced", "fast"):
            return normalized
    return default


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    default = AppConfig()
    source_path = path
    if not source_path.exists() and LEGACY_CONFIG_PATH.exists():
        source_path = LEGACY_CONFIG_PATH
    if not source_path.exists():
        save_config(default, path=path)
        return default

    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        save_config(default, path=path)
        return default

    config = AppConfig(
        translator_model=str(raw.get("translator_model", default.translator_model)),
        target_language=str(raw.get("target_language", default.target_language)),
        scan_interval_sec=max(1.0, _coerce_float(raw.get("scan_interval_sec"), default.scan_interval_sec)),
        capture_max_width=_coerce_int(raw.get("capture_max_width"), default.capture_max_width),
        temperature=_coerce_float(raw.get("temperature"), default.temperature),
        max_tokens=_coerce_int(raw.get("max_tokens"), default.max_tokens),
        num_ctx=_coerce_int(raw.get("num_ctx"), default.num_ctx),
        overlay_alpha=_coerce_float(raw.get("overlay_alpha"), default.overlay_alpha),
        font_family=str(raw.get("font_family", default.font_family)),
        dedupe_grid=_coerce_int(raw.get("dedupe_grid"), default.dedupe_grid),
        request_timeout_sec=_coerce_int(raw.get("request_timeout_sec"), default.request_timeout_sec),
        force_ocr_only=bool(raw.get("force_ocr_only", default.force_ocr_only)),
        region_cache_max=max(8, _coerce_int(raw.get("region_cache_max"), default.region_cache_max)),
        hud_compact=bool(raw.get("hud_compact", default.hud_compact)),
        content_type_mode=_coerce_content_mode(raw.get("content_type_mode"), default.content_type_mode),
        scan_mode=_coerce_scan_mode(raw.get("scan_mode"), default.scan_mode),
        ocr_quality=_coerce_ocr_quality(raw.get("ocr_quality"), default.ocr_quality),
    )
    if source_path != path:
        save_config(config, path=path)
    return config


def save_config(config: AppConfig, path: Path = CONFIG_PATH) -> None:
    payload = asdict(config)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _lmstudio_base_url() -> str:
    """OpenAI-compatible base URL (default http://127.0.0.1:1234)."""
    host = os.environ.get("LMSTUDIO_HOST", "http://127.0.0.1:1234").strip()
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def _lmstudio_http_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 8,
) -> dict[str, Any]:
    """HTTP+JSON shim for any LM Studio endpoint, OpenAI-compat or native."""
    url = f"{_lmstudio_base_url()}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib_request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer lm-studio",  # LM Studio accepts any non-empty token
        },
        method=method,
    )
    try:
        with urllib_request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        message = ""
        if body.strip():
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    err = parsed.get("error")
                    if isinstance(err, dict):
                        message = str(err.get("message", "")).strip()
                    elif isinstance(err, str):
                        message = err.strip()
                    if not message:
                        message = str(parsed.get("message", "")).strip()
            except json.JSONDecodeError:
                message = body.strip()
        message = message or str(exc.reason or "HTTP error")
        raise RuntimeError(f"{message} (status code: {exc.code})") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(
            "Failed to connect to LM Studio. Open LM Studio, start the local "
            "server (Developer tab → Start Server) on port 1234, and make sure "
            "the OpenAI-compatible API is enabled."
        ) from exc

    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LM Studio returned invalid JSON: {exc}") from exc


def lmstudio_list_models_native() -> dict[str, Any]:
    """GET /api/v0/models — LM Studio's rich model catalogue.

    Each entry carries fields like ``id``, ``state`` ('loaded' or 'not-loaded'),
    ``type`` ('vlm'/'llm'/'embeddings'), ``arch``, ``quantization``,
    ``max_context_length``, ``loaded_context_length``, and ``size`` (bytes).
    The exact key set varies by LM Studio version, so callers must guard with
    ``.get(...)`` rather than indexing.
    """
    return _lmstudio_http_json("GET", "/api/v0/models", timeout=5)


def lmstudio_list_models_openai() -> dict[str, Any]:
    """GET /v1/models — bare OpenAI-compatible discovery (ids only)."""
    return _lmstudio_http_json("GET", "/v1/models", timeout=5)


def _build_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate the internal Ollama-style message shape into OpenAI content blocks.

    Internal call sites use ``{"role": ..., "content": str, "images": [b64, ...]}``.
    OpenAI vision expects ``content`` to be a list of ``{"type": "text"|"image_url", ...}``
    blocks when an image is present.
    """
    converted: list[dict[str, Any]] = []
    for entry in messages:
        role = str(entry.get("role", "user"))
        content = entry.get("content", "")
        images = entry.get("images") or []
        if not images:
            converted.append({"role": role, "content": str(content) if content is not None else ""})
            continue
        parts: list[dict[str, Any]] = []
        if isinstance(content, str) and content:
            parts.append({"type": "text", "text": content})
        for image_b64 in images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                }
            )
        converted.append({"role": role, "content": parts})
    return converted


def lmstudio_chat(
    *,
    model: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
    format: str | None = None,
    think: bool | str | None = None,  # accepted for back-compat; ignored by LM Studio
) -> dict[str, Any]:
    """POST /v1/chat/completions against LM Studio.

    Accepts the same internal call shape as the old ``ollama_chat`` so existing
    call sites need not be rewritten. Ollama-flavored options (``num_predict``,
    ``num_ctx``, ``_request_timeout_sec``) are remapped or dropped:

    * ``num_predict`` -> OpenAI ``max_tokens``
    * ``num_ctx`` -> dropped (LM Studio uses the model's currently-loaded ctx)
    * ``_request_timeout_sec`` -> per-request urlopen timeout
    * ``format="json"`` -> dropped on the wire (recent LM Studio builds reject
      the legacy ``response_format={"type":"json_object"}`` and only accept
      ``json_schema`` or ``text``; the calling prompts already instruct the
      model to return JSON, and the parsers handle minor wrapping/fencing)
    * ``think`` -> ignored
    """
    del think  # unused on LM Studio
    del format  # see docstring — relies on prompt-side JSON instructions now
    raw_options = dict(options or {})
    request_timeout = int(raw_options.pop("_request_timeout_sec", 0) or 45)
    payload: dict[str, Any] = {
        "model": model,
        "messages": _build_openai_messages(messages),
        "stream": False,
    }
    temperature = raw_options.pop("temperature", None)
    if temperature is not None:
        payload["temperature"] = float(temperature)
    num_predict = raw_options.pop("num_predict", None)
    if num_predict is not None:
        payload["max_tokens"] = int(num_predict)
    # num_ctx is a load-time knob for LM Studio; dropped silently here.
    raw_options.pop("num_ctx", None)
    # Any caller-supplied OpenAI fields pass through.
    for key, value in raw_options.items():
        if not key.startswith("_"):
            payload[key] = value

    return _lmstudio_http_json(
        "POST",
        "/v1/chat/completions",
        payload=payload,
        timeout=request_timeout,
    )


def _model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9:/]+", "", (name or "").strip().lower())


def resolve_model_name(available_models: list[str], requested_model: str) -> str:
    requested_key = _model_key(requested_model)
    if not requested_key:
        return ""
    for model in available_models:
        if _model_key(model) == requested_key:
            return model
    return ""


def is_likely_vision_model(model_name: str, *, lmstudio_type: str | None = None) -> bool:
    """Detect vision-capable models. Prefer LM Studio's ``type`` field when given."""
    if lmstudio_type:
        if str(lmstudio_type).strip().lower() == "vlm":
            return True
    lowered = (model_name or "").strip().lower()
    if not lowered:
        return False
    vision_markers = (
        "gemma3",
        "gemma-3",
        "qwen2.5vl",
        "qwen2.5-vl",
        "qwen2vl",
        "qwen2-vl",
        "qwen-vl",
        "qwen3-vl",
        "qwen3vl",
        "vision",
        "llava",
        "moondream",
        "minicpm",
        "internvl",
        "smolvlm",
        "pixtral",
        "idefics",
        "phi-3-vision",
        "phi-3.5-vision",
        "phi-4-multimodal",
        "molmo",
        "deepseek-vl",
    )
    return any(marker in lowered for marker in vision_markers)


# Backwards-compatible alias for existing call sites inside this module.
_is_likely_vision_model = is_likely_vision_model


def lmstudio_list_models_with_metadata() -> list[dict[str, Any]]:
    """Return LM Studio /api/v0/models entries with the fields RuneScan cares about.

    Each entry is normalized to::

        {
            "name": str,           # model id
            "size": int,           # bytes on disk (0 if unknown)
            "state": str,          # 'loaded' | 'not-loaded' | ''
            "type": str,           # 'vlm' | 'llm' | 'embeddings' | ''
            "arch": str,
            "quantization": str,
            "max_context_length": int,
            "loaded_context_length": int,
        }

    Returns an empty list if the LM Studio server is unreachable.
    """
    try:
        payload = lmstudio_list_models_native()
    except (RuntimeError, OSError, urllib_error.URLError, ConnectionError):
        return []

    raw_models: list[Any]
    if isinstance(payload, dict):
        raw_models = list(payload.get("data", []) or payload.get("models", []) or [])
    else:
        raw_models = []

    def _coerce_size(value: Any) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    output: list[dict[str, Any]] = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("id") or item.get("model") or item.get("name") or "")
        if not name:
            continue
        # LM Studio versions vary; size sometimes appears as 'size', 'file_size',
        # or 'size_bytes'. Try the common keys.
        size_bytes = _coerce_size(
            item.get("size")
            or item.get("size_bytes")
            or item.get("file_size")
            or item.get("disk_size")
            or 0
        )
        output.append(
            {
                "name": name,
                "size": size_bytes,
                "state": str(item.get("state") or "").strip().lower(),
                "type": str(item.get("type") or "").strip().lower(),
                "arch": str(item.get("arch") or "").strip(),
                "quantization": str(item.get("quantization") or "").strip(),
                "max_context_length": int(item.get("max_context_length") or 0),
                "loaded_context_length": int(item.get("loaded_context_length") or 0),
            }
        )
    return output


# Backwards-compatible alias so older imports do not break during migration.
ollama_list_models_with_metadata = lmstudio_list_models_with_metadata


def _cached_model_registry() -> list[dict[str, Any]]:
    """TTL-cached /api/v0/models snapshot. See _VRAM_REGISTRY_TTL_SEC."""
    now = time.monotonic()
    with _VRAM_REGISTRY_CACHE_LOCK:
        cached_at = float(_VRAM_REGISTRY_CACHE.get("timestamp", 0.0))
        cached_models = list(_VRAM_REGISTRY_CACHE.get("models", []))
        if cached_models and now - cached_at < _VRAM_REGISTRY_TTL_SEC:
            return cached_models

    fresh = lmstudio_list_models_with_metadata()
    with _VRAM_REGISTRY_CACHE_LOCK:
        _VRAM_REGISTRY_CACHE["timestamp"] = now
        _VRAM_REGISTRY_CACHE["models"] = fresh
    return fresh


def invalidate_vram_check_cache() -> None:
    """Drop the cached /api/v0/models snapshot, forcing the next pre-flight to re-query."""
    with _VRAM_REGISTRY_CACHE_LOCK:
        _VRAM_REGISTRY_CACHE["timestamp"] = 0.0
        _VRAM_REGISTRY_CACHE["models"] = []


def lookup_model_info(model_name: str) -> dict[str, Any] | None:
    """Return the cached LM Studio metadata dict for ``model_name`` if registered."""
    target_key = _model_key(model_name)
    if not target_key:
        return None
    for entry in _cached_model_registry():
        if _model_key(str(entry.get("name", ""))) == target_key:
            return entry
    return None


# Bytes-per-parameter estimates for common GGUF quantizations. Values are from
# the GGUF k-quant reference table (rounded). Used as the fallback when we
# cannot find the model file on disk.
_QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "q2_k": 0.34, "q2": 0.32,
    "iq2_xxs": 0.26, "iq2_xs": 0.27, "iq2_s": 0.29, "iq2_m": 0.30,
    "iq3_xxs": 0.32, "iq3_xs": 0.34, "iq3_s": 0.41, "iq3_m": 0.42,
    "q3_k_s": 0.42, "q3_k_m": 0.46, "q3_k_l": 0.50, "q3": 0.46,
    "iq4_nl": 0.55, "iq4_xs": 0.53,
    "q4_0": 0.56, "q4_1": 0.63, "q4_k_s": 0.55, "q4_k_m": 0.58,
    "q4_k_l": 0.60, "q4": 0.58,
    "q5_0": 0.69, "q5_1": 0.75, "q5_k_s": 0.68, "q5_k_m": 0.70,
    "q5": 0.70,
    "q6_k": 0.82, "q6": 0.82,
    "q8_0": 1.06, "q8": 1.06,
    "f16": 2.0, "fp16": 2.0, "bf16": 2.0, "half": 2.0,
    "f32": 4.0, "fp32": 4.0,
}


def _quant_bytes_per_param(quant: str) -> float:
    """Return estimated bytes-per-parameter for a GGUF quantization string."""
    if not quant:
        return 0.58  # Q4_K_M is the modal default
    normalized = re.sub(r"[^a-z0-9_]+", "", quant.strip().lower())
    if normalized in _QUANT_BYTES_PER_PARAM:
        return _QUANT_BYTES_PER_PARAM[normalized]
    # Tolerant lookup: drop suffix tokens until a match (e.g. "q4_k_xxl" -> "q4_k").
    while "_" in normalized:
        normalized = normalized.rsplit("_", 1)[0]
        if normalized in _QUANT_BYTES_PER_PARAM:
            return _QUANT_BYTES_PER_PARAM[normalized]
    return 0.58


_PARAM_COUNT_PATTERN = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)


def _estimate_param_count_billions(model_name: str) -> float:
    """Heuristically pull the parameter count in billions from a model id.

    Example: 'qwen2.5-vl-3b' -> 3.0, 'gemma-3-4b-it' -> 4.0, 'llama-3.1-8b' -> 8.0.
    Returns 0.0 if no plausible number is found.
    """
    lowered = (model_name or "").lower()
    candidates = _PARAM_COUNT_PATTERN.findall(lowered)
    for raw in candidates:
        try:
            value = float(raw)
        except ValueError:
            continue
        # Filter unreasonable hits like "qwen2.5b" matching the "2.5" before "vl".
        if 0.1 <= value <= 200.0:
            return value
    return 0.0


def _lmstudio_model_roots() -> list[Path]:
    """Candidate directories that may contain LM Studio's GGUF files."""
    roots: list[Path] = []
    override = os.environ.get("LMSTUDIO_MODELS_DIR", "").strip()
    if override:
        roots.append(Path(override))
    home = Path.home()
    roots.extend(
        [
            home / ".lmstudio" / "models",
            home / ".cache" / "lm-studio" / "models",
            home / "Documents" / "LM Studio" / "models",
            home / "AppData" / "Local" / "LMStudio" / "models",
            home / "AppData" / "Local" / "LM Studio" / "models",
            home / "AppData" / "Roaming" / "LMStudio" / "models",
        ]
    )
    return [path for path in roots if path.exists() and path.is_dir()]


def _scan_gguf_size_on_disk(model_id: str) -> int:
    """Return the largest .gguf file size whose path matches the model id, else 0.

    LM Studio organizes files like
    ``<root>/<publisher>/<repo>/<model>-<quant>.gguf``. We accept a fuzzy match
    where the model id (with separators normalized) appears in either the
    filename or any path segment, then pick the largest such file (avoiding
    sidecars like mmproj or tokenizer chunks).
    """
    if not model_id:
        return 0
    normalized = re.sub(r"[^a-z0-9]+", "", model_id.lower())
    best = 0
    for root in _lmstudio_model_roots():
        try:
            iterator = root.rglob("*.gguf")
        except OSError:
            continue
        for path in iterator:
            try:
                joined = re.sub(r"[^a-z0-9]+", "", str(path).lower())
            except OSError:
                continue
            if normalized not in joined:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > best:
                best = size
    return best


def lookup_model_size_bytes(model_name: str) -> int:
    """Best-effort weight footprint for a model registered with LM Studio.

    Resolution order:
      1. ``size`` field on the cached /api/v0/models entry (future-proof: LM
         Studio may add this field in a later release).
      2. Disk scan of the LM Studio models directory for a matching .gguf.
      3. Estimate ``params × bytes_per_param`` from the model id and the
         quantization string reported by /api/v0/models.

    Returns 0 only when we cannot land on any of the three signals.
    """
    info = lookup_model_info(model_name)
    if info is not None:
        try:
            api_size = int(info.get("size", 0) or 0)
        except (TypeError, ValueError):
            api_size = 0
        if api_size > 0:
            return api_size

    disk_size = _scan_gguf_size_on_disk(model_name)
    if disk_size > 0:
        return disk_size

    if info is None:
        return 0
    billions = _estimate_param_count_billions(model_name)
    if billions <= 0:
        return 0
    bytes_per_param = _quant_bytes_per_param(str(info.get("quantization") or ""))
    return int(billions * 1_000_000_000 * bytes_per_param)


def is_model_loaded(model_name: str) -> bool:
    """True if LM Studio reports ``state == 'loaded'`` for ``model_name``."""
    entry = lookup_model_info(model_name)
    if entry is None:
        return False
    return str(entry.get("state", "")).strip().lower() == "loaded"


def estimate_vram_footprint(
    *,
    model_name: str,
    model_size_bytes: int,
    num_ctx: int,
    is_vision_model: bool,
) -> VramEstimate:
    """Itemized VRAM estimate used by the pre-flight gate.

    Heuristic
    ---------
        total ≈ on-disk weight bytes           # tight upper bound on weight VRAM
              + num_ctx × 64 KB                 # FP16 KV cache, GQA-aware constant
              + 150 MB if VLM else 0            # vision tower + mmproj activations
              + 150 MB                          # Ollama/CUDA runtime overhead
              + 5% of weights                   # fragmentation + heuristic variance

    The on-disk size of a GGUF blob is nearly the on-GPU weight footprint because
    Ollama loads quantized tensors directly. The remaining lines are empirical
    constants chosen so 4B/Q4 vision models fit at num_ctx=2048 while 7B+/Q4
    vision models cleanly exceed the 4 GB cap from the project spec.
    """
    weights = max(0, int(model_size_bytes))
    kv_cache = max(0, int(num_ctx)) * _KV_CACHE_BYTES_PER_TOKEN
    vision = _VLM_VISION_OVERHEAD_BYTES if is_vision_model else 0
    runtime = _RUNTIME_OVERHEAD_BYTES
    safety = int(weights * _SAFETY_MARGIN_RATIO)
    return VramEstimate(
        model_name=str(model_name or ""),
        weights_bytes=weights,
        kv_cache_bytes=kv_cache,
        vision_overhead_bytes=vision,
        runtime_overhead_bytes=runtime,
        safety_margin_bytes=safety,
        num_ctx=int(num_ctx),
        is_vision_model=bool(is_vision_model),
    )


def pre_flight_vram_check(
    model_name: str,
    *,
    num_ctx: int | None = None,
) -> VramEstimate:
    """Estimate VRAM and refuse the load if it won't fit in 4 GB.

    Runs BEFORE any inference call. If the estimate blows the budget we
    raise ``VramBudgetExceededError`` (a ``TranslationBackendError``
    subclass) so the UI can surface it through the normal error path
    instead of crashing the GPU with a raw CUDA OOM.

    Three-step size resolution: LM Studio metadata first, then GGUF
    file size on disk, then a model-name regex. If all three fail we
    refuse - never blind-load.

    Args:
        model_name: LM Studio model id (e.g. ``"qwen3-vl-2b"``). Required.
        num_ctx:    Context window to size the KV cache against. Defaults
                    to ``AppConfig().num_ctx`` when omitted.

    Returns:
        Full VramEstimate breakdown when the load fits.

    Raises:
        VramBudgetExceededError: no model selected, size unresolvable, or
        estimate over ``VRAM_BUDGET_BYTES``.
    """
    cleaned_name = (model_name or "").strip()
    if not cleaned_name:
        raise VramBudgetExceededError(
            "VRAM Check Failed: no translator model is selected. "
            "Pick a model that LM Studio has loaded before running a translation."
        )

    info = lookup_model_info(cleaned_name)
    if info is None:
        raise VramBudgetExceededError(
            f"VRAM Check Failed: model '{cleaned_name}' is not listed by LM "
            "Studio. Make sure the LM Studio server is running (Developer tab → "
            "Start Server) and the model is downloaded."
        )

    model_size_bytes = lookup_model_size_bytes(cleaned_name)
    if model_size_bytes <= 0:
        raise VramBudgetExceededError(
            f"VRAM Check Failed: cannot derive a weight footprint for "
            f"'{cleaned_name}'. LM Studio did not report a size, no matching "
            ".gguf was found in the standard model directories, and the model "
            "id did not contain a recognizable parameter count. Set the "
            "LMSTUDIO_MODELS_DIR environment variable to point at LM Studio's "
            "models folder, or rename the selected model with a clearer suffix "
            "like '-3b'."
        )

    is_vlm = is_likely_vision_model(cleaned_name, lmstudio_type=str(info.get("type") or ""))
    loaded_ctx = int(info.get("loaded_context_length") or 0)
    effective_ctx = (
        int(num_ctx)
        if num_ctx is not None
        else (loaded_ctx if loaded_ctx > 0 else AppConfig().num_ctx)
    )
    estimate = estimate_vram_footprint(
        model_name=cleaned_name,
        model_size_bytes=model_size_bytes,
        num_ctx=effective_ctx,
        is_vision_model=is_vlm,
    )
    if not estimate.fits():
        raise VramBudgetExceededError(
            f"VRAM Check Failed: Model '{cleaned_name}' requires ~"
            f"{estimate.total_gb:.2f} GB VRAM, which exceeds the "
            f"{estimate.budget_gb:.2f} GB system limit. "
            f"Breakdown: {estimate.breakdown()}. "
            "Try a smaller model, lower the context window, or use a "
            "more aggressive quantization."
        )
    return estimate


class LMStudioModelRegistry:
    """Discovery facade over LM Studio's /api/v0/models endpoint."""

    @staticmethod
    def list_models() -> list[str]:
        return sorted({entry["name"] for entry in _cached_model_registry() if entry.get("name")})

    @staticmethod
    def list_models_with_metadata() -> list[dict[str, Any]]:
        """Return rich /api/v0/models entries (state, type, size, ctx lengths)."""
        return _cached_model_registry()


# Backwards-compatible alias for legacy import sites.
OllamaModelRegistry = LMStudioModelRegistry


def is_lmstudio_server_reachable() -> bool:
    try:
        payload = lmstudio_list_models_native()
    except (RuntimeError, OSError, urllib_error.URLError, ConnectionError):
        return False
    if isinstance(payload, dict):
        return "data" in payload or "models" in payload
    return False


# Backwards-compatible alias.
is_ollama_server_reachable = is_lmstudio_server_reachable


def choose_preferred_model(available_models: list[str], preferred: str = "") -> str:
    if not available_models:
        return preferred.strip()

    resolved = resolve_model_name(available_models, preferred)
    if resolved and _is_likely_vision_model(resolved):
        return resolved

    vision_models = [model for model in available_models if _is_likely_vision_model(model)]
    if not vision_models:
        return resolved or preferred.strip() or available_models[0]

    ranked_pattern_groups = [
        ("gemma3",),
        ("qwen2.5vl", "qwen2.5-vl"),
        ("qwen3-vl", "qwen3vl"),
        ("qwen2vl", "qwen2-vl", "qwen-vl", "qwenvl"),
        ("vision", "llava", "moondream", "minicpm"),
        ("qwen",),
        ("gemma",),
    ]
    for patterns in ranked_pattern_groups:
        for model in vision_models:
            lowered = model.lower()
            if any(pattern in lowered for pattern in patterns):
                return model
    return vision_models[0]


def inspect_lmstudio_backend(selected_model: str) -> LMStudioBackendStatus:
    """Snapshot of LM Studio reachability + the selected model's load state."""
    server_reachable = is_lmstudio_server_reachable()
    if not server_reachable:
        return LMStudioBackendStatus(
            server_reachable=False,
            selected_model=selected_model,
            selected_model_present=False,
            selected_model_loaded=False,
            available_models=[],
            message=(
                "LM Studio server is not reachable at "
                f"{_lmstudio_base_url()}. Open LM Studio, go to the Developer "
                "tab, and click Start Server (port 1234)."
            ),
        )

    available_models = LMStudioModelRegistry.list_models()
    resolved_selected = resolve_model_name(available_models, selected_model)
    selected_present = bool(resolved_selected)
    effective_selected = resolved_selected or selected_model
    selected_loaded = selected_present and is_model_loaded(effective_selected)

    if not selected_present:
        message = (
            f"Selected model '{selected_model}' is not registered with LM "
            f"Studio. Detected models: {', '.join(available_models[:6])}"
        )
    elif not selected_loaded:
        message = (
            f"LM Studio is up but '{effective_selected}' is not loaded. Open "
            "LM Studio → Developer tab → Load the model into VRAM before "
            "running RuneScan."
        )
    else:
        message = (
            f"LM Studio is ready. Loaded model: '{effective_selected}'. "
            f"Other detected models: {', '.join(available_models[:6])}"
        )

    return LMStudioBackendStatus(
        server_reachable=True,
        selected_model=effective_selected,
        selected_model_present=selected_present,
        selected_model_loaded=selected_loaded,
        available_models=available_models,
        message=message,
    )


# Backwards-compatible alias.
inspect_ollama_backend = inspect_lmstudio_backend


_LMS_CLI_PATH_CACHE: str | None = None
_LMS_CLI_RESOLVED: bool = False


def _resolve_lms_cli() -> str | None:
    """Locate the `lms` CLI. Returns the executable path, or None if missing.

    Resolution order:
      1. ``shutil.which("lms")`` — honours PATH.
      2. ``%LOCALAPPDATA%\\Programs\\LM Studio\\lms.exe`` (Windows install default).
      3. ``%USERPROFILE%\\.lmstudio\\bin\\lms.exe`` (alternate bin location).
    Result is cached for the lifetime of the process.
    """
    global _LMS_CLI_PATH_CACHE, _LMS_CLI_RESOLVED
    if _LMS_CLI_RESOLVED:
        return _LMS_CLI_PATH_CACHE

    found = shutil.which("lms")
    if not found and os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        user_home = os.environ.get("USERPROFILE", "")
        candidates = [
            os.path.join(local_app, "Programs", "LM Studio", "lms.exe") if local_app else "",
            os.path.join(user_home, ".lmstudio", "bin", "lms.exe") if user_home else "",
        ]
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                found = candidate
                break

    _LMS_CLI_PATH_CACHE = found or None
    _LMS_CLI_RESOLVED = True
    return _LMS_CLI_PATH_CACHE


def _run_lms(args: list[str], *, timeout_sec: float) -> tuple[bool, str]:
    """Invoke the cached `lms` CLI with the given arguments."""
    cli = _resolve_lms_cli()
    if not cli:
        return False, (
            "lms CLI not found on PATH. Install the LM Studio CLI from "
            "https://lmstudio.ai/docs/cli, or load the model manually from "
            "LM Studio's Developer tab."
        )
    try:
        proc = subprocess.run(
            [cli, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, f"`lms {' '.join(args)}` timed out after {int(timeout_sec)}s."
    except OSError as exc:
        return False, f"Failed to invoke lms CLI: {exc}"
    combined = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return proc.returncode == 0, combined


def lmstudio_load_model(model_id: str, *, timeout_sec: float = 120.0) -> tuple[bool, str]:
    """Load ``model_id`` into LM Studio via the `lms` CLI.

    Returns ``(success, message)``. ``lms load`` already swaps the resident
    model when called for a different id, so callers do not need to unload
    first. Invalidates the cached /api/v0/models snapshot on success so the
    UI's next read sees the new loaded state.
    """
    cleaned = (model_id or "").strip()
    if not cleaned:
        return False, "No model id supplied."
    ok, message = _run_lms(["load", cleaned, "-y"], timeout_sec=timeout_sec)
    if ok:
        invalidate_vram_check_cache()
        return True, f"LM Studio: loaded {cleaned}."
    return False, message or f"`lms load {cleaned}` failed."


def lmstudio_unload_all(*, timeout_sec: float = 30.0) -> tuple[bool, str]:
    """Unload every model currently resident in LM Studio."""
    ok, message = _run_lms(["unload", "--all"], timeout_sec=timeout_sec)
    if ok:
        invalidate_vram_check_cache()
        return True, "LM Studio: unloaded all models."
    return False, message or "`lms unload --all` failed."


def _extract_json(raw: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?", "", raw or "").strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end >= start:
        data = json.loads(cleaned[start : end + 1])
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start == -1 or obj_end < obj_start:
        return []
    data = json.loads(cleaned[obj_start : obj_end + 1])
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("regions", "items", "translations", "results", "data"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if "translation" in data or "translated_text" in data:
            return [data]
    return []


def _response_text(response: Any) -> str:
    """Extract assistant content from an OpenAI-shape /v1/chat/completions response.

    Falls back to the legacy Ollama shape (``response.message.content``) so any
    cached fixtures or alternate code paths still parse.
    """
    if isinstance(response, dict):
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    content = message.get("content", "")
                    if isinstance(content, list):
                        # Vision-style content blocks; concatenate text parts.
                        return "".join(
                            str(block.get("text", ""))
                            for block in content
                            if isinstance(block, dict) and block.get("type") == "text"
                        )
                    return str(content or "")
                text = first.get("text")
                if isinstance(text, str):
                    return text
        legacy_message = response.get("message")
        if isinstance(legacy_message, dict):
            return str(legacy_message.get("content", ""))
    return ""


def _response_thinking(response: Any) -> str:
    """Extract chain-of-thought text if the model wrapped it in <think>...</think>.

    LM Studio's OpenAI endpoint does not expose a separate thinking channel, so
    we recover it from the content body when the model emits the tag pattern.
    """
    content = _response_text(response)
    if not content:
        return ""
    matches = re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return "\n".join(match.strip() for match in matches if match.strip())
    return ""


def _plain_text_fallback(raw: str) -> str:
    cleaned = re.sub(r"```(?:json)?", "", raw or "").strip()
    cleaned = re.sub(r"^\s*[\[{].*[\]}]\s*$", "", cleaned, flags=re.DOTALL).strip()
    return cleaned


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text or ""))


def _usable_fallback_translation(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.lower().strip(" .!?'\"")
    banned = {
        "none",
        "null",
        "n/a",
        "na",
        "no text",
        "no readable text",
        "unreadable",
        "unknown",
        "unclear",
        "illegible",
        "can't tell",
        "cannot tell",
        "cannot determine",
    }
    if lowered in banned:
        return False
    return bool(re.search(r"[A-Za-z]", cleaned))


def _sanitize_translation_text(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"^here(?:'s| is)\s+the\s+translation(?:\s+of\s+the\s+readable\s+text\s+in\s+the\s+image)?\s*:\s*",
                     "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^translation\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    quote_match = re.search(r'"([^"\n]{2,240})"', cleaned)
    if quote_match:
        return quote_match.group(1).strip()
    lines = [line.strip(" -\t") for line in cleaned.splitlines() if line.strip()]
    if len(lines) >= 2 and not re.search(r"[A-Za-z]", lines[0]) and re.search(r"[A-Za-z]", lines[1]):
        return lines[1]
    cleaned = cleaned.strip()
    if not _usable_fallback_translation(cleaned):
        return ""
    return cleaned


def _contains_hangul(text: str) -> bool:
    return bool(re.search(r"[\uac00-\ud7af]", text or ""))


def _contains_kana(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff]", text or ""))


def _contains_han(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text or ""))


def _detect_cjk_language(text: str, preferred: str = "") -> str:
    preferred = (preferred or "").strip().lower()
    if preferred in {"ja", "ko", "zh", "zh_sim", "zh_tra"}:
        return "zh" if preferred.startswith("zh") else preferred
    if _contains_hangul(text):
        return "ko"
    if _contains_kana(text):
        return "ja"
    if _contains_han(text):
        return "zh"
    return ""


def _count_native_script_chars(text: str, language: str) -> int:
    if language == "ja":
        return sum(
            1
            for char in text
            if ("\u3040" <= char <= "\u30ff") or ("\u3400" <= char <= "\u9fff")
        )
    if language == "ko":
        return sum(1 for char in text if "\uac00" <= char <= "\ud7af")
    if language == "zh":
        return sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    return 0


def _source_text_is_usable(text: str, language_hint: str = "") -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    language = _detect_cjk_language(cleaned, preferred=language_hint)
    if not language:
        return False
    native_count = _count_native_script_chars(cleaned, language)
    if native_count <= 0:
        return False
    significant = sum(1 for char in cleaned if char.isalnum() or _contains_cjk(char))
    latin_count = sum(1 for char in cleaned if ("A" <= char <= "Z") or ("a" <= char <= "z"))
    if len(cleaned) <= 3:
        return native_count >= 1
    if significant <= 0:
        return False
    native_ratio = native_count / float(significant)
    if native_ratio < 0.45:
        return False
    if language == "ja":
        kana_count = sum(1 for char in cleaned if "\u3040" <= char <= "\u30ff")
        if latin_count > max(2, native_count // 5):
            return False
        if native_count >= 6 and kana_count == 0 and latin_count:
            return False
        if cleaned.count(" ") >= 3 and native_count >= 6:
            return False
    elif language in {"ko", "zh"} and latin_count > max(3, native_count // 4):
        return False
    return True


def _source_text_quality_score(text: str, language_hint: str = "") -> int:
    cleaned = _normalize_source_text(text, language_hint=language_hint)
    if not cleaned:
        return 0
    language = _detect_cjk_language(cleaned, preferred=language_hint)
    native_count = _count_native_script_chars(cleaned, language) if language else 0
    latin_count = sum(1 for char in cleaned if "A" <= char <= "Z" or "a" <= char <= "z")
    digit_count = sum(1 for char in cleaned if char.isdigit())
    score = len(cleaned) + (native_count * 3)
    if language == "ja":
        kana_count = sum(1 for char in cleaned if "\u3040" <= char <= "\u30ff")
        han_count = sum(1 for char in cleaned if "\u3400" <= char <= "\u9fff")
        if kana_count:
            score += 16
        if kana_count and han_count:
            score += 10
        score -= latin_count * 3
        score -= cleaned.count(" ") * 3
    elif language == "zh":
        score -= latin_count * 2
        score -= cleaned.count(" ") * 2
    elif language == "ko":
        score -= latin_count * 2
    if "/" in cleaned and digit_count >= 4:
        score -= 18
    return score


def _source_text_needs_reread(text: str, language_hint: str = "") -> bool:
    cleaned = _normalize_source_text(text, language_hint=language_hint)
    if not _source_text_is_usable(cleaned, language_hint=language_hint):
        return True
    language = _detect_cjk_language(cleaned, preferred=language_hint)
    latin_count = sum(1 for char in cleaned if "A" <= char <= "Z" or "a" <= char <= "z")
    digit_count = sum(1 for char in cleaned if char.isdigit())
    if language == "ja":
        native_count = _count_native_script_chars(cleaned, language)
        if latin_count > 0:
            return True
        if native_count >= 6 and cleaned.count(" ") >= 2:
            return True
        if "/" in cleaned and digit_count >= 4:
            return True
    return False


def _normalize_source_text(text: str, language_hint: str = "") -> str:
    translation_table = str.maketrans(
        {
            "０": "0",
            "１": "1",
            "２": "2",
            "３": "3",
            "４": "4",
            "５": "5",
            "６": "6",
            "７": "7",
            "８": "8",
            "９": "9",
            "．": ".",
            "：": ":",
            "／": "/",
            "　": " ",
        }
    )
    cleaned = " ".join((text or "").translate(translation_table).split()).strip()
    if not cleaned:
        return ""
    language = _detect_cjk_language(cleaned, preferred=language_hint)
    if language in {"ja", "zh"}:
        cleaned = re.sub(r"(?<=[\u3040-\u30ff\u3400-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u9fff])", "", cleaned)
    if language == "ja":
        cleaned = re.sub(r"\s+([。、！？』」])", r"\1", cleaned)
        cleaned = re.sub(r"([『「])\s+", r"\1", cleaned)
    return cleaned.strip()


def _looks_like_novel_ui_noise(text: str) -> bool:
    cleaned = re.sub(r"\s+", "", (text or "").strip())
    if not cleaned:
        return True
    markers = (
        ">>続きを読む",
        "続きを読む",
        "最初へ",
        "前へ",
        "次へ",
        "最後へ",
        "ページトップへ",
        "ブックマーク",
        "作品情報",
        "感想",
        "レビュー",
        "ログイン",
        "表示調整",
        "作者",
        "最新エピソード掲載日",
        "エピソード",
        "縦書きPDF",
        "作者マイページ",
        "情報提供",
        "無断転載",
        "著作権",
        "お問い合わせ",
        "小説家になろう",
        "小説を読もう",
        "作品検索",
        "注意",
        "フィクション",
        "一切関係ありません",
    )
    return any(marker in cleaned for marker in markers)


def _strip_trailing_date_metadata(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"\s*\(?改\)?\s*$", "", cleaned)
    cleaned = re.sub(
        r"\s*\d{4}/\d{1,2}/\d{1,2}\s*\d{1,2}[:.]\d{2}(?::\d{2})?\s*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|,;")
    return cleaned


def _preserve_leading_number(source_text: str, translation: str) -> str:
    source = _normalize_source_text(source_text, language_hint="ja")
    output = (translation or "").strip()
    if not source or not output:
        return output

    source_match = re.match(r"^([0-9]{1,3})(?:[.\s]+)", source)
    if not source_match:
        return output
    source_number = source_match.group(1)

    output = re.sub(
        r"^(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty(?:[- ][A-Za-z]+)?|thirty(?:[- ][A-Za-z]+)?|forty(?:[- ][A-Za-z]+)?|fifty(?:[- ][A-Za-z]+)?|"
        r"sixty(?:[- ][A-Za-z]+)?|seventy(?:[- ][A-Za-z]+)?|eighty(?:[- ][A-Za-z]+)?|ninety(?:[- ][A-Za-z]+)?)"
        r"(?:[.:\-]\s*|\s+)",
        "",
        output,
        flags=re.IGNORECASE,
    )
    output_match = re.match(r"^(\d{1,3})(?:[.\s]+)", output)
    if output_match:
        if output_match.group(1) == source_number:
            return output
        output = output[output_match.end() :].strip()
    return f"{source_number} {output}".strip()


def _extract_translation_from_thinking(thinking: str, source_text: str = "") -> str:
    cleaned = (thinking or "").replace("<think>", "").replace("</think>", "").strip()
    banned_prefixes = (
        "output only",
        "translate this",
        "the user wants me",
        "okay, let's",
        "hmm, the user",
    )
    sentence_match = re.search(r"translates to\s+(.+?)(?:\n|$)", cleaned, flags=re.IGNORECASE)
    if sentence_match:
        sentence_quotes = re.findall(r'"([^"]+)"', sentence_match.group(1))
        sentence_quotes.extend(re.findall(r"'([^']+)'", sentence_match.group(1)))
        usable_quotes = [
            candidate.strip()
            for candidate in sentence_quotes
            if candidate.strip() and candidate.strip() != source_text and re.search(r"[A-Za-z]", candidate)
        ]
        if usable_quotes:
            usable_quotes.sort(key=lambda candidate: (len(candidate.split()), len(candidate)), reverse=True)
            return usable_quotes[0]

    patterns = [
        r'translates to "([^"]+)"',
        r"translates to '([^']+)'",
        r'translated as "([^"]+)"',
        r'translated as \'([^\']+)\'',
        r'english translation(?: is|:)? "([^"]+)"',
        r'english translation(?: is|:)? \'([^\']+)\'',
        r'means "([^"]+)"',
        r"means '([^']+)'",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            lowered = candidate.lower()
            if (
                candidate
                and candidate != source_text
                and re.search(r"[A-Za-z]", candidate)
                and not lowered.startswith(banned_prefixes)
            ):
                return candidate

    quoted = re.findall(r'"([^"]{2,160})"', cleaned)
    quoted.extend(re.findall(r"'([^']{2,160})'", cleaned))
    for candidate in quoted:
        candidate = candidate.strip()
        lowered = candidate.lower()
        if (
            candidate
            and candidate != source_text
            and re.search(r"[A-Za-z]", candidate)
            and not lowered.startswith(banned_prefixes)
        ):
            return candidate

    for line in cleaned.splitlines():
        candidate = line.strip(" -:.\t")
        lowered = candidate.lower()
        if (
            candidate
            and re.search(r"[A-Za-z]", candidate)
            and not _contains_cjk(candidate)
            and not lowered.startswith(banned_prefixes)
        ):
            return candidate
    return ""


def _extract_source_from_thinking(thinking: str) -> str:
    cleaned = (thinking or "").replace("<think>", "").replace("</think>", "").strip()
    quoted = re.findall(r'"([^"]+)"', cleaned)
    for candidate in quoted:
        candidate = candidate.strip()
        if _contains_cjk(candidate):
            return candidate

    matches = re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7afー々〆ヵヶ！!？?、。・]+", cleaned)
    if not matches:
        return ""

    output: list[str] = []
    recent: list[str] = []
    for token in matches:
        token = token.strip()
        if not token:
            continue
        if token in recent[-3:]:
            break
        output.append(token)
        recent.append(token)
        if len(output) >= 24:
            break
    return "".join(output).strip()


@lru_cache(maxsize=4)
def _marian_fallback_model(lang_code: str):
    if MarianTokenizer is None or MarianMTModel is None:
        raise RuntimeError("transformers MarianMT classes not available")
    model_map = {
        "ja": "Helsinki-NLP/opus-mt-ja-en",
        "ko": "Helsinki-NLP/opus-mt-ko-en",
        "zh": "Helsinki-NLP/opus-mt-zh-en",
    }
    model_name = model_map.get(lang_code)
    if not model_name:
        raise RuntimeError(f"No local fallback model configured for language: {lang_code}")
    # Use the dedicated Marian classes — newer transformers releases removed
    # MarianMT from AutoTokenizer's registry, so AutoTokenizer.from_pretrained
    # raises a huge "Unrecognized configuration class …" wall of text.
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    return tokenizer, model


def _looks_bad_translation(source_text: str, translation: str) -> bool:
    candidate = (translation or "").strip()
    if not candidate:
        return True
    if _contains_cjk(candidate):
        return True
    if not re.search(r"[A-Za-z]", candidate):
        return True
    if len(candidate.split()) < 2 and len(source_text) >= 6:
        return True
    if not source_text.strip() and len(candidate.split()) < 3:
        return True
    suspicious = {"tame", "you", "your", "job", "work", "die", "die even", "unknown", "unclear", "illegible"}
    if candidate.lower().strip(" .!?,\"'") in suspicious:
        return True
    lowered = candidate.lower()
    meta_markers = (
        "the user wants me",
        "translation request",
        "output only",
        "ocr-extracted",
        "translate this",
        "i need to",
        "i must",
        "let's tackle",
        "copyright of works",
        "unauthorized translation prohibited",
        "page top",
        "works listed above",
        "work you've been working",
    )
    if any(marker in lowered for marker in meta_markers):
        return True
    if candidate.count('"') % 2 == 1 or candidate.count("'") > 6:
        return True
    return False


@lru_cache(maxsize=2048)
def _cached_local_cjk_translation(language: str, source_text: str) -> str:
    tokenizer, model = _marian_fallback_model(language)
    inputs = tokenizer([source_text], return_tensors="pt", padding=True)
    generated = model.generate(**inputs, max_new_tokens=64)
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return decoded[0].strip() if decoded else ""


def _local_cjk_translation(
    source_text: str,
    *,
    language_hint: str = "",
    log: Callable[[str], None] | None = None,
) -> str:
    if not source_text.strip():
        return ""
    language = _detect_cjk_language(source_text, preferred=language_hint)
    if language not in {"ja", "ko", "zh"}:
        return ""
    try:
        translation = _cached_local_cjk_translation(language, source_text)
        if log and translation:
            label = {"ja": "Japanese", "ko": "Korean", "zh": "Chinese"}[language]
            log(f"Used local {label} fallback translator.")
        return translation
    except Exception as exc:
        if log:
            # Some transformers errors include a multi-KB list of supported
            # model types — clip to the first line so it doesn't drown the log.
            brief = str(exc).split("\n", 1)[0][:200]
            log(f"Local {language} fallback translator unavailable: {brief}")
        return ""


@lru_cache(maxsize=4096)
def _cached_lmstudio_text_translation(
    model: str,
    source_text: str,
    request_timeout_sec: int,
    max_tokens: int,
) -> tuple[str, str]:
    response = lmstudio_chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "Translate Japanese/Korean/Chinese to natural English.\n"
                    "\n"
                    "HARD RULES — violating any of these is failure:\n"
                    "1. Output ONLY the English translation. Nothing else.\n"
                    "2. NO preamble. Do NOT write 'I'll translate', 'Here's my attempt', "
                    "'Here is the translation', 'Sure,', 'Translation:', or any opener.\n"
                    "3. NO source restatement. Do NOT quote, echo, or repeat the original characters.\n"
                    "4. NO commentary, notes, explanations, or apologies.\n"
                    "5. Preserve proper nouns (names) as names. Romanise unknown names.\n"
                    "6. If the input is unreadable OCR garbage, output a single hyphen: -\n"
                    "\n"
                    "Example 1:\n"
                    "Input: 今日はいい天気ですね。\n"
                    "Output: It's nice weather today, isn't it?\n"
                    "\n"
                    "Example 2:\n"
                    "Input: 椎名真昼は美しい少女だ。\n"
                    "Output: Shiina Mahiru is a beautiful girl.\n"
                    "\n"
                    "Input:\n"
                    f"{source_text}\n"
                    "Output:"
                ),
            }
        ],
        options={
            "temperature": 0.0,
            "num_predict": min(max_tokens, 96),
            "_request_timeout_sec": request_timeout_sec,
        },
    )
    return _response_text(response).strip(), _response_thinking(response).strip()


# Alias preserved for any caller still importing the Ollama-era name.
_cached_ollama_text_translation = _cached_lmstudio_text_translation


@lru_cache(maxsize=2048)
def _cached_lmstudio_title_translation(
    model: str,
    source_text: str,
    request_timeout_sec: int,
    max_tokens: int,
) -> tuple[str, str]:
    response = lmstudio_chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are translating one OCR-extracted chapter title from Japanese, Korean, or Chinese into concise natural English. "
                    "The OCR may contain minor mistakes or broken spacing. Preserve numbering like 01, 02, etc. "
                    "Silently correct obvious OCR mistakes when the intended title is clear from common wording or honorific patterns. "
                    "Do not invent plot details. Chapter titles are usually noun phrases, not commands. "
                    "If a title is obviously truncated at the end, infer the natural completed phrase only when it is very clear. "
                    "Render role-based honorifics naturally in English titles instead of forcing '-sama' or 'Lord' when a simple title reads better. "
                    "Output only the final English title in natural title case. No notes. No source restatement.\n"
                    f"{source_text}"
                ),
            }
        ],
        options={
            "temperature": 0.0,
            "num_predict": min(max_tokens, 72),
            "_request_timeout_sec": request_timeout_sec,
        },
    )
    return _response_text(response).strip(), _response_thinking(response).strip()


_cached_ollama_title_translation = _cached_lmstudio_title_translation


def _extract_string_array(raw: str) -> list[str]:
    cleaned = re.sub(r"```(?:json)?", "", raw or "").strip()
    data: Any
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    try:
        if start != -1 and end >= start:
            data = json.loads(cleaned[start : end + 1])
        else:
            obj_start = cleaned.find("{")
            obj_end = cleaned.rfind("}")
            if obj_start == -1 or obj_end < obj_start:
                raise ValueError("No JSON object or array found.")
            data = json.loads(cleaned[obj_start : obj_end + 1])
    except Exception:
        key_matches = re.findall(r'"([^"\n][^"\n]{2,}?)"\s*:', cleaned)
        if key_matches:
            return [match.strip() for match in key_matches if match.strip()]
        value_matches = re.findall(r':\s*"([^"\n][^"\n]{2,}?)"', cleaned)
        if value_matches:
            return [match.strip() for match in value_matches if match.strip()]
        return []

    if isinstance(data, dict):
        if data and all(isinstance(key, str) for key in data.keys()) and all(str(value).strip() in {"", "None", "null"} for value in data.values()):
            return [key.strip() for key in data.keys() if key.strip()]
        output: list[str] = []
        for value in data.values():
            if isinstance(value, str) and value.strip():
                output.append(value.strip())
        return output
    if not isinstance(data, list):
        return []
    output: list[str] = []
    for item in data:
        if isinstance(item, str):
            output.append(item.strip())
        elif isinstance(item, dict):
            value = item.get("translation") or item.get("text") or item.get("value")
            if isinstance(value, str):
                output.append(value.strip())
    return output


@lru_cache(maxsize=512)
def _cached_lmstudio_batch_translation(
    model: str,
    source_lines: tuple[str, ...],
    request_timeout_sec: int,
    max_tokens: int,
) -> tuple[str, str]:
    numbered_lines = "\n".join(f"{index + 1}. {line}" for index, line in enumerate(source_lines))
    response = lmstudio_chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a literal translator from Japanese, Korean, or Chinese into English. "
                    "The input lines are noisy OCR output from a webpage screenshot. "
                    "Translate ONLY what is actually written. "
                    "RULES:\n"
                    "- Translate each numbered line independently and literally. "
                    "Do not combine, merge, or summarize lines.\n"
                    "- If a line is too corrupted by OCR errors to read confidently, "
                    "output your best literal guess of just that line — keep it SHORT and faithful. "
                    "Never extend it with plot details that aren't in the source.\n"
                    "- DO NOT invent characters, places, events, plot, or descriptions "
                    "that are not literally present in the source text. "
                    "If the source says 'X', output the English of 'X' — nothing more.\n"
                    "- Keep proper nouns (names) intact. Romanise unfamiliar names rather than translating them.\n"
                    "- If a line is pure UI noise / navigation / numbers (e.g. '次へ', '>>続き', "
                    "'100', dates, episode counts), output an empty string \"\" for that line.\n"
                    "- Output a JSON array of strings, length exactly equal to the number "
                    "of input lines, in the same order. No prose, no markdown, no commentary.\n\n"
                    f"{numbered_lines}"
                ),
            }
        ],
        options={
            "temperature": 0.0,
            "num_predict": min(max_tokens, max(192, 80 * len(source_lines))),
            "_request_timeout_sec": request_timeout_sec,
        },
        format="json",
    )
    return _response_text(response).strip(), _response_thinking(response).strip()


_cached_ollama_batch_translation = _cached_lmstudio_batch_translation


def warm_translation_pipeline(log: Callable[[str], None] | None = None) -> None:
    """Prime the OCR readers and (when LM Studio is ready) the text-translation cache."""
    warm_ocr_support(log)
    try:
        config = load_config()
        status = inspect_lmstudio_backend(config.translator_model)
        if not status.ready:
            return
        _cached_lmstudio_text_translation(
            config.translator_model,
            "こんにちは",
            min(config.request_timeout_sec, 20),
            min(config.max_tokens, 48),
        )
        if log:
            log(f"Warmed LM Studio model: {config.translator_model}")
    except (TranslationBackendError, RuntimeError, OSError) as exc:
        if log:
            log(f"LM Studio warmup skipped: {exc}")


def _image_cache_key(image: Image.Image, config: AppConfig) -> str:
    thumb = image.convert("L").resize((96, 96), Image.BILINEAR)
    digest = hashlib.sha1(thumb.tobytes()).hexdigest()
    return f"{config.translator_model}|{image.size[0]}x{image.size[1]}|{digest}"


def _get_cached_regions(cache_key: str) -> list[TextRegion] | None:
    with _IMAGE_REGION_CACHE_LOCK:
        regions = _IMAGE_REGION_CACHE.get(cache_key)
        if regions is None:
            return None
        _IMAGE_REGION_CACHE.move_to_end(cache_key)
        return list(regions)


def _source_cache_key(crop: Image.Image, language_hint: str, prefer_vlm_reread: bool) -> str:
    thumb = crop.convert("L").resize((160, 72), Image.BILINEAR)
    digest = hashlib.sha1(thumb.tobytes()).hexdigest()
    return f"{language_hint}|{int(prefer_vlm_reread)}|{crop.size[0]}x{crop.size[1]}|{digest}"


def _get_cached_source_text(cache_key: str) -> str | None:
    with _SOURCE_TEXT_CACHE_LOCK:
        value = _SOURCE_TEXT_CACHE.get(cache_key)
        if value is None:
            return None
        _SOURCE_TEXT_CACHE.move_to_end(cache_key)
        return value


def _store_cached_source_text(cache_key: str, value: str) -> None:
    with _SOURCE_TEXT_CACHE_LOCK:
        _SOURCE_TEXT_CACHE[cache_key] = value
        _SOURCE_TEXT_CACHE.move_to_end(cache_key)
        while len(_SOURCE_TEXT_CACHE) > _SOURCE_TEXT_CACHE_LIMIT:
            _SOURCE_TEXT_CACHE.popitem(last=False)


def _store_cached_regions(cache_key: str, regions: list[TextRegion]) -> None:
    with _IMAGE_REGION_CACHE_LOCK:
        _IMAGE_REGION_CACHE[cache_key] = list(regions)
        _IMAGE_REGION_CACHE.move_to_end(cache_key)
        while len(_IMAGE_REGION_CACHE) > _IMAGE_REGION_CACHE_LIMIT:
            _IMAGE_REGION_CACHE.popitem(last=False)


def invalidate_translation_caches() -> None:
    """Drop cached translations and per-image region snapshots.

    Call this when a setting that influences translation output (model,
    content-type mode, OCR quality, capture width, force_ocr_only) changes,
    so the next scan cycle re-translates instead of returning a stale cache
    hit produced under the previous setting.
    """
    with _IMAGE_REGION_CACHE_LOCK:
        _IMAGE_REGION_CACHE.clear()
    _cached_lmstudio_text_translation.cache_clear()
    _cached_lmstudio_title_translation.cache_clear()
    _cached_lmstudio_batch_translation.cache_clear()


def _spatial_cache_key(
    box_w: int,
    box_h: int,
    source_text: str,
    *,
    grid: int,
) -> str:
    """Position-independent key for the per-region cache.

    Anchored on (snapped width, snapped height, source-text prefix) — *not*
    box position. This is what lets a scrolled bubble (same text, same size,
    new Y) reuse the previous frame's translation. Two truly distinct bubbles
    with identical content and dimensions would collide, but since the cached
    payload is a translation (a pure function of source text), the lookup is
    still semantically correct. Callers must relocate the returned region's
    coordinates to the current candidate before rendering.
    """
    snap_w = max(grid, (box_w // grid) * grid)
    snap_h = max(grid, (box_h // grid) * grid)
    anchor = (source_text or "").strip().lower()[:60]
    return f"src:{snap_w}:{snap_h}:{anchor}"


def _get_cached_region_for_key(region_key: str) -> TextRegion | None:
    """Look up a single translated region by its spatial key (see _spatial_cache_key)."""
    if not region_key:
        return None
    with _REGION_CELL_CACHE_LOCK:
        cached = _REGION_CELL_CACHE.get(region_key)
        if cached is None:
            return None
        _REGION_CELL_CACHE.move_to_end(region_key)
        return cached


def _store_cached_region(region_key: str, region: TextRegion, *, limit: int) -> None:
    """Store a translated region in the spatial cache, bounded by ``limit``."""
    if not region_key:
        return
    effective_limit = max(8, int(limit))
    with _REGION_CELL_CACHE_LOCK:
        _REGION_CELL_CACHE[region_key] = region
        _REGION_CELL_CACHE.move_to_end(region_key)
        while len(_REGION_CELL_CACHE) > effective_limit:
            _REGION_CELL_CACHE.popitem(last=False)


def _seed_region_cell_cache(regions: list[TextRegion], *, grid: int, limit: int) -> None:
    """Repopulate the per-region cache from a known-good list (e.g. last scan).

    Stores under the source-text-anchored key so subsequent OCR candidate
    lookups can find these entries before any translation work.
    """
    if not regions:
        return
    for region in regions:
        key = _spatial_cache_key(
            region.width,
            region.height,
            region.source_text,
            grid=grid,
        )
        _store_cached_region(key, region, limit=limit)


def _clear_region_cell_cache() -> None:
    """Drop every entry from the per-region cache (used on full-frame invalidation)."""
    with _REGION_CELL_CACHE_LOCK:
        _REGION_CELL_CACHE.clear()


def _apply_capture_offset(
    regions: list[TextRegion],
    capture_bounds: CaptureBounds | None,
) -> list[TextRegion]:
    if capture_bounds is None:
        return list(regions)
    return [region.with_offset(capture_bounds.x, capture_bounds.y) for region in regions]


def _allow_full_region_overlay(image: Image.Image) -> bool:
    width, height = image.size
    return width <= 620 and height <= 320 and (width * height) <= 180_000


def _box_center_x(box: OcrBox) -> float:
    return box.x + (box.width / 2.0)


def _box_right(box: OcrBox) -> int:
    return box.x + box.width


def _box_bottom(box: OcrBox) -> int:
    return box.y + box.height


def _box_center_y(box: OcrBox) -> float:
    return box.y + (box.height / 2.0)


def _horizontal_overlap_ratio(a: OcrBox, b: OcrBox) -> float:
    left = max(a.x, b.x)
    right = min(_box_right(a), _box_right(b))
    overlap = max(0, right - left)
    base = max(1, min(a.width, b.width))
    return overlap / float(base)


def _looks_like_novel_page(boxes: list[OcrBox], image_size: tuple[int, int]) -> bool:
    if len(boxes) < 5:
        return False
    image_w, image_h = image_size
    if image_w < 900 or image_h < 700:
        return False
    center_boxes = [
        box for box in boxes
        if (image_w * 0.22) <= _box_center_x(box) <= (image_w * 0.78)
        and box.width >= int(image_w * 0.16)
    ]
    return len(center_boxes) >= max(4, int(len(boxes) * 0.55))


def _looks_like_title_list_page(boxes: list[OcrBox], image_size: tuple[int, int]) -> bool:
    if len(boxes) < 8:
        return False
    image_w, image_h = image_size
    if image_w < 900 or image_h < 700:
        return False

    row_like = [
        box for box in boxes
        if box.y >= int(image_h * 0.16)
        and box.height <= int(image_h * 0.085)
        and int(image_w * 0.10) <= box.width <= int(image_w * 0.60)
        and (image_w * 0.18) <= _box_center_x(box) <= (image_w * 0.62)
    ]
    if len(row_like) < 8:
        return False

    first_row_y = min(box.y for box in row_like)
    last_row_y = max(box.y for box in row_like)
    row_span = last_row_y - first_row_y
    if first_row_y > int(image_h * 0.42):
        return False
    if row_span < int(image_h * 0.28):
        return False
    body_like_above = [
        box for box in boxes
        if box.y < first_row_y
        and box.width >= int(image_w * 0.18)
        and box.height <= int(image_h * 0.09)
        and (image_w * 0.24) <= _box_center_x(box) <= (image_w * 0.78)
    ]
    if first_row_y > int(image_h * 0.42) and len(body_like_above) >= 3:
        return False

    numbered_rows = [
        box
        for box in row_like
        if re.match(
            r"^\s*[0-9０-９]{1,3}(?:[.\s]|$)",
            _normalize_source_text(_strip_trailing_date_metadata(box.raw_text), language_hint="ja"),
        )
    ]
    row_gap = max(16, int(image_h * 0.02))
    date_like = [
        box
        for box in boxes
        if box.y >= first_row_y - row_gap
        and box.y <= last_row_y + row_gap
        and box.height <= int(image_h * 0.085)
        and _box_center_x(box) >= (image_w * 0.62)
        and int(image_w * 0.05) <= box.width <= int(image_w * 0.20)
    ]
    aligned_date_rows = 0
    for row_box in row_like:
        if any(abs(_box_center_y(date_box) - _box_center_y(row_box)) <= row_gap for date_box in date_like):
            aligned_date_rows += 1

    sorted_x = sorted(box.x for box in row_like)
    sorted_w = sorted(box.width for box in row_like)
    median_x = sorted_x[len(sorted_x) // 2]
    median_w = sorted_w[len(sorted_w) // 2]
    uniform_rows = [
        box
        for box in row_like
        if abs(box.x - median_x) <= max(30, int(image_w * 0.03))
        and abs(box.width - median_w) <= max(96, int(image_w * 0.08))
    ]

    recommendation_like = [
        box
        for box in boxes
        if box.y >= first_row_y - max(18, int(image_h * 0.02))
        and box.y <= last_row_y + int(image_h * 0.14)
        and box.width >= int(image_w * 0.40)
        and box.height >= int(image_h * 0.06)
    ]
    if len(numbered_rows) < 4 and aligned_date_rows < 4 and recommendation_like:
        return False

    return (
        len(numbered_rows) >= 4
        or aligned_date_rows >= 4
        or (len(uniform_rows) >= 10 and row_span >= int(image_h * 0.38))
    )


def _select_title_list_boxes(boxes: list[OcrBox], image_size: tuple[int, int]) -> list[OcrBox]:
    image_w, image_h = image_size
    candidates = [
        box for box in boxes
        if box.y >= int(image_h * 0.16)
        and box.height <= int(image_h * 0.085)
        and int(image_w * 0.10) <= box.width <= int(image_w * 0.60)
        and (image_w * 0.18) <= _box_center_x(box) <= (image_w * 0.62)
    ]
    if not candidates:
        return boxes

    candidates.sort(key=lambda box: (box.y, box.x))
    row_gap = max(14, int(image_h * 0.018))
    selected: list[OcrBox] = []
    for box in candidates:
        if not selected:
            selected.append(box)
            continue
        previous = selected[-1]
        if abs(_box_center_y(box) - _box_center_y(previous)) <= row_gap:
            if box.width > previous.width or box.confidence > previous.confidence:
                selected[-1] = box
            continue
        selected.append(box)

    title_boxes: list[OcrBox] = []
    max_right = int(image_w * 0.54)
    for box in selected[:24]:
        natural_right = box.x + box.width
        if natural_right <= max_right:
            right = natural_right
        else:
            right = min(max_right, box.x + int(box.width * 0.62))
        width = max(1, right - box.x)
        title_boxes.append(
            OcrBox(
                x=box.x,
                y=box.y,
                width=width,
                height=box.height,
                raw_text=box.raw_text,
                confidence=box.confidence,
                language_hint=box.language_hint,
            ).expanded(image_size, margin=6)
        )

    return title_boxes or boxes


def _merge_novel_group(group: list[OcrBox], image_size: tuple[int, int]) -> OcrBox:
    x = min(box.x for box in group)
    y = min(box.y for box in group)
    right = max(_box_right(box) for box in group)
    bottom = max(_box_bottom(box) for box in group)
    raw_text = " ".join(box.raw_text for box in group if box.raw_text.strip()).strip()
    confidence = sum(box.confidence for box in group) / float(len(group))
    language_hint = max(
        (box.language_hint for box in group),
        key=lambda hint: sum(1 for box in group if box.language_hint == hint),
        default="",
    )
    return OcrBox(
        x=x,
        y=y,
        width=max(1, right - x),
        height=max(1, bottom - y),
        raw_text=raw_text,
        confidence=confidence,
        language_hint=language_hint,
    ).expanded(image_size, margin=10)


def _group_novel_boxes(boxes: list[OcrBox], image_size: tuple[int, int]) -> list[OcrBox]:
    image_w, image_h = image_size
    blank_text_boxes = sum(1 for box in boxes if not box.raw_text.strip())
    if blank_text_boxes >= max(3, len(boxes) // 2):
        return boxes
    candidate_boxes = [
        box for box in boxes
        if box.y >= int(image_h * 0.14)
        and box.width >= int(image_w * 0.14)
        and box.width <= int(image_w * 0.68)
        and box.height <= int(image_h * 0.075)
        and (image_w * 0.22) <= _box_center_x(box) <= (image_w * 0.78)
    ]
    if not candidate_boxes:
        return boxes

    candidate_boxes.sort(key=lambda box: (box.y, box.x))
    groups: list[list[OcrBox]] = []
    for box in candidate_boxes:
        placed = False
        for group in groups:
            last = group[-1]
            if len(group) >= 2:
                continue
            vertical_gap = box.y - _box_bottom(last)
            if vertical_gap > max(18, int(image_h * 0.02)):
                continue
            if _horizontal_overlap_ratio(box, last) < 0.72:
                continue
            if abs(box.x - last.x) > max(20, int(image_w * 0.025)):
                continue
            group.append(box)
            placed = True
            break
        if not placed:
            groups.append([box])

    grouped: list[OcrBox] = []
    for group in groups:
        if len(group) == 1:
            grouped.append(group[0])
            continue

        merged = _merge_novel_group(group, image_size)
        if merged.width > int(image_w * 0.72) or merged.height > int(image_h * 0.11):
            grouped.extend(group)
            continue
        grouped.append(merged)

    return grouped or boxes


def _looks_like_bright_novel_page(image: Image.Image) -> bool:
    gray = np.array(image.convert("L"))
    if gray.size == 0:
        return False
    mean_brightness = float(gray.mean())
    dark_ratio = float((gray < 220).mean())
    return mean_brightness >= 198.0 and dark_ratio <= 0.18


def _prefer_reading_column_boxes(boxes: list[OcrBox], image_size: tuple[int, int]) -> list[OcrBox]:
    image_w, image_h = image_size
    if image_w < 900 or image_h < 650:
        return boxes
    central = [
        box for box in boxes
        if (image_w * 0.22) <= _box_center_x(box) <= (image_w * 0.78)
        and box.y >= int(image_h * 0.14)
        and box.y <= int(image_h * 0.92)
        and box.width <= int(image_w * 0.72)
    ]
    if len(central) >= 2:
        return central
    return boxes


def _primary_novel_cluster(boxes: list[OcrBox], image_size: tuple[int, int]) -> list[OcrBox]:
    image_w, image_h = image_size
    candidates = [
        box for box in boxes
        if box.y >= int(image_h * 0.22)
        and box.width >= int(image_w * 0.05)
        and (image_w * 0.22) <= _box_center_x(box) <= (image_w * 0.78)
    ]
    if len(candidates) < 4:
        return boxes

    candidates.sort(key=lambda box: (box.y, box.x))
    clusters: list[list[OcrBox]] = [[candidates[0]]]
    max_gap = max(34, int(image_h * 0.045))
    for box in candidates[1:]:
        last = clusters[-1][-1]
        gap = box.y - _box_bottom(last)
        if gap <= max_gap:
            clusters[-1].append(box)
        else:
            clusters.append([box])

    best = max(clusters, key=lambda group: (len(group), sum(item.width for item in group)))
    if len(best) >= 4:
        top = min(box.y for box in best)
        bottom = max(_box_bottom(box) for box in best)
        expanded: list[OcrBox] = list(best)
        for box in candidates:
            if box in best:
                continue
            if box.height > int(image_h * 0.08):
                continue
            if box.y < top - max(18, int(image_h * 0.02)):
                continue
            if box.y > bottom + max(48, int(image_h * 0.05)):
                continue
            expanded.append(box)
        expanded.sort(key=lambda box: (box.y, box.x))
        return expanded
    return boxes


def _tighten_text_box_to_dark_pixels(
    image: Image.Image,
    box: OcrBox,
    *,
    margin_x: int = 8,
    margin_y: int = 4,
    column_density: float = 0.10,
) -> OcrBox:
    crop = image.crop((box.x, box.y, box.x + box.width, box.y + box.height)).convert("L")
    arr = np.array(crop)
    if arr.size == 0:
        return box

    dark_mask = arr < 215
    row_strength = dark_mask.sum(axis=1)
    col_strength = dark_mask.sum(axis=0)
    min_row = max(2, int(arr.shape[1] * 0.01))
    min_col = max(2, int(arr.shape[0] * column_density))

    active_rows = np.where(row_strength >= min_row)[0]
    active_cols = np.where(col_strength >= min_col)[0]
    if active_rows.size == 0 or active_cols.size == 0:
        return box

    top = max(0, int(active_rows[0]) - margin_y)
    bottom = min(arr.shape[0], int(active_rows[-1]) + 1 + margin_y)
    left = max(0, int(active_cols[0]) - margin_x)
    right = min(arr.shape[1], int(active_cols[-1]) + 1 + margin_x)
    width = max(1, right - left)
    height = max(1, bottom - top)

    tightened = OcrBox(
        x=box.x + left,
        y=box.y + top,
        width=width,
        height=height,
        raw_text=box.raw_text,
        confidence=box.confidence,
        language_hint=box.language_hint,
    )
    return tightened


def _merge_novel_candidate_boxes(
    candidates: list[tuple[OcrBox, str, str, str]],
    image_size: tuple[int, int],
) -> list[tuple[OcrBox, str, str, str]]:
    if len(candidates) < 4:
        return candidates

    image_w, image_h = image_size
    merged: list[tuple[OcrBox, str, str, str]] = []
    index = 0
    while index < len(candidates):
        box, source_text, kind, alignment = candidates[index]
        if index + 1 >= len(candidates):
            merged.append((box, source_text, kind, alignment))
            break

        next_box, next_source, _next_kind, _next_alignment = candidates[index + 1]
        vertical_gap = next_box.y - _box_bottom(box)
        similar_column = (
            abs(box.x - next_box.x) <= max(24, int(image_w * 0.025))
            and abs(box.width - next_box.width) <= max(48, int(image_w * 0.05))
        )
        should_merge = (
            vertical_gap <= max(18, int(image_h * 0.02))
            and similar_column
            and box.height <= int(image_h * 0.08)
            and next_box.height <= int(image_h * 0.08)
        )
        if not should_merge:
            merged.append((box, source_text, kind, alignment))
            index += 1
            continue

        x = min(box.x, next_box.x)
        y = min(box.y, next_box.y)
        right = max(_box_right(box), _box_right(next_box))
        bottom = max(_box_bottom(box), _box_bottom(next_box))
        merged_box = OcrBox(
            x=x,
            y=y,
            width=max(1, right - x),
            height=max(1, bottom - y),
            raw_text=f"{source_text} {next_source}".strip(),
            confidence=max(box.confidence, next_box.confidence),
            language_hint=box.language_hint or next_box.language_hint,
        )
        merged.append((merged_box, f"{source_text} {next_source}".strip(), kind, alignment))
        index += 2

    return merged


def _prepare_image(image: Image.Image, max_width: int) -> tuple[Image.Image, float, float]:
    width, height = image.size
    if width <= max_width:
        return image.copy(), 1.0, 1.0
    scale = max_width / float(width)
    resized = image.resize((max_width, max(1, int(height * scale))), Image.BILINEAR)
    return resized, width / resized.width, height / resized.height


def _image_to_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _normalize_kind(value: Any) -> str:
    known = {"speech_bubble", "narration", "sfx", "novel_text"}
    text = str(value or "").strip().lower()
    return text if text in known else "speech_bubble"


def _normalize_alignment(value: Any, kind: str) -> str:
    text = str(value or "").strip().lower()
    if text in {"left", "center"}:
        return text
    if kind in {"narration", "novel_text"}:
        return "left"
    return "center"


def _clip(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def _clamp_image_region(region: TextRegion, image_size: tuple[int, int]) -> TextRegion | None:
    image_w, image_h = image_size
    x = _clip(region.x, 0, max(image_w - 1, 0))
    y = _clip(region.y, 0, max(image_h - 1, 0))
    width = max(20, min(region.width, image_w - x))
    height = max(20, min(region.height, image_h - y))
    if width <= 0 or height <= 0:
        return None
    return TextRegion(
        source_text=region.source_text,
        translation=region.translation,
        x=x,
        y=y,
        width=width,
        height=height,
        kind=region.kind,
        alignment=region.alignment,
        source_language=region.source_language,
        confidence=region.confidence,
        style=region.style,
    )


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    color = value.lstrip("#")
    if len(color) != 6:
        return (255, 255, 255)
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"#{r:02x}{g:02x}{b:02x}"


def _contrast_color(bg_color: str) -> str:
    r, g, b = _hex_to_rgb(bg_color)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return "#000000" if luminance > 0.55 else "#ffffff"


def _estimate_background(crop: Image.Image) -> str:
    width, height = crop.size
    pixels = crop.load()
    samples: list[tuple[int, int, int]] = []
    step_x = max(1, width // 12)
    step_y = max(1, height // 12)

    for x in range(0, width, step_x):
        samples.append(tuple(pixels[x, 0][:3]))
        samples.append(tuple(pixels[x, height - 1][:3]))
    for y in range(0, height, step_y):
        samples.append(tuple(pixels[0, y][:3]))
        samples.append(tuple(pixels[width - 1, y][:3]))

    if not samples:
        return "#ffffff"
    avg = tuple(int(sum(channel) / len(samples)) for channel in zip(*samples, strict=False))
    return _rgb_to_hex(avg)


def _estimate_foreground(crop: Image.Image, bg_color: str) -> str:
    width, height = crop.size
    pixels = crop.load()
    bg = _hex_to_rgb(bg_color)
    best = bg
    best_distance = -1
    step_x = max(1, width // 18)
    step_y = max(1, height // 18)

    for y in range(0, height, step_y):
        for x in range(0, width, step_x):
            rgb = tuple(pixels[x, y][:3])
            distance = sum((rgb[i] - bg[i]) ** 2 for i in range(3))
            if distance > best_distance:
                best_distance = distance
                best = rgb

    if best_distance < 1600:
        return _contrast_color(bg_color)
    return _rgb_to_hex(best)


def _estimate_style(image: Image.Image, region: TextRegion, config: AppConfig) -> TextStyle:
    crop = image.crop((region.x, region.y, region.x + region.width, region.y + region.height)).convert("RGB")
    bg_color = _estimate_background(crop)
    text_color = _estimate_foreground(crop, bg_color)
    padding = 4 if region.kind in {"novel_text", "narration"} else 6
    if region.kind == "sfx":
        padding = 2
    if region.kind == "novel_text":
        r, g, b = _hex_to_rgb(bg_color)
        luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
        if luminance >= 0.75:
            bg_color = "#ffffff"
            text_color = "#111111"
            padding = 6
            return TextStyle(
                bg_color=bg_color,
                text_color=text_color,
                alignment=region.alignment,
                padding=padding,
                opacity=1.0,
                font_family=config.font_family,
            )
    return TextStyle(
        bg_color=bg_color,
        text_color=text_color,
        alignment=region.alignment,
        padding=padding,
        opacity=config.overlay_alpha,
        font_family=config.font_family,
    )


def _build_region(
    raw: dict[str, Any],
    scale_x: float,
    scale_y: float,
    image_size: tuple[int, int],
) -> TextRegion | None:
    translation = str(raw.get("translation") or raw.get("translated_text") or "").strip()
    if not translation or not _usable_fallback_translation(translation):
        return None

    source_text = str(raw.get("source_text") or raw.get("text") or "").strip()
    if _looks_bad_translation(source_text, translation):
        return None
    kind = _normalize_kind(raw.get("kind"))
    alignment = _normalize_alignment(raw.get("alignment"), kind)
    candidate = TextRegion(
        source_text=source_text,
        translation=translation,
        x=int(round(_coerce_int(raw.get("x"), 0) * scale_x)),
        y=int(round(_coerce_int(raw.get("y"), 0) * scale_y)),
        width=max(20, int(round(_coerce_int(raw.get("width"), 0) * scale_x))),
        height=max(20, int(round(_coerce_int(raw.get("height"), 0) * scale_y))),
        kind=kind,
        alignment=alignment,
        source_language=str(raw.get("source_language") or "unknown"),
        confidence=_coerce_float(raw.get("confidence"), 0.0),
    )
    region = _clamp_image_region(candidate, image_size)
    if region is None:
        return None

    image_w, image_h = image_size
    if image_w >= 1200 and image_h >= 800:
        if region.width >= int(image_w * 0.75) and region.height >= int(image_h * 0.18):
            return None
        if (region.width * region.height) >= int(image_w * image_h * 0.22):
            return None
    return region


def _classify_lmstudio_error(model_name: str, exc: Exception) -> TranslationBackendError:
    """Map a raw HTTP/network error to the appropriate TranslationBackendError subclass."""
    message = str(exc).strip()
    lowered = message.lower()
    backend_status = inspect_lmstudio_backend(model_name)

    if (
        "failed to connect" in lowered
        or "connection refused" in lowered
        or "lm studio" in lowered and "reach" in lowered
    ):
        return LMStudioUnavailableError(backend_status.message)

    if (
        "model_not_found" in lowered
        or "model not found" in lowered
        or "no model loaded" in lowered
        or "model is not loaded" in lowered
        or ("status code: 404" in lowered and "model" in lowered)
    ):
        return LMStudioModelNotLoadedError(backend_status.message)

    return TranslationBackendError(message or "Unknown translation backend error.")


# Backwards-compatible alias.
_classify_ollama_error = _classify_lmstudio_error


def _row_variances(image: Image.Image, target_w: int = 384) -> tuple[list[float], float, int, int]:
    """Down-sample to ``target_w`` wide and return per-row variance.

    Returns ``(variances, scale, thumb_width, thumb_height)``. Variance is
    scale-invariant — a row containing dark-background pixels mixed with
    light-text pixels has variance proportional to the contrast squared,
    independent of how many strokes are present. This holds up far better
    than edge counting on aggressive down-samples (e.g. 1920→256).
    """
    width, height = image.size
    scale = target_w / float(width) if width > target_w else 1.0
    thumb = image.convert("L").resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.BILINEAR,
    )
    tw, th = thumb.size
    pixels = np.asarray(thumb).reshape(-1).tolist()
    variances: list[float] = []
    for r in range(th):
        row = pixels[r * tw : (r + 1) * tw]
        s = 0
        for p in row:
            s += p
        mean = s / float(tw)
        var = 0.0
        for p in row:
            diff = p - mean
            var += diff * diff
        variances.append(var / float(tw))
    return variances, scale, tw, th


def _classify_content_type(image: Image.Image) -> str:
    """Return 'novel' (text-heavy prose) or 'manga' (image-heavy).

    Cheap heuristic on a downsampled luminance thumb - no model call,
    no extra dependency. Two signals:

    * Background dominance. Novel pages have a big uniform page
      background (light or dark). Peak histogram bin >= 45% of pixels.
    * Text-row density. Rows whose variance clears a low bar count as
      text rows. Novels have regular horizontal bands; manga panels
      have irregular blobs - variance is either high everywhere
      (gradients) or near-zero (flat areas).

    Both signals fire -> "novel". Otherwise -> "manga". Tiny captures
    (<200 px either side) default to manga - the OCR pipeline handles
    single bubbles fine and the heuristic isn't reliable at that scale.
    """
    width, height = image.size
    if width < 200 or height < 200:
        return "manga"

    variances, _scale, tw, th = _row_variances(image, target_w=384)
    pixels_total = tw * th

    # Background dominance: rebuild histogram from the same downsample.
    thumb = image.convert("L").resize((tw, th), Image.BILINEAR)
    histogram = [0] * 256
    for pixel in np.asarray(thumb).reshape(-1).tolist():
        histogram[pixel] += 1
    bg_dominance = max(histogram) / float(pixels_total)

    # Text-row density: rows with variance >= 350 (std-dev ~19 on 0-255)
    # are mixed enough to contain real text. Pure-background rows sit near
    # zero; anti-aliased ornament / borders sit below ~250 on most themes;
    # high-contrast CJK text on uniform bg lands well above 400.
    text_rows = sum(1 for v in variances if v >= 350.0)
    text_density = text_rows / float(th)

    if bg_dominance < 0.45 or text_density < 0.12:
        return "manga"

    # Structural check: novels show MANY separable text bands (≥6) with
    # short, regular gaps between them. Manga pages have at most a handful
    # of bubbles arranged sparsely. We reuse the band detector here so the
    # classifier and the downstream overlay generator agree.
    bands = _detect_horizontal_text_bands(image)
    if len(bands) >= 6:
        return "novel"
    return "manga"


def _detect_horizontal_text_bands(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Find horizontal text bands with tight per-band x-bounds.

    Returns a list of ``(x, y, width, height)`` tuples in the original image's
    pixel coordinates. Each band is clipped horizontally to the actual extent
    of high-contrast pixels within its y-range, so an overlay hugs the text
    instead of spanning the entire capture width.

    Two-pass on a single down-sampled luminance thumb:

    1. Per-row variance identifies which rows contain text (same signal as
       the classifier).
    2. For each contiguous run of text-rows, scan the columns inside that
       y-slice and find the leftmost / rightmost column whose local stripe
       variance crosses the bar — those become the band's x bounds.

    Pure stdlib + Pillow.
    """
    width, height = image.size
    if width < 100 or height < 60:
        return []

    target_w = 512
    scale = target_w / float(width) if width > target_w else 1.0
    thumb = image.convert("L").resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.BILINEAR,
    )
    tw, th = thumb.size
    pixels = np.asarray(thumb).reshape(-1).tolist()

    # Row-variance pass: which thumb rows contain text?
    # Threshold 180 (was 450) — Syosetu and other novel sites render dark-gray
    # body text on a light-gray background, which produces lower per-row
    # variance than pure black-on-white. 180 is still well above background
    # noise on a clean page (typically <40) but catches lightly-rendered prose.
    row_means: list[float] = []
    is_text_row = [False] * th
    for r in range(th):
        row = pixels[r * tw : (r + 1) * tw]
        s = 0
        for p in row:
            s += p
        mean = s / float(tw)
        row_means.append(mean)
        var = 0.0
        for p in row:
            diff = p - mean
            var += diff * diff
        if var / float(tw) >= 180.0:
            is_text_row[r] = True

    # Group rows into bands with a 2-row gap tolerance.
    bands_rows: list[tuple[int, int]] = []
    band_start: int | None = None
    last_text: int | None = None
    for r in range(th):
        if is_text_row[r]:
            if band_start is None:
                band_start = r
            last_text = r
        elif band_start is not None and last_text is not None:
            if r - last_text > 2:
                bands_rows.append((band_start, last_text))
                band_start = None
                last_text = None
    if band_start is not None and last_text is not None:
        bands_rows.append((band_start, last_text))

    # For each band, scan columns inside the y-slice and locate the
    # leftmost/rightmost column whose stripe variance crosses the bar.
    # Variance baseline is the band's overall pixel mean — text columns
    # alternate stroke (bright) with background (dark) so their sample
    # variance dwarfs the noise of a pure-background column.
    scale_inv = 1.0 / scale
    column_edge_threshold = 35
    output: list[tuple[int, int, int, int]] = []
    for start_r, end_r in bands_rows:
        slice_h = end_r - start_r + 1
        if slice_h < 1:
            continue
        # Compute per-column "edge presence" within the band slice.
        col_has_text = [False] * tw
        for c in range(tw):
            prev = pixels[start_r * tw + c]
            edges = 0
            for r in range(start_r + 1, end_r + 1):
                current = pixels[r * tw + c]
                if abs(current - prev) > column_edge_threshold:
                    edges += 1
                prev = current
            # Also check horizontal neighbours: a stroke column has a
            # different mean luminance than its neighbours.
            band_mean = sum(pixels[r * tw + c] for r in range(start_r, end_r + 1)) / float(slice_h)
            col_has_text[c] = edges >= 1 or abs(band_mean - row_means[start_r]) > 30

        # Find first/last text column.
        first_col: int | None = None
        last_col: int | None = None
        for c in range(tw):
            if col_has_text[c]:
                if first_col is None:
                    first_col = c
                last_col = c
        if first_col is None or last_col is None:
            continue

        # Convert to original-image coordinates, with a small padding so the
        # overlay covers anti-aliasing fringes.
        x = max(0, int(first_col * scale_inv) - 4)
        right = min(width, int((last_col + 1) * scale_inv) + 4)
        band_w = max(1, right - x)
        y = max(0, int(start_r * scale_inv) - 2)
        band_h = int(slice_h * scale_inv) + 4
        if band_h < 12 or band_w < 24:
            continue
        if y + band_h > height:
            band_h = height - y
        output.append((x, y, band_w, band_h))
    return output


def _strip_chrome_bands(
    bands: list[tuple[int, int, int, int]],
    image_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Drop bands that are most likely OS / browser chrome, not source text.

    Only fires when the capture looks like a full-screen-ish desktop shot
    (width >= 1200 px AND height >= 600 px). For smaller user-selected
    regions we assume the user already cropped to the content area and the
    filter is skipped entirely.

    The cutoffs are deliberately tight — ``min(int(h * 8%), 95)`` at the top
    and ``min(int(h * 4%), 55)`` at the bottom — so on a 1080p capture only
    the first ~86 px (browser tab + URL bar) and last ~43 px (taskbar) get
    dropped. On 4K captures the absolute cap (95 / 55 px) takes over so we
    don't accidentally crop into content.

    Why this matters for novel mode: the VLM correctly refuses to translate
    English browser chrome, so it returns a *shorter* list than we have bands.
    Pairing by index then maps the model's content translations onto the
    chrome bands at the top of the image — overlays land over tabs instead
    of Japanese prose. Filtering chrome bands before the model call brings
    the band count and the model's expected output count back into alignment.
    """
    width, height = image_size
    if width < 1200 or height < 600:
        return list(bands)
    top_cutoff = min(int(height * 0.08), 95)
    bottom_cutoff = height - min(int(height * 0.04), 55)
    # An edge-to-edge band (x≈0, ends at the screen edge) is almost never
    # body text — real prose has left/right margins. These tend to be
    # browser toolbars / banners that leak past the y-cutoff, and they
    # poison index-pairing because the VLM correctly skips them.
    edge_pad = max(8, int(width * 0.01))
    kept: list[tuple[int, int, int, int]] = []
    for x, y, w, h in bands:
        if y < top_cutoff or (y + h) > bottom_cutoff:
            continue
        if x <= edge_pad and (x + w) >= (width - edge_pad):
            continue
        kept.append((x, y, w, h))
    return kept


def _is_translatable_novel_text(text: str, min_cjk_chars: int = 3) -> bool:
    """Permissive validator for OCR output from novel prose paragraphs.

    The manga-tuned ``_source_text_is_usable`` rejects strings with 3+ spaces
    or non-trivial Latin content, which falsely drops legitimate prose where
    EasyOCR concatenated multiple lines with spaces or where the source text
    legitimately contains Latin numbers / metadata (e.g. dates, episode
    numbers, author handles in romaji). Novel mode needs only:

    * stripped, non-empty
    * at least ``min_cjk_chars`` CJK codepoints — proves there's actual
      East Asian text to translate rather than pure punctuation / UI symbols
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    cjk_count = 0
    for ch in cleaned:
        cp = ord(ch)
        if (
            0x3040 <= cp <= 0x30FF  # Hiragana + Katakana
            or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
            or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
            or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        ):
            cjk_count += 1
            if cjk_count >= min_cjk_chars:
                return True
    return False


def _merge_lines_into_paragraphs(
    bands: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Collapse consecutive line-bands into paragraph blocks.

    ``_detect_horizontal_text_bands`` emits one band per visible row (with
    only ~7 px of intra-band gap tolerance), but the VLM operates on
    paragraph-level granularity — it returns ~N translations for a page
    with N visual paragraphs, not N visual lines. Pairing N line-bands
    against ~N/3 translations via ``zip`` then drops most overlays and
    misroutes the survivors.

    Merge rule: walk sorted bands top→bottom and absorb each band into
    the previous one when:

    * vertical gap ≤ ``max(8 px, int(line_h * 0.8))`` — tuned so
      *within-paragraph* gaps (typically ≤ 0.6× line height) merge but
      *between-paragraph* gaps (typically ≥ 1.2× line height) split.
      This avoids collapsing an entire body section into a single huge
      block that then OCRs as noise and produces a hallucinated LM
      translation.
    * the wider band's x-range covers ≥ 30 % of the narrower band's
      width — separate columns / aside boxes won't get merged.

    Returns the merged blocks as ``(x, y, w, h)`` bounding rects, still
    sorted top→bottom.
    """
    if not bands:
        return []
    sorted_bands = sorted(bands, key=lambda b: b[1])
    merged: list[list[int]] = [list(sorted_bands[0])]
    for x, y, w, h in sorted_bands[1:]:
        prev_x, prev_y, prev_w, prev_h = merged[-1]
        gap = y - (prev_y + prev_h)
        line_h = min(prev_h, h)
        gap_threshold = max(8, int(line_h * 0.8))
        prev_right = prev_x + prev_w
        curr_right = x + w
        overlap = max(0, min(prev_right, curr_right) - max(prev_x, x))
        narrow_w = min(prev_w, w)
        overlap_ratio = overlap / float(narrow_w) if narrow_w > 0 else 0.0
        if gap <= gap_threshold and overlap_ratio >= 0.30:
            new_x = min(prev_x, x)
            new_right = max(prev_right, curr_right)
            merged[-1] = [new_x, prev_y, new_right - new_x, (y + h) - prev_y]
        else:
            merged.append([x, y, w, h])
    return [(m[0], m[1], m[2], m[3]) for m in merged]


@dataclass(slots=True, frozen=True)
class _OcrCandidate:
    """An OCR-detected text region with its extracted source text, pre-translation."""

    box: OcrBox
    source_text: str
    kind: str
    alignment: str


@dataclass(slots=True, frozen=True)
class _OcrContext:
    """Mode flags picked up during OCR detection; consumed by the translate stage."""

    title_list_mode: bool
    novel_mode: bool
    preferred_language: str


class LMStudioVisionTranslator:
    """RuneScan's vision translation pipeline running against LM Studio.

    Accepts a screenshot path, runs OCR + a VLM call through LM Studio's
    OpenAI-compatible endpoint, and returns layout-aware ``TextRegion`` objects.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        # Per-translator counter, reset by callers when they want a fresh window.
        self.lm_calls_saved: int = 0

    def _translate_text_only(
        self,
        source_text: str,
        *,
        language_hint: str = "",
        title_mode: bool = False,
        log: Callable[[str], None] | None = None,
    ) -> str:
        source_text = (source_text or "").strip()
        if not source_text:
            return ""

        content = ""
        thinking = ""
        try:
            if title_mode:
                content, thinking = _cached_lmstudio_title_translation(
                    self.config.translator_model,
                    source_text,
                    self.config.request_timeout_sec,
                    self.config.max_tokens,
                )
            else:
                content, thinking = _cached_lmstudio_text_translation(
                    self.config.translator_model,
                    source_text,
                    self.config.request_timeout_sec,
                    self.config.max_tokens,
                )
        except Exception as exc:
            if log:
                log(f"Ollama text translation fallback failed: {exc}")

        if content:
            content = _sanitize_translation_text(content)
            first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
            if title_mode:
                first_line = _preserve_leading_number(source_text, first_line)
            if first_line and not _looks_bad_translation(source_text, first_line):
                return first_line

        translation = _extract_translation_from_thinking(thinking, source_text=source_text)
        if title_mode:
            translation = _preserve_leading_number(source_text, translation)
        if translation and not _looks_bad_translation(source_text, translation):
            return translation

        fallback = _local_cjk_translation(source_text, language_hint=language_hint, log=log)
        if title_mode:
            fallback = _preserve_leading_number(source_text, fallback)
        if fallback and not _looks_bad_translation(source_text, fallback):
            return fallback

        if log:
            log(f"Text translation fallback failed for source: {source_text}")
        return ""

    def _translate_text_batch(
        self,
        source_lines: list[str],
        *,
        language_hint: str = "",
        log: Callable[[str], None] | None = None,
    ) -> list[str]:
        normalized = [(line or "").strip() for line in source_lines]
        if not normalized:
            return []
        if len(normalized) == 1:
            return [self._translate_text_only(normalized[0], language_hint=language_hint, log=log)]
        # Small 2-3B VLMs hallucinate aggressively when given many lines in
        # one batch — it tries to weave them into a single narrative.
        # Chunk to 2 lines per call so each translation stays anchored to
        # exactly the source it came from. Cost: roughly 2× more LM calls
        # but each call is shorter, so net latency is similar and quality
        # is dramatically better.
        if len(normalized) > 2:
            output: list[str] = []
            for index in range(0, len(normalized), 2):
                output.extend(
                    self._translate_text_batch(
                        normalized[index : index + 2],
                        language_hint=language_hint,
                        log=log,
                    )
                )
            return output

        translations: list[str] = [""] * len(normalized)
        try:
            content, thinking = _cached_lmstudio_batch_translation(
                self.config.translator_model,
                tuple(normalized),
                self.config.request_timeout_sec,
                self.config.max_tokens,
            )
            parsed = [_sanitize_translation_text(item) for item in _extract_string_array(content)]
            if len(parsed) == len(normalized):
                for index, candidate in enumerate(parsed):
                    if candidate and not _looks_bad_translation(normalized[index], candidate):
                        translations[index] = candidate
            elif log:
                log("Batch text translation returned an unexpected number of items; retrying with smaller chunks.")

            if thinking and any(not item for item in translations):
                fallback_lines = [
                    _sanitize_translation_text(segment)
                    for segment in re.split(r"\n{2,}|(?:^|\n)\d+\.\s+", thinking)
                    if segment.strip()
                ]
                if len(fallback_lines) == len(normalized):
                    for index, candidate in enumerate(fallback_lines):
                        if not translations[index] and candidate and not _looks_bad_translation(normalized[index], candidate):
                            translations[index] = candidate
        except Exception as exc:
            if log:
                log(f"Batch text translation failed: {exc}")

        if len(normalized) > 2 and any(not item for item in translations):
            output: list[str] = []
            step = 2
            for index in range(0, len(normalized), step):
                output.extend(
                    self._translate_text_batch(
                        normalized[index : index + step],
                        language_hint=language_hint,
                        log=log,
                    )
                )
            if len(output) == len(normalized) and all(output):
                return output

        for index, source_text in enumerate(normalized):
            if translations[index]:
                continue
            translations[index] = self._translate_text_only(source_text, language_hint=language_hint, log=log)
        return translations

    def _extract_source_text_from_crop(
        self,
        crop: Image.Image,
        *,
        language_hint: str = "",
        prefer_vlm_reread: bool = False,
        log: Callable[[str], None] | None = None,
    ) -> str:
        cache_key = _source_cache_key(crop, language_hint, prefer_vlm_reread)
        cached = _get_cached_source_text(cache_key)
        if cached is not None:
            return cached

        source_text = _normalize_source_text(
            recognize_text(crop, language_hint=language_hint, log=log),
            language_hint=language_hint,
        )
        if _source_text_needs_reread(source_text, language_hint=language_hint) and crop.width <= 420 and crop.height <= 120:
            upscaled = crop.resize((max(1, crop.width * 2), max(1, crop.height * 2)), Image.BILINEAR)
            upscaled_text = _normalize_source_text(
                recognize_text(upscaled, language_hint=language_hint, log=log),
                language_hint=language_hint,
            )
            if _source_text_quality_score(upscaled_text, language_hint=language_hint) > _source_text_quality_score(source_text, language_hint=language_hint):
                source_text = upscaled_text
        needs_reread = prefer_vlm_reread and _source_text_needs_reread(source_text, language_hint=language_hint)
        best_text = source_text
        best_score = _source_text_quality_score(source_text, language_hint=language_hint)

        if source_text and not needs_reread:
            _store_cached_source_text(cache_key, source_text)
            return source_text

        prepared, _scale_x, _scale_y = _prepare_image(crop, self.config.capture_max_width)
        image_b64 = _image_to_b64(prepared)
        try:
            response = lmstudio_chat(
                model=self.config.translator_model,
                messages=[
                    {
                        "role": "user",
                        "content": "Read the original non-English text in this image. Return only the original text.",
                        "images": [image_b64],
                    }
                ],
                options={
                    "temperature": 0.0,
                    "num_predict": min(self.config.max_tokens, 128),
                    "num_ctx": max(1024, self.config.num_ctx),
                    "_request_timeout_sec": self.config.request_timeout_sec,
                },
                think=False,
            )
        except Exception as exc:
            if log:
                log(f"Source reread failed: {exc}")
            _store_cached_source_text(cache_key, best_text)
            return best_text

        content = _normalize_source_text(_response_text(response).strip(), language_hint=language_hint)
        if not _contains_cjk(content):
            content = _normalize_source_text(
                _extract_source_from_thinking(_response_thinking(response)),
                language_hint=language_hint,
            )

        reread_score = _source_text_quality_score(content, language_hint=language_hint)
        if reread_score > best_score:
            best_text = content
        _store_cached_source_text(cache_key, best_text)
        return best_text

    def _ocr_pipeline_regions(
        self,
        image: Image.Image,
        log: Callable[[str], None] | None = None,
    ) -> list[TextRegion]:
        """Thin composition: detect candidates, then translate them.

        Split into two stages so callers can interpose a per-region cache
        lookup between OCR detection and the LM translation batch — see
        :meth:`_ocr_detect_candidates` and :meth:`_ocr_translate_candidates`.
        Most callers should prefer :meth:`_translate_with_region_cache`,
        which is the same composition wrapped with cache interposition.
        """
        candidates, context = self._ocr_detect_candidates(image, log=log)
        if not candidates:
            return []
        return self._ocr_translate_candidates(image, candidates, context, log=log)

    def _translate_with_region_cache(
        self,
        image: Image.Image,
        log: Callable[[str], None] | None = None,
    ) -> list[TextRegion]:
        """detect → per-region cache lookup → translate-only-misses → merge.

        Increments ``self.lm_calls_saved`` once per cache hit so the scan loop
        can surface how many LM calls were skipped each cycle.
        """
        candidates, context = self._ocr_detect_candidates(image, log=log)
        if not candidates:
            return []

        grid = self.config.dedupe_grid
        limit = self.config.region_cache_max

        reused: list[TextRegion] = []
        misses: list[_OcrCandidate] = []
        for candidate in candidates:
            key = _spatial_cache_key(
                candidate.box.width,
                candidate.box.height,
                candidate.source_text,
                grid=grid,
            )
            hit = _get_cached_region_for_key(key)
            if hit is not None and hit.translation:
                relocated = TextRegion(
                    source_text=candidate.source_text,
                    translation=hit.translation,
                    x=candidate.box.x,
                    y=candidate.box.y,
                    width=candidate.box.width,
                    height=candidate.box.height,
                    kind=candidate.kind,
                    alignment=candidate.alignment,
                    source_language=hit.source_language,
                    confidence=max(candidate.box.confidence, hit.confidence, 0.45),
                )
                relocated = relocated.with_style(_estimate_style(image, relocated, self.config))
                reused.append(relocated)
                self.lm_calls_saved += 1
            else:
                misses.append(candidate)

        newly_translated = self._ocr_translate_candidates(image, misses, context, log=log)
        for region in newly_translated:
            key = _spatial_cache_key(
                region.width,
                region.height,
                region.source_text,
                grid=grid,
            )
            _store_cached_region(key, region, limit=limit)

        merged = reused + newly_translated
        merged.sort(key=lambda region: (region.y, region.x))
        return merged

    def _ocr_detect_candidates(
        self,
        image: Image.Image,
        log: Callable[[str], None] | None = None,
    ) -> tuple[list[_OcrCandidate], _OcrContext]:
        """Run OCR + source-text extraction. No LM calls happen in this stage."""
        empty_context = _OcrContext(False, False, "")
        if not has_ocr_support():
            if log:
                log("OCR runtime is unavailable in the Python interpreter launching RuneScan.")
            return [], empty_context

        boxes = detect_text_boxes(image, log=log)
        if not boxes:
            return [], empty_context
        title_list_mode = _looks_like_title_list_page(boxes, image.size)
        if title_list_mode:
            boxes = _select_title_list_boxes(boxes, image.size)
            if log:
                log(f"Title-list mode reduced OCR regions to {len(boxes)} row(s).")
        else:
            boxes = _prefer_reading_column_boxes(boxes, image.size)
        novel_mode = (not title_list_mode) and _looks_like_novel_page(boxes, image.size)
        if novel_mode:
            boxes = _primary_novel_cluster(boxes, image.size)
            if _looks_like_bright_novel_page(image):
                if log:
                    log(f"Novel-page line mode kept {len(boxes)} line(s).")
            else:
                boxes = _group_novel_boxes(boxes, image.size)
                if log:
                    log(f"Novel-page grouping reduced OCR regions to {len(boxes)} block(s).")

        candidate_limit = 24 if title_list_mode else 14 if novel_mode else 8
        candidates: list[_OcrCandidate] = []
        for box in boxes[:candidate_limit]:
            if box.confidence < 0.18:
                continue
            if box.width >= int(image.size[0] * 0.92) and box.height >= int(image.size[1] * 0.45):
                continue
            if novel_mode and box.height > int(image.size[1] * 0.11):
                continue
            if novel_mode and box.width > int(image.size[0] * 0.72) and box.height > int(image.size[1] * 0.08):
                continue
            source_box = box
            if novel_mode:
                box = _tighten_text_box_to_dark_pixels(
                    image,
                    box,
                    margin_x=10,
                    margin_y=4,
                    column_density=0.14,
                )
                if box.height < 32:
                    extra = 32 - box.height
                    box = OcrBox(
                        x=box.x,
                        y=max(0, box.y - (extra // 2)),
                        width=box.width,
                        height=box.height + extra,
                        raw_text=box.raw_text,
                        confidence=box.confidence,
                        language_hint=box.language_hint,
                    )
                source_box = box
            crop = image.crop(
                (source_box.x, source_box.y, source_box.x + source_box.width, source_box.y + source_box.height)
            ).convert("RGB")
            raw_hint_text = (source_box.raw_text or "").strip()
            prefer_vlm_reread = (
                title_list_mode
                and (
                    not raw_hint_text
                    or source_box.confidence < 0.22
                    or bool(re.search(r"[A-Za-z]", raw_hint_text))
                )
            ) or (
                novel_mode
                and (
                    not raw_hint_text
                    or source_box.confidence < 0.35
                    or source_box.width >= int(image.size[0] * 0.30)
                )
            )
            source_text = self._extract_source_text_from_crop(
                crop,
                language_hint=source_box.language_hint,
                prefer_vlm_reread=prefer_vlm_reread,
                log=log,
            ).strip()
            raw_candidate = _normalize_source_text(
                _strip_trailing_date_metadata(source_box.raw_text),
                language_hint=source_box.language_hint,
            )
            if raw_candidate and _source_text_quality_score(raw_candidate, source_box.language_hint) > _source_text_quality_score(source_text, source_box.language_hint):
                source_text = raw_candidate
            if (not source_text or _source_text_needs_reread(source_text, language_hint=source_box.language_hint)) and _source_text_is_usable(raw_candidate, language_hint=source_box.language_hint):
                source_text = raw_candidate
            if title_list_mode:
                source_text = _strip_trailing_date_metadata(source_text)
                if not re.match(r"^[0-9０-９]{1,3}(?:[.\s]|$)", source_text) and re.match(r"^[0-9０-９]{1,3}(?:[.\s]|$)", raw_candidate):
                    source_text = raw_candidate
                if not re.match(r"^[0-9０-９]{1,3}(?:[.\s]|$)", source_text):
                    continue
            if not _source_text_is_usable(source_text, language_hint=source_box.language_hint):
                continue
            if (novel_mode or title_list_mode) and _looks_like_novel_ui_noise(source_text):
                continue

            kind = "novel_text" if (title_list_mode or novel_mode or box.width > int(box.height * 1.45)) else "speech_bubble"
            alignment = "left" if kind == "novel_text" else "center"
            candidates.append(
                _OcrCandidate(box=box, source_text=source_text, kind=kind, alignment=alignment)
            )

        if not candidates and log:
            log("OCR-backed pipeline produced 0 translated region(s).")

        preferred_language = ""
        if novel_mode and len(candidates) > 1:
            detected_languages = [
                _detect_cjk_language(candidate.source_text, preferred=candidate.box.language_hint)
                for candidate in candidates
            ]
            language_votes = [language for language in detected_languages if language in {"ja", "ko", "zh"}]
            if language_votes:
                preferred_language = max(language_votes, key=language_votes.count)
        context = _OcrContext(
            title_list_mode=title_list_mode,
            novel_mode=novel_mode,
            preferred_language=preferred_language,
        )
        return candidates, context

    def _ocr_translate_candidates(
        self,
        image: Image.Image,
        candidates: list[_OcrCandidate],
        context: _OcrContext,
        log: Callable[[str], None] | None = None,
    ) -> list[TextRegion]:
        """Run the LM translation batch for the supplied candidates and assemble TextRegions.

        Callers that have already filled in some translations from a cache
        should remove those entries from ``candidates`` before invoking this
        method — every candidate here triggers LM work.
        """
        if not candidates:
            return []

        if context.title_list_mode:
            translations = [
                self._translate_text_only(
                    candidate.source_text,
                    language_hint=candidate.box.language_hint,
                    title_mode=True,
                    log=log,
                ).strip()
                for candidate in candidates
            ]
        elif context.novel_mode and len(candidates) > 1:
            translations = self._translate_text_batch(
                [candidate.source_text for candidate in candidates],
                language_hint=context.preferred_language,
                log=log,
            )
        else:
            translations = [
                self._translate_text_only(
                    candidate.source_text,
                    language_hint=candidate.box.language_hint,
                    log=log,
                ).strip()
                for candidate in candidates
            ]

        output: list[TextRegion] = []
        for candidate, translation in zip(candidates, translations, strict=False):
            translation = (translation or "").strip()
            if not translation:
                continue
            box = candidate.box
            region = TextRegion(
                source_text=candidate.source_text,
                translation=translation,
                x=box.x,
                y=box.y,
                width=box.width,
                height=box.height,
                kind=candidate.kind,
                alignment=candidate.alignment,
                source_language=_detect_cjk_language(candidate.source_text, preferred=box.language_hint) or "unknown",
                confidence=max(box.confidence, 0.45),
            )
            styled = region.with_style(_estimate_style(image, region, self.config))
            output.append(styled)

        if log:
            log(f"OCR-backed pipeline produced {len(output)} translated region(s).")
        return output

    def _small_capture_vlm_region(
        self,
        image: Image.Image,
        log: Callable[[str], None] | None = None,
    ) -> TextRegion | None:
        prepared, _scale_x, _scale_y = _prepare_image(image, self.config.capture_max_width)
        image_b64 = _image_to_b64(prepared)
        try:
            response = lmstudio_chat(
                model=self.config.translator_model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "This image is a single small text crop from manga, manhwa, manhua, or a novel. "
                            "Translate the visible non-English text into concise natural English. "
                            "Output only the final translation. If there is no readable text, output NO_TEXT."
                        ),
                        "images": [image_b64],
                    }
                ],
                options={
                    "temperature": 0.0,
                    "num_predict": 96,
                    "num_ctx": 1024,
                    "_request_timeout_sec": self.config.request_timeout_sec,
                },
                think=False,
            )
        except Exception as exc:
            if log:
                log(f"Small-capture VLM fallback failed: {exc}")
            return None

        translation = _response_text(response).strip()
        if not translation:
            translation = _extract_translation_from_thinking(_response_thinking(response)).strip()
        translation = _sanitize_translation_text(translation)
        if translation.upper() == "NO_TEXT":
            return None
        if not _usable_fallback_translation(translation):
            return None

        kind = "novel_text" if image.size[0] > int(image.size[1] * 1.2) else "speech_bubble"
        alignment = "left" if kind == "novel_text" else "center"
        region = TextRegion(
            source_text="",
            translation=translation,
            x=0,
            y=0,
            width=image.size[0],
            height=image.size[1],
            kind=kind,
            alignment=alignment,
            source_language="unknown",
            confidence=0.25,
        )
        return region.with_style(_estimate_style(image, region, self.config))

    def _translate_novel_page(
        self,
        image: Image.Image,
        log: Callable[[str], None] | None = None,
    ) -> list[TextRegion]:
        """OCR-first novel pipeline: detect bands → OCR each → batch text-translate.

        Why this is OCR-first instead of one whole-page VLM call:

        The 4 GB VRAM cap forces a ~3B-parameter VLM (qwen2.5-vl-3b), which
        in practice cannot reliably enumerate every visible paragraph on a
        dense web-novel page and produce structured per-block output — it
        consistently under-counts or refuses. EasyOCR's Japanese model and
        MangaOCR are dedicated text-recognition networks that run outside
        the VLM VRAM budget and handle line-by-line recognition far better.

        Pipeline:

        1. Detect horizontal text bands → strip browser chrome → merge
           consecutive line-bands into paragraph blocks (positional anchors,
           no LM call).
        2. For each block, crop the image and run ``recognize_text`` (Manga
           OCR / EasyOCR Japanese) to extract the source string. Blocks
           whose OCR yields no usable text (decorative dividers, icons) are
           dropped — they get no overlay rather than a wrong one.
        3. Pass all extracted source strings to ``_ocr_translate_candidates``,
           which batches them into a single text-only LM Studio call. This
           is fast (~1 s for ~6 paragraphs) and gives a guaranteed 1:1
           mapping between source bands and translations because the LM
           never sees the image and never has to count or re-order anything.

        Latency: ~50-200 ms per OCR per block + one ~1 s batched LM call.
        Quality: bottlenecked by EasyOCR's recognition accuracy on screen
        font (good for body text, weaker on decorative fonts and tiny UI
        labels — same trade-off as the manga pipeline).
        """

        def emit(message: str) -> None:
            if log:
                log(message)

        raw_bands = _detect_horizontal_text_bands(image)
        filtered_bands = _strip_chrome_bands(raw_bands, image.size)
        # When raw detection finds 1-2 bands, the chrome filter can easily
        # consume all of them and leave the user with zero translations even
        # though the page clearly has text. Skip chrome stripping in that
        # sparse case — index-pairing concerns don't apply with so few bands.
        if raw_bands and len(raw_bands) <= 2:
            filtered_bands = list(raw_bands)
        bands = _merge_lines_into_paragraphs(filtered_bands)
        if not bands:
            emit(
                f"Novel mode: no horizontal text bands detected "
                f"(capture {image.size[0]}x{image.size[1]}, "
                f"raw={len(raw_bands)}, after-chrome={len(filtered_bands)})."
            )
            return []

        chrome_dropped = len(raw_bands) - len(filtered_bands)
        merged_lines = len(filtered_bands) - len(bands)
        emit(
            f"Novel mode: {len(bands)} paragraph block(s) "
            f"(from {len(raw_bands)} raw bands → -{chrome_dropped} chrome, "
            f"-{merged_lines} merged into paragraphs); running OCR per block."
        )

        candidates: list[_OcrCandidate] = []
        skipped_no_text = 0
        for band_x, band_y, band_w, band_h in bands:
            crop = image.crop(
                (band_x, band_y, band_x + band_w, band_y + band_h)
            ).convert("RGB")
            # Source-text cache hit avoids re-running OCR on unchanged
            # paragraphs across scan cycles. On a cache miss, the tier
            # selected by AppConfig.ocr_quality picks which recognizer
            # ladder to run — quality (3 variants + MangaOCR fallback),
            # balanced (2 variants, no MangaOCR), or fast (1 variant).
            tier = (self.config.ocr_quality or "quality").strip().lower()
            cache_key = _source_cache_key(crop, f"ja|{tier}", False)
            cached = _get_cached_source_text(cache_key)
            if cached is not None:
                source_text = cached
            else:
                if tier == "fast":
                    recognizer = recognize_text_fast
                elif tier == "balanced":
                    recognizer = recognize_text_balanced
                else:
                    recognizer = recognize_text_quality
                source_text = _normalize_source_text(
                    recognizer(crop, language_hint="ja"),
                    language_hint="ja",
                ).strip()
                _store_cached_source_text(cache_key, source_text)
            # Permissive novel-prose validator. The manga-tuned
            # `_source_text_is_usable` rejects multi-sentence paragraphs with
            # spaces, and `_looks_like_novel_ui_noise` over-matches metadata
            # like "作者..." which is legitimate content. Both produce false
            # negatives here, so we use a CJK-count-based check instead.
            if not _is_translatable_novel_text(source_text, min_cjk_chars=2):
                skipped_no_text += 1
                continue
            box = OcrBox(
                x=band_x,
                y=band_y,
                width=band_w,
                height=band_h,
                raw_text=source_text,
                confidence=0.6,
                language_hint="ja",
            )
            candidates.append(
                _OcrCandidate(
                    box=box,
                    source_text=source_text,
                    kind="novel_text",
                    alignment="left",
                )
            )

        if not candidates:
            emit(
                f"Novel mode: OCR produced no usable text "
                f"(skipped {skipped_no_text} blocks with insufficient CJK)."
            )
            return []

        emit(
            f"Novel mode: OCR'd {len(candidates)} block(s) "
            f"(dropped {skipped_no_text} with no usable text); batch-translating."
        )

        context = _OcrContext(
            title_list_mode=False,
            novel_mode=True,
            preferred_language="ja",
        )
        regions = self._ocr_translate_candidates(image, candidates, context, log=log)
        emit(
            f"Novel mode: rendered {len(regions)} overlay(s) "
            f"from {len(candidates)} OCR'd block(s)."
        )
        return regions

    def translate_image(
        self,
        image_path: str | Path,
        capture_bounds: CaptureBounds | None = None,
        log: Callable[[str], None] | None = None,
        known_regions: list[TextRegion] | None = None,
    ) -> list[TextRegion]:
        """Translate an on-disk screenshot into a list of overlay regions.

        Parameters
        ----------
        known_regions:
            Regions returned by a recent scan. When supplied, the per-region
            cache is seeded from them so unchanged bubbles in the next frame
            skip OCR-recognize + LM translation entirely. The scan loop passes
            ``self._last_display_regions`` here to get scroll-aware reuse.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        # HARD CONSTRAINT: never blind-load. Pre-flight the VRAM budget
        # before the first /api/chat request. Raises VramBudgetExceededError (a
        # TranslationBackendError) so the existing backend-failure path in
        # app_controller.py surfaces a clear message instead of an OOM crash.
        pre_flight_vram_check(
            self.config.translator_model,
            num_ctx=self.config.num_ctx,
        )

        def emit(message: str) -> None:
            if log:
                log(message)

        with Image.open(path) as image_handle:
            image = image_handle.convert("RGB")

        cache_key = _image_cache_key(image, self.config)
        cached = _get_cached_regions(cache_key)
        if cached is not None:
            return _apply_capture_offset(cached, capture_bounds)

        # Fresh counter for this call; the scan loop reads it after each cycle.
        self.lm_calls_saved = 0
        if known_regions:
            _seed_region_cell_cache(
                known_regions,
                grid=self.config.dedupe_grid,
                limit=self.config.region_cache_max,
            )

        # Content-type router. "auto" classifies on the fly; "novel"/"manga"
        # force a single pipeline regardless of capture appearance.
        mode = (self.config.content_type_mode or "auto").strip().lower()
        if mode == "auto":
            detected = _classify_content_type(image)
            emit(f"Content-type router: classified as '{detected}'.")
        else:
            detected = mode
            emit(f"Content-type router: forced to '{detected}' by user setting.")

        if detected == "novel":
            novel_regions = self._translate_novel_page(image, log=log)
            if novel_regions:
                _store_cached_regions(cache_key, novel_regions)
                return _apply_capture_offset(novel_regions, capture_bounds)
            # When the user has *explicitly* forced novel mode, don't churn
            # through the OCR pipeline as a safety net — that path is tuned for
            # manga bubbles, produces zero results on prose pages, and creates
            # popup spam from the consecutive-no-output detector. Only fall
            # through when the classifier was on auto (so a misroute is still
            # recoverable).
            if mode == "novel":
                emit("Novel pipeline returned empty; forced-novel mode skips OCR fallback.")
                return []
            emit("Novel pipeline returned empty; falling through to OCR pipeline.")

        ocr_regions = self._translate_with_region_cache(image, log=log)
        if ocr_regions:
            _store_cached_regions(cache_key, ocr_regions)
            return _apply_capture_offset(ocr_regions, capture_bounds)

        # OCR-first contract: when force_ocr_only is on, never fall back to a
        # full-page VLM call. Returning empty is the deliberate, low-latency
        # outcome — flip the flag in Settings if accuracy on stylized SFX
        # matters more than throughput.
        if self.config.force_ocr_only:
            emit("OCR returned no regions; force_ocr_only=True so skipping VLM fallback.")
            return []

        if image.size[0] >= 1400 and image.size[1] >= 900:
            emit("Skipping whole-page VLM regioning on a large capture; OCR produced no safe regions.")
            return []

        if _allow_full_region_overlay(image):
            small_capture_region = self._small_capture_vlm_region(image, log=log)
            if small_capture_region is not None:
                emit("Using small-capture VLM fallback overlay.")
                _store_cached_regions(cache_key, [small_capture_region])
                return _apply_capture_offset([small_capture_region], capture_bounds)

        prepared, scale_x, scale_y = _prepare_image(image, self.config.capture_max_width)
        image_b64 = _image_to_b64(prepared)

        emit(f"Translating with {self.config.translator_model}")
        started = time.monotonic()
        try:
            response = lmstudio_chat(
                model=self.config.translator_model,
                messages=[
                    {
                        "role": "user",
                        "content": SYSTEM_PROMPT,
                        "images": [image_b64],
                    }
                ],
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                    "num_ctx": self.config.num_ctx,
                    "_request_timeout_sec": self.config.request_timeout_sec,
                },
                format="json",
                think=False,
            )
        except Exception as exc:
            raise _classify_lmstudio_error(self.config.translator_model, exc) from exc

        raw_text = _response_text(response)
        elapsed = time.monotonic() - started
        emit(f"LM Studio responded in {elapsed:.1f}s")
        try:
            raw_regions = _extract_json(raw_text)
        except Exception as exc:
            raise TranslationBackendError(f"Model returned invalid JSON: {exc}") from exc

        if not raw_regions:
            fallback_text = _sanitize_translation_text(_plain_text_fallback(raw_text))
            if not fallback_text:
                fallback_text = _sanitize_translation_text(_extract_translation_from_thinking(_response_thinking(response)))
            if _usable_fallback_translation(fallback_text) and _allow_full_region_overlay(image):
                raw_regions = [
                    {
                        "source_text": "",
                        "translation": fallback_text,
                        "x": 0,
                        "y": 0,
                        "width": image.size[0],
                        "height": image.size[1],
                        "kind": "novel_text",
                        "alignment": "left",
                        "source_language": "unknown",
                        "confidence": 0.2,
                    }
                ]
                emit("Using plain-text fallback overlay because the model did not return structured regions.")
            else:
                emit("Model returned no usable text regions. Retrying with plain translation mode.")
                try:
                    second_started = time.monotonic()
                    fallback_response = lmstudio_chat(
                        model=self.config.translator_model,
                        messages=[
                            {
                                "role": "user",
                                "content": FALLBACK_TRANSLATION_PROMPT,
                                "images": [image_b64],
                            }
                        ],
                        options={
                            "temperature": 0.0,
                            "num_predict": min(self.config.max_tokens, 384),
                            "num_ctx": self.config.num_ctx,
                            "_request_timeout_sec": self.config.request_timeout_sec,
                        },
                        think=False,
                    )
                    fallback_text = _sanitize_translation_text(_response_text(fallback_response).strip())
                    second_elapsed = time.monotonic() - second_started
                    emit(f"Fallback translation responded in {second_elapsed:.1f}s")
                except Exception as exc:
                    raise _classify_lmstudio_error(self.config.translator_model, exc) from exc

                if _usable_fallback_translation(fallback_text) and _allow_full_region_overlay(image):
                    raw_regions = [
                        {
                            "source_text": "",
                            "translation": fallback_text,
                            "x": 0,
                            "y": 0,
                            "width": image.size[0],
                            "height": image.size[1],
                            "kind": "novel_text",
                            "alignment": "left",
                            "source_language": "unknown",
                            "confidence": 0.15,
                        }
                    ]
                    emit("Using full-region fallback overlay.")
                elif not raw_regions:
                    emit("Skipping full-region fallback because the capture is too large for a safe overlay.")

        output: list[TextRegion] = []
        for raw_region in raw_regions:
            region = _build_region(raw_region, scale_x=scale_x, scale_y=scale_y, image_size=image.size)
            if region is None:
                continue
            styled = region.with_style(_estimate_style(image, region, self.config))
            output.append(styled)
        if output:
            _store_cached_regions(cache_key, output)
        return _apply_capture_offset(output, capture_bounds)


def translate_image(
    image_path: str | Path,
    capture_bounds: CaptureBounds | None = None,
    config: AppConfig | None = None,
    log: Callable[[str], None] | None = None,
    known_regions: list[TextRegion] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[TextRegion]:
    """Translate ``image_path`` into screen-space TextRegions.

    When ``stats_out`` is provided, it is populated with diagnostic counters
    after the call. Currently records ``lm_calls_saved`` (the number of OCR
    candidates that hit the per-region cache and skipped an LM call this run).
    """
    translator = LMStudioVisionTranslator(config=config)
    regions = translator.translate_image(
        image_path=image_path,
        capture_bounds=capture_bounds,
        log=log,
        known_regions=known_regions,
    )
    if stats_out is not None:
        stats_out["lm_calls_saved"] = translator.lm_calls_saved
    return regions


def translate_and_overlay(image_path: str, region_x: int = 0, region_y: int = 0) -> None:
    from PIL import Image as PILImage

    from overlay_ui import TranslationOverlayManager

    config = load_config()
    with PILImage.open(image_path) as image:
        width, height = image.size

    capture_bounds = None
    if region_x or region_y:
        capture_bounds = CaptureBounds(region_x, region_y, width, height)

    regions = translate_image(image_path, capture_bounds=capture_bounds, config=config)
    if not regions:
        print("[Core] No regions detected.")
        return

    manager = TranslationOverlayManager()
    manager.update_regions(regions, grid=config.dedupe_grid)
    manager.run()
