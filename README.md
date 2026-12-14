# RuneScan

[![CI](https://github.com/Arnav-Sinha01/runescan/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/runescan/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

RuneScan is an offline screen translator for Japanese manga, Korean manhwa, Chinese manhua and web novels. You draw a
box over text on the screen, it runs OCR and a 4-bit vision-language model on your own GPU, and draws the English back
over the same spot in matching colours.

Nothing is sent anywhere, so there are no API keys or per-token costs. The catch is that it has to fit in a laptop GPU
with 4 GB of VRAM, and most of the design follows from that.

I built it as my project for the Persistent Systems AI/ML industry mentorship (Mar–Jul 2026).

## How it works

```mermaid
flowchart LR
    A[Screen region<br/>mss] --> B{Content router<br/>manga / novel}
    B -->|manga, manhwa| C[OCR ladder<br/>MangaOCR → EasyOCR]
    B -->|prose| D[Line + paragraph<br/>grouping]
    C --> E[VRAM pre-flight<br/>4 GB gate]
    D --> E
    E -->|fits| F[LM Studio<br/>Qwen3-VL-2B Q4]
    E -->|too big| X[Refuse with<br/>itemised estimate]
    F --> G[Parse + validate<br/>eval layer 1 checks]
    G --> H[Overlay drawn in place<br/>background colour matched]
    G --> I[api.py JSON response]
```

A router decides whether the capture is comic-style (speech bubbles) or prose and picks the OCR path. MangaOCR reads
small Japanese bubbles, and EasyOCR handles Korean, Chinese and everything else. The text goes to a Qwen-VL model
(GGUF, Q4_K_M) through LM Studio's OpenAI-compatible server. Each translation goes through the same quick checks the
eval uses (layer 1 below) before it's drawn on screen.

Before any model is loaded, a pre-flight check adds up the weights, KV cache, vision tower, runtime overhead and a 5%
margin. If that won't fit in the free VRAM, RuneScan refuses and shows the breakdown, instead of failing with a CUDA
out-of-memory error partway through loading.

The same core is also available as a FastAPI service (`api.py`), so a browser extension or another app can call it.

| Module | What's in it |
|---|---|
| `translator_core.py` | Config, VRAM pre-flight, content router, prompts, LM Studio client, region caches |
| `ocr_backends.py` | MangaOCR and EasyOCR wrapper, quality tiers, merging nearby boxes |
| `app_controller.py` | Tk UI, the always-on-top HUD, scan loop, threading, DPI handling |
| `overlay_ui.py`, `side_panel.py` | The on-screen overlay and the translation history panel |
| `screen_grabber.py` | Screen capture and the drag-to-select region picker |
| `api.py` | `/v1/translate/text`, `/v1/translate/image`, `/v1/vram/{model}`, `/health` |
| `AI Evals/` | The eval harness (see below and its [README](AI%20Evals/README.md)) |
| `tests/` | 57 tests that run without a GPU, LM Studio or OCR models |

## Choosing the model

I compared models on 31 Japanese passages (28 web-novel excerpts and 3 Aozora Bunko classics), each with a
hand-written gold English translation.

| Model (Q4_K_M GGUF) | Check pass | Judge (0–1) | chrF++ | BLEU | Mean latency |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-3B | 71.0% | 0.597 | 37.3 | 13.2 | 2.73 s |
| Qwen3-VL-2B | 93.5% | 0.677 | 38.3 | 14.1 | 1.33 s |
| Qwen2.5-VL-3B + glossary | 93.5% | 0.627 | 39.0 | 14.2 | 2.68 s |
| Qwen3-VL-2B + glossary | 96.8% | 0.722 | 40.8 | 15.2 | 1.52 s |

The smaller Qwen3-VL-2B beat the 3B model on every metric and ran twice as fast, so it's the default. Adding a glossary
of character names to the prompt helped both models, mostly by getting names right. On the image eval (13 comic pages
sent straight to the model) the two were close: 69.2% of checks passed for Qwen3-VL-2B and 61.5% for Qwen2.5-VL-3B.
Every run is listed in [`AI Evals/results/reference_metrics.md`](AI%20Evals/results/reference_metrics.md).

Each translation is scored three ways:

1. Plain code checks, no model involved: empty output, Japanese/Chinese/Korean characters left in the output, the
   source echoed back, refusals, and output that runs far too long.
2. An LLM judge. It writes a one-sentence critique first, then scores accuracy, fluency, faithfulness and completeness
   from 1 to 5, and tags failures from a fixed list. The critique comes first so a small judge reasons before it
   commits to a number, rather than justifying a number afterwards.
3. chrF++ and BLEU (sacrebleu) plus token overlap against the gold translation. A generous judge can't move these.

Only one model is loaded at a time (first candidate, second candidate, then the judge), so a full run fits in 4 GB.

## Running it

You need Windows 10 or 11, Python 3.10+, and [LM Studio](https://lmstudio.ai) with a vision model loaded
(`qwen3-vl-2b`, about 1.9 GB) and its local server running. Plan on about 4 GB of free VRAM.

```powershell
py -m venv vlm_env
vlm_env\Scripts\activate
pip install -r requirements.txt
py main.py                           # desktop app with the live-scan HUD
py main.py --image path\to\page.jpg  # translate one saved image
```

`RunRuneScan.bat` does all of that in one step. Paths specific to your machine can go in an optional
`runescan.local.cmd`.

### As an HTTP service

```powershell
pip install -r requirements-api.txt
uvicorn api:app --host 127.0.0.1 --port 8765    # OpenAPI docs at http://127.0.0.1:8765/docs
```

```bash
curl -s http://127.0.0.1:8765/v1/translate/text -H "content-type: application/json" \
     -d '{"text": "下人は、大きな嚔をして、それから、大儀そうに立上った。"}'
# The response looks like this (the translation depends on the loaded model):
# {"request_id":"…","model":"qwen3-vl-2b","source_lang":"ja","translation":"…",
#  "checks":{"passed":true,"failures":[]},"latency_ms":…}
```

| Status | Meaning |
|---|---|
| 409 | The VRAM pre-flight refused the model (the body has the breakdown) |
| 413 / 415 / 422 | Input too large, wrong file type, or no Japanese/Chinese/Korean text |
| 501 | Image endpoint called without an OCR backend installed |
| 503 | LM Studio's server isn't reachable |

With Docker (text endpoint only; LM Studio and the GPU stay on the host):

```bash
docker build -t runescan-api .
docker run -p 127.0.0.1:8765:8765 -e LMSTUDIO_HOST=http://host.docker.internal:1234 runescan-api
```

### Tests and evals

```bash
pip install -r requirements-dev.txt
pytest                                   # 57 tests, no GPU needed
ruff check .
python "AI Evals/reference_metrics.py"   # chrF++/BLEU tables from the result CSVs
python "AI Evals/Text Based/run_eval.py" # needs LM Studio and its lms CLI
```

CI runs lint and the tests on Python 3.10 and 3.12, then builds the Docker image and checks that it answers `/health`.

## Settings

The Settings window writes `runescan_config.json`:

| Key | Values / default | What it does |
|---|---|---|
| `translator_model` | `qwen3-vl-2b` | Model id loaded in LM Studio |
| `scan_mode` | `live`, `snap`, `panel` | Keep scanning, translate once, or overlay per panel |
| `content_type_mode` | `auto`, `manga`, `novel` | Skip the router when you know the format |
| `ocr_quality` | `quality`, `balanced`, `fast` | Which OCR tier to use |
| `force_ocr_only` | `true` | Always go through OCR and text-only model calls, never send the whole page to the model |
| `num_ctx` | `2048` | Context window; it sets the KV cache size in the VRAM estimate |
| `temperature` | `0.1` | Kept low, since creative rewording is the wrong kind of mistake for a translator |
| `scan_interval_sec`, `capture_max_width`, `dedupe_grid`, `region_cache_max`, `overlay_alpha` | | Speed and overlay tuning |

A bad value in the file doesn't crash the app. It's clamped or reset to the default, and there are tests for that.

## Data

The comic pages, web-novel excerpts, their gold translations and the per-case results that quote them are
copyrighted, so they aren't in this repo. The scores above come from them. What is here is the three public-domain
Aozora Bunko passages (羅生門, 走れメロス, 山月記) with their gold translations, in
`AI Evals/Text Based/dataset/public_sample.jsonl`. On a fresh clone the eval runs on that sample.

## Stack

Python, Qwen3-VL and Qwen2.5-VL (GGUF, 4-bit), LM Studio, EasyOCR, MangaOCR, Pillow, NumPy, Tkinter, FastAPI, pydantic,
pytest, Ruff, sacrebleu, LangSmith, Docker, GitHub Actions
