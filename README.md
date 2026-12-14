# RuneScan

[![CI](https://github.com/Arnav-Sinha01/runescan/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/runescan/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab)
![Runs offline](https://img.shields.io/badge/inference-100%25%20local-success)
![VRAM](https://img.shields.io/badge/GPU%20budget-4%20GB-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A privacy-first, offline screen translator for Japanese manga, Korean manhwa, Chinese manhua and
light novels.** Draw a box over text on your screen. RuneScan runs OCR and a 4-bit quantized
vision-language model locally, then draws the English back over the same spot, matching the page's colours.

No screenshot leaves the machine, there are no API keys and no per-token cost. The hard budget is a
consumer laptop GPU with **4 GB of VRAM**.

> Built as my project for the Persistent Systems AI/ML industry mentorship (Mar–Jul 2026).

## Highlights

- **End-to-end local VLM pipeline**: screen capture → content-type router → OCR ladder (MangaOCR / EasyOCR)
  → Qwen-VL (GGUF, Q4_K_M) via LM Studio's OpenAI-compatible API → validation → in-place overlay.
- **Never crashes on CUDA OOM**: a pre-flight gate estimates VRAM *before* any model load
  (weights + KV cache + vision tower + runtime + 5% margin) and refuses with an itemised explanation.
- **Model choice backed by evals, not vibes**: a three-layer harness (deterministic checks, critique-first
  LLM-as-judge, reference metrics) on 31 passages and 13 comic pages, with LangSmith tracing.
- **Usable as a service**: `api.py` (FastAPI) exposes the same core to browser extensions, readers or
  automation. It has typed errors, request IDs, quality checks on every response and a non-root Docker image.
- **Tested and linted in CI**: 57 pytest tests run with no GPU, LM Studio or OCR models. They cover the VRAM
  gate, router, parsers, config coercion, evaluators and the HTTP contract. CI also builds and smoke-tests the container.

## Results

Text eval: 31 Japanese passages (28 web-novel excerpts + 3 Aozora Bunko classics), each with a hand-written gold translation.

| Model (Q4_K_M GGUF) | Check pass | Judge (0–1) | chrF++ | BLEU | Mean latency |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-3B | 71.0% | 0.597 | 37.3 | 13.2 | 2.73 s |
| **Qwen3-VL-2B** | **93.5%** | **0.677** | **38.3** | **14.1** | **1.33 s** |
| Qwen2.5-VL-3B + glossary | 93.5% | 0.627 | 39.0 | 14.2 | 2.68 s |
| **Qwen3-VL-2B + glossary** | **96.8%** | **0.722** | **40.8** | **15.2** | 1.52 s |

The smaller Qwen3-VL-2B beat the 3B model on every metric at **2× the speed**, so it is the default.
A character-name glossary in the prompt lifted it further, to 96.8% check pass and chrF++ 40.8.
On the image eval (13 pages sent straight to the VLM), Qwen3-VL-2B passed 69.2% of checks vs 61.5%.
Full tables: [`AI Evals/results/reference_metrics.md`](AI%20Evals/results/reference_metrics.md).

How the numbers are produced:

1. **Code assertions** (no model): empty output, leftover CJK/Hangul, source echoed back, refusals, runaway length.
2. **LLM-as-judge**: the judge writes a one-sentence critique *first*, then scores accuracy, fluency,
   faithfulness and completeness from 1 to 5, and tags failures from a fixed vocabulary.
3. **Reference metrics**: chrF++ and BLEU (sacrebleu) plus token Jaccard against the gold translation. These can't be
   inflated by a generous judge. Candidate and judge models load one at a time, so the run fits in 4 GB.

## Architecture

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

| Module | Role |
|---|---|
| `translator_core.py` | Config, VRAM pre-flight, content router, prompt building, LM Studio client, region caches |
| `ocr_backends.py` | MangaOCR + EasyOCR wrapper, quality tiers, box merging |
| `app_controller.py` | Tk UI, always-on-top HUD, scan loop, threading, DPI handling |
| `overlay_ui.py`, `side_panel.py` | On-screen overlay and translation history panel |
| `screen_grabber.py` | Screen capture and drag-to-select region picker |
| `api.py` | FastAPI service: `/v1/translate/text`, `/v1/translate/image`, `/v1/vram/{model}`, `/health` |
| `AI Evals/` | Eval harness: datasets, evaluators, runners, LangSmith replay, reference metrics |
| `tests/` | 57 offline tests |

## Run it

**Requirements:** Windows 10/11, Python 3.10+, [LM Studio](https://lmstudio.ai) with a vision model loaded
(`qwen3-vl-2b`, about 1.9 GB) and its local server started. You need about 4 GB of free VRAM.

```powershell
py -m venv vlm_env
vlm_env\Scripts\activate
pip install -r requirements.txt
py main.py                           # desktop app + live-scan HUD
py main.py --image path\to\page.jpg  # one-shot on a saved image
```

`RunRuneScan.bat` does all of this in one step. Machine-specific paths go in an optional `runescan.local.cmd`.

### As an HTTP service

```powershell
pip install -r requirements-api.txt
uvicorn api:app --host 127.0.0.1 --port 8765    # OpenAPI docs: http://127.0.0.1:8765/docs
```

```bash
curl -s http://127.0.0.1:8765/v1/translate/text -H "content-type: application/json" \
     -d '{"text": "下人は、大きな嚔をして、それから、大儀そうに立上った。"}'
# Response shape (the translation text depends on the loaded model):
# {"request_id":"…","model":"qwen3-vl-2b","source_lang":"ja","translation":"…",
#  "checks":{"passed":true,"failures":[]},"latency_ms":…}
```

| Status | Meaning |
|---|---|
| 409 | The VRAM pre-flight refused the model (body has the itemised estimate) |
| 413 / 415 / 422 | Input too large / wrong file type / no CJK text |
| 501 | Screenshot endpoint called without an OCR backend installed |
| 503 | LM Studio's server is not reachable |

Docker (text endpoint; LM Studio and the GPU stay on the host):

```bash
docker build -t runescan-api .
docker run -p 127.0.0.1:8765:8765 -e LMSTUDIO_HOST=http://host.docker.internal:1234 runescan-api
```

### Tests and evals

```bash
pip install -r requirements-dev.txt
pytest                                   # 57 tests, no GPU needed
ruff check .
python "AI Evals/reference_metrics.py"   # chrF++/BLEU tables from result CSVs
python "AI Evals/Text Based/run_eval.py" # needs LM Studio + the lms CLI; loads models one at a time
```

## Configuration (`runescan_config.json`, written by the Settings UI)

| Key | Values / default | What it does |
|---|---|---|
| `translator_model` | `qwen3-vl-2b` | Model id loaded in LM Studio |
| `scan_mode` | `live` · `snap` · `panel` | Continuous scanning, one-shot, or per-panel overlays |
| `content_type_mode` | `auto` · `manga` · `novel` | Override the router when you know the format |
| `ocr_quality` | `quality` · `balanced` · `fast` | OCR ladder tier |
| `force_ocr_only` | `true` | Keep the hot path on OCR + text-only LM batches; skip whole-page VLM fallback |
| `num_ctx` | `2048` | Context window, which sizes the KV cache in the VRAM estimate |
| `temperature` | `0.1` | Kept low, because creative rewrites are the wrong failure mode for translation |
| `scan_interval_sec`, `capture_max_width`, `dedupe_grid`, `region_cache_max`, `overlay_alpha` | | Latency and overlay tuning |

Bad values in the file never crash the app. They are coerced or clamped back to safe defaults, and that is tested.

## Data policy

Comic pages, web-novel excerpts and the per-case result files that quote them are copyrighted, so they are
**not** in this repository. The aggregate scores above come from them. The repo ships the three **public-domain**
Aozora Bunko cases (羅生門, 走れメロス, 山月記) with their gold translations in
`AI Evals/Text Based/dataset/public_sample.jsonl`. The runner falls back to that sample on a fresh clone.

## Tech stack

Python · Qwen3-VL / Qwen2.5-VL (GGUF, 4-bit) · LM Studio (OpenAI-compatible API) · EasyOCR · MangaOCR · Pillow ·
NumPy · Tkinter · FastAPI · pydantic · pytest · Ruff · sacrebleu · LangSmith · Docker · GitHub Actions
