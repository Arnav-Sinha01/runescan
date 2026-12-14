# Project structure

Quick tour of the directory so you can navigate the code without
guessing. Read this alongside `README.md`.

```
Translation Model Project/
│
├── main.py                     Entry point. Parses CLI, hands to app_controller.
├── app.py                      Tiny wrapper -> main.py. Kept for older shortcuts.
├── app_controller.py           Tkinter UI, HUD, scan loop, threading, DPI. 90 KB.
├── translator_core.py          The heart of it. Config, VRAM pre-flight, content-
│                               type router, OCR ladder invocation, prompt build,
│                               model call, region caches. 155 KB.
├── ocr_backends.py             MangaOCR + EasyOCR wrapper, quality tiers, box
│                               merging.
├── overlay_ui.py               Draws English overlays over the source text on
│                               screen.
├── side_panel.py               Optional docked side panel with translation
│                               history cards.
├── screen_grabber.py           Screen capture + drag-to-select region picker.
├── api.py                      FastAPI service over the same core (text + image endpoints).
├── mangalens_types.py          Dataclasses used across modules
│                               (CaptureBounds, TextRegion, TextStyle).
│                               Named from the pre-rename prototype;
│                               imports depend on the module name so it stays.
│
├── runescan_config.json        Live app config. Written by the Settings UI.
├── mangalens_config.json       Legacy config filename kept as a fallback path.
├── requirements.txt            pip deps.
├── RunRuneScan.bat             Activates vlm_env and launches the app.
│
├── AI Evals/                   Developer eval harness. See its own README.
│   ├── README.md
│   ├── config.py
│   ├── evaluators.py           The three eval layers (assertions, judge, ref-overlap).
│   ├── push_to_langsmith.py    Replays result CSVs into LangSmith.
│   ├── langsmith_check.py      "Is my LangSmith env wired up?" smoke test.
│   ├── Text Based/             31-case Japanese text eval.
│   │   ├── source/             Raw passages (Syosetu light novels + Aozora).
│   │   ├── gold_references.py  Hand-written gold English.
│   │   ├── build_text_dataset.py
│   │   ├── run_eval.py
│   │   └── results/            Per-model CSVs. Timestamped.
│   ├── Image Based/             13 comic-page image eval.
│   │   ├── dataset/cases.jsonl  Image manifest (path + format/lang tags).
│   │   ├── run_eval.py
│   │   └── results/             Per-model CSVs.
│   └── _legacy/                First-pass harness, reference only.
│
├── evaluation_artifacts/       Comic pages for the image eval (kept local:
│                               copyrighted, see README "Data policy").
│
├── tests/                      57 offline pytest tests (no GPU / LM Studio needed).
├── Dockerfile                  Non-root image for api.py.
├── models/                     Local GGUF cache. Not shipped.
└── vlm_env/                    Python venv. Not shipped.
```

## Suggested reading order

If you want to trace a single translation end-to-end:

1. **`main.py`** — see how the app starts.
2. **`app_controller.launch_app`** — Tk root, HUD, and the scan
   thread that fires periodically.
3. **`screen_grabber.py`** — how a region gets captured (drag-select
   or full screen).
4. **`translator_core.translate_capture`** — the orchestrator.
   Follow it through:
   - `pre_flight_vram_check` (~line 879) — the memory-safety gate.
   - `_classify_content_type` (~line 2766) — decides manga /
     manhwa / novel path.
   - Calls into `ocr_backends.recognize_text` — the OCR ladder.
   - Builds the prompt and hits LM Studio's `/v1/chat/completions`.
5. **`overlay_ui.TranslationOverlayManager`** — how the English
   result is drawn back onto the screen.

If you want to understand the eval story:

1. **`AI Evals/README.md`** — overview.
2. **`AI Evals/evaluators.py`** — the three scoring layers.
3. **`AI Evals/Text Based/run_eval.py`** — phased model-loading
   loop (candidate A ➝ candidate B ➝ judge, never two in VRAM at
   once).
4. **`AI Evals/Text Based/results/*.csv`** — actual per-model
   scores from the 2026-05-22 run.
5. **`AI Evals/push_to_langsmith.py`** — how the CSVs get replayed
   into LangSmith.
