# Project structure

A map of the repo, and where to start reading.

```
main.py                  Entry point: parses the command line and starts app_controller
app.py                   Small wrapper around main.py, kept for old shortcuts
app_controller.py        Tkinter UI, HUD, scan loop, threading, DPI handling
translator_core.py       Most of the logic: config, VRAM pre-flight, content router, OCR calls,
                         prompts, the LM Studio client, region caches
ocr_backends.py          MangaOCR and EasyOCR wrapper, quality tiers, box merging
overlay_ui.py            Draws the English over the original text on screen
side_panel.py            Optional docked panel with the translation history
screen_grabber.py        Screen capture and the drag-to-select region picker
api.py                   FastAPI service over the same core (text and image endpoints)
mangalens_types.py       Shared dataclasses (CaptureBounds, TextRegion, TextStyle). The name is from
                         the prototype, before the project was renamed
RunRuneScan.bat          Activates vlm_env and starts the app
Dockerfile               Non-root image for api.py
tests/                   57 pytest tests, no GPU or LM Studio needed

AI Evals/
  config.py              Candidate models, judge model, LM Studio URL, LangSmith settings
  evaluators.py          The three scoring layers: code checks, LLM judge, reference overlap
  reference_metrics.py   chrF++ and BLEU from the result CSVs, writes results/reference_metrics.md
  push_to_langsmith.py   Replays result CSVs into LangSmith
  langsmith_check.py     Checks that the LangSmith environment variables work
  Text Based/            31-passage Japanese text eval (only the public-domain sample is in the repo)
  Image Based/           13-page comic eval (the images stay local)
  results/               Aggregate tables
```

Not in the repo: `evaluation_artifacts/` (comic pages), the web-novel passages and their gold translations, the
per-case result CSVs (all copyrighted), `models/` (GGUF files) and `vlm_env/` (the virtualenv).

## Following one translation through the code

1. `main.py`, to see how the app starts.
2. `app_controller.launch_app`: the Tk root, the HUD and the scan thread.
3. `screen_grabber.py`: how a region gets captured.
4. `translator_core.translate_image`, which runs everything else:
   - `pre_flight_vram_check` is the memory check
   - `_classify_content_type` picks the manga, manhwa or novel path
   - `ocr_backends.recognize_text` runs OCR
   - then the prompt is built and sent to LM Studio's `/v1/chat/completions`
5. `overlay_ui.TranslationOverlayManager` draws the result back on screen.

## Reading the eval code

1. `AI Evals/README.md` for the overview.
2. `AI Evals/evaluators.py` for the three scoring layers.
3. `AI Evals/Text Based/run_eval.py` for the model-loading loop (candidate A, then candidate B, then the judge, never
   two models in VRAM at once).
4. `AI Evals/results/reference_metrics.md` for the scores from the 22 May 2026 runs.
