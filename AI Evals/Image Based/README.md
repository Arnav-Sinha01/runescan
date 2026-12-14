# Image eval

Compares the models the way RuneScan's comic mode uses them: a captured page goes straight to the vision-language
model, which translates all the text on it into English.

## Dataset (13 pages)

From `../../evaluation_artifacts/` (local only, the pages are copyrighted):

- 4 Korean manhwa pages (`manhwa_01` to `04`)
- 6 Chinese manhua pages (`manhua_01` to `06`)
- 3 Japanese manga pages (`manga_01` to `03`)

`dataset/cases.jsonl` lists each image with its format and language. There's no transcribed source text and no gold
translation. Typing out a gold translation for every page would put the transcriber's reading mistakes into the answer
key, so instead the judge sees the page next to the translation and scores it against what it can read. The objective
check is the code check: whether the model left Japanese, Korean or Chinese text in its output, refused, or returned
nothing.

| File | What it is |
|---|---|
| `dataset/cases.jsonl` | The 13 cases (image path, format and language) |
| `run_eval.py` | Runs both models and the image-aware judge, writes CSVs |
| `results/*.csv` | One CSV per model per run (local only) |

`config.py` and `evaluators.py` come from the parent folder.

## Running

It needs Pillow to resize images, so run it with the RuneScan venv:

```
..\..\vlm_env\Scripts\python.exe run_eval.py
```

Try two images first with `set RUNESCAN_EVAL_LIMIT=2`, and use `RUNESCAN_EVAL_ONLY=<substring>` to run one model.
Models are swapped the same way as in the text eval, one at a time, so it fits in 4 GB.

## Results (22 May 2026)

The two models were about even: judge score 0.558 for Qwen2.5-VL-3B and 0.553 for Qwen3-VL-2B, code checks 61.5% and
69.2%. Both did much worse than on the text eval. The usual mistake was transcribing the original text, or adding an
introduction, instead of translating. The whole-page image path is the weak spot more than the choice of model. By default the
app reads comics through OCR first instead (`force_ocr_only`).
