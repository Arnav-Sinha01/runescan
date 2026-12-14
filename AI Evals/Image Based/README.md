# RuneScan Image-Based Eval

Compares the two local VLMs the way RuneScan's manga / manhwa / manhua
pipeline uses them: a captured comic image goes straight to the model,
which translates all on-screen text into English.

## The dataset — 13 comic images

From `../../evaluation_artifacts/`:
- 4 Korean **manhwa** pages (`manhwa_01..04`)
- 6 Chinese **manhua** pages (`manhua_01..06`)
- 3 Japanese **manga** pages (`manga_01..03`)

`dataset/cases.jsonl` lists each image with format + language tags. There
is no transcribed source text and no gold translation — see below.

## No reference layer — why

The source is an *image*. Hand-transcribing a gold translation for each
page would bake our own reading errors into the answer key. Instead the
judge is **image-aware**: it sees the comic image alongside the candidate
translation and scores faithfulness against what it can actually read.
The objective anchor is the **code-check** — did the model leave
untranslated Japanese / Korean / Chinese in its output, refuse, or return
nothing.

## Files

| File | What it is |
|---|---|
| `dataset/cases.jsonl` | 13 image cases (path + format/language tags) |
| `run_eval.py`         | Runs both models, image-aware judge, writes CSVs |
| `results/*.csv`       | One CSV per model per run, timestamped |

Shared from `../`: `config.py` (models, judge) and `evaluators.py`
(`JudgeVerdict` + judge-response parsing are reused).

## How to run

Needs Pillow for image resizing — run with the RuneScan venv:

```
..\..\vlm_env\Scripts\python.exe run_eval.py
```

Smoke-test with a couple of images first:

```
set RUNESCAN_EVAL_LIMIT=2
..\..\vlm_env\Scripts\python.exe run_eval.py
```

`RUNESCAN_EVAL_ONLY=<substring>` restricts the run to one candidate.

Model-swapping is the same as the text eval — one model resident at a
time (translate A, translate B, then the judge), 4 GB VRAM safe.

## Reading the results

Open the per-model CSVs in `results/`. Key columns:
- `code_pass` — the objective signal: did the model leave untranslated
  CJK/Hangul in, refuse, or return nothing. Trust this most.
- `judge_score` / `judge_critique` — image-aware judge, 0..1.
- `prediction` — the model's full translation.

## Result (2026-05-22)

The two models came out roughly **tied** (judge 0.56 vs 0.55, code-pass
62% vs 69%) and both notably weaker than on the text eval. The common
failure: the model transcribes the foreign text, or adds a preamble,
instead of translating. The image pipeline — not the model choice — is
the weak spot.
