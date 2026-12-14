# RuneScan AI Evals

The evaluation harness for the RuneScan translation pipeline —
written in the spirit of Hamel Husain's eval guide:

> *Look at your data. Pick the failures that matter. Write
> evaluators that catch them. Run them often.*

This folder is **dev-side tooling**, not part of the shipped app.
The runtime privacy-first contract still applies to RuneScan itself
— this harness is a developer path you fire manually when you want
to compare models, prompts, or pipeline changes.

---

## Structure

There are two evals — text and image — because RuneScan's two
pipelines behave very differently and one score doesn't cover both:

- **`Text Based/`** — 31 real Japanese passages (28 modern
  light-novel excerpts + 3 hard Aozora Bunko classics), each with a
  hand-written gold English translation. Isolates translation
  quality from OCR noise.
- **`Image Based/`** — 13 manga / manhwa / manhua pages fed
  straight to the VLM. Image-aware judge; the objective anchor is a
  deterministic check for untranslated CJK/Hangul in the output.

Both share this folder's core scoring code:

| File | What it does |
|---|---|
| `config.py`             | Model registry, judge model, LM Studio URL, LangSmith knobs. Edit `CANDIDATE_MODELS` to add a candidate. |
| `evaluators.py`         | The three scoring layers — code assertions, LLM-as-judge, reference overlap. Importable, pure functions. |
| `push_to_langsmith.py`  | Replays every CSV under `Text Based/results/` and `Image Based/results/` into LangSmith. Use this after a fresh run, or to recover traces after LangSmith's 14-day free-tier retention drops them. |
| `langsmith_check.py`    | Tiny "is my LangSmith env set up" smoke test. Run once before you push. |
| `results/`              | Empty by default. Individual eval runs write into `Text Based/results/` and `Image Based/results/`; this folder is reserved for aggregate reports. |
| `_legacy/`              | First-pass harness before the split. Reference only — don't run against the current dataset. |

---

## The three eval layers

Same three layers apply to both text and image, cheap to expensive:

1. **Code assertions** (`code_assertions` in `evaluators.py`) —
   deterministic checks: empty output, source echoed back, output
   still contains CJK/Hangul, refusal phrases, absurd length. Score
   is 1.0 pass, 0.0 fail. No LLM call.

2. **LLM-as-judge** (`llm_judge`) — the judge writes a
   *one-sentence critique first*, then assigns 1–5 on accuracy /
   fluency / faithfulness / completeness, then tags any failure
   modes from a fixed 7-item vocabulary. Aggregated to 0–1 for
   ranking; the raw aspects and critique go into the CSV.

3. **Reference overlap** (`reference_match`) — token-level Jaccard
   between the model's output and the gold English. Only runs when a
   gold exists. Meant as a sanity check on the judge, not a
   replacement for it. BLEU / COMET would be more rigorous but bring
   dependencies I didn't need on ~30 hand-labelled cases.

### Why critique-then-score

Small judge models rationalise any number they've already committed
to. Making them write the critique *first* forces the reasoning to
happen before the scores get anchored. Single biggest quality lever
on the judge layer.

---

## Setup

From the project root:

```powershell
:: 1. Activate the RuneScan venv (has Pillow, OCR, HTTP client, etc.)
vlm_env\Scripts\activate

:: 2. Optional: install LangSmith if you want cloud experiment tracking.
::    All CSVs work fine without it.
pip install langsmith
```

Env vars (PowerShell — use `setx` if you want them to persist across
shells):

```powershell
:: Required for LangSmith push. LangSmith is region-locked: the APAC
:: account needs the APAC endpoint or every call 403s.
$env:LANGSMITH_API_KEY  = "<your key>"
$env:LANGSMITH_ENDPOINT = "https://apac.api.smith.langchain.com"
$env:LANGSMITH_PROJECT  = "runescan-eval"      # default

:: Optional: override the default judge model
$env:RUNESCAN_EVAL_JUDGE = "qwen2.5-vl-3b"

:: Optional: cap cases per model while iterating
$env:RUNESCAN_EVAL_LIMIT = "5"
```

LangSmith free tier is enough. No need for "Plus" unless you want
runs to stick around beyond 14 days or you want org sharing.

---

## Running

Both evals use LM Studio's `lms` CLI to load and unload models
between phases (candidate A ➝ candidate B ➝ judge), so only one
model is ever resident. Keeps things inside the 4 GB VRAM budget.

**Text eval:**

```powershell
cd "AI Evals\Text Based"
py run_eval.py
```

Per-model CSVs land in `Text Based/results/` with a timestamped
name. See that folder's README for the flag options
(`RUNESCAN_EVAL_GLOSSARY`, `RUNESCAN_EVAL_ONLY`, …) and the current
result headlines.

**Image eval:**

```powershell
cd "AI Evals\Image Based"
..\..\vlm_env\Scripts\python.exe run_eval.py
```

(Pillow is imported eagerly for image resizing, so run it under the
venv.)

**Push a completed run into LangSmith:**

```powershell
cd "AI Evals"
..\vlm_env\Scripts\python.exe push_to_langsmith.py
```

`push_to_langsmith.py` walks every CSV under both `results/`
folders and re-creates each translation as a LangSmith run with
`judge_score`, `code_pass`, and `reference_overlap` attached as
feedback scores. Nothing re-runs the models — it's purely a CSV
replay, so this is also how you bring the dashboard back after the
14-day free-tier retention drops your traces.

---

## Caveats (read these before drawing conclusions)

- **Judge self-bias.** The default judge is `qwen2.5-vl-3b`, which
  is also a candidate. On its own run, it grades itself. Load a
  bigger judge via `RUNESCAN_EVAL_JUDGE` if you have the VRAM.
- **OCR is upstream.** The text eval scores translation quality on
  clean text. OCR errors would need a separate eval — build it the
  same way (cases, gold, three layers).
- **Small judges drop JSON.** If the judge returns unparseable
  output, we flag the row as `judge_unparseable` rather than throw
  it out. Track the rate; if it climbs above ~10%, swap judges.
- **Judges drift silently.** Periodically spot-check 5–10 cases by
  hand: read the critique, decide if you agree. If not, adjust the
  sample or change judges.

---

## Adding cases

- **Text eval:** append passages to
  `Text Based/source/passages.txt`, add the matching gold
  translation to `Text Based/gold_references.py`, then rerun
  `Text Based/build_text_dataset.py` to rebuild the JSONL.
- **Image eval:** drop a screenshot into `../evaluation_artifacts/`,
  add an entry to `Image Based/dataset/cases.jsonl` with the
  format/language tags.

Case IDs are stable across rebuilds, so existing labels survive.
