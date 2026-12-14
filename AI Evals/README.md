# RuneScan evals

This is the harness I used to compare models and prompts for RuneScan. It's developer tooling and isn't part of the
app. The app itself never sends anything off the machine; LangSmith tracing here is optional and only used when you
run the evals yourself.

There are two evals, because the two pipelines fail in different ways:

- `Text Based/`: 31 Japanese passages (28 modern web-novel excerpts and 3 harder Aozora Bunko classics), each with a
  hand-written gold English translation. OCR isn't involved, so a bad score points at the model.
- `Image Based/`: 13 manga, manhwa and manhua pages sent straight to the model. There's no gold translation, so the
  judge looks at the image, and the objective check is whether any untranslated Japanese, Chinese or Korean is left in
  the output.

| File | What it does |
|---|---|
| `config.py` | Candidate models, judge model, LM Studio URL, LangSmith settings. Add a candidate to `CANDIDATE_MODELS` |
| `evaluators.py` | The three scoring layers, as plain functions |
| `reference_metrics.py` | chrF++ and BLEU (sacrebleu) for every text run; writes `results/reference_metrics.md` |
| `push_to_langsmith.py` | Replays the result CSVs into LangSmith |
| `langsmith_check.py` | Quick check that the LangSmith environment variables work |
| `results/` | Aggregate tables. Each run writes its CSVs into `Text Based/results/` or `Image Based/results/` |

## Scoring

The same layers are used for text and images, cheapest first:

1. Code checks (`code_assertions`): empty output, the source echoed back, Japanese/Chinese/Korean characters still in
   the output, refusal phrases, and absurd length. Pass or fail, no model call.
2. LLM judge (`llm_judge`): the judge writes a one-sentence critique, then scores accuracy, fluency, faithfulness and
   completeness from 1 to 5, then tags failures from a fixed list of 7. The scores are averaged to 0–1 for ranking, and
   the critique and raw scores go into the CSV.
3. Reference overlap (`reference_match`): token Jaccard against the gold translation, when there is one.
   `reference_metrics.py` adds chrF++ and BLEU on top. These are a check on the judge, which can be too generous.

The critique comes before the scores on purpose. A small judge that has already written a number tends to justify it,
so it's asked to say what's wrong first.

## Setup

From the project root:

```powershell
vlm_env\Scripts\activate
pip install langsmith          # optional, the CSVs work without it
```

Environment variables (PowerShell):

```powershell
$env:LANGSMITH_API_KEY  = "<your key>"
$env:LANGSMITH_ENDPOINT = "https://apac.api.smith.langchain.com"   # LangSmith accounts are per region; an APAC account gets 403s elsewhere
$env:LANGSMITH_PROJECT  = "runescan-eval"                          # default

$env:RUNESCAN_EVAL_JUDGE = "qwen2.5-vl-3b"   # optional, a different judge model
$env:RUNESCAN_EVAL_LIMIT = "5"               # optional, fewer cases while testing changes
```

The LangSmith free tier is enough. Traces are kept for 14 days there.

## Running

Both evals use LM Studio's `lms` CLI to load and unload models between phases (candidate A, candidate B, then the
judge), so only one model is in memory at a time and everything fits in 4 GB of VRAM.

```powershell
cd "AI Evals\Text Based"
py run_eval.py

cd "AI Evals\Image Based"
..\..\vlm_env\Scripts\python.exe run_eval.py     # needs Pillow, so use the venv

cd "AI Evals"
..\vlm_env\Scripts\python.exe push_to_langsmith.py
```

`push_to_langsmith.py` goes through every CSV in both `results/` folders and recreates each translation as a LangSmith
run, with `judge_score`, `code_pass` and `reference_overlap` attached as feedback. It doesn't call any model, so it's
also how to get the dashboard back after the free tier deletes old traces.

## Things to keep in mind

- The default judge, `qwen2.5-vl-3b`, is also one of the candidates, so in its own run it grades itself. Use a bigger
  judge with `RUNESCAN_EVAL_JUDGE` if you have the VRAM.
- The text eval uses clean text. OCR errors would need their own eval, built the same way.
- Small judges sometimes return broken JSON. Those rows are marked `judge_unparseable` instead of being dropped. If
  that goes above about 10%, change the judge.
- Judges drift. Every so often, read 5–10 critiques yourself and check you agree with them.

## Adding cases

- Text: add passages to `Text Based/source/passages.txt` and the gold translations to
  `Text Based/gold_references.py`, then run `Text Based/build_text_dataset.py` to rebuild the JSONL. (Both files are
  local only; see the Data section of the main README.)
- Images: put the screenshot in `../evaluation_artifacts/` and add a line to `Image Based/dataset/cases.jsonl` with
  its format and language.

Case IDs stay the same across rebuilds, so existing results still line up.
