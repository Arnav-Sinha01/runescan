# RuneScan Text-Based Eval

Compares the two local translation models on **real Japanese prose**, the
way RuneScan's novel pipeline uses them: clean text in, English out.

OCR is deliberately out of scope here. This eval isolates *translation
quality* — so a low score points at the model, not at OCR noise. (An
OCR-on-screenshot eval is a separate job; build it the same way.)

## The dataset — 31 cases

- **28 light-novel passages** (`ln_p*`) — pasted from two Syosetu web
  novels: a contemporary romance and an isekai story. This is RuneScan's
  real use case.
- **3 public-domain "hard tail" passages** (`aozora_*`) — 羅生門 /
  走れメロス / 山月記 from Aozora Bunko. Dense literary Japanese, picked
  deliberately to be harder, so the two models have room to diverge.

Every case has a hand-written gold English translation in
`gold_references.py` — the answer key the models are scored against.

## Files

| File | What it is |
|---|---|
| `source/passages.txt`          | Raw light-novel passages, "N)"-numbered |
| `source/aozora_passages.jsonl` | The 3 public-domain hard passages |
| `gold_references.py`           | Gold English translations (the `GOLD` dict) |
| `build_text_dataset.py`        | Parses the sources → `dataset/cases.jsonl` |
| `dataset/cases.jsonl`          | The built dataset, one case per line |
| `run_eval.py`                  | Runs both models, scores, writes `results/*.csv` |
| `results/*.csv`                | One CSV per model per run, timestamped |

Shared from the parent `AI Evals/` folder: `evaluators.py` (the three
scoring layers) and `config.py` (model list, judge, LM Studio URL).

## How to run

1. LM Studio installed, with the `lms` CLI working (`lms ls`). The runner
   loads and unloads models itself — you don't need to pre-load anything.
2. Rebuild the dataset (only needed after editing the sources or gold):
   ```
   py build_text_dataset.py
   ```
3. Run the eval:
   ```
   py run_eval.py
   ```
   Smoke-test with a couple of cases first if you've changed something:
   ```
   set RUNESCAN_EVAL_LIMIT=2
   py run_eval.py
   ```

## Optional flags (environment variables)

- `RUNESCAN_EVAL_ONLY=<substring>` — run only the matching candidate
  model (e.g. `RUNESCAN_EVAL_ONLY=qwen3-vl-2b`), for focused A/B runs.
- `RUNESCAN_EVAL_GLOSSARY=on` — inject a per-series proper-noun glossary
  (`GLOSSARIES` in `run_eval.py`) into each case's prompt. Measured
  2026-05-22 on qwen3-vl-2b: it fixed the character-name failures
  (周→Amane, 真昼→Mahiru, …), lifted reference-overlap 0.322 → 0.347, and
  held code-pass at 97%. Off by default, so the baseline run stays a
  clean blind model comparison.

## Model-swapping — the 4 GB VRAM rule

A candidate model and the judge model cannot both fit in 4 GB, so the
runner keeps **exactly one model resident at a time**, in phases:

    load candidate A  ->  translate every case
    load candidate B  ->  translate every case
    load the judge    ->  score every prediction

Three model loads total, never two models contending for VRAM. The runner
shells out to `lms load` / `lms unload`; LM Studio's automatic GPU-offload
ratio keeps each load inside the budget.

## Reading the results

Open the two CSVs in `results/` side by side. Key columns:

- `judge_score` — 0..1 overall (mean of accuracy / fluency / faithfulness
  / completeness from the LLM judge)
- `code_pass` — deterministic checks (empty output, untranslated Japanese
  left in, source echoed back, refusal, etc.)
- `reference_overlap` — token overlap vs the gold translation
- `judge_critique` / `judge_tags` — *why* a translation scored how it did.
  Read these. The numbers rank; the critiques explain.

Sort by `judge_score` ascending to surface the worst translations first —
that is where the actionable insight lives.

The printed summary also splits the score into **light-novel** vs
**aozora (hard)** subsets, so you can see whether a model only struggles
on the hard literary tail.

## Caveats

- **Judge self-bias.** The judge defaults to `qwen2.5-vl-3b`, which is
  also a candidate — on its own run it grades its own work. Override with
  `set RUNESCAN_EVAL_JUDGE=<model-id>` if you load a larger judge.
- **Gold is hand-written**, not from official published translations. If
  a score looks wrong, spot-check the entry in `gold_references.py`.
- The light-novel passages are fairly ordinary modern Japanese; the
  Aozora tail is the genuinely hard part. The summary keeps them separate
  so the easy bulk doesn't hide a weakness on hard text.
