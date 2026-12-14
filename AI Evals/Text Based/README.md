# Text eval

Compares the translation models on Japanese prose the way RuneScan's novel mode uses them: clean text in, English
out. OCR is left out on purpose, so a low score is the model's fault and not OCR noise.

## Dataset (31 cases)

- 28 web-novel passages (`ln_p*`) from two novels on Syosetu, a contemporary romance and an isekai story. This is what
  RuneScan is mostly used for.
- 3 public-domain passages from Aozora Bunko (`aozora_*`): 羅生門, 走れメロス and 山月記. Dense literary Japanese,
  picked to be harder so the models have room to differ.

Every case has a hand-written gold English translation in `gold_references.py`. The web-novel passages and their
translations are copyrighted and stay local. The repo has the 3 Aozora cases in `dataset/public_sample.jsonl`, and
`run_eval.py` uses that file when the full dataset isn't there.

| File | What it is |
|---|---|
| `source/passages.txt` | The web-novel passages, numbered `N)` (local only) |
| `source/aozora_passages.jsonl` | The 3 public-domain passages |
| `gold_references.py` | Gold translations, the `GOLD` dict (local only) |
| `build_text_dataset.py` | Builds `dataset/cases.jsonl` from the sources |
| `dataset/public_sample.jsonl` | The 3 Aozora cases with their gold translations |
| `run_eval.py` | Runs the models, scores them and writes `results/*.csv` |

`evaluators.py` and `config.py` in the parent folder are shared with the image eval.

## Running

You need LM Studio with the `lms` CLI working (`lms ls`). The runner loads and unloads models itself.

```
py build_text_dataset.py        # only after changing the sources or gold
py run_eval.py
```

To try a change on two cases first:

```
set RUNESCAN_EVAL_LIMIT=2
py run_eval.py
```

Other options:

- `RUNESCAN_EVAL_ONLY=<substring>` runs only the matching model, e.g. `RUNESCAN_EVAL_ONLY=qwen3-vl-2b`.
- `RUNESCAN_EVAL_GLOSSARY=on` adds a glossary of character names for each series (`GLOSSARIES` in `run_eval.py`) to
  the prompt. On qwen3-vl-2b (22 May 2026) it fixed the name mistakes (周 → Amane, 真昼 → Mahiru), raised reference
  overlap from 0.322 to 0.347 and kept the check pass rate at 97%. It's off by default so the plain comparison stays
  clean.

## Fitting in 4 GB

A candidate and the judge don't fit in 4 GB together, so the runner only ever has one model loaded:

    load candidate A  ->  translate every case
    load candidate B  ->  translate every case
    load the judge    ->  score every translation

It calls `lms load` and `lms unload` between phases, and LM Studio's automatic GPU offload keeps each model within the
budget.

## Reading the results

Each run writes one CSV per model to `results/`. The useful columns:

- `judge_score`: 0 to 1, the mean of the judge's accuracy, fluency, faithfulness and completeness scores
- `code_pass`: the code checks (empty output, Japanese left in, source echoed back, refusal and so on)
- `reference_overlap`: token overlap with the gold translation
- `judge_critique` and `judge_tags`: why a translation got its score

Sorting by `judge_score` from lowest and reading the critiques is the quickest way to find what's going wrong. The
printed summary also splits scores into web-novel and Aozora cases, so a model that only struggles on hard literary
text doesn't get hidden by the easier majority.

## Caveats

- The default judge, `qwen2.5-vl-3b`, is also a candidate, so it grades its own translations in one run. Set
  `RUNESCAN_EVAL_JUDGE=<model-id>` to use a bigger judge.
- The gold translations are hand-written, not taken from published translations. If a score looks off, check the
  entry in `gold_references.py`.
