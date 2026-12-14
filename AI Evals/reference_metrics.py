"""
Corpus-level reference metrics for the text eval: chrF++ and BLEU (sacrebleu), next to the
token-Jaccard overlap and judge scores already stored in each results CSV.

    python reference_metrics.py            # prints the table and writes results/reference_metrics.md

Works offline from the CSVs: no model is loaded. chrF++ is the primary metric because it is
robust to the free word order of literary JP->EN translation; BLEU is reported for comparability.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from statistics import mean

import sacrebleu

HERE = Path(__file__).resolve().parent
RUNS = HERE / "Text Based" / "results"
IMAGE_RUNS = HERE / "Image Based" / "results"
OUT = HERE / "results" / "reference_metrics.md"


def score_run(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows = [r for r in rows if (r.get("reference") or "").strip()]
    hyps = [(r.get("prediction") or "").strip() for r in rows]
    refs = [(r.get("reference") or "").strip() for r in rows]
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)  # chrF++
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    return {
        "run": path.stem,
        "n": len(rows),
        "chrf++": chrf.score,
        "bleu": bleu.score,
        "check_pass": mean(1.0 if str(r["code_pass"]).strip().lower() in ("pass", "1", "1.0", "true") else 0.0 for r in rows),
        "judge": mean(float(r["judge_score"]) for r in rows if r.get("judge_score")),
        "jaccard": mean(float(r["reference_overlap"]) for r in rows if r.get("reference_overlap")),
        "latency_s": mean(float(r["latency_ms"]) for r in rows) / 1000,
    }


def main() -> int:
    runs = sorted(RUNS.glob("*.csv"))
    if not runs:
        print(f"No result CSVs in {RUNS}")
        return 1
    table = [score_run(p) for p in runs]
    lines = [
        "# Text eval: reference metrics",
        "",
        f"Computed by `reference_metrics.py` with sacrebleu {sacrebleu.__version__} from the result CSVs "
        "(31 Japanese passages with hand-written gold English).",
        "",
        "| Run | n | chrF++ | BLEU | Check pass | Judge (0-1) | Jaccard | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in table:
        lines.append(
            f"| `{t['run']}` | {t['n']} | {t['chrf++']:.1f} | {t['bleu']:.1f} | {t['check_pass']:.1%} | "
            f"{t['judge']:.3f} | {t['jaccard']:.3f} | {t['latency_s']:.2f} s |"
        )
    image_runs = sorted(IMAGE_RUNS.glob("*.csv"))
    if image_runs:
        lines += ["", "# Image eval (13 comic pages sent straight to the VLM)", "",
                  "| Run | n | Check pass | Judge (0-1) | Mean latency |", "|---|---:|---:|---:|---:|"]
        for path in image_runs:
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            passed = mean(1.0 if str(r["code_pass"]).strip().lower() == "pass" else 0.0 for r in rows)
            judged = [float(r["judge_score"]) for r in rows if r.get("judge_score")]
            lat = mean(float(r["latency_ms"]) for r in rows) / 1000
            lines.append(f"| `{path.stem}` | {len(rows)} | {passed:.1%} | {mean(judged) if judged else 0:.3f} | {lat:.2f} s |")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
