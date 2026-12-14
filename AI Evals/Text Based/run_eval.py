"""Text-based translation eval for RuneScan.

Runs every CandidateModel over the light-novel + Aozora hard-tail dataset
and scores each translation with the three-layer stack from ../evaluators.py:

  1. code assertions   deterministic sanity checks (no model call)
  2. LLM-as-judge      aspect-based critique-then-score
  3. reference overlap token Jaccard vs. the gold translation

Model swapping (4 GB VRAM)
--------------------------
Candidate + judge together don't fit in 4 GB, so we keep exactly ONE model
resident at a time and work in phases:

    load candidate A  ->  translate every case
    load candidate B  ->  translate every case
    load judge model  ->  score every prediction

Three loads instead of one-per-call. Each phase shells out to the `lms`
CLI to unload everything and load what it needs.

Output: one timestamped CSV per candidate under results/, plus a per-model
summary and a head-to-head printout at the end.

Smoke test:  set RUNESCAN_EVAL_LIMIT=2 & py run_eval.py
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../AI Evals/Text Based
AI_EVALS = HERE.parent                          # .../AI Evals
sys.path.insert(0, str(AI_EVALS))               # so `config` / `evaluators` import

from config import (  # noqa: E402
    CANDIDATE_MODELS,
    CASE_LIMIT,
    JUDGE_MODEL,
    LMSTUDIO_BASE_URL,
    LMSTUDIO_TIMEOUT_SEC,
    TRANSLATION_TEMPERATURE,
    CandidateModel,
)
from evaluators import (  # noqa: E402
    JudgeVerdict,
    code_assertions,
    llm_judge,
    reference_match,
)

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

# The full 31-case set includes copyrighted web-novel excerpts and is kept local. When it is absent
# (e.g. a fresh clone) the runner uses the public-domain Aozora Bunko sample that ships with the repo.
DATASET_PATH = HERE / "dataset" / "cases.jsonl"
if not DATASET_PATH.exists():
    DATASET_PATH = HERE / "dataset" / "public_sample.jsonl"
RESULTS_DIR = HERE / "results"

# Some light-novel passages are full paragraphs whose English runs long.
# 768 leaves headroom without blowing the 4096-token context we load with.
TRANSLATION_MAX_TOKENS = 768
LOAD_CONTEXT_LENGTH = 4096

CANDIDATE_PROMPT = (
    "You are a professional Japanese-to-English literary translator. "
    "Translate the Japanese text below into natural, fluent English. "
    "Translate faithfully — do not add, omit, or invent any content. "
    "Keep proper nouns intact and preserve the meaning of every line of "
    "dialogue. Output only the English translation: no notes, no romaji, "
    "no commentary."
)

# --- Glossary experiment ------------------------------------------------
# Per-series proper-noun maps. Enabled with RUNESCAN_EVAL_GLOSSARY=on.
# Single-kanji keys (周, 樹) are on purpose - those are exactly the names
# the models keep misreading. Real app would source these from a
# per-series file (web-populated for the popular series, hand-edited for
# niche ones).
GLOSSARIES: dict[str, dict[str, str]] = {
    "angel": {
        "藤宮周": "Amane Fujimiya",
        "椎名真昼": "Mahiru Shiina",
        "藤宮": "Fujimiya",
        "椎名": "Shiina",
        "真昼": "Mahiru",
        "千歳": "Chitose",
        "優太": "Yuuta",
        "周": "Amane",
        "樹": "Itsuki",
    },
    "isekai": {
        "ペイシェンス・グレンジャー": "Patience Granger",
        "ペイシェンス": "Patience",
        "グレンジャー": "Granger",
        "メアリー": "Mary",
        "ジョージ": "George",
        "ワイヤット": "Wyatt",
        "ナシウス": "Nathius",
        "ヘンリー": "Henry",
        "ユリアンヌ": "Julianne",
        "エバ": "Eva",
        "キース": "Keith",
        "マーガレット": "Margaret",
        "ラルフ・マッケンジー": "Ralph Mackenzie",
        "ヒューゴ・アンガス": "Hugo Angus",
        "ルイーズ・フェンディ": "Louise Fendi",
        "キャサリン・ウッドストック": "Catherine Woodstock",
        "リリーナ・クラリッジ": "Lilina Claridge",
        "ハリエット・リンダーマン": "Harriet Lindemann",
        "メリッサ・バーモント": "Melissa Vermont",
        "アルバート・ラフォーレ": "Albert Laforet",
        "パーシバル・モラン": "Percival Moran",
    },
}

GLOSSARY_ENABLED = os.environ.get(
    "RUNESCAN_EVAL_GLOSSARY", "").strip().lower() in {"1", "on", "true", "yes"}

# RUNESCAN_EVAL_ONLY=<substring> narrows the run to one candidate.
EVAL_ONLY = os.environ.get("RUNESCAN_EVAL_ONLY", "").strip().lower()

CSV_COLUMNS = [
    "case_id", "tags", "source_text", "reference", "prediction",
    "code_pass", "code_failures",
    "judge_score", "judge_accuracy", "judge_fluency",
    "judge_faithfulness", "judge_completeness", "judge_tags", "judge_critique",
    "reference_overlap", "latency_ms",
]


# --------------------------------------------------------------- lms CLI
def _lms(args: list[str], timeout: int = 300) -> tuple[bool, str]:
    """Run an `lms` CLI command. Returns (ok, combined stdout+stderr)."""
    cmd = "lms " + " ".join(args)
    try:
        # UTF-8 pinned - `lms` prints box-drawing chars that Windows'
        # default cp1252 can't decode. errors="replace" so a stray byte
        # doesn't kill the run.
        proc = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"`{cmd}` timed out after {timeout}s"
    return proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or "")).strip()


def _swap_to(model: str) -> None:
    """Unload everything, then load `model`. Exactly one model resident."""
    print("  [lms] unloading all models ...")
    _lms(["unload", "--all"])
    print(f"  [lms] loading {model} ...")
    ok, out = _lms(
        ["load", model, "-y", "-c", str(LOAD_CONTEXT_LENGTH)], timeout=420
    )
    if not ok:
        sys.exit(f"Failed to load '{model}' via lms:\n{out}")
    print(f"  [lms] {model} resident and ready.")


# --------------------------------------------------------------- dataset
def _load_cases(path: Path, limit: int = 0) -> list[dict]:
    if not path.exists():
        sys.exit(f"Dataset not found: {path}\nRun build_text_dataset.py first.")
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("source_text"):
            rows.append(row)
    if limit > 0:
        rows = rows[:limit]
    return rows


# ----------------------------------------------------------- translation
def _glossary_block(case: dict) -> str:
    """Proper-noun snippet for this case - only names actually in it.

    Returns '' when the case has no matching glossary or no names appear,
    so the prompt stays short.
    """
    glossary: dict[str, str] | None = None
    for tag in case.get("tags", []):
        if tag in GLOSSARIES:
            glossary = GLOSSARIES[tag]
            break
    if not glossary:
        return ""
    source = case.get("source_text", "")
    hits = [(ja, en) for ja, en in glossary.items() if ja in source]
    if not hits:
        return ""
    lines = "\n".join(f"  {ja} = {en}" for ja, en in hits)
    return (
        "\n\nPROPER-NOUN GLOSSARY — the following tokens are character "
        "names. Use exactly the English form given for each; never "
        "translate them into a common word:\n" + lines
    )


def _translate(model: str, source_text: str, glossary_block: str = "") -> str:
    """One text-only translation call against LM Studio's OpenAI-compat API."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CANDIDATE_PROMPT + glossary_block},
            {"role": "user", "content": source_text},
        ],
        "temperature": TRANSLATION_TEMPERATURE,
        "max_tokens": TRANSLATION_MAX_TOKENS,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{LMSTUDIO_BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=LMSTUDIO_TIMEOUT_SEC) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    choices = parsed.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content") or "").strip()


# -------------------------------------------------------------- phases
def _translate_phase(candidate: CandidateModel, cases: list[dict]) -> list[dict]:
    """Load the candidate, translate every case, run the no-model evaluators."""
    print(f"\n=== Translate phase — {candidate.name} ({len(cases)} cases) ===")
    _swap_to(candidate.name)
    rows: list[dict] = []
    for i, case in enumerate(cases, start=1):
        source = case["source_text"]
        reference = case.get("reference")
        glossary = _glossary_block(case) if GLOSSARY_ENABLED else ""
        t0 = time.perf_counter()
        try:
            prediction = _translate(candidate.name, source, glossary)
        except Exception as exc:
            print(f"  [{i:>3}] {case['case_id']}: translation FAILED — {exc}")
            prediction = ""
        latency_ms = int((time.perf_counter() - t0) * 1000)

        rows.append({
            "case": case,
            "source_text": source,
            "reference": reference or "",
            "prediction": prediction,
            "latency_ms": latency_ms,
            "code": code_assertions(prediction, source),
            "ref": reference_match(prediction, reference),
            "judge": None,
        })
        preview = prediction.replace("\n", " ")[:54]
        print(f"  [{i:>3}] {case['case_id'][:20]:<20} "
              f"code={rows[-1]['code']['value']:<4} {latency_ms:>6} ms | {preview}")
    return rows


def _judge_phase(label: str, rows: list[dict]) -> None:
    """Score every prediction with the LLM judge (judge model already resident)."""
    print(f"\n=== Judge phase — {label} ({len(rows)} predictions) ===")
    for i, row in enumerate(rows, start=1):
        try:
            judge = llm_judge(
                row["prediction"], row["source_text"], row["reference"] or None
            )
        except Exception as exc:
            print(f"  [{i:>3}] {row['case']['case_id']}: judge FAILED — {exc}")
            judge = {"key": "llm_judge_quality", "score": 0.0,
                     "value": "judge_error", "comment": str(exc), "verdict": None}
        row["judge"] = judge
        print(f"  [{i:>3}] {row['case']['case_id'][:20]:<20} "
              f"judge={judge['score']:.2f}")


# ------------------------------------------------------------- reporting
def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            case = row["case"]
            judge = row["judge"] or {}
            verdict: JudgeVerdict | None = judge.get("verdict")
            ref = row["ref"]
            writer.writerow({
                "case_id":            case["case_id"],
                "tags":               ",".join(case.get("tags", [])),
                "source_text":        row["source_text"],
                "reference":          row["reference"],
                "prediction":         row["prediction"],
                "code_pass":          row["code"]["value"],
                "code_failures":      ",".join(row["code"].get("failures", [])),
                "judge_score":        judge.get("score", ""),
                "judge_accuracy":     verdict.accuracy if verdict else "",
                "judge_fluency":      verdict.fluency if verdict else "",
                "judge_faithfulness": verdict.faithfulness if verdict else "",
                "judge_completeness": verdict.completeness if verdict else "",
                "judge_tags":         ",".join(verdict.tags) if verdict else "",
                "judge_critique":     verdict.critique if verdict
                                      else judge.get("comment", ""),
                "reference_overlap":  ref["score"] if ref else "",
                "latency_ms":         row["latency_ms"],
            })


def _summarise(candidate: CandidateModel, rows: list[dict]) -> dict:
    """Per-model summary. Prints, returns headline metrics."""
    n = len(rows) or 1
    code_pass = sum(1 for r in rows if r["code"]["value"] == "pass")
    judge_scores = [float(r["judge"]["score"]) for r in rows if r["judge"]]
    judge_avg = sum(judge_scores) / len(judge_scores) if judge_scores else 0.0
    ref_scores = [r["ref"]["score"] for r in rows if r["ref"]]
    ref_avg = sum(ref_scores) / len(ref_scores) if ref_scores else None
    latency_avg = sum(r["latency_ms"] for r in rows) / n

    def _subset(pred) -> float | None:
        scores = [float(r["judge"]["score"]) for r in rows
                  if r["judge"] and pred(r["case"]["case_id"])]
        return sum(scores) / len(scores) if scores else None

    ln_avg = _subset(lambda cid: cid.startswith("ln_"))
    az_avg = _subset(lambda cid: cid.startswith("aozora"))

    tags: dict[str, int] = {}
    for r in rows:
        verdict = r["judge"].get("verdict") if r["judge"] else None
        if verdict:
            for tag in verdict.tags:
                tags[tag] = tags.get(tag, 0) + 1
    top = sorted(tags.items(), key=lambda kv: -kv[1])[:5]

    print(f"\n  -- {candidate.name} summary --")
    print(f"  cases:           {len(rows)}")
    print(f"  code pass:       {code_pass}/{len(rows)} ({100 * code_pass / n:.0f}%)")
    print(f"  judge score:     {judge_avg:.3f}   (1.0 = perfect, 0.0 = bad)")
    if ln_avg is not None:
        print(f"    light-novel:   {ln_avg:.3f}")
    if az_avg is not None:
        print(f"    aozora (hard): {az_avg:.3f}")
    if ref_avg is not None:
        print(f"  ref overlap:     {ref_avg:.3f}   (token Jaccard vs gold)")
    print(f"  latency avg:     {latency_avg:.0f} ms / case")
    if top:
        print("  top failures:    " + ", ".join(f"{t}={c}" for t, c in top))

    return {"name": candidate.name, "judge_avg": judge_avg, "ln_avg": ln_avg,
            "az_avg": az_avg, "ref_avg": ref_avg, "code_pass": code_pass,
            "latency_avg": latency_avg}


def _print_head_to_head(summaries: list[dict]) -> None:
    if len(summaries) < 2:
        return
    print("\n" + "=" * 64)
    print("HEAD-TO-HEAD")
    print("=" * 64)
    print(f"  {'metric':<18}" + "".join(f"{s['name']:>20}" for s in summaries))

    def _row(label: str, key: str, fmt) -> None:
        cells = "".join(f"{fmt(s[key]):>20}" for s in summaries)
        print(f"  {label:<18}{cells}")

    def num(v):
        return f"{v:.3f}" if v is not None else "-"
    _row("judge score", "judge_avg", num)
    _row("  light-novel", "ln_avg", num)
    _row("  aozora (hard)", "az_avg", num)
    _row("ref overlap", "ref_avg", num)
    _row("code pass", "code_pass", lambda v: str(v))
    _row("latency ms", "latency_avg", lambda v: f"{v:.0f}")

    best = max(summaries, key=lambda s: s["judge_avg"])
    print(f"\n  Higher judge score: {best['name']}")
    if JUDGE_MODEL in {s["name"] for s in summaries}:
        # heads up: when the judge is also on the candidate list it grades
        # its own work. bias is real; read the critiques don't just the score.
        print(f"  NOTE: the judge ({JUDGE_MODEL}) is also a candidate, so on")
        print( "        that one run it grades its own work. Treat its own")
        print( "        score with mild skepticism — read the CSV critiques.")


# ------------------------------------------------------------- entrypoint
def main() -> None:
    cases = _load_cases(DATASET_PATH, limit=CASE_LIMIT)
    candidates = list(CANDIDATE_MODELS)
    if EVAL_ONLY:
        candidates = [c for c in candidates
                      if EVAL_ONLY in c.name.lower() or EVAL_ONLY in c.label.lower()]
        if not candidates:
            sys.exit(f"RUNESCAN_EVAL_ONLY={EVAL_ONLY!r} matched no candidate model.")

    print(f"Loaded {len(cases)} case(s) from {DATASET_PATH}")
    print(f"Candidates: {', '.join(c.name for c in candidates)}")
    print(f"Judge:      {JUDGE_MODEL}")
    print(f"Glossary:   {'ON' if GLOSSARY_ENABLED else 'off'}")
    print(f"LM Studio:  {LMSTUDIO_BASE_URL}")
    print("Policy:     one model resident at a time (4 GB VRAM safe).")
    if CASE_LIMIT:
        print(f"LIMIT:      {CASE_LIMIT} case(s) — smoke-test mode.")

    # Phase 1 - translate with each candidate.
    per_candidate: dict[str, list[dict]] = {}
    for candidate in candidates:
        per_candidate[candidate.label] = _translate_phase(candidate, cases)

    # Phase 2 - load the judge once, score everything.
    print("\n=== Loading judge model ===")
    _swap_to(JUDGE_MODEL)
    for candidate in candidates:
        _judge_phase(candidate.name, per_candidate[candidate.label])

    # Phase 3 - CSV out + summaries.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_glossary" if GLOSSARY_ENABLED else ""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    for candidate in candidates:
        rows = per_candidate[candidate.label]
        out_path = RESULTS_DIR / f"{timestamp}_{candidate.label}{suffix}.csv"
        _write_csv(out_path, rows)
        summaries.append(_summarise(candidate, rows))
        print(f"  CSV: {out_path}")

    _print_head_to_head(summaries)
    print("\nDone.")


if __name__ == "__main__":
    main()
