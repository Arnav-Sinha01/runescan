"""Image-based translation eval for RuneScan.

Runs the candidate VLMs the way the manga / manhwa / manhua pipeline
uses them: a captured comic image goes straight to the model, which
translates every readable piece of on-screen text into English.

No reference-overlap layer here (unlike text)
---------------------------------------------
The "source" is an image, not clean text. Hand-transcribing a gold
translation for every comic page would bake my own reading errors into
the answer key. So instead the judge is image-aware - it sees the
comic itself alongside the candidate and scores faithfulness against
what it can actually read. The objective anchor becomes the code-check
layer: did the model leave untranslated CJK/Hangul in its output,
refuse, or return nothing.

Layers
------
  1. code check    deterministic, no model call - empty output,
                   untranslated JP/KR/CN left in, refusal.
  2. image judge   judge VLM sees the comic + the candidate translation,
                   critiques then scores 1-5 on accuracy/fluency/
                   faithfulness/completeness.

Model swapping is identical to the text eval - one model resident at a
time (translate A, translate B, then load the judge). 4 GB VRAM safe.

Needs Pillow for image resizing. Run with the RuneScan venv:
    ..\\..\\vlm_env\\Scripts\\python.exe run_eval.py
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent            # .../AI Evals/Image Based
AI_EVALS = HERE.parent                            # .../AI Evals
PROJECT_ROOT = AI_EVALS.parent                    # project root
sys.path.insert(0, str(AI_EVALS))                 # so config / evaluators import

from config import (  # noqa: E402
    CANDIDATE_MODELS,
    CASE_LIMIT,
    JUDGE_MODEL,
    LMSTUDIO_BASE_URL,
    LMSTUDIO_TIMEOUT_SEC,
    CandidateModel,
)
from evaluators import (  # noqa: E402
    TAG_VOCABULARY,
    JudgeVerdict,
    _parse_judge_response,
    _verdict_to_score,
)

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow not available — run with the RuneScan venv:\n"
             "  ..\\..\\vlm_env\\Scripts\\python.exe run_eval.py")

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

ARTIFACTS_DIR = PROJECT_ROOT / "evaluation_artifacts"
DATASET_PATH = HERE / "dataset" / "cases.jsonl"
RESULTS_DIR = HERE / "results"

MAX_IMAGE_SIDE = 1280          # downscale the longest side before sending
LOAD_CONTEXT_LENGTH = 6144     # images eat vision tokens - keep context roomy
TRANSLATE_MAX_TOKENS = 768
JUDGE_MAX_TOKENS = 480

# RUNESCAN_EVAL_ONLY=<substring> narrows the run to one candidate.
EVAL_ONLY = os.environ.get("RUNESCAN_EVAL_ONLY", "").strip().lower()

TRANSLATE_PROMPT = (
    "You are translating the on-screen text of a comic page (manga, "
    "manhwa, or manhua) into English. The image may contain Japanese, "
    "Korean, or Chinese text in speech bubbles, narration boxes and "
    "captions. Translate EVERY readable piece of text into natural "
    "English, in top-to-bottom reading order, one line per text element. "
    "Do not describe the artwork and do not add commentary — output only "
    "the translated text. Leave no Japanese, Korean or Chinese characters "
    "in your output."
)

CSV_COLUMNS = [
    "case_id", "image", "format", "language",
    "code_pass", "code_failures",
    "judge_score", "judge_accuracy", "judge_fluency",
    "judge_faithfulness", "judge_completeness", "judge_tags", "judge_critique",
    "latency_ms", "prediction",
]

# Hiragana, Katakana, CJK ideographs, Hangul, half-width kana.
_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯ｦ-ﾟ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_REFUSAL = ("i cannot", "i'm unable", "i am unable", "as an ai",
            "cannot translate", "unable to translate")


# --------------------------------------------------------------- lms CLI
def _lms(args: list[str], timeout: int = 300) -> tuple[bool, str]:
    """Run an `lms` CLI command. Returns (ok, combined stdout+stderr)."""
    cmd = "lms " + " ".join(args)
    try:
        # UTF-8 pinned - `lms` prints box-drawing chars that Windows'
        # default cp1252 can't decode.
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
        sys.exit(f"Dataset not found: {path}")
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("image"):
            rows.append(row)
    if limit > 0:
        rows = rows[:limit]
    return rows


# ----------------------------------------------------------------- image
def _encode_image(path: Path) -> str:
    """Load, downscale, and base64-encode an image as a data URL."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = MAX_IMAGE_SIDE / max(w, h)
        if scale < 1.0:
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS
            )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _chat_with_image(
    model: str, system_text: str, user_text: str,
    image_url: str, max_tokens: int,
) -> str:
    """One multimodal chat call (text + image) against LM Studio."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{LMSTUDIO_BASE_URL}/v1/chat/completions",
        data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=LMSTUDIO_TIMEOUT_SEC) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    choices = parsed.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content") or "").strip()


# ------------------------------------------------------------- evaluators
def _code_check(prediction: str) -> dict:
    """Deterministic gate - no model call. 1.0 if everything passes."""
    pred = (prediction or "").strip()
    failures: list[str] = []
    if not pred:
        failures.append("empty")
    if pred and not _LATIN_RE.search(pred):
        failures.append("no_english_letters")
    if pred and _CJK_RE.search(pred):
        failures.append("untranslated_cjk")
    low = pred.lower()
    if pred and len(pred) < 140 and any(r in low for r in _REFUSAL):
        failures.append("refusal")
    passed = not failures
    return {"value": "pass" if passed else "fail", "failures": failures}


def _judge_prompt_image(prediction: str) -> str:
    return (
        "You are an experienced comic-translation reviewer. You are shown "
        "a comic page IMAGE (manga, manhwa or manhua) and a CANDIDATE "
        "English translation of the text in it.\n\n"
        "Write a short critique FIRST, then assign integer scores 1-5. Be "
        "strict: 5 means a professional would ship it unedited.\n\n"
        f"CANDIDATE TRANSLATION:\n{prediction}\n\n"
        "Judge how well the candidate renders the text actually visible in "
        "the image. Return ONLY a JSON object with this exact shape:\n"
        "{\n"
        '  "critique": "one or two sentences",\n'
        '  "accuracy":     <int 1-5>,\n'
        '  "fluency":      <int 1-5>,\n'
        '  "faithfulness": <int 1-5>,\n'
        '  "completeness": <int 1-5>,\n'
        f'  "tags": [<zero or more of: {", ".join(TAG_VOCABULARY)}>]\n'
        "}\n"
        "- accuracy:     meaning of the visible text preserved.\n"
        "- fluency:      reads as natural English.\n"
        "- faithfulness: nothing invented that is not in the image.\n"
        "- completeness: no visible text left untranslated.\n"
    )


def _judge_image(judge_model: str, image_url: str, prediction: str) -> dict:
    """Image-aware judge - the judge VLM sees the comic and scores."""
    raw = _chat_with_image(
        judge_model,
        "You are a strict bilingual comic-translation reviewer.",
        _judge_prompt_image(prediction),
        image_url,
        JUDGE_MAX_TOKENS,
    )
    verdict = _parse_judge_response(raw)
    if verdict is None:
        return {"score": 0.0, "value": "judge_unparseable",
                "comment": (raw[:200] + "...") if raw else "(empty judge response)",
                "verdict": None}
    return {
        "score": _verdict_to_score(verdict),
        "value": (f"acc={verdict.accuracy} flu={verdict.fluency} "
                  f"fai={verdict.faithfulness} com={verdict.completeness}"),
        "comment": verdict.critique,
        "verdict": verdict,
    }


# --------------------------------------------------------------- phases
def _translate_phase(candidate: CandidateModel, cases: list[dict]) -> list[dict]:
    """Load the candidate, translate every comic image, run the code check."""
    print(f"\n=== Translate phase — {candidate.name} ({len(cases)} images) ===")
    _swap_to(candidate.name)
    rows: list[dict] = []
    for i, case in enumerate(cases, start=1):
        image_path = ARTIFACTS_DIR / case["image"]
        prediction, image_url = "", ""
        t0 = time.perf_counter()
        try:
            image_url = _encode_image(image_path)
            prediction = _chat_with_image(
                candidate.name, TRANSLATE_PROMPT,
                "Translate every piece of text in this comic image.",
                image_url, TRANSLATE_MAX_TOKENS,
            )
        except Exception as exc:
            print(f"  [{i:>3}] {case['case_id']}: translation FAILED — {exc}")
        latency_ms = int((time.perf_counter() - t0) * 1000)

        rows.append({
            "case": case,
            "image_url": image_url,
            "prediction": prediction,
            "latency_ms": latency_ms,
            "code": _code_check(prediction),
            "judge": None,
        })
        preview = prediction.replace("\n", " ")[:50]
        print(f"  [{i:>3}] {case['case_id']:<12} code={rows[-1]['code']['value']:<4} "
              f"{latency_ms:>6} ms | {preview}")
    return rows


def _judge_phase(label: str, rows: list[dict]) -> None:
    """Score every prediction with the image-aware judge (judge already resident)."""
    print(f"\n=== Judge phase — {label} ({len(rows)} predictions) ===")
    for i, row in enumerate(rows, start=1):
        try:
            if row["image_url"]:
                judge = _judge_image(JUDGE_MODEL, row["image_url"], row["prediction"])
            else:
                judge = {"score": 0.0, "value": "no_image",
                         "comment": "image failed to load", "verdict": None}
        except Exception as exc:
            print(f"  [{i:>3}] {row['case']['case_id']}: judge FAILED — {exc}")
            judge = {"score": 0.0, "value": "judge_error",
                     "comment": str(exc), "verdict": None}
        row["judge"] = judge
        print(f"  [{i:>3}] {row['case']['case_id']:<12} judge={judge['score']:.2f}")


# ------------------------------------------------------------- reporting
def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            case = row["case"]
            judge = row["judge"] or {}
            verdict: JudgeVerdict | None = judge.get("verdict")
            writer.writerow({
                "case_id":            case["case_id"],
                "image":              case["image"],
                "format":             case.get("format", ""),
                "language":           case.get("language", ""),
                "code_pass":          row["code"]["value"],
                "code_failures":      ",".join(row["code"]["failures"]),
                "judge_score":        judge.get("score", ""),
                "judge_accuracy":     verdict.accuracy if verdict else "",
                "judge_fluency":      verdict.fluency if verdict else "",
                "judge_faithfulness": verdict.faithfulness if verdict else "",
                "judge_completeness": verdict.completeness if verdict else "",
                "judge_tags":         ",".join(verdict.tags) if verdict else "",
                "judge_critique":     verdict.critique if verdict
                                      else judge.get("comment", ""),
                "latency_ms":         row["latency_ms"],
                "prediction":         row["prediction"],
            })


def _summarise(candidate: CandidateModel, rows: list[dict]) -> dict:
    """Per-model summary. Prints, returns headline metrics."""
    n = len(rows) or 1
    code_pass = sum(1 for r in rows if r["code"]["value"] == "pass")
    judge_scores = [float(r["judge"]["score"]) for r in rows if r["judge"]]
    judge_avg = sum(judge_scores) / len(judge_scores) if judge_scores else 0.0
    latency_avg = sum(r["latency_ms"] for r in rows) / n

    def _by_format(fmt: str) -> float | None:
        scores = [float(r["judge"]["score"]) for r in rows
                  if r["judge"] and r["case"].get("format") == fmt]
        return sum(scores) / len(scores) if scores else None

    tags: dict[str, int] = {}
    for r in rows:
        verdict = r["judge"].get("verdict") if r["judge"] else None
        if verdict:
            for tag in verdict.tags:
                tags[tag] = tags.get(tag, 0) + 1
    top = sorted(tags.items(), key=lambda kv: -kv[1])[:5]

    print(f"\n  -- {candidate.name} summary --")
    print(f"  images:          {len(rows)}")
    print(f"  code pass:       {code_pass}/{len(rows)} ({100 * code_pass / n:.0f}%)")
    print(f"  judge score:     {judge_avg:.3f}   (1.0 = perfect, 0.0 = bad)")
    for fmt in ("manga", "manhwa", "manhua"):
        val = _by_format(fmt)
        if val is not None:
            print(f"    {fmt:<8}     {val:.3f}")
    print(f"  latency avg:     {latency_avg:.0f} ms / image")
    if top:
        print("  top failures:    " + ", ".join(f"{t}={c}" for t, c in top))

    return {"name": candidate.name, "judge_avg": judge_avg,
            "code_pass": code_pass, "n": len(rows),
            "manga": _by_format("manga"), "manhwa": _by_format("manhwa"),
            "manhua": _by_format("manhua"), "latency_avg": latency_avg}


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
    _row("  manga (JP)", "manga", num)
    _row("  manhwa (KR)", "manhwa", num)
    _row("  manhua (CN)", "manhua", num)
    _row("code pass", "code_pass", lambda v: str(v))
    _row("latency ms", "latency_avg", lambda v: f"{v:.0f}")

    best = max(summaries, key=lambda s: s["judge_avg"])
    print(f"\n  Higher judge score: {best['name']}")
    if JUDGE_MODEL in {s["name"] for s in summaries}:
        # self-judging warning: same model as one of the candidates.
        # code_pass column is objective - trust that first.
        print(f"  NOTE: the judge ({JUDGE_MODEL}) is also a candidate, so on")
        print( "        that run it grades its own work. The judge is also no")
        print( "        stronger than the candidates — read the CSV critiques,")
        print( "        and trust the objective code-pass column most.")


# ------------------------------------------------------------- entrypoint
def main() -> None:
    cases = _load_cases(DATASET_PATH, limit=CASE_LIMIT)
    candidates = list(CANDIDATE_MODELS)
    if EVAL_ONLY:
        candidates = [c for c in candidates
                      if EVAL_ONLY in c.name.lower() or EVAL_ONLY in c.label.lower()]
        if not candidates:
            sys.exit(f"RUNESCAN_EVAL_ONLY={EVAL_ONLY!r} matched no candidate model.")

    print(f"Loaded {len(cases)} image case(s) from {DATASET_PATH}")
    print(f"Candidates: {', '.join(c.name for c in candidates)}")
    print(f"Judge:      {JUDGE_MODEL} (image-aware)")
    print(f"LM Studio:  {LMSTUDIO_BASE_URL}")
    print("Policy:     one model resident at a time (4 GB VRAM safe).")
    if CASE_LIMIT:
        print(f"LIMIT:      {CASE_LIMIT} case(s) — smoke-test mode.")

    # Phase 1 - translate with each candidate.
    per_candidate: dict[str, list[dict]] = {}
    for candidate in candidates:
        per_candidate[candidate.label] = _translate_phase(candidate, cases)

    # Phase 2 - load the judge once, score every prediction.
    print("\n=== Loading judge model ===")
    _swap_to(JUDGE_MODEL)
    for candidate in candidates:
        _judge_phase(candidate.name, per_candidate[candidate.label])

    # Phase 3 - CSVs and summaries out.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    for candidate in candidates:
        rows = per_candidate[candidate.label]
        out_path = RESULTS_DIR / f"{timestamp}_{candidate.label}.csv"
        _write_csv(out_path, rows)
        summaries.append(_summarise(candidate, rows))
        print(f"  CSV: {out_path}")

    _print_head_to_head(summaries)
    print("\nDone.")


if __name__ == "__main__":
    main()
