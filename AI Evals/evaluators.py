"""Evaluators for RuneScan translations.

Three layers, cheap-to-expensive:

  1. code_assertions - deterministic checks. Catches the obvious stuff
     (empty output, source echoed back, still contains kana, refusals)
     without touching an LLM.

  2. llm_judge - aspect-based critique-then-score using a local judge
     model. Returns four 1-5 scores (accuracy, fluency, faithfulness,
     completeness), a one-sentence critique, and failure-mode tags.
     The critique is what you actually read; the aggregate is what
     you rank experiments on.

  3. reference_match - Jaccard token overlap vs. a hand-written gold.
     Cheap sanity check on the judge. Skipped when no gold exists.

Every evaluator returns a plain ``dict`` with ``"key"`` and ``"score"``
(0.0-1.0). Optional ``"comment"`` / ``"value"`` fields get picked up
by LangSmith when they're around.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from config import (
    JUDGE_MODEL,
    LMSTUDIO_BASE_URL,
    LMSTUDIO_TIMEOUT_SEC,
)

# ---------------------------------------------------------------------
# Layer 1 - code assertions
# ---------------------------------------------------------------------

_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def code_assertions(prediction: str, source: str) -> dict[str, Any]:
    """Deterministic gate. 1.0 = passes everything; 0.0 otherwise.

    Individual failure flags land in ``failures`` so you can explain a
    bad case from the CSV without re-running the judge.
    """
    pred = (prediction or "").strip()
    src = (source or "").strip()
    failures: list[str] = []

    if not pred:
        failures.append("empty")
    if pred and not _LATIN_RE.search(pred):
        failures.append("no_english_letters")
    if pred and _CJK_RE.search(pred):
        failures.append("contains_cjk")
    if pred and src and pred == src:
        failures.append("source_echo")
    if pred and len(pred) > max(80, len(src) * 6):
        # anything > 6x source is almost always a hallucination or the
        # model rambling. threshold is conservative - short Japanese
        # can legitimately expand 4-5x in English.
        failures.append("excessive_length")
    if pred.lower() in {"none", "null", "n/a", "unknown", "no translation"}:
        failures.append("refusal")

    passed = not failures
    return {
        "key": "code_assertions",
        "score": 1.0 if passed else 0.0,
        "value": "pass" if passed else "fail",
        "comment": "" if passed else "failures: " + ", ".join(failures),
        "failures": failures,
    }


# ---------------------------------------------------------------------
# Layer 2 - LLM-as-judge (aspect-based, critique-then-score)
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class JudgeVerdict:
    accuracy: int          # 1-5
    fluency: int           # 1-5
    faithfulness: int      # 1-5
    completeness: int      # 1-5
    critique: str
    tags: tuple[str, ...]  # failure-mode labels, can be empty


# Kept small on purpose. Long tag vocabularies are hard to use consistently
# and make the analysis space explode. Name failures the way you would
# describe them to a teammate.
TAG_VOCABULARY: tuple[str, ...] = (
    "hallucination",        # added content not in source
    "omission",             # dropped content from source
    "transliteration",      # output still carries source-language characters
    "nonsense",             # gibberish English
    "register_mismatch",    # wrong politeness / tone
    "name_botched",         # proper noun mangled
    "ocr_artifact",         # output is copying OCR noise, not meaning
)


def _judge_prompt(source: str, prediction: str, reference: str | None) -> str:
    """Build the judge prompt.

    Critique BEFORE score. Small judge models rationalise any number
    they've committed to, so writing the sentence first forces them to
    actually think. Biggest single quality lever on the judge layer.
    """
    ref_block = (
        f"\nREFERENCE TRANSLATION (gold):\n{reference}\n"
        if reference and reference.strip()
        else "\n(no reference translation available — judge against meaning of source only)\n"
    )
    return (
        "You are an experienced Japanese/Korean/Chinese to English translation "
        "reviewer. Score the CANDIDATE translation against the SOURCE.\n\n"
        "Write a short critique FIRST, then assign numeric scores 1-5 on each "
        "dimension. Be strict: 5 is reserved for translations a professional "
        "would ship without edits.\n\n"
        f"SOURCE (East Asian):\n{source}\n"
        f"{ref_block}"
        f"CANDIDATE TRANSLATION (English):\n{prediction}\n\n"
        "Return ONLY a JSON object with this exact shape:\n"
        "{\n"
        '  "critique": "one or two sentences. What is wrong, or what is right.",\n'
        '  "accuracy":     <int 1-5>,\n'
        '  "fluency":      <int 1-5>,\n'
        '  "faithfulness": <int 1-5>,\n'
        '  "completeness": <int 1-5>,\n'
        f'  "tags": [<zero or more of: {", ".join(TAG_VOCABULARY)}>]\n'
        "}\n"
        "Definitions:\n"
        "- accuracy:     meaning of the source preserved.\n"
        "- fluency:      reads as natural English.\n"
        "- faithfulness: no invented content; nothing added that isn't in source.\n"
        "- completeness: nothing dropped that the source said.\n"
    )


def _call_judge(prompt: str) -> str:
    """POST to LM Studio's OpenAI-compat endpoint. Returns raw assistant text."""
    import urllib.request

    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 480,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{LMSTUDIO_BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=LMSTUDIO_TIMEOUT_SEC) as resp:
        body = resp.read().decode("utf-8")
    parsed = json.loads(body)
    choices = parsed.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def _parse_judge_response(raw: str) -> JudgeVerdict | None:
    """Pull the JSON object out of the judge's response.

    Small models sometimes wrap the JSON in markdown fences or add chat
    fluff around it. We hunt for the first ``{`` and its matching ``}``
    and parse from there. Returns None if it can't be parsed - which is
    itself a signal (about the judge, not the candidate).
    """
    if not raw:
        return None
    text = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    def _clamp(value: Any) -> int:
        try:
            n = int(value)
        except (TypeError, ValueError):
            return 1
        return max(1, min(5, n))

    tags_raw = payload.get("tags") or []
    if not isinstance(tags_raw, list):
        tags_raw = []
    # drop anything outside the fixed vocabulary so the analysis space stays finite
    tags = tuple(t for t in (str(x).strip() for x in tags_raw) if t in TAG_VOCABULARY)

    return JudgeVerdict(
        accuracy=_clamp(payload.get("accuracy")),
        fluency=_clamp(payload.get("fluency")),
        faithfulness=_clamp(payload.get("faithfulness")),
        completeness=_clamp(payload.get("completeness")),
        critique=str(payload.get("critique") or "").strip(),
        tags=tags,
    )


def _verdict_to_score(verdict: JudgeVerdict) -> float:
    """Mean of the four normalised aspects, 0.0 - 1.0.

    Raw verdict still gets written to the CSV; this aggregate is just
    for ranking experiments and for the LangSmith feedback score.
    """
    total = verdict.accuracy + verdict.fluency + verdict.faithfulness + verdict.completeness
    return round((total - 4) / 16.0, 4)  # 4..20 -> 0..1


def llm_judge(
    prediction: str,
    source: str,
    reference: str | None = None,
) -> dict[str, Any]:
    """Aspect-based LLM judge. One call, one dict back.

    Caller can pull the raw ``JudgeVerdict`` off ``result["verdict"]`` if
    they want the per-aspect scores or the critique text.
    """
    raw = _call_judge(_judge_prompt(source, prediction, reference))
    verdict = _parse_judge_response(raw)
    if verdict is None:
        return {
            "key": "llm_judge_quality",
            "score": 0.0,
            "value": "judge_unparseable",
            "comment": (raw[:200] + "...") if raw else "(empty judge response)",
            "verdict": None,
        }
    return {
        "key": "llm_judge_quality",
        "score": _verdict_to_score(verdict),
        "value": (
            f"acc={verdict.accuracy} flu={verdict.fluency} "
            f"fai={verdict.faithfulness} com={verdict.completeness}"
        ),
        "comment": verdict.critique,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------
# Layer 3 - reference match (only when user provided gold)
# ---------------------------------------------------------------------

def reference_match(
    prediction: str,
    reference: str | None,
) -> dict[str, Any] | None:
    """Jaccard token overlap vs. gold. Cheap, deterministic, honest.

    Not a replacement for the judge - it's here because it can't be
    inflated by a generous judge or deflated by a harsh one. When the
    judge and this score disagree, trust this one. Returns None when
    no gold reference is available.
    """
    if not reference or not reference.strip():
        return None
    pred = (prediction or "").lower()
    ref = reference.lower()
    if not pred or not ref:
        return {"key": "reference_overlap", "score": 0.0, "value": "empty"}
    # Token-level Jaccard. Fine at the summary level; not word-by-word
    # fidelity (which would need BLEU/COMET - overkill and adds deps
    # this folder doesn't need).
    pred_tokens = set(re.findall(r"\b\w+\b", pred))
    ref_tokens = set(re.findall(r"\b\w+\b", ref))
    if not ref_tokens:
        return {"key": "reference_overlap", "score": 0.0, "value": "ref_empty"}
    overlap = len(pred_tokens & ref_tokens)
    union = len(pred_tokens | ref_tokens)
    jaccard = overlap / union if union else 0.0
    return {
        "key": "reference_overlap",
        "score": round(jaccard, 4),
        "value": f"overlap={overlap}/{union}",
        "comment": "",
    }
