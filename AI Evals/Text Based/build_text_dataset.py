"""Build the text-based eval dataset for RuneScan.

Reads
-----
  source/passages.txt          user-pasted light-novel passages, "N)" numbered
  source/aozora_passages.jsonl public-domain hard-case passages (one JSON/line)
  gold_references.py           gold English translations (the GOLD dict)
                               (optional — cases without gold still get judged)

Writes
------
  dataset/cases.jsonl          one eval case per line

A "case" is one Japanese passage to translate. The light-novel passages are
the core (RuneScan's real use case); the Aozora passages are a deliberately
harder tail that helps separate the two models.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "source"
PASSAGES_TXT = SRC / "passages.txt"
AOZORA_JSONL = SRC / "aozora_passages.jsonl"
OUT = HERE / "dataset" / "cases.jsonl"

# Passages 18 and 20 are reproduced verbatim inside passage 25 (which only
# adds a heading). Keeping all three would score the models twice on the same
# source, so 18 and 20 are dropped.
DROP_PASSAGES = {18, 20}

# Which of the two source novels each passage came from.
#   angel  = お隣の天使様にいつの間にか駄目人間にされていた件 (contemporary romance)
#   isekai = 異世界に来たけど、生活魔法しか使えません          (isekai / fantasy)
NOVEL_OF = {
    1: "angel", 2: "angel", 3: "angel", 4: "isekai", 5: "isekai",
    6: "isekai", 7: "isekai", 8: "isekai", 9: "isekai", 10: "isekai",
    11: "angel", 12: "angel", 13: "angel", 14: "angel", 15: "angel",
    16: "angel", 17: "angel", 18: "isekai", 19: "angel", 20: "isekai",
    21: "angel", 22: "isekai", 23: "angel", 24: "isekai", 25: "isekai",
    26: "angel", 27: "isekai", 28: "angel", 29: "isekai", 30: "angel",
}

# Extra tags beyond the novel name, for slicing results later.
EXTRA_TAGS = {
    1: ["synopsis"],
    4: ["synopsis"],
    5: ["name-list", "hard"],
}

# Passages 1 and 4 are synopsis pages with non-narrative metadata lines mixed
# in (author, posting date, publisher notes). Those lines are stripped so the
# case is just the title + the あらすじ prose.
STRIP_METADATA_FROM = {1, 4}
_METADATA_LINE = re.compile(r"^(作者：|最新エピソード掲載日：|※|.*から書籍化)")

_PASSAGE_HEAD = re.compile(r"^\s*(\d+)\)\s?(.*)$")


def parse_passages(path: Path) -> dict[int, str]:
    """Parse the 'N)'-numbered passages file into {number: source_text}.

    Lines starting with '#' are comments. Each passage runs from its 'N)'
    header line up to the next header. Blank lines inside a passage are
    dropped; the remaining lines are joined with newlines.
    """
    collected: dict[int, list[str]] = {}
    current: int | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.lstrip().startswith("#"):
            continue
        head = _PASSAGE_HEAD.match(line)
        if head:
            current = int(head.group(1))
            collected[current] = []
            first = head.group(2).strip()
            if first:
                collected[current].append(first)
        elif current is not None:
            stripped = line.strip()
            if stripped:
                collected[current].append(stripped)

    result: dict[int, str] = {}
    for num, lines in collected.items():
        if num in STRIP_METADATA_FROM:
            lines = [ln for ln in lines if not _METADATA_LINE.match(ln)]
        text = "\n".join(lines).strip()
        if text:
            result[num] = text
    return result


def load_references() -> dict[str, str]:
    """Load gold English translations keyed by case_id.

    Gold lives in gold_references.py as a plain Python dict — triple-quoted
    strings there avoid the JSON escaping that dialogue-heavy text would
    otherwise need. A missing module just means no gold is filled in yet.
    """
    try:
        from gold_references import GOLD
    except ImportError:
        return {}
    return {k: v.strip() for k, v in GOLD.items()
            if isinstance(v, str) and v.strip()}


def load_aozora() -> list[dict]:
    """Load the public-domain hard-case passages."""
    if not AOZORA_JSONL.exists():
        return []
    rows: list[dict] = []
    for line in AOZORA_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def build() -> None:
    passages = parse_passages(PASSAGES_TXT)
    references = load_references()
    aozora = load_aozora()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []

    for num in sorted(passages):
        if num in DROP_PASSAGES:
            continue
        case_id = f"ln_p{num:02d}"
        novel = NOVEL_OF.get(num, "unknown")
        cases.append({
            "case_id": case_id,
            "source_text": passages[num],
            "reference": references.get(case_id),
            "tags": [novel] + EXTRA_TAGS.get(num, []),
            "notes": "light-novel passage",
        })

    for row in aozora:
        case_id = row["id"]
        cases.append({
            "case_id": case_id,
            "source_text": row["source_text"],
            "reference": references.get(case_id),
            "tags": row.get("tags", ["aozora"]),
            "notes": f"public-domain: {row.get('work', '')} / {row.get('author', '')}",
        })

    with OUT.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")

    ln_count = sum(1 for c in cases if c["case_id"].startswith("ln_"))
    az_count = sum(1 for c in cases if c["case_id"].startswith("aozora"))
    labelled = sum(1 for c in cases if c["reference"])
    print(f"Wrote {len(cases)} case(s) to {OUT}")
    print(f"  light-novel cases: {ln_count}")
    print(f"  aozora cases:      {az_count}")
    print(f"  with gold reference: {labelled}/{len(cases)}")
    if labelled < len(cases):
        print("  (fill source/references.json with gold translations, then re-run)")


if __name__ == "__main__":
    build()
