"""Shared config for the eval runner.

Pinned in code on purpose - evals are a controlled experiment,
not the runtime app, so we don't want them to pick up whatever
the user last saved to runescan_config.json.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATASET_PATH = ROOT / "dataset" / "cases.jsonl"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "evaluation_artifacts"


@dataclass(frozen=True)
class CandidateModel:
    """One model to put through the gauntlet."""

    name: str       # LM Studio model id (must be loaded when its turn comes)
    label: str      # short tag used in CSV columns / LangSmith runs


# The two models we're actually comparing. Add a third entry to extend -
# the runner iterates and produces one experiment per row.
CANDIDATE_MODELS: tuple[CandidateModel, ...] = (
    CandidateModel(name="qwen2.5-vl-3b", label="qwen25vl3b"),
    CandidateModel(name="qwen3-vl-2b",  label="qwen3vl2b"),
)


# Judge model. Default is qwen2.5-vl-3b - bigger of the two local models.
# yeah, it judges itself when qwen2.5 is also the candidate; unavoidable
# without a third judge model. Both scores land in the results CSV so
# you can eyeball the self-judging bias. Override with RUNESCAN_EVAL_JUDGE.
JUDGE_MODEL: str = os.environ.get("RUNESCAN_EVAL_JUDGE", "qwen2.5-vl-3b")


# HTTP timeouts for LM Studio. Eval is more forgiving than the runtime app -
# bigger batches, slower judge calls - so we give it more room.
LMSTUDIO_TIMEOUT_SEC = 120
LMSTUDIO_BASE_URL = os.environ.get("LMSTUDIO_HOST", "http://127.0.0.1:1234").rstrip("/")
if not LMSTUDIO_BASE_URL.startswith(("http://", "https://")):
    LMSTUDIO_BASE_URL = f"http://{LMSTUDIO_BASE_URL}"


# LangSmith is opt-in. Set LANGSMITH_API_KEY and the runner pushes runs +
# feedback to the cloud dashboard; without it everything stays local as
# CSVs under results/. That's usually what you want during iteration.
LANGSMITH_ENABLED: bool = bool(os.environ.get("LANGSMITH_API_KEY"))
LANGSMITH_PROJECT: str = os.environ.get("LANGSMITH_PROJECT", "runescan-translation")
LANGSMITH_DATASET_NAME: str = os.environ.get(
    "LANGSMITH_DATASET", "runescan-translation-cases"
)


# Generation params for every candidate translation. Pinned so experiments
# are reproducible - vary the model, not the temperature.
TRANSLATION_TEMPERATURE: float = 0.0
TRANSLATION_MAX_TOKENS: int = 512


# Cap the number of cases while iterating so a full sweep doesn't burn
# 10 minutes when you're just tweaking a prompt. 0 = run everything.
CASE_LIMIT: int = int(os.environ.get("RUNESCAN_EVAL_LIMIT", "0") or 0)
