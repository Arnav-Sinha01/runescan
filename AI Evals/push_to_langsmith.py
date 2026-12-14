"""Push existing RuneScan eval results to LangSmith.

Reads every per-model CSV under Text Based/results/ and Image Based/results/
and logs each translation as a LangSmith run, with judge score / code-pass /
reference-overlap attached as feedback - so eval data already produced
shows up in the dashboard without re-running any model.

Nothing is re-run here; the script only reads the CSVs.

Setup:
  - langsmith installed  (vlm_env has it)
  - LANGSMITH_API_KEY in the env (setx it, then open a fresh terminal)
  - optional LANGSMITH_PROJECT (defaults to "runescan-eval")

Run from the AI Evals folder with the venv:
  ..\\vlm_env\\Scripts\\python.exe push_to_langsmith.py
"""

from __future__ import annotations

import csv
import datetime
import os
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent              # AI Evals/
RESULT_DIRS = {
    "text":  HERE / "Text Based" / "results",
    "image": HERE / "Image Based" / "results",
}
PROJECT = os.environ.get("LANGSMITH_PROJECT", "runescan-eval")

# CSV stems carry the label from config.py, not the full model id -
# this maps them back so tags/metadata read cleanly in the dashboard.
_MODEL_NAMES = {"qwen25vl3b": "qwen2.5-vl-3b", "qwen3vl2b": "qwen3-vl-2b"}


def _model_of(stem: str) -> str:
    for key, name in _MODEL_NAMES.items():
        if key in stem:
            return name
    return "unknown"


def _config_of(stem: str, eval_type: str) -> str:
    if eval_type == "image":
        return "image"
    if stem.endswith("_glossary"):
        return "glossary"
    if stem.endswith("_namefix"):
        return "namefix"
    return "baseline"


def _iter_result_files():
    for eval_type, folder in RESULT_DIRS.items():
        if folder.exists():
            for path in sorted(folder.glob("*.csv")):
                yield eval_type, path


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit(
            "LANGSMITH_API_KEY is not set in this environment.\n"
            "Set it once with:  setx LANGSMITH_API_KEY \"<your key>\"\n"
            "then run this script again from a NEWLY opened terminal."
        )
    try:
        from langsmith import Client
    except ImportError:
        sys.exit("langsmith not installed — run: pip install langsmith")

    client = Client()
    print(f"LangSmith endpoint: {client.api_url}")

    # Nuke the old project so re-runs don't stack duplicate rows.
    # If the project doesn't exist yet this just falls through - fine.
    try:
        client.delete_project(project_name=PROJECT)
        print(f"Cleared previous '{PROJECT}' project.")
    except Exception:
        pass

    files = list(_iter_result_files())
    if not files:
        sys.exit("No result CSVs found under Text Based/ or Image Based/.")

    print(f"LangSmith project: {PROJECT}")
    print(f"Found {len(files)} result CSV(s).\n")

    pending_feedback: list[tuple[uuid.UUID, str, float]] = []
    total_runs = 0

    for eval_type, path in files:
        stem = path.stem
        model = _model_of(stem)
        config = _config_of(stem, eval_type)
        parts = stem.split("_")
        run_ts = "_".join(parts[:2]) if len(parts) >= 2 else stem

        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"  {path.name}: {len(rows)} row(s)  [{eval_type}/{config}/{model}]")

        for row in rows:
            run_id = uuid.uuid4()
            # Real per-translation latency from the CSV becomes the run's
            # duration - otherwise the LangSmith UI shows 0 ms everywhere.
            latency_ms = int(_float(row.get("latency_ms")) or 0)
            start = datetime.datetime.now(datetime.timezone.utc)
            end = start + datetime.timedelta(milliseconds=latency_ms)

            if eval_type == "text":
                inputs = {
                    "source_text": row.get("source_text", ""),
                    "reference": row.get("reference", ""),
                }
            else:
                inputs = {
                    "image": row.get("image", ""),
                    "format": row.get("format", ""),
                    "language": row.get("language", ""),
                }

            code_pass = row.get("code_pass", "")
            # Every score also lives here so failed create_feedback calls
            # don't lose data - you can still filter runs by metadata.
            metadata = {
                "eval_type": eval_type,
                "config": config,
                "model": model,
                "case_id": row.get("case_id", ""),
                "run_timestamp": run_ts,
                "code_pass": code_pass,
                "code_failures": row.get("code_failures", ""),
                "judge_score": row.get("judge_score", ""),
                "judge_tags": row.get("judge_tags", ""),
                "latency_ms": row.get("latency_ms", ""),
            }

            try:
                client.create_run(
                    name=f"{model} - {row.get('case_id', '?')}",
                    inputs=inputs,
                    run_type="llm",
                    project_name=PROJECT,
                    id=run_id,
                    start_time=start,
                    end_time=end,
                    outputs={"prediction": row.get("prediction", "")},
                    extra={"metadata": metadata},
                    tags=[eval_type, config, model],
                )
            except Exception as exc:
                print(f"    ! run create failed ({row.get('case_id')}): {exc}")
                continue
            total_runs += 1

            judge = _float(row.get("judge_score"))
            if judge is not None:
                pending_feedback.append((run_id, "judge_score", judge))
            if code_pass in ("pass", "fail"):
                pending_feedback.append(
                    (run_id, "code_pass", 1.0 if code_pass == "pass" else 0.0))
            ref_overlap = _float(row.get("reference_overlap"))
            if ref_overlap is not None:
                pending_feedback.append((run_id, "reference_overlap", ref_overlap))

    # Flush first so the runs exist on the server BEFORE feedback tries to
    # attach to them. Hit this bug the first time round - feedback calls
    # were racing the run creation and landing on nothing.
    print(f"\nSubmitting {total_runs} run(s) ...")
    try:
        client.flush()
    except Exception:
        pass

    print(f"Attaching {len(pending_feedback)} feedback score(s) ...")
    fb_ok, fb_err = 0, 0
    for run_id, key, score in pending_feedback:
        try:
            client.create_feedback(run_id, key=key, score=score)
            fb_ok += 1
        except Exception as exc:
            fb_err += 1
            if fb_err <= 5:
                print(f"    ! feedback '{key}' failed: {exc}")

    try:
        client.flush()
    except Exception:
        pass

    print(f"\nDone - {total_runs} run(s) and {fb_ok}/{len(pending_feedback)} "
          f"feedback score(s) uploaded to project '{PROJECT}'.")
    if fb_err:
        print(f"({fb_err} feedback call(s) failed - runs still carry every "
              f"score in their metadata.)")
    ui_url = client.api_url.replace("://api.", "://").replace(".api.", ".")
    print(f"Open {ui_url}  ->  Projects  ->  '{PROJECT}' to browse them.")


if __name__ == "__main__":
    main()
