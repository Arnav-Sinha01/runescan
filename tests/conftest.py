"""Tests run without LM Studio, a GPU, OCR models or a display."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "AI Evals"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
