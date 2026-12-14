"""
Compatibility entrypoint for RuneScan.

Use this if you prefer launching:
  py app.py

It forwards to the same current application and CLI behavior as main.py.
"""

from __future__ import annotations

import sys

try:
    from main import main
except ModuleNotFoundError as exc:
    missing = getattr(exc, "name", "") or "a required dependency"
    message = (
        f"RuneScan could not start because {missing!r} is missing in this Python interpreter.\n"
        "Launch RuneScan with the interpreter that has the project dependencies installed, for example:\n"
        "  py -3.10 app.py\n"
    )
    print(message, file=sys.stderr)
    raise


if __name__ == "__main__":
    main()
