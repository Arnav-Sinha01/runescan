"""
main.py - Entry point for RuneScan.

Examples:
  py main.py
  py main.py --image C:\\path\\to\\panel.png
"""

from __future__ import annotations

import argparse

from app_controller import launch_app
from translator_core import load_config, translate_image


def main() -> None:
    parser = argparse.ArgumentParser(description="RuneScan")
    parser.add_argument("--image", help="Analyze a saved image once")
    args = parser.parse_args()

    if args.image:
        config = load_config()
        regions = translate_image(args.image, config=config)
        if not regions:
            print("[Main] No text regions detected.")
            return
        for region in regions:
            print(f"[{region.kind}] {region.source_text or '[source unavailable]'}")
            print(f"-> {region.translation}")
        return

    launch_app()


if __name__ == "__main__":
    main()
