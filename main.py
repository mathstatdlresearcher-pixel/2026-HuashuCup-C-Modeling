# -*- coding: utf-8 -*-
"""2026 华数杯 C 题 · 唯一运行入口。

  python main.py q1
  python main.py q1 --all
  python main.py q2 --fast
  python main.py q3 --viz-only
  python main.py q4 --compare --fast
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = {"q1", "q2", "q3", "q4"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in QUESTIONS:
        print(__doc__)
        sys.exit(1)
    qid = sys.argv[1]
    qdir = ROOT / "src" / qid
    pipeline = qdir / "pipeline.py"
    if not pipeline.exists():
        print(f"missing {pipeline}")
        sys.exit(1)
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(qdir))
    sys.argv = [str(pipeline)] + sys.argv[2:]
    runpy.run_path(str(pipeline), run_name="__main__")


if __name__ == "__main__":
    main()
