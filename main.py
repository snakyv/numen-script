from __future__ import annotations

import sys
from pathlib import Path

from app.ui.cli import main

if __name__ == "__main__":
    # Backward compatibility:
    # python main.py file.mp4 -> python main.py transcribe file.mp4
    if len(sys.argv) >= 2:
        first = sys.argv[1]
        commands = {
            "transcribe",
            "batch",
            "profiles",
            "inspect",
            "benchmark",
            "evaluate",
            "doctor",
            "prepare-model",
            "server",
            "worker",
            "clean",
            "clean-cache",
        }

        if first not in commands and not first.startswith("-") and Path(first).exists():
            sys.argv.insert(1, "transcribe")

    raise SystemExit(main())
