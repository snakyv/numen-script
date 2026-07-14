from __future__ import annotations

import importlib
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

replay_module = importlib.import_module("app.repair.replay")
raise SystemExit(replay_module.main())
