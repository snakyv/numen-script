from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvaluationControls:
    """Non-user-facing switches used only for controlled quality-lab ablations.

    Production callers always receive the default behavior. These controls are
    intentionally constructor-injected so benchmark experiments cannot leak
    through environment variables or mutable global state.
    """

    boundary_reconciliation_enabled: bool = True
