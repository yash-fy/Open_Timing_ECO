"""Phase 3 Auto-ECO fixer: slack-budgeted leakage and dynamic power recovery.

Layer: L4 (eco)
Phase: P4 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-F — openeco/eco/power_fixer.py

Contract:
- Recovers leakage and dynamic power on positive-slack instances via HVT swaps
  and downsizing with zero setup, hold, or DRC regressions across all corners.
- API: run_power_fixer(evaluator, opts, changelist, diags).
"""

from __future__ import annotations

__all__: list[str] = []
