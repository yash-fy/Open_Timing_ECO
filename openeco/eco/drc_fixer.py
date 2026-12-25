"""Phase 1 Auto-ECO fixer: max_capacitance -> max_transition -> max_fanout.

Layer: L4 (eco)
Phase: P4 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-F — openeco/eco/drc_fixer.py

Contract:
- Strict DRC closure order (max_cap -> max_tran -> max_fanout) with bounded
  anti-oscillation guards (move budget, tabu set, min_gain_ps, rollback).
- API: run_drc_fixer(evaluator, opts, changelist, diags).
"""

from __future__ import annotations

__all__: list[str] = []
