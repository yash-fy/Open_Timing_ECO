"""Structured coded diagnostic and audit reporter.

Layer: L4 (eco)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-E — openeco/eco/diagnostics.py

Contract:
- Emits typed DiagRecord entries across the frozen taxonomy (E_COMB_LOOP,
  E_MISSING_LIB_CELL, W_BLACKBOX_MACRO, W_NO_SPEF_NET, W_LUT_EXTRAP,
  E_NO_LEGAL_SITE, E_SPARE_EXHAUSTED, W_DONT_TOUCH_BLOCKED, W_MIM_BLOCKED,
  W_MOVE_BUDGET_HIT, W_UNFIXABLE_SETUP/HOLD/DRV, E_PHASE_REGRESSION).
- Writes JSON and human-readable Markdown/ASCII reports.
"""

from __future__ import annotations

__all__: list[str] = []
