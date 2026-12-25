"""Phase 2 Auto-ECO fixer: Setup closure ladder and setup-guarded Hold closure.

Layer: L4 (eco)
Phase: P4 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-F — openeco/eco/timing_fixer.py

Contract:
- Phase 2A Setup: VT swap -> driver upsize -> side-load downsize -> fanout
  split -> optional bounded useful clock skew.
- Phase 2B Hold: common-trunk grouping -> smallest delay buffer / load cap
  guarded by WNS_setup >= setup_margin and zero new DRVs across all scenarios.
- APIs: run_setup_fixer(...), run_hold_fixer(...).
"""

from __future__ import annotations

__all__: list[str] = []
