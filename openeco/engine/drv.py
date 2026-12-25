"""Electrical DRC, min-pulse-width, and clock-gating checker.

Layer: L2 (engine)
Phase: P2 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/drv.py

Contract:
- Checks max_transition, max_capacitance (lumped Ctotal), max_fanout (sum of
  fanout_load), min_pulse_width, and clock_gating_setup/hold with precedence:
  SDC override < pin limit < cell/lib default.
- APIs: check_all_drv(db), check_nets_drv(net_ids, db).
"""

from __future__ import annotations

__all__: list[str] = []
