"""NLDM 2D lookup, O'Brien-Savarino pi-model, iterative Ceff, and D2M/PERI.

Layer: L2 (engine)
Phase: P2 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/delay_calc.py

Contract:
- Read-only on Lib/Parasitic/Constraint stores (writes pi-model caches and
  stage delay results). Enforces slew trip-point normalization and numerical
  guards collapsing degenerate pi-models to lumped Ctotal.
- APIs: reduce_net_pi(net_id, db), solve_ceff(cell_arc, s_in, pi),
  interp_2d(lut, x, y), compute_net_delays(net_id, s_drv),
  eval_stage(net_id, db).
"""

from __future__ import annotations

__all__: list[str] = []
