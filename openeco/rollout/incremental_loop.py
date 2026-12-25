"""Automated STA -> ECO -> external P&R -> eco.spef convergence loop driver.

Layer: L5 (rollout)
Phase: P5 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/incremental_loop.py

Contract:
- Drives iter_00..iter_0N bundles with best-seen rollback safeguard,
  overlaying routed eco.spef via parsers/spef.py apply_spef_overlay().
- Stops on TARGET_CLOSED, CONVERGED (|dWNS| < 1 ps & dDRV == 0), MAX_ITERS=4,
  or DIVERGENCE_ABORT.
"""

from __future__ import annotations

__all__: list[str] = []
