"""Pre-route physical centroid / Steiner RC splitting estimator.

Layer: L4 (eco)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-E — openeco/eco/rc_split.py

Contract:
- Produces provisional rc_mode=EST trees for parent/child nets on buffer
  insertion, fanout split, or buffer removal; avoids zero-wire optimism and
  marks touched nets needs_eco_spef=True for Phase 5 convergence.
- API: estimate_split_rc(parent_net, buf_xy, sink_subset, db).
"""

from __future__ import annotations

__all__: list[str] = []
