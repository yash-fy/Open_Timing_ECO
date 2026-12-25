"""Dirty-cone incremental STA propagator (Cin ripple + side-load rule).

Layer: L2 (engine)
Phase: P2 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/incremental.py

Contract:
- Marks input-net drivers (Cin ripple onto predecessor and sibling side-loads),
  instance outputs, and mutated clock pins dirty; propagates via level-ordered
  queues to match update_full() within 0.01 ps.
- APIs: mark_dirty(roots), update(dirty_roots) -> DeltaMetrics.
"""

from __future__ import annotations

__all__: list[str] = []
