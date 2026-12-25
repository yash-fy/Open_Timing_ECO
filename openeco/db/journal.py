"""Reversible mutation delta stack for speculative ECO transactions.

Layer: L0 (db)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-A — openeco/db/journal.py

Contract:
- Records prior scalar/array entries for mutated inst, pin, net, RC edge,
  site occupancy bits, and cached timing vertices.
- APIs: begin_tx(), record_u32/f64/bitmap_write(), record_timing_snapshot(),
  commit(tok), rollback(tok) with nested LIFO rollback and zero FP drift.
"""

from __future__ import annotations

__all__: list[str] = []
