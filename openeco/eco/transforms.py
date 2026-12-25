"""Six atomic reversible ECO primitives and dirty-root contract.

Layer: L4 (eco)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-E — openeco/eco/transforms.py

Contract:
- All fixers mutate DesignDB strictly through transforms.py inside a journal
  transaction: size_cell, swap_cell, insert_buffer, remove_buffer,
  split_fanout, add_load_cap.
- Returns TransformResult(ok, dirty_roots, ir_ops, reason_code).
"""

from __future__ import annotations

__all__: list[str] = []
