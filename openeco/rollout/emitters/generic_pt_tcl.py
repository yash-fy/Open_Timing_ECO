"""Generic PrimeTime-style signoff Tcl ECO emitter (size_cell dialect).

Layer: L5 (rollout/emitters)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/emitters/generic_pt_tcl.py

Contract:
- Emits size_cell, insert_buffer, remove_buffer, create_net, connect_net,
  disconnect_net, create_cell grouped by phase with inline slack comments.
- API: emit_generic_pt_tcl(changelist, db, out_path).
"""

from __future__ import annotations

__all__: list[str] = []
