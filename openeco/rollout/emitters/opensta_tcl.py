"""OpenSTA native Tcl ECO emitter (replace_cell dialect).

Layer: L5 (rollout/emitters)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/emitters/opensta_tcl.py

Contract:
- Emits replace_cell (not PrimeTime size_cell), make_net, make_instance,
  disconnect_pin, connect_pin, delete_instance with safe Tcl escaping.
- API: emit_opensta_tcl(changelist, db, out_path).
"""

from __future__ import annotations

__all__: list[str] = []
