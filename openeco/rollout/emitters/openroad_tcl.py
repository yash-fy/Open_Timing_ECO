"""OpenROAD / OpenDB external P&R Tcl ECO emitter.

Layer: L5 (rollout/emitters)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/emitters/openroad_tcl.py

Contract:
- Emits external OpenROAD Tcl for master swap, instance creation with initial
  location/orient hints, detailed_placement, incremental routing, and
  write_spef eco.spef. Zero runtime coupling to OpenROAD inside openeco/.
- API: emit_openroad_tcl(changelist, db, out_path).
"""

from __future__ import annotations

__all__: list[str] = []
