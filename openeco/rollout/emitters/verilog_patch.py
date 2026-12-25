"""Patched gate-level Verilog and optional DEF delta emitter.

Layer: L5 (rollout/emitters)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/emitters/verilog_patch.py

Contract:
- Streams original Verilog preserving hierarchy, comments, buses, assigns,
  and escaped identifiers verbatim; writes optional DEF COMPONENTS/NETS delta.
- API: emit_verilog_patch(changelist, db, src_verilog, out_verilog, out_def=None).
"""

from __future__ import annotations

__all__: list[str] = []
