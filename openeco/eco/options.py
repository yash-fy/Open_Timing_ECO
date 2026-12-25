"""Frozen ECO configuration, guardrails, and mode policy.

Layer: L4 (eco)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-E — openeco/eco/options.py

Contract:
- Immutable validated EcoOptions dataclass (mode, mim_policy, allowed cells,
  dont_use/dont_touch, margins, max_displacement_um, max_moves_per_inst,
  min_gain_ps, PBA flags) hashed into ChangeList headers.
"""

from __future__ import annotations

__all__: list[str] = []
