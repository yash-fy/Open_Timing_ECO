"""DMSA scenario registry, focus routing, and 2-phase commit coordinator.

Layer: L3 (dmsa)
Phase: P5 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-D — openeco/dmsa/manager.py

Contract:
- Coordinates isolated per-(Corner x Mode) workers behind the unified
  ScenarioEvaluator protocol using atomic 2-phase commit/rollback.
- APIs: spawn_workers(scenarios), set_focus(ids), merged_summary(),
  try_transform(tx_op), commit_all(tx_id), rollback_all(tx_id),
  overlay_spef_by_corner(corner_map).
"""

from __future__ import annotations

__all__: list[str] = []
