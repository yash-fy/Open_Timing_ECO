"""Unified replayable ChangeList IR (openeco.changelist/1.0) and hashes.

Layer: L5 (rollout)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/rollout/change_list.py

Contract:
- Ordered, deterministic, hierarchy-safe JSON/JSONL IR carrying config hash
  and pre/post netlist topology SHA-256 digests.
- Supports coalescing (A->B->C folds to A->C; insert+remove cancels).
"""

from __future__ import annotations

__all__: list[str] = []
