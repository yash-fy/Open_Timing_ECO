"""Multi-scenario checkpoint bundle (.oecos) and shared physical snapshot.

Layer: L3 (dmsa)
Phase: P5 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-D — openeco/dmsa/session.py

Contract:
- Stores shared physical.oedb, netlist topology hash, scenario metadata, and
  per-scenario .oedb snapshots; rejects mismatched topologies loudly.
- APIs: save_session(mgr, dir), restore_session(dir) -> DMSAManager.
"""

from __future__ import annotations

__all__: list[str] = []
