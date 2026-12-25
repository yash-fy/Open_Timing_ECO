"""Per-(Corner x Mode) resident DMSA worker process.

Layer: L3 (dmsa)
Phase: P5 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-D — openeco/dmsa/worker.py

Contract:
- Owns one DesignDB instance and answers length-prefixed RPC commands over
  local pipes or Unix domain sockets (zero external network exposure).
- Opcodes: PING, LOAD_CKPT, GET_SUMMARY, GET_VIOLS, RUN_PBA, TX_BEGIN,
  TX_APPLY, TX_COMMIT, TX_ROLLBACK, OVERLAY_SPEF, SAVE_CKPT, SHUTDOWN.
"""

from __future__ import annotations

__all__: list[str] = []
