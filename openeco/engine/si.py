"""Optional crosstalk delta-delay and noise-bump filter (Phase 6 deferred stub).

Layer: L2 (engine)
Phase: P6 (zero-delta contract stub in P0-P5)
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/si.py

Contract:
- Frozen interface so delay_calc.py reserves arc_delta_si[]. Returns zero
  deltas until Phase 6 implementation after v1.0.0 closes Phases 0-5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openeco.db.schema import DesignDB


@dataclass(frozen=True)
class SiConfig:
    """Configuration for optional Phase 6 SI crosstalk analysis."""

    enabled: bool = False
    miller_factor_default: float = 1.0


@dataclass(frozen=True)
class SiReport:
    """Zero-delta SI report returned in Phases 0-5."""

    enabled: bool = False
    num_aggressor_edges: int = 0
    arc_delta_ps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))


def compute_si_deltas(db: DesignDB, cfg: SiConfig | None = None) -> SiReport:
    """Return zero crosstalk delta delays while SI remains deferred to Phase 6."""
    effective_cfg = cfg if cfg is not None else SiConfig()
    num_arcs = db.timing.num_arcs
    return SiReport(
        enabled=effective_cfg.enabled,
        num_aggressor_edges=0,
        arc_delta_ps=np.zeros(num_arcs, dtype=np.float64),
    )


__all__ = ["SiConfig", "SiReport", "compute_si_deltas"]
