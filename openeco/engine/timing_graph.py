"""Timing graph builder, Tarjan SCC loop cut, AT/RT/slack, CRPR, exceptions.

Layer: L2 (engine)
Phase: P2 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/timing_graph.py

Contract:
- Populates TimingGraph vertices (pin x r/f), arcs, topological levels,
  AT/RT/slew/slack, CRPR common-pin parents, exception tags, and loop cuts.
- APIs: build_graph(db), update_full(db), extract_path(ep, n=1).
"""

from __future__ import annotations

__all__: list[str] = []
