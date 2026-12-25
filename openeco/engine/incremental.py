"""Dirty-cone incremental STA propagator (Cin ripple + side-load rule).

Layer: L2 (engine)
Phase: P2
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/incremental.py
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from openeco.db.schema import INVALID_ID, DesignDB, NetFlags, PinFlags
from openeco.engine.timing_graph import (
    TimingGraphState,
    TimingSummary,
    _eval_arc_delay_and_slew,
    _levelize,
    _propagate_clocks,
    evaluate_endpoints_and_rt,
    vertex_id,
)

# Stop propagating a cone branch when changes fall strictly below 0.01 ps.
EPS_PS: float = 0.01


@dataclass
class DeltaMetrics:
    """Delta timing summary returned by incremental.update()."""

    prev_wns_setup_ps: float
    new_wns_setup_ps: float
    delta_wns_setup_ps: float
    prev_tns_setup_ps: float
    new_tns_setup_ps: float
    delta_tns_setup_ps: float
    prev_wns_hold_ps: float
    new_wns_hold_ps: float
    delta_wns_hold_ps: float
    prev_tns_hold_ps: float
    new_tns_hold_ps: float
    delta_tns_hold_ps: float
    touched_drv_pins: set[int] = field(default_factory=set)
    affected_vids: set[int] = field(default_factory=set)
    iterations: int = 0
    clock_invalidated: bool = False


def _current_summary_scalars(state: TimingGraphState) -> tuple[float, float, float, float]:
    wns_su = math.inf
    tns_su = 0.0
    wns_hd = math.inf
    tns_hd = 0.0
    for ep in state.endpoints:
        if ep.is_false_path:
            continue
        if math.isfinite(ep.slack_setup_ps):
            if ep.slack_setup_ps < wns_su:
                wns_su = ep.slack_setup_ps
            if ep.slack_setup_ps < 0.0:
                tns_su += ep.slack_setup_ps
        if math.isfinite(ep.slack_hold_ps):
            if ep.slack_hold_ps < wns_hd:
                wns_hd = ep.slack_hold_ps
            if ep.slack_hold_ps < 0.0:
                tns_hd += ep.slack_hold_ps
    return wns_su, tns_su, wns_hd, tns_hd


def _delta_val(new_v: float, prev_v: float) -> float:
    if math.isfinite(new_v) and math.isfinite(prev_v):
        return new_v - prev_v
    return 0.0


def mark_dirty(
    roots: Iterable[int],
    db: DesignDB,
    *,
    root_kind: str = "pin",
) -> tuple[set[int], set[int], bool]:
    """Expand dirty roots applying the mandatory Cin-ripple + side-load rule.

    For any modified instance X, automatically enqueues:
      (a) driver pin(s) of X's input nets (captures Cin ripple onto predecessor
          and all sibling side-loads!),
      (b) X's output pins,
      (c) any touched clock pins (signaling CRPR subtree refresh).

    Returns (dirty_vids, touched_drv_pins, clock_invalidated).
    """
    nl = db.netlist
    dirty_pins: set[int] = set()
    touched_drv_pins: set[int] = set()
    touched_insts: set[int] = set()
    clock_invalidated = False

    for rid in roots:
        if root_kind == "inst":
            if 0 <= rid < nl.num_insts:
                touched_insts.add(rid)
        elif root_kind == "net":
            if 0 <= rid < nl.num_nets:
                drv = int(nl.net_drv_pin_id[rid])
                if drv != INVALID_ID:
                    dirty_pins.add(drv)
                    touched_drv_pins.add(drv)
                if int(nl.net_flags[rid]) & int(NetFlags.CLOCK):
                    clock_invalidated = True
                for lp in nl.net_loads_csr.row(rid):
                    dirty_pins.add(int(lp))
        else:
            if 0 <= rid < nl.num_pins:
                dirty_pins.add(rid)
                iid = int(nl.pin_inst_id[rid])
                if iid != INVALID_ID:
                    touched_insts.add(iid)
                if int(nl.pin_flags[rid]) & int(PinFlags.CLOCK):
                    clock_invalidated = True

    # Expand every touched instance to its input-net drivers AND those drivers'
    # owning instances (so predecessor cell arcs re-evaluate with new Cin,
    # rippling onto both predecessor and all sibling side-loads!).
    for iid in touched_insts:
        for p in nl.inst_pin_csr.row(iid):
            pid = int(p)
            dirty_pins.add(pid)
            if int(nl.pin_flags[pid]) & int(PinFlags.CLOCK):
                clock_invalidated = True
            nid = int(nl.pin_net_id[pid])
            if nid != INVALID_ID and nid < nl.num_nets:
                if int(nl.net_flags[nid]) & int(NetFlags.CLOCK):
                    clock_invalidated = True
                drv = int(nl.net_drv_pin_id[nid])
                if drv != INVALID_ID:
                    dirty_pins.add(drv)
                    touched_drv_pins.add(drv)
                    drv_inst = int(nl.pin_inst_id[drv])
                    if drv_inst != INVALID_ID:
                        for dp in nl.inst_pin_csr.row(drv_inst):
                            dirty_pins.add(int(dp))
                for lp in nl.net_loads_csr.row(nid):
                    dirty_pins.add(int(lp))

    dirty_vids: set[int] = set()
    for pid in dirty_pins:
        if pid < nl.num_pins:
            dirty_vids.add(vertex_id(pid, 0))
            dirty_vids.add(vertex_id(pid, 1))
            if pid < db.timing.num_vertices // 2:
                db.timing.dirty[vertex_id(pid, 0)] = 1
                db.timing.dirty[vertex_id(pid, 1)] = 1
    return dirty_vids, touched_drv_pins, clock_invalidated


def update_local_levels(db: DesignDB, state: TimingGraphState) -> None:
    """Re-levelize the timing graph after topology-changing edits (e.g. buffer insert)."""
    _levelize(db, state)


def _recompute_vertex_from_in_arcs(
    v: int,
    db: DesignDB,
    state: TimingGraphState,
) -> tuple[bool, float, float, float, float]:
    """Recompute vertex AT/slew cleanly across ALL live incoming arcs.

    Returns (changed, new_at_max, new_at_min, new_slew_max, new_slew_min).
    Seeded primary-input / sequential-Q vertices with no active incoming arcs
    are left untouched.
    """
    tg = db.timing
    con = db.constraints
    in_list = state.in_arcs[v]
    active_in = [
        aid
        for aid in in_list
        if int(tg.arc_alive[aid]) == 1 and int(tg.arc_cut_loop_mask[aid]) == 0
    ]
    if not active_in:
        return (
            False,
            float(tg.at_max[v]),
            float(tg.at_min[v]),
            float(tg.slew_max[v]),
            float(tg.slew_min[v]),
        )

    g_early = con.derate_data_early
    g_late = con.derate_data_late
    new_at_max = math.nan
    new_at_min = math.nan
    new_slew_max = 0.0
    new_slew_min = math.inf
    pred_max = INVALID_ID
    pred_min = INVALID_ID

    for aid in active_in:
        u = int(tg.arc_u[aid])
        at_u_max = float(tg.at_max[u])
        at_u_min = float(tg.at_min[u])
        d_si = float(tg.arc_delta_si[aid])
        if math.isfinite(at_u_max):
            cand = at_u_max + (float(tg.arc_d_max[aid]) + d_si) * g_late
            if math.isnan(new_at_max) or cand > new_at_max:
                new_at_max = cand
                pred_max = aid
            new_slew_max = max(new_slew_max, state.arc_slew_max[aid])
        if math.isfinite(at_u_min):
            cand = at_u_min + (float(tg.arc_d_min[aid]) + d_si) * g_early
            if math.isnan(new_at_min) or cand < new_at_min:
                new_at_min = cand
                pred_min = aid
            new_slew_min = min(new_slew_min, state.arc_slew_min[aid])

    if not math.isfinite(new_slew_min):
        new_slew_min = float(tg.slew_min[v])

    old_at_max = float(tg.at_max[v])
    old_at_min = float(tg.at_min[v])
    old_sr = float(tg.slew_max[v])
    old_sf = float(tg.slew_min[v])

    def _differs(a: float, b: float) -> bool:
        if math.isnan(a) and math.isnan(b):
            return False
        if math.isnan(a) != math.isnan(b):
            return True
        return abs(a - b) >= EPS_PS

    changed = (
        _differs(new_at_max, old_at_max)
        or _differs(new_at_min, old_at_min)
        or _differs(new_slew_max, old_sr)
        or _differs(new_slew_min, old_sf)
    )
    tg.at_max[v] = new_at_max
    tg.at_min[v] = new_at_min
    tg.slew_max[v] = new_slew_max
    tg.slew_min[v] = new_slew_min
    state.pred_max_arc[v] = pred_max
    state.pred_min_arc[v] = pred_min
    return changed, new_at_max, new_at_min, new_slew_max, new_slew_min


def update(
    db: DesignDB,
    state: TimingGraphState,
    dirty_roots: Iterable[int],
    *,
    root_kind: str = "pin",
    max_iters: int | None = None,
) -> tuple[DeltaMetrics, TimingSummary]:
    """Run level-ordered dirty-cone incremental STA update.

    Matches timing_graph.update_full() within <= 0.01 ps across all vertices
    and endpoints while evaluating only the affected local cone.
    """
    tg = db.timing
    prev_wns_su, prev_tns_su, prev_wns_hd, prev_tns_hd = _current_summary_scalars(state)

    dirty_vids, touched_drvs, clock_inv = mark_dirty(dirty_roots, db, root_kind=root_kind)
    if clock_inv:
        _propagate_clocks(db, state)

    num_v = tg.num_vertices
    limit = max_iters if max_iters is not None else max(1000, 10 * max(1, num_v))

    # Min-heap keyed by (topo_level, vertex_id) for forward AT/slew propagation.
    heap: list[tuple[int, int]] = []
    in_queue: set[int] = set()
    affected: set[int] = set()

    def push(v: int) -> None:
        if 0 <= v < num_v and v not in in_queue:
            in_queue.add(v)
            heapq.heappush(heap, (int(tg.v_level[v]), v))

    for vid in dirty_vids:
        push(vid)

    iters = 0
    while heap:
        if iters >= limit:
            raise RuntimeError(
                f"[E_INC_MAX_ITERS] Incremental STA exceeded iteration guard ({limit})"
            )
        iters += 1
        _, u = heapq.heappop(heap)
        in_queue.discard(u)
        affected.add(u)

        # Recompute vertex u from all incoming arcs (unless primary/FF-launch root).
        if u not in dirty_vids:
            u_changed, _, _, _, _ = _recompute_vertex_from_in_arcs(u, db, state)
        else:
            # Always re-evaluate outgoing arcs of explicitly dirty roots!
            _recompute_vertex_from_in_arcs(u, db, state)
            u_changed = True

        if not u_changed:
            tg.dirty[u] = 0
            continue

        s_u_max = float(tg.slew_max[u])
        s_u_min = float(tg.slew_min[u])
        for aid in state.out_arcs[u]:
            if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                continue
            d_min, d_max, s_out_min, s_out_max = _eval_arc_delay_and_slew(
                db, state, aid, s_u_max, s_u_min
            )
            old_dmin = float(tg.arc_d_min[aid])
            old_dmax = float(tg.arc_d_max[aid])
            old_smin = state.arc_slew_min[aid]
            old_smax = state.arc_slew_max[aid]
            tg.arc_d_min[aid] = d_min
            tg.arc_d_max[aid] = d_max
            state.arc_slew_min[aid] = s_out_min
            state.arc_slew_max[aid] = s_out_max

            arc_changed = (
                abs(d_min - old_dmin) >= EPS_PS
                or abs(d_max - old_dmax) >= EPS_PS
                or abs(s_out_min - old_smin) >= EPS_PS
                or abs(s_out_max - old_smax) >= EPS_PS
            )
            if arc_changed or u_changed:
                push(int(tg.arc_v[aid]))
        tg.dirty[u] = 0

    summary = evaluate_endpoints_and_rt(db, state)
    metrics = DeltaMetrics(
        prev_wns_setup_ps=prev_wns_su,
        new_wns_setup_ps=summary.wns_setup_ps,
        delta_wns_setup_ps=_delta_val(summary.wns_setup_ps, prev_wns_su),
        prev_tns_setup_ps=prev_tns_su,
        new_tns_setup_ps=summary.tns_setup_ps,
        delta_tns_setup_ps=_delta_val(summary.tns_setup_ps, prev_tns_su),
        prev_wns_hold_ps=prev_wns_hd,
        new_wns_hold_ps=summary.wns_hold_ps,
        delta_wns_hold_ps=_delta_val(summary.wns_hold_ps, prev_wns_hd),
        prev_tns_hold_ps=prev_tns_hd,
        new_tns_hold_ps=summary.tns_hold_ps,
        delta_tns_hold_ps=_delta_val(summary.tns_hold_ps, prev_tns_hd),
        touched_drv_pins=touched_drvs,
        affected_vids=affected,
        iterations=iters,
        clock_invalidated=clock_inv,
    )
    return metrics, summary


__all__ = ["EPS_PS", "DeltaMetrics", "mark_dirty", "update", "update_local_levels"]
