"""Timing graph builder, Tarjan SCC loop cut, AT/RT/slack, CRPR, and exceptions.

Layer: L2 (engine)
Phase: P2
Blueprint: OECO-ARCH-001 Part III & Part IV-C — openeco/engine/timing_graph.py
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    ArcKind,
    CaseVal,
    DesignDB,
    Diag,
    DiagSeverity,
    ExcKind,
    InstFlags,
    NetFlags,
    PinDir,
    PinFlags,
)
from openeco.engine.delay_calc import (
    d2m_delay_ps,
    lookup_lib_lut,
    peri_receiver_slew_ps,
    reduce_net_pi,
    slew_norm,
    solve_ceff,
)


@dataclass
class CheckEndpoint:
    """Sequential or I/O timing check endpoint tracked by TimingGraphState."""

    data_vid: int
    clk_pin_id: int
    is_output_port: bool
    clk_id: int
    setup_time_ps: float = 0.0
    hold_time_ps: float = 0.0
    output_delay_late_ps: float = 0.0
    output_delay_early_ps: float = 0.0
    uncertainty_setup_ps: float = 0.0
    uncertainty_hold_ps: float = 0.0
    launch_clk_pin_id: int = INVALID_ID
    crpr_setup_ps: float = 0.0
    crpr_hold_ps: float = 0.0
    slack_setup_ps: float = math.inf
    slack_hold_ps: float = math.inf
    is_false_path: bool = False
    mcp_setup: int = 1
    mcp_hold: int = 0
    max_delay_override: float = math.nan
    min_delay_override: float = math.nan


@dataclass
class TimingGraphState:
    """Adjacency, arc metadata, and check endpoints built by build_graph()."""

    in_arcs: list[list[int]] = field(default_factory=list)
    out_arcs: list[list[int]] = field(default_factory=list)
    arc_lib_arc_id: list[int] = field(default_factory=list)
    arc_net_id: list[int] = field(default_factory=list)
    arc_slew_min: list[float] = field(default_factory=list)
    arc_slew_max: list[float] = field(default_factory=list)
    pred_max_arc: list[int] = field(default_factory=list)
    pred_min_arc: list[int] = field(default_factory=list)
    clk_at_min: dict[int, float] = field(default_factory=dict)
    clk_at_max: dict[int, float] = field(default_factory=dict)
    clk_root_of_pin: dict[int, int] = field(default_factory=dict)
    clk_parent_pin: dict[int, int] = field(default_factory=dict)
    endpoints: list[CheckEndpoint] = field(default_factory=list)
    loop_cuts: int = 0
    diags: list[Diag] = field(default_factory=list)


@dataclass
class TimingSummary:
    """Global STA summary returned by update_full()."""

    wns_setup_ps: float = math.inf
    tns_setup_ps: float = 0.0
    nvp_setup: int = 0
    wns_hold_ps: float = math.inf
    tns_hold_ps: float = 0.0
    nvp_hold: int = 0
    loop_cuts: int = 0
    diags: list[Diag] = field(default_factory=list)


@dataclass(frozen=True)
class PathStage:
    """Single stage entry inside an extracted timing path."""

    pin_id: int
    pin_name: str
    is_fall: bool
    arrival_ps: float
    slew_ps: float
    incr_delay_ps: float


@dataclass(frozen=True)
class TimingPath:
    """Extracted launch-to-capture path summary."""

    endpoint_vid: int
    path_type: str
    slack_ps: float
    crpr_ps: float
    stages: list[PathStage]


def vertex_id(pin_id: int, is_fall: int) -> int:
    """Dense vertex index: vertex = 2 * pin_id + is_fall (0=rise, 1=fall)."""
    return (pin_id << 1) | (is_fall & 1)


def _lib_slew_params(db: DesignDB, lib_pin_id: int) -> tuple[float, float, float]:
    lib = db.lib
    if lib_pin_id == INVALID_ID or lib_pin_id >= lib.num_pins:
        return 0.1, 0.9, 1.0
    cid = int(lib.pin_cell_id[lib_pin_id])
    lid = int(lib.cell_lib_id[cid]) if cid != INVALID_ID and cid < lib.num_cells else INVALID_ID
    if lid == INVALID_ID or lid >= lib.num_libs:
        return 0.1, 0.9, 1.0
    return (
        float(lib.lib_slew_thresh_lo[lid]),
        float(lib.lib_slew_thresh_hi[lid]),
        float(lib.lib_slew_derate[lid]),
    )


def _tarjan_sccs(
    num_v: int,
    out_arcs: list[list[int]],
    arc_v: np.ndarray,
    cut_mask: np.ndarray,
    arc_alive: np.ndarray,
) -> list[list[int]]:
    """Iterative Tarjan SCC algorithm returning all strongly connected components."""
    index_counter = 0
    indices = [-1] * num_v
    lowlink = [0] * num_v
    on_stack = [False] * num_v
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(num_v):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, pos = call_stack[-1]
            edges = out_arcs[u]
            if pos < len(edges):
                call_stack[-1] = (u, pos + 1)
                aid = edges[pos]
                if int(arc_alive[aid]) == 0 or int(cut_mask[aid]) == 1:
                    continue
                v = int(arc_v[aid])
                if indices[v] == -1:
                    indices[v] = index_counter
                    lowlink[v] = index_counter
                    index_counter += 1
                    tarjan_stack.append(v)
                    on_stack[v] = True
                    call_stack.append((v, 0))
                elif on_stack[v]:
                    lowlink[u] = min(lowlink[u], indices[v])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[u])
                if lowlink[u] == indices[u]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    if len(comp) > 1:
                        sccs.append(comp)
                    else:
                        # Detect self-loop
                        v0 = comp[0]
                        for aid in out_arcs[v0]:
                            if (
                                int(arc_alive[aid]) == 1
                                and int(cut_mask[aid]) == 0
                                and int(arc_v[aid]) == v0
                            ):
                                sccs.append(comp)
                                break
    return sccs


def _levelize(db: DesignDB, state: TimingGraphState) -> None:
    """Compute Kahn topological order and vertex levels skipping cut arcs."""
    tg = db.timing
    num_v = tg.num_vertices
    indeg = [0] * num_v
    for aid in range(tg.num_arcs):
        if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
            continue
        indeg[int(tg.arc_v[aid])] += 1

    queue: deque[int] = deque(v for v in range(num_v) if indeg[v] == 0)
    levels = [0] * num_v
    topo: list[int] = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        lu = levels[u]
        for aid in state.out_arcs[u]:
            if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                continue
            v = int(tg.arc_v[aid])
            if lu + 1 > levels[v]:
                levels[v] = lu + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    tg.v_level.clear()
    tg.v_level.extend(levels)
    tg.topo_order.clear()
    tg.topo_order.extend(topo)


def _match_exception(
    db: DesignDB,
    launch_pin: int,
    capture_pin: int,
    path_pins: set[int] | None = None,
) -> tuple[bool, int, int, float, float]:
    """Apply Page 6 exception precedence: F+Th+T > F+T > F+Th > Th+T > F/T/Th.

    Tie-breaks within the same priority tier by highest SDC order (later wins).
    Returns (is_false_path, mcp_setup, mcp_hold, min_delay_ps, max_delay_ps).
    """
    con = db.constraints
    best_false: tuple[int, int] | None = None
    best_mcp_su: tuple[int, int, int] | None = None
    best_mcp_hd: tuple[int, int, int] | None = None
    best_max: tuple[int, int, float] | None = None
    best_min: tuple[int, int, float] | None = None

    for eid in range(con.num_exceptions):
        if int(con.exc_alive[eid]) == 0:
            continue
        f_row = con.exc_from_csr.row(eid)
        th_row = con.exc_thru_csr.row(eid)
        t_row = con.exc_to_csr.row(eid)

        ok_f = f_row.size == 0 or (launch_pin in {int(x) for x in f_row})
        ok_t = t_row.size == 0 or (capture_pin in {int(x) for x in t_row})
        ok_th = th_row.size == 0 or (
            path_pins is not None and bool(path_pins.intersection({int(x) for x in th_row}))
        )
        if not (ok_f and ok_t and ok_th):
            continue

        prio = int(con.exc_priority[eid])
        order = int(con.exc_order[eid])
        kind = ExcKind(int(con.exc_kind[eid]))
        val = float(con.exc_value[eid])
        key = (prio, order)

        if kind == ExcKind.FALSE_PATH:
            if best_false is None or key > best_false:
                best_false = key
        elif kind == ExcKind.MULTICYCLE_SETUP:
            if best_mcp_su is None or key > best_mcp_su[:2]:
                best_mcp_su = (prio, order, int(val))
        elif kind == ExcKind.MULTICYCLE_HOLD:
            if best_mcp_hd is None or key > best_mcp_hd[:2]:
                best_mcp_hd = (prio, order, int(val))
        elif kind == ExcKind.MAX_DELAY:
            if best_max is None or key > best_max[:2]:
                best_max = (prio, order, val)
        elif kind == ExcKind.MIN_DELAY:
            if best_min is None or key > best_min[:2]:
                best_min = (prio, order, val)

    # Check if a higher-priority non-false exception overrides false_path.
    is_false = best_false is not None
    if is_false and best_false is not None:
        for other in (best_mcp_su, best_max, best_min):
            if other is not None and other[:2] > best_false:
                is_false = False
                break

    mcp_su = best_mcp_su[2] if best_mcp_su is not None else 1
    mcp_hd = best_mcp_hd[2] if best_mcp_hd is not None else 0
    min_d = best_min[2] if best_min is not None else math.nan
    max_d = best_max[2] if best_max is not None else math.nan
    return is_false, mcp_su, mcp_hd, min_d, max_d


def build_graph(db: DesignDB) -> TimingGraphState:
    """Build levelized timing graph (2 vertices per pin for R/F) and cut SCC loops."""
    nl = db.netlist
    lib = db.lib
    con = db.constraints
    tg = db.timing

    num_pins = nl.num_pins
    num_v = num_pins * 2
    state = TimingGraphState(
        in_arcs=[[] for _ in range(num_v)],
        out_arcs=[[] for _ in range(num_v)],
        pred_max_arc=[INVALID_ID] * num_v,
        pred_min_arc=[INVALID_ID] * num_v,
    )

    # Reset TimingGraph SoA arrays cleanly.
    tg.v_pin_id.clear()
    tg.v_is_fall.clear()
    tg.v_level.clear()
    tg.topo_order.clear()
    tg.at_max.clear()
    tg.at_min.clear()
    tg.rt_max.clear()
    tg.rt_min.clear()
    tg.slew_max.clear()
    tg.slew_min.clear()
    tg.ceff.clear()
    tg.crpr_parent.clear()
    tg.exc_tag.clear()
    tg.dirty.clear()

    tg.arc_u.clear()
    tg.arc_v.clear()
    tg.arc_kind.clear()
    tg.arc_d_min.clear()
    tg.arc_d_max.clear()
    tg.arc_delta_si.clear()
    tg.arc_cut_loop_mask.clear()
    tg.arc_exc_tag.clear()
    tg.arc_alive.clear()

    for pid in range(num_pins):
        for is_fall in (0, 1):
            tg.v_pin_id.append(pid)
            tg.v_is_fall.append(is_fall)
            tg.v_level.append(0)
            tg.at_max.append(math.nan)
            tg.at_min.append(math.nan)
            tg.rt_max.append(math.nan)
            tg.rt_min.append(math.nan)
            tg.slew_max.append(0.0)
            tg.slew_min.append(0.0)
            tg.ceff.append(0.0)
            tg.crpr_parent.append(INVALID_ID)
            tg.exc_tag.append(0)
            tg.dirty.append(1)

    def add_arc(
        u: int,
        v: int,
        kind: ArcKind,
        *,
        lib_arc_id: int = INVALID_ID,
        net_id: int = INVALID_ID,
    ) -> int:
        aid = tg.arc_u.append(u)
        tg.arc_v.append(v)
        tg.arc_kind.append(int(kind))
        tg.arc_d_min.append(0.0)
        tg.arc_d_max.append(0.0)
        tg.arc_delta_si.append(0.0)
        tg.arc_cut_loop_mask.append(0)
        tg.arc_exc_tag.append(0)
        tg.arc_alive.append(1)
        state.out_arcs[u].append(aid)
        state.in_arcs[v].append(aid)
        state.arc_lib_arc_id.append(lib_arc_id)
        state.arc_net_id.append(net_id)
        state.arc_slew_min.append(0.0)
        state.arc_slew_max.append(0.0)
        return aid

    # Map (inst_id, lib_pin_id) -> netlist pin_id for cell arc wiring.
    inst_lpin_to_pin: dict[tuple[int, int], int] = {}
    for pid in range(num_pins):
        if int(nl.pin_alive[pid]) == 0:
            continue
        iid = int(nl.pin_inst_id[pid])
        lpid = int(nl.pin_lib_pin_id[pid])
        if iid != INVALID_ID and lpid != INVALID_ID:
            inst_lpin_to_pin[(iid, lpid)] = pid

    # 1. Cell timing arcs (skipping sequential check arcs, which become endpoints).
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        cid = int(nl.inst_lib_cell_id[iid])
        if cid == INVALID_ID or cid >= lib.num_cells:
            continue
        is_seq = bool(int(nl.inst_flags[iid]) & int(InstFlags.SEQ))
        for pid in nl.inst_pin_csr.row(iid):
            to_pin = int(pid)
            if int(nl.pin_alive[to_pin]) == 0:
                continue
            to_lpid = int(nl.pin_lib_pin_id[to_pin])
            if to_lpid == INVALID_ID:
                continue
            for laid in lib.pin_arc_csr.row(to_lpid):
                laid_i = int(laid)
                if int(lib.arc_alive[laid_i]) == 0:
                    continue
                from_lpid = int(lib.arc_from_pin_id[laid_i])
                from_pin = inst_lpin_to_pin.get((iid, from_lpid), INVALID_ID)
                if from_pin == INVALID_ID:
                    continue
                # Respect set_case_analysis on source pin (prunes dead arcs).
                if from_pin < len(con.case_val) and int(con.case_val[from_pin]) != int(
                    CaseVal.UNSET
                ):
                    continue
                akind = ArcKind(int(lib.arc_kind[laid_i]))
                if akind != ArcKind.CELL:
                    continue
                # Skip self-loops and sequential output arcs (CK/RN/SN -> Q launch
                # pins are seeded from clock arrival, not combinational DAG edges).
                if from_pin == to_pin:
                    continue
                if is_seq:
                    continue
                sense = int(lib.arc_sense[laid_i])
                if sense == 1:  # positive_unate
                    pairs = ((0, 0), (1, 1))
                elif sense == 2:  # negative_unate
                    pairs = ((0, 1), (1, 0))
                else:  # non_unate or unknown
                    pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
                for rf_u, rf_v in pairs:
                    add_arc(
                        vertex_id(from_pin, rf_u),
                        vertex_id(to_pin, rf_v),
                        ArcKind.CELL,
                        lib_arc_id=laid_i,
                    )

    # 2. Net interconnect arcs (driver -> each alive load, R->R and F->F).
    for nid in range(nl.num_nets):
        if int(nl.net_alive[nid]) == 0:
            continue
        drv = int(nl.net_drv_pin_id[nid])
        if drv == INVALID_ID or int(nl.pin_alive[drv]) == 0:
            continue
        if int(nl.net_flags[nid]) & (int(NetFlags.TIED0) | int(NetFlags.TIED1)):
            continue
        for lp in nl.net_loads_csr.row(nid):
            lp_i = int(lp)
            if int(nl.pin_alive[lp_i]) == 0:
                continue
            for rf in (0, 1):
                add_arc(
                    vertex_id(drv, rf),
                    vertex_id(lp_i, rf),
                    ArcKind.NET,
                    net_id=nid,
                )

    # 3. Tarjan SCC loop detection and deterministic minimum-impact cutting.
    while True:
        sccs = _tarjan_sccs(
            num_v, state.out_arcs, tg.arc_v.data, tg.arc_cut_loop_mask.data, tg.arc_alive.data
        )
        if not sccs:
            break
        for comp in sccs:
            comp_set = set(comp)
            # Collect internal arcs inside this SCC; cut deterministically.
            candidates: list[tuple[int, int, int, int]] = []
            for u in comp:
                for aid in state.out_arcs[u]:
                    if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                        continue
                    v = int(tg.arc_v[aid])
                    if v in comp_set:
                        prefer_net = 0 if int(tg.arc_kind[aid]) == int(ArcKind.NET) else 1
                        candidates.append((prefer_net, u, v, aid))
            if not candidates:
                continue
            candidates.sort()
            cut_aid = candidates[0][3]
            tg.arc_cut_loop_mask[cut_aid] = 1
            state.loop_cuts += 1
            u_pin = int(tg.v_pin_id[int(tg.arc_u[cut_aid])])
            v_pin = int(tg.v_pin_id[int(tg.arc_v[cut_aid])])
            state.diags.append(
                Diag(
                    code="E_COMB_LOOP",
                    severity=DiagSeverity.ERROR,
                    message=(
                        f"Combinational loop cut deterministically at arc {cut_aid} "
                        f"({db.strings.lookup(int(nl.pin_name_str[u_pin]))} -> "
                        f"{db.strings.lookup(int(nl.pin_name_str[v_pin]))})"
                    ),
                    entity_kind="timing.arcs",
                    entity_id=cut_aid,
                )
            )

    # 4. Topological levelization.
    _levelize(db, state)

    # 5. Collect sequential check endpoints and output-port endpoints.
    default_clk_id = 0 if con.num_clocks > 0 else INVALID_ID
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        if not (int(nl.inst_flags[iid]) & int(InstFlags.SEQ)):
            continue
        ck_pin = INVALID_ID
        data_pins: list[int] = []
        for pid in nl.inst_pin_csr.row(iid):
            pid_i = int(pid)
            pdir = int(nl.pin_dir[pid_i])
            if pdir != int(PinDir.INPUT):
                continue
            lpid = int(nl.pin_lib_pin_id[pid_i])
            is_clk = bool(int(nl.pin_flags[pid_i]) & int(PinFlags.CLOCK)) or (
                lpid != INVALID_ID and bool(int(lib.pin_flags[lpid]) & int(PinFlags.CLOCK))
            )
            if is_clk:
                ck_pin = pid_i
            else:
                data_pins.append(pid_i)
        for dp in data_pins:
            for rf in (0, 1):
                state.endpoints.append(
                    CheckEndpoint(
                        data_vid=vertex_id(dp, rf),
                        clk_pin_id=ck_pin,
                        is_output_port=False,
                        clk_id=default_clk_id,
                    )
                )

    for oid in range(con.num_io_delays):
        if int(con.io_alive[oid]) == 0 or int(con.io_is_output[oid]) == 0:
            continue
        pid = int(con.io_pin_id[oid])
        cid = int(con.io_clk_id[oid])
        for rf in (0, 1):
            delay_late = float(con.io_fall_late[oid] if rf else con.io_rise_late[oid])
            delay_early = float(con.io_fall_early[oid] if rf else con.io_rise_early[oid])
            state.endpoints.append(
                CheckEndpoint(
                    data_vid=vertex_id(pid, rf),
                    clk_pin_id=INVALID_ID,
                    is_output_port=True,
                    clk_id=cid if cid != INVALID_ID else default_clk_id,
                    output_delay_late_ps=delay_late,
                    output_delay_early_ps=delay_early,
                )
            )
    return state


def _eval_arc_delay_and_slew(
    db: DesignDB,
    state: TimingGraphState,
    aid: int,
    s_in_max: float,
    s_in_min: float,
    *,
    miller_factor: float = 1.0,
    pi_cache: dict[tuple[int, bool], object] | None = None,
) -> tuple[float, float, float, float]:
    """Compute (d_min, d_max, s_out_min, s_out_max) for one timing arc."""
    tg = db.timing
    lib = db.lib
    nl = db.netlist
    akind = ArcKind(int(tg.arc_kind[aid]))

    if akind == ArcKind.CELL:
        laid = state.arc_lib_arc_id[aid]
        if laid == INVALID_ID or laid >= lib.num_arcs:
            return 0.0, 0.0, s_in_min, s_in_max
        v_vid = int(tg.arc_v[aid])
        is_fall = int(tg.v_is_fall[v_vid]) == 1
        d_lut = int(lib.arc_lut_fall_id[laid] if is_fall else lib.arc_lut_rise_id[laid])
        s_lut = int(lib.arc_slew_lut_fall_id[laid] if is_fall else lib.arc_slew_lut_rise_id[laid])
        to_pin = int(tg.v_pin_id[v_vid])
        net_id = int(nl.pin_net_id[to_pin])
        from_lpid = int(lib.arc_from_pin_id[laid])
        to_lpid = int(lib.arc_to_pin_id[laid])
        lo_src, hi_src, der_src = _lib_slew_params(db, from_lpid)
        lo_dst, hi_dst, _ = _lib_slew_params(db, to_lpid)

        s_eff_max = slew_norm(s_in_max, lo_src, hi_src, lo_dst, hi_dst, der_src)
        s_eff_min = slew_norm(s_in_min, lo_src, hi_src, lo_dst, hi_dst, der_src)

        if net_id != INVALID_ID:
            if pi_cache is not None and (net_id, is_fall) in pi_cache:
                pi = pi_cache[(net_id, is_fall)]
            else:
                pi = reduce_net_pi(
                    db=db, net_id=net_id, is_fall=is_fall, miller_factor=miller_factor
                )
                if pi_cache is not None:
                    pi_cache[(net_id, is_fall)] = pi
            res_max = solve_ceff(
                db, d_lut, s_lut, s_eff_max, pi, slew_lo=lo_dst, slew_hi=hi_dst  # type: ignore[arg-type]
            )
            res_min = solve_ceff(
                db, d_lut, s_lut, s_eff_min, pi, slew_lo=lo_dst, slew_hi=hi_dst  # type: ignore[arg-type]
            )
            tg.ceff[v_vid] = res_max.ceff_pf
            return (
                min(res_min.cell_delay_ps, res_max.cell_delay_ps),
                max(res_min.cell_delay_ps, res_max.cell_delay_ps),
                res_min.drv_slew_ps,
                res_max.drv_slew_ps,
            )

        d_max, _ = lookup_lib_lut(db, d_lut, s_eff_max, 0.0)
        d_min, _ = lookup_lib_lut(db, d_lut, s_eff_min, 0.0)
        s_max, _ = lookup_lib_lut(db, s_lut, s_eff_max, 0.0)
        s_min, _ = lookup_lib_lut(db, s_lut, s_eff_min, 0.0)
        return min(d_min, d_max), max(d_min, d_max), max(0.0, s_min), max(0.0, s_max)

    # Net arc: D2M wire delay + PERI/Bakoglu RSS slew (fast O(1) bypass when no RC).
    nid = state.arc_net_id[aid]
    if nid == INVALID_ID:
        return 0.0, 0.0, s_in_min, s_in_max
    rc_nid = int(nl.net_rc_net_id[nid])
    if rc_nid == INVALID_ID:
        return 0.0, 0.0, s_in_min, s_in_max
    is_ideal = bool(int(nl.net_flags[nid]) & int(NetFlags.IDEAL)) or (
        nid < len(db.constraints.ideal_net_mask)
        and int(db.constraints.ideal_net_mask[nid]) == 1
    )
    if is_ideal:
        return 0.0, 0.0, s_in_min, s_in_max

    v_vid = int(tg.arc_v[aid])
    is_fall = int(tg.v_is_fall[v_vid]) == 1
    lp = int(tg.v_pin_id[v_vid])
    pi = reduce_net_pi(nid, db, is_fall=is_fall, miller_factor=miller_factor, update_cache=False)
    m1 = pi.m1_by_pin.get(lp, 0.0)
    m2 = pi.m2_by_pin.get(lp, 0.0)
    wd = d2m_delay_ps(m1, m2)
    drv_pin_id = int(nl.net_drv_pin_id[nid])
    drv_lpid = int(nl.pin_lib_pin_id[drv_pin_id]) if drv_pin_id != INVALID_ID else INVALID_ID
    lo, hi, _ = _lib_slew_params(db, drv_lpid)
    s_max = peri_receiver_slew_ps(s_in_max, m1, m2, slew_lo=lo, slew_hi=hi)
    s_min = peri_receiver_slew_ps(s_in_min, m1, m2, slew_lo=lo, slew_hi=hi)
    return wd, wd, s_min, s_max


def _propagate_clocks(db: DesignDB, state: TimingGraphState) -> None:
    """Propagate clock trees from clk_src_pin to record CRPR common-pin tables."""
    con = db.constraints
    tg = db.timing
    state.clk_at_min.clear()
    state.clk_at_max.clear()
    state.clk_root_of_pin.clear()
    state.clk_parent_pin.clear()

    g_early = con.derate_clk_early
    g_late = con.derate_clk_late
    queue: deque[int] = deque()

    for cid in range(con.num_clocks):
        if int(con.clk_alive[cid]) == 0 or int(con.clk_is_virtual[cid]) == 1:
            continue
        src = int(con.clk_src_pin[cid])
        if src == INVALID_ID:
            continue
        edge = float(con.clk_edge_rise[cid])
        state.clk_at_min[src] = edge
        state.clk_at_max[src] = edge
        state.clk_root_of_pin[src] = src
        state.clk_parent_pin[src] = INVALID_ID
        queue.append(src)

    visited_clk: set[int] = set(state.clk_at_min)
    while queue:
        u_pin = queue.popleft()
        u_min = state.clk_at_min[u_pin]
        u_max = state.clk_at_max[u_pin]
        u_vid = vertex_id(u_pin, 0)
        for aid in state.out_arcs[u_vid]:
            if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                continue
            v_vid = int(tg.arc_v[aid])
            v_pin = int(tg.v_pin_id[v_vid])
            if v_pin in visited_clk:
                continue
            visited_clk.add(v_pin)
            d_min, d_max, _, _ = _eval_arc_delay_and_slew(db, state, aid, 0.0, 0.0)
            state.clk_at_min[v_pin] = u_min + d_min * g_early
            state.clk_at_max[v_pin] = u_max + d_max * g_late
            state.clk_root_of_pin[v_pin] = state.clk_root_of_pin[u_pin]
            state.clk_parent_pin[v_pin] = u_pin
            queue.append(v_pin)


def compute_crpr_ps(launch_clk_pin: int, capture_clk_pin: int, state: TimingGraphState) -> float:
    """Compute CRPR credit = |AT_clk,max(p_c) - AT_clk,min(p_c)| at lowest common clock pin."""
    if launch_clk_pin == INVALID_ID or capture_clk_pin == INVALID_ID:
        return 0.0
    if launch_clk_pin not in state.clk_at_max or capture_clk_pin not in state.clk_at_max:
        return 0.0

    ancestors: set[int] = set()
    cur = launch_clk_pin
    while cur != INVALID_ID and cur not in ancestors:
        ancestors.add(cur)
        cur = state.clk_parent_pin.get(cur, INVALID_ID)

    cur = capture_clk_pin
    visited: set[int] = set()
    while cur != INVALID_ID and cur not in visited:
        if cur in ancestors:
            return abs(state.clk_at_max[cur] - state.clk_at_min[cur])
        visited.add(cur)
        cur = state.clk_parent_pin.get(cur, INVALID_ID)
    return 0.0


def evaluate_endpoints_and_rt(db: DesignDB, state: TimingGraphState) -> TimingSummary:
    """Evaluate endpoint setup/hold checks with exceptions & CRPR, then back-prop RT."""
    con = db.constraints
    tg = db.timing
    num_v = tg.num_vertices
    summary = TimingSummary(loop_cuts=state.loop_cuts, diags=list(state.diags))

    # Clear required times before backward pass.
    tg.rt_max.data[:] = np.nan
    tg.rt_min.data[:] = np.nan

    # Map clock source pin -> ClockId so each endpoint uses its true clock period.
    src_pin_to_clk_id: dict[int, int] = {}
    for cid in range(con.num_clocks):
        if int(con.clk_alive[cid]) == 1 and int(con.clk_is_virtual[cid]) == 0:
            src_pin_to_clk_id[int(con.clk_src_pin[cid])] = cid

    for ep in state.endpoints:
        dv = ep.data_vid
        dp = int(tg.v_pin_id[dv])
        is_fall = int(tg.v_is_fall[dv]) == 1
        at_max = float(tg.at_max[dv])
        at_min = float(tg.at_min[dv])
        if not (math.isfinite(at_max) or math.isfinite(at_min)):
            continue

        # Assign true clock domain when reachable via propagated clock tree.
        if not ep.is_output_port and ep.clk_pin_id in state.clk_root_of_pin:
            root_pin = state.clk_root_of_pin[ep.clk_pin_id]
            if root_pin in src_pin_to_clk_id:
                ep.clk_id = src_pin_to_clk_id[root_pin]

        # Lookup library setup/hold constraint LUTs on sequential data endpoints.
        if not ep.is_output_port and dp < db.netlist.num_pins:
            dp_lpid = int(db.netlist.pin_lib_pin_id[dp])
            if dp_lpid != INVALID_ID and dp_lpid < db.lib.num_pins:
                d_slew_max = float(tg.slew_max[dv])
                d_slew_min = float(tg.slew_min[dv])
                ck_slew = 0.0
                for laid in db.lib.pin_arc_csr.row(dp_lpid):
                    li = int(laid)
                    ak = ArcKind(int(db.lib.arc_kind[li]))
                    if ak == ArcKind.SETUP:
                        lut_id = int(
                            db.lib.arc_lut_fall_id[li] if is_fall else db.lib.arc_lut_rise_id[li]
                        )
                        if lut_id != INVALID_ID:
                            val, _ = lookup_lib_lut(db, lut_id, d_slew_max, ck_slew)
                            ep.setup_time_ps = val
                    elif ak == ArcKind.HOLD:
                        lut_id = int(
                            db.lib.arc_lut_fall_id[li] if is_fall else db.lib.arc_lut_rise_id[li]
                        )
                        if lut_id != INVALID_ID:
                            val, _ = lookup_lib_lut(db, lut_id, d_slew_min, ck_slew)
                            ep.hold_time_ps = val

        # Trace launch pin (and its launch clock pin if sequential) for exceptions & CRPR.
        launch_pin = dp
        cur = dv
        seen: set[int] = set()
        while state.pred_max_arc[cur] != INVALID_ID and cur not in seen:
            seen.add(cur)
            cur = int(tg.arc_u[state.pred_max_arc[cur]])
            launch_pin = int(tg.v_pin_id[cur])

        if ep.launch_clk_pin_id == INVALID_ID and launch_pin < db.netlist.num_pins:
            l_inst = int(db.netlist.pin_inst_id[launch_pin])
            if l_inst != INVALID_ID and (int(db.netlist.inst_flags[l_inst]) & int(InstFlags.SEQ)):
                for p in db.netlist.inst_pin_csr.row(l_inst):
                    pi = int(p)
                    lp = int(db.netlist.pin_lib_pin_id[pi])
                    if (int(db.netlist.pin_flags[pi]) & int(PinFlags.CLOCK)) or (
                        lp != INVALID_ID and (int(db.lib.pin_flags[lp]) & int(PinFlags.CLOCK))
                    ):
                        ep.launch_clk_pin_id = pi
                        break

        if con.num_exceptions > 0:
            is_false, mcp_su, mcp_hd, min_d, max_d = _match_exception(db, launch_pin, dp)
        else:
            is_false, mcp_su, mcp_hd, min_d, max_d = (False, 1, 0, math.nan, math.nan)
        ep.is_false_path = is_false
        ep.mcp_setup = mcp_su
        ep.mcp_hold = mcp_hd
        ep.min_delay_override = min_d
        ep.max_delay_override = max_d
        if is_false:
            ep.slack_setup_ps = math.inf
            ep.slack_hold_ps = math.inf
            continue

        period = (
            float(con.clk_period[ep.clk_id])
            if ep.clk_id != INVALID_ID and ep.clk_id < con.num_clocks
            else math.nan
        )
        clk_min = state.clk_at_min.get(ep.clk_pin_id, 0.0)
        clk_max = state.clk_at_max.get(ep.clk_pin_id, 0.0)
        crpr = compute_crpr_ps(ep.launch_clk_pin_id, ep.clk_pin_id, state)
        ep.crpr_setup_ps = crpr
        ep.crpr_hold_ps = crpr

        # Setup required time & slack
        if math.isfinite(max_d):
            req_su = max_d
        elif math.isfinite(period):
            t_adj = period * ep.mcp_setup
            req_su = (
                clk_min + t_adj - ep.setup_time_ps - ep.output_delay_late_ps
                - ep.uncertainty_setup_ps + crpr
            )
        else:
            req_su = math.nan

        if math.isfinite(req_su) and math.isfinite(at_max):
            ep.slack_setup_ps = req_su - at_max
            cur_rt = float(tg.rt_max[dv])
            tg.rt_max[dv] = req_su if math.isnan(cur_rt) else min(cur_rt, req_su)
            if ep.slack_setup_ps < summary.wns_setup_ps:
                summary.wns_setup_ps = ep.slack_setup_ps
            if ep.slack_setup_ps < 0.0:
                summary.tns_setup_ps += ep.slack_setup_ps
                summary.nvp_setup += 1
        else:
            ep.slack_setup_ps = math.inf

        # Hold required time & slack
        if math.isfinite(min_d):
            req_hd = min_d
        elif math.isfinite(period):
            t_hd_adj = period * ep.mcp_hold
            req_hd = (
                clk_max + t_hd_adj + ep.hold_time_ps + ep.output_delay_early_ps
                + ep.uncertainty_hold_ps - crpr
            )
        else:
            req_hd = math.nan

        if math.isfinite(req_hd) and math.isfinite(at_min):
            ep.slack_hold_ps = at_min - req_hd
            cur_rt = float(tg.rt_min[dv])
            tg.rt_min[dv] = req_hd if math.isnan(cur_rt) else max(cur_rt, req_hd)
            if ep.slack_hold_ps < summary.wns_hold_ps:
                summary.wns_hold_ps = ep.slack_hold_ps
            if ep.slack_hold_ps < 0.0:
                summary.tns_hold_ps += ep.slack_hold_ps
                summary.nvp_hold += 1
        else:
            ep.slack_hold_ps = math.inf

    # Backward topological pass for RT_max and RT_min.
    g_early = con.derate_data_early
    g_late = con.derate_data_late
    topo = tg.topo_order.data
    for idx in range(int(topo.size) - 1, -1, -1):
        u = int(topo[idx])
        if u >= num_v:
            continue
        for aid in state.out_arcs[u]:
            if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                continue
            v = int(tg.arc_v[aid])
            d_si = float(tg.arc_delta_si[aid])
            rt_v_max = float(tg.rt_max[v])
            if math.isfinite(rt_v_max):
                cand = rt_v_max - (float(tg.arc_d_max[aid]) + d_si) * g_late
                cur = float(tg.rt_max[u])
                tg.rt_max[u] = cand if math.isnan(cur) else min(cur, cand)
            rt_v_min = float(tg.rt_min[v])
            if math.isfinite(rt_v_min):
                cand = rt_v_min - (float(tg.arc_d_min[aid]) + d_si) * g_early
                cur = float(tg.rt_min[u])
                tg.rt_min[u] = cand if math.isnan(cur) else max(cur, cand)

    return summary


def update_full(
    db: DesignDB,
    state: TimingGraphState | None = None,
    *,
    default_input_slew_ps: float = 0.0,
) -> tuple[TimingGraphState, TimingSummary]:
    """Run full clock + data topological STA propagation over OpenECO-DB."""
    if state is None:
        state = build_graph(db)

    nl = db.netlist
    lib = db.lib
    con = db.constraints
    tg = db.timing

    # Reset AT / slew / predecessor tracking (only primary inputs / FF Q get
    # default_input_slew_ps; internal vertices start at 0.0 so faster slews are
    # never artificially clamped upward!).
    tg.at_max.data[:] = np.nan
    tg.at_min.data[:] = np.nan
    tg.slew_max.data[:] = 0.0
    tg.slew_min.data[:] = 0.0
    state.pred_max_arc = [INVALID_ID] * tg.num_vertices
    state.pred_min_arc = [INVALID_ID] * tg.num_vertices

    # 1. Propagate clock trees first.
    _propagate_clocks(db, state)

    # 2. Seed primary input ports (from set_input_delay or 0.0).
    io_map_late: dict[tuple[int, int], float] = {}
    io_map_early: dict[tuple[int, int], float] = {}
    for oid in range(con.num_io_delays):
        if int(con.io_alive[oid]) == 0 or int(con.io_is_output[oid]) == 1:
            continue
        pid = int(con.io_pin_id[oid])
        io_map_late[(pid, 0)] = float(con.io_rise_late[oid])
        io_map_late[(pid, 1)] = float(con.io_fall_late[oid])
        io_map_early[(pid, 0)] = float(con.io_rise_early[oid])
        io_map_early[(pid, 1)] = float(con.io_fall_early[oid])

    for pid in range(nl.num_pins):
        if int(nl.pin_alive[pid]) == 0:
            continue
        if (int(nl.pin_flags[pid]) & int(PinFlags.PORT)) and int(nl.pin_dir[pid]) in (
            int(PinDir.INPUT),
            int(PinDir.INOUT),
        ):
            for rf in (0, 1):
                vid = vertex_id(pid, rf)
                tg.at_max[vid] = io_map_late.get((pid, rf), 0.0)
                tg.at_min[vid] = io_map_early.get((pid, rf), 0.0)
                tg.slew_max[vid] = default_input_slew_ps
                tg.slew_min[vid] = default_input_slew_ps

    # Seed sequential Q launch pins from clock arrival + CK->Q delay/slew LUTs.
    pi_cache_seq: dict[tuple[int, bool], object] = {}
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        if not (int(nl.inst_flags[iid]) & int(InstFlags.SEQ)):
            continue
        ck_pin = INVALID_ID
        ck_lpid = INVALID_ID
        out_pins: list[int] = []
        for pid in nl.inst_pin_csr.row(iid):
            pid_i = int(pid)
            lpid = int(nl.pin_lib_pin_id[pid_i])
            is_clk = bool(int(nl.pin_flags[pid_i]) & int(PinFlags.CLOCK)) or (
                lpid != INVALID_ID and bool(int(lib.pin_flags[lpid]) & int(PinFlags.CLOCK))
            )
            if int(nl.pin_dir[pid_i]) == int(PinDir.INPUT) and is_clk:
                ck_pin = pid_i
                ck_lpid = lpid
            elif int(nl.pin_dir[pid_i]) == int(PinDir.OUTPUT):
                out_pins.append(pid_i)
        ck_at_max = state.clk_at_max.get(ck_pin, 0.0)
        ck_at_min = state.clk_at_min.get(ck_pin, 0.0)
        for op in out_pins:
            op_lpid = int(nl.pin_lib_pin_id[op])
            op_net = int(nl.pin_net_id[op])
            # Find CK -> Q CELL arc in LibStore (if present).
            ck_q_arc = INVALID_ID
            if op_lpid != INVALID_ID and ck_lpid != INVALID_ID:
                for laid in lib.pin_arc_csr.row(op_lpid):
                    li = int(laid)
                    if (
                        int(lib.arc_kind[li]) == int(ArcKind.CELL)
                        and int(lib.arc_from_pin_id[li]) == ck_lpid
                    ):
                        ck_q_arc = li
                        break
            for rf in (0, 1):
                vid = vertex_id(op, rf)
                is_fall = rf == 1
                if ck_q_arc != INVALID_ID and op_net != INVALID_ID:
                    d_lut = int(
                        lib.arc_lut_fall_id[ck_q_arc]
                        if is_fall
                        else lib.arc_lut_rise_id[ck_q_arc]
                    )
                    s_lut = int(
                        lib.arc_slew_lut_fall_id[ck_q_arc]
                        if is_fall
                        else lib.arc_slew_lut_rise_id[ck_q_arc]
                    )
                    if (op_net, is_fall) in pi_cache_seq:
                        pi = pi_cache_seq[(op_net, is_fall)]
                    else:
                        pi = reduce_net_pi(db=db, net_id=op_net, is_fall=is_fall)
                        pi_cache_seq[(op_net, is_fall)] = pi
                    lo_dst, hi_dst, _ = _lib_slew_params(db, op_lpid)
                    res = solve_ceff(
                        db, d_lut, s_lut, 0.0, pi, slew_lo=lo_dst, slew_hi=hi_dst  # type: ignore[arg-type]
                    )
                    tg.at_max[vid] = ck_at_max + res.cell_delay_ps
                    tg.at_min[vid] = ck_at_min + res.cell_delay_ps
                    tg.slew_max[vid] = res.drv_slew_ps
                    tg.slew_min[vid] = res.drv_slew_ps
                else:
                    tg.at_max[vid] = ck_at_max
                    tg.at_min[vid] = ck_at_min

    # 3. Forward topological propagation of AT and slew.
    g_early = con.derate_data_early
    g_late = con.derate_data_late
    pi_cache: dict[tuple[int, bool], object] = {}
    for v in tg.topo_order.data:
        u = int(v)
        at_u_max = float(tg.at_max[u])
        at_u_min = float(tg.at_min[u])
        if not (math.isfinite(at_u_max) or math.isfinite(at_u_min)):
            continue
        s_u_max = float(tg.slew_max[u])
        s_u_min = float(tg.slew_min[u])
        for aid in state.out_arcs[u]:
            if int(tg.arc_alive[aid]) == 0 or int(tg.arc_cut_loop_mask[aid]) == 1:
                continue
            d_min, d_max, s_out_min, s_out_max = _eval_arc_delay_and_slew(
                db, state, aid, s_u_max, s_u_min, pi_cache=pi_cache
            )
            tg.arc_d_min[aid] = d_min
            tg.arc_d_max[aid] = d_max
            state.arc_slew_min[aid] = s_out_min
            state.arc_slew_max[aid] = s_out_max
            d_si = float(tg.arc_delta_si[aid])
            nxt = int(tg.arc_v[aid])

            if math.isfinite(at_u_max):
                cand_max = at_u_max + (d_max + d_si) * g_late
                cur_max = float(tg.at_max[nxt])
                if math.isnan(cur_max) or cand_max > cur_max:
                    tg.at_max[nxt] = cand_max
                    tg.slew_max[nxt] = max(s_out_max, float(tg.slew_max[nxt]))
                    state.pred_max_arc[nxt] = aid
            if math.isfinite(at_u_min):
                cand_min = at_u_min + (d_min + d_si) * g_early
                cur_min = float(tg.at_min[nxt])
                if math.isnan(cur_min) or cand_min < cur_min:
                    tg.at_min[nxt] = cand_min
                    tg.slew_min[nxt] = s_out_min
                    state.pred_min_arc[nxt] = aid

    tg.dirty.data[:] = 0
    summary = evaluate_endpoints_and_rt(db, state)
    return state, summary


def extract_path(
    endpoint_vid: int,
    db: DesignDB,
    state: TimingGraphState,
    *,
    path_type: str = "setup",
) -> TimingPath:
    """Walk predecessor pointers backward from endpoint_vid to launch pin."""
    tg = db.timing
    nl = db.netlist
    preds = state.pred_max_arc if path_type == "setup" else state.pred_min_arc
    at_arr = tg.at_max if path_type == "setup" else tg.at_min
    slew_arr = tg.slew_max if path_type == "setup" else tg.slew_min

    stages_rev: list[PathStage] = []
    cur = endpoint_vid
    visited: set[int] = set()
    while cur != INVALID_ID and cur not in visited:
        visited.add(cur)
        pin_id = int(tg.v_pin_id[cur])
        aid = preds[cur]
        incr = (
            float(tg.arc_d_max[aid] if path_type == "setup" else tg.arc_d_min[aid])
            if aid != INVALID_ID
            else 0.0
        )
        stages_rev.append(
            PathStage(
                pin_id=pin_id,
                pin_name=db.strings.lookup(int(nl.pin_name_str[pin_id])),
                is_fall=bool(int(tg.v_is_fall[cur])),
                arrival_ps=float(at_arr[cur]),
                slew_ps=float(slew_arr[cur]),
                incr_delay_ps=incr,
            )
        )
        cur = int(tg.arc_u[aid]) if aid != INVALID_ID else INVALID_ID

    stages_rev.reverse()
    slack = math.inf
    crpr = 0.0
    for ep in state.endpoints:
        if ep.data_vid == endpoint_vid:
            slack = ep.slack_setup_ps if path_type == "setup" else ep.slack_hold_ps
            crpr = ep.crpr_setup_ps if path_type == "setup" else ep.crpr_hold_ps
            break
    return TimingPath(
        endpoint_vid=endpoint_vid,
        path_type=path_type,
        slack_ps=slack,
        crpr_ps=crpr,
        stages=stages_rev,
    )


__all__ = [
    "CheckEndpoint",
    "PathStage",
    "TimingGraphState",
    "TimingPath",
    "TimingSummary",
    "build_graph",
    "compute_crpr_ps",
    "evaluate_endpoints_and_rt",
    "extract_path",
    "update_full",
    "vertex_id",
]
