"""NLDM 2D lookup, O'Brien-Savarino pi-model, iterative Ceff, and D2M/PERI.

Layer: L2 (engine)
Phase: P2
Blueprint: OECO-ARCH-001 Part III & Part IV-C — openeco/engine/delay_calc.py

Unit invariant:
- Canonical internal units are ps, pF, kOhm, V, nW, um, um^2.
- Dimensional identity: 1 kOhm * 1 pF = 1 ns = 1000.0 ps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    DesignDB,
    Diag,
    DiagSeverity,
    NetFlags,
    PinFlags,
    RcMode,
)

# 1 kOhm * 1 pF = 1e3 Ohm * 1e-12 F = 1e-9 s = 1000 ps.
KOHM_PF_TO_PS: Final[float] = 1000.0
LN2: Final[float] = math.log(2.0)


@dataclass(frozen=True)
class PiModel:
    """Driving-point pi-model and RC tree moments for one net."""

    c1_pf: float
    r_pi_kohm: float
    c2_pf: float
    total_cap_pf: float
    lumped_fallback: bool
    m1_by_pin: dict[int, float] = field(default_factory=dict)  # negative Elmore (kOhm*pF)
    m2_by_pin: dict[int, float] = field(default_factory=dict)  # 2nd moment ((kOhm*pF)^2)
    diags: list[Diag] = field(default_factory=list)


@dataclass(frozen=True)
class CeffResult:
    """Result of Dartu-Menezes-Pileggi iterative effective capacitance solve."""

    ceff_pf: float
    cell_delay_ps: float
    drv_slew_ps: float
    iterations: int
    converged: bool
    extrapolated: bool


@dataclass(frozen=True)
class StageDelay:
    """Stage evaluation output for one net (driver cell arc + wire/receivers)."""

    net_id: int
    rc_mode: RcMode
    ceff_rise_pf: float
    ceff_fall_pf: float
    total_cap_rise_pf: float
    total_cap_fall_pf: float
    drv_delay_rise_ps: float
    drv_delay_fall_ps: float
    drv_slew_rise_ps: float
    drv_slew_fall_ps: float
    wire_delay_ps: dict[int, float]
    rcv_slew_rise_ps: dict[int, float]
    rcv_slew_fall_ps: dict[int, float]
    lut_extrapolated: bool
    diags: list[Diag] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Slew Trip-Point Normalization (Page 6 Eq. 2)
# ---------------------------------------------------------------------------


def slew_norm(
    s_raw: float,
    lo_src: float,
    hi_src: float,
    lo_dst: float,
    hi_dst: float,
    derate: float = 1.0,
) -> float:
    """Normalize slew between library trip-point conventions (e.g. 10/90 <-> 20/80)."""
    span_src = hi_src - lo_src
    span_dst = hi_dst - lo_dst
    if span_src <= 0.0 or span_dst <= 0.0:
        raise ValueError(
            f"Invalid slew thresholds: src=({lo_src}, {hi_src}), dst=({lo_dst}, {hi_dst})"
        )
    return float(s_raw) * (span_dst / span_src) * float(derate)


# ---------------------------------------------------------------------------
# 1D / 2D NLDM Bilinear Interpolation (Page 6 Eq. 1)
# ---------------------------------------------------------------------------


def _interp_1d(idx: np.ndarray, vals: np.ndarray, x: float) -> tuple[float, bool]:
    n = int(idx.size)
    if n == 0 or vals.size == 0:
        return 0.0, False
    if n == 1 or vals.size == 1:
        return float(vals[0]), False
    extrap = x < float(idx[0]) or x > float(idx[-1])
    pos = int(np.searchsorted(idx, x, side="right")) - 1
    i = max(0, min(n - 2, pos))
    x0 = float(idx[i])
    x1 = float(idx[i + 1])
    dx = x1 - x0
    t = 0.0 if dx == 0.0 else (x - x0) / dx
    return (1.0 - t) * float(vals[i]) + t * float(vals[i + 1]), extrap


def interp_2d(
    idx1: np.ndarray,
    idx2: np.ndarray,
    vals: np.ndarray,
    x: float,
    y: float,
) -> tuple[float, bool]:
    """Evaluate 2D (or 1D/0D) NLDM LUT with bilinear interpolation/extrapolation.

    Preserves negative values (e.g. setup/hold constraint tables).
    Returns (value, extrapolated_flag).
    """
    n1 = int(idx1.size)
    n2 = int(idx2.size)
    if vals.size == 0:
        return 0.0, False
    if n2 == 0:
        return _interp_1d(idx1, vals, x)
    if n1 == 0:
        return _interp_1d(idx2, vals, y)
    if n1 == 1 and n2 == 1:
        return float(vals[0]), False

    grid = vals.reshape((n1, n2))
    if n1 == 1:
        return _interp_1d(idx2, grid[0], y)
    if n2 == 1:
        return _interp_1d(idx1, grid[:, 0], x)

    extrap_x = x < float(idx1[0]) or x > float(idx1[-1])
    extrap_y = y < float(idx2[0]) or y > float(idx2[-1])

    px = int(np.searchsorted(idx1, x, side="right")) - 1
    py = int(np.searchsorted(idx2, y, side="right")) - 1
    i = max(0, min(n1 - 2, px))
    j = max(0, min(n2 - 2, py))

    x0 = float(idx1[i])
    x1 = float(idx1[i + 1])
    y0 = float(idx2[j])
    y1 = float(idx2[j + 1])
    t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
    u = 0.0 if y1 == y0 else (y - y0) / (y1 - y0)

    f00 = float(grid[i, j])
    f10 = float(grid[i + 1, j])
    f01 = float(grid[i, j + 1])
    f11 = float(grid[i + 1, j + 1])
    val = (
        (1.0 - t) * (1.0 - u) * f00
        + t * (1.0 - u) * f10
        + (1.0 - t) * u * f01
        + t * u * f11
    )
    return float(val), (extrap_x or extrap_y)


def lookup_lib_lut(db: DesignDB, lut_id: int, s_in_ps: float, load_pf: float) -> tuple[float, bool]:
    """Evaluate a compiled LibStore NLDM LUT by ID."""
    if lut_id == INVALID_ID or lut_id >= db.lib.num_luts:
        return 0.0, False
    lib = db.lib
    idx1 = lib.lut_idx1_csr.row(lut_id)
    idx2 = lib.lut_idx2_csr.row(lut_id)
    vals = lib.lut_vals_csr.row(lut_id)
    return interp_2d(idx1, idx2, vals, s_in_ps, load_pf)


# ---------------------------------------------------------------------------
# O'Brien-Savarino pi-Model & Elmore/D2M Moments (Page 6 Eq. 3 & 4)
# ---------------------------------------------------------------------------


def _pin_load_cap_pf(db: DesignDB, pin_id: int, *, is_fall: bool | None = None) -> float:
    """Return input pin capacitance in pF (rise, fall, or worst max(r, f))."""
    nl = db.netlist
    if pin_id == INVALID_ID or pin_id >= nl.num_pins:
        return 0.0
    lpid = int(nl.pin_lib_pin_id[pin_id])
    if lpid == INVALID_ID or lpid >= db.lib.num_pins:
        return 0.0
    cr = float(db.lib.pin_cap_rise[lpid])
    cf = float(db.lib.pin_cap_fall[lpid])
    if is_fall is None:
        return max(cr, cf)
    return cf if is_fall else cr


def reduce_net_pi(
    net_id: int,
    db: DesignDB,
    *,
    is_fall: bool | None = None,
    miller_factor: float = 1.0,
    update_cache: bool = True,
) -> PiModel:
    """Compute O'Brien-Savarino pi-model (C1, R_pi, C2) and Elmore (m1, m2) moments.

    Gracefully collapses to lumped Ctotal = y1 when moments are degenerate
    (y3 <= 0, y2 >= 0, C1 < 0, C2 < 0, R_pi <= 0, or non-finite).
    """
    nl = db.netlist
    par = db.parasitics
    diags: list[Diag] = []

    if net_id == INVALID_ID or net_id >= nl.num_nets:
        return PiModel(0.0, 0.0, 0.0, 0.0, True, {}, {}, diags)

    # Ideal network -> zero wire delay and zero cap.
    if (int(nl.net_flags[net_id]) & int(NetFlags.IDEAL)) or (
        net_id < len(db.constraints.ideal_net_mask)
        and int(db.constraints.ideal_net_mask[net_id]) == 1
    ):
        return PiModel(0.0, 0.0, 0.0, 0.0, True, {}, {}, diags)

    loads = [int(p) for p in nl.net_loads_csr.row(net_id) if int(nl.pin_alive[int(p)]) == 1]
    rc_nid = int(nl.net_rc_net_id[net_id])
    mode = RcMode(int(par.net_rc_mode[rc_nid])) if rc_nid != INVALID_ID else RcMode.ZERO

    if rc_nid == INVALID_ID or mode in (RcMode.NONE, RcMode.ZERO, RcMode.EST):
        # Lumped receiver pin capacitance (+ cached wire cap if EST).
        pin_cap_sum = sum(_pin_load_cap_pf(db, p, is_fall=is_fall) for p in loads)
        wire_cap = (
            float(par.total_cap[rc_nid])
            if (rc_nid != INVALID_ID and mode == RcMode.EST)
            else 0.0
        )
        tot = pin_cap_sum + wire_cap
        if rc_nid != INVALID_ID and update_cache and mode == RcMode.ZERO:
            par.pi_c1[rc_nid] = tot
            par.pi_r[rc_nid] = 0.0
            par.pi_c2[rc_nid] = 0.0
            par.total_cap[rc_nid] = tot
        return PiModel(tot, 0.0, 0.0, tot, True, {p: 0.0 for p in loads}, {p: 0.0 for p in loads})

    # SPEF RC tree reduction
    nodes = [int(x) for x in par.net_node_csr.row(rc_nid)]
    res_ids = [int(x) for x in par.net_res_csr.row(rc_nid)]
    ccap_ids = [int(x) for x in par.net_ccap_csr.row(rc_nid)]

    if not nodes:
        tot = sum(_pin_load_cap_pf(db, p, is_fall=is_fall) for p in loads)
        return PiModel(tot, 0.0, 0.0, tot, True, {p: 0.0 for p in loads}, {p: 0.0 for p in loads})

    node_set = set(nodes)
    # Build node capacitance including grounded cap, load pin cap, and coupling cap.
    node_cap: dict[int, float] = {nid: max(0.0, float(par.node_gcap[nid])) for nid in nodes}
    for nid in nodes:
        pid = int(par.node_pin_id[nid])
        if pid != INVALID_ID and pid != int(nl.net_drv_pin_id[net_id]):
            node_cap[nid] += _pin_load_cap_pf(db, pid, is_fall=is_fall)

    if miller_factor != 0.0:
        for cid in ccap_ids:
            u = int(par.ccap_u[cid])
            v = int(par.ccap_v[cid])
            c_eff = miller_factor * max(0.0, float(par.ccap_pf[cid]))
            if u in node_set:
                node_cap[u] += c_eff
            if v in node_set:
                node_cap[v] += c_eff

    # Build undirected adjacency list; select driver node as root.
    adj: dict[int, list[tuple[int, float]]] = {nid: [] for nid in nodes}
    for rid in res_ids:
        u = int(par.res_u[rid])
        v = int(par.res_v[rid])
        r = max(0.0, float(par.res_kohm[rid]))
        if u in node_set and v in node_set and u != v:
            adj[u].append((v, r))
            adj[v].append((u, r))

    drv_pin = int(nl.net_drv_pin_id[net_id])
    root = nodes[0]
    for nid in nodes:
        if int(par.node_pin_id[nid]) == drv_pin:
            root = nid
            break

    # Build spanning tree rooted at `root` (handles small RC loops safely).
    parent: dict[int, int] = {root: INVALID_ID}
    parent_r: dict[int, float] = {root: 0.0}
    children: dict[int, list[tuple[int, float]]] = {nid: [] for nid in nodes}
    order: list[int] = [root]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        for v, r in adj[u]:
            if v not in parent:
                parent[v] = u
                parent_r[v] = r
                children[u].append((v, r))
                order.append(v)

    # Bottom-up pass: O'Brien-Savarino admittance moments (y1, y2, y3) & downstream C.
    y1: dict[int, float] = {}
    y2: dict[int, float] = {}
    y3: dict[int, float] = {}
    c_down: dict[int, float] = {}
    for u in reversed(order):
        a1 = node_cap[u]
        a2 = 0.0
        a3 = 0.0
        cd = node_cap[u]
        for v, r in children[u]:
            v1, v2, v3 = y1[v], y2[v], y3[v]
            # Branch admittance through series resistor r: Y_v / (1 + r * Y_v)
            a1 += v1
            a2 += v2 - r * v1 * v1
            a3 += v3 - 2.0 * r * v1 * v2 + r * r * v1 * v1 * v1
            cd += c_down[v]
        y1[u] = a1
        y2[u] = a2
        y3[u] = a3
        c_down[u] = cd

    # Also account for any disconnected RC island cap in total_cap.
    island_cap = sum(node_cap[nid] for nid in nodes if nid not in parent)
    tot_y1 = y1[root] + island_cap

    # Top-down pass for 1st Elmore moment m1 (negative delay in kOhm*pF).
    m1: dict[int, float] = {root: 0.0}
    for u in order:
        for v, r in children[u]:
            m1[v] = m1[u] - r * c_down[v]

    # Bottom-up pass for weighted downstream charge Q_down = sum_{w in T_u} c_w * (-m1[w]).
    q_down: dict[int, float] = {}
    for u in reversed(order):
        q = node_cap[u] * (-m1[u])
        for v, _ in children[u]:
            q += q_down[v]
        q_down[u] = q

    # Top-down pass for 2nd impulse moment m2 (in (kOhm*pF)^2).
    m2: dict[int, float] = {root: 0.0}
    for u in order:
        for v, r in children[u]:
            m2[v] = m2[u] + r * q_down[v]

    m1_by_pin: dict[int, float] = {}
    m2_by_pin: dict[int, float] = {}
    for nid in order:
        pid = int(par.node_pin_id[nid])
        if pid != INVALID_ID:
            m1_by_pin[pid] = m1[nid]
            m2_by_pin[pid] = m2[nid]
    for p in loads:
        m1_by_pin.setdefault(p, 0.0)
        m2_by_pin.setdefault(p, 0.0)

    # O'Brien-Savarino reduction with strict numerical guard.
    ry1, ry2, ry3 = y1[root], y2[root], y3[root]
    lumped = False
    if (
        not (math.isfinite(ry1) and math.isfinite(ry2) and math.isfinite(ry3))
        or ry3 <= 0.0
        or ry2 >= 0.0
    ):
        lumped = True
    else:
        c2 = (ry2 * ry2) / ry3
        c1 = ry1 - c2
        r_pi = -(ry3 * ry3) / (ry2 * ry2 * ry2)
        if (
            not (math.isfinite(c1) and math.isfinite(c2) and math.isfinite(r_pi))
            or c1 < 0.0
            or c2 < 0.0
            or r_pi <= 0.0
        ):
            lumped = True

    if lumped:
        c1_out = max(0.0, tot_y1)
        r_out = 0.0
        c2_out = 0.0
        if len(res_ids) > 0 and ry2 != 0.0:
            diags.append(
                Diag(
                    code="W_PI_LUMPED_FALLBACK",
                    severity=DiagSeverity.WARNING,
                    message=(
                        f"Net {net_id} pi-model moments degenerate "
                        f"(y1={ry1:.3e}, y2={ry2:.3e}, y3={ry3:.3e}); collapsed to lumped Ctotal"
                    ),
                    entity_kind="netlist.nets",
                    entity_id=net_id,
                )
            )
    else:
        c1_out = c1 + island_cap
        r_out = r_pi
        c2_out = c2

    if update_cache:
        par.pi_c1[rc_nid] = c1_out
        par.pi_r[rc_nid] = r_out
        par.pi_c2[rc_nid] = c2_out
        par.total_cap[rc_nid] = max(0.0, tot_y1)

    return PiModel(
        c1_pf=c1_out,
        r_pi_kohm=r_out,
        c2_pf=c2_out,
        total_cap_pf=max(0.0, tot_y1),
        lumped_fallback=lumped,
        m1_by_pin=m1_by_pin,
        m2_by_pin=m2_by_pin,
        diags=diags,
    )


def d2m_delay_ps(m1: float, m2: float) -> float:
    """Compute D2M wire delay in ps from 1st/2nd moments (kOhm*pF units)."""
    if m1 == 0.0:
        return 0.0
    if m2 <= 0.0 or not math.isfinite(m2):
        return LN2 * abs(m1) * KOHM_PF_TO_PS
    return LN2 * ((m1 * m1) / math.sqrt(m2)) * KOHM_PF_TO_PS


def peri_receiver_slew_ps(
    s_drv_ps: float,
    m1: float,
    m2: float,
    *,
    slew_lo: float = 0.1,
    slew_hi: float = 0.9,
) -> float:
    """Compute PERI/Bakoglu RSS receiver slew in ps."""
    variance = 2.0 * m2 - m1 * m1
    if variance <= 0.0 or not math.isfinite(variance):
        return max(0.0, s_drv_ps)
    ratio = (1.0 - slew_lo) / max(1e-9, 1.0 - slew_hi)
    s_step_ps = math.log(max(1.0, ratio)) * math.sqrt(variance) * KOHM_PF_TO_PS
    return math.hypot(max(0.0, s_drv_ps), s_step_ps)


# ---------------------------------------------------------------------------
# Iterative Effective Capacitance Ceff Solver (Page 6 Eq. 5)
# ---------------------------------------------------------------------------


def _shielding_eta(x: float) -> float:
    """Charge-transfer shielding factor eta(x) = 1 - (1 - exp(-x)) / x."""
    if x <= 0.0:
        return 0.0
    if x < 1e-5:
        # Stable Taylor series: x/2 - x^2/6 + x^3/24
        return 0.5 * x - (x * x) / 6.0 + (x * x * x) / 24.0
    if x > 700.0:
        return 1.0 - 1.0 / x
    return 1.0 - (1.0 - math.exp(-x)) / x


def solve_ceff(
    db: DesignDB,
    delay_lut_id: int,
    slew_lut_id: int,
    s_in_ps: float,
    pi: PiModel,
    *,
    slew_lo: float = 0.1,
    slew_hi: float = 0.9,
    max_iters: int = 8,
    rel_tol: float = 1e-3,
) -> CeffResult:
    """Solve Dartu-Menezes-Pileggi effective capacitance C_eff in [C1, C1 + C2]."""
    c_min = max(0.0, pi.c1_pf)
    c_max = max(c_min, pi.c1_pf + pi.c2_pf)

    # Bypass iteration if purely capacitive / lumped.
    if pi.lumped_fallback or pi.r_pi_kohm <= 0.0 or pi.c2_pf <= 0.0:
        d_ps, ex_d = lookup_lib_lut(db, delay_lut_id, s_in_ps, c_max)
        s_ps, ex_s = lookup_lib_lut(db, slew_lut_id, s_in_ps, c_max)
        return CeffResult(
            ceff_pf=c_max,
            cell_delay_ps=d_ps,
            drv_slew_ps=max(0.0, s_ps),
            iterations=1,
            converged=True,
            extrapolated=(ex_d or ex_s),
        )

    tau_ps = pi.r_pi_kohm * pi.c2_pf * KOHM_PF_TO_PS
    span = max(1e-6, slew_hi - slew_lo)

    c_eff = c_max
    prev_delta = 0.0
    d_ps = 0.0
    s_ps = 0.0
    extrap = False
    converged = False
    iters = 0

    for it in range(1, max_iters + 1):
        iters = it
        d_ps, ex_d = lookup_lib_lut(db, delay_lut_id, s_in_ps, c_eff)
        s_ps, ex_s = lookup_lib_lut(db, slew_lut_id, s_in_ps, c_eff)
        s_ps = max(0.0, s_ps)
        extrap = extrap or ex_d or ex_s

        # Driver effective ramp time t_D in ps.
        t_ramp = s_ps / span if s_ps > 0.0 else 0.0
        t_d = max(t_ramp, d_ps, 1e-6)
        x = t_d / tau_ps
        eta = _shielding_eta(x)
        c_target = min(c_max, max(c_min, c_min + pi.c2_pf * eta))

        delta = c_target - c_eff
        denom = max(c_eff, 1e-15)
        if abs(delta) / denom < rel_tol:
            c_eff = c_target
            d_ps, ex_d = lookup_lib_lut(db, delay_lut_id, s_in_ps, c_eff)
            s_ps, ex_s = lookup_lib_lut(db, slew_lut_id, s_in_ps, c_eff)
            s_ps = max(0.0, s_ps)
            extrap = extrap or ex_d or ex_s
            converged = True
            break

        # Damp oscillations if step changes sign.
        if it > 1 and delta * prev_delta < 0.0:
            c_eff = 0.5 * (c_eff + c_target)
        else:
            c_eff = c_target
        prev_delta = delta

    return CeffResult(
        ceff_pf=c_eff,
        cell_delay_ps=d_ps,
        drv_slew_ps=s_ps,
        iterations=iters,
        converged=converged,
        extrapolated=extrap,
    )


# ---------------------------------------------------------------------------
# Stage Evaluator (Driver Cell + Wire D2M + Receiver PERI Slew)
# ---------------------------------------------------------------------------


def _find_driver_arc_luts(
    db: DesignDB, drv_pin_id: int
) -> tuple[int, int, int, int, float, float, float]:
    """Return (d_lut_r, d_lut_f, s_lut_r, s_lut_f, slew_lo, slew_hi, derate) for driver pin."""
    nl = db.netlist
    lib = db.lib
    if drv_pin_id == INVALID_ID or drv_pin_id >= nl.num_pins:
        return (INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, 0.1, 0.9, 1.0)
    lpid = int(nl.pin_lib_pin_id[drv_pin_id])
    if lpid == INVALID_ID or lpid >= lib.num_pins:
        return (INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, 0.1, 0.9, 1.0)
    cid = int(lib.pin_cell_id[lpid])
    lid = int(lib.cell_lib_id[cid]) if cid != INVALID_ID and cid < lib.num_cells else INVALID_ID
    lo = float(lib.lib_slew_thresh_lo[lid]) if lid != INVALID_ID and lid < lib.num_libs else 0.1
    hi = float(lib.lib_slew_thresh_hi[lid]) if lid != INVALID_ID and lid < lib.num_libs else 0.9
    der = float(lib.lib_slew_derate[lid]) if lid != INVALID_ID and lid < lib.num_libs else 1.0

    arcs = lib.pin_arc_csr.row(lpid)
    if arcs.size == 0:
        return (INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, lo, hi, der)
    aid = int(arcs[0])
    return (
        int(lib.arc_lut_rise_id[aid]),
        int(lib.arc_lut_fall_id[aid]),
        int(lib.arc_slew_lut_rise_id[aid]),
        int(lib.arc_slew_lut_fall_id[aid]),
        lo,
        hi,
        der,
    )


def eval_stage(
    net_id: int,
    db: DesignDB,
    *,
    s_in_rise_ps: float = 0.0,
    s_in_fall_ps: float = 0.0,
    miller_factor: float = 1.0,
    update_cache: bool = True,
) -> StageDelay:
    """Evaluate driver cell stage delay, Ceff, wire D2M delays, and receiver slews."""
    nl = db.netlist
    par = db.parasitics
    drv_pin = int(nl.net_drv_pin_id[net_id])
    loads = [int(p) for p in nl.net_loads_csr.row(net_id) if int(nl.pin_alive[int(p)]) == 1]

    rc_nid = int(nl.net_rc_net_id[net_id])
    mode = RcMode(int(par.net_rc_mode[rc_nid])) if rc_nid != INVALID_ID else RcMode.ZERO

    is_ideal = bool(int(nl.net_flags[net_id]) & int(NetFlags.IDEAL)) or (
        net_id < len(db.constraints.ideal_net_mask)
        and int(db.constraints.ideal_net_mask[net_id]) == 1
    )
    if is_ideal:
        return StageDelay(
            net_id=net_id,
            rc_mode=RcMode.ZERO,
            ceff_rise_pf=0.0,
            ceff_fall_pf=0.0,
            total_cap_rise_pf=0.0,
            total_cap_fall_pf=0.0,
            drv_delay_rise_ps=0.0,
            drv_delay_fall_ps=0.0,
            drv_slew_rise_ps=max(0.0, s_in_rise_ps),
            drv_slew_fall_ps=max(0.0, s_in_fall_ps),
            wire_delay_ps={p: 0.0 for p in loads},
            rcv_slew_rise_ps={p: max(0.0, s_in_rise_ps) for p in loads},
            rcv_slew_fall_ps={p: max(0.0, s_in_fall_ps) for p in loads},
            lut_extrapolated=False,
        )

    pi_r = reduce_net_pi(
        net_id, db, is_fall=False, miller_factor=miller_factor, update_cache=update_cache
    )
    pi_f = reduce_net_pi(
        net_id, db, is_fall=True, miller_factor=miller_factor, update_cache=False
    )
    diags = list(pi_r.diags)

    d_lut_r, d_lut_f, s_lut_r, s_lut_f, slo, shi, _ = _find_driver_arc_luts(db, drv_pin)

    # Top-level input ports pass through input transition directly without driver cell LUT.
    is_port_drv = drv_pin != INVALID_ID and bool(int(nl.pin_flags[drv_pin]) & int(PinFlags.PORT))
    if is_port_drv or drv_pin == INVALID_ID:
        res_r = CeffResult(pi_r.c1_pf + pi_r.c2_pf, 0.0, max(0.0, s_in_rise_ps), 0, True, False)
        res_f = CeffResult(pi_f.c1_pf + pi_f.c2_pf, 0.0, max(0.0, s_in_fall_ps), 0, True, False)
    else:
        res_r = solve_ceff(db, d_lut_r, s_lut_r, s_in_rise_ps, pi_r, slew_lo=slo, slew_hi=shi)
        res_f = solve_ceff(db, d_lut_f, s_lut_f, s_in_fall_ps, pi_f, slew_lo=slo, slew_hi=shi)

    wire_d: dict[int, float] = {}
    rcv_sr: dict[int, float] = {}
    rcv_sf: dict[int, float] = {}
    for lp in loads:
        m1 = pi_r.m1_by_pin.get(lp, 0.0)
        m2 = pi_r.m2_by_pin.get(lp, 0.0)
        wd = d2m_delay_ps(m1, m2) if mode == RcMode.SPEF else 0.0
        wire_d[lp] = wd
        if mode == RcMode.SPEF:
            rcv_sr[lp] = peri_receiver_slew_ps(res_r.drv_slew_ps, m1, m2, slew_lo=slo, slew_hi=shi)
            rcv_sf[lp] = peri_receiver_slew_ps(res_f.drv_slew_ps, m1, m2, slew_lo=slo, slew_hi=shi)
        else:
            rcv_sr[lp] = res_r.drv_slew_ps
            rcv_sf[lp] = res_f.drv_slew_ps

    return StageDelay(
        net_id=net_id,
        rc_mode=mode,
        ceff_rise_pf=res_r.ceff_pf,
        ceff_fall_pf=res_f.ceff_pf,
        total_cap_rise_pf=pi_r.total_cap_pf,
        total_cap_fall_pf=pi_f.total_cap_pf,
        drv_delay_rise_ps=res_r.cell_delay_ps,
        drv_delay_fall_ps=res_f.cell_delay_ps,
        drv_slew_rise_ps=res_r.drv_slew_ps,
        drv_slew_fall_ps=res_f.drv_slew_ps,
        wire_delay_ps=wire_d,
        rcv_slew_rise_ps=rcv_sr,
        rcv_slew_fall_ps=rcv_sf,
        lut_extrapolated=(res_r.extrapolated or res_f.extrapolated),
        diags=diags,
    )


__all__ = [
    "KOHM_PF_TO_PS",
    "CeffResult",
    "PiModel",
    "StageDelay",
    "d2m_delay_ps",
    "eval_stage",
    "interp_2d",
    "lookup_lib_lut",
    "peri_receiver_slew_ps",
    "reduce_net_pi",
    "slew_norm",
    "solve_ceff",
]
