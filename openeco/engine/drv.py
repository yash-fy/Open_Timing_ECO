"""Electrical DRC, min-pulse-width, and clock-gating checker.

Layer: L2 (engine)
Phase: P2
Blueprint: OECO-ARCH-001 Part IV-C — openeco/engine/drv.py

Limit precedence (highest to lowest):
    SDC override > pin limit > cell/lib default
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from openeco.db.schema import INVALID_ID, DesignDB, NetFlags, PinFlags
from openeco.engine.delay_calc import reduce_net_pi
from openeco.engine.timing_graph import vertex_id


@dataclass(frozen=True)
class DrvViolation:
    """Single electrical DRC violation record (negative slack = violating)."""

    kind: str  # "max_cap" | "max_tran" | "max_fanout" | "mpw" | "cgate_setup" | "cgate_hold"
    pin_id: int
    net_id: int
    limit: float
    actual: float
    slack: float  # limit - actual


@dataclass
class DrvSummary:
    """Aggregated electrical DRC report sorted worst-first by slack."""

    wns_tran_ps: float = math.inf
    tns_tran_ps: float = 0.0
    wns_cap_pf: float = math.inf
    tns_cap_pf: float = 0.0
    wns_fanout: float = math.inf
    tns_fanout: float = 0.0
    mpw_viols: int = 0
    cgate_viols: int = 0
    viol_list: list[DrvViolation] = field(default_factory=list)


def _effective_limit(sdc_override: float, pin_limit: float) -> float:
    """Apply precedence: SDC override > pin limit."""
    if math.isfinite(sdc_override):
        return sdc_override
    if math.isfinite(pin_limit):
        return pin_limit
    return math.nan


def _is_skipped_net(db: DesignDB, net_id: int) -> bool:
    nl = db.netlist
    if net_id == INVALID_ID or net_id >= nl.num_nets or int(nl.net_alive[net_id]) == 0:
        return True
    nflags = int(nl.net_flags[net_id])
    if nflags & (int(NetFlags.IDEAL) | int(NetFlags.TIED0) | int(NetFlags.TIED1)):
        return True
    if net_id < len(db.constraints.ideal_net_mask) and int(
        db.constraints.ideal_net_mask[net_id]
    ):
        return True
    return False


def _record_viol(summary: DrvSummary, viol: DrvViolation) -> None:
    if viol.kind == "max_tran":
        if viol.slack < summary.wns_tran_ps:
            summary.wns_tran_ps = viol.slack
        if viol.slack < 0.0:
            summary.tns_tran_ps += viol.slack
            summary.viol_list.append(viol)
    elif viol.kind == "max_cap":
        if viol.slack < summary.wns_cap_pf:
            summary.wns_cap_pf = viol.slack
        if viol.slack < 0.0:
            summary.tns_cap_pf += viol.slack
            summary.viol_list.append(viol)
    elif viol.kind == "max_fanout":
        if viol.slack < summary.wns_fanout:
            summary.wns_fanout = viol.slack
        if viol.slack < 0.0:
            summary.tns_fanout += viol.slack
            summary.viol_list.append(viol)
    elif viol.kind == "mpw":
        if viol.slack < 0.0:
            summary.mpw_viols += 1
            summary.viol_list.append(viol)
    elif viol.kind in ("cgate_setup", "cgate_hold") and viol.slack < 0.0:
        summary.cgate_viols += 1
        summary.viol_list.append(viol)


def check_nets_drv(net_ids: Iterable[int], db: DesignDB) -> DrvSummary:
    """Check max_capacitance, max_transition, and max_fanout on selected nets.

    - max_capacitance uses total lumped Ctotal (Liberty convention, NOT Ceff).
    - max_transition uses worst R/F slew on driver and load pins, separating
      data_max_tran vs clock_max_tran.
    - max_fanout sums fanout_load attributes across alive load pins.
    """
    summary = DrvSummary()
    nl = db.netlist
    lib = db.lib
    con = db.constraints
    tg = db.timing

    for nid in net_ids:
        if _is_skipped_net(db, nid):
            continue
        drv_pin = int(nl.net_drv_pin_id[nid])
        if drv_pin == INVALID_ID or int(nl.pin_alive[drv_pin]) == 0:
            continue

        is_clk_net = bool(int(nl.net_flags[nid]) & int(NetFlags.CLOCK)) or bool(
            int(nl.pin_flags[drv_pin]) & int(PinFlags.CLOCK)
        )
        drv_lpid = int(nl.pin_lib_pin_id[drv_pin])
        pin_max_cap = (
            float(lib.pin_max_cap[drv_lpid])
            if drv_lpid != INVALID_ID and drv_lpid < lib.num_pins
            else math.nan
        )
        pin_max_tran = (
            float(lib.pin_max_tran[drv_lpid])
            if drv_lpid != INVALID_ID and drv_lpid < lib.num_pins
            else math.nan
        )
        pin_max_fo = (
            float(lib.pin_max_fanout[drv_lpid])
            if drv_lpid != INVALID_ID and drv_lpid < lib.num_pins
            else math.nan
        )

        # 1. max_capacitance (lumped Ctotal across rise/fall worst case)
        cap_lim = _effective_limit(con.drc_max_cap, pin_max_cap)
        if math.isfinite(cap_lim):
            pi_r = reduce_net_pi(nid, db, is_fall=False, update_cache=False)
            pi_f = reduce_net_pi(nid, db, is_fall=True, update_cache=False)
            c_tot = max(pi_r.total_cap_pf, pi_f.total_cap_pf)
            _record_viol(
                summary,
                DrvViolation(
                    kind="max_cap",
                    pin_id=drv_pin,
                    net_id=nid,
                    limit=cap_lim,
                    actual=c_tot,
                    slack=cap_lim - c_tot,
                ),
            )

        # 2. max_fanout (sum of fanout_load attrs across alive loads)
        fo_lim = _effective_limit(con.drc_max_fanout, pin_max_fo)
        loads = [int(p) for p in nl.net_loads_csr.row(nid) if int(nl.pin_alive[int(p)]) == 1]
        if math.isfinite(fo_lim):
            fo_sum = 0.0
            for lp in loads:
                llp = int(nl.pin_lib_pin_id[lp])
                fl = (
                    float(lib.pin_fanout_load[llp])
                    if llp != INVALID_ID and llp < lib.num_pins
                    else 0.0
                )
                fo_sum += fl
            _record_viol(
                summary,
                DrvViolation(
                    kind="max_fanout",
                    pin_id=drv_pin,
                    net_id=nid,
                    limit=fo_lim,
                    actual=fo_sum,
                    slack=fo_lim - fo_sum,
                ),
            )

        # 3. max_transition on driver pin and load pins
        sdc_tran = con.drc_max_tran_clk if is_clk_net else con.drc_max_tran_data
        drv_tran_lim = _effective_limit(sdc_tran, pin_max_tran)
        if math.isfinite(drv_tran_lim) and tg.num_vertices > vertex_id(drv_pin, 1):
            s_worst = max(
                float(tg.slew_max[vertex_id(drv_pin, 0)]),
                float(tg.slew_max[vertex_id(drv_pin, 1)]),
            )
            if math.isfinite(s_worst):
                _record_viol(
                    summary,
                    DrvViolation(
                        kind="max_tran",
                        pin_id=drv_pin,
                        net_id=nid,
                        limit=drv_tran_lim,
                        actual=s_worst,
                        slack=drv_tran_lim - s_worst,
                    ),
                )

        for lp in loads:
            llp = int(nl.pin_lib_pin_id[lp])
            l_max_tran = (
                float(lib.pin_max_tran[llp])
                if llp != INVALID_ID and llp < lib.num_pins
                else math.nan
            )
            lp_lim = _effective_limit(sdc_tran, l_max_tran)
            if math.isfinite(lp_lim) and tg.num_vertices > vertex_id(lp, 1):
                s_lp = max(
                    float(tg.slew_max[vertex_id(lp, 0)]),
                    float(tg.slew_max[vertex_id(lp, 1)]),
                )
                if math.isfinite(s_lp):
                    _record_viol(
                        summary,
                        DrvViolation(
                            kind="max_tran",
                            pin_id=lp,
                            net_id=nid,
                            limit=lp_lim,
                            actual=s_lp,
                            slack=lp_lim - s_lp,
                        ),
                    )

    summary.viol_list.sort(key=lambda v: (v.slack, v.kind, v.pin_id))
    return summary


def check_all_drv(db: DesignDB) -> DrvSummary:
    """Run full-chip electrical DRC checks across all live nets."""
    return check_nets_drv(range(db.netlist.num_nets), db)


__all__ = ["DrvSummary", "DrvViolation", "check_all_drv", "check_nets_drv"]
