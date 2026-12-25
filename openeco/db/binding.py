"""Cross-domain ID linker and integrity checker.

Layer: L0 (db)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-A — openeco/db/binding.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    CaseVal,
    CSRList,
    DesignDB,
    Diag,
    DiagSeverity,
    InstFlags,
    NetFlags,
    PinDir,
    PinFlags,
    PlaceStatus,
    RcMode,
)


@dataclass
class BindingReport:
    """Summary of cross-domain linking produced by link_design()."""

    bound_insts: int = 0
    hier_insts: int = 0
    blackbox_insts: int = 0
    bound_pins: int = 0
    bound_nets: int = 0
    nets_with_spef: int = 0
    nets_without_rc: int = 0
    bound_def_insts: int = 0
    unplaced_insts: int = 0
    multi_driver_nets: int = 0
    undriven_nets: int = 0
    floating_pins: int = 0
    diags: list[Diag] = field(default_factory=list)


def normalize_name(
    name: str,
    *,
    divider: str = "/",
    bus_open: str = "[",
    bus_close: str = "]",
) -> str:
    """Normalize escaped/delimiter variants strictly for cross-domain lookup.

    Original verbatim names remain untouched in StringInterner.
    """
    out = name.strip()
    if out.startswith("\\"):
        out = out[1:].rstrip()
    if divider != "/":
        out = out.replace(divider, "/")
    if bus_open != "[":
        out = out.replace(bus_open, "[")
    if bus_close != "]":
        out = out.replace(bus_close, "]")
    # Common alternate angle-bracket bus notation used in some EDA flows.
    if "<" in out and ">" in out and "[" not in out:
        out = out.replace("<", "[").replace(">", "]")
    return out


def _is_driver_dir(pin_dir: int) -> bool:
    return pin_dir in (int(PinDir.OUTPUT), int(PinDir.INOUT))


def link_design(db: DesignDB, *, area_mismatch_pct: float = 1.0) -> BindingReport:
    """Link NetlistStore against LibStore, ParasiticStore, PhysicalStore, and Constraints.

    Steps:
    1. Resolve instance masters -> LibStore (or isolate black-box macros with W_BLACKBOX_MACRO).
    2. Map instance pins -> lib_pin_id, populate/verify directions.
    3. Rebuild/verify net_drv_pin_id and net_loads_csr, flagging multi-drv/undriven/floating.
    4. Cross-check ParasiticStore coverage (never silently drop missing nets).
    5. Verify PhysicalStore placement links and unplaced instances.
    6. Cross-check Liberty area vs LEF macro area when both exist (> area_mismatch_pct%).
    7. Ensure ConstraintStore per-pin/per-net masks cover all netlist entities.
    """
    report = BindingReport()
    s = db.strings
    lib = db.lib
    nl = db.netlist
    par = db.parasitics
    phy = db.physical
    con = db.constraints

    # Build name -> LibCellId lookup table (exact and normalized).
    cell_by_name: dict[str, int] = {}
    cell_by_norm: dict[str, int] = {}
    for cid in range(lib.num_cells):
        if int(lib.cell_alive[cid]) == 0:
            continue
        name = s.lookup(int(lib.cell_name_str[cid]))
        cell_by_name[name] = cid
        cell_by_norm.setdefault(normalize_name(name), cid)

    # Build per-cell pin name -> LibPinId map.
    cell_pin_maps: dict[int, dict[str, int]] = {}
    for cid in range(lib.num_cells):
        if int(lib.cell_alive[cid]) == 0:
            continue
        pmap: dict[str, int] = {}
        for lpid in lib.cell_pin_csr.row(cid):
            lpid_i = int(lpid)
            if int(lib.pin_alive[lpid_i]) == 0:
                continue
            pname = s.lookup(int(lib.pin_name_str[lpid_i]))
            pmap[pname] = lpid_i
            pmap.setdefault(normalize_name(pname), lpid_i)
        cell_pin_maps[cid] = pmap

    # 1. Resolve instance masters -> LibStore or hierarchical module or black-box macro.
    # For instances, infer master cell name from existing lib_cell_id or from instance
    # metadata when already set. Verilog parser populates lib_cell_id when a master name
    # was stored in inst_lib_cell_id? No — Verilog parser leaves inst_lib_cell_id as
    # INVALID_ID or links directly via cell_name lookup. Here we check inst_lib_cell_id
    # AND master_mod_name fallback if an external caller pre-populated strings.
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        master_mod = int(nl.inst_master_mod_id[iid])
        if master_mod != INVALID_ID:
            report.hier_insts += 1
            continue

        cid = int(nl.inst_lib_cell_id[iid])
        if cid == INVALID_ID:
            # Check if instance is flagged as black-box macro or missing lib master.
            if int(nl.inst_flags[iid]) & int(InstFlags.MACRO):
                report.blackbox_insts += 1
                iname = s.lookup(int(nl.inst_name_str[iid]))
                report.diags.append(
                    Diag(
                        code="W_BLACKBOX_MACRO",
                        severity=DiagSeverity.WARNING,
                        message=f"Instance '{iname}' has no Liberty cell; isolated as black-box",
                        entity_kind="netlist.insts",
                        entity_id=iid,
                    )
                )
            else:
                iname = s.lookup(int(nl.inst_name_str[iid]))
                nl.inst_flags[iid] = int(nl.inst_flags[iid]) | int(InstFlags.MACRO)
                report.blackbox_insts += 1
                report.diags.append(
                    Diag(
                        code="W_BLACKBOX_MACRO",
                        severity=DiagSeverity.WARNING,
                        message=(
                            f"Instance '{iname}' has unresolved master; flagged as black-box macro"
                        ),
                        entity_kind="netlist.insts",
                        entity_id=iid,
                    )
                )
            for pid in nl.inst_pin_csr.row(iid):
                pid_i = int(pid)
                nl.pin_flags[pid_i] = int(nl.pin_flags[pid_i]) | int(PinFlags.BLACKBOX)
            continue

        if cid >= lib.num_cells or int(lib.cell_alive[cid]) == 0:
            iname = s.lookup(int(nl.inst_name_str[iid]))
            report.diags.append(
                Diag(
                    code="E_MISSING_LIB_CELL",
                    severity=DiagSeverity.ERROR,
                    message=f"Instance '{iname}' references invalid/dead LibCellId {cid}",
                    entity_kind="netlist.insts",
                    entity_id=iid,
                )
            )
            continue

        # Propagate cell-level flags (SEQ, LATCH, MACRO) to instance.
        cflags = int(lib.cell_flags[cid])
        if cflags:
            nl.inst_flags[iid] = int(nl.inst_flags[iid]) | cflags
        report.bound_insts += 1

        # 2. Bind instance pins -> LibPinId and check directions.
        pmap = cell_pin_maps.get(cid, {})
        for pid in nl.inst_pin_csr.row(iid):
            pid_i = int(pid)
            if int(nl.pin_alive[pid_i]) == 0:
                continue
            lpid = int(nl.pin_lib_pin_id[pid_i])
            if lpid == INVALID_ID:
                full_pname = s.lookup(int(nl.pin_name_str[pid_i]))
                leaf_pname = full_pname.rsplit("/", 1)[-1]
                matched = pmap.get(leaf_pname)
                if matched is None:
                    matched = pmap.get(normalize_name(leaf_pname))
                if matched is None:
                    matched = pmap.get(full_pname)
                if matched is not None:
                    lpid = matched
                    nl.pin_lib_pin_id[pid_i] = lpid
                else:
                    report.diags.append(
                        Diag(
                            code="E_MISSING_LIB_PIN",
                            severity=DiagSeverity.ERROR,
                            message=(
                                f"Pin '{full_pname}' not found on Liberty cell "
                                f"'{s.lookup(int(lib.cell_name_str[cid]))}'"
                            ),
                            entity_kind="netlist.pins",
                            entity_id=pid_i,
                        )
                    )
                    continue

            lib_dir = int(lib.pin_dir[lpid])
            lib_pflags = int(lib.pin_flags[lpid])
            if lib_pflags:
                nl.pin_flags[pid_i] = int(nl.pin_flags[pid_i]) | lib_pflags
            cur_dir = int(nl.pin_dir[pid_i])
            if cur_dir == int(PinDir.UNKNOWN) and lib_dir != int(PinDir.UNKNOWN):
                nl.pin_dir[pid_i] = lib_dir
            elif (
                cur_dir != int(PinDir.UNKNOWN)
                and lib_dir != int(PinDir.UNKNOWN)
                and cur_dir != lib_dir
            ):
                report.diags.append(
                    Diag(
                        code="E_PIN_DIR_MISMATCH",
                        severity=DiagSeverity.ERROR,
                        message=(
                            f"Pin '{s.lookup(int(nl.pin_name_str[pid_i]))}' dir={cur_dir} "
                            f"conflicts with Liberty dir={lib_dir}"
                        ),
                        entity_kind="netlist.pins",
                        entity_id=pid_i,
                    )
                )
            report.bound_pins += 1

    # 3. Rebuild net_drv_pin_id and net_loads_csr from pin connectivity.
    net_drivers: list[list[int]] = [[] for _ in range(nl.num_nets)]
    net_loads: list[list[int]] = [[] for _ in range(nl.num_nets)]

    for pid in range(nl.num_pins):
        if int(nl.pin_alive[pid]) == 0:
            continue
        nid = int(nl.pin_net_id[pid])
        if nid == INVALID_ID:
            # Top-level port pins may legitimately exist without an internal net only
            # when explicitly unconnected; flag all unconnected leaf pins.
            report.floating_pins += 1
            report.diags.append(
                Diag(
                    code="W_FLOATING_PIN",
                    severity=DiagSeverity.WARNING,
                    message=f"Pin '{s.lookup(int(nl.pin_name_str[pid]))}' is unconnected",
                    entity_kind="netlist.pins",
                    entity_id=pid,
                )
            )
            continue
        if nid >= nl.num_nets or int(nl.net_alive[nid]) == 0:
            continue
        pdir = int(nl.pin_dir[pid])
        pflags = int(nl.pin_flags[pid])
        is_port = bool(pflags & int(PinFlags.PORT))
        # For top-level ports, an INPUT port drives the internal net and an OUTPUT port
        # is a load of the internal net.
        is_drv = (_is_driver_dir(pdir) and not is_port) or (
            is_port and pdir == int(PinDir.INPUT)
        )
        if is_drv:
            net_drivers[nid].append(pid)
        else:
            net_loads[nid].append(pid)

    for nid in range(nl.num_nets):
        if int(nl.net_alive[nid]) == 0:
            continue
        report.bound_nets += 1
        drvs = net_drivers[nid]
        if len(drvs) == 1:
            nl.net_drv_pin_id[nid] = drvs[0]
        elif len(drvs) > 1:
            nl.net_drv_pin_id[nid] = drvs[0]
            nl.net_flags[nid] = int(nl.net_flags[nid]) | int(NetFlags.MULTI_DRV)
            report.multi_driver_nets += 1
            report.diags.append(
                Diag(
                    code="W_MULTI_DRV_NET",
                    severity=DiagSeverity.WARNING,
                    message=(
                        f"Net '{s.lookup(int(nl.net_name_str[nid]))}' has {len(drvs)} drivers"
                    ),
                    entity_kind="netlist.nets",
                    entity_id=nid,
                )
            )
        else:
            existing_drv = int(nl.net_drv_pin_id[nid])
            is_tied = bool(
                int(nl.net_flags[nid]) & (int(NetFlags.TIED0) | int(NetFlags.TIED1))
            )
            if existing_drv == INVALID_ID and not is_tied:
                report.undriven_nets += 1
                report.diags.append(
                    Diag(
                        code="W_UNDRIVEN_NET",
                        severity=DiagSeverity.WARNING,
                        message=f"Net '{s.lookup(int(nl.net_name_str[nid]))}' has no driver",
                        entity_kind="netlist.nets",
                        entity_id=nid,
                    )
                )

    nl.net_loads_csr = CSRList.from_rows(net_loads, dtype=np.uint32)

    # 4. Cross-check ParasiticStore coverage (never silently drop missing nets).
    for nid in range(nl.num_nets):
        if int(nl.net_alive[nid]) == 0:
            continue
        rc_nid = int(nl.net_rc_net_id[nid])
        if rc_nid != INVALID_ID and rc_nid < par.num_rc_nets:
            if int(par.net_rc_mode[rc_nid]) == int(RcMode.SPEF):
                report.nets_with_spef += 1
        else:
            report.nets_without_rc += 1

    if par.num_rc_nets > 0 and report.nets_without_rc > 0:
        report.diags.append(
            Diag(
                code="W_NO_SPEF_NET",
                severity=DiagSeverity.WARNING,
                message=(
                    f"{report.nets_without_rc} of {report.bound_nets} live nets lack SPEF "
                    "parasitics (retain EST/ZERO mode)"
                ),
                entity_kind="parasitics",
            )
        )

    # 5. PhysicalStore link verification.
    for pid in range(phy.num_placements):
        if int(phy.inst_alive[pid]) == 0:
            continue
        iid = int(phy.inst_id[pid])
        if iid == INVALID_ID or iid >= nl.num_insts:
            continue
        nl.inst_phy_id[iid] = pid
        if int(phy.inst_status[pid]) == int(PlaceStatus.UNPLACED):
            report.unplaced_insts += 1
            report.diags.append(
                Diag(
                    code="W_UNPLACED_INST",
                    severity=DiagSeverity.WARNING,
                    message=f"Instance '{s.lookup(int(nl.inst_name_str[iid]))}' is UNPLACED",
                    entity_kind="physical.placements",
                    entity_id=pid,
                )
            )
        else:
            report.bound_def_insts += 1

    # 6. Cross-check Liberty cell area vs LEF macro size (w * h).
    if phy.num_macros > 0 and lib.num_cells > 0:
        macro_area_by_name: dict[str, float] = {}
        for mid in range(phy.num_macros):
            mname = s.lookup(int(phy.macro_name_str[mid]))
            area = float(phy.macro_w[mid]) * float(phy.macro_h[mid])
            macro_area_by_name[mname] = area
            macro_area_by_name.setdefault(normalize_name(mname), area)

        for cid in range(lib.num_cells):
            if int(lib.cell_alive[cid]) == 0:
                continue
            cname = s.lookup(int(lib.cell_name_str[cid]))
            lef_area = macro_area_by_name.get(cname)
            if lef_area is None:
                lef_area = macro_area_by_name.get(normalize_name(cname))
            if lef_area is None:
                continue
            lib_area = float(lib.cell_area[cid])
            denom = max(lib_area, lef_area)
            if denom > 0.0 and math.isfinite(lib_area) and math.isfinite(lef_area):
                pct = abs(lib_area - lef_area) / denom * 100.0
                if pct > area_mismatch_pct:
                    report.diags.append(
                        Diag(
                            code="W_AREA_MISMATCH",
                            severity=DiagSeverity.WARNING,
                            message=(
                                f"Cell '{cname}' Liberty area={lib_area:.6g} um^2 differs "
                                f"from LEF area={lef_area:.6g} um^2 by {pct:.2f}%"
                            ),
                            entity_kind="lib.cells",
                            entity_id=cid,
                        )
                    )

    # 7. Ensure constraint masks span current netlist arrays.
    if len(con.case_val) < nl.num_pins:
        con.case_val.resize(nl.num_pins, CaseVal.UNSET)
    if len(con.ideal_net_mask) < nl.num_nets:
        con.ideal_net_mask.resize(nl.num_nets, 0)
    if len(con.dont_use_cell_mask) < lib.num_cells:
        con.dont_use_cell_mask.resize(lib.num_cells, 0)

    return report


__all__ = ["BindingReport", "link_design", "normalize_name"]
