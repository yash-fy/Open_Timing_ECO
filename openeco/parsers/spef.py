"""Streaming SPEF parser and incremental *D_NET overlay.

Layer: L1 (parsers)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-B & Part V (Page 15) — openeco/parsers/spef.py
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    CSRList,
    DesignDB,
    Diag,
    DiagSeverity,
    NetFlags,
    ParseError,
    RcMode,
    UnitConverter,
)


@dataclass
class _SpefHeader:
    divider: str = "/"
    delimiter: str = ":"
    bus_open: str = "["
    bus_close: str = "]"
    t_scale: float = 1.0
    t_unit: str = "ns"
    c_scale: float = 1.0
    c_unit: str = "pF"
    r_scale: float = 1.0
    r_unit: str = "kOhm"


@dataclass
class _ParsedDNet:
    name: str
    total_cap_pf: float
    conn_pins: list[str]
    nodes: list[str]
    grounded_caps: dict[str, float]
    coupling_caps: list[tuple[str, str, float]]
    resistors: list[tuple[str, str, float]]


@dataclass
class SpefStats:
    """Summary statistics returned by parse_spef()."""

    nets_parsed: int = 0
    nets_matched: int = 0
    nets_unmatched: int = 0
    nodes_added: int = 0
    resistors_added: int = 0
    grounded_caps_added: int = 0
    coupling_caps_added: int = 0
    name_map_entries: int = 0
    diags: list[Diag] = field(default_factory=list)


def _open_spef_lines(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="strict")
    return path.open("r", encoding="utf-8", errors="strict")


def _strip_spef_comment(line: str) -> str:
    idx = line.find("//")
    if idx >= 0:
        return line[:idx]
    return line


def _expand_spef_name(
    raw: str,
    name_map: dict[str, str],
    header: _SpefHeader,
) -> str:
    """Expand *NAME_MAP alias prefix (e.g. '*12' or '*12:A') and normalize delimiters."""
    token = raw.strip()
    if token.startswith("*"):
        # Split optional pin delimiter after *ID
        delim_idx = token.find(header.delimiter)
        if delim_idx >= 0:
            prefix = token[:delim_idx]
            suffix = token[delim_idx + 1 :]
            mapped = name_map.get(prefix, prefix)
            out = f"{mapped}/{suffix}"
        else:
            out = name_map.get(token, token)
    else:
        out = token
    if header.divider != "/":
        out = out.replace(header.divider, "/")
    if header.bus_open != "[":
        out = out.replace(header.bus_open, "[")
    if header.bus_close != "]":
        out = out.replace(header.bus_close, "]")
    return out


def _parse_spef_file(path: Path) -> tuple[_SpefHeader, dict[str, str], list[_ParsedDNet]]:
    if not path.is_file():
        raise ParseError("E_SPEF_IO", f"SPEF file not found: {path}", path=str(path))

    header = _SpefHeader()
    name_map: dict[str, str] = {}
    dnets: list[_ParsedDNet] = []

    in_name_map = False
    cur_net: _ParsedDNet | None = None
    cur_section = ""

    with _open_spef_lines(path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = _strip_spef_comment(raw_line).strip()
            if not line:
                continue
            parts = line.split()
            head = parts[0]

            if cur_net is None:
                if head == "*NAME_MAP":
                    in_name_map = True
                    continue
                if head == "*D_NET":
                    in_name_map = False
                    if len(parts) < 3:
                        raise ParseError(
                            "E_SPEF_SYNTAX",
                            f"Malformed *D_NET header: {line!r}",
                            path=str(path),
                            line=lineno,
                        )
                    net_name = _expand_spef_name(parts[1], name_map, header)
                    tot_cap = UnitConverter.to_pf(
                        float(parts[2]), header.c_unit, scale=header.c_scale
                    )
                    cur_net = _ParsedDNet(
                        name=net_name,
                        total_cap_pf=tot_cap,
                        conn_pins=[],
                        nodes=[],
                        grounded_caps={},
                        coupling_caps=[],
                        resistors=[],
                    )
                    cur_section = ""
                    continue
                if in_name_map and head.startswith("*") and len(parts) >= 2:
                    name_map[head] = parts[1]
                    continue
                # Header directives
                in_name_map = False
                if head == "*DIVIDER" and len(parts) >= 2:
                    header.divider = parts[1]
                elif head == "*DELIMITER" and len(parts) >= 2:
                    header.delimiter = parts[1]
                elif head == "*BUS_DELIMITER" and len(parts) >= 2:
                    bd = "".join(parts[1:])
                    if len(bd) >= 2:
                        header.bus_open = bd[0]
                        header.bus_close = bd[1]
                elif head == "*T_UNIT" and len(parts) >= 3:
                    header.t_scale = float(parts[1])
                    header.t_unit = parts[2]
                elif head == "*C_UNIT" and len(parts) >= 3:
                    header.c_scale = float(parts[1])
                    header.c_unit = parts[2]
                elif head == "*R_UNIT" and len(parts) >= 3:
                    header.r_scale = float(parts[1])
                    header.r_unit = parts[2]
                continue

            # Inside *D_NET block
            if head == "*END":
                dnets.append(cur_net)
                cur_net = None
                cur_section = ""
                continue
            if head in ("*CONN", "*CAP", "*RES", "*INDUC"):
                cur_section = head
                continue

            if cur_section == "*CONN" and head in ("*P", "*I") and len(parts) >= 2:
                pin_name = _expand_spef_name(parts[1], name_map, header)
                cur_net.conn_pins.append(pin_name)
                if pin_name not in cur_net.nodes:
                    cur_net.nodes.append(pin_name)
            elif cur_section == "*CAP":
                if len(parts) == 3:
                    # Grounded cap: <id> <node> <cap>
                    node = _expand_spef_name(parts[1], name_map, header)
                    cap_pf = UnitConverter.to_pf(
                        float(parts[2]), header.c_unit, scale=header.c_scale
                    )
                    if node not in cur_net.nodes:
                        cur_net.nodes.append(node)
                    cur_net.grounded_caps[node] = cur_net.grounded_caps.get(node, 0.0) + cap_pf
                elif len(parts) == 4:
                    # Coupling cap: <id> <n1> <n2> <cap>
                    n1 = _expand_spef_name(parts[1], name_map, header)
                    n2 = _expand_spef_name(parts[2], name_map, header)
                    cap_pf = UnitConverter.to_pf(
                        float(parts[3]), header.c_unit, scale=header.c_scale
                    )
                    if n1 not in cur_net.nodes:
                        cur_net.nodes.append(n1)
                    cur_net.coupling_caps.append((n1, n2, cap_pf))
            elif cur_section == "*RES" and len(parts) >= 4:
                n1 = _expand_spef_name(parts[1], name_map, header)
                n2 = _expand_spef_name(parts[2], name_map, header)
                r_kohm = UnitConverter.to_kohm(
                    float(parts[3]), header.r_unit, scale=header.r_scale
                )
                if n1 not in cur_net.nodes:
                    cur_net.nodes.append(n1)
                if n2 not in cur_net.nodes:
                    cur_net.nodes.append(n2)
                cur_net.resistors.append((n1, n2, r_kohm))

    if cur_net is not None:
        raise ParseError(
            "E_SPEF_EOF",
            f"Unterminated *D_NET '{cur_net.name}' (missing *END)",
            path=str(path),
        )
    return header, name_map, dnets


def _build_net_and_pin_lookups(db: DesignDB) -> tuple[dict[str, int], dict[str, int]]:
    s = db.strings
    nl = db.netlist
    net_map: dict[str, int] = {}
    for nid in range(nl.num_nets):
        if int(nl.net_alive[nid]) == 0:
            continue
        name = s.lookup(int(nl.net_name_str[nid]))
        net_map[name] = nid
        net_map.setdefault(name.lstrip("\\"), nid)
    pin_map: dict[str, int] = {}
    for pid in range(nl.num_pins):
        if int(nl.pin_alive[pid]) == 0:
            continue
        name = s.lookup(int(nl.pin_name_str[pid]))
        pin_map[name] = pid
        pin_map.setdefault(name.lstrip("\\"), pid)
    return net_map, pin_map


def _check_total_cap(dnet: _ParsedDNet, diags: list[Diag]) -> None:
    sum_gcap = sum(dnet.grounded_caps.values())
    sum_ccap = sum(c for _, _, c in dnet.coupling_caps)
    sum_tot = sum_gcap + sum_ccap
    if dnet.total_cap_pf > 0.0 and abs(sum_tot - dnet.total_cap_pf) / dnet.total_cap_pf > 0.01:
        diags.append(
            Diag(
                code="W_SPEF_CAP_MISMATCH",
                severity=DiagSeverity.WARNING,
                message=(
                    f"*D_NET '{dnet.name}' sum(C)={sum_tot:.6g} pF diverges >1% from "
                    f"*TOTAL_CAP={dnet.total_cap_pf:.6g} pF"
                ),
                entity_kind="parasitics",
            )
        )


def _node_net_owner(
    node_name: str,
    net_map: dict[str, int],
    pin_map: dict[str, int],
    db: DesignDB,
) -> int:
    """Resolve an external coupling-cap node name to a NetId if known."""
    # Pattern "<net>:<idx>" or "<net>/<idx>" -> match net prefix.
    if ":" in node_name:
        prefix = node_name.split(":", 1)[0]
        if prefix in net_map:
            return net_map[prefix]
    if node_name in pin_map:
        pid = pin_map[node_name]
        nid = int(db.netlist.pin_net_id[pid])
        if nid != INVALID_ID:
            return nid
    if node_name in net_map:
        return net_map[node_name]
    return INVALID_ID


def parse_spef(path: str | Path, db: DesignDB) -> SpefStats:
    """Stream-parse a SPEF (.spef / .spef.gz) file into db.parasitics."""
    spef_path = Path(path)
    _, name_map, dnets = _parse_spef_file(spef_path)
    stats = SpefStats(nets_parsed=len(dnets), name_map_entries=len(name_map))

    par = db.parasitics
    nl = db.netlist
    net_map, pin_map = _build_net_and_pin_lookups(db)

    node_rows = [par.net_node_csr.row(i).tolist() for i in range(par.num_rc_nets)]
    res_rows = [par.net_res_csr.row(i).tolist() for i in range(par.num_rc_nets)]
    ccap_rows = [par.net_ccap_csr.row(i).tolist() for i in range(par.num_rc_nets)]

    # First pass: create RC nets, nodes, grounded caps, resistors.
    pending_ccaps: list[tuple[int, str, str, float]] = []
    node_name_to_id: dict[str, int] = {}

    for dnet in dnets:
        _check_total_cap(dnet, stats.diags)
        nid = net_map.get(dnet.name)
        if nid is None:
            stats.nets_unmatched += 1
            stats.diags.append(
                Diag(
                    code="W_SPEF_UNMATCHED_NET",
                    severity=DiagSeverity.WARNING,
                    message=f"SPEF *D_NET '{dnet.name}' not found in NetlistStore",
                    entity_kind="parasitics",
                )
            )
            continue
        stats.nets_matched += 1

        rc_nid = par.net_rc_mode.append(RcMode.SPEF)
        nl.net_rc_net_id[nid] = rc_nid
        node_rows.append([])
        res_rows.append([])
        ccap_rows.append([])
        par.pi_c1.append(0.0)
        par.pi_r.append(0.0)
        par.pi_c2.append(0.0)
        par.total_cap.append(dnet.total_cap_pf)
        par.overlay_gen_id.append(0)
        par.rc_dirty_bit.append(1)
        par.rc_alive.append(1)

        local_node_ids: dict[str, int] = {}
        for nname in dnet.nodes:
            pid = pin_map.get(nname, INVALID_ID)
            gcap = dnet.grounded_caps.get(nname, 0.0)
            if gcap > 0.0:
                stats.grounded_caps_added += 1
            node_id = par.node_rc_net_id.append(rc_nid)
            par.node_pin_id.append(pid)
            par.node_gcap.append(gcap)
            if pid != INVALID_ID:
                nl.pin_rc_node_id[pid] = node_id
            local_node_ids[nname] = node_id
            node_name_to_id[nname] = node_id
            node_rows[rc_nid].append(node_id)
            stats.nodes_added += 1

        for u_name, v_name, r_kohm in dnet.resistors:
            rid = par.res_u.append(local_node_ids[u_name])
            par.res_v.append(local_node_ids[v_name])
            par.res_kohm.append(r_kohm)
            res_rows[rc_nid].append(rid)
            stats.resistors_added += 1

        for n1, n2, cap_pf in dnet.coupling_caps:
            pending_ccaps.append((rc_nid, n1, n2, cap_pf))

    # Second pass: resolve coupling caps across nets (creating stub nodes only if external).
    for rc_nid, n1, n2, cap_pf in pending_ccaps:
        u_id = node_name_to_id.get(n1, INVALID_ID)
        v_id = node_name_to_id.get(n2, INVALID_ID)
        if u_id == INVALID_ID or v_id == INVALID_ID:
            continue
        cid = par.ccap_u.append(u_id)
        par.ccap_v.append(v_id)
        par.ccap_pf.append(cap_pf)
        ccap_rows[rc_nid].append(cid)
        stats.coupling_caps_added += 1

    par.net_node_csr = CSRList.from_rows(node_rows, dtype=np.uint32)
    par.net_res_csr = CSRList.from_rows(res_rows, dtype=np.uint32)
    par.net_ccap_csr = CSRList.from_rows(ccap_rows, dtype=np.uint32)
    return stats


def apply_spef_overlay(eco_spef_path: str | Path, db: DesignDB) -> set[int]:
    """Overlay eco.spef *D_NET entries onto db.parasitics, returning dirty NetIds.

    Untouched nets retain exact prior values. Replaced nets increment
    overlay_gen_id and clear NetFlags.NEEDS_ECO_SPEF. Coupled neighbor aggressor
    nets whose coupling caps touch a replaced net are also marked dirty.
    """
    spef_path = Path(eco_spef_path)
    _, _, dnets = _parse_spef_file(spef_path)

    par = db.parasitics
    nl = db.netlist
    net_map, pin_map = _build_net_and_pin_lookups(db)

    # Reverse map rc_net_id -> net_id for dirty neighbor tracking.
    rc_to_net: dict[int, int] = {}
    for nid in range(nl.num_nets):
        rc_nid = int(nl.net_rc_net_id[nid])
        if rc_nid != INVALID_ID:
            rc_to_net[rc_nid] = nid

    node_rows = [par.net_node_csr.row(i).tolist() for i in range(par.num_rc_nets)]
    res_rows = [par.net_res_csr.row(i).tolist() for i in range(par.num_rc_nets)]
    ccap_rows = [par.net_ccap_csr.row(i).tolist() for i in range(par.num_rc_nets)]

    dirty_nets: set[int] = set()
    replaced_rc_nets: set[int] = set()
    old_nodes_replaced: set[int] = set()
    new_pending_ccaps: list[tuple[int, int, str, str, float]] = []

    # Map existing node name lookups only for neighbor resolution.
    pin_id_to_node: dict[int, int] = {
        int(par.node_pin_id[idx]): idx
        for idx in range(par.num_nodes)
        if int(par.node_pin_id[idx]) != INVALID_ID
    }
    new_node_by_name: dict[str, int] = {}

    for dnet in dnets:
        nid = net_map.get(dnet.name)
        if nid is None:
            continue
        dirty_nets.add(nid)

        rc_nid = int(nl.net_rc_net_id[nid])
        if rc_nid == INVALID_ID:
            rc_nid = par.net_rc_mode.append(RcMode.SPEF)
            nl.net_rc_net_id[nid] = rc_nid
            rc_to_net[rc_nid] = nid
            node_rows.append([])
            res_rows.append([])
            ccap_rows.append([])
            par.pi_c1.append(0.0)
            par.pi_r.append(0.0)
            par.pi_c2.append(0.0)
            par.total_cap.append(dnet.total_cap_pf)
            par.overlay_gen_id.append(1)
            par.rc_dirty_bit.append(1)
            par.rc_alive.append(1)
        else:
            # Record old nodes so cross-net coupling caps pointing at them get purged.
            old_nodes_replaced.update(node_rows[rc_nid])
            par.net_rc_mode[rc_nid] = RcMode.SPEF
            par.total_cap[rc_nid] = dnet.total_cap_pf
            par.pi_c1[rc_nid] = 0.0
            par.pi_r[rc_nid] = 0.0
            par.pi_c2[rc_nid] = 0.0
            par.overlay_gen_id[rc_nid] = int(par.overlay_gen_id[rc_nid]) + 1
            par.rc_dirty_bit[rc_nid] = 1
            par.rc_alive[rc_nid] = 1
            node_rows[rc_nid] = []
            res_rows[rc_nid] = []
            ccap_rows[rc_nid] = []

        replaced_rc_nets.add(rc_nid)
        nl.net_flags[nid] = int(nl.net_flags[nid]) & ~int(NetFlags.NEEDS_ECO_SPEF)

        local_nodes: dict[str, int] = {}
        for nname in dnet.nodes:
            pid = pin_map.get(nname, INVALID_ID)
            gcap = dnet.grounded_caps.get(nname, 0.0)
            node_id = par.node_rc_net_id.append(rc_nid)
            par.node_pin_id.append(pid)
            par.node_gcap.append(gcap)
            if pid != INVALID_ID:
                nl.pin_rc_node_id[pid] = node_id
                pin_id_to_node[pid] = node_id
            local_nodes[nname] = node_id
            new_node_by_name[nname] = node_id
            node_rows[rc_nid].append(node_id)

        for u_name, v_name, r_kohm in dnet.resistors:
            rid = par.res_u.append(local_nodes[u_name])
            par.res_v.append(local_nodes[v_name])
            par.res_kohm.append(r_kohm)
            res_rows[rc_nid].append(rid)

        for n1, n2, cap_pf in dnet.coupling_caps:
            new_pending_ccaps.append((nid, rc_nid, n1, n2, cap_pf))

    # Purge old coupling-cap references touching any replaced node on neighbor nets.
    if old_nodes_replaced:
        for other_rc in range(len(ccap_rows)):
            if other_rc in replaced_rc_nets:
                continue
            kept: list[int] = []
            removed = False
            for cid in ccap_rows[other_rc]:
                u_id = int(par.ccap_u[cid])
                v_id = int(par.ccap_v[cid])
                if u_id in old_nodes_replaced or v_id in old_nodes_replaced:
                    removed = True
                else:
                    kept.append(cid)
            if removed:
                ccap_rows[other_rc] = kept
                par.rc_dirty_bit[other_rc] = 1
                other_nid = rc_to_net.get(other_rc)
                if other_nid is not None:
                    dirty_nets.add(other_nid)

    # Insert new coupling edges and mark newly coupled neighbor nets dirty.
    for nid, rc_nid, n1, n2, cap_pf in new_pending_ccaps:
        u_id = new_node_by_name.get(n1, INVALID_ID)
        v_id = new_node_by_name.get(n2, INVALID_ID)
        if v_id == INVALID_ID and n2 in pin_map:
            v_id = pin_id_to_node.get(pin_map[n2], INVALID_ID)
        if v_id == INVALID_ID:
            nbr_nid = _node_net_owner(n2, net_map, pin_map, db)
            if nbr_nid != INVALID_ID:
                dirty_nets.add(nbr_nid)
                nbr_rc = int(nl.net_rc_net_id[nbr_nid])
                if nbr_rc != INVALID_ID and node_rows[nbr_rc]:
                    v_id = node_rows[nbr_rc][0]
        if u_id == INVALID_ID or v_id == INVALID_ID:
            continue
        cid = par.ccap_u.append(u_id)
        par.ccap_v.append(v_id)
        par.ccap_pf.append(cap_pf)
        ccap_rows[rc_nid].append(cid)
        v_rc = int(par.node_rc_net_id[v_id])
        if v_rc != rc_nid and v_rc != INVALID_ID:
            par.rc_dirty_bit[v_rc] = 1
            nbr_nid = rc_to_net.get(v_rc)
            if nbr_nid is not None:
                dirty_nets.add(nbr_nid)
        dirty_nets.add(nid)

    par.net_node_csr = CSRList.from_rows(node_rows, dtype=np.uint32)
    par.net_res_csr = CSRList.from_rows(res_rows, dtype=np.uint32)
    par.net_ccap_csr = CSRList.from_rows(ccap_rows, dtype=np.uint32)
    return dirty_nets


__all__ = ["SpefStats", "apply_spef_overlay", "parse_spef"]
