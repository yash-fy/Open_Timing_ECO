"""LEF/DEF physical parser, row site-occupancy bitmaps, and spare-cell index.

Layer: L1 (parsers)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-B — openeco/parsers/lef_def.py
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    BlockageKind,
    CSRList,
    DesignDB,
    Diag,
    DiagSeverity,
    InstFlags,
    Orient,
    ParseError,
    PlaceStatus,
    UnitConverter,
)


@dataclass
class LefStats:
    """Summary statistics returned by parse_lef()."""

    macros: int = 0
    sites: int = 0
    obs_rects: int = 0
    diags: list[Diag] = field(default_factory=list)


@dataclass
class DefStats:
    """Summary statistics returned by parse_def()."""

    rows: int = 0
    components_placed: int = 0
    components_fixed: int = 0
    components_unplaced: int = 0
    spares_found: int = 0
    blockages: int = 0
    overlaps: int = 0
    diags: list[Diag] = field(default_factory=list)


_ORIENT_MAP: dict[str, Orient] = {
    "N": Orient.N,
    "FN": Orient.FN,
    "S": Orient.S,
    "FS": Orient.FS,
    "W": Orient.W,
    "FW": Orient.FW,
    "E": Orient.E,
    "FE": Orient.FE,
}

_STATUS_MAP: dict[str, PlaceStatus] = {
    "UNPLACED": PlaceStatus.UNPLACED,
    "PLACED": PlaceStatus.PLACED,
    "FIXED": PlaceStatus.FIXED,
    "COVER": PlaceStatus.COVER,
}

_SYMMETRY_BITS: dict[str, int] = {
    "X": 1 << 0,
    "Y": 1 << 1,
    "R90": 1 << 2,
}


def _strip_hash_comment(line: str) -> str:
    idx = line.find("#")
    return line[:idx] if idx >= 0 else line


def _unescape_def_name(name: str) -> str:
    """Unescape DEF backslash escapes (e.g. 'u_a\\/b' -> 'u_a/b') for lookup."""
    if "\\" not in name:
        return name
    out: list[str] = []
    i = 0
    while i < len(name):
        if name[i] == "\\" and i + 1 < len(name):
            out.append(name[i + 1])
            i += 2
        else:
            out.append(name[i])
            i += 1
    return "".join(out)


def parse_lef(paths: str | Path | Sequence[str | Path], db: DesignDB) -> LefStats:
    """Parse one or more LEF files into db.physical macro definitions."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    stats = LefStats()
    s = db.strings
    phy = db.physical
    obs_rows = [phy.macro_obs_csr.row(i).tolist() for i in range(phy.num_macros)]

    for path in path_list:
        if not path.is_file():
            raise ParseError("E_LEF_IO", f"LEF file not found: {path}", path=str(path))
        cur_macro: str | None = None
        cur_w = 0.0
        cur_h = 0.0
        cur_sym = 0
        cur_obs: list[float] = []
        in_obs = False
        in_propdefs = False

        for raw_line in path.read_text(encoding="utf-8", errors="strict").splitlines():
            line = _strip_hash_comment(raw_line).strip()
            if not line:
                continue
            parts = line.replace(";", " ; ").split()
            head = parts[0].upper()

            if in_propdefs:
                if head == "END" and len(parts) >= 2 and parts[1].upper() == "PROPERTYDEFINITIONS":
                    in_propdefs = False
                continue

            if cur_macro is None:
                if head == "PROPERTYDEFINITIONS":
                    in_propdefs = True
                elif head == "DATABASE" and len(parts) >= 3 and parts[1].upper() == "MICRONS":
                    phy.dbu_per_micron = float(parts[2])
                elif head == "SITE" and len(parts) >= 2:
                    stats.sites += 1
                elif head == "MACRO" and len(parts) >= 2:
                    cur_macro = parts[1]
                    cur_w = 0.0
                    cur_h = 0.0
                    cur_sym = 0
                    cur_obs = []
                    in_obs = False
                continue

            if head == "END" and len(parts) >= 2 and parts[1] == cur_macro:
                phy.macro_name_str.append(s.intern(cur_macro))
                phy.macro_w.append(cur_w)
                phy.macro_h.append(cur_h)
                phy.macro_sym.append(cur_sym)
                obs_rows.append(cur_obs)
                stats.macros += 1
                cur_macro = None
                in_obs = False
            elif head == "SIZE" and len(parts) >= 4 and parts[2].upper() == "BY":
                cur_w = UnitConverter.to_um(float(parts[1]), "um")
                cur_h = UnitConverter.to_um(float(parts[3]), "um")
            elif head == "SYMMETRY":
                for tok in parts[1:]:
                    if tok == ";":
                        break
                    cur_sym |= _SYMMETRY_BITS.get(tok.upper(), 0)
            elif head == "OBS":
                in_obs = True
            elif in_obs and head == "END":
                in_obs = False
            elif in_obs and head == "RECT" and len(parts) >= 5:
                cur_obs.extend(
                    [
                        UnitConverter.to_um(float(parts[1]), "um"),
                        UnitConverter.to_um(float(parts[2]), "um"),
                        UnitConverter.to_um(float(parts[3]), "um"),
                        UnitConverter.to_um(float(parts[4]), "um"),
                    ]
                )
                stats.obs_rects += 1

    phy.macro_obs_csr = CSRList.from_rows(obs_rows, dtype=np.float64)
    return stats


def _mark_site_bits(
    bitmap: np.ndarray,
    start_site: int,
    width_sites: int,
) -> bool:
    """Mark [start_site, start_site + width_sites) occupied. Returns True if overlap."""
    overlap = False
    for sidx in range(start_site, start_site + width_sites):
        word = sidx >> 6
        if word < 0 or word >= bitmap.size:
            continue
        bit = np.uint64(1) << np.uint64(sidx & 63)
        if bitmap[word] & bit:
            overlap = True
        bitmap[word] |= bit
    return overlap


def _build_spatial_grid(db: DesignDB) -> None:
    phy = db.physical
    if phy.die_box is None or phy.num_rows == 0 or phy.num_placements == 0:
        phy.spatial_tile_um = 0.0
        phy.spatial_nx = 0
        phy.spatial_ny = 0
        phy.spatial_grid_buckets = CSRList.empty(np.uint32)
        return

    row_h = float(np.median(phy.row_site_h.data))
    if row_h <= 0.0 or not math.isfinite(row_h):
        row_h = 1.0
    tile = 10.0 * row_h
    x0, y0, x1, y1 = phy.die_box
    nx = max(1, int(math.ceil((x1 - x0) / tile)))
    ny = max(1, int(math.ceil((y1 - y0) / tile)))
    buckets: list[list[int]] = [[] for _ in range(nx * ny)]

    for pid in range(phy.num_placements):
        if int(phy.inst_alive[pid]) == 0:
            continue
        if int(phy.inst_status[pid]) == int(PlaceStatus.UNPLACED):
            continue
        px = float(phy.inst_x[pid])
        py = float(phy.inst_y[pid])
        bx = min(nx - 1, max(0, int((px - x0) / tile)))
        by = min(ny - 1, max(0, int((py - y0) / tile)))
        buckets[by * nx + bx].append(pid)

    phy.spatial_tile_um = tile
    phy.spatial_nx = nx
    phy.spatial_ny = ny
    phy.spatial_grid_buckets = CSRList.from_rows(buckets, dtype=np.uint32)


def parse_def(
    path: str | Path,
    db: DesignDB,
    spare_patterns: Sequence[str] = (),
) -> DefStats:
    """Parse a DEF file into db.physical, packing uint64 site bitmaps and spare index."""
    def_path = Path(path)
    if not def_path.is_file():
        raise ParseError("E_DEF_IO", f"DEF file not found: {def_path}", path=str(def_path))

    stats = DefStats()
    s = db.strings
    nl = db.netlist
    phy = db.physical
    lib = db.lib

    # Build lookup maps.
    inst_by_name: dict[str, int] = {}
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        iname = s.lookup(int(nl.inst_name_str[iid]))
        inst_by_name[iname] = iid
        inst_by_name.setdefault(iname.lstrip("\\"), iid)

    macro_dims: dict[str, tuple[float, float]] = {}
    for mid in range(phy.num_macros):
        mname = s.lookup(int(phy.macro_name_str[mid]))
        macro_dims[mname] = (float(phy.macro_w[mid]), float(phy.macro_h[mid]))

    dbu = phy.dbu_per_micron
    row_occ_arrays: list[np.ndarray] = []

    text = def_path.read_text(encoding="utf-8", errors="strict")
    statements: list[str] = []
    cur_stmt: list[str] = []
    for raw_line in text.splitlines():
        clean = _strip_hash_comment(raw_line).strip()
        if not clean:
            continue
        # DEF section terminators (`END COMPONENTS`, `END BLOCKAGES`, `END DESIGN`)
        # do not have a trailing semicolon.
        if not cur_stmt and (clean.upper() == "END" or clean.upper().startswith("END ")):
            statements.append(clean)
            continue
        while ";" in clean:
            before, after = clean.split(";", 1)
            cur_stmt.append(before.strip())
            joined = " ".join(p for p in cur_stmt if p).strip()
            if joined:
                statements.append(joined)
            cur_stmt = []
            clean = after.strip()
        if clean:
            cur_stmt.append(clean)

    section = ""
    for stmt in statements:
        toks = stmt.replace("(", " ( ").replace(")", " ) ").split()
        if not toks:
            continue
        head = toks[0].upper()

        if section == "":
            if head == "UNITS" and len(toks) >= 4 and toks[2].upper() == "MICRONS":
                dbu = float(toks[3])
                phy.dbu_per_micron = dbu
            elif head == "DIEAREA":
                xs: list[float] = []
                ys: list[float] = []
                nums = [t for t in toks[1:] if t not in ("(", ")")]
                for idx in range(0, len(nums) - 1, 2):
                    xs.append(UnitConverter.dbu_to_um(float(nums[idx]), dbu))
                    ys.append(UnitConverter.dbu_to_um(float(nums[idx + 1]), dbu))
                if xs and ys:
                    phy.die_box = (min(xs), min(ys), max(xs), max(ys))
            elif head == "ROW" and len(toks) >= 13:
                # ROW <name> <site> <x0> <y0> <orient> DO <nx> BY <ny> STEP <sx> <sy>
                rname = toks[1]
                x0 = UnitConverter.dbu_to_um(float(toks[3]), dbu)
                y0 = UnitConverter.dbu_to_um(float(toks[4]), dbu)
                orient = _ORIENT_MAP.get(toks[5].upper(), Orient.N)
                do_idx = next(i for i, t in enumerate(toks) if t.upper() == "DO")
                num_sites = int(toks[do_idx + 1])
                step_idx = next(i for i, t in enumerate(toks) if t.upper() == "STEP")
                site_w = UnitConverter.dbu_to_um(float(toks[step_idx + 1]), dbu)
                step_y = UnitConverter.dbu_to_um(float(toks[step_idx + 2]), dbu)
                site_h = step_y if step_y > 0.0 else (
                    next(iter(macro_dims.values()))[1] if macro_dims else site_w
                )

                phy.row_name_str.append(s.intern(rname))
                phy.row_y.append(y0)
                phy.row_x0.append(x0)
                phy.row_site_w.append(site_w)
                phy.row_site_h.append(site_h)
                phy.row_num_sites.append(num_sites)
                phy.row_orient.append(int(orient))
                n_words = max(1, (num_sites + 63) >> 6)
                row_occ_arrays.append(np.zeros(n_words, dtype=np.uint64))
                stats.rows += 1
            elif head == "COMPONENTS":
                section = "COMPONENTS"
            elif head == "BLOCKAGES":
                section = "BLOCKAGES"
            continue

        if head == "END":
            section = ""
            continue

        if section == "COMPONENTS" and toks[0] == "-" and len(toks) >= 3:
            raw_iname = toks[1]
            master_name = toks[2]
            iname = _unescape_def_name(raw_iname)
            iid = inst_by_name.get(raw_iname)
            if iid is None:
                iid = inst_by_name.get(iname, INVALID_ID)

            status = PlaceStatus.UNPLACED
            x_um = math.nan
            y_um = math.nan
            orient = Orient.N
            for idx, tok in enumerate(toks):
                up = tok.upper()
                if up in _STATUS_MAP:
                    status = _STATUS_MAP[up]
                    if status != PlaceStatus.UNPLACED and idx + 4 < len(toks):
                        # + PLACED ( x y ) ORIENT
                        x_um = UnitConverter.dbu_to_um(float(toks[idx + 2]), dbu)
                        y_um = UnitConverter.dbu_to_um(float(toks[idx + 3]), dbu)
                        orient = _ORIENT_MAP.get(toks[idx + 5].upper(), Orient.N)
                    break

            row_id = INVALID_ID
            site_off = INVALID_ID
            if status != PlaceStatus.UNPLACED and phy.num_rows > 0:
                # Resolve macro dimensions from LEF (or Liberty area fallback).
                mw, mh = macro_dims.get(master_name, (0.0, 0.0))
                if mw <= 0.0 and iid != INVALID_ID:
                    cid = int(nl.inst_lib_cell_id[iid])
                    if cid != INVALID_ID and cid < lib.num_cells:
                        c_area = float(lib.cell_area[cid])
                        rh = float(phy.row_site_h[0])
                        if rh > 0.0 and c_area > 0.0:
                            mw = c_area / rh
                            mh = rh

                # Mark every row spanned by this cell/macro.
                for r in range(phy.num_rows):
                    ry = float(phy.row_y[r])
                    rh = float(phy.row_site_h[r])
                    rx0 = float(phy.row_x0[r])
                    sw = float(phy.row_site_w[r])
                    if sw <= 0.0:
                        continue
                    cell_top = y_um + (mh if mh > 0.0 else rh * 0.5)
                    row_top = ry + rh
                    if y_um < row_top - 1e-9 and cell_top > ry + 1e-9:
                        s_start = max(0, int(round((x_um - rx0) / sw)))
                        s_width = max(1, int(math.ceil(mw / sw))) if mw > 0.0 else 1
                        if _mark_site_bits(row_occ_arrays[r], s_start, s_width):
                            stats.overlaps += 1
                            stats.diags.append(
                                Diag(
                                    code="E_DEF_OVERLAP",
                                    severity=DiagSeverity.ERROR,
                                    message=(
                                        f"Component '{raw_iname}' overlaps existing occupancy "
                                        f"on row {r} at site {s_start}"
                                    ),
                                    entity_kind="physical.placements",
                                )
                            )
                        if row_id == INVALID_ID:
                            row_id = r
                            site_off = s_start

            phy_id = phy.inst_id.append(iid)
            phy.inst_x.append(x_um)
            phy.inst_y.append(y_um)
            phy.inst_orient.append(int(orient))
            phy.inst_status.append(int(status))
            phy.inst_row_id.append(row_id)
            phy.inst_site_offset.append(site_off)
            phy.inst_alive.append(1)

            if iid != INVALID_ID:
                nl.inst_phy_id[iid] = phy_id
                if spare_patterns and any(
                    fnmatch.fnmatchcase(iname, pat) or fnmatch.fnmatchcase(raw_iname, pat)
                    for pat in spare_patterns
                ):
                    nl.inst_flags[iid] = int(nl.inst_flags[iid]) | int(InstFlags.SPARE)
                    phy.spare_pool_ids.append(iid)
                    stats.spares_found += 1

            if status == PlaceStatus.UNPLACED:
                stats.components_unplaced += 1
            elif status in (PlaceStatus.FIXED, PlaceStatus.COVER):
                stats.components_fixed += 1
            else:
                stats.components_placed += 1

        elif section == "BLOCKAGES" and toks[0] == "-" and len(toks) >= 2:
            if toks[1].upper() != "PLACEMENT":
                continue
            bkind = BlockageKind.HARD
            if any(t.upper() == "SOFT" for t in toks):
                bkind = BlockageKind.SOFT
            elif any(t.upper() == "PARTIAL" for t in toks):
                bkind = BlockageKind.PARTIAL
            idx = 0
            while idx < len(toks):
                if toks[idx].upper() == "RECT" and idx + 7 < len(toks):
                    bx0 = UnitConverter.dbu_to_um(float(toks[idx + 2]), dbu)
                    by0 = UnitConverter.dbu_to_um(float(toks[idx + 3]), dbu)
                    bx1 = UnitConverter.dbu_to_um(float(toks[idx + 6]), dbu)
                    by1 = UnitConverter.dbu_to_um(float(toks[idx + 7]), dbu)
                    phy.blockage_x0.append(min(bx0, bx1))
                    phy.blockage_y0.append(min(by0, by1))
                    phy.blockage_x1.append(max(bx0, bx1))
                    phy.blockage_y1.append(max(by0, by1))
                    phy.blockage_kind.append(int(bkind))
                    phy.blockage_halo.append(0.0)
                    stats.blockages += 1
                    idx += 8
                else:
                    idx += 1

    phy.row_occ_csr = CSRList.from_rows(
        [arr.tolist() for arr in row_occ_arrays], dtype=np.uint64
    )
    # If DEF rows specified STEP sx 0 without LEF macro heights, infer row height from row pitch.
    if stats.rows >= 2 and not macro_dims:
        ys_sorted = sorted({round(float(phy.row_y[i]), 6) for i in range(phy.num_rows)})
        if len(ys_sorted) >= 2:
            pitch = min(ys_sorted[i + 1] - ys_sorted[i] for i in range(len(ys_sorted) - 1))
            if pitch > 0.0:
                for i in range(phy.num_rows):
                    phy.row_site_h[i] = pitch
    _build_spatial_grid(db)
    return stats


__all__ = ["DefStats", "LefStats", "parse_def", "parse_lef"]
