"""OpenECO interactive shell (`open_timing_eco_shell>`) & unified CLI entrypoint.

Layer: L5 (cli)
Phase: P3 (expanded early for real-chip inspection on P0-P2 engines)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/cli/main.py

Original OpenECO `verb_noun` command nomenclature (212 distinct commands):
- No Synopsys/PrimeTime signature command names and zero `dmsa` terminology.
- Uses clean-room Tcl-subset execution (no eval(), no external EDA imports).
- Every command carries typed SwitchSpec definitions, mutex validation,
  phase status tags, description, examples, and auto-generated manual pages.
- Readline Tab completion completes commands, aliases, switches, file paths,
  manual topics, and live OpenECO-DB object names.

Exit codes:
- 0: closed / success
- 1: error
- 2: open violations remain
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import readline
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openeco import __architecture_id__, __architecture_version__, __version__
from openeco.db.binding import link_design
from openeco.db.checkpoint import load_checkpoint, save_checkpoint, verify_digest
from openeco.db.mim_tracker import build_mim_groups, get_mim_siblings
from openeco.db.schema import (
    INVALID_ID,
    CaseVal,
    DesignDB,
    ExcKind,
    InstFlags,
    NetFlags,
    Orient,
    PinDir,
    PinFlags,
    PlaceStatus,
    RcMode,
    UnitConverter,
    validate_invariants,
)
from openeco.engine.delay_calc import (
    lookup_lib_lut,
    reduce_net_pi,
)
from openeco.engine.drv import DrvSummary, check_all_drv, check_nets_drv
from openeco.engine.incremental import update as inc_update
from openeco.engine.timing_graph import (
    TimingGraphState,
    TimingSummary,
    build_graph,
    compute_crpr_ps,
    extract_path,
    update_full,
    vertex_id,
)
from openeco.parsers.lef_def import parse_def, parse_lef
from openeco.parsers.liberty import parse_liberty
from openeco.parsers.sdc import parse_sdc
from openeco.parsers.spef import apply_spef_overlay, parse_spef
from openeco.parsers.verilog import parse_verilog

PROMPT = "open_timing_eco_shell> "
CONT_PROMPT = "                     > "
HISTORY_FILE = Path.home() / ".openeco_history"


# ---------------------------------------------------------------------------
# Errors & Object Bag Abstraction
# ---------------------------------------------------------------------------


class ShellError(RuntimeError):
    """Structured diagnostic error raised by shell commands."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class ObjBag:
    """Typed handle bag returned by `find_*` queries (replaces collections)."""

    kind: str  # port | pin | net | inst | clk | lib | cell_def | pin_def | arc
    ids: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __str__(self) -> str:
        return f"<bag:{self.kind}[{len(self.ids)}]>"


# ---------------------------------------------------------------------------
# Declarative Command & Switch Schema (Single Source of Truth for Man Pages)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwitchSpec:
    """Typed CLI switch specification used for parsing, completion, and docs."""

    name: str  # e.g. "-limit"
    kind: str = "flag"  # flag | str | int | float | choice | obj | list | pair
    help: str = ""
    default: Any = None
    required: bool = False
    repeatable: bool = False
    choices: tuple[str, ...] = ()
    mutex_group: str = ""
    metavar: str = ""


@dataclass(frozen=True)
class ParsedArgs:
    """Validated switch values and positional arguments passed to handlers."""

    opts: dict[str, Any]
    positionals: list[Any]
    raw_args: list[Any]

    def flag(self, name: str) -> bool:
        return bool(self.opts.get(name, False))

    def get(self, name: str, default: Any = None) -> Any:
        val = self.opts.get(name)
        return default if val is None else val


CommandHandler = Callable[["ShellSession", ParsedArgs], Any]


@dataclass(frozen=True)
class CommandSpec:
    """Declarative specification for one OpenECO shell command."""

    name: str
    category: str
    phase: str
    synopsis: str
    description: str
    switches: tuple[SwitchSpec, ...] = ()
    positionals: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    see_also: tuple[str, ...] = ()
    implemented: bool = False
    arg_complete: str = ""  # "" | "file" | "cmd" | "inst" | "net" | "pin" | "port" | "cell" | "clk"
    handler: CommandHandler | None = None
    raw_script_cmd: bool = False


def _sw(
    name: str,
    kind: str = "flag",
    help_text: str = "",
    *,
    default: Any = None,
    required: bool = False,
    repeatable: bool = False,
    choices: tuple[str, ...] = (),
    mutex: str = "",
    metavar: str = "",
) -> SwitchSpec:
    return SwitchSpec(
        name=name,
        kind=kind,
        help=help_text,
        default=default,
        required=required,
        repeatable=repeatable,
        choices=choices,
        mutex_group=mutex,
        metavar=metavar,
    )


def _format_man_page(spec: CommandSpec) -> str:
    """Render a PrimeTime-style manual page straight from CommandSpec."""
    lines: list[str] = []
    status = "LIVE" if spec.implemented else f"DEFERRED ({spec.phase})"
    lines.append(f"NAME\n    {spec.name} — {spec.description.splitlines()[0]}")
    lines.append("")
    lines.append(f"SECTION / STATUS\n    {spec.category}  |  Phase: {spec.phase}  |  {status}")
    lines.append("")
    lines.append(f"SYNOPSIS\n    {spec.synopsis}")
    lines.append("")
    lines.append("DESCRIPTION")
    for line in spec.description.splitlines():
        lines.append(f"    {line}")
    if spec.switches:
        lines.append("")
        lines.append("SWITCHES")
        for sw in spec.switches:
            if sw.kind == "flag":
                sig = sw.name
            elif sw.choices:
                sig = f"{sw.name} <{'|'.join(sw.choices)}>"
            else:
                mv = sw.metavar or sw.kind.upper()
                sig = f"{sw.name} <{mv}>"
            tags: list[str] = []
            if sw.required:
                tags.append("required")
            if sw.repeatable:
                tags.append("repeatable")
            if sw.default is not None and sw.kind != "flag":
                tags.append(f"default={sw.default}")
            if sw.mutex_group:
                tags.append(f"mutex:{sw.mutex_group}")
            tag_str = f" [{', '.join(tags)}]" if tags else ""
            lines.append(f"    {sig}{tag_str}")
            lines.append(f"        {sw.help}")
    if spec.positionals:
        lines.append("")
        lines.append("POSITIONAL ARGUMENTS")
        for pos in spec.positionals:
            lines.append(f"    {pos}")
    if spec.examples:
        lines.append("")
        lines.append("EXAMPLES")
        for ex in spec.examples:
            lines.append(f"    {PROMPT}{ex}")
    if spec.see_also:
        lines.append("")
        lines.append(f"SEE ALSO\n    {', '.join(spec.see_also)}")
    return "\n".join(lines)


def _convert_switch_val(sw: SwitchSpec, raw: Any, cmd_name: str) -> Any:
    if sw.kind in ("str", "obj"):
        return raw if isinstance(raw, ObjBag) else str(raw)
    if sw.kind == "int":
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise ShellError(
                "E_CMD_ARG", f"{cmd_name} {sw.name}: expected integer, got {raw!r}"
            ) from exc
    if sw.kind == "float":
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ShellError(
                "E_CMD_ARG", f"{cmd_name} {sw.name}: expected number, got {raw!r}"
            ) from exc
        if not math.isfinite(val):
            raise ShellError(
                "E_CMD_ARG", f"{cmd_name} {sw.name}: value must be finite, got {raw!r}"
            )
        return val
    if sw.kind == "choice":
        sval = str(raw)
        if sval not in sw.choices:
            raise ShellError(
                "E_CMD_ARG",
                f"{cmd_name} {sw.name}: invalid value {sval!r}; "
                f"expected one of {', '.join(sw.choices)}",
            )
        return sval
    if sw.kind == "list":
        if isinstance(raw, list):
            return raw
        if isinstance(raw, ObjBag):
            return list(raw.ids)
        return _split_tcl_list(str(raw))
    if sw.kind == "pair":
        items = raw if isinstance(raw, list) else _split_tcl_list(str(raw))
        if len(items) != 2:
            raise ShellError(
                "E_CMD_ARG",
                f"{cmd_name} {sw.name}: expected 2 values {{a b}}, got {raw!r}",
            )
        return (float(items[0]), float(items[1]))
    return raw


def _resolve_switch(token: str, sw_map: dict[str, SwitchSpec], cmd_name: str) -> SwitchSpec:
    if token in sw_map:
        return sw_map[token]
    # PrimeTime-style unambiguous switch prefix resolution.
    matches = [s for name, s in sw_map.items() if name.startswith(token)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(sorted(m.name for m in matches))
        raise ShellError(
            "E_CMD_AMBIG_SWITCH",
            f"{cmd_name}: ambiguous switch '{token}' (matches: {names})",
        )
    raise ShellError("E_CMD_ARG", f"{cmd_name}: unknown switch '{token}'")


def parse_command_args(spec: CommandSpec, raw_args: list[Any]) -> ParsedArgs:
    """Validate switches, mutex groups, types, and defaults for one command."""
    sw_map = {s.name: s for s in spec.switches}
    opts: dict[str, Any] = {}
    for s in spec.switches:
        if s.repeatable:
            opts[s.name] = []
        elif s.kind == "flag":
            opts[s.name] = False
        else:
            opts[s.name] = s.default

    seen_mutex: dict[str, str] = {}
    positionals: list[Any] = []
    i = 0
    end_opts = False

    while i < len(raw_args):
        tok = raw_args[i]
        if not end_opts and isinstance(tok, str) and tok == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and isinstance(tok, str) and tok.startswith("-") and len(tok) > 1:
            # Allow negative numbers as positional arguments when not a known switch.
            if tok not in sw_map and (tok[1].isdigit() or tok[1] == "."):
                positionals.append(tok)
                i += 1
                continue
            sw = _resolve_switch(tok, sw_map, spec.name)
            if sw.mutex_group:
                prev = seen_mutex.get(sw.mutex_group)
                if prev is not None and prev != sw.name:
                    raise ShellError(
                        "E_CMD_MUTEX",
                        f"{spec.name}: switches '{prev}' and '{sw.name}' are mutually exclusive",
                    )
                seen_mutex[sw.mutex_group] = sw.name
            if sw.kind == "flag":
                opts[sw.name] = True
                i += 1
            else:
                if i + 1 >= len(raw_args):
                    raise ShellError(
                        "E_CMD_ARG", f"{spec.name}: switch '{sw.name}' requires a value"
                    )
                val = _convert_switch_val(sw, raw_args[i + 1], spec.name)
                if sw.repeatable:
                    opts[sw.name].append(val)
                else:
                    opts[sw.name] = val
                i += 2
        else:
            positionals.append(tok)
            i += 1

    for sw in spec.switches:
        if sw.required:
            v = opts[sw.name]
            if (sw.repeatable and not v) or (not sw.repeatable and v is None):
                raise ShellError(
                    "E_CMD_ARG", f"{spec.name}: missing required switch '{sw.name}'"
                )
    return ParsedArgs(opts=opts, positionals=positionals, raw_args=raw_args)


# ---------------------------------------------------------------------------
# Clean-Room Tcl-Subset Lexer & Arithmetic Evaluator (NO Python eval!)
# ---------------------------------------------------------------------------


def _split_tcl_list(text: str) -> list[str]:
    items: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        if text[i] == "{":
            depth = 1
            i += 1
            start = i
            while i < n and depth > 0:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            items.append(text[start : i - 1])
        elif text[i] == '"':
            i += 1
            chars: list[str] = []
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    chars.append(text[i + 1])
                    i += 2
                    continue
                chars.append(text[i])
                i += 1
            if i < n:
                i += 1
            items.append("".join(chars))
        else:
            start = i
            while i < n and not text[i].isspace():
                i += 1
            items.append(text[start:i])
    return items


def _tokenize_math(src: str) -> list[str]:
    toks: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] in ("<=", ">=", "==", "!=", "&&", "||"):
            toks.append(src[i : i + 2])
            i += 2
            continue
        if ch in "+-*/%()<>!":
            toks.append(ch)
            i += 1
            continue
        start = i
        while i < n and not src[i].isspace() and src[i] not in "+-*/%()<>!=&|":
            i += 1
        toks.append(src[start:i])
    return toks


class _MathEval:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def eval(self) -> float:
        return self._or()

    def _or(self) -> float:
        v = self._and()
        while self._peek() == "||":
            self._next()
            r = self._and()
            v = 1.0 if (v != 0.0 or r != 0.0) else 0.0
        return v

    def _and(self) -> float:
        v = self._cmp()
        while self._peek() == "&&":
            self._next()
            r = self._cmp()
            v = 1.0 if (v != 0.0 and r != 0.0) else 0.0
        return v

    def _cmp(self) -> float:
        v = self._add()
        while self._peek() in ("<", "<=", ">", ">=", "==", "!="):
            op = self._next()
            r = self._add()
            if op == "<":
                v = 1.0 if v < r else 0.0
            elif op == "<=":
                v = 1.0 if v <= r else 0.0
            elif op == ">":
                v = 1.0 if v > r else 0.0
            elif op == ">=":
                v = 1.0 if v >= r else 0.0
            elif op == "==":
                v = 1.0 if v == r else 0.0
            else:
                v = 1.0 if v != r else 0.0
        return v

    def _add(self) -> float:
        v = self._mul()
        while self._peek() in ("+", "-"):
            op = self._next()
            r = self._mul()
            v = v + r if op == "+" else v - r
        return v

    def _mul(self) -> float:
        v = self._unary()
        while self._peek() in ("*", "/", "%"):
            op = self._next()
            r = self._unary()
            if op == "*":
                v *= r
            elif op == "/":
                v /= r
            else:
                v %= r
        return v

    def _unary(self) -> float:
        p = self._peek()
        if p == "+":
            self._next()
            return self._unary()
        if p == "-":
            self._next()
            return -self._unary()
        if p == "!":
            self._next()
            return 0.0 if self._unary() != 0.0 else 1.0
        return self._primary()

    def _primary(self) -> float:
        tok = self._next()
        if tok == "(":
            v = self._or()
            if self._peek() == ")":
                self._next()
            return v
        return float(tok)


def _match_text(
    name: str,
    patterns: Sequence[str],
    *,
    use_regex: bool = False,
    icase: bool = False,
) -> bool:
    if not patterns:
        return True
    for pat in patterns:
        if use_regex:
            flags = re.IGNORECASE if icase else 0
            if re.search(pat, name, flags=flags):
                return True
        elif "*" not in pat and "?" not in pat:
            if (name.lower() == pat.lower()) if icase else (name == pat):
                return True
        else:
            if icase:
                if fnmatch.fnmatchcase(name.lower(), pat.lower()):
                    return True
            elif fnmatch.fnmatchcase(name, pat):
                return True
    return False


# ---------------------------------------------------------------------------
# Property Tables & Filter Expression Evaluator
# ---------------------------------------------------------------------------

_PROPS_BY_KIND: dict[str, tuple[str, ...]] = {
    "inst": (
        "name",
        "ref_name",
        "area",
        "leakage",
        "is_seq",
        "is_macro",
        "is_spare",
        "is_locked",
        "pin_count",
        "mim_group",
        "x",
        "y",
        "orient",
        "status",
    ),
    "pin": (
        "name",
        "dir",
        "net",
        "inst",
        "is_port",
        "is_clock",
        "is_ideal",
        "cap_rise",
        "cap_fall",
        "max_cap",
        "max_tran",
        "max_fanout",
        "at_max",
        "at_min",
        "rt_max",
        "rt_min",
        "slew_max",
        "slew_min",
        "slack_max",
        "slack_min",
        "ceff",
        "case_val",
    ),
    "port": ("name", "dir", "net", "is_clock", "is_ideal", "at_max", "slew_max", "slack_max"),
    "net": (
        "name",
        "driver",
        "load_count",
        "rc_mode",
        "total_cap",
        "pi_c1",
        "pi_r",
        "pi_c2",
        "is_clock",
        "is_ideal",
        "is_tied0",
        "is_tied1",
        "is_locked",
        "needs_eco_spef",
    ),
    "clk": ("name", "period_ps", "edge_rise_ps", "edge_fall_ps", "is_generated", "is_virtual"),
    "lib": ("name", "slew_lo", "slew_hi", "slew_derate", "nom_voltage", "nom_temp"),
    "cell_def": ("name", "area", "leakage", "family_id", "pin_count", "is_seq", "is_macro"),
    "pin_def": ("name", "dir", "cap_rise", "cap_fall", "max_cap", "max_tran", "max_fanout"),
    "arc": ("from_pin", "to_pin", "kind", "d_min", "d_max"),
}


def _get_obj_name(session: ShellSession, kind: str, oid: int) -> str:
    db = session.db
    s = db.strings
    if kind == "inst":
        return s.lookup(int(db.netlist.inst_name_str[oid]))
    if kind in ("pin", "port"):
        return s.lookup(int(db.netlist.pin_name_str[oid]))
    if kind == "net":
        return s.lookup(int(db.netlist.net_name_str[oid]))
    if kind == "clk":
        return s.lookup(int(db.constraints.clk_name_str[oid]))
    if kind == "lib":
        return s.lookup(int(db.lib.lib_name_str[oid]))
    if kind == "cell_def":
        return s.lookup(int(db.lib.cell_name_str[oid]))
    if kind == "pin_def":
        return s.lookup(int(db.lib.pin_name_str[oid]))
    if kind == "arc":
        u_pin = int(db.timing.v_pin_id[int(db.timing.arc_u[oid])])
        v_pin = int(db.timing.v_pin_id[int(db.timing.arc_v[oid])])
        return (
            f"{s.lookup(int(db.netlist.pin_name_str[u_pin]))}->"
            f"{s.lookup(int(db.netlist.pin_name_str[v_pin]))}"
        )
    return str(oid)


def _get_obj_prop(session: ShellSession, kind: str, oid: int, prop: str) -> Any:
    db = session.db
    s = db.strings
    nl = db.netlist
    lib = db.lib
    tg = db.timing
    par = db.parasitics
    phy = db.physical
    con = db.constraints

    if prop in ("name", "full_name"):
        return _get_obj_name(session, kind, oid)

    if kind == "inst":
        cid = int(nl.inst_lib_cell_id[oid])
        flags = int(nl.inst_flags[oid])
        phy_id = int(nl.inst_phy_id[oid])
        if prop == "ref_name":
            return s.lookup(int(lib.cell_name_str[cid])) if cid != INVALID_ID else ""
        if prop == "area":
            return float(lib.cell_area[cid]) if cid != INVALID_ID else 0.0
        if prop == "leakage":
            return float(lib.cell_leakage[cid]) if cid != INVALID_ID else 0.0
        if prop == "is_seq":
            return 1 if (flags & int(InstFlags.SEQ)) else 0
        if prop == "is_macro":
            return 1 if (flags & int(InstFlags.MACRO)) else 0
        if prop == "is_spare":
            return 1 if (flags & int(InstFlags.SPARE)) else 0
        if prop == "is_locked":
            return 1 if (flags & int(InstFlags.DONT_TOUCH)) else 0
        if prop == "pin_count":
            return nl.inst_pin_csr.row_len(oid)
        if prop == "mim_group":
            return int(nl.inst_mim_grp_id[oid])
        if prop == "x":
            return float(phy.inst_x[phy_id]) if phy_id != INVALID_ID else math.nan
        if prop == "y":
            return float(phy.inst_y[phy_id]) if phy_id != INVALID_ID else math.nan
        if prop == "orient":
            return Orient(int(phy.inst_orient[phy_id])).name if phy_id != INVALID_ID else ""
        if prop == "status":
            return PlaceStatus(int(phy.inst_status[phy_id])).name if phy_id != INVALID_ID else ""

    if kind in ("pin", "port"):
        flags = int(nl.pin_flags[oid])
        lpid = int(nl.pin_lib_pin_id[oid])
        v0 = vertex_id(oid, 0)
        v1 = vertex_id(oid, 1)
        has_tg = tg.num_vertices > v1
        if prop == "dir":
            return PinDir(int(nl.pin_dir[oid])).name.lower()
        if prop == "net":
            nid = int(nl.pin_net_id[oid])
            return s.lookup(int(nl.net_name_str[nid])) if nid != INVALID_ID else ""
        if prop == "inst":
            iid = int(nl.pin_inst_id[oid])
            return s.lookup(int(nl.inst_name_str[iid])) if iid != INVALID_ID else ""
        if prop == "is_port":
            return 1 if (flags & int(PinFlags.PORT)) else 0
        if prop == "is_clock":
            return 1 if (flags & int(PinFlags.CLOCK)) else 0
        if prop == "is_ideal":
            return 1 if (flags & int(PinFlags.IDEAL)) else 0
        if prop == "cap_rise":
            return float(lib.pin_cap_rise[lpid]) if lpid != INVALID_ID else 0.0
        if prop == "cap_fall":
            return float(lib.pin_cap_fall[lpid]) if lpid != INVALID_ID else 0.0
        if prop == "max_cap":
            return float(lib.pin_max_cap[lpid]) if lpid != INVALID_ID else math.nan
        if prop == "max_tran":
            return float(lib.pin_max_tran[lpid]) if lpid != INVALID_ID else math.nan
        if prop == "max_fanout":
            return float(lib.pin_max_fanout[lpid]) if lpid != INVALID_ID else math.nan
        if prop == "case_val":
            return int(con.case_val[oid]) if oid < len(con.case_val) else int(CaseVal.UNSET)
        if has_tg:
            if prop == "at_max":
                return max(float(tg.at_max[v0]), float(tg.at_max[v1]))
            if prop == "at_min":
                return min(float(tg.at_min[v0]), float(tg.at_min[v1]))
            if prop == "rt_max":
                return min(float(tg.rt_max[v0]), float(tg.rt_max[v1]))
            if prop == "rt_min":
                return max(float(tg.rt_min[v0]), float(tg.rt_min[v1]))
            if prop == "slew_max":
                return max(float(tg.slew_max[v0]), float(tg.slew_max[v1]))
            if prop == "slew_min":
                return min(float(tg.slew_min[v0]), float(tg.slew_min[v1]))
            if prop == "ceff":
                return max(float(tg.ceff[v0]), float(tg.ceff[v1]))
            if prop == "slack_max":
                return min(
                    float(tg.rt_max[v0]) - float(tg.at_max[v0]),
                    float(tg.rt_max[v1]) - float(tg.at_max[v1]),
                )
            if prop == "slack_min":
                return min(
                    float(tg.at_min[v0]) - float(tg.rt_min[v0]),
                    float(tg.at_min[v1]) - float(tg.rt_min[v1]),
                )

    if kind == "net":
        flags = int(nl.net_flags[oid])
        rc_nid = int(nl.net_rc_net_id[oid])
        if prop == "driver":
            dp = int(nl.net_drv_pin_id[oid])
            return s.lookup(int(nl.pin_name_str[dp])) if dp != INVALID_ID else ""
        if prop == "load_count":
            return nl.net_loads_csr.row_len(oid)
        if prop == "rc_mode":
            return RcMode(int(par.net_rc_mode[rc_nid])).name if rc_nid != INVALID_ID else "ZERO"
        if prop == "total_cap":
            if rc_nid != INVALID_ID:
                return float(par.total_cap[rc_nid])
            return reduce_net_pi(oid, db, update_cache=False).total_cap_pf
        if prop == "pi_c1":
            return float(par.pi_c1[rc_nid]) if rc_nid != INVALID_ID else 0.0
        if prop == "pi_r":
            return float(par.pi_r[rc_nid]) if rc_nid != INVALID_ID else 0.0
        if prop == "pi_c2":
            return float(par.pi_c2[rc_nid]) if rc_nid != INVALID_ID else 0.0
        if prop == "is_clock":
            return 1 if (flags & int(NetFlags.CLOCK)) else 0
        if prop == "is_ideal":
            return 1 if (flags & int(NetFlags.IDEAL)) else 0
        if prop == "is_tied0":
            return 1 if (flags & int(NetFlags.TIED0)) else 0
        if prop == "is_tied1":
            return 1 if (flags & int(NetFlags.TIED1)) else 0
        if prop == "is_locked":
            return 1 if (flags & int(NetFlags.DONT_TOUCH)) else 0
        if prop == "needs_eco_spef":
            return 1 if (flags & int(NetFlags.NEEDS_ECO_SPEF)) else 0

    if kind == "clk":
        if prop == "period_ps":
            return float(con.clk_period[oid])
        if prop == "edge_rise_ps":
            return float(con.clk_edge_rise[oid])
        if prop == "edge_fall_ps":
            return float(con.clk_edge_fall[oid])
        if prop == "is_generated":
            return int(con.clk_is_generated[oid])
        if prop == "is_virtual":
            return int(con.clk_is_virtual[oid])

    if kind == "lib":
        if prop == "slew_lo":
            return float(lib.lib_slew_thresh_lo[oid])
        if prop == "slew_hi":
            return float(lib.lib_slew_thresh_hi[oid])
        if prop == "slew_derate":
            return float(lib.lib_slew_derate[oid])
        if prop == "nom_voltage":
            return float(lib.lib_nom_voltage[oid])
        if prop == "nom_temp":
            return float(lib.lib_nom_temp[oid])

    if kind == "cell_def":
        flags = int(lib.cell_flags[oid])
        if prop == "area":
            return float(lib.cell_area[oid])
        if prop == "leakage":
            return float(lib.cell_leakage[oid])
        if prop == "family_id":
            return int(lib.cell_family_id[oid])
        if prop == "pin_count":
            return lib.cell_pin_csr.row_len(oid)
        if prop == "is_seq":
            return 1 if (flags & int(InstFlags.SEQ)) else 0
        if prop == "is_macro":
            return 1 if (flags & int(InstFlags.MACRO)) else 0

    if kind == "pin_def":
        if prop == "dir":
            return PinDir(int(lib.pin_dir[oid])).name.lower()
        if prop == "cap_rise":
            return float(lib.pin_cap_rise[oid])
        if prop == "cap_fall":
            return float(lib.pin_cap_fall[oid])
        if prop == "max_cap":
            return float(lib.pin_max_cap[oid])
        if prop == "max_tran":
            return float(lib.pin_max_tran[oid])
        if prop == "max_fanout":
            return float(lib.pin_max_fanout[oid])

    if kind == "arc":
        if prop == "from_pin":
            return s.lookup(int(nl.pin_name_str[int(tg.v_pin_id[int(tg.arc_u[oid])])]))
        if prop == "to_pin":
            return s.lookup(int(nl.pin_name_str[int(tg.v_pin_id[int(tg.arc_v[oid])])]))
        if prop == "d_min":
            return float(tg.arc_d_min[oid])
        if prop == "d_max":
            return float(tg.arc_d_max[oid])

    raise ShellError("E_PROP_UNKNOWN", f"Unknown property '{prop}' for object kind '{kind}'")


def _eval_prop_expr(session: ShellSession, kind: str, oid: int, expr: str) -> bool:
    """Evaluate simple property predicates like 'is_seq == 1 && area > 2.0'."""
    for or_part in expr.split("||"):
        and_ok = True
        for clause in or_part.split("&&"):
            c = clause.strip()
            if not c:
                continue
            matched = False
            for op in ("==", "!=", ">=", "<=", "~=", ">", "<"):
                if op in c:
                    lhs_s, rhs_s = c.split(op, 1)
                    lhs = _get_obj_prop(session, kind, oid, lhs_s.strip())
                    rhs_raw = rhs_s.strip().strip('"').strip("'")
                    if op == "~=":
                        matched = fnmatch.fnmatchcase(str(lhs), rhs_raw)
                    elif op in (">", "<", ">=", "<="):
                        try:
                            lv, rv = float(lhs), float(rhs_raw)
                        except (TypeError, ValueError):
                            matched = False
                            break
                        if op == ">":
                            matched = lv > rv
                        elif op == "<":
                            matched = lv < rv
                        elif op == ">=":
                            matched = lv >= rv
                        else:
                            matched = lv <= rv
                    else:
                        if isinstance(lhs, (int, float)) and not isinstance(lhs, bool):
                            try:
                                eq = float(lhs) == float(rhs_raw)
                            except ValueError:
                                eq = str(lhs) == rhs_raw
                        else:
                            eq = str(lhs) == rhs_raw
                        matched = eq if op == "==" else (not eq)
                    break
            else:
                # Truthy bare property check
                matched = bool(_get_obj_prop(session, kind, oid, c))
            if not matched:
                and_ok = False
                break
        if and_ok:
            return True
    return False


# ---------------------------------------------------------------------------
# Shell Session & Clean-Room Execution Engine
# ---------------------------------------------------------------------------


@dataclass
class ShellSession:
    """Interactive OpenECO shell session holding live DB, state, docs, and vars."""

    db: DesignDB = field(default_factory=DesignDB)
    tg_state: TimingGraphState | None = None
    summary: TimingSummary | None = None
    drv_summary: DrvSummary | None = None
    registry: dict[str, CommandSpec] = field(default_factory=dict)
    vars: dict[str, Any] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    app_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "prompt": PROMPT,
            "digits": 4,
            "default_input_slew_ps": 0.0,
            "time_display_unit": "ns",
            "max_complete_items": 200,
        }
    )
    history: list[str] = field(default_factory=list)
    procs: dict[str, tuple[list[str], str]] = field(default_factory=dict)
    muted_diags: set[str] = field(default_factory=set)
    current_scope: str = ""
    start_time: float = field(default_factory=time.perf_counter)
    current_dir: Path = field(default_factory=Path.cwd)
    last_output: str = ""
    exit_requested: bool = False
    exit_code: int = 0

    def emit(self, text: str) -> str:
        self.last_output = text
        return text

    def _subst_word(self, raw: str) -> Any:
        if "$" not in raw and "[" not in raw and "\\" not in raw:
            return raw

        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            depth = 0
            single = True
            for idx, ch in enumerate(stripped):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0 and idx != len(stripped) - 1:
                        single = False
                        break
            if single and depth == 0:
                return self.eval_script(stripped[1:-1])

        if stripped.startswith("$") and stripped.count("$") == 1 and "[" not in stripped:
            vname = stripped[1:]
            if vname.startswith("{") and vname.endswith("}"):
                vname = vname[1:-1]
            if vname.replace("_", "").isalnum():
                if vname not in self.vars:
                    raise ShellError("E_SHELL_VAR", f"Undefined variable '${vname}'")
                return self.vars[vname]

        out: list[str] = []
        i = 0
        n = len(raw)
        while i < n:
            ch = raw[i]
            if ch == "\\" and i + 1 < n:
                nxt = raw[i + 1]
                out.append("\n" if nxt == "n" else ("\t" if nxt == "t" else nxt))
                i += 2
                continue
            if ch == "$":
                i += 1
                if i < n and raw[i] == "{":
                    end = raw.find("}", i + 1)
                    if end < 0:
                        raise ShellError("E_SHELL_SYNTAX", "Unterminated ${var}")
                    vname = raw[i + 1 : end]
                    i = end + 1
                else:
                    start = i
                    while i < n and (raw[i].isalnum() or raw[i] == "_"):
                        i += 1
                    vname = raw[start:i]
                if not vname:
                    out.append("$")
                    continue
                if vname not in self.vars:
                    raise ShellError("E_SHELL_VAR", f"Undefined variable '${vname}'")
                out.append(str(self.vars[vname]))
                continue
            if ch == "[":
                depth = 1
                i += 1
                start = i
                while i < n and depth > 0:
                    if raw[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if raw[i] == "[":
                        depth += 1
                    elif raw[i] == "]":
                        depth -= 1
                    i += 1
                if depth != 0:
                    raise ShellError("E_SHELL_SYNTAX", "Unterminated [command]")
                out.append(str(self.eval_script(raw[start : i - 1])))
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def _parse_commands(self, script: str) -> list[list[tuple[str, bool]]]:
        cmds: list[list[tuple[str, bool]]] = []
        n = len(script)
        i = 0
        while i < n:
            while i < n and script[i] in " \t\r\n;":
                i += 1
            if i >= n:
                break
            if script[i] == "#":
                while i < n and script[i] != "\n":
                    i += 1
                continue
            words: list[tuple[str, bool]] = []
            while i < n:
                while i < n and script[i] in " \t":
                    i += 1
                if i >= n or script[i] in "\r\n;":
                    if i < n:
                        i += 1
                    break
                if script[i] == "\\" and i + 1 < n and script[i + 1] == "\n":
                    i += 2
                    continue
                if script[i] == "{":
                    depth = 1
                    i += 1
                    start = i
                    while i < n and depth > 0:
                        if script[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if script[i] == "{":
                            depth += 1
                        elif script[i] == "}":
                            depth -= 1
                        i += 1
                    if depth != 0:
                        raise ShellError("E_SHELL_SYNTAX", "Unterminated '{' brace block")
                    words.append((script[start : i - 1], False))
                elif script[i] == '"':
                    i += 1
                    chars: list[str] = []
                    while i < n and script[i] != '"':
                        if script[i] == "\\" and i + 1 < n:
                            chars.append(script[i])
                            chars.append(script[i + 1])
                            i += 2
                            continue
                        chars.append(script[i])
                        i += 1
                    if i >= n:
                        raise ShellError("E_SHELL_SYNTAX", "Unterminated '\"' string")
                    i += 1
                    words.append(("".join(chars), True))
                else:
                    chars = []
                    bdepth = 0
                    while i < n:
                        c = script[i]
                        if c == "\\" and i + 1 < n and script[i + 1] == "\n":
                            break
                        if bdepth == 0 and c in " \t\r\n;":
                            break
                        if c == "[":
                            bdepth += 1
                        elif c == "]" and bdepth > 0:
                            bdepth -= 1
                        chars.append(c)
                        i += 1
                    words.append(("".join(chars), True))
            if words:
                cmds.append(words)
        return cmds

    def eval_script(self, script: str) -> Any:
        last: Any = ""
        for raw_words in self._parse_commands(script):
            cmd_name = str(
                self._subst_word(raw_words[0][0]) if raw_words[0][1] else raw_words[0][0]
            )
            if cmd_name in self.aliases:
                expanded = self.aliases[cmd_name]
                rest = " ".join(w for w, _ in raw_words[1:])
                last = self.eval_script(f"{expanded} {rest}".strip())
                continue
            if cmd_name in self.procs:
                params, body = self.procs[cmd_name]
                call_args = [
                    self._subst_word(w) if sub else w for w, sub in raw_words[1:]
                ]
                if len(call_args) != len(params):
                    raise ShellError(
                        "E_CMD_ARG",
                        f"{cmd_name}: expected {len(params)} args, got {len(call_args)}",
                    )
                saved = {p: self.vars.get(p) for p in params}
                had = {p: (p in self.vars) for p in params}
                try:
                    for p, v in zip(params, call_args, strict=True):
                        self.vars[p] = v
                    last = self.eval_script(body)
                finally:
                    for p in params:
                        if had[p]:
                            self.vars[p] = saved[p]
                        else:
                            self.vars.pop(p, None)
                continue

            spec = self.registry.get(cmd_name)
            if spec is None:
                raise ShellError(
                    "E_CMD_UNKNOWN",
                    f"Unknown command '{cmd_name}'. Try 'shell_help' or 'doc_find <kw>'.",
                )
            if spec.raw_script_cmd:
                raw_payload = [w for w, _ in raw_words[1:]]
                last = spec.handler(self, ParsedArgs({}, raw_payload, raw_words[1:]))  # type: ignore[misc]
                continue

            # Support universal `-help` / `--help` on every command!
            raw_tokens = raw_words[1:]
            if any(w in ("-help", "--help") for w, _ in raw_tokens):
                last = _format_man_page(spec)
                continue

            args = [self._subst_word(w) if sub else w for w, sub in raw_tokens]
            # Support trailing `> path` / `>> path` output redirection.
            redir_path: Path | None = None
            redir_append = False
            if len(args) >= 2 and args[-2] in (">", ">>"):
                redir_append = args[-2] == ">>"
                redir_path = Path(str(args[-1]))
                args = args[:-2]

            parsed = parse_command_args(spec, args)
            if not spec.implemented or spec.handler is None:
                raise ShellError(
                    "E_CMD_DEFERRED",
                    f"Command '{spec.name}' is scheduled for {spec.phase} "
                    f"(not yet implemented). Run 'doc_page {spec.name}' for its spec.",
                )
            last = spec.handler(self, parsed)
            if redir_path is not None:
                mode = "a" if redir_append else "w"
                redir_path.parent.mkdir(parents=True, exist_ok=True)
                with redir_path.open(mode, encoding="utf-8") as fh:
                    fh.write(str(last) + "\n")
                last = ""
        return last

    def fmt_time(self, ps: float) -> str:
        digits = int(self.app_cfg["digits"])
        unit = str(self.app_cfg["time_display_unit"])
        if not math.isfinite(ps):
            return str(ps)
        scale = 1e-3 if unit == "ns" else 1.0
        return f"{ps * scale:.{digits}f}{unit}"


# ---------------------------------------------------------------------------
# Live Command Handlers (P0-P2 Backed)
# ---------------------------------------------------------------------------


def _ensure_graph(s: ShellSession) -> TimingGraphState:
    if s.tg_state is None:
        s.tg_state = build_graph(s.db)
    return s.tg_state


def _ensure_timing(s: ShellSession) -> tuple[TimingGraphState, TimingSummary]:
    if s.tg_state is None or s.summary is None:
        s.tg_state, s.summary = update_full(
            s.db, s.tg_state, default_input_slew_ps=float(s.app_cfg["default_input_slew_ps"])
        )
    return s.tg_state, s.summary


def _resolve_bag(val: Any, kind: str, s: ShellSession) -> ObjBag:
    if isinstance(val, ObjBag):
        return val
    names = val if isinstance(val, list) else _split_tcl_list(str(val))
    return _query_objects(s, kind, names, use_regex=False, icase=False)


def _query_objects(
    s: ShellSession,
    kind: str,
    patterns: Sequence[str],
    *,
    use_regex: bool = False,
    icase: bool = False,
    filter_expr: str = "",
    only_ports: bool = False,
) -> ObjBag:
    db = s.db
    st = db.strings
    nl = db.netlist
    lib = db.lib
    con = db.constraints
    ids: list[int] = []

    if kind == "inst":
        for iid in range(nl.num_insts):
            if int(nl.inst_alive[iid]) == 0:
                continue
            name = st.lookup(int(nl.inst_name_str[iid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(iid)
    elif kind in ("pin", "port"):
        for pid in range(nl.num_pins):
            if int(nl.pin_alive[pid]) == 0:
                continue
            if (kind == "port" or only_ports) and not (int(nl.pin_flags[pid]) & int(PinFlags.PORT)):
                continue
            name = st.lookup(int(nl.pin_name_str[pid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(pid)
    elif kind == "net":
        for nid in range(nl.num_nets):
            if int(nl.net_alive[nid]) == 0:
                continue
            name = st.lookup(int(nl.net_name_str[nid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(nid)
    elif kind == "clk":
        for cid in range(con.num_clocks):
            if int(con.clk_alive[cid]) == 0:
                continue
            name = st.lookup(int(con.clk_name_str[cid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(cid)
    elif kind == "lib":
        for lid in range(lib.num_libs):
            name = st.lookup(int(lib.lib_name_str[lid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(lid)
    elif kind == "cell_def":
        for cid in range(lib.num_cells):
            if int(lib.cell_alive[cid]) == 0:
                continue
            name = st.lookup(int(lib.cell_name_str[cid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(cid)
    elif kind == "pin_def":
        for pid in range(lib.num_pins):
            if int(lib.pin_alive[pid]) == 0:
                continue
            name = st.lookup(int(lib.pin_name_str[pid]))
            if _match_text(name, patterns, use_regex=use_regex, icase=icase):
                ids.append(pid)

    if filter_expr:
        ids = [oid for oid in ids if _eval_prop_expr(s, kind, oid, filter_expr)]
    return ObjBag(kind, tuple(ids))


# --- A. Shell / Docs / Config ---
def _h_doc_page(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "doc_page requires a command name")
    name = str(a.positionals[0])
    spec = s.registry.get(name)
    if spec is None:
        raise ShellError("E_CMD_UNKNOWN", f"No manual page for '{name}'")
    return _format_man_page(spec)


def _h_doc_find(s: ShellSession, a: ParsedArgs) -> str:
    kw = str(a.positionals[0]).lower() if a.positionals else ""
    hits = [
        f"{sp.name:24s} [{sp.phase:2s}{' LIVE' if sp.implemented else '     '}] "
        f"{sp.description.splitlines()[0]}"
        for sp in sorted(s.registry.values(), key=lambda x: x.name)
        if not kw
        or kw in sp.name.lower()
        or kw in sp.description.lower()
        or any(kw in sw.name.lower() or kw in sw.help.lower() for sw in sp.switches)
    ]
    return "\n".join(hits) if hits else f"No commands matching '{kw}'."


def _h_doc_index(s: ShellSession, a: ParsedArgs) -> str:
    phase = a.get("-phase")
    sec = a.get("-section")
    items = [
        sp
        for sp in sorted(s.registry.values(), key=lambda x: (x.category, x.name))
        if (not phase or sp.phase == phase)
        and (not sec or sec.lower() in sp.category.lower())
    ]
    if a.flag("-json"):
        return json.dumps(
            [
                {
                    "name": sp.name,
                    "category": sp.category,
                    "phase": sp.phase,
                    "implemented": sp.implemented,
                    "summary": sp.description.splitlines()[0],
                }
                for sp in items
            ],
            indent=2,
        )
    return "\n".join(
        f"{sp.name:24s} {sp.category:18s} {sp.phase:2s} "
        f"{'LIVE' if sp.implemented else 'DEFERRED'}"
        for sp in items
    )


def _h_doc_export(s: ShellSession, a: ParsedArgs) -> str:
    out_dir = Path(str(a.get("-dir")))
    fmt = str(a.get("-format", "md"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in s.registry.values():
        ext = "md" if fmt == "md" else "txt"
        body = _format_man_page(sp)
        if fmt == "md":
            body = f"# `{sp.name}`\n\n```text\n{body}\n```\n"
        (out_dir / f"{sp.name}.{ext}").write_text(body, encoding="utf-8")
    return f"Exported {len(s.registry)} manual pages to {out_dir}"


def _h_shell_help(s: ShellSession, a: ParsedArgs) -> str:
    pat = str(a.positionals[0]) if a.positionals else "*"
    specs = [
        sp
        for sp in sorted(s.registry.values(), key=lambda x: x.name)
        if fnmatch.fnmatchcase(sp.name, pat)
    ]
    if not a.flag("-all") and not a.positionals:
        by_cat: dict[str, list[str]] = {}
        for sp in specs:
            by_cat.setdefault(sp.category, []).append(sp.name)
        lines = [
            f"OpenECO {__version__} ({len(s.registry)} commands). "
            "Use 'doc_page <cmd>', 'doc_find <kw>', or Tab completion."
        ]
        for cat in sorted(by_cat):
            lines.append(f"\n[{cat}] ({len(by_cat[cat])})")
            lines.append("  " + ", ".join(by_cat[cat]))
        return "\n".join(lines)
    return "\n".join(
        f"{sp.name:24s} [{sp.phase}{' LIVE' if sp.implemented else ' DEF '}] "
        f"{sp.description.splitlines()[0]}"
        for sp in specs
    )


def _h_shell_ver(s: ShellSession, a: ParsedArgs) -> str:
    payload = {
        "name": "OpenECO",
        "version": __version__,
        "architecture_id": __architecture_id__,
        "architecture_version": __architecture_version__,
        "commands": len(s.registry),
    }
    if a.flag("-json"):
        return json.dumps(payload, indent=2)
    return (
        f"OpenECO {__version__} ({__architecture_id__} {__architecture_version__}) "
        f"— {len(s.registry)} commands"
    )


def _h_shell_exit(s: ShellSession, a: ParsedArgs) -> str:
    s.exit_requested = True
    s.exit_code = int(a.positionals[0]) if a.positionals else 0
    return ""


def _h_shell_hist(s: ShellSession, a: ParsedArgs) -> str:
    if a.flag("-clear"):
        s.history.clear()
        return "History cleared."
    cnt = int(a.get("-count", 20))
    return "\n".join(f"{idx}: {cmd}" for idx, cmd in enumerate(s.history[-cnt:], start=1))


def _h_shell_alias(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        return "\n".join(f"{k} -> {v}" for k, v in sorted(s.aliases.items()))
    if len(a.positionals) == 1:
        return s.aliases.get(str(a.positionals[0]), "")
    name = str(a.positionals[0])
    s.aliases[name] = " ".join(str(x) for x in a.positionals[1:])
    return f"alias {name} -> {s.aliases[name]}"


def _h_shell_unalias(s: ShellSession, a: ParsedArgs) -> str:
    if a.positionals:
        s.aliases.pop(str(a.positionals[0]), None)
    return ""


def _h_shell_run(s: ShellSession, a: ParsedArgs) -> Any:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "shell_run requires a script path")
    p = Path(str(a.positionals[0]))
    if not p.is_absolute():
        p = s.current_dir / p
    if not p.is_file():
        raise ShellError("E_IO", f"Script not found: {p}")
    prev_dir = s.current_dir
    s.current_dir = p.parent
    try:
        text = p.read_text(encoding="utf-8", errors="strict")
        if a.flag("-echo"):
            print(text)
        return s.eval_script(text)
    finally:
        s.current_dir = prev_dir


def _h_shell_echo(s: ShellSession, a: ParsedArgs) -> str:
    _ = s
    text = " ".join(str(x) for x in a.positionals)
    return text


def _h_shell_tee(s: ShellSession, a: ParsedArgs) -> str:
    block = str(a.positionals[0]) if a.positionals else ""
    out = str(s.eval_script(block))
    fpath = a.get("-file")
    if fpath:
        mode = "a" if a.flag("-append") else "w"
        p = Path(str(fpath))
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open(mode, encoding="utf-8") as fh:
            fh.write(out + "\n")
    return out


def _h_shell_cfg_set(s: ShellSession, a: ParsedArgs) -> Any:
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "shell_cfg_set requires <key> <value>")
    k = str(a.positionals[0])
    v = a.positionals[1]
    s.app_cfg[k] = v
    return v


def _h_shell_cfg_get(s: ShellSession, a: ParsedArgs) -> Any:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "shell_cfg_get requires <key>")
    return s.app_cfg.get(str(a.positionals[0]), "")


def _h_shell_cfg_list(s: ShellSession, a: ParsedArgs) -> str:
    pat = str(a.positionals[0]) if a.positionals else "*"
    return "\n".join(
        f"{k} = {v}"
        for k, v in sorted(s.app_cfg.items())
        if fnmatch.fnmatchcase(k, pat)
    )


def _h_shell_cfg_reset(s: ShellSession, a: ParsedArgs) -> str:
    defaults = {
        "prompt": PROMPT,
        "digits": 4,
        "default_input_slew_ps": 0.0,
        "time_display_unit": "ns",
        "max_complete_items": 200,
    }
    if a.positionals:
        k = str(a.positionals[0])
        if k in defaults:
            s.app_cfg[k] = defaults[k]
    else:
        s.app_cfg.update(defaults)
    return "Configuration reset."


def _h_shell_time(s: ShellSession, a: ParsedArgs) -> str:
    elapsed = time.perf_counter() - s.start_time
    if a.flag("-reset"):
        s.start_time = time.perf_counter()
    if a.flag("-json"):
        return json.dumps({"elapsed_s": elapsed}, indent=2)
    return f"elapsed={elapsed:.3f}s"


def _h_shell_mem(s: ShellSession, a: ParsedArgs) -> str:
    _ = s
    rss_kb = 0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
    rss_mb = rss_kb / 1024.0
    if a.flag("-json"):
        return json.dumps({"rss_mb": rss_mb}, indent=2)
    return f"rss={rss_mb:.2f} MB"


def _h_shell_diag(s: ShellSession, a: ParsedArgs) -> str:
    if a.get("-mute"):
        s.muted_diags.add(str(a.get("-mute")))
    if a.get("-unmute"):
        s.muted_diags.discard(str(a.get("-unmute")))
    if a.flag("-list") or (not a.get("-mute") and not a.get("-unmute")):
        return "muted=" + (",".join(sorted(s.muted_diags)) or "(none)")
    return "updated"


# --- B. Scripting Primitives (raw_script_cmd=True) ---
def _h_var_set(s: ShellSession, a: ParsedArgs) -> Any:
    raw = a.raw_args
    if len(raw) == 1:
        return s.vars[str(s._subst_word(raw[0][0]) if raw[0][1] else raw[0][0])]
    if len(raw) == 2:
        k = str(s._subst_word(raw[0][0]) if raw[0][1] else raw[0][0])
        v = s._subst_word(raw[1][0]) if raw[1][1] else raw[1][0]
        s.vars[k] = v
        return v
    raise ShellError("E_CMD_ARG", "var_set requires <name> [value]")


def _h_var_del(s: ShellSession, a: ParsedArgs) -> str:
    for w, sub in a.raw_args:
        s.vars.pop(str(s._subst_word(w) if sub else w), None)
    return ""


def _h_math_eval(s: ShellSession, a: ParsedArgs) -> Any:
    expr = " ".join(str(s._subst_word(w) if sub else w) for w, sub in a.raw_args)
    val = _MathEval(_tokenize_math(expr)).eval()
    return int(val) if val.is_integer() else val


def _h_seq_make(s: ShellSession, a: ParsedArgs) -> list[Any]:
    return [s._subst_word(w) if sub else w for w, sub in a.raw_args]


def _h_seq_len(s: ShellSession, a: ParsedArgs) -> int:
    v = s._subst_word(a.raw_args[0][0]) if a.raw_args[0][1] else a.raw_args[0][0]
    return len(v) if isinstance(v, (list, ObjBag, tuple)) else len(_split_tcl_list(str(v)))


def _h_seq_at(s: ShellSession, a: ParsedArgs) -> Any:
    v = s._subst_word(a.raw_args[0][0]) if a.raw_args[0][1] else a.raw_args[0][0]
    idx = int(s._subst_word(a.raw_args[1][0]) if a.raw_args[1][1] else a.raw_args[1][0])
    seq = list(v) if isinstance(v, (list, ObjBag, tuple)) else _split_tcl_list(str(v))
    return seq[idx] if 0 <= idx < len(seq) else ""


def _h_seq_push(s: ShellSession, a: ParsedArgs) -> list[Any]:
    name = str(s._subst_word(a.raw_args[0][0]) if a.raw_args[0][1] else a.raw_args[0][0])
    cur = s.vars.get(name, [])
    lst = list(cur) if isinstance(cur, list) else _split_tcl_list(str(cur))
    for w, sub in a.raw_args[1:]:
        lst.append(s._subst_word(w) if sub else w)
    s.vars[name] = lst
    return lst


def _h_seq_sort(s: ShellSession, a: ParsedArgs) -> list[Any]:
    v = s._subst_word(a.raw_args[0][0]) if a.raw_args[0][1] else a.raw_args[0][0]
    seq = list(v) if isinstance(v, (list, tuple)) else _split_tcl_list(str(v))
    return sorted(seq, key=str)


def _h_seq_join(s: ShellSession, a: ParsedArgs) -> str:
    return " ".join(str(s._subst_word(w) if sub else w) for w, sub in a.raw_args)


def _h_str_op(s: ShellSession, a: ParsedArgs) -> Any:
    vals = [s._subst_word(w) if sub else w for w, sub in a.raw_args]
    if not vals:
        return ""
    op = str(vals[0])
    if op == "len" and len(vals) >= 2:
        return len(str(vals[1]))
    if op == "eq" and len(vals) >= 3:
        return 1 if str(vals[1]) == str(vals[2]) else 0
    if op == "match" and len(vals) >= 3:
        return 1 if fnmatch.fnmatchcase(str(vals[2]), str(vals[1])) else 0
    if op == "upper" and len(vals) >= 2:
        return str(vals[1]).upper()
    if op == "lower" and len(vals) >= 2:
        return str(vals[1]).lower()
    raise ShellError("E_CMD_ARG", f"str_op: unsupported op '{op}'")


def _h_branch_if(s: ShellSession, a: ParsedArgs) -> Any:
    raw = a.raw_args
    idx = 0
    while idx < len(raw):
        cond_s = str(s._subst_word(raw[idx][0]))
        idx += 1
        if idx >= len(raw):
            raise ShellError("E_CMD_ARG", "branch_if: missing body block")
        body = raw[idx][0]
        idx += 1
        if _MathEval(_tokenize_math(cond_s)).eval() != 0.0:
            return s.eval_script(body)
        if idx < len(raw):
            kw = str(raw[idx][0])
            if kw == "elif":
                idx += 1
                continue
            if kw == "else":
                idx += 1
                return s.eval_script(raw[idx][0])
    return ""


def _h_loop_each(s: ShellSession, a: ParsedArgs) -> Any:
    if len(a.raw_args) != 3:
        raise ShellError("E_CMD_ARG", "loop_each requires <var> <seq> {block}")
    vname = str(a.raw_args[0][0])
    seq_val = s._subst_word(a.raw_args[1][0]) if a.raw_args[1][1] else a.raw_args[1][0]
    body = a.raw_args[2][0]
    if isinstance(seq_val, ObjBag):
        items: list[Any] = list(seq_val.ids)
    elif isinstance(seq_val, list):
        items = seq_val
    else:
        items = _split_tcl_list(str(seq_val))
    last: Any = ""
    for item in items:
        s.vars[vname] = item
        last = s.eval_script(body)
    return last


def _h_fn_def(s: ShellSession, a: ParsedArgs) -> str:
    if len(a.raw_args) != 3:
        raise ShellError("E_CMD_ARG", "fn_def requires <name> {params} {body}")
    name = str(a.raw_args[0][0])
    params = _split_tcl_list(a.raw_args[1][0])
    body = a.raw_args[2][0]
    s.procs[name] = (params, body)
    return f"defined {name}({', '.join(params)})"


def _h_run_os(s: ShellSession, a: ParsedArgs) -> str:
    cmd = [str(s._subst_word(w) if sub else w) for w, sub in a.raw_args]
    if not cmd:
        raise ShellError("E_CMD_ARG", "run_os requires a command")
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return (res.stdout + res.stderr).rstrip("\n")


# --- C. Input / Snapshot / Overview ---
def _h_load_lib(s: ShellSession, a: ParsedArgs) -> str:
    paths = [str(p) for p in a.positionals]
    if not paths:
        raise ShellError("E_CMD_ARG", "load_lib requires one or more .lib paths")
    st = parse_liberty(paths, s.db)
    s.tg_state = None
    s.summary = None
    return (
        f"libs={st.libraries} cells={st.cells} pins={st.pins} "
        f"arcs={st.arcs} luts={st.luts} families={st.families}"
    )


def _h_load_netlist(s: ShellSession, a: ParsedArgs) -> str:
    paths = [str(p) for p in a.positionals]
    top = a.get("-top")
    if not paths or not top:
        raise ShellError("E_CMD_ARG", "load_netlist requires -top <module> and .v paths")
    st = parse_verilog(paths, str(top), s.db)
    s.tg_state = None
    s.summary = None
    return (
        f"mods={st.modules} leaf={st.leaf_insts} hier={st.hier_insts} "
        f"blackbox={st.blackbox_insts} pins={st.pins} nets={st.nets} assigns={st.assigns}"
    )


def _h_load_rules(s: ShellSession, a: ParsedArgs) -> str:
    paths = [str(p) for p in a.positionals]
    if not paths:
        raise ShellError("E_CMD_ARG", "load_rules requires one or more .sdc paths")
    st = parse_sdc(paths, s.db)
    s.summary = None
    return (
        f"cmds={st.commands_executed} clks={st.clocks} gclks={st.generated_clocks} "
        f"io={st.io_delays} exc={st.exceptions} unsupported={st.unsupported_commands}"
    )


def _h_load_rc(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_rc requires a .spef path")
    path = str(a.positionals[0])
    if a.flag("-overlay"):
        dirty = apply_spef_overlay(path, s.db)
        return f"overlay_dirty_nets={len(dirty)}"
    st = parse_spef(path, s.db)
    s.summary = None
    return (
        f"nets={st.nets_matched}/{st.nets_parsed} nodes={st.nodes_added} "
        f"res={st.resistors_added} ccap={st.coupling_caps_added}"
    )


def _h_load_tech_geom(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_tech_geom requires one or more .lef paths")
    st = parse_lef([str(p) for p in a.positionals], s.db)
    return f"macros={st.macros} sites={st.sites} obs_rects={st.obs_rects}"


def _h_load_floorplan(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_floorplan requires a .def path")
    st = parse_def(str(a.positionals[0]), s.db, spare_patterns=tuple(a.get("-spare_glob", [])))
    return (
        f"rows={st.rows} placed={st.components_placed} fixed={st.components_fixed} "
        f"spares={st.spares_found} blockages={st.blockages} overlaps={st.overlaps}"
    )


def _h_bind_design(s: ShellSession, a: ParsedArgs) -> str:
    tol = float(a.get("-area_tol_pct", 1.0))
    br = link_design(s.db, area_mismatch_pct=tol)
    mr = build_mim_groups(s.db)
    s.tg_state = None
    s.summary = None
    return (
        f"bound_insts={br.bound_insts} hier={br.hier_insts} blackbox={br.blackbox_insts} "
        f"nets={br.bound_nets} mim_groups={mr.num_groups}"
    )


def _h_focus_design(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    if a.positionals:
        target = str(a.positionals[0])
        for mid in range(nl.num_mods):
            if s.db.strings.lookup(int(nl.mod_name_str[mid])) == target:
                nl.top_mod_id = mid
                return target
        raise ShellError("E_DESIGN_MISSING", f"Module '{target}' not found")
    return (
        s.db.strings.lookup(int(nl.mod_name_str[nl.top_mod_id]))
        if nl.top_mod_id != INVALID_ID
        else "(none)"
    )


def _h_focus_scope(s: ShellSession, a: ParsedArgs) -> str:
    if a.positionals:
        s.current_scope = str(a.positionals[0])
    return s.current_scope or "/"


def _h_save_snap(s: ShellSession, a: ParsedArgs) -> str:
    path = a.get("-path") or (str(a.positionals[0]) if a.positionals else "")
    if not path:
        raise ShellError("E_CMD_ARG", "save_snap requires -path <file.oedb>")
    digest = save_checkpoint(s.db, path)
    return f"saved {path} sha256={digest[:16]}..."


def _h_load_snap(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_snap requires <file.oedb>")
    s.db = load_checkpoint(str(a.positionals[0]), mmap=a.flag("-mmap"))
    s.tg_state = None
    s.summary = None
    s.drv_summary = None
    return f"loaded insts={s.db.netlist.num_insts} nets={s.db.netlist.num_nets}"


def _h_audit_snap(s: ShellSession, a: ParsedArgs) -> str:
    _ = s
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "audit_snap requires <file.oedb>")
    ok = verify_digest(str(a.positionals[0]))
    return "OK" if ok else "CORRUPT"


def _h_show_libs(s: ShellSession, a: ParsedArgs) -> str:
    names = [s.db.strings.lookup(int(s.db.lib.lib_name_str[i])) for i in range(s.db.lib.num_libs)]
    return json.dumps(names, indent=2) if a.flag("-json") else "\n".join(names)


def _h_show_designs(s: ShellSession, a: ParsedArgs) -> str:
    names = [
        s.db.strings.lookup(int(s.db.netlist.mod_name_str[i]))
        for i in range(s.db.netlist.num_mods)
    ]
    return json.dumps(names, indent=2) if a.flag("-json") else "\n".join(names)


def _h_show_overview(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    lib = s.db.lib
    data = {
        "top": _h_focus_design(s, ParsedArgs({}, [], [])),
        "libs": lib.num_libs,
        "lib_cells": lib.num_cells,
        "modules": nl.num_mods,
        "insts": nl.num_insts,
        "live_insts": nl.live_inst_count,
        "pins": nl.num_pins,
        "nets": nl.num_nets,
        "clocks": s.db.constraints.num_clocks,
        "rc_nets": s.db.parasitics.num_rc_nets,
    }
    if a.flag("-json"):
        return json.dumps(data, indent=2)
    return "\n".join(f"{k:14s}: {v}" for k, v in data.items())


def _h_show_units(s: ShellSession, a: ParsedArgs) -> str:
    if a.flag("-json"):
        return json.dumps(s.db.canonical_units, indent=2)
    return "\n".join(f"{k:12s}: {v}" for k, v in s.db.canonical_units.items())


def _h_show_unlinked(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    names = [
        s.db.strings.lookup(int(nl.inst_name_str[i]))
        for i in range(nl.num_insts)
        if int(nl.inst_alive[i]) == 1
        and (int(nl.inst_flags[i]) & int(InstFlags.MACRO))
        and int(nl.inst_lib_cell_id[i]) == INVALID_ID
    ]
    return json.dumps(names, indent=2) if a.flag("-json") else "\n".join(names)


def _h_clear_design(s: ShellSession, a: ParsedArgs) -> str:
    if not a.flag("-confirm"):
        raise ShellError("E_CMD_CONFIRM", "Pass -confirm to wipe the live DesignDB.")
    s.db = DesignDB()
    s.tg_state = None
    s.summary = None
    s.drv_summary = None
    return "Design cleared."


# --- D. Object Search, Bags & Properties ---
def _make_finder(kind: str) -> CommandHandler:
    def _handler(s: ShellSession, a: ParsedArgs) -> ObjBag:
        pats = [str(p) for p in a.positionals]
        return _query_objects(
            s,
            kind,
            pats,
            use_regex=a.flag("-regex"),
            icase=a.flag("-icase"),
            filter_expr=str(a.get("-match", "")),
        )

    return _handler


def _h_find_arc(s: ShellSession, a: ParsedArgs) -> ObjBag:
    tg = s.db.timing
    src_obj = a.get("-src")
    dst_obj = a.get("-dst")
    src_ids = set(_resolve_bag(src_obj, "pin", s).ids) if src_obj is not None else None
    dst_ids = set(_resolve_bag(dst_obj, "pin", s).ids) if dst_obj is not None else None
    arcs: list[int] = []
    for aid in range(tg.num_arcs):
        if int(tg.arc_alive[aid]) == 0:
            continue
        u_pin = int(tg.v_pin_id[int(tg.arc_u[aid])])
        v_pin = int(tg.v_pin_id[int(tg.arc_v[aid])])
        if src_ids is not None and u_pin not in src_ids:
            continue
        if dst_ids is not None and v_pin not in dst_ids:
            continue
        arcs.append(aid)
    return ObjBag("arc", tuple(arcs))


def _h_find_in_ports(s: ShellSession, a: ParsedArgs) -> ObjBag:
    nl = s.db.netlist
    ids = [
        p
        for p in range(nl.num_pins)
        if int(nl.pin_alive[p]) == 1
        and (int(nl.pin_flags[p]) & int(PinFlags.PORT))
        and int(nl.pin_dir[p]) in (int(PinDir.INPUT), int(PinDir.INOUT))
        and not (a.flag("-no_clks") and (int(nl.pin_flags[p]) & int(PinFlags.CLOCK)))
    ]
    return ObjBag("port", tuple(ids))


def _h_find_out_ports(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = a
    nl = s.db.netlist
    ids = [
        p
        for p in range(nl.num_pins)
        if int(nl.pin_alive[p]) == 1
        and (int(nl.pin_flags[p]) & int(PinFlags.PORT))
        and int(nl.pin_dir[p]) in (int(PinDir.OUTPUT), int(PinDir.INOUT))
    ]
    return ObjBag("port", tuple(ids))


def _h_find_all_clks(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = a
    con = s.db.constraints
    return ObjBag("clk", tuple(c for c in range(con.num_clocks) if int(con.clk_alive[c]) == 1))


def _h_find_seq(s: ShellSession, a: ParsedArgs) -> ObjBag:
    nl = s.db.netlist
    seq_insts = [
        i
        for i in range(nl.num_insts)
        if int(nl.inst_alive[i]) == 1 and (int(nl.inst_flags[i]) & int(InstFlags.SEQ))
    ]
    if not (a.flag("-data") or a.flag("-clock") or a.flag("-out")):
        return ObjBag("inst", tuple(seq_insts))
    pins: list[int] = []
    for iid in seq_insts:
        for p in nl.inst_pin_csr.row(iid):
            pi = int(p)
            is_clk = bool(int(nl.pin_flags[pi]) & int(PinFlags.CLOCK))
            pdir = int(nl.pin_dir[pi])
            if a.flag("-clock") and is_clk:
                pins.append(pi)
            elif a.flag("-out") and pdir == int(PinDir.OUTPUT):
                pins.append(pi)
            elif a.flag("-data") and pdir == int(PinDir.INPUT) and not is_clk:
                pins.append(pi)
    return ObjBag("pin", tuple(pins))


def _h_find_spares(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = a
    return ObjBag("inst", tuple(int(x) for x in s.db.physical.spare_pool_ids.data))


def _h_bag_names(s: ShellSession, a: ParsedArgs) -> list[str]:
    if not a.positionals or not isinstance(a.positionals[0], ObjBag):
        raise ShellError("E_CMD_ARG", "bag_names requires an ObjBag handle")
    bag = a.positionals[0]
    return [_get_obj_name(s, bag.kind, oid) for oid in bag.ids]


def _h_bag_len(s: ShellSession, a: ParsedArgs) -> int:
    _ = s
    if not a.positionals:
        return 0
    return len(a.positionals[0]) if isinstance(a.positionals[0], (ObjBag, list)) else 1


def _h_bag_at(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = s
    if len(a.positionals) < 2 or not isinstance(a.positionals[0], ObjBag):
        raise ShellError("E_CMD_ARG", "bag_at requires <bag> <index>")
    bag = a.positionals[0]
    idx = int(a.positionals[1])
    return ObjBag(bag.kind, (bag.ids[idx],))


def _h_bag_filter(s: ShellSession, a: ParsedArgs) -> ObjBag:
    if len(a.positionals) < 2 or not isinstance(a.positionals[0], ObjBag):
        raise ShellError("E_CMD_ARG", "bag_filter requires <bag> <expr>")
    bag = a.positionals[0]
    expr = str(a.positionals[1])
    return ObjBag(bag.kind, tuple(i for i in bag.ids if _eval_prop_expr(s, bag.kind, i, expr)))


def _h_bag_sort(s: ShellSession, a: ParsedArgs) -> ObjBag:
    if len(a.positionals) < 2 or not isinstance(a.positionals[0], ObjBag):
        raise ShellError("E_CMD_ARG", "bag_sort requires <bag> <prop>")
    bag = a.positionals[0]
    prop = str(a.positionals[1])
    ids = sorted(
        bag.ids,
        key=lambda i: _get_obj_prop(s, bag.kind, i, prop),
        reverse=a.flag("-desc"),
    )
    return ObjBag(bag.kind, tuple(ids))


def _h_bag_union(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = s
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "bag_union requires <bag_a> <bag_b>")
    ba, bb = a.positionals[0], a.positionals[1]
    if not isinstance(ba, ObjBag) or not isinstance(bb, ObjBag):
        raise ShellError("E_CMD_ARG", "bag_union expects two ObjBag handles")
    combined = list(ba.ids) + list(bb.ids)
    if a.flag("-unique"):
        combined = list(dict.fromkeys(combined))
    return ObjBag(ba.kind, tuple(combined))


def _h_bag_diff(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = s
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "bag_diff requires <bag_a> <bag_b>")
    ba, bb = a.positionals[0], a.positionals[1]
    if not isinstance(ba, ObjBag) or not isinstance(bb, ObjBag):
        raise ShellError("E_CMD_ARG", "bag_diff expects two ObjBag handles")
    drop = set(bb.ids)
    return ObjBag(ba.kind, tuple(i for i in ba.ids if i not in drop))


def _h_bag_append(s: ShellSession, a: ParsedArgs) -> ObjBag:
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "bag_append requires <var_name> <bag>")
    vname = str(a.positionals[0])
    extra = a.positionals[1]
    if not isinstance(extra, ObjBag):
        raise ShellError("E_CMD_ARG", "bag_append expects an ObjBag")
    cur = s.vars.get(vname)
    ids = list(cur.ids) if isinstance(cur, ObjBag) else []
    ids.extend(extra.ids)
    if a.flag("-unique"):
        ids = list(dict.fromkeys(ids))
    out = ObjBag(extra.kind, tuple(ids))
    s.vars[vname] = out
    return out


def _h_bag_each(s: ShellSession, a: ParsedArgs) -> Any:
    if len(a.raw_args) != 3:
        raise ShellError("E_CMD_ARG", "bag_each requires <var> <bag> {block}")
    vname = str(a.raw_args[0][0])
    bag = s._subst_word(a.raw_args[1][0]) if a.raw_args[1][1] else a.raw_args[1][0]
    body = a.raw_args[2][0]
    if not isinstance(bag, ObjBag):
        raise ShellError("E_CMD_ARG", "bag_each expects an ObjBag")
    last: Any = ""
    for oid in bag.ids:
        s.vars[vname] = ObjBag(bag.kind, (oid,))
        last = s.eval_script(body)
    return last


def _h_bag_slice(s: ShellSession, a: ParsedArgs) -> ObjBag:
    _ = s
    if len(a.positionals) < 3 or not isinstance(a.positionals[0], ObjBag):
        raise ShellError("E_CMD_ARG", "bag_slice requires <bag> <start> <end>")
    bag = a.positionals[0]
    return ObjBag(bag.kind, bag.ids[int(a.positionals[1]) : int(a.positionals[2])])


def _h_prop_get(s: ShellSession, a: ParsedArgs) -> Any:
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "prop_get requires <bag> <prop>")
    obj = a.positionals[0]
    prop = str(a.positionals[1])
    if not isinstance(obj, ObjBag) or len(obj) == 0:
        if a.flag("-quiet"):
            return ""
        raise ShellError("E_CMD_ARG", "prop_get expects a non-empty ObjBag")
    return _get_obj_prop(s, obj.kind, obj.ids[0], prop)


def _h_prop_list(s: ShellSession, a: ParsedArgs) -> str:
    _ = s
    kind = a.get("-kind")
    data = {kind: _PROPS_BY_KIND[kind]} if kind in _PROPS_BY_KIND else _PROPS_BY_KIND
    if a.flag("-json"):
        return json.dumps(data, indent=2)
    return "\n".join(f"{k}: {', '.join(v)}" for k, v in sorted(data.items()))


# --- E. Interactive Rule Commands (delegate through clean SDC syntax) ---
def _h_rule_passthrough(sdc_cmd: str) -> CommandHandler:
    def _handler(s: ShellSession, a: ParsedArgs) -> str:
        parts = [sdc_cmd]
        for tok in a.raw_args:
            if isinstance(tok, ObjBag):
                names = [_get_obj_name(s, tok.kind, oid) for oid in tok.ids]
                parts.append(f"[get_{'ports' if tok.kind == 'port' else tok.kind + 's'} "
                             f"{{{' '.join(names)}}}]")
            else:
                parts.append(str(tok))
        # Use temp script evaluated by clean-room SDC parser.
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".sdc", delete=False, encoding="utf-8") as tf:
            tf.write(" ".join(parts) + "\n")
            tmp_p = Path(tf.name)
        try:
            parse_sdc(tmp_p, s.db)
        finally:
            tmp_p.unlink(missing_ok=True)
        s.summary = None
        return f"applied {sdc_cmd}"

    return _handler


def _h_rule_clk(s: ShellSession, a: ParsedArgs) -> str:
    period = UnitConverter.to_ps(float(a.get("-period")), "ns")
    edges = a.get("-edges")
    edge_r, edge_f = (
        (UnitConverter.to_ps(edges[0], "ns"), UnitConverter.to_ps(edges[1], "ns"))
        if edges
        else (0.0, period * 0.5)
    )
    src_pin = INVALID_ID
    if a.positionals:
        bag = _resolve_bag(a.positionals[0], "port", s)
        if bag.ids:
            src_pin = bag.ids[0]
    name = str(a.get("-name") or f"clk_{s.db.constraints.num_clocks}")
    con = s.db.constraints
    cid = con.clk_name_str.append(s.db.strings.intern(name))
    con.clk_period.append(period)
    con.clk_edge_rise.append(edge_r)
    con.clk_edge_fall.append(edge_f)
    con.clk_src_pin.append(src_pin)
    con.clk_is_generated.append(0)
    con.clk_is_virtual.append(1 if src_pin == INVALID_ID else 0)
    con.clk_master_id.append(INVALID_ID)
    con.clk_alive.append(1)
    if src_pin != INVALID_ID:
        s.db.netlist.pin_flags[src_pin] = (
            int(s.db.netlist.pin_flags[src_pin]) | int(PinFlags.CLOCK)
        )
    s.summary = None
    return f"clk_id={cid} name={name} period_ps={period:.2f}"


def _h_rule_scale(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_scale requires <factor>")
    val = float(a.positionals[0])
    con = s.db.constraints
    set_e = a.flag("-early") or not a.flag("-late")
    set_l = a.flag("-late") or not a.flag("-early")
    set_c = a.flag("-clk") or not a.flag("-data")
    set_d = a.flag("-data") or not a.flag("-clk")
    if set_c and set_e:
        con.derate_clk_early = val
    if set_c and set_l:
        con.derate_clk_late = val
    if set_d and set_e:
        con.derate_data_early = val
    if set_d and set_l:
        con.derate_data_late = val
    s.summary = None
    return f"derate updated: {val}"


def _h_rule_cap_max(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_cap_max requires <value_pF>")
    s.db.constraints.drc_max_cap = UnitConverter.to_pf(float(a.positionals[0]), "pF")
    return f"drc_max_cap_pf={s.db.constraints.drc_max_cap}"


def _h_rule_slew_max(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_slew_max requires <value_ns>")
    val_ps = UnitConverter.to_ps(float(a.positionals[0]), "ns")
    if a.flag("-clk_net"):
        s.db.constraints.drc_max_tran_clk = val_ps
    else:
        s.db.constraints.drc_max_tran_data = val_ps
    return f"drc_max_tran_ps={val_ps}"


def _h_rule_fan_max(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_fan_max requires <value>")
    s.db.constraints.drc_max_fanout = float(a.positionals[0])
    return f"drc_max_fanout={s.db.constraints.drc_max_fanout}"


def _h_rule_const_pin(s: ShellSession, a: ParsedArgs) -> str:
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "rule_const_pin requires <0|1> <pin_bag>")
    val = CaseVal.ZERO if str(a.positionals[0]) == "0" else CaseVal.ONE
    bag = _resolve_bag(a.positionals[1], "pin", s)
    if len(s.db.constraints.case_val) < s.db.netlist.num_pins:
        s.db.constraints.case_val.resize(s.db.netlist.num_pins, CaseVal.UNSET)
    for pid in bag.ids:
        s.db.constraints.case_val[pid] = int(val)
    s.tg_state = None
    return f"set {len(bag.ids)} pin(s) to {val.name}"


def _h_rule_lock(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_lock requires an inst or net bag")
    bag = a.positionals[0]
    if not isinstance(bag, ObjBag):
        bag = _resolve_bag(bag, "inst", s)
    if bag.kind == "net":
        for nid in bag.ids:
            s.db.netlist.net_flags[nid] = (
                int(s.db.netlist.net_flags[nid]) | int(NetFlags.DONT_TOUCH)
            )
    else:
        for iid in bag.ids:
            s.db.netlist.inst_flags[iid] = (
                int(s.db.netlist.inst_flags[iid]) | int(InstFlags.DONT_TOUCH)
            )
    return f"locked {len(bag.ids)} {bag.kind}(s)"


def _h_rule_ban_cell(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rule_ban_cell requires a cell_def bag")
    bag = _resolve_bag(a.positionals[0], "cell_def", s)
    if len(s.db.constraints.dont_use_cell_mask) < s.db.lib.num_cells:
        s.db.constraints.dont_use_cell_mask.resize(s.db.lib.num_cells, 0)
    for cid in bag.ids:
        s.db.constraints.dont_use_cell_mask[cid] = 1
    return f"banned {len(bag.ids)} cell_def(s)"


def _h_show_rules(s: ShellSession, a: ParsedArgs) -> str:
    con = s.db.constraints
    kind = a.get("-kind")
    data: dict[str, Any] = {}
    if kind in (None, "clk"):
        data["clocks"] = [
            {
                "name": s.db.strings.lookup(int(con.clk_name_str[i])),
                "period_ps": float(con.clk_period[i]),
            }
            for i in range(con.num_clocks)
            if int(con.clk_alive[i]) == 1
        ]
    if kind in (None, "exc"):
        data["exceptions"] = [
            {
                "id": i,
                "kind": ExcKind(int(con.exc_kind[i])).name,
                "priority": int(con.exc_priority[i]),
            }
            for i in range(con.num_exceptions)
            if int(con.exc_alive[i]) == 1
        ]
    if kind in (None, "drc"):
        data["drc"] = {
            "max_cap_pf": con.drc_max_cap,
            "max_tran_data_ps": con.drc_max_tran_data,
            "max_tran_clk_ps": con.drc_max_tran_clk,
            "max_fanout": con.drc_max_fanout,
        }
    return json.dumps(data, indent=2, allow_nan=True)


# --- F. Analysis, Timing Inspection & Cone Tracing ---
def _h_eval_timing(s: ShellSession, a: ParsedArgs) -> str:
    in_slew = float(a.get("-in_slew", s.app_cfg["default_input_slew_ps"]))
    if a.flag("-cone") and s.tg_state is not None:
        dm, summ = inc_update(s.db, s.tg_state, [])
        s.summary = summ
        return (
            f"cone iters={dm.iterations} wns_su={s.fmt_time(summ.wns_setup_ps)} "
            f"wns_hd={s.fmt_time(summ.wns_hold_ps)}"
        )
    s.tg_state, s.summary = update_full(
        s.db, None if a.flag("-full") else s.tg_state, default_input_slew_ps=in_slew
    )
    summ = s.summary
    return (
        f"wns_late={s.fmt_time(summ.wns_setup_ps)} tns_late={s.fmt_time(summ.tns_setup_ps)} "
        f"fail_late={summ.nvp_setup} wns_early={s.fmt_time(summ.wns_hold_ps)} "
        f"fail_early={summ.nvp_hold}"
    )


def _h_eval_drc(s: ShellSession, a: ParsedArgs) -> str:
    if a.get("-net"):
        bag = _resolve_bag(a.get("-net"), "net", s)
        s.drv_summary = check_nets_drv(bag.ids, s.db)
    else:
        s.drv_summary = check_all_drv(s.db)
    return f"violations={len(s.drv_summary.viol_list)} wns_cap={s.drv_summary.wns_cap_pf:.4f}pF"


def _format_paths(s: ShellSession, a: ParsedArgs, bound: str) -> str:
    st, _ = _ensure_timing(s)
    limit = int(a.get("-limit", 5))
    below = a.get("-below")
    to_bag = _resolve_bag(a.get("-to"), "pin", s) if a.get("-to") else None
    to_set = {int(p) for p in to_bag.ids} if to_bag else None
    is_late = bound == "late"

    eps = []
    for ep in st.endpoints:
        if ep.is_false_path:
            continue
        slack = ep.slack_setup_ps if is_late else ep.slack_hold_ps
        if not math.isfinite(slack):
            continue
        if below is not None and slack >= float(below):
            continue
        if to_set is not None and int(s.db.timing.v_pin_id[ep.data_vid]) not in to_set:
            continue
        eps.append((slack, ep))
    eps.sort(key=lambda x: x[0])
    chosen = eps[:limit]

    if a.flag("-json"):
        payload = []
        for slack, ep in chosen:
            p = extract_path(ep.data_vid, s.db, st, path_type="setup" if is_late else "hold")
            payload.append(
                {
                    "slack_ps": slack,
                    "crpr_ps": p.crpr_ps,
                    "stages": [
                        {
                            "pin": stage.pin_name,
                            "edge": "v" if stage.is_fall else "^",
                            "incr_ps": stage.incr_delay_ps,
                            "arr_ps": stage.arrival_ps,
                            "slew_ps": stage.slew_ps,
                        }
                        for stage in p.stages
                    ],
                }
            )
        return json.dumps(payload, indent=2)

    lines: list[str] = []
    for idx, (slack, ep) in enumerate(chosen, start=1):
        p = extract_path(ep.data_vid, s.db, st, path_type="setup" if is_late else "hold")
        if not p.stages:
            continue
        lines.append(
            f"Path #{idx} ({bound}) slack={s.fmt_time(slack)} "
            f"stages={len(p.stages)} {p.stages[0].pin_name} -> {p.stages[-1].pin_name}"
        )
        if a.flag("-with_pins") or a.flag("-with_slew"):
            for stage in p.stages:
                edge = "v" if stage.is_fall else "^"
                lines.append(
                    f"  {edge} {stage.pin_name:44s} incr={s.fmt_time(stage.incr_delay_ps)} "
                    f"arr={s.fmt_time(stage.arrival_ps)} slew={s.fmt_time(stage.slew_ps)}"
                )
    return "\n".join(lines) if lines else "No matching paths."


def _h_show_paths(s: ShellSession, a: ParsedArgs) -> str:
    return _format_paths(s, a, str(a.get("-bound", "late")))


def _h_show_late_paths(s: ShellSession, a: ParsedArgs) -> str:
    return _format_paths(s, a, "late")


def _h_show_early_paths(s: ShellSession, a: ParsedArgs) -> str:
    return _format_paths(s, a, "early")


def _h_show_worst(s: ShellSession, a: ParsedArgs) -> str:
    _, summ = _ensure_timing(s)
    bound = str(a.get("-bound", "late"))
    val = summ.wns_setup_ps if bound == "late" else summ.wns_hold_ps
    if a.flag("-json"):
        return json.dumps({"bound": bound, "wns_ps": val}, indent=2, allow_nan=True)
    return f"wns_{bound}={s.fmt_time(val)}"


def _h_show_total_neg(s: ShellSession, a: ParsedArgs) -> str:
    _, summ = _ensure_timing(s)
    bound = str(a.get("-bound", "late"))
    val = summ.tns_setup_ps if bound == "late" else summ.tns_hold_ps
    if a.flag("-json"):
        return json.dumps({"bound": bound, "tns_ps": val}, indent=2, allow_nan=True)
    return f"tns_{bound}={s.fmt_time(val)}"


def _h_show_fail_cnt(s: ShellSession, a: ParsedArgs) -> str:
    _, summ = _ensure_timing(s)
    bound = str(a.get("-bound", "late"))
    val = summ.nvp_setup if bound == "late" else summ.nvp_hold
    return json.dumps({"bound": bound, "fail_count": val}) if a.flag("-json") else str(val)


def _h_show_summary(s: ShellSession, a: ParsedArgs) -> str:
    st, summ = _ensure_timing(s)
    drv = s.drv_summary if s.drv_summary is not None else check_all_drv(s.db)
    s.drv_summary = drv
    data = {
        "wns_late_ps": summ.wns_setup_ps,
        "tns_late_ps": summ.tns_setup_ps,
        "fail_late": summ.nvp_setup,
        "wns_early_ps": summ.wns_hold_ps,
        "tns_early_ps": summ.tns_hold_ps,
        "fail_early": summ.nvp_hold,
        "endpoints": len(st.endpoints),
        "loop_cuts": st.loop_cuts,
        "drc_viols": len(drv.viol_list),
        "wns_cap_pf": drv.wns_cap_pf,
    }
    if a.flag("-json"):
        return json.dumps(data, indent=2, allow_nan=True)
    return (
        f"Late  : WNS={s.fmt_time(summ.wns_setup_ps)} TNS={s.fmt_time(summ.tns_setup_ps)} "
        f"FAIL={summ.nvp_setup}\n"
        f"Early : WNS={s.fmt_time(summ.wns_hold_ps)} TNS={s.fmt_time(summ.tns_hold_ps)} "
        f"FAIL={summ.nvp_hold}\n"
        f"DRC   : viols={len(drv.viol_list)} wns_cap={drv.wns_cap_pf:.4f}pF\n"
        f"Graph : endpoints={len(st.endpoints)} loop_cuts={st.loop_cuts}"
    )


def _h_show_clks(s: ShellSession, a: ParsedArgs) -> str:
    con = s.db.constraints
    rows = []
    for cid in range(con.num_clocks):
        if int(con.clk_alive[cid]) == 0:
            continue
        rows.append(
            {
                "name": s.db.strings.lookup(int(con.clk_name_str[cid])),
                "period_ps": float(con.clk_period[cid]),
                "edges_ps": [float(con.clk_edge_rise[cid]), float(con.clk_edge_fall[cid])],
                "virtual": bool(int(con.clk_is_virtual[cid])),
                "generated": bool(int(con.clk_is_generated[cid])),
            }
        )
    if a.flag("-json"):
        return json.dumps(rows, indent=2)
    return "\n".join(
        f"{r['name']:20s} period={s.fmt_time(r['period_ps'])} "
        f"edges=({s.fmt_time(r['edges_ps'][0])},{s.fmt_time(r['edges_ps'][1])})"
        for r in rows
    )


def _h_show_stage(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    src = _resolve_bag(a.get("-from"), "pin", s)
    dst = _resolve_bag(a.get("-to"), "pin", s)
    if not src.ids or not dst.ids:
        raise ShellError("E_OBJ_MISSING", "show_stage: pin(s) not found")
    rf = 1 if a.get("-edge", "rise") == "fall" else 0
    u = vertex_id(src.ids[0], rf)
    v = vertex_id(dst.ids[0], rf)
    for aid in st.out_arcs[u]:
        if int(s.db.timing.arc_v[aid]) == v:
            data = {
                "arc_id": aid,
                "d_min_ps": float(s.db.timing.arc_d_min[aid]),
                "d_max_ps": float(s.db.timing.arc_d_max[aid]),
                "slew_out_ps": st.arc_slew_max[aid],
            }
            return json.dumps(data, indent=2) if a.flag("-json") else str(data)
    raise ShellError("E_OBJ_MISSING", "No timing arc connects specified pins on that edge")


def _h_show_net(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "show_net requires a net name or bag")
    bag = _resolve_bag(a.positionals[0], "net", s)
    lines: list[str] = []
    for nid in bag.ids[:20]:
        name = _get_obj_name(s, "net", nid)
        cap = _get_obj_prop(s, "net", nid, "total_cap")
        drv = _get_obj_prop(s, "net", nid, "driver")
        loads = s.db.netlist.net_loads_csr.row_len(nid)
        lines.append(f"net {name}: drv={drv} loads={loads} total_cap={cap:.6f}pF")
    return "\n".join(lines) if lines else "No matching nets."


def _h_show_inst(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "show_inst requires an instance name or bag")
    bag = _resolve_bag(a.positionals[0], "inst", s)
    lines: list[str] = []
    for iid in bag.ids[:20]:
        name = _get_obj_name(s, "inst", iid)
        ref = _get_obj_prop(s, "inst", iid, "ref_name")
        area = _get_obj_prop(s, "inst", iid, "area")
        pc = s.db.netlist.inst_pin_csr.row_len(iid)
        lines.append(f"inst {name}: ref={ref} area={area:.4f} pins={pc}")
    return "\n".join(lines) if lines else "No matching instances."


def _h_show_pin(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "show_pin requires a pin name or bag")
    bag = _resolve_bag(a.positionals[0], "pin", s)
    lines: list[str] = []
    for pid in bag.ids[:20]:
        name = _get_obj_name(s, "pin", pid)
        pdir = _get_obj_prop(s, "pin", pid, "dir")
        net = _get_obj_prop(s, "pin", pid, "net")
        extra = ""
        if s.db.timing.num_vertices > vertex_id(pid, 1):
            at_m = _get_obj_prop(s, "pin", pid, "at_max")
            sl_m = _get_obj_prop(s, "pin", pid, "slew_max")
            extra = f" at={s.fmt_time(at_m)} slew={s.fmt_time(sl_m)}"
        lines.append(f"pin {name}: dir={pdir} net={net}{extra}")
    return "\n".join(lines) if lines else "No matching pins."


def _h_show_drc(s: ShellSession, a: ParsedArgs) -> str:
    drv = check_all_drv(s.db)
    s.drv_summary = drv
    viols = drv.viol_list
    if a.flag("-cap"):
        viols = [v for v in viols if v.kind == "max_cap"]
    elif a.flag("-slew"):
        viols = [v for v in viols if v.kind == "max_tran"]
    elif a.flag("-fan"):
        viols = [v for v in viols if v.kind == "max_fanout"]
    if a.flag("-json"):
        return json.dumps(
            [
                {
                    "kind": v.kind,
                    "pin": _get_obj_name(s, "pin", v.pin_id),
                    "limit": v.limit,
                    "actual": v.actual,
                    "slack": v.slack,
                }
                for v in viols
            ],
            indent=2,
        )
    if not viols:
        return "0 DRC violations."
    return "\n".join(
        f"{v.kind:10s} {_get_obj_name(s, 'pin', v.pin_id):40s} "
        f"lim={v.limit:.4f} act={v.actual:.4f} slack={v.slack:.4f}"
        for v in viols
    )


def _h_show_rc(s: ShellSession, a: ParsedArgs) -> str:
    par = s.db.parasitics
    if a.get("-net"):
        bag = _resolve_bag(a.get("-net"), "net", s)
        if not bag.ids:
            return "Net not found."
        pi = reduce_net_pi(bag.ids[0], s.db, update_cache=False)
        data = {
            "net": _get_obj_name(s, "net", bag.ids[0]),
            "c1_pf": pi.c1_pf,
            "r_pi_kohm": pi.r_pi_kohm,
            "c2_pf": pi.c2_pf,
            "total_cap_pf": pi.total_cap_pf,
            "lumped": pi.lumped_fallback,
        }
        return json.dumps(data, indent=2) if a.flag("-json") else str(data)
    data = {
        "rc_nets": par.num_rc_nets,
        "nodes": par.num_nodes,
        "resistors": par.num_resistors,
        "ccaps": par.num_ccaps,
    }
    return json.dumps(data, indent=2) if a.flag("-json") else str(data)


def _h_show_graph(s: ShellSession, a: ParsedArgs) -> str:
    st = _ensure_graph(s)
    data = {
        "vertices": s.db.timing.num_vertices,
        "arcs": s.db.timing.num_arcs,
        "endpoints": len(st.endpoints),
        "loop_cuts": st.loop_cuts,
    }
    return json.dumps(data, indent=2) if a.flag("-json") else str(data)


def _h_show_common_clk_credit(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    l_bag = _resolve_bag(a.get("-launch"), "pin", s)
    c_bag = _resolve_bag(a.get("-capture"), "pin", s)
    if not l_bag.ids or not c_bag.ids:
        raise ShellError("E_OBJ_MISSING", "launch/capture pin not found")
    crpr = compute_crpr_ps(l_bag.ids[0], c_bag.ids[0], st)
    return json.dumps({"crpr_ps": crpr}) if a.flag("-json") else f"crpr={s.fmt_time(crpr)}"


def _h_show_clk_tree(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    _ = a
    return f"propagated_clock_pins={len(st.clk_at_max)}"


def _h_trace_cone(s: ShellSession, a: ParsedArgs, *, forward: bool) -> ObjBag:
    st = _ensure_graph(s)
    root_bag = _resolve_bag(a.get("-from" if forward else "-to"), "pin", s)
    max_hops = int(a.get("-hops", 64))
    visited_pins: set[int] = set(root_bag.ids)
    queue: deque[tuple[int, int]] = deque((vertex_id(p, 0), 0) for p in root_bag.ids)
    queue.extend((vertex_id(p, 1), 0) for p in root_bag.ids)
    while queue:
        u, d = queue.popleft()
        if d >= max_hops:
            continue
        edges = st.out_arcs[u] if forward else st.in_arcs[u]
        for aid in edges:
            nxt = int(s.db.timing.arc_v[aid] if forward else s.db.timing.arc_u[aid])
            pin = int(s.db.timing.v_pin_id[nxt])
            if pin not in visited_pins:
                visited_pins.add(pin)
                queue.append((nxt, d + 1))
    if a.flag("-insts_only"):
        insts = {
            int(s.db.netlist.pin_inst_id[p])
            for p in visited_pins
            if int(s.db.netlist.pin_inst_id[p]) != INVALID_ID
        }
        return ObjBag("inst", tuple(sorted(insts)))
    return ObjBag("pin", tuple(sorted(visited_pins)))


def _h_trace_path(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    ep_bag = _resolve_bag(a.get("-ep"), "pin", s)
    if not ep_bag.ids:
        raise ShellError("E_OBJ_MISSING", "Endpoint pin not found")
    bound = str(a.get("-bound", "late"))
    p = extract_path(
        vertex_id(ep_bag.ids[0], 0), s.db, st, path_type="setup" if bound == "late" else "hold"
    )
    return "\n".join(
        f"{'v' if sg.is_fall else '^'} {sg.pin_name:44s} "
        f"incr={s.fmt_time(sg.incr_delay_ps)} arr={s.fmt_time(sg.arrival_ps)}"
        for sg in p.stages
    )


def _h_trace_clk(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    bag = _resolve_bag(a.get("-pin"), "pin", s)
    if not bag.ids:
        raise ShellError("E_OBJ_MISSING", "Pin not found")
    cur = bag.ids[0]
    chain: list[str] = []
    seen: set[int] = set()
    while cur != INVALID_ID and cur not in seen and cur in st.clk_at_max:
        seen.add(cur)
        chain.append(_get_obj_name(s, "pin", cur))
        cur = st.clk_parent_pin.get(cur, INVALID_ID)
    return " <- ".join(chain) if chain else "(not on propagated clock tree)"


# --- G. Layout / Hierarchy / MIM ---
def _h_layout_die(s: ShellSession, a: ParsedArgs) -> str:
    box = s.db.physical.die_box
    return json.dumps({"die_box_um": box}) if a.flag("-json") else f"die_box_um={box}"


def _h_layout_rows(s: ShellSession, a: ParsedArgs) -> str:
    n = s.db.physical.num_rows
    return json.dumps({"rows": n}) if a.flag("-json") else f"rows={n}"


def _h_layout_occ(s: ShellSession, a: ParsedArgs) -> str:
    phy = s.db.physical
    total_bits = int(np.sum(phy.row_num_sites.data)) if phy.num_rows > 0 else 0
    occ_bits = sum(int(x).bit_count() for x in phy.row_occ_csr.data)
    data = {"total_sites": total_bits, "occupied_sites": occ_bits}
    return json.dumps(data) if a.flag("-json") else str(data)


def _h_layout_macros(s: ShellSession, a: ParsedArgs) -> str:
    n = s.db.physical.num_macros
    return json.dumps({"macros": n}) if a.flag("-json") else f"macros={n}"


def _h_layout_blocks(s: ShellSession, a: ParsedArgs) -> str:
    n = s.db.physical.num_blockages
    return json.dumps({"blockages": n}) if a.flag("-json") else f"blockages={n}"


def _h_layout_spares(s: ShellSession, a: ParsedArgs) -> str:
    n = len(s.db.physical.spare_pool_ids)
    return json.dumps({"spares": n}) if a.flag("-json") else f"spares={n}"


def _h_layout_inst(s: ShellSession, a: ParsedArgs) -> str:
    phy = s.db.physical
    if a.get("-name"):
        bag = _resolve_bag(a.get("-name"), "inst", s)
        if not bag.ids:
            return "Instance not found."
        pid = int(s.db.netlist.inst_phy_id[bag.ids[0]])
        if pid == INVALID_ID:
            return "unplaced"
        return (
            f"x={phy.inst_x[pid]:.3f} y={phy.inst_y[pid]:.3f} "
            f"orient={Orient(int(phy.inst_orient[pid])).name}"
        )
    return f"placements={phy.num_placements}"


def _h_layout_grid(s: ShellSession, a: ParsedArgs) -> str:
    _ = a
    phy = s.db.physical
    return f"tile_um={phy.spatial_tile_um:.2f} grid={phy.spatial_nx}x{phy.spatial_ny}"


def _h_hier_tree(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    max_d = int(a.get("-depth", 2))
    lines = [
        f"mod={s.db.strings.lookup(int(nl.mod_name_str[m]))} "
        f"insts={nl.mod_inst_csr.row_len(m)}"
        for m in range(min(nl.num_mods, max(1, max_d * 20)))
    ]
    return "\n".join(lines)


def _h_hier_mim(s: ShellSession, a: ParsedArgs) -> str:
    rpt = build_mim_groups(s.db)
    data = {"num_groups": rpt.num_groups, "num_mim_instances": rpt.num_mim_instances}
    return json.dumps(data) if a.flag("-json") else str(data)


def _h_hier_siblings(s: ShellSession, a: ParsedArgs) -> ObjBag:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "hier_siblings requires an instance")
    bag = _resolve_bag(a.positionals[0], "inst", s)
    if not bag.ids:
        return ObjBag("inst", ())
    sibs = get_mim_siblings(bag.ids[0], s.db)
    return ObjBag("inst", tuple(int(x) for x in sibs))


def _h_audit_layout(s: ShellSession, a: ParsedArgs) -> str:
    diags = [d for d in validate_invariants(s.db) if d.entity_kind.startswith("physical")]
    if a.flag("-json"):
        return json.dumps([d.message for d in diags], indent=2)
    return f"physical_issues={len(diags)}"


def _h_audit_area_delta(s: ShellSession, a: ParsedArgs) -> str:
    tol = float(a.get("-tol_pct", 1.0))
    br = link_design(s.db, area_mismatch_pct=tol)
    mismatches = [d.message for d in br.diags if d.code == "W_AREA_MISMATCH"]
    return f"area_mismatches={len(mismatches)}"


# --- I. Library / Energy ---
def _h_lib_cell_info(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "lib_cell_info requires a cell_def name")
    bag = _resolve_bag(a.positionals[0], "cell_def", s)
    if not bag.ids:
        raise ShellError("E_OBJ_MISSING", "Cell definition not found")
    cid = bag.ids[0]
    lib = s.db.lib
    lines = [
        f"cell={_get_obj_name(s, 'cell_def', cid)} area={float(lib.cell_area[cid]):.4f} "
        f"leak_nW={float(lib.cell_leakage[cid]):.4f} family={int(lib.cell_family_id[cid])}"
    ]
    if a.flag("-pins"):
        for lp in lib.cell_pin_csr.row(cid):
            lpi = int(lp)
            lines.append(
                f"  pin {s.db.strings.lookup(int(lib.pin_name_str[lpi]))} "
                f"dir={PinDir(int(lib.pin_dir[lpi])).name}"
            )
    return "\n".join(lines)


def _h_lib_families(s: ShellSession, a: ParsedArgs) -> str:
    lib = s.db.lib
    min_sz = int(a.get("-min_size", 1))
    rows = []
    for fid in range(lib.num_families):
        sz = lib.family_cells_csr.row_len(fid)
        if sz >= min_sz:
            rows.append(
                {
                    "family_id": fid,
                    "sig": s.db.strings.lookup(int(lib.family_sig_str[fid])),
                    "count": sz,
                }
            )
    if a.flag("-json"):
        return json.dumps(rows, indent=2)
    return "\n".join(f"fam {r['family_id']:3d}: {r['count']:3d} cells ({r['sig']})" for r in rows)


def _h_lib_lut_show(s: ShellSession, a: ParsedArgs) -> str:
    c_bag = _resolve_bag(a.get("-cell"), "cell_def", s)
    if not c_bag.ids:
        raise ShellError("E_OBJ_MISSING", "Cell not found")
    cid = c_bag.ids[0]
    pname = str(a.get("-pin"))
    lib = s.db.lib
    target_lpid = INVALID_ID
    for lp in lib.cell_pin_csr.row(cid):
        if s.db.strings.lookup(int(lib.pin_name_str[int(lp)])) == pname:
            target_lpid = int(lp)
            break
    if target_lpid == INVALID_ID:
        raise ShellError("E_OBJ_MISSING", f"Pin '{pname}' not found on cell")
    arcs = lib.pin_arc_csr.row(target_lpid)
    if arcs.size == 0:
        return "No timing arcs on pin."
    ai = int(arcs[0])
    kind = str(a.get("-kind", "rise"))
    lut_id = int(
        {
            "rise": lib.arc_lut_rise_id[ai],
            "fall": lib.arc_lut_fall_id[ai],
            "slew_r": lib.arc_slew_lut_rise_id[ai],
            "slew_f": lib.arc_slew_lut_fall_id[ai],
        }[kind]
    )
    if lut_id == INVALID_ID:
        return "LUT not present."
    idx1 = lib.lut_idx1_csr.row(lut_id).tolist()
    idx2 = lib.lut_idx2_csr.row(lut_id).tolist()
    val = lookup_lib_lut(s.db, lut_id, idx1[0] if idx1 else 0.0, idx2[0] if idx2 else 0.0)[0]
    return f"lut_id={lut_id} shape=({len(idx1)},{len(idx2)}) corner_val_ps={val:.4f}"


def _h_lib_usage(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    counts: dict[str, int] = {}
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        cid = int(nl.inst_lib_cell_id[iid])
        if cid != INVALID_ID:
            cname = s.db.strings.lookup(int(s.db.lib.cell_name_str[cid]))
            counts[cname] = counts.get(cname, 0) + 1
    top = sorted(counts.items(), key=lambda x: -x[1])[:20]
    if a.flag("-json"):
        return json.dumps(dict(top), indent=2)
    return "\n".join(f"{k:20s}: {v}" for k, v in top)


def _h_energy_area(s: ShellSession, a: ParsedArgs) -> str:
    nl = s.db.netlist
    lib = s.db.lib
    tot = sum(
        float(lib.cell_area[int(nl.inst_lib_cell_id[i])])
        for i in range(nl.num_insts)
        if int(nl.inst_alive[i]) == 1 and int(nl.inst_lib_cell_id[i]) != INVALID_ID
    )
    return json.dumps({"total_area_um2": tot}) if a.flag("-json") else f"total_area={tot:.4f} um^2"


# --- J. RC Overlay ---
def _h_rc_overlay_apply(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "rc_overlay_apply requires <eco.spef>")
    dirty = apply_spef_overlay(str(a.positionals[0]), s.db)
    return f"dirty_nets={len(dirty)}"


# --- L. Audits / Parity / Profiling ---
def _h_audit_db(s: ShellSession, a: ParsedArgs) -> str:
    diags = validate_invariants(s.db)
    if a.flag("-json"):
        return json.dumps(
            [{"code": d.code, "severity": d.severity.value, "msg": d.message} for d in diags],
            indent=2,
        )
    if not diags:
        return "OK: 0 invariant issues."
    return "\n".join(f"[{d.code}] {d.message}" for d in diags[:20])


def _h_audit_graph(s: ShellSession, a: ParsedArgs) -> str:
    st = _ensure_graph(s)
    data = {"loop_cuts": st.loop_cuts, "vertices": s.db.timing.num_vertices}
    return json.dumps(data) if a.flag("-json") else str(data)


def _h_audit_rules(s: ShellSession, a: ParsedArgs) -> str:
    con = s.db.constraints
    data = {"clocks": con.num_clocks, "io_delays": con.num_io_delays, "exc": con.num_exceptions}
    return json.dumps(data) if a.flag("-json") else str(data)


def _h_audit_cone_parity(s: ShellSession, a: ParsedArgs) -> str:
    tol = float(a.get("-tol_ps", 0.01))
    st, _ = _ensure_timing(s)
    inc_update(s.db, st, [])
    inc_at = s.db.timing.at_max.data.copy()
    update_full(s.db, st, default_input_slew_ps=float(s.app_cfg["default_input_slew_ps"]))
    diff = np.nanmax(np.abs(inc_at - s.db.timing.at_max.data)) if inc_at.size else 0.0
    if math.isnan(float(diff)):
        diff = 0.0
    return f"max_diff_ps={float(diff):.6f} pass={float(diff) <= tol}"


def _h_show_topo_hash(s: ShellSession, a: ParsedArgs) -> str:
    _ = a
    return s.db.topology_sha256()


def _h_diff_snaps(s: ShellSession, a: ParsedArgs) -> str:
    _ = s
    if len(a.positionals) < 2:
        raise ShellError("E_CMD_ARG", "diff_snaps requires <snap_a.oedb> <snap_b.oedb>")
    da = load_checkpoint(str(a.positionals[0]))
    db_b = load_checkpoint(str(a.positionals[1]))
    same = da.topology_sha256() == db_b.topology_sha256()
    return f"topology_equal={same} insts=({da.netlist.num_insts},{db_b.netlist.num_insts})"


def _h_bench_high_fan(s: ShellSession, a: ParsedArgs) -> str:
    min_f = int(a.get("-min_fan", 16))
    top_k = int(a.get("-top", 10))
    nl = s.db.netlist
    items = [
        (nl.net_loads_csr.row_len(n), s.db.strings.lookup(int(nl.net_name_str[n])))
        for n in range(nl.num_nets)
        if int(nl.net_alive[n]) == 1 and nl.net_loads_csr.row_len(n) >= min_f
    ]
    items.sort(reverse=True)
    return "\n".join(f"{cnt:5d} {name}" for cnt, name in items[:top_k]) or "None."


def _h_bench_deep_paths(s: ShellSession, a: ParsedArgs) -> str:
    st, _ = _ensure_timing(s)
    min_s = int(a.get("-min_stages", 10))
    top_k = int(a.get("-top", 5))
    found = []
    for ep in st.endpoints[:500]:
        p = extract_path(ep.data_vid, s.db, st, path_type="setup")
        if len(p.stages) >= min_s:
            found.append((len(p.stages), ep.slack_setup_ps, p.stages[-1].pin_name))
    found.sort(reverse=True)
    return "\n".join(
        f"stages={ln:4d} slack={s.fmt_time(sl)} end={nm}" for ln, sl, nm in found[:top_k]
    ) or "None."


# ---------------------------------------------------------------------------
# Complete 212-Command Registry Builder
# ---------------------------------------------------------------------------


def build_registry() -> dict[str, CommandSpec]:
    """Construct the exact 212-command original OpenECO nomenclature registry."""
    specs: list[CommandSpec] = []

    def add(
        name: str,
        category: str,
        phase: str,
        synopsis: str,
        description: str,
        switches: Sequence[SwitchSpec] = (),
        *,
        positionals: Sequence[str] = (),
        examples: Sequence[str] = (),
        see_also: Sequence[str] = (),
        handler: CommandHandler | None = None,
        arg_complete: str = "",
        raw_script_cmd: bool = False,
    ) -> None:
        specs.append(
            CommandSpec(
                name=name,
                category=category,
                phase=phase,
                synopsis=synopsis,
                description=description,
                switches=tuple(switches),
                positionals=tuple(positionals),
                examples=tuple(examples or (name,)),
                see_also=tuple(see_also),
                implemented=handler is not None,
                arg_complete=arg_complete,
                handler=handler,
                raw_script_cmd=raw_script_cmd,
            )
        )

    # ---- A. Shell, Session, Docs & Config (20) ----
    add("doc_page", "shell", "P0", "doc_page [-section CAT] <command>",
        "Display the full manual page for an OpenECO command.",
        [_sw("-section", "str", "Limit lookup to a command category.", metavar="CAT")],
        positionals=["command — exact OpenECO command name"],
        examples=["doc_page show_paths", "doc_page view_boot"],
        see_also=["doc_find", "doc_index", "shell_help"],
        handler=_h_doc_page, arg_complete="cmd")
    add("doc_find", "shell", "P0", "doc_find [keyword]",
        "Search all command names, descriptions, and switches by keyword.",
        examples=["doc_find slack", "doc_find spare"],
        see_also=["doc_page", "doc_index"], handler=_h_doc_find)
    add("doc_index", "shell", "P0", "doc_index [-phase P] [-section CAT] [-json]",
        "List commands filtered by build phase or category.",
        [_sw("-phase", "choice", "Filter by phase tag.",
             choices=("P0", "P1", "P2", "P3", "P4", "P5", "P6")),
         _sw("-section", "str", "Filter by category substring.", metavar="CAT"),
         _sw("-json", "flag", "Emit JSON array.")],
        examples=["doc_index -phase P2", "doc_index -section layout -json"],
        handler=_h_doc_index)
    add("doc_export", "shell", "P0", "doc_export -dir <path> [-format md|txt]",
        "Export all manual pages to Markdown or plain-text files.",
        [_sw("-dir", "str", "Output directory.", required=True, metavar="DIR"),
         _sw("-format", "choice", "Output format.", default="md", choices=("md", "txt"))],
        examples=["doc_export -dir docs/cli -format md"],
        handler=_h_doc_export, arg_complete="file")
    add("shell_help", "shell", "P0", "shell_help [-all] [pattern]",
        "Display command categories or summaries matching a glob pattern.",
        [_sw("-all", "flag", "Print one line per command.")],
        positionals=["pattern — optional glob pattern"],
        examples=["shell_help", "shell_help show_*"],
        handler=_h_shell_help, arg_complete="cmd")
    add("shell_ver", "shell", "P0", "shell_ver [-json]",
        "Print OpenECO version, architecture baseline ID, and command count.",
        [_sw("-json", "flag", "Emit JSON object.")],
        examples=["shell_ver", "shell_ver -json"], handler=_h_shell_ver)
    add("shell_exit", "shell", "P0", "shell_exit [code]",
        "Exit the interactive shell with an optional exit status code.",
        positionals=["code — integer exit status (default 0)"],
        examples=["shell_exit", "shell_exit 0"], handler=_h_shell_exit)
    add("shell_hist", "shell", "P0", "shell_hist [-count N] [-clear]",
        "Display or clear recent interactive shell commands.",
        [_sw("-count", "int", "Maximum entries to display.", default=20),
         _sw("-clear", "flag", "Clear history buffer.")],
        examples=["shell_hist -count 10", "shell_hist -clear"], handler=_h_shell_hist)
    add("shell_alias", "shell", "P0", "shell_alias [name] [expansion...]",
        "Create, query, or list command aliases.",
        examples=["shell_alias sp show_paths -limit 5", "shell_alias"], handler=_h_shell_alias)
    add("shell_unalias", "shell", "P0", "shell_unalias <name>",
        "Remove a previously defined command alias.",
        examples=["shell_unalias sp"], handler=_h_shell_unalias, arg_complete="cmd")
    add("shell_run", "shell", "P0", "shell_run [-echo] [-verbose] <script_file>",
        "Execute an OpenECO command script file in the active session.",
        [_sw("-echo", "flag", "Print script before executing."),
         _sw("-verbose", "flag", "Trace executed lines.")],
        positionals=["script_file — path to script"],
        examples=["shell_run run_dma.oeco"], handler=_h_shell_run, arg_complete="file")
    add("shell_echo", "shell", "P0", "shell_echo [-no_newline] <args...>",
        "Return formatted text back to the console or redirection target.",
        [_sw("-no_newline", "flag", "Suppress trailing newline.")],
        examples=['shell_echo "design ready"'], handler=_h_shell_echo)
    add("shell_tee", "shell", "P0", "shell_tee [-append] [-file path] {block}",
        "Evaluate a command block and mirror its output into a file.",
        [_sw("-append", "flag", "Append instead of truncating."),
         _sw("-file", "str", "Destination log file.", metavar="PATH")],
        examples=['shell_tee -file out.txt {show_summary}'],
        handler=_h_shell_tee, arg_complete="file")
    add("shell_cfg_set", "shell", "P0", "shell_cfg_set <key> <value>",
        "Set a session configuration parameter (e.g. digits, time_display_unit).",
        examples=["shell_cfg_set digits 3", "shell_cfg_set time_display_unit ps"],
        handler=_h_shell_cfg_set)
    add("shell_cfg_get", "shell", "P0", "shell_cfg_get <key>",
        "Read one session configuration parameter.",
        examples=["shell_cfg_get digits"], handler=_h_shell_cfg_get)
    add("shell_cfg_list", "shell", "P0", "shell_cfg_list [pattern]",
        "List session configuration parameters matching an optional glob.",
        examples=["shell_cfg_list", "shell_cfg_list *unit*"], handler=_h_shell_cfg_list)
    add("shell_cfg_reset", "shell", "P0", "shell_cfg_reset [key]",
        "Reset one or all session configuration parameters to defaults.",
        examples=["shell_cfg_reset digits", "shell_cfg_reset"], handler=_h_shell_cfg_reset)
    add("shell_time", "shell", "P0", "shell_time [-reset] [-json]",
        "Report wall-clock elapsed seconds since session start or last reset.",
        [_sw("-reset", "flag", "Restart the session timer."),
         _sw("-json", "flag", "Emit JSON object.")],
        examples=["shell_time", "shell_time -reset"], handler=_h_shell_time)
    add("shell_mem", "shell", "P0", "shell_mem [-json]",
        "Report current resident memory usage (VmRSS) in megabytes.",
        [_sw("-json", "flag", "Emit JSON object.")],
        examples=["shell_mem", "shell_mem -json"], handler=_h_shell_mem)
    add("shell_diag", "shell", "P0", "shell_diag [-mute CODE] [-unmute CODE] [-list]",
        "Manage muted diagnostic codes for interactive display.",
        [_sw("-mute", "str", "Mute diagnostic code.", metavar="CODE"),
         _sw("-unmute", "str", "Unmute diagnostic code.", metavar="CODE"),
         _sw("-list", "flag", "List muted diagnostic codes.")],
        examples=["shell_diag -mute W_UNDRIVEN_NET", "shell_diag -list"], handler=_h_shell_diag)

    # ---- B. Scripting Primitives (14) ----
    for nm, syn, desc, ex, hdl in (
        ("var_set", "var_set <name> [value]", "Get or assign a shell variable.",
         "var_set p 70.0", _h_var_set),
        ("var_del", "var_del <name...>", "Delete one or more shell variables.",
         "var_del p", _h_var_del),
        ("math_eval", "math_eval <expr...>", "Evaluate arithmetic/boolean expression safely.",
         "math_eval 2.5 * 4", _h_math_eval),
        ("seq_make", "seq_make <items...>", "Construct a list value.",
         "seq_make a b c", _h_seq_make),
        ("seq_len", "seq_len <seq>", "Return number of items in a list or bag.",
         "seq_len [seq_make a b]", _h_seq_len),
        ("seq_at", "seq_at <seq> <idx>", "Return element at zero-based index.",
         "seq_at [seq_make x y] 1", _h_seq_at),
        ("seq_push", "seq_push <var> <items...>", "Append items to a list variable.",
         "seq_push xs 1 2", _h_seq_push),
        ("seq_sort", "seq_sort <seq>", "Return a lexicographically sorted list.",
         "seq_sort [seq_make c a b]", _h_seq_sort),
        ("seq_join", "seq_join <items...>", "Concatenate arguments into one space-joined string.",
         "seq_join clk 1", _h_seq_join),
        ("str_op", "str_op <len|eq|match|upper|lower> <args...>",
         "Perform string length, equality, glob match, or case conversion.",
         "str_op upper openeco", _h_str_op),
        ("branch_if", "branch_if <cond> {body} [elif <c> {b}] [else {b}]",
         "Conditional execution using safe arithmetic evaluation.",
         "branch_if {1 < 2} {shell_echo ok}", _h_branch_if),
        ("loop_each", "loop_each <var> <seq> {body}",
         "Iterate variable across a list or bag executing body.",
         "loop_each x [seq_make 1 2] {shell_echo $x}", _h_loop_each),
        ("fn_def", "fn_def <name> {params} {body}",
         "Define a reusable user shell procedure.",
         "fn_def greet {n} {shell_echo hi $n}", _h_fn_def),
        ("run_os", "run_os <command...>",
         "Run an interactive OS command (user convenience only).",
         "run_os ls -la", _h_run_os),
    ):
        add(nm, "script", "P0", syn, desc, examples=[ex], handler=hdl, raw_script_cmd=True)

    # ---- C. Inputs, Snapshots & Patch Export (24) ----
    add("load_lib", "io", "P1", "load_lib [-view V] [-bound early|late] <file.lib...>",
        "Parse one or more Liberty (.lib/.lib.gz) files into LibStore.",
        [_sw("-view", "str", "Target view label.", metavar="VIEW"),
         _sw("-bound", "choice", "Corner timing bound.", choices=("early", "late"))],
        positionals=["file.lib — one or more Liberty files"],
        examples=["load_lib slow_vdd1v2.lib"], handler=_h_load_lib, arg_complete="file")
    add("load_netlist", "io", "P1", "load_netlist -top <module> <file.v...>",
        "Parse IEEE 1364 gate-level Verilog and elaborate top module.",
        [_sw("-top", "str", "Top module name.", required=True, metavar="MOD")],
        positionals=["file.v — one or more gate-level Verilog files"],
        examples=["load_netlist -top dma_mac dma_mac_m.v"],
        handler=_h_load_netlist, arg_complete="file")
    add("load_rules", "io", "P1", "load_rules [-echo] [-quiet] <file.sdc...>",
        "Evaluate standard SDC constraint files into ConstraintStore.",
        [_sw("-echo", "flag", "Echo commands."), _sw("-quiet", "flag", "Suppress warnings.")],
        examples=["load_rules rc.dma_mac_m.slow.sdc"], handler=_h_load_rules, arg_complete="file")
    add("load_rc", "io", "P1", "load_rc [-view V] [-overlay] [-keep_coupling] <file.spef>",
        "Parse SPEF parasitics or apply an incremental eco.spef overlay.",
        [_sw("-view", "str", "Target view name.", metavar="VIEW"),
         _sw("-overlay", "flag", "Replace matching *D_NET entries incrementally."),
         _sw("-keep_coupling", "flag", "Retain cross-net coupling capacitors.")],
        examples=["load_rc chip.spef", "load_rc -overlay eco.spef"],
        handler=_h_load_rc, arg_complete="file")
    add("load_tech_geom", "io", "P1", "load_tech_geom <file.lef...>",
        "Parse LEF technology/cell macro geometry into PhysicalStore.",
        examples=["load_tech_geom tech.lef cells.lef"],
        handler=_h_load_tech_geom, arg_complete="file")
    add("load_floorplan", "io", "P1", "load_floorplan [-spare_glob PAT...] <file.def>",
        "Parse DEF floorplan, rows, site bitmaps, blockages, and spares.",
        [_sw("-spare_glob", "str", "Glob matching spare instances.",
             repeatable=True, metavar="PAT")],
        examples=["load_floorplan -spare_glob *SPARE* chip.def"],
        handler=_h_load_floorplan, arg_complete="file")
    add("bind_design", "io", "P1", "bind_design [-area_tol_pct PCT] [top_module]",
        "Cross-link Netlist, Lib, Parasitic, Physical stores and MIM groups.",
        [_sw("-area_tol_pct", "float", "Liberty vs LEF area warning tolerance %.", default=1.0)],
        examples=["bind_design", "bind_design -area_tol_pct 2.0"], handler=_h_bind_design)
    add("focus_design", "io", "P1", "focus_design [module]",
        "Query or change the active top module in NetlistStore.",
        examples=["focus_design", "focus_design dma_mac"], handler=_h_focus_design)
    add("focus_scope", "io", "P1", "focus_scope [inst_path]",
        "Query or change the active hierarchical display scope.",
        examples=["focus_scope", "focus_scope dma_dut"],
        handler=_h_focus_scope, arg_complete="inst")
    add("save_snap", "io", "P1", "save_snap -path <file.oedb>",
        "Write an atomic SHA-256-verified binary .oedb snapshot.",
        [_sw("-path", "str", "Destination .oedb archive.", metavar="FILE")],
        examples=["save_snap -path dma_mac.oedb"], handler=_h_save_snap, arg_complete="file")
    add("load_snap", "io", "P1", "load_snap [-mmap] <file.oedb>",
        "Verify checksums and reload a binary .oedb snapshot.",
        [_sw("-mmap", "flag", "Use mmap-friendly loading.")],
        examples=["load_snap dma_mac.oedb"], handler=_h_load_snap, arg_complete="file")
    add("audit_snap", "io", "P1", "audit_snap <file.oedb>",
        "Verify SHA-256 digests inside a .oedb checkpoint archive.",
        examples=["audit_snap dma_mac.oedb"], handler=_h_audit_snap, arg_complete="file")
    add("show_libs", "io", "P1", "show_libs [-quiet] [-json]",
        "List all loaded Liberty libraries.",
        [_sw("-quiet", "flag", "Suppress empty warning."), _sw("-json", "flag", "Emit JSON.")],
        examples=["show_libs"], handler=_h_show_libs)
    add("show_designs", "io", "P1", "show_designs [-quiet] [-json]",
        "List all elaborated Verilog module definitions.",
        [_sw("-quiet", "flag", "Suppress empty warning."), _sw("-json", "flag", "Emit JSON.")],
        examples=["show_designs"], handler=_h_show_designs)
    add("show_overview", "io", "P1", "show_overview [-hier] [-json]",
        "Show high-level counts across all OpenECO-DB stores.",
        [_sw("-hier", "flag", "Include hierarchical counts."), _sw("-json", "flag", "Emit JSON.")],
        examples=["show_overview", "show_overview -json"], handler=_h_show_overview)
    add("show_units", "io", "P0", "show_units [-json]",
        "Display the frozen canonical internal unit system.",
        [_sw("-json", "flag", "Emit JSON.")],
        examples=["show_units"], handler=_h_show_units)
    add("show_unlinked", "io", "P1", "show_unlinked [-json]",
        "List black-box macro instances without Liberty definitions.",
        [_sw("-json", "flag", "Emit JSON.")],
        examples=["show_unlinked"], handler=_h_show_unlinked)
    add("clear_design", "io", "P1", "clear_design -confirm",
        "Reset the in-memory DesignDB and cached timing state.",
        [_sw("-confirm", "flag", "Confirm wiping the active session.")],
        examples=["clear_design -confirm"], handler=_h_clear_design)
    for nm, syn, desc, sws, ph, ex in (
        ("emit_netlist", "emit_netlist [-hier] <file.v>",
         "Write full gate-level Verilog from NetlistStore.",
         [_sw("-hier", "flag", "Preserve module hierarchy.")], "P3", "emit_netlist out.v"),
        ("emit_netlist_delta", "emit_netlist_delta -src orig.v -out patched.v [-fp_delta d.def]",
         "Emit minimally patched Verilog preserving escaped names and optional DEF delta.",
         [_sw("-src", "str", "Original Verilog source.", required=True),
          _sw("-out", "str", "Patched Verilog output.", required=True),
          _sw("-fp_delta", "str", "Optional DEF delta output.")],
         "P3", "emit_netlist_delta -src orig.v -out patched.v"),
        ("emit_sta_patch", "emit_sta_patch <file.tcl>",
         "Emit standalone OpenSTA-dialect ECO script (replace_cell).",
         [], "P3", "emit_sta_patch eco_opensta.tcl"),
        ("emit_generic_patch", "emit_generic_patch <file.tcl>",
         "Emit tool-independent generic signoff Tcl patch.",
         [], "P3", "emit_generic_patch eco_generic.tcl"),
        ("emit_pnr_patch", "emit_pnr_patch <file.tcl>",
         "Emit standalone OpenROAD external P&R ECO script.",
         [], "P3", "emit_pnr_patch eco_openroad.tcl"),
        ("emit_rc_overlay", "emit_rc_overlay <file.spef>",
         "Export modified net RC trees as an incremental SPEF overlay.",
         [], "P5", "emit_rc_overlay out.spef"),
    ):
        add(nm, "io", ph, syn, desc, sws, examples=[ex], arg_complete="file")

    # ---- D. Object Search, Bags & Properties (26) ----
    _find_sws = (
        _sw("-regex", "flag", "Interpret patterns as regular expressions.", mutex="match_mode"),
        _sw("-icase", "flag", "Case-insensitive matching."),
        _sw("-match", "str", "Property filter predicate.", metavar="EXPR"),
        _sw("-quiet", "flag", "Suppress empty-result messages."),
    )
    add("find_port", "query", "P1", "find_port [-regex] [-icase] [-match EXPR] [globs...]",
        "Query top-level port pins into a typed ObjBag.",
        _find_sws, examples=["find_port clk*", "find_port -match {dir == input}"],
        handler=_make_finder("port"), arg_complete="port")
    add("find_pin", "query", "P1", "find_pin [-hier] [-leaf] [-regex] [-match EXPR] [globs...]",
        "Query instance and port pins into a typed ObjBag.",
        (*_find_sws, _sw("-hier", "flag", "Search hierarchically."),
         _sw("-leaf", "flag", "Limit to leaf pins.")),
        examples=["find_pin */Q", "find_pin -match {is_clock == 1}"],
        handler=_make_finder("pin"), arg_complete="pin")
    add("find_net", "query", "P1",
        "find_net [-hier] [-flat_root] [-regex] [-match EXPR] [globs...]",
        "Query nets into a typed ObjBag.",
        (*_find_sws, _sw("-hier", "flag", "Search hierarchically."),
         _sw("-flat_root", "flag", "Return root net of alias group.")),
        examples=["find_net *clk*", "find_net -match {load_count > 16}"],
        handler=_make_finder("net"), arg_complete="net")
    add("find_inst", "query", "P1", "find_inst [-hier] [-leaf] [-regex] [-match EXPR] [globs...]",
        "Query cell and module instances into a typed ObjBag.",
        (*_find_sws, _sw("-hier", "flag", "Search hierarchically."),
         _sw("-leaf", "flag", "Limit to leaf cells.")),
        examples=["find_inst -match {is_seq == 1}", "find_inst dma_dut/*"],
        handler=_make_finder("inst"), arg_complete="inst")
    add("find_clk", "query", "P1", "find_clk [-regex] [-icase] [-match EXPR] [globs...]",
        "Query defined clocks into a typed ObjBag.",
        _find_sws, examples=["find_clk *"], handler=_make_finder("clk"), arg_complete="clk")
    add("find_lib", "query", "P1", "find_lib [-regex] [-icase] [globs...]",
        "Query loaded Liberty libraries into a typed ObjBag.",
        _find_sws, examples=["find_lib *"], handler=_make_finder("lib"))
    add("find_cell_def", "query", "P1", "find_cell_def [-regex] [-match EXPR] [globs...]",
        "Query Liberty cell definitions into a typed ObjBag.",
        _find_sws, examples=["find_cell_def INV*", "find_cell_def -match {is_seq == 1}"],
        handler=_make_finder("cell_def"), arg_complete="cell")
    add("find_pin_def", "query", "P1", "find_pin_def [-regex] [-match EXPR] [globs...]",
        "Query Liberty pin definitions into a typed ObjBag.",
        _find_sws, examples=["find_pin_def CK"], handler=_make_finder("pin_def"))
    add("find_arc", "query", "P2", "find_arc [-src pin] [-dst pin]",
        "Query timing graph arcs connecting source and/or destination pins.",
        [_sw("-src", "obj", "Source pin or bag."), _sw("-dst", "obj", "Destination pin or bag.")],
        examples=["find_arc -src [find_pin g0/A] -dst [find_pin g0/Y]"],
        handler=_h_find_arc, arg_complete="pin")
    add("find_in_ports", "query", "P1", "find_in_ports [-no_clks]",
        "Return all top-level input/inout port pins.",
        [_sw("-no_clks", "flag", "Exclude clock ports.")],
        examples=["find_in_ports -no_clks"], handler=_h_find_in_ports)
    add("find_out_ports", "query", "P1", "find_out_ports",
        "Return all top-level output/inout port pins.",
        examples=["find_out_ports"], handler=_h_find_out_ports)
    add("find_all_clks", "query", "P1", "find_all_clks",
        "Return all defined clocks in ConstraintStore.",
        examples=["find_all_clks"], handler=_h_find_all_clks)
    add("find_seq", "query", "P1", "find_seq [-data|-clock|-out]",
        "Query sequential instances or their data/clock/output pins.",
        [_sw("-data", "flag", "Return data input pins.", mutex="seq_pin"),
         _sw("-clock", "flag", "Return clock input pins.", mutex="seq_pin"),
         _sw("-out", "flag", "Return output pins.", mutex="seq_pin")],
        examples=["find_seq", "find_seq -clock"], handler=_h_find_seq)
    add("find_spares", "query", "P1", "find_spares [-free] [-used] [-family SIG]",
        "Query pre-placed spare instances registered in PhysicalStore.",
        [_sw("-free", "flag", "Only unused spares."),
         _sw("-used", "flag", "Only bound spares."),
         _sw("-family", "str", "Filter by Boolean family signature.")],
        examples=["find_spares -free"], handler=_h_find_spares)
    add("bag_names", "bag", "P1", "bag_names <bag>",
        "Return verbatim object names for every element in a bag.",
        examples=["bag_names [find_all_clks]"], handler=_h_bag_names)
    add("bag_len", "bag", "P1", "bag_len <bag>",
        "Return the element count of an ObjBag or list.",
        examples=["bag_len [find_inst]"], handler=_h_bag_len)
    add("bag_at", "bag", "P1", "bag_at <bag> <index>",
        "Return a single-element ObjBag at the specified index.",
        examples=["bag_at [find_all_clks] 0"], handler=_h_bag_at)
    add("bag_filter", "bag", "P1", "bag_filter <bag> <expr>",
        "Filter an ObjBag using a safe property predicate expression.",
        examples=['bag_filter [find_inst] "area > 5.0"'], handler=_h_bag_filter)
    add("bag_sort", "bag", "P1", "bag_sort [-desc] <bag> <prop>",
        "Sort an ObjBag by a named object property.",
        [_sw("-desc", "flag", "Sort in descending order.")],
        examples=["bag_sort -desc [find_net] load_count"], handler=_h_bag_sort)
    add("bag_union", "bag", "P1", "bag_union [-unique] <bag_a> <bag_b>",
        "Concatenate two bags of the same kind.",
        [_sw("-unique", "flag", "Deduplicate object IDs.")],
        examples=["bag_union -unique $a $b"], handler=_h_bag_union)
    add("bag_diff", "bag", "P1", "bag_diff <bag_a> <bag_b>",
        "Return elements in bag_a not present in bag_b.",
        examples=["bag_diff $all $locked"], handler=_h_bag_diff)
    add("bag_append", "bag", "P1", "bag_append [-unique] <var> <bag>",
        "Append elements into a bag variable in place.",
        [_sw("-unique", "flag", "Deduplicate object IDs.")],
        examples=["bag_append -unique my_bag [find_port clk]"], handler=_h_bag_append)
    add("bag_each", "bag", "P1", "bag_each <var> <bag> {block}",
        "Iterate over every object in a bag executing a script block.",
        examples=["bag_each p [find_all_clks] {shell_echo [bag_names $p]}"],
        handler=_h_bag_each, raw_script_cmd=True)
    add("bag_slice", "bag", "P1", "bag_slice <bag> <start> <end>",
        "Extract a half-open slice [start, end) from a bag.",
        examples=["bag_slice [find_inst] 0 5"], handler=_h_bag_slice)
    add("prop_get", "bag", "P1", "prop_get [-quiet] <bag> <prop>",
        "Read one named property from the first object in a bag.",
        [_sw("-quiet", "flag", "Return empty string on empty bag.")],
        examples=["prop_get [find_all_clks] period_ps"], handler=_h_prop_get)
    add("prop_list", "bag", "P1", "prop_list [-kind CLS] [-json]",
        "List supported properties per object class.",
        [_sw("-kind", "choice", "Filter to one class.", choices=tuple(_PROPS_BY_KIND)),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["prop_list -kind pin"], handler=_h_prop_list)

    # ---- E. Interactive Timing & Limit Rules (24) ----
    add("rule_units", "rule", "P1", "rule_units [-time U] [-cap U] [-res U] [-volt U] [-pwr U]",
        "Configure input units for interactive rule commands.",
        [_sw("-time", "str", "Time unit (ns/ps/fs)."), _sw("-cap", "str", "Cap unit (pF/fF)."),
         _sw("-res", "str", "Res unit (ohm/kohm)."), _sw("-volt", "str", "Voltage unit (V/mV)."),
         _sw("-pwr", "str", "Power unit (nW/uW/mW).")],
        examples=["rule_units -time ns -cap pF"], handler=_h_rule_passthrough("set_units"))
    add("rule_clk", "rule", "P1", "rule_clk [-name N] -period T [-edges {r f}] [-add] [port]",
        "Define a primary or virtual clock (period in ns).",
        [_sw("-name", "str", "Clock name."),
         _sw("-period", "float", "Clock period in ns.", required=True),
         _sw("-edges", "pair", "Waveform edges {rise fall} in ns."),
         _sw("-add", "flag", "Allow multiple clocks on one port.")],
        examples=["rule_clk -name clk -period 10.0 -edges {0 5} [find_port clk]"],
        handler=_h_rule_clk, arg_complete="port")
    add("rule_gen_clk", "rule", "P1",
        "rule_gen_clk [-name N] -src P [-parent C] [-div D|-mul M] target",
        "Define a generated clock derived from a master clock pin.",
        [_sw("-name", "str", "Generated clock name."),
         _sw("-src", "obj", "Master source pin.", required=True),
         _sw("-parent", "str", "Master clock name."),
         _sw("-div", "float", "Divide factor.", mutex="ratio"),
         _sw("-mul", "float", "Multiply factor.", mutex="ratio")],
        examples=["rule_gen_clk -name clk_div -src clk -div 2 [find_pin u_ff/Q]"],
        handler=_h_rule_passthrough("create_generated_clock"))
    for nm, sdc_eq, desc in (
        ("rule_io_in", "set_input_delay", "Attach external input arrival delay (ns) to port(s)."),
        ("rule_io_out", "set_output_delay",
         "Attach external output required delay (ns) to port(s)."),
    ):
        add(nm, "rule", "P1",
            f"{nm} [-clock C] [-min|-max] [-rise|-fall] [-add_delay] <val> <ports>",
            desc,
            [_sw("-clock", "obj", "Reference clock name or bag."),
             _sw("-min", "flag", "Early bound.", mutex="bnd"),
             _sw("-max", "flag", "Late bound.", mutex="bnd"),
             _sw("-rise", "flag", "Rise edge."), _sw("-fall", "flag", "Fall edge."),
             _sw("-add_delay", "flag", "Keep prior constraints on port.")],
            examples=[f"{nm} -clock clk -max 0.5 [find_port in_a]"],
            handler=_h_rule_passthrough(sdc_eq))
    add("rule_ideal", "rule", "P1", "rule_ideal [-local_only] <targets>",
        "Mark clock/reset nets as ideal (zero wire delay and zero cap).",
        [_sw("-local_only", "flag", "Do not propagate downstream.")],
        examples=["rule_ideal [find_port clk]"],
        handler=_h_rule_passthrough("set_ideal_network"))
    add("rule_const_pin", "rule", "P1", "rule_const_pin <0|1> <pin_bag>",
        "Apply constant case value (0 or 1) to pin(s) for arc pruning.",
        examples=["rule_const_pin 1 [find_pin u_mux/SEL]"],
        handler=_h_rule_const_pin, arg_complete="pin")
    for nm, sdc_eq, desc, has_v in (
        ("rule_exc_skip", "set_false_path",
         "Mark paths false (excluded from slack summaries).", False),
        ("rule_exc_cycles", "set_multicycle_path",
         "Assign multicycle setup/hold multiplier.", True),
        ("rule_exc_min", "set_min_delay", "Override minimum path delay requirement (ns).", True),
        ("rule_exc_max", "set_max_delay", "Override maximum path delay requirement (ns).", True),
    ):
        sws = [
            _sw("-from", "obj", "Launch startpoint(s)."),
            _sw("-through", "obj", "Intermediate through pin(s)."),
            _sw("-to", "obj", "Capture endpoint(s)."),
        ]
        if nm == "rule_exc_cycles":
            sws.extend([_sw("-setup", "flag", "Setup check.", mutex="mc"),
                        _sw("-hold", "flag", "Hold check.", mutex="mc")])
        ex = f"{nm} -from [find_pin a] -to [find_pin b]" + (" 2" if has_v else "")
        add(nm, "rule", "P1", f"{nm} [-from F] [-through TH] [-to T]{' <val>' if has_v else ''}",
            desc, sws, examples=[ex], handler=_h_rule_passthrough(sdc_eq))
    add("rule_scale", "rule", "P1", "rule_scale [-early|-late] [-clk|-data] <factor>",
        "Set global OCV timing derate multiplier.",
        [_sw("-early", "flag", "Early bound.", mutex="bnd"),
         _sw("-late", "flag", "Late bound.", mutex="bnd"),
         _sw("-clk", "flag", "Clock paths.", mutex="path_k"),
         _sw("-data", "flag", "Data paths.", mutex="path_k")],
        examples=["rule_scale -late -data 1.05"], handler=_h_rule_scale)
    add("rule_slew_max", "rule", "P1", "rule_slew_max [-clk_net|-data_net] <val_ns>",
        "Set global max transition limit (converted to canonical ps).",
        [_sw("-clk_net", "flag", "Apply to clock nets.", mutex="slew_t"),
         _sw("-data_net", "flag", "Apply to data nets.", mutex="slew_t")],
        examples=["rule_slew_max -data_net 0.25"], handler=_h_rule_slew_max)
    add("rule_cap_max", "rule", "P1", "rule_cap_max <val_pF>",
        "Set global max capacitance DRC limit (pF).",
        examples=["rule_cap_max 0.08"], handler=_h_rule_cap_max)
    add("rule_fan_max", "rule", "P1", "rule_fan_max <val>",
        "Set global max fanout load limit.",
        examples=["rule_fan_max 16"], handler=_h_rule_fan_max)
    add("rule_ban_cell", "rule", "P1", "rule_ban_cell <cell_def_bag>",
        "Exclude Liberty cell definitions from ECO selection.",
        examples=["rule_ban_cell [find_cell_def *X32*]"],
        handler=_h_rule_ban_cell, arg_complete="cell")
    add("rule_lock", "rule", "P1", "rule_lock <inst_or_net_bag>",
        "Mark instances or nets immutable (DONT_TOUCH).",
        examples=["rule_lock [find_inst u_critical*]"], handler=_h_rule_lock)
    add("rule_clk_domain", "rule", "P1", "rule_clk_domain [-asynchronous] -group <clks>",
        "Declare asynchronous or exclusive clock domain groups.",
        [_sw("-asynchronous", "flag", "Asynchronous domains."),
         _sw("-group", "list", "Clock list.", repeatable=True)],
        examples=["rule_clk_domain -asynchronous -group {clk_a} -group {clk_b}"],
        handler=_h_rule_passthrough("set_clock_groups"))
    add("rule_clk_jitter", "rule", "P1", "rule_clk_jitter <val_ns> <target>",
        "Specify clock uncertainty margin (ns).",
        examples=["rule_clk_jitter 0.05 clk"],
        handler=_h_rule_passthrough("set_clock_uncertainty"))
    add("rule_clk_offset", "rule", "P1", "rule_clk_offset <val_ns> <target>",
        "Specify clock latency / insertion offset (ns).",
        examples=["rule_clk_offset 0.1 clk"],
        handler=_h_rule_passthrough("set_clock_latency"))
    add("rule_ext_cap", "rule", "P1", "rule_ext_cap <val_pF> <port>",
        "Attach external load capacitance to output port(s).",
        examples=["rule_ext_cap 0.02 out_a"], handler=_h_rule_passthrough("set_load"))
    add("rule_ext_slew", "rule", "P1", "rule_ext_slew <val_ns> <port>",
        "Attach external input transition slew to input port(s).",
        examples=["rule_ext_slew 0.05 in_a"],
        handler=_h_rule_passthrough("set_input_transition"))
    add("show_rules", "rule", "P1", "show_rules [-kind clk|exc|drc] [-json]",
        "Inspect active clocks, exceptions, and global DRC limits as JSON.",
        [_sw("-kind", "choice", "Filter rule class.", choices=("clk", "exc", "drc")),
         _sw("-json", "flag", "Emit JSON (default).")],
        examples=["show_rules -kind clk"], handler=_h_show_rules)
    add("drop_rule", "rule", "P3", "drop_rule [-clk|-exc] <id>",
        "Remove a clock or exception rule by ID or name.",
        [_sw("-clk", "flag", "Drop clock.", mutex="dk"),
         _sw("-exc", "flag", "Drop exception.", mutex="dk")],
        examples=["drop_rule -exc 0"])

    # ---- F. Analysis, Timing Inspection & Cone Tracing (28) ----
    add("eval_timing", "timing", "P2", "eval_timing [-full] [-cone] [-in_slew PS]",
        "Build/update timing graph and run full or dirty-cone STA.",
        [_sw("-full", "flag", "Rebuild timing graph from scratch.", mutex="mode"),
         _sw("-cone", "flag", "Incremental dirty-cone update.", mutex="mode"),
         _sw("-in_slew", "float", "Default primary input slew (ps).", default=0.0)],
        examples=["eval_timing", "eval_timing -full -in_slew 10"], handler=_h_eval_timing)
    add("eval_drc", "timing", "P2", "eval_drc [-net BAG] [-all]",
        "Evaluate max_capacitance, max_transition, and max_fanout checks.",
        [_sw("-net", "obj", "Restrict checks to specified net(s)."),
         _sw("-all", "flag", "Check all live nets (default).")],
        examples=["eval_drc", "eval_drc -net [find_net n1]"], handler=_h_eval_drc)
    _path_sws = (
        _sw("-from", "obj", "Launch startpoint pin(s)."),
        _sw("-via", "obj", "Intermediate pin(s)."),
        _sw("-to", "obj", "Capture endpoint pin(s)."),
        _sw("-bound", "choice", "Late (setup) or early (hold).", default="late",
            choices=("late", "early")),
        _sw("-limit", "int", "Maximum paths to display.", default=5),
        _sw("-below", "float", "Only include paths with slack < value (ps)."),
        _sw("-with_pins", "flag", "Print every stage pin along path."),
        _sw("-with_slew", "flag", "Include stage transition slew."),
        _sw("-with_cap", "flag", "Include lumped stage load cap."),
        _sw("-with_net", "flag", "Include net names."),
        _sw("-json", "flag", "Emit JSON array."),
    )
    add("show_paths", "timing", "P2",
        "show_paths [-bound late|early] [-limit N] [-to PIN] [-with_pins] [-json]",
        "Display worst timing paths with optional stage-by-stage breakdown.",
        _path_sws, examples=["show_paths -limit 3 -with_pins", "show_paths -bound early -json"],
        handler=_h_show_paths)
    add("show_late_paths", "timing", "P2", "show_late_paths [-limit N] [-with_pins] [-json]",
        "Shortcut for worst late (setup) timing paths.",
        _path_sws, examples=["show_late_paths -limit 5"], handler=_h_show_late_paths)
    add("show_early_paths", "timing", "P2", "show_early_paths [-limit N] [-with_pins] [-json]",
        "Shortcut for worst early (hold) timing paths.",
        _path_sws, examples=["show_early_paths -limit 5"], handler=_h_show_early_paths)
    add("show_worst", "timing", "P2", "show_worst [-bound late|early] [-json]",
        "Print worst negative (or minimum positive) slack.",
        [_sw("-bound", "choice", "Timing bound.", default="late", choices=("late", "early")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_worst", "show_worst -bound early"], handler=_h_show_worst)
    add("show_total_neg", "timing", "P2", "show_total_neg [-bound late|early] [-json]",
        "Print total negative slack (TNS) across violating endpoints.",
        [_sw("-bound", "choice", "Timing bound.", default="late", choices=("late", "early")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_total_neg -bound late"], handler=_h_show_total_neg)
    add("show_fail_cnt", "timing", "P2", "show_fail_cnt [-bound late|early] [-json]",
        "Print count of endpoints with negative slack.",
        [_sw("-bound", "choice", "Timing bound.", default="late", choices=("late", "early")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_fail_cnt -bound late"], handler=_h_show_fail_cnt)
    add("show_summary", "timing", "P2", "show_summary [-json]",
        "Display compact late/early slack, DRC, and timing-graph QoR summary.",
        [_sw("-json", "flag", "Emit JSON.")],
        examples=["show_summary", "show_summary -json"], handler=_h_show_summary)
    add("show_clks", "timing", "P2", "show_clks [-skew] [-details] [-json]",
        "Display defined clocks, periods, edges, and attributes.",
        [_sw("-skew", "flag", "Show skew summary."), _sw("-details", "flag", "Extra metadata."),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_clks -json"], handler=_h_show_clks)
    add("show_stage", "timing", "P2", "show_stage -from PIN -to PIN [-edge rise|fall] [-json]",
        "Inspect computed arc delay and output slew between two pins.",
        [_sw("-from", "obj", "Source pin.", required=True),
         _sw("-to", "obj", "Destination pin.", required=True),
         _sw("-edge", "choice", "Destination edge.", default="rise", choices=("rise", "fall")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_stage -from [find_pin g0/A] -to [find_pin g0/Y]"],
        handler=_h_show_stage, arg_complete="pin")
    add("show_net", "timing", "P1", "show_net [-pins] [-cap] [-rc] [-fan] <net_or_bag>",
        "Display driver, load count, and total capacitance of matching net(s).",
        [_sw("-pins", "flag", "Include pins."), _sw("-cap", "flag", "Show cap breakdown."),
         _sw("-rc", "flag", "Show RC mode."), _sw("-fan", "flag", "Show fanout.")],
        examples=["show_net clk", "show_net [find_net n*]"],
        handler=_h_show_net, arg_complete="net")
    add("show_inst", "timing", "P1", "show_inst [-pins] [-props] [-area] <inst_or_bag>",
        "Display cell master, area, and pin count for matching instance(s).",
        [_sw("-pins", "flag", "Include pins."), _sw("-props", "flag", "Include flags."),
         _sw("-area", "flag", "Highlight area.")],
        examples=["show_inst u_ff"], handler=_h_show_inst, arg_complete="inst")
    add("show_pin", "timing", "P2", "show_pin [-slack] [-arr] [-req] [-slew] [-cap] <pin_or_bag>",
        "Display direction, connected net, arrival time, and slew for pin(s).",
        [_sw("-slack", "flag", "Include slack."), _sw("-arr", "flag", "Include arrival."),
         _sw("-req", "flag", "Include required."), _sw("-slew", "flag", "Include slew."),
         _sw("-cap", "flag", "Include cap.")],
        examples=["show_pin clk", "show_pin [find_pin */D]"],
        handler=_h_show_pin, arg_complete="pin")
    add("show_drc", "timing", "P2", "show_drc [-cap|-slew|-fan] [-only_fail] [-json]",
        "List electrical DRC violations sorted worst-first by slack.",
        [_sw("-cap", "flag", "Max capacitance only.", mutex="dk"),
         _sw("-slew", "flag", "Max transition only.", mutex="dk"),
         _sw("-fan", "flag", "Max fanout only.", mutex="dk"),
         _sw("-only_fail", "flag", "Show violating items only."),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_drc -cap", "show_drc -json"], handler=_h_show_drc)
    add("show_rc", "timing", "P2", "show_rc [-net NET] [-pi] [-summary] [-json]",
        "Display ParasiticStore counts or O'Brien-Savarino pi-model for a net.",
        [_sw("-net", "obj", "Inspect one net."), _sw("-pi", "flag", "Show pi reduction."),
         _sw("-summary", "flag", "Global summary."), _sw("-json", "flag", "Emit JSON.")],
        examples=["show_rc -summary", "show_rc -net n1 -pi"],
        handler=_h_show_rc, arg_complete="net")
    add("show_graph", "timing", "P2", "show_graph [-loops] [-levels] [-summary] [-json]",
        "Report timing graph vertex/arc/endpoint counts and loop cuts.",
        [_sw("-loops", "flag", "Show loop cuts."), _sw("-levels", "flag", "Show levels."),
         _sw("-summary", "flag", "Summary counts."), _sw("-json", "flag", "Emit JSON.")],
        examples=["show_graph -summary"], handler=_h_show_graph)
    add("show_common_clk_credit", "timing", "P2",
        "show_common_clk_credit -launch PIN -capture PIN [-json]",
        "Compute lowest-common-clock-pin CRPR credit between two clock pins.",
        [_sw("-launch", "obj", "Launch FF clock pin.", required=True),
         _sw("-capture", "obj", "Capture FF clock pin.", required=True),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_common_clk_credit -launch u1/CK -capture u2/CK"],
        handler=_h_show_common_clk_credit, arg_complete="pin")
    add("show_clk_tree", "timing", "P2", "show_clk_tree [-depth N] [-json]",
        "Report propagated clock-tree pin count and root summary.",
        [_sw("-depth", "int", "Max traversal depth.", default=16),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["show_clk_tree"], handler=_h_show_clk_tree)
    add("trace_cone_in", "timing", "P2",
        "trace_cone_in -to PINS [-flat] [-insts_only] [-hops N]",
        "Trace combinational fanin cone backward from target pin(s).",
        [_sw("-to", "obj", "Target pin(s).", required=True),
         _sw("-flat", "flag", "Flatten hierarchy."),
         _sw("-insts_only", "flag", "Return owning instances instead of pins."),
         _sw("-hops", "int", "Maximum traversal hops.", default=64)],
        examples=["trace_cone_in -to [find_pin u_ff/D] -insts_only"],
        handler=lambda s, a: _h_trace_cone(s, a, forward=False), arg_complete="pin")
    add("trace_cone_out", "timing", "P2",
        "trace_cone_out -from PINS [-flat] [-insts_only] [-hops N]",
        "Trace combinational fanout cone forward from source pin(s).",
        [_sw("-from", "obj", "Source pin(s).", required=True),
         _sw("-flat", "flag", "Flatten hierarchy."),
         _sw("-insts_only", "flag", "Return owning instances instead of pins."),
         _sw("-hops", "int", "Maximum traversal hops.", default=64)],
        examples=["trace_cone_out -from [find_port rst_n] -hops 4"],
        handler=lambda s, a: _h_trace_cone(s, a, forward=True), arg_complete="pin")
    add("trace_path", "timing", "P2", "trace_path -ep PIN [-bound late|early] [-json]",
        "Print stage-by-stage timing trace to one endpoint pin.",
        [_sw("-ep", "obj", "Endpoint pin.", required=True),
         _sw("-bound", "choice", "Timing bound.", default="late", choices=("late", "early")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["trace_path -ep [find_pin u_ff/D]"],
        handler=_h_trace_path, arg_complete="pin")
    add("trace_clk", "timing", "P2", "trace_clk -pin PIN",
        "Walk clock-tree parent pointers from a sequential clock pin to its root.",
        [_sw("-pin", "obj", "Clock pin.", required=True)],
        examples=["trace_clk -pin [find_pin u_ff/CK]"],
        handler=_h_trace_clk, arg_complete="pin")
    for nm, ph, syn, desc, sws, ex in (
        ("eval_path_exact", "P5", "eval_path_exact [-thresh PS] [-limit N]",
         "Run HyperTrace-style exact single-path slew PBA refinement.",
         [_sw("-thresh", "float", "GBA slack threshold (ps).", default=0.0),
          _sw("-limit", "int", "Max paths per endpoint.", default=50)],
         "eval_path_exact -thresh 20"),
        ("show_path_exact", "P5", "show_path_exact [-below PS] [-limit N] [-json]",
         "Display PBA-refined paths distinguishing false GBA violations.",
         [_sw("-below", "float", "Slack filter (ps)."),
          _sw("-limit", "int", "Path count.", default=10),
          _sw("-json", "flag", "Emit JSON.")],
         "show_path_exact -limit 5"),
        ("show_coverage", "P3", "show_coverage [-json]",
         "Summarize constrained vs unconstrained endpoints and coverage gaps.",
         [_sw("-json", "flag", "Emit JSON.")], "show_coverage -json"),
        ("show_crosstalk", "P6", "show_crosstalk [-above VAL] [-json]",
         "Report coupling-induced delta-delay and glitch-bump suspects (Phase 6).",
         [_sw("-above", "float", "Minimum delta delay (ps).", default=1.0),
          _sw("-json", "flag", "Emit JSON.")], "show_crosstalk -above 2.0"),
        ("show_ep_hist", "P3", "show_ep_hist [-bins N] [-bound late|early] [-json]",
         "Display endpoint slack histogram across bins.",
         [_sw("-bins", "int", "Histogram bin count.", default=10),
          _sw("-bound", "choice", "Timing bound.", default="late", choices=("late", "early")),
          _sw("-json", "flag", "Emit JSON.")], "show_ep_hist -bins 8"),
    ):
        add(nm, "timing", ph, syn, desc, sws, examples=[ex])

    # ---- G. Layout, Site Grid, Spares & MIM (16) ----
    add("layout_die", "layout", "P1", "layout_die [-json]",
        "Display die boundary coordinates in canonical micrometers.",
        [_sw("-json", "flag", "Emit JSON.")], examples=["layout_die"], handler=_h_layout_die)
    add("layout_rows", "layout", "P1", "layout_rows [-summary] [-json]",
        "Report standard-cell placement row count and summary.",
        [_sw("-summary", "flag", "Summary count."), _sw("-json", "flag", "Emit JSON.")],
        examples=["layout_rows"], handler=_h_layout_rows)
    add("layout_occ", "layout", "P1", "layout_occ [-row ID] [-json]",
        "Report packed uint64 site-occupancy utilization across rows.",
        [_sw("-row", "int", "Filter to one row ID."), _sw("-json", "flag", "Emit JSON.")],
        examples=["layout_occ"], handler=_h_layout_occ)
    add("layout_macros", "layout", "P1", "layout_macros [-obs] [-json]",
        "Report LEF macro count and optional obstruction counts.",
        [_sw("-obs", "flag", "Include obstruction boxes."), _sw("-json", "flag", "Emit JSON.")],
        examples=["layout_macros"], handler=_h_layout_macros)
    add("layout_blocks", "layout", "P1", "layout_blocks [-kind hard|soft|partial] [-json]",
        "Report placement blockage count by kind.",
        [_sw("-kind", "choice", "Blockage kind.", choices=("hard", "soft", "partial")),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["layout_blocks"], handler=_h_layout_blocks)
    add("layout_spares", "layout", "P1", "layout_spares [-free] [-used] [-json]",
        "Report pre-placed spare-cell pool count.",
        [_sw("-free", "flag", "Free spares."), _sw("-used", "flag", "Consumed spares."),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["layout_spares -free"], handler=_h_layout_spares)
    add("layout_inst", "layout", "P1", "layout_inst [-unplaced] [-fixed] [-name INST]",
        "Inspect placement coordinates and orientation for an instance or summary.",
        [_sw("-unplaced", "flag", "Unplaced summary."), _sw("-fixed", "flag", "Fixed summary."),
         _sw("-name", "obj", "Instance name or bag.")],
        examples=["layout_inst -name u_ff"], handler=_h_layout_inst, arg_complete="inst")
    add("layout_grid", "layout", "P1", "layout_grid [-tile_um]",
        "Display coarse 2D spatial lookup grid dimensions and tile size.",
        [_sw("-tile_um", "flag", "Print tile size in um.")],
        examples=["layout_grid"], handler=_h_layout_grid)
    add("hier_tree", "layout", "P1", "hier_tree [-depth N] [-json]",
        "Display elaborated module hierarchy summary.",
        [_sw("-depth", "int", "Maximum display depth.", default=2),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["hier_tree -depth 3"], handler=_h_hier_tree)
    add("hier_mim", "layout", "P1", "hier_mim [-group ID] [-json]",
        "Report multiply-instantiated module (MIM) groups.",
        [_sw("-group", "int", "Inspect one MIM group ID."), _sw("-json", "flag", "Emit JSON.")],
        examples=["hier_mim"], handler=_h_hier_mim)
    add("hier_siblings", "layout", "P1", "hier_siblings <inst>",
        "Return all live sibling instances sharing the same MIM group.",
        examples=["hier_siblings u_b0"], handler=_h_hier_siblings, arg_complete="inst")
    add("audit_layout", "layout", "P1", "audit_layout [-overlaps] [-json]",
        "Check physical die-box and placement invariants.",
        [_sw("-overlaps", "flag", "Check site overlaps."), _sw("-json", "flag", "Emit JSON.")],
        examples=["audit_layout"], handler=_h_audit_layout)
    add("audit_area_delta", "layout", "P1", "audit_area_delta [-tol_pct PCT]",
        "Cross-check Liberty cell area vs LEF macro size (w * h).",
        [_sw("-tol_pct", "float", "Warning threshold percent.", default=1.0)],
        examples=["audit_area_delta -tol_pct 1.0"], handler=_h_audit_area_delta)
    for nm, ph, syn, desc, sws, ex in (
        ("layout_find_slot", "P3", "layout_find_slot -cell DEF -xy {x y} [-max_disp UM]",
         "Find nearest legal open placement site matching row symmetry.",
         [_sw("-cell", "str", "Library cell name.", required=True),
          _sw("-xy", "pair", "Target coordinates {x y} um.", required=True),
          _sw("-max_disp", "float", "Maximum search radius um.", default=20.0)],
         "layout_find_slot -cell BUFX4 -xy {10 20}"),
        ("layout_take_spare", "P3", "layout_take_spare -cell DEF -xy {x y}",
         "Bind nearest compatible spare cell for Freeze-Silicon ECO.",
         [_sw("-cell", "str", "Required cell family/name.", required=True),
          _sw("-xy", "pair", "Target coordinates {x y} um.", required=True)],
         "layout_take_spare -cell INVX2 -xy {10 20}"),
        ("layout_density", "P5", "layout_density [-tile_um UM]",
         "Compute tile-by-tile placement utilization proxy.",
         [_sw("-tile_um", "float", "Bucket size in um.", default=10.0)],
         "layout_density -tile_um 10"),
    ):
        add(nm, "layout", ph, syn, desc, sws, examples=[ex])

    # ---- H. Transactions, Atomic Edits & Auto-Closure (22) ----
    for nm, syn, desc, sws, ex in (
        ("tx_open", "tx_open", "Begin a reversible UndoJournal transaction.", [], "tx_open"),
        ("tx_commit", "tx_commit [token]", "Commit active transaction and fold into patch ledger.",
         [], "tx_commit"),
        ("tx_undo", "tx_undo [token]", "Roll back active transaction bit-identically in O(cone).",
         [], "tx_undo"),
        ("tx_peek", "tx_peek", "Inspect nested UndoJournal depth and touched record counts.",
         [], "tx_peek"),
        ("eco_cfg_set", "eco_cfg_set -key K -val V",
         "Set ECO guardrail option (mode, mim_policy, margins, max_moves).",
         [_sw("-key", "str", "Option name.", required=True),
          _sw("-val", "str", "Option value.", required=True)],
         "eco_cfg_set -key mode -val BASE_LAYER"),
        ("eco_cfg_show", "eco_cfg_show [-json]", "Display validated EcoOptions and config hash.",
         [_sw("-json", "flag", "Emit JSON.")], "eco_cfg_show -json"),
        ("op_resize", "op_resize -inst I -cell C",
         "Atomically swap instance drive strength (same pin signature).",
         [_sw("-inst", "obj", "Target instance.", required=True),
          _sw("-cell", "str", "New Liberty cell.", required=True)],
         "op_resize -inst u1 -cell INVX4"),
        ("op_reclass", "op_reclass -inst I -cell C",
         "Same-footprint VT or threshold-class swap with zero placement shift.",
         [_sw("-inst", "obj", "Target instance.", required=True),
          _sw("-cell", "str", "Replacement cell.", required=True)],
         "op_reclass -inst u1 -cell INVX1_LVT"),
        ("op_buf_add", "op_buf_add -drv P -sinks BAG -cell BUF [-xy {x y}]",
         "Insert repeater/delay buffer with provisional Steiner RC split.",
         [_sw("-drv", "obj", "Driver pin.", required=True),
          _sw("-sinks", "obj", "Sink pins moved behind buffer.", required=True),
          _sw("-cell", "str", "Buffer cell name.", required=True),
          _sw("-xy", "pair", "Target placement {x y} um.")],
         "op_buf_add -drv g0/Y -sinks [find_pin g1/A] -cell BUFX4"),
        ("op_buf_del", "op_buf_del -inst BUF",
         "Bypass and tombstone a redundant buffer, merging incident RC trees.",
         [_sw("-inst", "obj", "Buffer instance.", required=True)],
         "op_buf_del -inst oeco_buf_0001"),
        ("op_fan_split", "op_fan_split -net N -groups K -cell BUF",
         "Split high-fanout net across spatial sink clusters.",
         [_sw("-net", "obj", "Target net.", required=True),
          _sw("-groups", "int", "Cluster count.", default=2),
          _sw("-cell", "str", "Repeater cell.", required=True)],
         "op_fan_split -net n_hf -groups 2 -cell BUFX4"),
        ("op_cap_add", "op_cap_add -net N -cell CELL [-xy {x y}]",
         "Attach dummy/antenna load cell to net for tiny hold shortfalls.",
         [_sw("-net", "obj", "Target net.", required=True),
          _sw("-cell", "str", "Load cell name.", required=True),
          _sw("-xy", "pair", "Target placement {x y} um.")],
         "op_cap_add -net n_hold -cell ANTENNAX1"),
        ("op_mod_clone", "op_mod_clone -mod M -inst I",
         "Uniquify a multiply-instantiated module exclusively for one instance.",
         [_sw("-mod", "str", "Master module name.", required=True),
          _sw("-inst", "obj", "Instance to isolate.", required=True)],
         "op_mod_clone -mod sub_buf -inst u_b0"),
        ("show_eco_diag", "show_eco_diag [-json]",
         "Display coded Auto-ECO audit diagnostics and unfixable reasons.",
         [_sw("-json", "flag", "Emit JSON.")], "show_eco_diag -json"),
    ):
        add(nm, "eco", "P3", syn, desc, sws, examples=[ex])
    for nm, syn, desc, ex in (
        ("close_drc", "close_drc [-max_moves N]",
         "Phase 1 closure: fix max_cap -> max_tran -> max_fanout violations.",
         "close_drc -max_moves 4"),
        ("close_late", "close_late [-margin_ps PS]",
         "Phase 2A setup closure ladder (VT -> upsize -> side-load down -> split).",
         "close_late -margin_ps 0.0"),
        ("close_early", "close_early [-margin_ps PS]",
         "Phase 2B hold closure guarded by setup slack across all active views.",
         "close_early -margin_ps 0.0"),
        ("close_timing", "close_timing [-margin_ps PS]",
         "Run Phase 2A late closure followed by setup-guarded Phase 2B early closure.",
         "close_timing -margin_ps 0.0"),
        ("close_leak", "close_leak [-guard_ps PS]",
         "Phase 3 leakage recovery on positive-slack cones with zero regressions.",
         "close_leak -guard_ps 50"),
        ("close_energy", "close_energy [-guard_ps PS] [-dyn_weight W]",
         "Phase 3 combined leakage and dynamic input-cap recovery.",
         "close_energy -guard_ps 50 -dyn_weight 0.2"),
        ("close_all", "close_all [-skip_power]",
         "Execute full ordered closure: DRC -> late -> early -> energy.",
         "close_all"),
        ("show_closure", "show_closure [-json]",
         "Print before/after closure metrics, move counts, and remaining violations.",
         "show_closure -json"),
    ):
        add(nm, "eco", "P4", syn, desc, examples=[ex])

    # ---- I. Library, Area & Energy (8) ----
    add("lib_cell_info", "lib", "P1", "lib_cell_info [-pins] [-arcs] [-family] <cell_def>",
        "Display area, leakage, family ID, and optional pins for a Liberty cell.",
        [_sw("-pins", "flag", "List pin directions."), _sw("-arcs", "flag", "List arcs."),
         _sw("-family", "flag", "Show family signature.")],
        examples=["lib_cell_info -pins INVX1"], handler=_h_lib_cell_info, arg_complete="cell")
    add("lib_families", "lib", "P1", "lib_families [-min_size N] [-json]",
        "List PDK-agnostic Boolean cell families clustered across loaded libs.",
        [_sw("-min_size", "int", "Minimum cells per family.", default=1),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["lib_families -min_size 2"], handler=_h_lib_families)
    add("lib_lut_show", "lib", "P1",
        "lib_lut_show -cell C -pin P [-kind rise|fall|slew_r|slew_f]",
        "Inspect compiled NLDM lookup table dimensions and corner value.",
        [_sw("-cell", "obj", "Cell definition name.", required=True),
         _sw("-pin", "str", "Output pin name.", required=True),
         _sw("-kind", "choice", "Table type.", default="rise",
             choices=("rise", "fall", "slew_r", "slew_f"))],
        examples=["lib_lut_show -cell INVX1 -pin Y -kind rise"],
        handler=_h_lib_lut_show, arg_complete="cell")
    add("lib_usage", "lib", "P1", "lib_usage [-family SIG] [-json]",
        "Display top-20 instantiated Liberty cell counts.",
        [_sw("-family", "str", "Filter by family signature."), _sw("-json", "flag", "Emit JSON.")],
        examples=["lib_usage -json"], handler=_h_lib_usage)
    add("lib_extrap_log", "lib", "P2", "lib_extrap_log [-json]",
        "Report arcs whose slew or load exceeded NLDM table index bounds.",
        [_sw("-json", "flag", "Emit JSON.")], examples=["lib_extrap_log"])
    add("energy_area", "energy", "P1", "energy_area [-hier] [-json]",
        "Report total instantiated standard-cell area in um^2.",
        [_sw("-hier", "flag", "Hierarchical breakdown."), _sw("-json", "flag", "Emit JSON.")],
        examples=["energy_area -json"], handler=_h_energy_area)
    add("energy_leak", "energy", "P4", "energy_leak [-by_cell|-by_family|-hier] [-json]",
        "Report static leakage power breakdown in canonical nW.",
        [_sw("-by_cell", "flag", "Group by cell master.", mutex="grp"),
         _sw("-by_family", "flag", "Group by Boolean family.", mutex="grp"),
         _sw("-hier", "flag", "Group by hierarchy.", mutex="grp"),
         _sw("-json", "flag", "Emit JSON.")],
        examples=["energy_leak -by_family"])
    add("energy_activity", "energy", "P4", "energy_activity -pin P -rate R",
        "Annotate switching toggle rate for dynamic-power weighting.",
        [_sw("-pin", "obj", "Target pin.", required=True),
         _sw("-rate", "float", "Toggle rate.", required=True)],
        examples=["energy_activity -pin [find_pin u0/Y] -rate 0.2"])

    # ---- J. Patch Ledger & Incremental eco.spef Loop (10) ----
    add("rc_overlay_apply", "rollout", "P1", "rc_overlay_apply <eco.spef>",
        "Apply an incremental *D_NET SPEF overlay and return dirty net count.",
        examples=["rc_overlay_apply eco.spef"],
        handler=_h_rc_overlay_apply, arg_complete="file")
    for nm, ph, syn, desc, ex in (
        ("ledger_show", "P3", "ledger_show [-phase P] [-json]",
         "Display committed OpenECO ChangeList IR entries.", "ledger_show -json"),
        ("ledger_compact", "P3", "ledger_compact",
         "Coalesce redundant IR edits (A->B->C folds to A->C; drop canceled ops).",
         "ledger_compact"),
        ("ledger_save", "P3", "ledger_save <file.oeco.json>",
         "Serialize ChangeList IR with SHA-256 digests to JSON.",
         "ledger_save changes.oeco.json"),
        ("ledger_load", "P3", "ledger_load <file.oeco.json>",
         "Load and validate a ChangeList IR JSON file.",
         "ledger_load changes.oeco.json"),
        ("ledger_verify", "P3", "ledger_verify <file.oeco.json>",
         "Verify pre/post topology SHA-256 integrity of a ChangeList IR file.",
         "ledger_verify changes.oeco.json"),
        ("ledger_diff", "P3", "ledger_diff <a.json> <b.json>",
         "Compare two ChangeList IR artifacts.", "ledger_diff a.json b.json"),
        ("ledger_clear", "P3", "ledger_clear",
         "Clear uncommitted entries from the active ChangeList ledger.", "ledger_clear"),
        ("loop_run", "P5", "loop_run [-max_iters 4] [-pnr_cmd CMD]",
         "Run closed-loop STA -> ECO -> external P&R -> eco.spef convergence.",
         "loop_run -max_iters 4"),
        ("loop_status", "P5", "loop_status [-json]",
         "Display convergence iteration table and best-seen rollback status.",
         "loop_status -json"),
    ):
        add(nm, "rollout", ph, syn, desc, examples=[ex])

    # ---- K. Multi-View Parallel Orchestrator (10 — ZERO use of `dmsa`!) ----
    for nm, syn, desc, sws, ex in (
        ("view_add", "view_add -name N -lib LIB -rules SDC [-rc SPEF] [-mode M] [-weight W]",
         "Register one (PVT corner x operating mode) analysis view.",
         [_sw("-name", "str", "Unique view identifier.", required=True),
          _sw("-lib", "str", "Liberty file path.", required=True),
          _sw("-rules", "str", "SDC rules path.", required=True),
          _sw("-rc", "str", "Optional SPEF file path."),
          _sw("-mode", "str", "Operating mode label.", default="func"),
          _sw("-weight", "float", "TNS merge weight.", default=1.0)],
         "view_add -name ss_func -lib slow.lib -rules func.sdc"),
        ("view_del", "view_del <name>", "Unregister an analysis view.", [], "view_del ss_func"),
        ("view_list", "view_list [-json]", "List registered analysis views and weights.",
         [_sw("-json", "flag", "Emit JSON.")], "view_list -json"),
        ("view_active", "view_active <names...>",
         "Select active views participating in cost merge.",
         [], "view_active ss_func ff_func"),
        ("view_focus", "view_focus <names...>", "Pin focus view(s) for worst-violator queue.",
         [], "view_focus ss_func"),
        ("view_boot", "view_boot [-workers N]",
         "Spawn isolated resident worker processes over local IPC.",
         [_sw("-workers", "int", "Max concurrent workers.")], "view_boot -workers 4"),
        ("view_stop", "view_stop", "Gracefully shut down all running view worker processes.",
         [], "view_stop"),
        ("view_summary", "view_summary [-json]",
         "Display merged worst-case WNS/TNS/DRV cost vector across active views.",
         [_sw("-json", "flag", "Emit JSON.")], "view_summary -json"),
        ("view_save_bundle", "view_save_bundle <dir.oecos>",
         "Save shared physical.oedb and per-view snapshots into a .oecos bundle.",
         [], "view_save_bundle run.oecos"),
        ("view_load_bundle", "view_load_bundle <dir.oecos>",
         "Restore a multi-view .oecos bundle verifying netlist topology hash.",
         [], "view_load_bundle run.oecos"),
    ):
        add(nm, "multiview", "P5", syn, desc, sws, examples=[ex])

    # ---- L. Audits, Parity, Profiling & Debug (10) ----
    add("audit_db", "audit", "P0", "audit_db [-json]",
        "Run vectorized OpenECO-DB invariant checks across all 6 stores.",
        [_sw("-json", "flag", "Emit JSON.")], examples=["audit_db"], handler=_h_audit_db)
    add("audit_graph", "audit", "P2", "audit_graph [-loops] [-json]",
        "Verify timing graph vertex counts and SCC loop-cut status.",
        [_sw("-loops", "flag", "Include cut-loop details."), _sw("-json", "flag", "Emit JSON.")],
        examples=["audit_graph"], handler=_h_audit_graph)
    add("audit_rules", "audit", "P1", "audit_rules [-verbose] [-json]",
        "Summarize clock, I/O delay, and exception constraint counts.",
        [_sw("-verbose", "flag", "Include details."), _sw("-json", "flag", "Emit JSON.")],
        examples=["audit_rules"], handler=_h_audit_rules)
    add("audit_cone_parity", "audit", "P2", "audit_cone_parity [-tol_ps PS]",
        "Compare incremental dirty-cone STA against full update_timing within tolerance.",
        [_sw("-tol_ps", "float", "Max allowed diff in ps.", default=0.01)],
        examples=["audit_cone_parity -tol_ps 0.01"], handler=_h_audit_cone_parity)
    add("show_topo_hash", "audit", "P0", "show_topo_hash",
        "Print deterministic SHA-256 digest of netlist topology and names.",
        examples=["show_topo_hash"], handler=_h_show_topo_hash)
    add("diff_snaps", "audit", "P1", "diff_snaps <snap_a.oedb> <snap_b.oedb>",
        "Compare topology SHA-256 and counts between two .oedb checkpoints.",
        examples=["diff_snaps a.oedb b.oedb"], handler=_h_diff_snaps, arg_complete="file")
    add("bench_high_fan", "audit", "P2", "bench_high_fan [-min_fan N] [-top K]",
        "List highest-fanout live nets in descending load order.",
        [_sw("-min_fan", "int", "Minimum fanout count.", default=16),
         _sw("-top", "int", "Number of nets to print.", default=10)],
        examples=["bench_high_fan -min_fan 32 -top 10"], handler=_h_bench_high_fan)
    add("bench_deep_paths", "audit", "P2", "bench_deep_paths [-min_stages N] [-top K]",
        "Identify deepest sequential-to-endpoint timing paths.",
        [_sw("-min_stages", "int", "Minimum stage depth.", default=10),
         _sw("-top", "int", "Maximum paths to print.", default=5)],
        examples=["bench_deep_paths -min_stages 20"], handler=_h_bench_deep_paths)
    add("audit_oracle", "audit", "P3", "audit_oracle [-sta_bin PATH]",
        "Invoke external offline oracle parity harness as a separate subprocess.",
        [_sw("-sta_bin", "str", "Path to external sta binary.")],
        examples=["audit_oracle -sta_bin /home/yash/OpenSTA/build/sta"])
    add("save_diag_bundle", "audit", "P3", "save_diag_bundle <dir>",
        "Export JSON diagnostics, summary, and topology hash for triage.",
        examples=["save_diag_bundle triage_dir"])

    registry: dict[str, CommandSpec] = {}
    for sp in specs:
        if sp.name in registry:
            raise RuntimeError(f"Duplicate command registration: {sp.name}")
        registry[sp.name] = sp
    return registry


# ---------------------------------------------------------------------------
# PrimeTime-Style Readline Tab Completer
# ---------------------------------------------------------------------------


class OpenEcoCompleter:
    """Context-aware Tab completer for commands, switches, files, and DB names."""

    def __init__(self, session: ShellSession) -> None:
        self.session = session
        self._last_matches: list[str] = []

    def _complete_paths(self, prefix: str) -> list[str]:
        p = Path(prefix) if prefix else Path(".")
        if prefix.endswith(os.sep):
            directory, base = p, ""
        else:
            directory, base = (p.parent if str(p.parent) else Path(".")), p.name
        if not directory.is_dir():
            return []
        out: list[str] = []
        for entry in sorted(directory.iterdir(), key=lambda x: x.name):
            if entry.name.startswith(base):
                display = (
                    f"{prefix[:-len(base)]}{entry.name}" if base else f"{prefix}{entry.name}"
                )
                if entry.is_dir():
                    display += os.sep
                out.append(display)
        return out

    def _complete_db_names(self, kind: str, prefix: str) -> list[str]:
        cap = int(self.session.app_cfg.get("max_complete_items", 200))
        db = self.session.db
        st = db.strings
        out: list[str] = []

        if kind == "inst":
            src_arr = db.netlist.inst_name_str.data
            alive = db.netlist.inst_alive.data
        elif kind == "net":
            src_arr = db.netlist.net_name_str.data
            alive = db.netlist.net_alive.data
        elif kind in ("pin", "port"):
            src_arr = db.netlist.pin_name_str.data
            alive = db.netlist.pin_alive.data
        elif kind == "cell":
            src_arr = db.lib.cell_name_str.data
            alive = db.lib.cell_alive.data
        elif kind == "clk":
            src_arr = db.constraints.clk_name_str.data
            alive = db.constraints.clk_alive.data
        else:
            return []

        for idx in range(int(src_arr.size)):
            if int(alive[idx]) == 0:
                continue
            if kind == "port" and not (int(db.netlist.pin_flags[idx]) & int(PinFlags.PORT)):
                continue
            name = st.lookup(int(src_arr[idx]))
            if name.startswith(prefix):
                out.append(name)
                if len(out) >= cap:
                    break
        return out

    def candidates(self, line_buffer: str, text: str) -> list[str]:
        """Compute matching completions for the current cursor context."""
        # Restrict context to the active segment after the last `;` or `[`.
        seg = line_buffer
        for sep in (";", "["):
            if sep in seg:
                seg = seg.rsplit(sep, 1)[1]
        stripped = seg.lstrip()
        tokens = stripped.split()

        # First token (command position)
        if not tokens or (len(tokens) == 1 and not seg.endswith(" ")):
            pool = sorted(set(self.session.registry) | set(self.session.aliases))
            return [c for c in pool if c.startswith(text)]

        cmd_name = tokens[0]
        cmd_name = self.session.aliases.get(cmd_name, cmd_name).split()[0]
        spec = self.session.registry.get(cmd_name)
        if spec is None:
            return []

        # Switch completion when typing `-...`
        if text.startswith("-"):
            opts = [sw.name for sw in spec.switches] + ["-help"]
            return sorted(o for o in opts if o.startswith(text))

        # Argument completion by command hint
        if spec.arg_complete == "cmd":
            return sorted(c for c in self.session.registry if c.startswith(text))
        if spec.arg_complete == "file":
            return self._complete_paths(text)
        if spec.arg_complete in ("inst", "net", "pin", "port", "cell", "clk"):
            return self._complete_db_names(spec.arg_complete, text)
        return []

    @staticmethod
    def common_prefix(matches: Sequence[str]) -> str:
        """Return longest common prefix shared by matches (for nearest Tab fill)."""
        if not matches:
            return ""
        return os.path.commonprefix(list(matches))

    def complete(self, text: str, state: int) -> str | None:
        if state == 0:
            buf = readline.get_line_buffer()
            self._last_matches = self.candidates(buf, text)
        if state < len(self._last_matches):
            return self._last_matches[state]
        return None


def _needs_continuation(buf: str) -> bool:
    """Return True when braces or quotes are unclosed across interactive lines."""
    braces = 0
    in_quote = False
    i = 0
    while i < len(buf):
        ch = buf[i]
        if ch == "\\" and i + 1 < len(buf):
            i += 2
            continue
        if ch == '"':
            in_quote = not in_quote
        elif not in_quote:
            if ch == "{":
                braces += 1
            elif ch == "}":
                braces = max(0, braces - 1)
        i += 1
    return in_quote or braces > 0 or buf.rstrip().endswith("\\")


def run_repl(session: ShellSession | None = None) -> int:
    """Launch the interactive `open_timing_eco_shell>` REPL with Tab completion."""
    sess = session if session is not None else ShellSession(registry=build_registry())
    if not sess.registry:
        sess.registry = build_registry()

    completer = OpenEcoCompleter(sess)
    readline.set_completer(completer.complete)
    readline.set_completer_delims(" \t\n;[](){}")
    readline.parse_and_bind("tab: complete")
    if HISTORY_FILE.is_file():
        readline.read_history_file(str(HISTORY_FILE))

    print(
        f"OpenECO {__version__} ({__architecture_id__} {__architecture_version__})\n"
        f"{len(sess.registry)} commands ready. Type 'shell_help', 'doc_page <cmd>', "
        "or press Tab to complete."
    )

    buffer = ""
    while not sess.exit_requested:
        prompt = CONT_PROMPT if buffer else str(sess.app_cfg.get("prompt", PROMPT))
        try:
            line = input(prompt)
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("^C")
            buffer = ""
            continue

        buffer = f"{buffer}\n{line}" if buffer else line
        if _needs_continuation(buffer):
            continue

        stmt = buffer.strip()
        buffer = ""
        if not stmt:
            continue
        sess.history.append(stmt)
        try:
            res = sess.eval_script(stmt)
            if res is not None and res != "":
                print(res)
        except ShellError as exc:
            print(str(exc), file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 — fail-loud interactive shell boundary
            print(f"[E_SHELL_RUNTIME] {type(exc).__name__}: {exc}", file=sys.stderr)

    readline.set_history_length(1000)
    readline.write_history_file(str(HISTORY_FILE))
    return sess.exit_code


# ---------------------------------------------------------------------------
# Unified CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="openeco",
        description=(
            f"OpenECO {__version__} ({__architecture_id__} {__architecture_version__}) — "
            "standalone clean-room signoff STA and Auto-ECO engine."
        ),
    )
    parser.add_argument("--version", action="version", version=f"openeco {__version__}")
    parser.add_argument("-f", "--script", default=None, help="Execute command script and exit.")
    parser.add_argument("-c", "--command", default=None, help="Execute inline command string.")
    subparsers = parser.add_subparsers(dest="command_sub")
    subparsers.add_parser("shell", help="Launch interactive open_timing_eco_shell> REPL.")
    for cmd, help_text in (
        ("ingest", "Parse and bind inputs into .oedb / .oecos (Phase 1+)"),
        ("check", "Run db and timing checks (Phase 2+)"),
        ("report", "Report WNS/TNS/top-N/DRV/PBA summaries (Phase 2+)"),
        ("eco", "Run ordered DRC -> late -> early -> energy closure (Phase 4+)"),
        ("emit", "Emit OpenSTA/generic/OpenROAD/Verilog patches from ChangeList (Phase 3+)"),
        ("loop", "Run incremental STA -> ECO -> P&R -> eco.spef loop (Phase 5+)"),
    ):
        subparsers.add_parser(cmd, help=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `openeco` CLI and `open_timing_eco_shell>` REPL."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.script is not None or args.command is not None:
        sess = ShellSession(registry=build_registry())
        if args.script is not None:
            res = sess.eval_script(Path(args.script).read_text(encoding="utf-8"))
        else:
            res = sess.eval_script(str(args.command))
        if res is not None and res != "":
            print(res)
        return sess.exit_code
    if args.command_sub == "shell":
        return run_repl()
    if args.command_sub is None:
        parser.print_help()
        return 0
    raise NotImplementedError(
        f"Command 'openeco {args.command_sub}' is not yet implemented in Phase 0 "
        f"(v{__version__}); use 'openeco shell' for interactive commands."
    )


__all__ = [
    "PROMPT",
    "CommandSpec",
    "ObjBag",
    "OpenEcoCompleter",
    "ParsedArgs",
    "ShellError",
    "ShellSession",
    "SwitchSpec",
    "build_parser",
    "build_registry",
    "main",
    "parse_command_args",
    "run_repl",
]
