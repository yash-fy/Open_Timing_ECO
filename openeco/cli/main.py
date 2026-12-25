"""OpenECO interactive shell (`open_timing_eco_shell>`) & unified CLI entrypoint.

Layer: L5 (cli)
Phase: P3 (expanded early for real-chip inspection on P0-P2 engines)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/cli/main.py

Original OpenECO `verb_noun` command nomenclature (218 distinct commands):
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
import hashlib
import importlib.util
import json
import math
import os
import queue
import re
import readline
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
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
    use_cases: tuple[str, ...] = ()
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


_CATEGORY_USE_CASES: dict[str, tuple[str, ...]] = {
    "shell": (
        "Interactive exploration, command discovery, scripting, and desktop GUI control.",
        "Use Tab completion for commands/switches/DB objects and 'help *<kw>*' to search.",
    ),
    "io": (
        "Load clean-room Liberty, Verilog, SDC, SPEF, LEF/DEF inputs or reload .oedb snapshots.",
        "Pair 'load_lib' -> 'load_netlist -top <mod>' -> 'bind_design' -> 'load_rules'.",
    ),
    "query": (
        "Inspect netlist hierarchy, instances, nets, pins, ports, clocks, and library cells.",
        "Feed returned object bags into filtering, cone tracing, and property inspection.",
    ),
    "timing": (
        "Run signoff static timing analysis, inspect critical setup/hold paths, and debug delays.",
        "Follow 'eval_timing' with 'report_timing -max_paths 5' or 'show_summary'.",
    ),
    "drc": (
        "Audit max_cap, max_tran, max_fanout, MPW, and clock-gating electrical violations.",
        "Run 'eval_drc' before and after ECO edits to confirm closure.",
    ),
    "constraints": (
        "Inspect or apply clocks, exceptions, case values, derates, and I/O timing rules.",
    ),
    "layout": (
        "Inspect physical placement, rows, macros, blockages, and pre-placed spare cells.",
    ),
    "views": (
        "Coordinate multi-corner/multi-mode analysis views during signoff and ECO closure.",
    ),
    "audit": (
        "Verify DB invariants, topology SHA-256 digests, and timing graph loop integrity.",
    ),
}


def _format_man_page(spec: CommandSpec) -> str:
    """Render a full UNIX/EDA-style manual page straight from CommandSpec."""
    sep = "=" * 78
    lines: list[str] = [sep]
    status = "LIVE" if spec.implemented else f"DEFERRED ({spec.phase})"
    lines.append(f"{spec.name.upper()}({spec.category})             Open_Timing_ECO Manual"
                 f"             {status}")
    lines.append(sep)
    lines.append("")
    lines.append(f"NAME\n    {spec.name} — {spec.description.splitlines()[0]}")
    lines.append("")
    lines.append(f"SECTION / STATUS\n    category={spec.category}  |  phase={spec.phase}  |"
                 f"  status={status}")
    lines.append("")
    lines.append(f"SYNOPSIS\n    {spec.synopsis}")
    lines.append("")
    lines.append("DESCRIPTION")
    for line in spec.description.splitlines():
        lines.append(f"    {line}")
    lines.append("")
    lines.append("OPTIONS / SWITCHES")
    if spec.switches:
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
            tag_str = f"  [{', '.join(tags)}]" if tags else ""
            lines.append(f"    {sig}{tag_str}")
            lines.append(f"        {sw.help}")
    lines.append("    -help")
    lines.append("        Print this full manual page without executing the command.")
    if spec.positionals:
        lines.append("")
        lines.append("POSITIONAL ARGUMENTS")
        for pos in spec.positionals:
            lines.append(f"    {pos}")
    use_cases = spec.use_cases or _CATEGORY_USE_CASES.get(
        spec.category,
        ("Part of the Open_Timing_ECO signoff STA and Auto-ECO command workflow.",),
    )
    lines.append("")
    lines.append("USE CASES")
    for uc in use_cases:
        lines.append(f"    - {uc}")
    if spec.examples:
        lines.append("")
        lines.append("EXAMPLES")
        for idx, ex in enumerate(spec.examples, start=1):
            lines.append(f"    ({idx}) {PROMPT}{ex}")
    lines.append("")
    lines.append("ERRORS / DIAGNOSTICS")
    if spec.implemented:
        lines.append("    E_CMD_ARG    Invalid switch, missing value, or wrong value type.")
        lines.append("    E_CMD_MUTEX  Conflicting mutually exclusive switches supplied.")
        lines.append(
            "    Unambiguous switch prefixes are accepted (e.g. '-max_p' -> '-max_paths')."
        )
    else:
        lines.append(
            f"    E_CMD_DEFERRED  Scheduled for {spec.phase}; not yet implemented in this build."
        )
    if spec.see_also:
        lines.append("")
        lines.append(f"SEE ALSO\n    {', '.join(spec.see_also)}")
    lines.append(sep)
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
class _GuiHandle:
    """Isolated child-process handle keeping libtk/X11 completely out of ote_shell."""

    proc: subprocess.Popen[str]
    sock_dir: tempfile.TemporaryDirectory[str]
    sock_path: str
    server_sock: socket.socket
    server_thread: threading.Thread
    notify_queue: queue.Queue[dict[str, Any]]
    stop_event: threading.Event = field(default_factory=threading.Event)

    def is_alive(self) -> bool:
        return (not self.stop_event.is_set()) and (self.proc.poll() is None)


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
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _gui_handle: _GuiHandle | None = field(default=None, repr=False)
    _layout_overlay: dict[str, Any] = field(default_factory=dict, repr=False)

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
                # Built-in directory/shell helpers + transparent Linux command passthrough
                # so ls, pwd, cd, grep, cat, etc. work identically in terminal and GUI Console.
                if cmd_name == "pwd":
                    last = str(Path.cwd())
                    self.current_dir = Path.cwd()
                    continue
                if cmd_name == "cd":
                    target = (
                        str(self._subst_word(raw_words[1][0]))
                        if len(raw_words) > 1
                        else str(Path.home())
                    )
                    new_dir = Path(target).expanduser()
                    if not new_dir.is_absolute():
                        new_dir = (self.current_dir / new_dir).resolve()
                    if not new_dir.is_dir():
                        raise ShellError("E_OS_CD", f"cd: no such directory: {target}")
                    os.chdir(new_dir)
                    self.current_dir = new_dir
                    last = str(new_dir)
                    continue
                if cmd_name == "clear":
                    last = "__OTE_CLEAR__"
                    continue
                if cmd_name.startswith("!") or shutil.which(cmd_name) is not None:
                    shell_ops = {"|", "||", "&&", ">", ">>", "<", "2>", "2>&1"}
                    parts_q: list[str] = []
                    for idx_w, (tok, _sub) in enumerate(raw_words):
                        w = tok[1:] if (idx_w == 0 and tok.startswith("!")) else tok
                        if not w:
                            continue
                        if (
                            w in shell_ops
                            or any(ch in w for ch in ("*", "?", "$"))
                            or w.startswith("~")
                        ):
                            parts_q.append(w)
                        else:
                            parts_q.append(shlex.quote(w))
                    raw_os_cmd = " ".join(parts_q)
                    if raw_os_cmd:
                        proc = subprocess.run(
                            raw_os_cmd,
                            shell=True,
                            cwd=str(self.current_dir),
                            text=True,
                            capture_output=True,
                            timeout=30,
                            check=False,
                        )
                        combined = (proc.stdout or "") + (proc.stderr or "")
                        last = combined.rstrip("\n")
                        continue
                raise ShellError(
                    "E_CMD_UNKNOWN",
                    f"Unknown command '{cmd_name}'. Try 'help *<kw>*' or 'man <cmd>'.",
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
        raise ShellError("E_CMD_ARG", "Usage: man <command>  (or doc_page <command>)")
    name = str(a.positionals[0]).strip()
    spec = s.registry.get(name)
    if spec is None:
        near = [
            n for n in sorted(s.registry) if name.lower() in n.lower()
        ][:8]
        hint = f" Did you mean: {', '.join(near)}?" if near else ""
        raise ShellError("E_CMD_UNKNOWN", f"No manual page for '{name}'.{hint}")
    if a.flag("-json"):
        return json.dumps(
            {
                "name": spec.name,
                "category": spec.category,
                "phase": spec.phase,
                "live": spec.implemented,
                "synopsis": spec.synopsis,
                "description": spec.description,
                "switches": [
                    {
                        "name": sw.name,
                        "kind": sw.kind,
                        "default": sw.default,
                        "choices": list(sw.choices),
                        "help": sw.help,
                    }
                    for sw in spec.switches
                ],
                "use_cases": list(
                    spec.use_cases or _CATEGORY_USE_CASES.get(spec.category, ())
                ),
                "examples": list(spec.examples),
                "see_also": list(spec.see_also),
            },
            indent=2,
        )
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


def _help_keyword_stems(raw_pat: str) -> list[str]:
    kw = raw_pat.strip().strip("*?").lower()
    if not kw:
        return []
    stems = [kw]
    # Handle common plural searches like `help *nets*`, `help *paths*`, `help *clocks*`.
    if kw.endswith("ies") and len(kw) > 4:
        stems.append(kw[:-3] + "y")
    elif kw.endswith("es") and len(kw) > 4 and kw[:-2].endswith(("s", "x", "z", "ch", "sh")):
        stems.append(kw[:-2])
    elif kw.endswith("s") and len(kw) >= 4 and not kw.endswith("ss"):
        stems.append(kw[:-1])
    return stems


def _h_shell_help(s: ShellSession, a: ParsedArgs) -> str:
    all_specs = sorted(s.registry.values(), key=lambda x: x.name)
    phase_f = a.get("-phase")
    sec_f = a.get("-section")
    only_live = a.flag("-live")
    pool = [
        sp
        for sp in all_specs
        if (not only_live or sp.implemented)
        and (not phase_f or sp.phase == phase_f)
        and (not sec_f or str(sec_f).lower() in sp.category.lower())
    ]

    if not a.positionals and not a.flag("-all"):
        by_cat: dict[str, list[str]] = {}
        for sp in pool:
            by_cat.setdefault(sp.category, []).append(sp.name)
        lines = [
            f"Open_Timing_ECO {__version__} ({len(s.registry)} commands). "
            "Try: help *nets* | help *path* | man report_timing | run_gui | stop_gui"
        ]
        for cat in sorted(by_cat):
            lines.append(f"\n[{cat}] ({len(by_cat[cat])})")
            lines.append("  " + ", ".join(by_cat[cat]))
        return "\n".join(lines)

    raw_pat = str(a.positionals[0]).strip() if a.positionals else "*"
    pat_lc = raw_pat.lower()

    # Exact command lookup prints compact synopsis + switches card.
    if "*" not in raw_pat and "?" not in raw_pat and pat_lc in s.registry:
        sp = s.registry[pat_lc]
        sw_list = ", ".join(sw.name for sw in sp.switches) or "(none)"
        return (
            f"{sp.name} [{sp.phase} {'LIVE' if sp.implemented else 'DEFERRED'}]\n"
            f"  Synopsis : {sp.synopsis}\n"
            f"  Summary  : {sp.description.splitlines()[0]}\n"
            f"  Switches : {sw_list}\n"
            f"  Full doc : man {sp.name}"
        )

    stems = _help_keyword_stems(raw_pat)
    has_glob = "*" in raw_pat or "?" in raw_pat
    search_desc = a.flag("-desc")

    exact_hits = [
        sp
        for sp in pool
        if (fnmatch.fnmatchcase(sp.name.lower(), pat_lc) if has_glob else pat_lc in sp.name.lower())
    ]
    used_stem_note = ""
    if not exact_hits and has_glob and len(stems) > 1:
        stem_pat = f"*{stems[1]}*"
        stem_hits = [sp for sp in pool if fnmatch.fnmatchcase(sp.name.lower(), stem_pat)]
        if stem_hits:
            exact_hits = stem_hits
            used_stem_note = f" (no exact match for '{raw_pat}'; name matches for '{stem_pat}')"

    def _fmt(sp: CommandSpec) -> str:
        st_lbl = "LIVE" if sp.implemented else "DEF "
        return f"  {sp.name:24s} [{sp.phase} {st_lbl}] {sp.description.splitlines()[0]}"

    out: list[str] = []
    if exact_hits:
        out.append(f"Matching commands for '{raw_pat}' ({len(exact_hits)}){used_stem_note}:")
        out.extend(_fmt(sp) for sp in exact_hits)

    if search_desc and stems:
        seen_names = {sp.name for sp in exact_hits}
        desc_hits = [
            sp
            for sp in pool
            if sp.name not in seen_names
            and any(
                st in " ".join((sp.category, sp.synopsis, sp.description)).lower()
                for st in stems
            )
        ]
        if desc_hits:
            if out:
                out.append("")
            out.append(f"Description matches for '{raw_pat}' ({len(desc_hits)}):")
            out.extend(_fmt(sp) for sp in desc_hits)

    if not out:
        return (
            f"No command names matching '{raw_pat}'. "
            "Try 'help -desc <keyword>' or 'doc_find <keyword>'."
        )
    out.append(
        "\nTip: run 'man <command>' for full description, switches, use cases, and examples."
    )
    return "\n".join(out)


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


_GDS_LAYER_PALETTE: tuple[str, ...] = (
    "#00FF66", "#22C55E", "#4ADE80", "#86EFAC", "#10B981", "#14B8A6",
    "#2DD4BF", "#5EEAD4", "#FFFFFF", "#D1FAE5", "#34D399", "#059669",
    "#A7F3D0", "#6EE7B7", "#16A34A", "#15803D",
)


def _layer_color_for(name: str, idx: int = 0) -> str:
    low = name.lower()
    if "metal1" in low or low in ("m1", "l68/d20"):
        return "#22C55E"
    if "metal2" in low or low in ("m2", "l69/d20"):
        return "#2DD4BF"
    if "metal3" in low or low in ("m3", "l70/d20"):
        return "#86EFAC"
    if "metal4" in low or low in ("m4", "l71/d20"):
        return "#4ADE80"
    if "via" in low:
        return "#FFFFFF"
    return _GDS_LAYER_PALETTE[idx % len(_GDS_LAYER_PALETTE)]


def _parse_lef_preview(path: str | Path) -> dict[str, Any]:
    """Parse all LEF macros (SIZE, SYM, PIN/OBS shapes, layers) for Layout preview."""
    p = Path(path)
    macros: list[dict[str, Any]] = []
    layers: set[str] = set()
    cur_name: str | None = None
    cur_w = 0.0
    cur_h = 0.0
    cur_pins = 0
    cur_obs = 0
    cur_layer = ""
    in_obs = False
    in_pin = False
    in_propdefs = False
    pin_shapes: list[tuple[str, float, float, float, float]] = []
    obs_shapes: list[tuple[float, float, float, float]] = []

    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.replace(";", " ; ").split()
        head = toks[0].upper()
        if in_propdefs:
            if head == "END" and len(toks) >= 2 and toks[1].upper() == "PROPERTYDEFINITIONS":
                in_propdefs = False
            continue
        if cur_name is None:
            if head == "PROPERTYDEFINITIONS":
                in_propdefs = True
            elif head == "MACRO" and len(toks) >= 2:
                cur_name = toks[1]
                cur_w = 0.0
                cur_h = 0.0
                cur_pins = 0
                cur_obs = 0
                cur_layer = ""
                in_obs = False
                in_pin = False
                pin_shapes = []
                obs_shapes = []
            continue

        if head == "SIZE" and len(toks) >= 4 and toks[2].upper() == "BY":
            try:
                cur_w = float(toks[1])
                cur_h = float(toks[3])
            except ValueError:
                cur_w = cur_h = 0.0
        elif head == "PIN" and len(toks) >= 2:
            cur_pins += 1
            in_pin = True
            in_obs = False
        elif head == "OBS":
            in_obs = True
            in_pin = False
        elif head == "LAYER" and len(toks) >= 2:
            cur_layer = toks[1]
            layers.add(cur_layer)
        elif head == "RECT" and len(toks) >= 5:
            try:
                x0, y0, x1, y1 = (
                    float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])
                )
                if in_obs:
                    cur_obs += 1
                    if len(obs_shapes) < 12:
                        obs_shapes.append((x0, y0, x1, y1))
                elif in_pin and len(pin_shapes) < 16:
                    pin_shapes.append((cur_layer or "Metal1", x0, y0, x1, y1))
            except ValueError:
                continue
        elif head == "POLYGON" and len(toks) >= 7:
            try:
                nums = [float(v) for v in toks[1:] if v != ";"]
                if len(nums) >= 6:
                    xs = nums[0::2]
                    ys = nums[1::2]
                    box = (min(xs), min(ys), max(xs), max(ys))
                    if in_obs:
                        cur_obs += 1
                        if len(obs_shapes) < 12:
                            obs_shapes.append(box)
                    elif in_pin and len(pin_shapes) < 16:
                        pin_shapes.append((cur_layer or "Metal1", *box))
            except ValueError:
                continue
        elif head == "END":
            if len(toks) >= 2 and toks[1] == cur_name:
                if cur_w > 0.0 and cur_h > 0.0:
                    macros.append(
                        {
                            "name": cur_name,
                            "w": cur_w,
                            "h": cur_h,
                            "pins": cur_pins,
                            "obs": cur_obs,
                            "pin_shapes": pin_shapes,
                            "obs_shapes": obs_shapes,
                        }
                    )
                cur_name = None
                in_obs = False
                in_pin = False
            elif in_obs and len(toks) == 1:
                in_obs = False
    return {"path": str(p), "macros": macros, "layers": sorted(layers)}


def _parse_def_preview(
    path: str | Path, macro_sizes: dict[str, tuple[float, float]] | None = None
) -> dict[str, Any]:
    """Parse standalone DEF geometry (DIEAREA, ROWS, TRACKS, COMPONENTS, PINS, NET count)."""
    p = Path(path)
    msizes = macro_sizes or {}
    dbu = 1000.0
    die_box: tuple[float, float, float, float] | None = None
    rows: list[tuple[float, float, float, float]] = []
    tracks: list[dict[str, Any]] = []
    comps: list[dict[str, Any]] = []
    pins: list[dict[str, Any]] = []
    layers: set[str] = set()
    net_count = 0

    text = p.read_text(encoding="utf-8", errors="replace")
    # Reassemble DEF semicolon-terminated statements cleanly
    section = ""
    buf: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("END ") and ";" not in line:
            section = ""
            buf.clear()
            continue
        buf.append(line)
        if not line.endswith(";"):
            continue
        stmt = " ".join(buf)
        buf.clear()
        stmt = stmt.replace("(", " ( ").replace(")", " ) ").replace(";", " ")
        toks = stmt.split()
        if not toks:
            continue
        head = toks[0].upper()
        if not section:
            if head == "UNITS" and len(toks) >= 4 and toks[2].upper() == "MICRONS":
                try:
                    dbu = float(toks[3])
                except ValueError:
                    dbu = 1000.0
            elif head == "DIEAREA":
                nums = [t for t in toks if t not in ("DIEAREA", "(", ")")]
                if len(nums) >= 4:
                    try:
                        xs = [float(nums[i]) / dbu for i in range(0, len(nums) - 1, 2)]
                        ys = [float(nums[i + 1]) / dbu for i in range(0, len(nums) - 1, 2)]
                        die_box = (min(xs), min(ys), max(xs), max(ys))
                    except ValueError:
                        die_box = None
            elif head == "ROW" and len(toks) >= 13:
                try:
                    rx0 = float(toks[3]) / dbu
                    ry0 = float(toks[4]) / dbu
                    nx = int(toks[7])
                    sx = float(toks[11]) / dbu
                    rw = max(sx * nx, 0.1)
                    rh = 1.71
                    rows.append((rx0, ry0, rx0 + rw, ry0 + rh))
                except (ValueError, IndexError):
                    continue
            elif head == "TRACKS" and len(toks) >= 8:
                try:
                    ori = toks[1].upper()
                    start = float(toks[2]) / dbu
                    count = int(toks[4])
                    step = float(toks[6]) / dbu
                    lname = toks[8] if len(toks) >= 9 else "metal"
                    layers.add(lname)
                    tracks.append(
                        {"orient": ori, "start": start, "count": count,
                         "step": step, "layer": lname}
                    )
                except (ValueError, IndexError):
                    continue
            elif head == "COMPONENTS":
                section = "COMPONENTS"
            elif head == "PINS":
                section = "PINS"
            elif head == "NETS":
                section = "NETS"
            continue

        if section == "COMPONENTS" and toks[0] == "-" and len(toks) >= 3:
            cname, master = toks[1], toks[2]
            status = "UNPLACED"
            cx, cy = math.nan, math.nan
            for kw in ("PLACED", "FIXED", "COVER", "UNPLACED"):
                if kw in toks:
                    idx = toks.index(kw)
                    status = kw
                    if idx + 4 < len(toks) and toks[idx + 1] == "(" and toks[idx + 4] == ")":
                        try:
                            cx = float(toks[idx + 2]) / dbu
                            cy = float(toks[idx + 3]) / dbu
                        except ValueError:
                            cx, cy = math.nan, math.nan
                    break
            if math.isfinite(cx) and math.isfinite(cy):
                mw, mh = msizes.get(master, (3.2, 1.71))
                m_up = master.upper()
                is_seq = m_up.startswith(("DFF", "SDFF", "LAT", "TLAT"))
                is_fill = m_up.startswith(("FILL", "DCAP", "DECAP", "TAP"))
                comps.append(
                    {
                        "name": cname, "master": master, "status": status,
                        "x0": cx, "y0": cy, "x1": cx + mw, "y1": cy + mh,
                        "is_seq": is_seq, "is_fill": is_fill,
                    }
                )
        elif section == "PINS" and toks[0] == "-" and len(toks) >= 2:
            pname = toks[1]
            pdir = "INPUT"
            lname = "metal1"
            px, py = math.nan, math.nan
            if "DIRECTION" in toks:
                di = toks.index("DIRECTION")
                if di + 1 < len(toks):
                    pdir = toks[di + 1].upper()
            if "LAYER" in toks:
                li = toks.index("LAYER")
                if li + 1 < len(toks):
                    lname = toks[li + 1]
                    layers.add(lname)
            for kw in ("FIXED", "PLACED", "COVER"):
                if kw in toks:
                    pi = toks.index(kw)
                    if pi + 4 < len(toks) and toks[pi + 1] == "(" and toks[pi + 4] == ")":
                        try:
                            px = float(toks[pi + 2]) / dbu
                            py = float(toks[pi + 3]) / dbu
                        except ValueError:
                            px, py = math.nan, math.nan
                    break
            if math.isfinite(px) and math.isfinite(py):
                pins.append(
                    {"name": pname, "dir": pdir, "layer": lname, "x": px, "y": py}
                )
        elif section == "NETS" and toks[0] == "-":
            net_count += 1

    # Infer actual row height from row spacing if multiple rows exist.
    if len(rows) >= 2:
        ys_sorted = sorted({round(r[1], 4) for r in rows})
        if len(ys_sorted) >= 2:
            rh_est = min(ys_sorted[i + 1] - ys_sorted[i] for i in range(len(ys_sorted) - 1))
            if 0.1 < rh_est < 100.0:
                rows = [(r[0], r[1], r[2], r[1] + rh_est) for r in rows]

    return {
        "path": str(p),
        "dbu": dbu,
        "die_box": die_box,
        "rows": rows,
        "tracks": tracks,
        "comps": comps,
        "pins": pins,
        "net_count": net_count,
        "layers": sorted(layers),
    }


def _decode_gds_real8(b: bytes) -> float:
    """Decode GDSII 8-byte IBM excess-64 floating-point number."""
    if len(b) != 8 or b == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (b[0] & 0x80) else 1.0
    exp = (b[0] & 0x7F) - 64
    mant = int.from_bytes(b[1:8], "big") / float(1 << 56)
    return sign * mant * (16.0 ** exp)


def _parse_gds_file(path: str | Path, max_shapes: int = 20000) -> dict[str, Any]:
    """Clean-room stdlib hierarchical GDSII stream reader (UNITS, BOUNDARY, PATH, SREF, AREF)."""
    p = Path(path)
    if not p.is_file():
        raise ShellError("E_GDS_IO", f"GDS file not found: {p}")
    data = p.read_bytes()
    pos = 0
    dbu_um = 1e-3  # default 1 nm = 0.001 um
    structs: dict[str, dict[str, Any]] = {}
    referenced: set[str] = set()
    cur_s: dict[str, Any] | None = None
    cur_kind = ""
    cur_layer = 0
    cur_dt = 0
    cur_sname = ""
    cur_strans = 0
    cur_angle = 0.0
    cur_xy: list[tuple[float, float]] = []

    while pos + 4 <= len(data):
        rlen, rtype, _dtype = struct.unpack_from(">HBB", data, pos)
        if rlen < 4 or pos + rlen > len(data):
            break
        payload = data[pos + 4 : pos + rlen]
        pos += rlen
        if rtype == 0x03 and len(payload) == 16:  # UNITS (user_units/dbu, meters/dbu)
            m_per_dbu = _decode_gds_real8(payload[8:16])
            if m_per_dbu > 0.0:
                dbu_um = m_per_dbu * 1e6
        elif rtype == 0x06:  # STRNAME
            sname = payload.rstrip(b"\x00").decode("ascii", errors="replace")
            cur_s = {
                "name": sname, "shapes": [], "srefs": [],
                "bbox": [math.inf, math.inf, -math.inf, -math.inf],
            }
            structs[sname] = cur_s
        elif rtype == 0x07:  # ENDSTR
            cur_s = None
        elif rtype == 0x08:  # BOUNDARY
            cur_kind, cur_xy, cur_layer, cur_dt = "boundary", [], 0, 0
        elif rtype == 0x09:  # PATH
            cur_kind, cur_xy, cur_layer, cur_dt = "path", [], 0, 0
        elif rtype == 0x0A:  # SREF
            cur_kind, cur_xy, cur_sname, cur_strans, cur_angle = "sref", [], "", 0, 0.0
        elif rtype == 0x0B:  # AREF
            cur_kind, cur_xy, cur_sname, cur_strans, cur_angle = "aref", [], "", 0, 0.0
        elif rtype == 0x0C:  # TEXT
            cur_kind, cur_xy = "text", []
        elif rtype == 0x0D and len(payload) >= 2:  # LAYER
            cur_layer = struct.unpack(">H", payload[:2])[0]
        elif rtype == 0x0E and len(payload) >= 2:  # DATATYPE
            cur_dt = struct.unpack(">H", payload[:2])[0]
        elif rtype == 0x12:  # SNAME
            cur_sname = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rtype == 0x1A and len(payload) >= 2:  # STRANS
            cur_strans = struct.unpack(">H", payload[:2])[0]
        elif rtype == 0x1C and len(payload) == 8:  # ANGLE
            cur_angle = _decode_gds_real8(payload)
        elif rtype == 0x10 and len(payload) >= 8:  # XY
            for i in range(len(payload) // 8):
                xi, yi = struct.unpack_from(">ii", payload, i * 8)
                cur_xy.append((xi * dbu_um, yi * dbu_um))
        elif rtype == 0x11 and cur_s is not None:  # ENDEL
            bb = cur_s["bbox"]
            if cur_kind in ("boundary", "path") and cur_xy:
                lkey = f"L{cur_layer}/D{cur_dt}"
                xs = [pt[0] for pt in cur_xy]
                ys = [pt[1] for pt in cur_xy]
                bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
                bb[0], bb[1] = min(bb[0], bx0), min(bb[1], by0)
                bb[2], bb[3] = max(bb[2], bx1), max(bb[3], by1)
                is_rect = (
                    cur_kind == "boundary"
                    and len(cur_xy) in (4, 5)
                    and len({round(v, 5) for v in xs}) <= 2
                    and len({round(v, 5) for v in ys}) <= 2
                )
                cur_s["shapes"].append(
                    {"kind": cur_kind, "layer": lkey, "pts": cur_xy,
                     "rect": (bx0, by0, bx1, by1) if is_rect else None}
                )
            elif cur_kind in ("sref", "aref") and cur_sname and cur_xy:
                referenced.add(cur_sname)
                cur_s["srefs"].append(
                    {
                        "name": cur_sname,
                        "x": cur_xy[0][0],
                        "y": cur_xy[0][1],
                        "reflect_x": bool(cur_strans & 0x8000),
                        "angle": cur_angle,
                    }
                )
            cur_kind, cur_xy = "", []

    # Identify top-level struct (never referenced by another struct; fallback = most elements).
    top_candidates = [nm for nm in structs if nm not in referenced]
    if top_candidates:
        top_name = max(
            top_candidates,
            key=lambda nm: len(structs[nm]["shapes"]) + len(structs[nm]["srefs"]),
        )
    elif structs:
        top_name = max(
            structs, key=lambda nm: len(structs[nm]["shapes"]) + len(structs[nm]["srefs"])
        )
    else:
        top_name = ""

    def _transform_bbox(
        bb: list[float], x: float, y: float, reflect_x: bool, angle_deg: float
    ) -> tuple[float, float, float, float]:
        if not math.isfinite(bb[0]):
            return (x, y, x, y)
        corners = [
            (bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])
        ]
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        txs, tys = [], []
        for cx, cy in corners:
            if reflect_x:
                cy = -cy
            rx = cx * ca - cy * sa + x
            ry = cx * sa + cy * ca + y
            txs.append(rx)
            tys.append(ry)
        return (min(txs), min(tys), max(txs), max(tys))

    top_shapes: list[dict[str, Any]] = []
    sref_boxes: list[tuple[str, float, float, float, float]] = []
    layer_counts: dict[str, int] = {}
    min_x, min_y = math.inf, math.inf
    max_x, max_y = -math.inf, -math.inf

    if top_name and top_name in structs:
        top_s = structs[top_name]
        for sh in top_s["shapes"]:
            lk = sh["layer"]
            layer_counts[lk] = layer_counts.get(lk, 0) + 1
            if len(top_shapes) < max_shapes:
                top_shapes.append(sh)
        bb = top_s["bbox"]
        if math.isfinite(bb[0]):
            min_x, min_y, max_x, max_y = bb[0], bb[1], bb[2], bb[3]
        for ref in top_s["srefs"]:
            child = structs.get(ref["name"])
            cbb = child["bbox"] if child else [0.0, 0.0, 1.0, 1.0]
            bx0, by0, bx1, by1 = _transform_bbox(
                cbb, ref["x"], ref["y"], ref["reflect_x"], ref["angle"]
            )
            sref_boxes.append((ref["name"], bx0, by0, bx1, by1))
            min_x, min_y = min(min_x, bx0), min(min_y, by0)
            max_x, max_y = max(max_x, bx1), max(max_y, by1)
        if sref_boxes:
            layer_counts["SREF_CELLS"] = len(sref_boxes)

    die = (
        (min_x, min_y, max_x, max_y)
        if math.isfinite(min_x) and math.isfinite(min_y)
        else (0.0, 0.0, 100.0, 100.0)
    )
    return {
        "path": str(p),
        "top_struct": top_name,
        "structs": list(structs),
        "die_box": die,
        "shapes": top_shapes,
        "sref_boxes": sref_boxes,
        "layer_counts": layer_counts,
        "layers": sorted(layer_counts),
        "total_shapes": sum(v for k, v in layer_counts.items() if k != "SREF_CELLS"),
        "sref_count": len(sref_boxes),
    }


def _h_load_tech_geom(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_tech_geom requires one or more .lef paths")
    paths = [str(p) for p in a.positionals]
    st = parse_lef(paths, s.db)
    macros: list[dict[str, Any]] = []
    layers: set[str] = set()
    for p in paths:
        prev = _parse_lef_preview(p)
        macros.extend(prev["macros"])
        layers.update(prev["layers"])
    s._layout_overlay["lef"] = {"macros": macros, "layers": sorted(layers)}
    s._layout_overlay["macro_sizes"] = {m["name"]: (m["w"], m["h"]) for m in macros}
    return (
        f"macros={st.macros} sites={st.sites} obs_rects={st.obs_rects} "
        f"preview_macros={len(macros)}"
    )


def _h_load_floorplan(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_floorplan requires a .def path")
    path_str = str(a.positionals[0])
    st = parse_def(path_str, s.db, spare_patterns=tuple(a.get("-spare_glob", [])))
    msizes = s._layout_overlay.get("macro_sizes", {})
    prev = _parse_def_preview(path_str, macro_sizes=msizes)
    s._layout_overlay["def"] = prev
    return (
        f"rows={st.rows} placed={st.components_placed} fixed={st.components_fixed} "
        f"spares={st.spares_found} blockages={st.blockages} overlaps={st.overlaps} "
        f"def_comps={len(prev['comps'])} pins={len(prev['pins'])} nets={prev['net_count']}"
    )


def _h_load_gds(s: ShellSession, a: ParsedArgs) -> str:
    if not a.positionals:
        raise ShellError("E_CMD_ARG", "load_gds requires a .gds path")
    max_shapes = int(a.get("-max_shapes", 20000))
    gds = _parse_gds_file(str(a.positionals[0]), max_shapes=max_shapes)
    s._layout_overlay["gds"] = gds
    return (
        f"top={gds['top_struct']} structs={len(gds['structs'])} "
        f"shapes={gds['total_shapes']} shown={len(gds['shapes'])} "
        f"srefs={gds['sref_count']} layers={len(gds['layers'])}"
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


def _pin_fanout_and_cap_pf(db: DesignDB, pin_id: int, is_fall: bool) -> tuple[int | None, float]:
    nl = db.netlist
    lib = db.lib
    if pin_id == INVALID_ID or pin_id >= nl.num_pins or int(nl.pin_alive[pin_id]) == 0:
        return None, math.nan
    pdir = PinDir(int(nl.pin_dir[pin_id]))
    if pdir not in (PinDir.OUTPUT, PinDir.INOUT):
        return None, math.nan
    nid = int(nl.pin_net_id[pin_id])
    if nid == INVALID_ID or nid >= nl.num_nets or int(nl.net_alive[nid]) == 0:
        return None, math.nan
    pins = nl.net_loads_csr.row(nid)
    fanout = 0
    cap_pf = 0.0
    for peer in pins:
        pid = int(peer)
        if pid >= nl.num_pins or int(nl.pin_alive[pid]) == 0:
            continue
        fanout += 1
        lpid = int(nl.pin_lib_pin_id[pid])
        if lpid != INVALID_ID and lpid < lib.num_pins:
            cap_pf += float(lib.pin_cap_fall[lpid] if is_fall else lib.pin_cap_rise[lpid])
    return fanout, cap_pf


def _pin_ref_label(db: DesignDB, pin_id: int) -> str:
    nl = db.netlist
    lib = db.lib
    st = db.strings
    if pin_id == INVALID_ID or pin_id >= nl.num_pins or int(nl.pin_alive[pin_id]) == 0:
        return ""
    if int(nl.pin_flags[pin_id]) & int(PinFlags.PORT):
        return "in" if PinDir(int(nl.pin_dir[pin_id])) == PinDir.INPUT else "out"
    iid = int(nl.pin_inst_id[pin_id])
    if iid == INVALID_ID or iid >= nl.num_insts:
        return ""
    cid = int(nl.inst_lib_cell_id[iid])
    if cid != INVALID_ID and cid < lib.num_cells:
        return st.lookup(int(lib.cell_name_str[cid]))
    return "BB"


def _inst_or_port_name(db: DesignDB, pin_id: int, fallback: str) -> str:
    nl = db.netlist
    if 0 <= pin_id < nl.num_pins and int(nl.pin_alive[pin_id]) == 1:
        if int(nl.pin_flags[pin_id]) & int(PinFlags.PORT):
            return fallback
        iid = int(nl.pin_inst_id[pin_id])
        if iid != INVALID_ID and iid < nl.num_insts:
            return db.strings.lookup(int(nl.inst_name_str[iid]))
    return fallback


def _match_pin_spec(db: DesignDB, pin_id: int, spec: Any, s: ShellSession) -> bool:
    if spec is None:
        return True
    if isinstance(spec, ObjBag):
        ids = {int(x) for x in spec.ids}
        return pin_id in ids
    raw = str(spec).strip()
    if not raw or raw == "*":
        return True
    pname = db.strings.lookup(int(db.netlist.pin_name_str[pin_id])) if (
        0 <= pin_id < db.netlist.num_pins
    ) else ""
    iname = _inst_or_port_name(db, pin_id, pname)
    pat = raw.lower()
    return (
        fnmatch.fnmatchcase(pname.lower(), pat)
        or fnmatch.fnmatchcase(iname.lower(), pat)
    )


def _format_sta_report(s: ShellSession, a: ParsedArgs) -> str:
    """Format an industry-standard tabular STA timing report from OpenECO-DB."""
    st, _ = _ensure_timing(s)
    db = s.db
    con = db.constraints
    delay_type = str(a.get("-delay_type", "max"))
    is_late = delay_type == "max"
    path_type = str(a.get("-path_type", "full"))
    max_paths = max(1, int(a.get("-max_paths", 1)))
    nworst = max(1, int(a.get("-nworst", 1)))
    digits = max(1, min(8, int(a.get("-significant_digits", s.app_cfg.get("digits", 4)))))
    unit = str(s.app_cfg.get("time_display_unit", "ns"))
    scale = 1e-3 if unit == "ns" else 1.0
    show_trans = a.flag("-transition_time") or (path_type == "full")
    show_cap = a.flag("-capacitance")
    show_nets = a.flag("-nets")
    show_in_pins = a.flag("-input_pins") or (path_type == "full")
    nosplit = a.flag("-nosplit")
    sl_lt = a.get("-slack_lesser_than")
    sl_gt = a.get("-slack_greater_than")
    group_flt = a.get("-group")
    from_spec = a.get("-from")
    to_spec = a.get("-to")
    thru_spec = a.get("-through")

    def _clk_info(clk_id: int) -> tuple[str, float]:
        if clk_id == INVALID_ID or clk_id >= con.num_clocks or int(con.clk_alive[clk_id]) == 0:
            return "(async)", 0.0
        cname = db.strings.lookup(int(con.clk_name_str[clk_id]))
        per = float(con.clk_period[clk_id])
        return cname, (per if math.isfinite(per) else 0.0)

    candidates: list[tuple[float, str, Any]] = []
    for ep in st.endpoints:
        if ep.is_false_path:
            continue
        slack = ep.slack_setup_ps if is_late else ep.slack_hold_ps
        if not math.isfinite(slack):
            continue
        if sl_lt is not None and (slack * scale) >= float(sl_lt):
            continue
        if sl_gt is not None and (slack * scale) <= float(sl_gt):
            continue
        cname, _ = _clk_info(ep.clk_id)
        if group_flt and not fnmatch.fnmatchcase(cname.lower(), str(group_flt).lower()):
            continue
        ep_pid = int(db.timing.v_pin_id[ep.data_vid])
        if to_spec is not None and not _match_pin_spec(db, ep_pid, to_spec, s):
            continue
        candidates.append((slack, cname, ep))

    sort_by = str(a.get("-sort_by", "slack"))
    if sort_by == "group":
        candidates.sort(key=lambda item: (item[1], item[0]))
    else:
        candidates.sort(key=lambda item: item[0])

    selected: list[tuple[float, str, Any, Any]] = []
    seen_ep_count: dict[int, int] = {}
    for slack, cname, ep in candidates:
        ep_pid = int(db.timing.v_pin_id[ep.data_vid])
        if seen_ep_count.get(ep_pid, 0) >= nworst:
            continue
        p = extract_path(ep.data_vid, db, st, path_type="setup" if is_late else "hold")
        if not p.stages:
            continue
        if from_spec is not None and not _match_pin_spec(db, p.stages[0].pin_id, from_spec, s):
            continue
        if thru_spec is not None and not any(
            _match_pin_spec(db, sg.pin_id, thru_spec, s) for sg in p.stages
        ):
            continue
        selected.append((slack, cname, ep, p))
        seen_ep_count[ep_pid] = seen_ep_count.get(ep_pid, 0) + 1
        if len(selected) >= max_paths:
            break

    if a.flag("-json"):
        payload = []
        for slack, cname, _ep, p in selected:
            arr_ps = p.stages[-1].arrival_ps
            req_ps = (arr_ps + slack) if is_late else (arr_ps - slack)
            payload.append(
                {
                    "path_group": cname,
                    "delay_type": delay_type,
                    "startpoint": p.stages[0].pin_name,
                    "endpoint": p.stages[-1].pin_name,
                    "arrival_ps": arr_ps,
                    "required_ps": req_ps,
                    "slack_ps": slack,
                    "status": "MET" if slack >= 0.0 else "VIOLATED",
                    "crpr_ps": p.crpr_ps,
                    "stages": [
                        {
                            "pin": sg.pin_name,
                            "edge": "f" if sg.is_fall else "r",
                            "incr_ps": sg.incr_delay_ps,
                            "arr_ps": sg.arrival_ps,
                            "slew_ps": sg.slew_ps,
                        }
                        for sg in p.stages
                    ],
                }
            )
        return json.dumps(payload, indent=2)

    if not selected:
        return "No paths."

    def _fn(ps: float) -> str:
        return f"{ps * scale:.{digits}f}"

    if path_type == "end":
        hdr = (
            f"{'Endpoint':48s} {'Path Group':14s} {'Path':>10s} {'Slack':>12s}  Status"
        )
        out_end = [hdr, "-" * len(hdr)]
        for slack, cname, _ep, p in selected:
            status = "MET" if slack >= 0.0 else "VIOLATED"
            arr_ps = p.stages[-1].arrival_ps
            out_end.append(
                f"{p.stages[-1].pin_name[:48]:48s} {cname[:14]:14s} "
                f"{_fn(arr_ps):>10s} {_fn(slack):>12s}  {status}"
            )
        return "\n".join(out_end)

    if path_type == "summary":
        hdr = f"{'Startpoint':34s} {'Endpoint':34s} {'Slack':>12s}  Status"
        out_sum = [hdr, "-" * len(hdr)]
        for slack, _cname, _ep, p in selected:
            status = "MET" if slack >= 0.0 else "VIOLATED"
            out_sum.append(
                f"{p.stages[0].pin_name[:34]:34s} {p.stages[-1].pin_name[:34]:34s} "
                f"{_fn(slack):>12s}  {status}"
            )
        return "\n".join(out_sum)

    # Classic full / short Synopsys-style STA report
    pt_col = 52 if not nosplit else max(
        52, max(len(sg.pin_name) + 14 for _sl, _c, _e, p in selected for sg in p.stages)
    )
    cols = [f"{'Point':{pt_col}s}"]
    if show_cap:
        cols.append(f"{'Cap':>8s}")
    if show_trans:
        cols.append(f"{'Trans':>8s}")
    if show_cap:
        cols.append(f"{'Fanout':>6s}")
    cols.append(f"{'Incr':>8s}")
    cols.append(f"{'Path':>10s}")
    table_hdr = " ".join(cols)
    rule = "-" * (len(table_hdr) + 2)

    def _row(label: str, incr: str = "", path_v: str = "", edge: str = "",
             trans: str = "", cap: str = "", fan: str = "") -> str:
        tail_parts: list[str] = []
        if show_cap:
            tail_parts.append(f"{cap:>8s}")
        if show_trans:
            tail_parts.append(f"{trans:>8s}")
        if show_cap:
            tail_parts.append(f"{fan:>6s}")
        tail_parts.append(f"{incr:>8s}")
        tail_parts.append(f"{path_v:>10s}")
        tail = " ".join(tail_parts)
        if edge:
            tail = f"{tail} {edge}"
        if not nosplit and len(label) > pt_col:
            return f"{label}\n{'':{pt_col}s} {tail}"
        return f"{label:{pt_col}s} {tail}"

    blocks: list[str] = []
    for slack, cname, ep, p in selected:
        _, period_ps = _clk_info(ep.clk_id)
        sp_pin = p.stages[0].pin_id
        ep_pin = p.stages[-1].pin_id
        sp_name = _inst_or_port_name(db, sp_pin, p.stages[0].pin_name)
        ep_name = _inst_or_port_name(db, ep_pin, p.stages[-1].pin_name)
        sp_is_port = (
            0 <= sp_pin < db.netlist.num_pins
            and bool(int(db.netlist.pin_flags[sp_pin]) & int(PinFlags.PORT))
        )
        ep_is_port = ep.is_output_port
        sp_desc = (
            f"(input port clocked by {cname})"
            if sp_is_port
            else f"(rising edge-triggered flip-flop clocked by {cname})"
        )
        ep_desc = (
            f"(output port clocked by {cname})"
            if ep_is_port
            else f"(rising edge-triggered flip-flop clocked by {cname})"
        )
        arr_ps = p.stages[-1].arrival_ps
        req_ps = (arr_ps + slack) if is_late else (arr_ps - slack)
        cap_edge_ps = (
            float(ep.max_delay_override)
            if (is_late and math.isfinite(ep.max_delay_override))
            else (
                float(ep.min_delay_override)
                if (not is_late and math.isfinite(ep.min_delay_override))
                else (period_ps * max(1, ep.mcp_setup) if is_late else 0.0)
            )
        )
        lib_chk_ps = (
            (ep.output_delay_late_ps if ep_is_port else ep.setup_time_ps)
            if is_late
            else (ep.output_delay_early_ps if ep_is_port else ep.hold_time_ps)
        )
        unc_ps = ep.uncertainty_setup_ps if is_late else ep.uncertainty_hold_ps
        crpr_ps = ep.crpr_setup_ps if is_late else ep.crpr_hold_ps
        cap_clk_pin = ep.clk_pin_id
        cap_clk_name = (
            db.strings.lookup(int(db.netlist.pin_name_str[cap_clk_pin]))
            if (cap_clk_pin != INVALID_ID and cap_clk_pin < db.netlist.num_pins)
            else ""
        )
        cap_clk_ref = _pin_ref_label(db, cap_clk_pin)
        cap_clk_dly = (
            st.clk_at_min.get(cap_clk_pin, 0.0)
            if is_late
            else st.clk_at_max.get(cap_clk_pin, 0.0)
        )
        launch_clk_dly = (
            st.clk_at_max.get(ep.launch_clk_pin_id, 0.0)
            if (is_late and ep.launch_clk_pin_id != INVALID_ID)
            else st.clk_at_min.get(ep.launch_clk_pin_id, 0.0)
        )
        if not math.isfinite(cap_clk_dly):
            cap_clk_dly = 0.0
        if not math.isfinite(launch_clk_dly):
            launch_clk_dly = 0.0

        blk = [
            f"Startpoint: {sp_name}",
            f"            {sp_desc}",
            f"Endpoint:   {ep_name}",
            f"            {ep_desc}",
            f"Path Group: {cname}",
            f"Path Type:  {delay_type}",
            "",
            table_hdr,
            rule,
            _row(f"clock {cname} (rise edge)", _fn(0.0), _fn(0.0)),
            _row("clock network delay (ideal)", _fn(launch_clk_dly), _fn(launch_clk_dly)),
        ]
        if path_type == "full":
            seen_net: set[int] = set()
            for sg_idx, sg in enumerate(p.stages):
                pid = sg.pin_id
                is_in = (
                    0 <= pid < db.netlist.num_pins
                    and PinDir(int(db.netlist.pin_dir[pid])) == PinDir.INPUT
                )
                if is_in and not show_in_pins and pid not in (sp_pin, ep_pin):
                    continue
                ref = _pin_ref_label(db, pid)
                lbl = f"{sg.pin_name} ({ref})" if ref else sg.pin_name
                incr_ps = sg.incr_delay_ps
                if (
                    sg_idx == 0
                    and not sp_is_port
                    and ep.launch_clk_pin_id != INVALID_ID
                    and ep.launch_clk_pin_id < db.netlist.num_pins
                    and incr_ps == 0.0
                    and sg.arrival_ps > launch_clk_dly
                ):
                    lk_name = db.strings.lookup(
                        int(db.netlist.pin_name_str[ep.launch_clk_pin_id])
                    )
                    lk_ref = _pin_ref_label(db, ep.launch_clk_pin_id)
                    lk_lbl = f"{lk_name} ({lk_ref})" if lk_ref else lk_name
                    blk.append(
                        _row(lk_lbl, _fn(0.0), _fn(launch_clk_dly), "r",
                             _fn(sg.slew_ps) if show_trans else "")
                    )
                    incr_ps = sg.arrival_ps - launch_clk_dly
                fan_s, cap_s = "", ""
                if show_cap:
                    fo, cap_pf = _pin_fanout_and_cap_pf(db, pid, sg.is_fall)
                    fan_s = str(fo) if fo is not None else ""
                    cap_s = f"{cap_pf:.4f}" if math.isfinite(cap_pf) else ""
                blk.append(
                    _row(
                        lbl,
                        _fn(incr_ps),
                        _fn(sg.arrival_ps),
                        "f" if sg.is_fall else "r",
                        _fn(sg.slew_ps) if show_trans else "",
                        cap_s,
                        fan_s,
                    )
                )
                if show_nets and 0 <= pid < db.netlist.num_pins:
                    nid = int(db.netlist.pin_net_id[pid])
                    if nid != INVALID_ID and nid not in seen_net and not is_in:
                        seen_net.add(nid)
                        nname = db.strings.lookup(int(db.netlist.net_name_str[nid]))
                        blk.append(_row(f"{nname} (net)"))
        else:
            for sg in (p.stages[0], p.stages[-1]):
                ref = _pin_ref_label(db, sg.pin_id)
                lbl = f"{sg.pin_name} ({ref})" if ref else sg.pin_name
                blk.append(
                    _row(lbl, _fn(sg.incr_delay_ps), _fn(sg.arrival_ps),
                         "f" if sg.is_fall else "r")
                )

        blk.append(_row("data arrival time", "", _fn(arr_ps)))
        blk.append("")
        run_req = cap_edge_ps
        blk.append(_row(f"clock {cname} (rise edge)", _fn(cap_edge_ps), _fn(run_req)))
        run_req += cap_clk_dly
        blk.append(_row("clock network delay (ideal)", _fn(cap_clk_dly), _fn(run_req)))
        if crpr_ps != 0.0:
            sign = 1.0 if is_late else -1.0
            run_req += sign * crpr_ps
            blk.append(_row("clock reconvergence pessimism", _fn(sign * crpr_ps), _fn(run_req)))
        if unc_ps != 0.0:
            d_unc = -unc_ps if is_late else unc_ps
            run_req += d_unc
            blk.append(_row("clock uncertainty", _fn(d_unc), _fn(run_req)))
        if cap_clk_name:
            c_lbl = f"{cap_clk_name} ({cap_clk_ref})" if cap_clk_ref else cap_clk_name
            blk.append(_row(c_lbl, "", _fn(run_req), "r"))
        chk_label = (
            ("output external delay" if ep_is_port else "library setup time")
            if is_late
            else ("output external delay" if ep_is_port else "library hold time")
        )
        d_chk = -lib_chk_ps if is_late else lib_chk_ps
        blk.append(_row(chk_label, _fn(d_chk), _fn(req_ps)))
        blk.append(_row("data required time", "", _fn(req_ps)))
        blk.append(rule)
        blk.append(_row("data required time", "", _fn(req_ps)))
        blk.append(_row("data arrival time", "", _fn(-arr_ps)))
        blk.append(rule)
        status = "MET" if slack >= 0.0 else "VIOLATED"
        blk.append(_row(f"slack ({status})", "", _fn(slack)))
        blocks.append("\n".join(blk))
    return "\n\n".join(blocks)


def _h_report_timing(s: ShellSession, a: ParsedArgs) -> str:
    return _format_sta_report(s, a)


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
# Standalone Native Desktop EDA Workbench (`run_gui` inside ote_shell)
# Strict green / white / black industrial CAD theme — zero browser/HTTP code.
# ---------------------------------------------------------------------------

EDA_THEME: dict[str, str] = {
    # Chrome (white & crisp light neutral-green workstation UI)
    "chrome_bg": "#F0F3F0",
    "panel_bg": "#FFFFFF",
    "header_bg": "#E1E7E1",
    "status_bg": "#E4EAE4",
    "border": "#96A396",
    "border_soft": "#C8D1C8",
    "text": "#0D120D",
    "text_muted": "#3F4E3F",
    # Engineering green accent
    "green": "#0E6F3A",
    "green_dark": "#084C26",
    "green_soft": "#D4EBE0",
    "green_pale": "#EAF4EE",
    # Pure black CAD viewport + vector layer colors (green / white / black)
    "canvas_bg": "#000000",
    "grid_minor": "#0A2A17",
    "grid_major": "#134B2B",
    "layer_die": "#FFFFFF",
    "layer_rows": "#1F9D55",
    "layer_blockage": "#0F3D23",
    "layer_cell": "#1E824C",
    "layer_cell_fill": "#071C10",
    "layer_seq": "#00C853",
    "layer_seq_fill": "#092916",
    "layer_port": "#86EFAC",
    "layer_spare": "#4ADE80",
    "layer_net": "#22C55E",
    "layer_clk": "#00FF66",
    "layer_crit": "#FFFFFF",
    "layer_drc": "#FFFFFF",
    "layer_label": "#E8F8EE",
    "layer_delay": "#4ADE80",
    "crosshair": "#1C5C36",
}

EDA_LAYER_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("grid", "Background Grid", EDA_THEME["grid_major"], False),
    ("die", "Die / Core Area", EDA_THEME["layer_die"], True),
    ("rows", "Placement Rows", EDA_THEME["layer_rows"], True),
    ("blockages", "Blockages", EDA_THEME["layer_blockage"], True),
    ("cells", "Standard Cells", EDA_THEME["layer_cell"], True),
    ("seq", "Sequential (FF)", EDA_THEME["layer_seq"], True),
    ("ports", "Ports / Terminals", EDA_THEME["layer_port"], True),
    ("spares", "Spare Cells", EDA_THEME["layer_spare"], True),
    ("nets", "Nets / Flightlines", EDA_THEME["layer_net"], True),
    ("clocks", "Clock Nets", EDA_THEME["layer_clk"], True),
    ("crit_path", "Critical Path", EDA_THEME["layer_crit"], True),
    ("drc", "DRC Markers", EDA_THEME["layer_drc"], True),
    ("labels", "Pin / Cell Labels", EDA_THEME["layer_label"], True),
    ("delays", "Delay Annotations", EDA_THEME["layer_delay"], True),
)

_GUI_MUTATING_PREFIXES: tuple[str, ...] = (
    "load_",
    "bind_",
    "eval_",
    "save_snap",
    "reset_",
    "shell_cfg_set",
    "shell_cfg_reset",
    "alias",
    "unalias",
)


def _gui_missing_tk_message() -> str:
    return (
        "Standalone desktop GUI requires Python's tkinter/Tk runtime.\n"
        "On Ubuntu/WSL2 install it with:\n"
        "    sudo apt install -y python3-tk\n"
        "Then restart 'ote_shell' and run 'run_gui'."
    )


def _fmt_time(session: ShellSession, val_ps: float | None) -> str:
    if val_ps is None or not math.isfinite(val_ps):
        return "-"
    unit = str(session.app_cfg.get("time_display_unit", "ns"))
    digits = int(session.app_cfg.get("digits", 4))
    scale = 1e-3 if unit == "ns" else 1.0
    return f"{val_ps * scale:.{digits}f} {unit}"


def _gui_overview_data(session: ShellSession) -> dict[str, Any]:
    """Collect design KPIs and ordered (Metric, Value) rows for Summary dock."""
    db = session.db
    nl = db.netlist
    con = db.constraints
    phy = db.physical
    summ = session.summary
    drv = session.drv_summary

    def _clean(v: float | None) -> float | None:
        return None if (v is None or not math.isfinite(v)) else float(v)

    top_name = (
        db.strings.lookup(int(nl.mod_name_str[nl.top_mod_id]))
        if nl.top_mod_id != INVALID_ID
        else ""
    )
    clk_names = [
        db.strings.lookup(int(con.clk_name_str[i]))
        for i in range(con.num_clocks)
        if int(con.clk_alive[i]) == 1
    ]
    sha_short = hashlib.sha256(db.topology_sha256().encode("ascii")).hexdigest()[:16]
    wns_late = _clean(summ.wns_setup_ps if summ else None)
    tns_late = _clean(summ.tns_setup_ps if summ else None)
    wns_early = _clean(summ.wns_hold_ps if summ else None)
    tns_early = _clean(summ.tns_hold_ps if summ else None)
    nvp_late = summ.nvp_setup if summ else 0
    nvp_early = summ.nvp_hold if summ else 0
    drc_count = len(drv.viol_list) if drv else 0
    loop_cuts = session.tg_state.loop_cuts if session.tg_state else 0
    rows: list[tuple[str, str]] = [
        ("Top Module", top_name or "(none)"),
        ("Lib Cells", f"{db.lib.num_cells:,}"),
        ("Instances", f"{nl.live_inst_count:,}"),
        ("Nets", f"{nl.live_net_count:,}"),
        ("Pins", f"{nl.live_pin_count:,}"),
        ("Clocks", f"{len(clk_names)}"),
        ("Placed Insts", f"{phy.num_placements:,}"),
        ("Die Box (um)", f"{phy.die_box}" if phy.die_box else "(none)"),
        ("Loop Cuts", str(loop_cuts)),
        ("Setup WNS", _fmt_time(session, wns_late)),
        ("Setup TNS", _fmt_time(session, tns_late)),
        ("Setup NVP", str(nvp_late)),
        ("Hold WNS", _fmt_time(session, wns_early)),
        ("Hold TNS", _fmt_time(session, tns_early)),
        ("Hold NVP", str(nvp_early)),
        ("DRC Viols", str(drc_count)),
        ("Topo SHA-256", sha_short),
    ]
    return {
        "top": top_name,
        "insts": nl.live_inst_count,
        "nets": nl.live_net_count,
        "pins": nl.live_pin_count,
        "lib_cells": db.lib.num_cells,
        "clocks": len(clk_names),
        "clock_names": clk_names,
        "wns_late_ps": wns_late,
        "tns_late_ps": tns_late,
        "nvp_late": nvp_late,
        "wns_early_ps": wns_early,
        "tns_early_ps": tns_early,
        "nvp_early": nvp_early,
        "drc_viols": drc_count,
        "loop_cuts": loop_cuts,
        "topology_sha256": sha_short,
        "time_unit": str(session.app_cfg.get("time_display_unit", "ns")),
        "digits": int(session.app_cfg.get("digits", 4)),
        "rows": rows,
    }


def _gui_paths_data(
    session: ShellSession, bound: str = "late", limit: int = 25
) -> list[dict[str, Any]]:
    """Return worst-first timing paths enriched with inst/cell metadata."""
    if session.tg_state is None or session.summary is None:
        return []
    db = session.db
    nl = db.netlist
    lib = db.lib
    st = db.strings
    is_late = bound == "late"
    eps = []
    for ep in session.tg_state.endpoints:
        if ep.is_false_path:
            continue
        sl = ep.slack_setup_ps if is_late else ep.slack_hold_ps
        if math.isfinite(sl):
            eps.append((sl, ep))
    eps.sort(key=lambda item: item[0])

    out: list[dict[str, Any]] = []
    cap = max(1, min(50, int(limit)))
    for sl, ep in eps[:cap]:
        path = extract_path(
            ep.data_vid,
            db,
            session.tg_state,
            path_type="setup" if is_late else "hold",
        )
        if not path.stages:
            continue
        stages: list[dict[str, Any]] = []
        for sg in path.stages:
            pid = sg.pin_id
            inst_id = INVALID_ID
            net_id = INVALID_ID
            inst_name = ""
            ref_name = "PORT"
            is_port = True
            is_seq = False
            is_clk = False
            net_name = ""
            net_short = ""
            inst_pins: list[dict[str, Any]] = []
            if 0 <= pid < nl.num_pins and int(nl.pin_alive[pid]) == 1:
                pflags = int(nl.pin_flags[pid])
                is_port = bool(pflags & int(PinFlags.PORT))
                is_clk = bool(pflags & int(PinFlags.CLOCK))
                net_id = int(nl.pin_net_id[pid])
                if net_id != INVALID_ID and net_id < nl.num_nets:
                    net_name = st.lookup(int(nl.net_name_str[net_id]))
                    net_short = net_name.rsplit("/", 1)[-1]
                inst_id = int(nl.pin_inst_id[pid])
                if inst_id != INVALID_ID and inst_id < nl.num_insts:
                    inst_name = st.lookup(int(nl.inst_name_str[inst_id]))
                    iflags = int(nl.inst_flags[inst_id])
                    is_seq = bool(iflags & int(InstFlags.SEQ))
                    cid = int(nl.inst_lib_cell_id[inst_id])
                    if cid != INVALID_ID and cid < lib.num_cells:
                        ref_name = st.lookup(int(lib.cell_name_str[cid]))
                    else:
                        ref_name = "BB"
                    # Exact real pins straight from NetlistStore CSR!
                    for p_raw in nl.inst_pin_csr.row(inst_id):
                        ip = int(p_raw)
                        if ip < 0 or ip >= nl.num_pins or int(nl.pin_alive[ip]) == 0:
                            continue
                        ip_name = st.lookup(int(nl.pin_name_str[ip]))
                        ip_short = ip_name.rsplit("/", 1)[-1]
                        ip_dir_e = PinDir(int(nl.pin_dir[ip]))
                        ip_dir = (
                            "out"
                            if ip_dir_e == PinDir.OUTPUT
                            else ("inout" if ip_dir_e == PinDir.INOUT else "in")
                        )
                        ip_nid = int(nl.pin_net_id[ip])
                        ip_nname = (
                            st.lookup(int(nl.net_name_str[ip_nid]))
                            if (ip_nid != INVALID_ID and ip_nid < nl.num_nets)
                            else ""
                        )
                        ip_flags = int(nl.pin_flags[ip])
                        ip_up = ip_short.upper()
                        ip_inv = ip_up in (
                            "AN", "BN", "CN", "DN", "A0N", "A1N", "A2N",
                            "B0N", "B1N", "C0N", "C1N", "QN", "QB", "RN", "SN",
                            "CKN", "CLKN", "RSTN", "SETN", "CLRN", "PREN", "ZN",
                        ) or bool(re.match(r"^[A-Z]\d*N$", ip_up))
                        inst_pins.append(
                            {
                                "id": ip,
                                "name": ip_name,
                                "short": ip_short,
                                "dir": ip_dir,
                                "net_id": ip_nid,
                                "net_name": ip_nname,
                                "net_short": ip_nname.rsplit("/", 1)[-1] if ip_nname else "",
                                "is_clk": bool(ip_flags & int(PinFlags.CLOCK))
                                or ip_up in ("CK", "CP", "CLK", "CKN", "CPN"),
                                "is_inv": ip_inv,
                            }
                        )
                elif is_port:
                    inst_name = sg.pin_name
            stages.append(
                {
                    "pin_id": pid,
                    "pin_name": sg.pin_name,
                    "inst_id": inst_id,
                    "net_id": net_id,
                    "net_name": net_name,
                    "net_short": net_short,
                    "inst_name": inst_name,
                    "ref_name": ref_name,
                    "is_port": is_port,
                    "is_seq": is_seq,
                    "is_clk": is_clk,
                    "inst_pins": inst_pins,
                    "edge": "v" if sg.is_fall else "^",
                    "incr_ps": sg.incr_delay_ps,
                    "arr_ps": sg.arrival_ps,
                    "slew_ps": sg.slew_ps,
                }
            )
        out.append(
            {
                "bound": "late" if is_late else "early",
                "slack_ps": float(sl),
                "crpr_ps": float(path.crpr_ps),
                "start": stages[0]["pin_name"],
                "end": stages[-1]["pin_name"],
                "stage_count": len(stages),
                "stages": stages,
            }
        )
    return out


def _is_inverted_pin_name(short_name: str) -> bool:
    ip_up = short_name.upper()
    return ip_up in (
        "AN", "BN", "CN", "DN", "A0N", "A1N", "A2N",
        "B0N", "B1N", "C0N", "C1N", "QN", "QB", "RN", "SN",
        "CKN", "CLKN", "RSTN", "SETN", "CLRN", "PREN", "ZN",
    ) or bool(re.match(r"^[A-Z]\d*N$", ip_up))


def _extract_inst_pins(db: DesignDB, inst_id: int) -> list[dict[str, Any]]:
    """Extract all live pins and attached net metadata for one NetlistStore instance."""
    nl = db.netlist
    st = db.strings
    if inst_id == INVALID_ID or inst_id >= nl.num_insts:
        return []
    out: list[dict[str, Any]] = []
    for p_raw in nl.inst_pin_csr.row(inst_id):
        ip = int(p_raw)
        if ip < 0 or ip >= nl.num_pins or int(nl.pin_alive[ip]) == 0:
            continue
        ip_name = st.lookup(int(nl.pin_name_str[ip]))
        ip_short = ip_name.rsplit("/", 1)[-1]
        ip_dir_e = PinDir(int(nl.pin_dir[ip]))
        ip_dir = (
            "out"
            if ip_dir_e == PinDir.OUTPUT
            else ("inout" if ip_dir_e == PinDir.INOUT else "in")
        )
        ip_nid = int(nl.pin_net_id[ip])
        ip_nname = (
            st.lookup(int(nl.net_name_str[ip_nid]))
            if (ip_nid != INVALID_ID and ip_nid < nl.num_nets)
            else ""
        )
        ip_flags = int(nl.pin_flags[ip])
        out.append(
            {
                "id": ip,
                "name": ip_name,
                "short": ip_short,
                "dir": ip_dir,
                "net_id": ip_nid,
                "net_name": ip_nname,
                "net_short": ip_nname.rsplit("/", 1)[-1] if ip_nname else "",
                "is_clk": bool(ip_flags & int(PinFlags.CLOCK))
                or ip_short.upper() in ("CK", "CP", "CLK", "CKN", "CPN"),
                "is_inv": _is_inverted_pin_name(ip_short),
            }
        )
    return out


def _make_cone_node(db: DesignDB, pin_id: int) -> dict[str, Any] | None:
    nl = db.netlist
    lib = db.lib
    st = db.strings
    if pin_id < 0 or pin_id >= nl.num_pins or int(nl.pin_alive[pin_id]) == 0:
        return None
    pflags = int(nl.pin_flags[pin_id])
    is_port = bool(pflags & int(PinFlags.PORT))
    is_clk = bool(pflags & int(PinFlags.CLOCK))
    pname = st.lookup(int(nl.pin_name_str[pin_id]))
    short_p = pname.rsplit("/", 1)[-1]
    nid = int(nl.pin_net_id[pin_id])
    nname = (
        st.lookup(int(nl.net_name_str[nid]))
        if (nid != INVALID_ID and nid < nl.num_nets)
        else ""
    )
    if is_port:
        return {
            "key": -(pin_id + 1),
            "inst_id": INVALID_ID,
            "inst_name": pname,
            "short_name": short_p,
            "ref_name": "PORT",
            "is_port": True,
            "is_seq": False,
            "is_clk": is_clk,
            "in_pin": short_p,
            "out_pin": short_p,
            "in_pin_id": pin_id,
            "out_pin_id": pin_id,
            "out_net_id": nid,
            "out_net_name": nname,
            "out_net_short": nname.rsplit("/", 1)[-1] if nname else "",
            "out_arr_ps": math.nan,
            "in_arr_ps": math.nan,
            "inst_pins": [],
            "sym": {"kind": "port", "groups": (1,), "inv_out": False, "inv_in": False},
        }
    iid = int(nl.pin_inst_id[pin_id])
    if iid == INVALID_ID or iid >= nl.num_insts or int(nl.inst_alive[iid]) == 0:
        return None
    iname = st.lookup(int(nl.inst_name_str[iid]))
    iflags = int(nl.inst_flags[iid])
    is_seq = bool(iflags & int(InstFlags.SEQ))
    cid = int(nl.inst_lib_cell_id[iid])
    ref = (
        st.lookup(int(lib.cell_name_str[cid]))
        if (cid != INVALID_ID and cid < lib.num_cells)
        else "BB"
    )
    return {
        "key": iid,
        "inst_id": iid,
        "inst_name": iname,
        "short_name": iname.rsplit("/", 1)[-1],
        "ref_name": ref,
        "is_port": False,
        "is_seq": is_seq,
        "is_clk": is_clk,
        "in_pin": short_p,
        "out_pin": short_p,
        "in_pin_id": pin_id,
        "out_pin_id": pin_id,
        "out_net_id": nid,
        "out_net_name": nname,
        "out_net_short": nname.rsplit("/", 1)[-1] if nname else "",
        "out_arr_ps": math.nan,
        "in_arr_ps": math.nan,
        "inst_pins": _extract_inst_pins(db, iid),
        "sym": _classify_gate_symbol(ref, short_p, short_p, is_seq=is_seq, is_port=False),
    }


def _gui_expand_cone(
    session: ShellSession,
    pin_id: int,
    direction: str = "auto",
    max_hops: int = 1,
    max_neighbors: int = 8,
    max_total: int = 24,
) -> dict[str, Any]:
    """Expand real fanin/fanout neighbors around a pin from OpenECO-DB."""
    db = session.db
    nl = db.netlist
    st = db.strings
    if pin_id < 0 or pin_id >= nl.num_pins or int(nl.pin_alive[pin_id]) == 0:
        return {
            "origin_pin_id": pin_id, "origin_pin_name": "", "origin_dir": "in",
            "expanded_dir": "none", "nodes": [], "edges": [], "overflow": [],
        }

    is_origin_port = bool(int(nl.pin_flags[pin_id]) & int(PinFlags.PORT))
    pdir_e = PinDir(int(nl.pin_dir[pin_id]))
    pdir = "out" if pdir_e == PinDir.OUTPUT else ("inout" if pdir_e == PinDir.INOUT else "in")
    eff_dir = direction
    if eff_dir == "auto":
        if is_origin_port:
            # Primary input ports drive into the design (fanout); output ports receive (fanin).
            eff_dir = "out" if pdir == "in" else "in"
        else:
            eff_dir = "out" if pdir == "out" else ("both" if pdir == "inout" else "in")

    origin_name = st.lookup(int(nl.pin_name_str[pin_id]))
    origin_node = _make_cone_node(db, pin_id)
    origin_key = origin_node["key"] if origin_node else INVALID_ID

    added_nodes: dict[int, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, int]] = set()
    overflow: list[dict[str, Any]] = []
    hops_cap = max(1, min(3, int(max_hops)))
    nb_cap = max(1, min(16, int(max_neighbors)))

    def _add_edge(src_p: int, dst_p: int, nid: int, edir: str) -> None:
        sig = (src_p, dst_p)
        if sig in seen_edges:
            return
        seen_edges.add(sig)
        sn = _make_cone_node(db, src_p)
        dn = _make_cone_node(db, dst_p)
        if sn is None or dn is None:
            return
        sp_s = st.lookup(int(nl.pin_name_str[src_p])).rsplit("/", 1)[-1]
        dp_s = st.lookup(int(nl.pin_name_str[dst_p])).rsplit("/", 1)[-1]
        nname = (
            st.lookup(int(nl.net_name_str[nid]))
            if (nid != INVALID_ID and nid < nl.num_nets)
            else ""
        )
        nshort = nname.rsplit("/", 1)[-1] if nname else ""
        is_clk = bool(int(nl.pin_flags[src_p]) & int(PinFlags.CLOCK)) or (
            nid != INVALID_ID
            and nid < nl.num_nets
            and bool(int(nl.net_flags[nid]) & int(NetFlags.CLOCK))
        )
        edges.append(
            {
                "src_key": sn["key"],
                "dst_key": dn["key"],
                "src_pin_id": src_p,
                "dst_pin_id": dst_p,
                "src_pin": sp_s,
                "dst_pin": dp_s,
                "net_id": nid,
                "net_name": nname,
                "net_short": nshort,
                "is_clk": is_clk,
                "dir": edir,
            }
        )

    def _walk(start_pin: int, walk_dir: str) -> None:
        frontier: list[tuple[int, int]] = [(start_pin, 0)]
        visited_pins: set[int] = {start_pin}
        while frontier and len(added_nodes) < max_total:
            cur_p, depth = frontier.pop(0)
            if depth >= hops_cap:
                continue
            cur_nid = int(nl.pin_net_id[cur_p])
            if cur_nid == INVALID_ID or cur_nid >= nl.num_nets or int(nl.net_alive[cur_nid]) == 0:
                continue
            if walk_dir == "in":
                drv_p = int(nl.net_drv_pin_id[cur_nid])
                if drv_p == INVALID_ID or drv_p == cur_p or drv_p >= nl.num_pins:
                    continue
                if int(nl.pin_alive[drv_p]) == 0:
                    continue
                dn = _make_cone_node(db, drv_p)
                if dn is None:
                    continue
                if dn["key"] != origin_key and dn["key"] not in added_nodes:
                    dn["cone_depth"] = depth + 1
                    dn["cone_side"] = "left"
                    cur_cn = _make_cone_node(db, cur_p)
                    dn["anchor_key"] = cur_cn["key"] if cur_cn else origin_key
                    added_nodes[dn["key"]] = dn
                _add_edge(drv_p, cur_p, cur_nid, "in")
                if depth + 1 < hops_cap and not dn["is_port"] and not dn["is_seq"]:
                    for ip in dn["inst_pins"]:
                        if ip["dir"] == "in" and ip["id"] not in visited_pins:
                            visited_pins.add(ip["id"])
                            frontier.append((ip["id"], depth + 1))
            else:
                loads = [
                    int(x)
                    for x in nl.net_loads_csr.row(cur_nid)
                    if int(x) != cur_p
                    and 0 <= int(x) < nl.num_pins
                    and int(nl.pin_alive[int(x)]) == 1
                ]
                shown = loads[:nb_cap]
                if len(loads) > len(shown):
                    nname = st.lookup(int(nl.net_name_str[cur_nid]))
                    overflow.append(
                        {
                            "pin_id": cur_p,
                            "net_short": nname.rsplit("/", 1)[-1],
                            "extra_count": len(loads) - len(shown),
                            "total_loads": len(loads),
                        }
                    )
                for lp in shown:
                    if len(added_nodes) >= max_total:
                        break
                    ln = _make_cone_node(db, lp)
                    if ln is None:
                        continue
                    if ln["key"] != origin_key and ln["key"] not in added_nodes:
                        ln["cone_depth"] = depth + 1
                        ln["cone_side"] = "right"
                        ln["anchor_key"] = (
                            _make_cone_node(db, cur_p)["key"]
                            if _make_cone_node(db, cur_p)
                            else origin_key
                        )
                        added_nodes[ln["key"]] = ln
                    _add_edge(cur_p, lp, cur_nid, "out")
                    if depth + 1 < hops_cap and not ln["is_port"] and not ln["is_seq"]:
                        for op in ln["inst_pins"]:
                            if op["dir"] == "out" and op["id"] not in visited_pins:
                                visited_pins.add(op["id"])
                                frontier.append((op["id"], depth + 1))

    if eff_dir in ("in", "both"):
        if origin_node is not None and pdir == "out" and not origin_node["is_port"]:
            # If user asked for fanin on an output pin, walk from all instance inputs!
            for ip in origin_node["inst_pins"]:
                if ip["dir"] == "in":
                    _walk(ip["id"], "in")
        else:
            _walk(pin_id, "in")
    if eff_dir in ("out", "both"):
        if origin_node is not None and pdir == "in" and not origin_node["is_port"]:
            # If user asked for fanout on an input pin, walk from all instance outputs!
            for op in origin_node["inst_pins"]:
                if op["dir"] == "out":
                    _walk(op["id"], "out")
        else:
            _walk(pin_id, "out")

    return {
        "origin_pin_id": pin_id,
        "origin_pin_name": origin_name,
        "origin_key": origin_key,
        "origin_dir": pdir,
        "expanded_dir": eff_dir,
        "nodes": list(added_nodes.values()),
        "edges": edges,
        "overflow": overflow,
    }


def _gui_drc_rows(session: ShellSession, kind_filter: str = "All") -> list[dict[str, Any]]:
    """Return DRC violation records optionally filtered by violation kind."""
    drv = session.drv_summary
    if drv is None:
        return []
    out: list[dict[str, Any]] = []
    for v in drv.viol_list:
        if kind_filter != "All" and v.kind != kind_filter:
            continue
        out.append(
            {
                "kind": v.kind,
                "pin_id": v.pin_id,
                "net_id": v.net_id,
                "pin": _get_obj_name(session, "pin", v.pin_id),
                "limit": v.limit,
                "actual": v.actual,
                "slack": v.slack,
                "status": "FAIL" if v.slack < 0.0 else "PASS",
            }
        )
    return out


def _gui_object_rows(
    session: ShellSession, kind: str = "inst", query: str = "", limit: int = 300
) -> list[dict[str, Any]]:
    """Return compact object rows for the right-dock Objects browser."""
    pats = [f"*{query}*"] if query.strip() else []
    bag = _query_objects(session, kind, pats)
    cap = max(1, min(2000, int(limit)))
    return [
        {"id": oid, "kind": kind, "name": _get_obj_name(session, kind, oid)}
        for oid in bag.ids[:cap]
    ]


def _gui_property_rows(
    session: ShellSession, kind: str, oid: int
) -> list[tuple[str, str]]:
    """Return dense (Attribute, Value) property sheet for one DB object."""
    props_by_kind: dict[str, tuple[str, ...]] = {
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
            "inst",
            "net",
            "is_port",
            "is_clock",
            "is_ideal",
            "cap_rise",
            "cap_fall",
            "max_cap",
            "max_tran",
            "max_fanout",
            "case_val",
            "at_max",
            "at_min",
            "rt_max",
            "rt_min",
            "slew_max",
        ),
        "port": (
            "name",
            "dir",
            "net",
            "is_clock",
            "is_ideal",
            "case_val",
            "at_max",
            "at_min",
            "slew_max",
        ),
        "net": ("name",),
        "clk": ("name",),
        "cell_def": ("name",),
    }
    rows: list[tuple[str, str]] = [("kind", kind), ("id", str(oid))]
    nl = session.db.netlist
    if kind == "net" and 0 <= oid < nl.num_nets:
        nflags = int(nl.net_flags[oid])
        fan_pins = nl.net_loads_csr.row_len(oid)
        rows.append(("name", _get_obj_name(session, kind, oid)))
        rows.append(("load_count", str(fan_pins)))
        rows.append(("is_clock", str(int(bool(nflags & int(NetFlags.CLOCK))))))
        rows.append(("is_ideal", str(int(bool(nflags & int(NetFlags.IDEAL))))))
        return rows
    for prop in props_by_kind.get(kind, ("name",)):
        val = _get_obj_prop(session, kind, oid, prop)
        if isinstance(val, float):
            text = "-" if not math.isfinite(val) else f"{val:.4g}"
        else:
            text = "" if val is None else str(val)
        rows.append((prop, text))
    return rows


def _classify_gate_symbol(
    ref_name: str,
    in_pin: str = "",
    out_pin: str = "",
    *,
    is_seq: bool = False,
    is_port: bool = False,
) -> dict[str, Any]:
    """Classify a standard-cell ref name into an IEEE/MIL-STD logic gate symbol."""
    if is_port:
        return {"kind": "port", "groups": (1,), "inv_out": False, "inv_in": False}
    raw = ref_name.upper()
    if is_seq or raw.startswith(("DFF", "SDFF", "DFC", "DFN", "DFQ", "EDFF", "FF", "TLAT", "LAT")):
        return {
            "kind": "dff",
            "groups": (1,),
            "inv_out": out_pin.upper() in ("QN", "Q_N", "QB"),
            "inv_in": False,
            "has_async_rst": ("R" in raw and ("RH" in raw or "RN" in raw or "DFC" in raw)),
        }
    # Strip common PDK drive/Vt suffixes (e.g. X1, XL, XP, D1, BWP..., HVT, LVT).
    stem = re.sub(r"(?:BWP\w*|HVT|LVT|SVT|ULVT|X\d+|XL|XP|XM|D\d+P?\d*)$", "", raw)
    stem = re.sub(r"^(?:CK|CLK|H|L)", "", stem)
    inv_in = bool(re.search(r"N\d*$", in_pin.upper())) or (
        "B" in stem[3:] if len(stem) > 3 else False
    )

    m_comp = re.match(r"^(AOI|AO|OAI|OA)(\d+)(B*)$", stem)
    if m_comp:
        fam, digits_s, b_suf = m_comp.group(1), m_comp.group(2), m_comp.group(3)
        groups = tuple(max(1, int(ch)) for ch in digits_s[:3])
        return {
            "kind": fam.lower(),
            "groups": groups,
            "inv_out": fam.endswith("I"),
            "inv_in": bool(b_suf) or inv_in,
            "b_count": len(b_suf),
        }
    if stem.startswith("AOI"):
        m_g = re.findall(r"\d", stem[3:])
        return {
            "kind": "aoi",
            "groups": tuple(max(1, int(d)) for d in m_g[:3]) or (2, 1),
            "inv_out": True,
            "inv_in": "B" in stem[3:] or inv_in,
            "b_count": stem[3:].count("B"),
        }
    if stem.startswith("OAI"):
        m_g = re.findall(r"\d", stem[3:])
        return {
            "kind": "oai",
            "groups": tuple(max(1, int(d)) for d in m_g[:3]) or (2, 1),
            "inv_out": True,
            "inv_in": "B" in stem[3:] or inv_in,
            "b_count": stem[3:].count("B"),
        }
    if stem.startswith(("NAND", "ND")):
        m = re.match(r"^(?:NAND|ND)(\d*)", stem)
        nin = int(m.group(1)) if (m and m.group(1)) else 2
        return {"kind": "nand", "groups": (max(2, min(4, nin)),), "inv_out": True, "inv_in": inv_in}
    if stem.startswith(("AND", "AN")):
        m = re.match(r"^(?:AND|AN)(\d*)", stem)
        nin = int(m.group(1)) if (m and m.group(1)) else 2
        return {"kind": "and", "groups": (max(2, min(4, nin)),), "inv_out": False, "inv_in": inv_in}
    if stem.startswith(("XNOR", "XNR")):
        return {"kind": "xnor", "groups": (2,), "inv_out": True, "inv_in": inv_in}
    if stem.startswith(("XOR", "XR")):
        return {"kind": "xor", "groups": (2,), "inv_out": False, "inv_in": inv_in}
    if stem.startswith(("NOR", "NR")):
        m = re.match(r"^(?:NOR|NR)(\d*)", stem)
        nin = int(m.group(1)) if (m and m.group(1)) else 2
        return {"kind": "nor", "groups": (max(2, min(4, nin)),), "inv_out": True, "inv_in": inv_in}
    if stem.startswith("OR"):
        m = re.match(r"^OR(\d*)", stem)
        nin = int(m.group(1)) if (m and m.group(1)) else 2
        return {"kind": "or", "groups": (max(2, min(4, nin)),), "inv_out": False, "inv_in": inv_in}
    if stem.startswith(("INV", "IV", "NOT")):
        return {"kind": "inv", "groups": (1,), "inv_out": True, "inv_in": False}
    if stem.startswith(("BUF", "BF", "DLY", "DEL")):
        return {"kind": "buf", "groups": (1,), "inv_out": False, "inv_in": False}
    if stem.startswith(("MXI", "MUXI")):
        return {"kind": "mux", "groups": (2,), "inv_out": True, "inv_in": False}
    if stem.startswith(("MX", "MUX")):
        return {"kind": "mux", "groups": (2,), "inv_out": False, "inv_in": False}
    return {"kind": "box", "groups": (1,), "inv_out": False, "inv_in": inv_in}


def _dist_point_to_segment(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    """Return Euclidean distance from point (px, py) to segment [(x0, y0), (x1, y1)]."""
    dx = x1 - x0
    dy = y1 - y0
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _or_back_offset(u: float, body_w: float) -> float:
    """Exact horizontal concave back curve offset for OR/NOR/XOR gates at u in [0, 1]."""
    return body_w * 0.24 * math.sin(math.pi * max(0.0, min(1.0, u)))


def _split_compound_pins(
    in_pins: list[dict[str, Any]], raw_groups: tuple[int, ...]
) -> tuple[list[list[dict[str, Any]]], tuple[int, ...]]:
    """Group real input pins to match compound gate sub-gates (e.g. AOI2BB1 -> [2, 1])."""
    n_in = len(in_pins)
    if n_in <= 0:
        return [[]], (1,)
    if sum(raw_groups) == n_in:
        grp_lists: list[list[dict[str, Any]]] = []
        cur = 0
        for g in raw_groups:
            grp_lists.append(in_pins[cur : cur + g])
            cur += g
        return grp_lists, raw_groups
    # Group by letter prefix (A*, B*, C*) when Liberty pin names reveal real grouping.
    by_letter: dict[str, list[dict[str, Any]]] = {}
    for p in in_pins:
        key = p["short"][0].upper() if p["short"] else "A"
        by_letter.setdefault(key, []).append(p)
    if len(by_letter) >= 2:
        grp_lists = [by_letter[k] for k in sorted(by_letter)]
        return grp_lists, tuple(len(g) for g in grp_lists)
    return [in_pins], (n_in,)


def _order_inst_pins(
    inst_pins: list[dict[str, Any]], kind: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition real instance pins into (left_inputs, aux_bottom_pins, right_outputs)."""
    outs = [p for p in inst_pins if p["dir"] in ("out", "inout")]
    ins = [p for p in inst_pins if p["dir"] == "in"]
    aux: list[dict[str, Any]] = []
    if kind == "dff":
        async_names = {"RN", "SN", "RST", "RSTN", "SET", "SETN", "CLR", "CLRN", "PRE", "PREN",
                       "CDN", "SDN"}
        left_ins: list[dict[str, Any]] = []
        for p in ins:
            if p["short"].upper() in async_names:
                aux.append(p)
            else:
                left_ins.append(p)
        def _dff_rank(p: dict[str, Any]) -> tuple[int, str]:
            u = p["short"].upper()
            order = {"D": 0, "SI": 1, "SE": 2, "EN": 2, "E": 2, "CK": 3, "CP": 3, "CLK": 3}
            return (order.get(u, 2), u)
        left_ins.sort(key=_dff_rank)
        aux.sort(key=lambda p: p["short"])
    elif kind == "mux":
        sel_names = {"S", "S0", "S1", "SEL", "S0N"}
        left_ins = [p for p in ins if p["short"].upper() not in sel_names]
        aux = [p for p in ins if p["short"].upper() in sel_names]
        left_ins.sort(key=lambda p: p["short"])
    else:
        left_ins = sorted(ins, key=lambda p: p["short"])
    outs.sort(key=lambda p: p["short"])
    return left_ins, aux, outs


def _gui_schematic_scene(path_data: dict[str, Any] | None) -> dict[str, Any]:
    """Build wrapped Manhattan gate-level schematic geometry with exact pin anchors."""
    if not path_data or not path_data.get("stages"):
        return {"nodes": [], "edges": [], "width": 800.0, "height": 420.0}

    # Collapse consecutive pins belonging to the same instance into one gate node.
    nodes: list[dict[str, Any]] = []
    for sg in path_data["stages"]:
        inst_id = int(sg["inst_id"])
        is_port = bool(sg["is_port"])
        can_merge = (
            bool(nodes)
            and not is_port
            and not nodes[-1]["is_port"]
            and inst_id != INVALID_ID
            and inst_id == nodes[-1]["inst_id"]
        )
        short_pin = str(sg["pin_name"]).rsplit("/", 1)[-1]
        if can_merge:
            node = nodes[-1]
            node["out_pin"] = short_pin
            node["out_pin_id"] = int(sg["pin_id"])
            node["out_net_id"] = int(sg["net_id"])
            node["out_net_short"] = str(sg.get("net_short", ""))
            node["out_net_name"] = str(sg.get("net_name", ""))
            node["out_edge"] = str(sg["edge"])
            node["out_arr_ps"] = float(sg["arr_ps"])
            node["out_slew_ps"] = float(sg["slew_ps"])
            node["cell_delay_ps"] = float(sg["incr_ps"])
            node["is_clk"] = node["is_clk"] or bool(sg["is_clk"])
        else:
            inst_name = str(sg["inst_name"]) or str(sg["pin_name"])
            is_seq = bool(sg["is_seq"])
            sym = _classify_gate_symbol(
                str(sg["ref_name"]), short_pin, short_pin,
                is_seq=is_seq, is_port=is_port,
            )
            nodes.append(
                {
                    "idx": len(nodes),
                    "inst_id": inst_id,
                    "inst_name": inst_name,
                    "short_name": inst_name.rsplit("/", 1)[-1],
                    "ref_name": str(sg["ref_name"]),
                    "is_port": is_port,
                    "is_seq": is_seq,
                    "is_clk": bool(sg["is_clk"]),
                    "in_pin": short_pin,
                    "out_pin": short_pin,
                    "in_pin_id": int(sg["pin_id"]),
                    "out_pin_id": int(sg["pin_id"]),
                    "out_net_id": int(sg["net_id"]),
                    "out_net_short": str(sg.get("net_short", "")),
                    "out_net_name": str(sg.get("net_name", "")),
                    "in_edge": str(sg["edge"]),
                    "out_edge": str(sg["edge"]),
                    "in_arr_ps": float(sg["arr_ps"]),
                    "out_arr_ps": float(sg["arr_ps"]),
                    "out_slew_ps": float(sg["slew_ps"]),
                    "cell_delay_ps": 0.0,
                    "net_delay_ps": float(sg["incr_ps"]) if nodes else 0.0,
                    "inst_pins": list(sg.get("inst_pins") or ()),
                    "sym": sym,
                }
            )

    # Compute exact box sizes & pin anchor maps before routing edges!
    cols = len(nodes) if len(nodes) <= 8 else 7
    stub = 22.0
    slot_w = 148.0
    gap_x, gap_y = 92.0, 92.0
    margin_x, margin_y = 56.0, 62.0

    # Compute uniform max height per row so gates line up crisply like fc_shell!
    node_dims: list[tuple[float, float, list[dict[str, Any]], list[dict[str, Any]],
                          list[dict[str, Any]]]] = []
    for node in nodes:
        sym = node["sym"]
        kind = sym["kind"]
        inst_pins = node["inst_pins"]
        if node["is_port"]:
            node_dims.append((86.0, 28.0, [], [], []))
            continue
        if inst_pins:
            left_ins, aux_pins, outs = _order_inst_pins(inst_pins, kind)
        else:
            # Fallback strictly for minimal synthetic dicts without inst_pins
            left_ins = [{"id": node["in_pin_id"], "name": node["in_pin"],
                         "short": node["in_pin"], "dir": "in", "net_id": INVALID_ID,
                         "net_name": "", "net_short": "", "is_clk": False,
                         "is_inv": bool(sym.get("inv_in"))}]
            aux_pins = []
            outs = [{"id": node["out_pin_id"], "name": node["out_pin"],
                     "short": node["out_pin"], "dir": "out", "net_id": node["out_net_id"],
                     "net_name": node["out_net_name"], "net_short": node["out_net_short"],
                     "is_clk": False, "is_inv": bool(sym.get("inv_out"))}]
        n_left = max(1, len(left_ins))
        if kind in ("aoi", "ao", "oai", "oa"):
            h = max(86.0, 28.0 + 22.0 * n_left)
            w = 146.0
        elif kind == "dff":
            h = max(70.0, 18.0 * n_left + 16.0)
            w = 136.0
        elif kind in ("inv", "buf"):
            h = 46.0
            w = 96.0
        else:
            h = max(56.0, 20.0 + 16.0 * n_left)
            w = 114.0 if n_left <= 2 else 124.0
        node_dims.append((w, h, left_ins, aux_pins, outs))

    num_rows = (len(nodes) + cols - 1) // cols
    row_heights = [0.0] * num_rows
    for idx, (_w, h, _l, _a, _o) in enumerate(node_dims):
        r = idx // cols
        row_heights[r] = max(row_heights[r], h)
    row_y: list[float] = []
    cur_y = margin_y
    for rh in row_heights:
        row_y.append(cur_y)
        cur_y += rh + gap_y

    for idx, node in enumerate(nodes):
        row = idx // cols
        col = idx % cols
        w, h, left_ins, aux_pins, outs = node_dims[idx]
        x = margin_x + col * (slot_w + gap_x) + (slot_w - w) * 0.5
        y = row_y[row] + (row_heights[row] - h) * 0.5
        node["row"] = row
        node["col"] = col
        node["x"] = x
        node["y"] = y
        node["w"] = w
        node["h"] = h
        node["cx"] = x + w * 0.5
        node["cy"] = y + h * 0.5
        node["stub"] = stub
        node["left_ins"] = left_ins
        node["aux_pins"] = aux_pins
        node["out_pins"] = outs
        node["total_pin_count"] = len(left_ins) + len(aux_pins) + len(outs)

        # Build exact pin anchor dictionary in world coordinates!
        anchors: dict[str, dict[str, Any]] = {}
        kind = node["sym"]["kind"]
        if node["is_port"]:
            anchors[node["in_pin"]] = {
                "x": x, "y": y + h * 0.5, "side": "left", "dir": "in",
                "id": node["in_pin_id"], "short": node["in_pin"],
                "name": node["inst_name"], "net_id": node["out_net_id"],
                "net_short": node["out_net_short"], "is_inv": False,
                "is_clk": node["is_clk"], "arr_ps": node["in_arr_ps"],
            }
            anchors[node["out_pin"]] = {
                "x": x + w, "y": y + h * 0.5, "side": "right", "dir": "out",
                "id": node["out_pin_id"], "short": node["out_pin"],
                "name": node["inst_name"], "net_id": node["out_net_id"],
                "net_short": node["out_net_short"], "is_inv": False,
                "is_clk": node["is_clk"], "arr_ps": node["out_arr_ps"],
            }
            node["pin_anchors"] = anchors
            continue

        # Left input pin Y positions match EXACT sub-gate geometry!
        if kind in ("aoi", "ao", "oai", "oa"):
            grp_lists, grp_sizes = _split_compound_pins(left_ins, node["sym"]["groups"])
            node["sym"]["groups"] = grp_sizes
            node["compound_groups"] = grp_lists
            n_grp = len(grp_lists)
            slot_h = (h * 0.90) / max(1, n_grp)
            for gi, gpins in enumerate(grp_lists):
                gy0 = y + h * 0.05 + gi * slot_h + 2.0
                gy1 = gy0 + slot_h - 4.0
                g_len = len(gpins)
                for k, p in enumerate(gpins):
                    py = (
                        (gy0 + gy1) * 0.5
                        if g_len == 1
                        else gy0 + (gy1 - gy0) * (0.28 + 0.44 * k / (g_len - 1))
                    )
                    anchors[p["short"]] = {
                        "x": x, "y": py, "side": "left", "dir": "in",
                        "id": p["id"], "short": p["short"], "name": p["name"],
                        "net_id": p["net_id"], "net_short": p["net_short"],
                        "is_inv": bool(p["is_inv"]), "is_clk": bool(p["is_clk"]),
                        "arr_ps": node["in_arr_ps"] if p["short"] == node["in_pin"] else math.nan,
                        "is_path": p["short"] == node["in_pin"],
                    }
        else:
            n_l = len(left_ins)
            for k, p in enumerate(left_ins):
                py = (
                    y + h * 0.5
                    if n_l == 1
                    else y + h * (0.19 + 0.62 * k / (n_l - 1))
                )
                anchors[p["short"]] = {
                    "x": x, "y": py, "side": "left", "dir": "in",
                    "id": p["id"], "short": p["short"], "name": p["name"],
                    "net_id": p["net_id"], "net_short": p["net_short"],
                    "is_inv": bool(p["is_inv"]), "is_clk": bool(p["is_clk"]),
                    "arr_ps": node["in_arr_ps"] if p["short"] == node["in_pin"] else math.nan,
                    "is_path": p["short"] == node["in_pin"],
                }

        # Auxiliary pins (e.g. DFF RN/SN or MUX S) along bottom edge
        n_a = len(aux_pins)
        for k, p in enumerate(aux_pins):
            px = x + stub + (w - 2.0 * stub) * ((k + 1) / (n_a + 1))
            anchors[p["short"]] = {
                "x": px, "y": y + h + 8.0, "side": "bottom", "dir": "in",
                "id": p["id"], "short": p["short"], "name": p["name"],
                "net_id": p["net_id"], "net_short": p["net_short"],
                "is_inv": bool(p["is_inv"]), "is_clk": bool(p["is_clk"]),
                "arr_ps": node["in_arr_ps"] if p["short"] == node["in_pin"] else math.nan,
                "is_path": p["short"] == node["in_pin"],
            }

        # Output pins on right edge
        n_o = len(outs)
        for k, p in enumerate(outs):
            py = (
                y + h * 0.5
                if n_o == 1
                else y + h * (0.28 + 0.44 * k / (n_o - 1))
            )
            anchors[p["short"]] = {
                "x": x + w, "y": py, "side": "right", "dir": "out",
                "id": p["id"], "short": p["short"], "name": p["name"],
                "net_id": p["net_id"], "net_short": p["net_short"],
                "is_inv": bool(p["is_inv"]), "is_clk": bool(p["is_clk"]),
                "arr_ps": node["out_arr_ps"] if p["short"] == node["out_pin"] else math.nan,
                "is_path": p["short"] == node["out_pin"],
            }
        node["pin_anchors"] = anchors

    # Route exact pin-to-pin orthogonal Manhattan edges!
    edges: list[dict[str, Any]] = []
    for i in range(len(nodes) - 1):
        a = nodes[i]
        b = nodes[i + 1]
        pa = a["pin_anchors"].get(a["out_pin"])
        pb = b["pin_anchors"].get(b["in_pin"])
        x0, y0 = (pa["x"], pa["y"]) if pa else (a["x"] + a["w"], a["cy"])
        x1, y1 = (pb["x"], pb["y"]) if pb else (b["x"], b["cy"])
        if a["row"] == b["row"]:
            if abs(y0 - y1) < 1.0:
                pts = [(x0, y0), (x1, y1)]
            else:
                mx = (x0 + x1) * 0.5
                pts = [(x0, y0), (mx, y0), (mx, y1), (x1, y1)]
        else:
            mid_y = row_y[a["row"]] + row_heights[a["row"]] + gap_y * 0.56
            pts = [
                (x0, y0),
                (x0 + 24.0, y0),
                (x0 + 24.0, mid_y),
                (x1 - 24.0, mid_y),
                (x1 - 24.0, y1),
                (x1, y1),
            ]
        net_label = a["out_net_short"] or (pa["net_short"] if pa else "")
        edges.append(
            {
                "src_idx": i,
                "dst_idx": i + 1,
                "net_id": a["out_net_id"],
                "net_name": a["out_net_name"] or net_label,
                "net_short": net_label,
                "delay_ps": b["net_delay_ps"],
                "edge": b["in_edge"],
                "is_clk": bool(a["is_clk"] or b["is_clk"]),
                "pts": pts,
                "src_pin": a["out_pin"],
                "dst_pin": b["in_pin"],
            }
        )

    total_w = margin_x * 2 + cols * slot_w + max(0, cols - 1) * gap_x
    total_h = cur_y + margin_y * 0.5
    return {"nodes": nodes, "edges": edges, "width": total_w, "height": total_h}


def _gui_layout_scene(
    session: ShellSession, path_data: dict[str, Any] | None = None, max_cells: int = 4000
) -> dict[str, Any]:
    """Build physical floorplan/placement/LEF-macro/GDSII geometry for the black layout canvas."""
    db = session.db
    phy = db.physical
    nl = db.netlist
    lib = db.lib
    ov = session._layout_overlay
    def_ov = ov.get("def")
    lef_ov = ov.get("lef")
    gds_ov = ov.get("gds")

    layer_entries: list[tuple[str, str, int]] = []

    if gds_ov is not None and (gds_ov.get("shapes") or gds_ov.get("sref_boxes")):
        for idx, lk in enumerate(gds_ov["layers"]):
            cnt = gds_ov["layer_counts"].get(lk, 0)
            col = "#00C853" if lk == "SREF_CELLS" else _layer_color_for(lk, idx)
            layer_entries.append((lk, col, cnt))
        die = gds_ov["die_box"]
        pad = max(1.0, (die[2] - die[0]) * 0.03)
        return {
            "has_layout": True,
            "source": "gds",
            "top_struct": gds_ov.get("top_struct", ""),
            "die": die,
            "view_box": (die[0] - pad, die[1] - pad, die[2] + pad, die[3] + pad),
            "rows": [],
            "blockages": [],
            "cells": [],
            "def_comps": [],
            "def_pins": [],
            "tracks": [],
            "lef_macros": [],
            "gds_shapes": gds_ov["shapes"],
            "gds_srefs": gds_ov.get("sref_boxes", []),
            "flightline": [],
            "layer_entries": layer_entries,
            "obj_counts": {
                "die": 1,
                "cells": len(gds_ov.get("sref_boxes", [])),
                "nets": len(gds_ov["shapes"]),
            },
        }

    die = phy.die_box or (def_ov["die_box"] if def_ov else None)
    has_def_ov = def_ov is not None and (
        bool(def_ov["rows"]) or bool(def_ov["comps"]) or bool(def_ov["pins"])
    )
    has_db_phy = phy.die_box is not None or phy.num_placements > 0

    if not has_db_phy and not has_def_ov:
        if lef_ov is not None and lef_ov.get("macros"):
            macros = lef_ov["macros"]
            cols = max(10, int(math.sqrt(len(macros)) * 1.45))
            mboxes = []
            cur_x, cur_y, row_h = 0.0, 0.0, 0.0
            max_x = 0.0
            for i, m in enumerate(macros):
                if i > 0 and i % cols == 0:
                    cur_x = 0.0
                    cur_y += row_h + 2.8
                    row_h = 0.0
                mw, mh = float(m["w"]), float(m["h"])
                mboxes.append(
                    (m["name"], cur_x, cur_y, cur_x + mw, cur_y + mh,
                     m["pins"], m.get("pin_shapes", []), m.get("obs_shapes", []))
                )
                cur_x += mw + 1.8
                row_h = max(row_h, mh)
                max_x = max(max_x, cur_x)
            for idx, lk in enumerate(lef_ov.get("layers", [])):
                layer_entries.append((lk, _layer_color_for(lk, idx), 0))
            vbx = (-2.0, -2.0, max_x + 2.0, cur_y + row_h + 4.0)
            return {
                "has_layout": True,
                "source": "lef",
                "die": vbx,
                "view_box": vbx,
                "rows": [],
                "blockages": [],
                "cells": [],
                "lef_macros": mboxes,
                "def_comps": [],
                "def_pins": [],
                "tracks": [],
                "gds_shapes": [],
                "gds_srefs": [],
                "flightline": [],
                "layer_entries": layer_entries,
                "obj_counts": {
                    "cells": len(mboxes),
                    "ports": sum(m[5] for m in mboxes),
                    "blockages": sum(len(m[7]) for m in mboxes),
                },
            }
        return {
            "has_layout": False, "source": "none", "die": None,
            "view_box": (0.0, 0.0, 800.0, 420.0),
            "rows": [], "blockages": [], "cells": [], "layer_entries": [], "obj_counts": {},
        }

    rows = []
    if phy.num_rows > 0:
        for r in range(min(phy.num_rows, 500)):
            x0 = float(phy.row_x0[r])
            y0 = float(phy.row_y[r])
            ns = int(phy.row_num_sites[r])
            w = float(phy.row_site_w[r]) * float(ns)
            h = max(0.5, float(phy.row_site_h[r]))
            rows.append((x0, y0, x0 + w, y0 + h, ns))
    elif def_ov:
        rows = [(r[0], r[1], r[2], r[3], 1) for r in def_ov["rows"][:500]]

    blockages = [
        (
            float(phy.blockage_x0[b]), float(phy.blockage_y0[b]),
            float(phy.blockage_x1[b]), float(phy.blockage_y1[b]),
        )
        for b in range(min(phy.num_blockages, 500))
    ]
    spare_set = {
        int(phy.spare_pool_ids[i])
        for i in range(len(phy.spare_pool_ids))
        if int(phy.spare_pool_ids[i]) != INVALID_ID
    }
    row_h = float(phy.row_site_h[0]) if phy.num_rows > 0 else 1.71
    site_w = float(phy.row_site_w[0]) if phy.num_rows > 0 else 0.4
    cells = []
    inst_xy: dict[int, tuple[float, float]] = {}
    min_x, min_y = math.inf, math.inf
    max_x, max_y = -math.inf, -math.inf

    for pidx in range(min(phy.num_placements, max_cells)):
        if int(phy.inst_alive[pidx]) == 0:
            continue
        iid = int(phy.inst_id[pidx])
        if iid == INVALID_ID or iid >= nl.num_insts or int(nl.inst_alive[iid]) == 0:
            continue
        x = float(phy.inst_x[pidx])
        y = float(phy.inst_y[pidx])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        cid = int(nl.inst_lib_cell_id[iid])
        area = float(lib.cell_area[cid]) if cid != INVALID_ID and cid < lib.num_cells else 0.0
        cw = max(site_w, area / row_h) if (area > 0.0 and row_h > 0.0) else site_w * 3.0
        ch = row_h if row_h > 0.0 else 1.71
        iflags = int(nl.inst_flags[iid])
        is_seq = bool(iflags & int(InstFlags.SEQ))
        is_spare = iid in spare_set or bool(iflags & int(InstFlags.SPARE))
        cells.append((iid, x, y, x + cw, y + ch, is_seq, is_spare))
        inst_xy[iid] = (x + cw * 0.5, y + ch * 0.5)
        min_x, min_y = min(min_x, x), min(min_y, y)
        max_x, max_y = max(max_x, x + cw), max(max_y, y + ch)

    def_comps = def_ov["comps"][:max_cells] if (def_ov and not cells) else []
    def_pins = def_ov["pins"] if def_ov else []
    tracks = def_ov["tracks"] if def_ov else []
    for c in def_comps:
        min_x, min_y = min(min_x, c["x0"]), min(min_y, c["y0"])
        max_x, max_y = max(max_x, c["x1"]), max(max_y, c["y1"])
    if die is not None:
        min_x, min_y = min(min_x, die[0]), min(min_y, die[1])
        max_x, max_y = max(max_x, die[2]), max(max_y, die[3])
    if math.isfinite(min_x):
        pad = max(2.0, (max_x - min_x) * 0.03)
        view_box = (min_x - pad, min_y - pad, max_x + pad, max_y + pad)
    else:
        view_box = die or (0.0, 0.0, 100.0, 100.0)

    if def_ov:
        for idx, lk in enumerate(def_ov.get("layers", [])):
            cnt = sum(1 for pt in def_pins if pt["layer"] == lk) + sum(
                1 for tr in tracks if tr["layer"] == lk
            )
            layer_entries.append((lk, _layer_color_for(lk, idx), cnt))

    flightline: list[tuple[float, float]] = []
    if path_data:
        seen_iid: set[int] = set()
        for sg in path_data.get("stages", ()):
            iid = int(sg["inst_id"])
            if iid in inst_xy and iid not in seen_iid:
                seen_iid.add(iid)
                flightline.append(inst_xy[iid])

    n_seq = sum(1 for c in def_comps if c["is_seq"]) + sum(1 for c in cells if c[5])
    n_std = sum(1 for c in def_comps if not c["is_seq"]) + sum(1 for c in cells if not c[5])
    return {
        "has_layout": True,
        "source": "def",
        "die": die or view_box,
        "view_box": view_box,
        "rows": rows,
        "blockages": blockages,
        "cells": cells,
        "def_comps": def_comps,
        "def_pins": def_pins,
        "tracks": tracks,
        "lef_macros": [],
        "gds_shapes": [],
        "gds_srefs": [],
        "flightline": flightline,
        "layer_entries": layer_entries,
        "obj_counts": {
            "die": 1,
            "rows": len(rows),
            "blockages": len(blockages),
            "cells": n_std,
            "seq": n_seq,
            "ports": len(def_pins),
            "nets": def_ov.get("net_count", 0) if def_ov else 0,
        },
    }


def _gui_histogram_bins(
    session: ShellSession, bound: str = "late", num_bins: int = 16
) -> dict[str, Any]:
    """Compute endpoint slack histogram bins for the black CAD timing view."""
    if session.tg_state is None:
        return {"bins": [], "min_ps": 0.0, "max_ps": 0.0, "count": 0}
    is_late = bound == "late"
    slacks = [
        float(ep.slack_setup_ps if is_late else ep.slack_hold_ps)
        for ep in session.tg_state.endpoints
        if not ep.is_false_path
        and math.isfinite(ep.slack_setup_ps if is_late else ep.slack_hold_ps)
    ]
    if not slacks:
        return {"bins": [], "min_ps": 0.0, "max_ps": 0.0, "count": 0}
    lo, hi = min(slacks), max(slacks)
    if lo == hi:
        lo -= 10.0
        hi += 10.0
    n = max(4, min(32, int(num_bins)))
    step = (hi - lo) / n
    counts = [0] * n
    for sv in slacks:
        idx = min(n - 1, max(0, int((sv - lo) / step)))
        counts[idx] += 1
    bins = [
        {
            "lo_ps": lo + i * step,
            "hi_ps": lo + (i + 1) * step,
            "count": counts[i],
            "failing": (lo + (i + 1) * step) < 0.0,
        }
        for i in range(n)
    ]
    return {"bins": bins, "min_ps": lo, "max_ps": hi, "count": len(slacks)}


def _build_eda_icons(tk_mod: Any) -> dict[str, Any]:
    """Generate crisp 16x16 industrial toolbar icons (green / white / black)."""
    pal = {
        ".": None,
        "k": "#111611",
        "g": "#0E6F3A",
        "b": "#22C55E",
        "l": "#D4EBE0",
        "w": "#FFFFFF",
        "s": "#5B695B",
    }
    patterns: dict[str, tuple[str, ...]] = {
        "open_lib": (
            "................",
            "..kkkkkkkkkk....",
            ".kwwwwwwwwwwk...",
            ".kwggggggggwk...",
            ".kwwwwwwwwwwk...",
            ".kwkkkkkkkkwk...",
            ".kwwwwwwwwwwk...",
            ".kwggggggggwk...",
            ".kwwwwwwwwwwk...",
            ".kwkkkkkkkkwk...",
            ".kwwwwwwwwwwk...",
            ".kggggggggggk...",
            "..kkkkkkkkkk....",
            "................",
            "................",
            "................",
        ),
        "open_netlist": (
            "................",
            "....kkkkkkk.....",
            "....kwwwwwkk....",
            ".kkkkwggwwwkk...",
            "....kwggggwwkk..",
            "....kwggggwwwkkk",
            "....kwggggwwkk..",
            ".kkkkwggwwwkk...",
            "....kwwwwwkk....",
            "....kkkkkkk.....",
            "................",
            "....s..s..s.....",
            "...ggggggggg....",
            "................",
            "................",
            "................",
        ),
        "open_sdc": (
            "................",
            "................",
            "..gggg...gggg...",
            "..g..g...g..g...",
            "..g..g...g..g...",
            "..g..g...g..g...",
            "..g..ggggg..ggg.",
            "................",
            ".kkkkkkkkkkkkkk.",
            "...s...s...s....",
            "..kk...kk..kk...",
            "...s...s...s....",
            "................",
            "................",
            "................",
            "................",
        ),
        "bind": (
            "................",
            "................",
            "..kkkkk.........",
            ".klllllkk.......",
            ".kllk..kggggg...",
            ".klllllkgbbbgk..",
            "..kkkkk.kg.bgk..",
            "........kggggk..",
            ".....kkkk..kkk..",
            "....kllllk......",
            "....kll..k......",
            "....kkkkkk......",
            "................",
            "................",
            "................",
            "................",
        ),
        "save": (
            "................",
            ".kkkkkkkkkkkk...",
            ".kggwwwwwggkwk..",
            ".kggwwgwwggkwwk.",
            ".kggwwwwwggkkkk.",
            ".kggggggggggggk.",
            ".kggggggggggggk.",
            ".kgkkkkkkkkkkgk.",
            ".kgkwwwwwwwwkgk.",
            ".kgkwggggggwkgk.",
            ".kgkwwwwwwwwkgk.",
            ".kgkwggggggwkgk.",
            ".kgkwwwwwwwwkgk.",
            ".kkkkkkkkkkkkkk.",
            "................",
            "................",
        ),
        "sta": (
            "................",
            "...k............",
            "...kk...........",
            "...kgk..........",
            "...kggk.........",
            "...kggbk........",
            "...kggbbk.......",
            "...kggbbbk......",
            "...kggbbk.......",
            "...kggbk........",
            "...kggk.........",
            "...kgk..........",
            "...kk...........",
            "...k............",
            "................",
            "................",
        ),
        "drc": (
            "................",
            "..kkkkkkkkkkkk..",
            ".kggggggggggggk.",
            ".kgwwwwwwwwwwgk.",
            ".kgwwkkkkkkwwgk.",
            ".kgwwkggggkwwgk.",
            ".kgwwkggggkwwgk.",
            ".kgwwkggggkwwgk.",
            "..kgwkggggkwgk..",
            "..kgwkkkkkkwgk..",
            "...kgwwwwwwgk...",
            "....kgwwwwgk....",
            ".....kggggk.....",
            "......kkkk......",
            "................",
            "................",
        ),
        "zoom_in": (
            "................",
            "...kkkkk........",
            "..kwwwwwk.......",
            ".kwwkgwwwk......",
            ".kwwkgwwwk......",
            ".kwkgggkwk......",
            ".kwwkgwwwk......",
            ".kwwkgwwwk......",
            "..kwwwwwk.......",
            "...kkkkkk.......",
            "........kk......",
            ".........kk.....",
            "..........kk....",
            "...........kk...",
            "................",
            "................",
        ),
        "zoom_out": (
            "................",
            "...kkkkk........",
            "..kwwwwwk.......",
            ".kwwwwwwwk......",
            ".kwwwwwwwk......",
            ".kwgggggwk......",
            ".kwwwwwwwk......",
            ".kwwwwwwwk......",
            "..kwwwwwk.......",
            "...kkkkkk.......",
            "........kk......",
            ".........kk.....",
            "..........kk....",
            "...........kk...",
            "................",
            "................",
        ),
        "fit": (
            "................",
            ".kkkkk....kkkkk.",
            ".k............k.",
            ".k..gggggggg..k.",
            ".k..gllllllg..k.",
            "....gllllllg....",
            "....gllggllg....",
            "....gllggllg....",
            "....gllllllg....",
            ".k..gllllllg..k.",
            ".k..gggggggg..k.",
            ".k............k.",
            ".kkkkk....kkkkk.",
            "................",
            "................",
            "................",
        ),
        "grid": (
            "................",
            "..k..k..k..k..k.",
            "................",
            "................",
            "..k..g..k..g..k.",
            "................",
            "................",
            "..k..k..g..k..k.",
            "................",
            "................",
            "..k..g..k..g..k.",
            "................",
            "................",
            "..k..k..k..k..k.",
            "................",
            "................",
        ),
        "schematic": (
            "................",
            "................",
            ".kkkk......kkkk.",
            ".kggkggggggkggk.",
            ".kggk......kggk.",
            ".kkkk..kk..kkkk.",
            ".......kgk......",
            ".....ggggg......",
            ".....g...kggk...",
            ".kkkkk...kbbk...",
            ".klllk...kbbk...",
            ".kkkkk...kkkk...",
            "................",
            "................",
            "................",
            "................",
        ),
        "layout": (
            "................",
            ".kkkkkkkkkkkkkk.",
            ".kgggggkwkbbbbk.",
            ".kgggggkwkbbbbk.",
            ".kgggggkwkkkkkk.",
            ".kkkkkkkkwkgllk.",
            ".klllkgggwkgllk.",
            ".klllkgggwkgllk.",
            ".kkkkkkkkwkkkkk.",
            ".kggggggggklllk.",
            ".kggggggggklllk.",
            ".kkkkkkkkkkkkkk.",
            "................",
            "................",
            "................",
            "................",
        ),
        "hist": (
            "................",
            ".k..............",
            ".k.......gg.....",
            ".k.......gg.....",
            ".k...gg..gg.....",
            ".k...gg..gg..bb.",
            ".k...gg..gg..bb.",
            ".k.kkgg..gg..bb.",
            ".k.kkgg..gg..bb.",
            ".k.kkgg..gg..bb.",
            ".k.kkgg..gg..bb.",
            ".k.kkgg..gg..bb.",
            ".kkkkkkkkkkkkkk.",
            "................",
            "................",
            "................",
        ),
        "select": (
            "................",
            "..k.............",
            "..kk............",
            "..kwk...........",
            "..kwwk..........",
            "..kwwwk.........",
            "..kwwwwk........",
            "..kwwwwwk.......",
            "..kwwwwwwk......",
            "..kwwwkkkkk.....",
            "..kwkgk.........",
            "..kk.kgk........",
            "..k...kgk.......",
            ".......kk.......",
            "................",
            "................",
        ),
        "pan": (
            "................",
            ".......kk.......",
            "......kggk......",
            ".....kggggk.....",
            ".......kk.......",
            "..k....kk....k..",
            ".kgkkkkkkkkkkgk.",
            ".kggggggggggggk.",
            ".kgkkkkkkkkkkgk.",
            "..k....kk....k..",
            ".......kk.......",
            ".....kggggk.....",
            "......kggk......",
            ".......kk.......",
            "................",
            "................",
        ),
        "clear": (
            "................",
            "................",
            "..kk........kk..",
            "..kkk......kkk..",
            "...kkk....kkk...",
            "....kkk..kkk....",
            ".....kkkkkk.....",
            "......kkkk......",
            ".....kkkkkk.....",
            "....kkk..kkk....",
            "...kkk....kkk...",
            "..kkk......kkk..",
            "..kk........kk..",
            "................",
            "................",
            "................",
        ),
        "refresh": (
            "................",
            ".....kkkkkk.....",
            "...kkggggggkk...",
            "..kgg......ggk..",
            "..kg...g....gk..",
            ".kgg...gg....k..",
            ".kg..ggggg......",
            ".kg....gg...kgk.",
            ".kgg...g....ggk.",
            "..kg.......ggg..",
            "..kgg.....ggg...",
            "...kkggggggkk...",
            ".....kkkkkk.....",
            "................",
            "................",
            "................",
        ),
        "fanin": (
            "................",
            ".gg.............",
            ".gg.ggggg.......",
            "....g...g.kkkk..",
            ".gg.g...g.kggk..",
            ".gg.g...g.kggk..",
            "....g...g.kggk..",
            ".gg.ggggg.kkkk..",
            ".gg.............",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
        ),
        "ruler": (
            "................",
            "................",
            ".kkkkkkkkkkkkkk.",
            ".kgwwgwwgwwgwwk.",
            ".kgwwkwwkwwkwwk.",
            ".kgwwkwwkwwkwwk.",
            ".kgwwwwwkwwwwwk.",
            ".kkkkkkkkkkkkkk.",
            "................",
            ".g..gggggggg..g.",
            ".gg.g..bb..g.gg.",
            ".g..gggggggg..g.",
            "................",
            "................",
            "................",
            "................",
        ),
        "zoom_box": (
            "................",
            ".kk.kk.kk.kk.k..",
            ".k...........k..",
            ".............k..",
            ".k..ggggg....k..",
            ".k..gwwwg....k..",
            "....gwgwg.......",
            ".k..gwwwg....k..",
            ".k..ggggg....k..",
            "...........k.k..",
            ".k..........kk..",
            ".kk.kk.kk.kk.k..",
            "................",
            "................",
            "................",
            "................",
        ),
        "fanout": (
            "................",
            ".............gg.",
            ".......ggggg.gg.",
            ".kkkk..g...g....",
            ".kggk..g...g.gg.",
            ".kggk..g...g.gg.",
            ".kggk..g...g....",
            ".kkkk..ggggg.gg.",
            ".............gg.",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
        ),
    }
    icons: dict[str, Any] = {}
    for name, rows in patterns.items():
        img = tk_mod.PhotoImage(width=16, height=16)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                color = pal[ch]
                if color is None:
                    img.transparency_set(x, y, True)
                else:
                    img.put(color, to=(x, y))
        icons[name] = img
    return icons


def _draw_and_body(
    canvas: Any, x0: float, y0: float, x1: float, y1: float,
    fill: str, outline: str, lw: int,
) -> None:
    """Draw exact IEEE AND body (flat back, straight rails, exact semicircular cap)."""
    h = max(4.0, y1 - y0)
    w = max(4.0, x1 - x0)
    r = min(h * 0.5, w * 0.58)
    xc = max(x0, x1 - r)
    cy = (y0 + y1) * 0.5
    pts = [x0, y0, xc, y0]
    for i in range(17):
        ang = -math.pi * 0.5 + (math.pi * i / 16.0)
        pts.extend((xc + math.cos(ang) * r, cy + math.sin(ang) * (h * 0.5)))
    pts.extend([x0, y1])
    canvas.create_polygon(*pts, fill=fill, outline=outline, width=lw, smooth=False)


def _draw_or_body(
    canvas: Any, x0: float, y0: float, x1: float, y1: float,
    fill: str, outline: str, lw: int, *, xor: bool = False,
) -> None:
    """Draw exact IEEE OR/XOR body with smooth cubic curves matching fc_shell."""
    h = max(4.0, y1 - y0)
    w = max(4.0, x1 - x0)
    ym = (y0 + y1) * 0.5
    pts: list[float] = [x0, y0]
    # Top cubic Bezier from (x0, y0) to tip (x1, ym)
    for i in range(1, 13):
        u = i / 12.0
        iu = 1.0 - u
        bx = (iu ** 3) * x0 + 3 * (iu ** 2) * u * (x0 + w * 0.55) + (
            3 * iu * (u ** 2) * (x0 + w * 0.88)
        ) + (u ** 3) * x1
        by = (iu ** 3) * y0 + 3 * (iu ** 2) * u * y0 + (
            3 * iu * (u ** 2) * (y0 + h * 0.22)
        ) + (u ** 3) * ym
        pts.extend((bx, by))
    # Bottom cubic Bezier from tip (x1, ym) to (x0, y1)
    for i in range(1, 13):
        u = i / 12.0
        iu = 1.0 - u
        bx = (iu ** 3) * x1 + 3 * (iu ** 2) * u * (x0 + w * 0.88) + (
            3 * iu * (u ** 2) * (x0 + w * 0.55)
        ) + (u ** 3) * x0
        by = (iu ** 3) * ym + 3 * (iu ** 2) * u * (y1 - h * 0.22) + (
            3 * iu * (u ** 2) * y1
        ) + (u ** 3) * y1
        pts.extend((bx, by))
    # Concave left arc back to (x0, y0)
    for i in range(1, 12):
        u = 1.0 - i / 12.0
        pts.extend((x0 + _or_back_offset(u, w), y0 + h * u))
    canvas.create_polygon(*pts, fill=fill, outline=outline, width=lw, smooth=False)
    if xor:
        gap = max(3.5, w * 0.14)
        xarc: list[float] = []
        for i in range(13):
            u = i / 12.0
            xarc.extend((x0 - gap + _or_back_offset(u, w), y0 + h * u))
        canvas.create_line(*xarc, fill=outline, width=lw)


def _draw_bubble(
    canvas: Any, cx: float, cy: float, r: float, outline: str, bg: str, lw: int,
) -> None:
    canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=bg, outline=outline, width=lw)


def _draw_gate_symbol(
    canvas: Any,
    sym: dict[str, Any],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill: str,
    outline: str,
    lw: int,
    t: dict[str, str],
    *,
    is_sel: bool,
    in_pin: str,
    out_pin: str,
    sc: float,
    f_mono_sm: Any,
    show_lbl: bool,
    node: dict[str, Any] | None = None,
    w2s: Callable[[float, float], tuple[float, float]] | None = None,
    pin_hit_out: list[dict[str, Any]] | None = None,
    hov_pin_id: int = INVALID_ID,
    sel_pin_id: int = INVALID_ID,
) -> None:
    """Render authentic IEEE/MIL-STD gates with EVERY real pin wired cleanly."""
    kind = sym["kind"]
    w = max(12.0, x1 - x0)
    h = max(12.0, y1 - y0)
    ym = (y0 + y1) * 0.5
    bub_r = max(2.6, min(4.2, h * 0.068))
    stub_px = max(10.0, (22.0 * sc) if w2s is not None else min(22.0, w * 0.17))
    stub_px = min(stub_px, w * 0.22)
    gx0 = x0 + stub_px
    gx1 = x1 - stub_px
    body_w = max(12.0, gx1 - gx0)
    inv_out = bool(sym.get("inv_out"))
    body_r = (gx1 - bub_r * 2.0) if inv_out else gx1
    active_col = t["layer_crit"] if is_sel else t["layer_net"]
    side_col = t["layer_cell"]
    dot_r = max(1.6, min(2.6, sc * 2.1))

    def _pin_screen(p: dict[str, Any], fallback_x: float, fallback_y: float) -> tuple[float, float]:
        if node is not None and w2s is not None:
            anc = node.get("pin_anchors", {}).get(p["short"])
            if anc is not None:
                return w2s(anc["x"], anc["y"])
        return fallback_x, fallback_y

    def _record_pin(p: dict[str, Any], px: float, py: float) -> None:
        if pin_hit_out is None:
            return
        is_hi = (p["id"] == hov_pin_id) or (p["id"] == sel_pin_id)
        if is_hi:
            canvas.create_rectangle(
                px - 4, py - 4, px + 4, py + 4,
                outline=t["layer_crit"], fill=t["layer_clk"], width=1,
            )
        else:
            canvas.create_oval(
                px - dot_r, py - dot_r, px + dot_r, py + dot_r,
                fill=t["layer_clk"] if p.get("is_path") else t["layer_net"],
                outline="",
            )
        pin_hit_out.append(
            {
                "x": px, "y": py, "id": p["id"], "short": p["short"],
                "name": p["name"], "dir": p["dir"],
                "net_short": p.get("net_short", ""),
                "net_id": p.get("net_id", INVALID_ID),
                "is_clk": p.get("is_clk", False),
            }
        )

    if kind == "port":
        tip = min(w * 0.28, 9.0 * min(1.3, sc))
        canvas.create_polygon(
            x0, y0, x1 - tip, y0, x1, ym, x1 - tip, y1, x0, y1,
            fill=fill, outline=outline, width=lw,
        )
        return

    left_ins = list(node.get("left_ins", ())) if node else []
    aux_pins = list(node.get("aux_pins", ())) if node else []
    out_pins = list(node.get("out_pins", ())) if node else []

    if kind in ("dff", "box"):
        canvas.create_rectangle(gx0, y0, gx1, y1, fill=fill, outline=outline, width=lw)
        for k, p in enumerate(left_ins):
            py_fb = y0 + h * (
                0.5 if len(left_ins) == 1 else (0.19 + 0.62 * k / (len(left_ins) - 1))
            )
            sx, sy = _pin_screen(p, x0, py_fb)
            col = active_col if p["short"] == in_pin else side_col
            if p.get("is_clk") and kind == "dff":
                sz = max(3.5, min(6.0, h * 0.085))
                canvas.create_polygon(
                    gx0, sy - sz, gx0 + sz * 1.35, sy, gx0, sy + sz,
                    fill="", outline=t["layer_clk"], width=1,
                )
            stop_x = (gx0 - bub_r * 2.0) if p.get("is_inv") else gx0
            canvas.create_line(sx, sy, stop_x, sy, fill=col, width=1)
            if p.get("is_inv"):
                _draw_bubble(canvas, gx0 - bub_r, sy, bub_r, outline, "#000000", 1)
            if show_lbl and sc >= 0.45:
                canvas.create_text(
                    gx0 + (8 if (p.get("is_clk") and kind == "dff") else 4),
                    sy, text=p["short"], fill=t["layer_delay"], font=f_mono_sm, anchor="w",
                )
            _record_pin(p, sx, sy)
        for k, p in enumerate(aux_pins):
            px_fb = gx0 + body_w * ((k + 1) / (len(aux_pins) + 1))
            sx, sy = _pin_screen(p, px_fb, y1 + 8.0)
            stop_y = (y1 + bub_r * 2.0) if p.get("is_inv") else y1
            canvas.create_line(sx, sy, sx, stop_y, fill=side_col, width=1)
            if p.get("is_inv"):
                _draw_bubble(canvas, sx, y1 + bub_r, bub_r * 0.9, outline, "#000000", 1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(
                    sx, y1 - 3, text=p["short"], fill=t["layer_delay"],
                    font=f_mono_sm, anchor="s",
                )
            _record_pin(p, sx, sy)
        for k, p in enumerate(out_pins):
            py_fb = y0 + h * (
                0.5 if len(out_pins) == 1 else (0.28 + 0.44 * k / (len(out_pins) - 1))
            )
            sx, sy = _pin_screen(p, x1, py_fb)
            col = active_col if p["short"] == out_pin else side_col
            start_x = (gx1 + bub_r * 2.0) if p.get("is_inv") else gx1
            canvas.create_line(start_x, sy, sx, sy, fill=col, width=1)
            if p.get("is_inv"):
                _draw_bubble(canvas, gx1 + bub_r, sy, bub_r, outline, "#000000", lw)
            if show_lbl and sc >= 0.45:
                canvas.create_text(
                    gx1 - 4, sy, text=p["short"], fill=t["layer_delay"],
                    font=f_mono_sm, anchor="e",
                )
            _record_pin(p, sx, sy)
        return

    # Combinational standard-cell IEEE/MIL-STD symbols with exact pin connections!
    if kind in ("inv", "buf"):
        canvas.create_polygon(
            gx0, y0 + h * 0.12, body_r, ym, gx0, y1 - h * 0.12,
            fill=fill, outline=outline, width=lw,
        )
        if inv_out:
            _draw_bubble(canvas, body_r + bub_r, ym, bub_r, outline, "#000000", lw)
        if left_ins:
            p = left_ins[0]
            sx, sy = _pin_screen(p, x0, ym)
            canvas.create_line(sx, sy, gx0, sy, fill=active_col, width=1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(sx + 2, sy - 7, text=p["short"], fill=t["layer_delay"],
                                   font=f_mono_sm, anchor="w")
            _record_pin(p, sx, sy)
        else:
            canvas.create_line(x0, ym, gx0, ym, fill=active_col, width=1)
        canvas.create_line(gx1, ym, x1, ym, fill=active_col, width=1)
        if out_pins:
            _record_pin(out_pins[0], x1, ym)
            if show_lbl and sc >= 0.48:
                canvas.create_text(x1 - 2, ym - 7, text=out_pins[0]["short"],
                                   fill=t["layer_delay"], font=f_mono_sm, anchor="e")
        return

    if kind in ("and", "nand"):
        _draw_and_body(canvas, gx0, y0 + h * 0.08, body_r, y1 - h * 0.08, fill, outline, lw)
        if inv_out:
            _draw_bubble(canvas, body_r + bub_r, ym, bub_r, outline, "#000000", lw)
        pins_draw = left_ins or [
            {"id": INVALID_ID, "short": in_pin, "name": in_pin, "dir": "in",
             "is_inv": bool(sym.get("inv_in"))}
        ]
        for k, p in enumerate(pins_draw):
            py_fb = y0 + h * (
                0.5 if len(pins_draw) == 1 else (0.19 + 0.62 * k / (len(pins_draw) - 1))
            )
            sx, sy = _pin_screen(p, x0, py_fb)
            col = active_col if p["short"] == in_pin else side_col
            stop_x = (gx0 - bub_r * 2.0) if p.get("is_inv") else gx0
            canvas.create_line(sx, sy, stop_x, sy, fill=col, width=1)
            if p.get("is_inv"):
                _draw_bubble(canvas, gx0 - bub_r, sy, bub_r, outline, "#000000", 1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(sx + 1, sy - 7, text=p["short"], fill=t["layer_delay"],
                                   font=f_mono_sm, anchor="w")
            _record_pin(p, sx, sy)
        canvas.create_line(gx1, ym, x1, ym, fill=active_col, width=1)
        if out_pins:
            _record_pin(out_pins[0], x1, ym)
            if show_lbl and sc >= 0.48:
                canvas.create_text(x1 - 1, ym - 7, text=out_pins[0]["short"],
                                   fill=t["layer_delay"], font=f_mono_sm, anchor="e")
        return

    if kind in ("or", "nor", "xor", "xnor"):
        is_xor = kind in ("xor", "xnor")
        xor_gap = max(3.5, body_w * 0.14) if is_xor else 0.0
        ox0 = gx0 + xor_gap
        ow = max(10.0, body_r - ox0)
        _draw_or_body(
            canvas, ox0, y0 + h * 0.08, body_r, y1 - h * 0.08, fill, outline, lw, xor=is_xor
        )
        if inv_out:
            _draw_bubble(canvas, body_r + bub_r, ym, bub_r, outline, "#000000", lw)
        pins_draw = left_ins or [
            {"id": INVALID_ID, "short": in_pin, "name": in_pin, "dir": "in",
             "is_inv": bool(sym.get("inv_in"))}
        ]
        by0, by1 = y0 + h * 0.08, y1 - h * 0.08
        for k, p in enumerate(pins_draw):
            py_fb = y0 + h * (
                0.5 if len(pins_draw) == 1 else (0.19 + 0.62 * k / (len(pins_draw) - 1))
            )
            sx, sy = _pin_screen(p, x0, py_fb)
            u = max(0.0, min(1.0, (sy - by0) / max(1.0, by1 - by0)))
            hit_x = gx0 + _or_back_offset(u, ow)
            stop_x = (hit_x - bub_r * 2.0) if p.get("is_inv") else hit_x
            col = active_col if p["short"] == in_pin else side_col
            canvas.create_line(sx, sy, stop_x, sy, fill=col, width=1)
            if p.get("is_inv"):
                _draw_bubble(canvas, hit_x - bub_r, sy, bub_r, outline, "#000000", 1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(sx + 1, sy - 7, text=p["short"], fill=t["layer_delay"],
                                   font=f_mono_sm, anchor="w")
            _record_pin(p, sx, sy)
        canvas.create_line(gx1, ym, x1, ym, fill=active_col, width=1)
        if out_pins:
            _record_pin(out_pins[0], x1, ym)
            if show_lbl and sc >= 0.48:
                canvas.create_text(x1 - 1, ym - 7, text=out_pins[0]["short"],
                                   fill=t["layer_delay"], font=f_mono_sm, anchor="e")
        return

    if kind in ("aoi", "ao", "oai", "oa"):
        # Unified 2-stage compound silhouette matching fc_shell U6102 (seamless seam)!
        first_is_and = kind.startswith("ao")
        grp_lists = (
            node.get("compound_groups")
            if (node and node.get("compound_groups"))
            else _split_compound_pins(left_ins, sym.get("groups", (2, 1)))[0]
        )
        n_grp = max(1, len(grp_lists))
        slot_h = (h * 0.90) / n_grp
        mid_x = gx0 + body_w * 0.46
        st2_x0 = mid_x - 3.0 if first_is_and else mid_x
        st2_y0 = y0 + h * 0.08
        st2_y1 = y1 - h * 0.08
        st2_w = max(12.0, body_r - st2_x0)

        # Draw stage-2 gate FIRST so sub-gates join seamlessly flush into its curved back!
        if first_is_and:
            _draw_or_body(canvas, st2_x0, st2_y0, body_r, st2_y1, fill, outline, lw)
        else:
            _draw_and_body(canvas, st2_x0, st2_y0, body_r, st2_y1, fill, outline, lw)

        for gi, gpins in enumerate(grp_lists):
            gy0 = y0 + h * 0.05 + gi * slot_h + 2.0
            gy1 = gy0 + slot_h - 4.0
            gym = (gy0 + gy1) * 0.5
            u2 = max(0.0, min(1.0, (gym - st2_y0) / max(1.0, st2_y1 - st2_y0)))
            join_x = (st2_x0 + _or_back_offset(u2, st2_w)) if first_is_and else st2_x0
            if len(gpins) <= 1:
                if gpins:
                    p = gpins[0]
                    sx, sy = _pin_screen(p, x0, gym)
                    stop_x = (gx0 - bub_r * 2.0) if p.get("is_inv") else join_x
                    col = active_col if p["short"] == in_pin else side_col
                    if p.get("is_inv"):
                        canvas.create_line(sx, sy, stop_x, sy, fill=col, width=1)
                        _draw_bubble(canvas, gx0 - bub_r, sy, bub_r * 0.9, outline, "#000000", 1)
                        canvas.create_line(gx0, sy, join_x, sy, fill=col, width=1)
                    else:
                        canvas.create_line(sx, sy, join_x, sy, fill=col, width=1)
                    if show_lbl and sc >= 0.48:
                        canvas.create_text(sx + 1, sy - 7, text=p["short"], fill=t["layer_delay"],
                                           font=f_mono_sm, anchor="w")
                    _record_pin(p, sx, sy)
                continue

            sub_r = join_x + (1.0 if first_is_and else 0.0)
            if first_is_and:
                _draw_and_body(canvas, gx0, gy0, sub_r, gy1, fill, outline, lw)
            else:
                _draw_or_body(canvas, gx0, gy0, sub_r, gy1, fill, outline, lw)
            sub_w = max(8.0, sub_r - gx0)
            for k, p in enumerate(gpins):
                py_fb = gy0 + (gy1 - gy0) * (0.28 + 0.44 * k / (len(gpins) - 1))
                sx, sy = _pin_screen(p, x0, py_fb)
                if first_is_and:
                    hit_x = gx0
                else:
                    us = max(0.0, min(1.0, (sy - gy0) / max(1.0, gy1 - gy0)))
                    hit_x = gx0 + _or_back_offset(us, sub_w)
                stop_x = (hit_x - bub_r * 1.8) if p.get("is_inv") else hit_x
                col = active_col if p["short"] == in_pin else side_col
                canvas.create_line(sx, sy, stop_x, sy, fill=col, width=1)
                if p.get("is_inv"):
                    _draw_bubble(canvas, hit_x - bub_r * 0.9, sy, max(2.2, bub_r * 0.85),
                                 outline, "#000000", 1)
                if show_lbl and sc >= 0.48:
                    canvas.create_text(sx + 1, sy - 7, text=p["short"], fill=t["layer_delay"],
                                       font=f_mono_sm, anchor="w")
                _record_pin(p, sx, sy)

        if inv_out:
            _draw_bubble(canvas, body_r + bub_r, ym, bub_r, outline, "#000000", lw)
        canvas.create_line(gx1, ym, x1, ym, fill=active_col, width=1)
        if out_pins:
            _record_pin(out_pins[0], x1, ym)
            if show_lbl and sc >= 0.48:
                canvas.create_text(x1 - 1, ym - 7, text=out_pins[0]["short"],
                                   fill=t["layer_delay"], font=f_mono_sm, anchor="e")
        return

    if kind == "mux":
        canvas.create_polygon(
            gx0, y0 + h * 0.08, body_r, y0 + h * 0.24,
            body_r, y1 - h * 0.24, gx0, y1 - h * 0.08,
            fill=fill, outline=outline, width=lw,
        )
        for k, p in enumerate(left_ins):
            py_fb = y0 + h * (0.28 + 0.44 * k / max(1, len(left_ins) - 1))
            sx, sy = _pin_screen(p, x0, py_fb)
            col = active_col if p["short"] == in_pin else side_col
            canvas.create_line(sx, sy, gx0, sy, fill=col, width=1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(sx + 1, sy - 7, text=p["short"], fill=t["layer_delay"],
                                   font=f_mono_sm, anchor="w")
            _record_pin(p, sx, sy)
        for k, p in enumerate(aux_pins):
            px_fb = gx0 + body_w * ((k + 1) / (len(aux_pins) + 1))
            sx, sy = _pin_screen(p, px_fb, y1 + 6.0)
            canvas.create_line(sx, sy, sx, y1 - h * 0.14, fill=side_col, width=1)
            if show_lbl and sc >= 0.48:
                canvas.create_text(sx, y1 - 3, text=p["short"], fill=t["layer_delay"],
                                   font=f_mono_sm, anchor="s")
            _record_pin(p, sx, sy)
        if inv_out:
            _draw_bubble(canvas, body_r + bub_r, ym, bub_r, outline, "#000000", lw)
        canvas.create_line(gx1, ym, x1, ym, fill=active_col, width=1)
        if out_pins:
            _record_pin(out_pins[0], x1, ym)
            if show_lbl and sc >= 0.48:
                canvas.create_text(x1 - 1, ym - 7, text=out_pins[0]["short"],
                                   fill=t["layer_delay"], font=f_mono_sm, anchor="e")


class _GuiRpcClient:
    """Client used strictly inside the isolated --gui-worker child process."""

    def __init__(self, sock_path: str) -> None:
        self.sock_path = sock_path
        self.time_unit = "ns"
        self.digits = 4

    def call(self, op: str, **kwargs: Any) -> Any:
        payload = json.dumps({"op": op, **kwargs}, allow_nan=True) + "\n"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(15.0)
            cli.connect(self.sock_path)
            cli.sendall(payload.encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                data = cli.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
        raw = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8")
        if not raw:
            return {"ok": False, "error": "GUI IPC closed."}
        resp = json.loads(raw)
        if not resp.get("ok", False):
            raise ShellError("E_GUI_IPC", str(resp.get("error", "RPC error")))
        return resp["data"]

    def fmt_time(self, val_ps: float | None) -> str:
        if val_ps is None or not math.isfinite(val_ps):
            return "-"
        scale = 1e-3 if self.time_unit == "ns" else 1.0
        return f"{val_ps * scale:.{self.digits}f} {self.time_unit}"

    def overview(self) -> dict[str, Any]:
        ov = self.call("overview")
        self.time_unit = str(ov.get("time_unit", "ns"))
        self.digits = int(ov.get("digits", 4))
        return ov

    def paths(self, bound: str, limit: int = 25) -> list[dict[str, Any]]:
        return self.call("paths", bound=bound, limit=limit)

    def drc(self, kind_filter: str = "All") -> list[dict[str, Any]]:
        return self.call("drc", kind=kind_filter)

    def objects(self, kind: str, query: str, limit: int = 300) -> list[dict[str, Any]]:
        return self.call("objects", kind=kind, q=query, limit=limit)

    def props(self, kind: str, oid: int) -> list[tuple[str, str]]:
        return [tuple(pair) for pair in self.call("props", kind=kind, id=oid)]

    def histogram(self, bound: str, bins: int = 16) -> dict[str, Any]:
        return self.call("histogram", bound=bound, bins=bins)

    def layout(self, bound: str, path_idx: int) -> dict[str, Any]:
        return self.call("layout", bound=bound, path_idx=path_idx)

    def cone_expand(
        self, pin_id: int, direction: str = "auto", max_hops: int = 1, max_neighbors: int = 8
    ) -> dict[str, Any]:
        return self.call(
            "cone_expand",
            pin_id=pin_id,
            direction=direction,
            max_hops=max_hops,
            max_neighbors=max_neighbors,
        )

    def commands(self) -> dict[str, dict[str, Any]]:
        return self.call("commands")

    def complete(self, before: str, token: str) -> tuple[list[str], str]:
        res = self.call("complete", before=before, token=token)
        return list(res["matches"]), str(res["prefix"])

    def exec_cmd(self, cmd: str) -> dict[str, Any]:
        return self.call("exec", cmd=cmd)

    def poll_events(self) -> list[dict[str, Any]]:
        return list(self.call("poll_events"))

    def bye(self) -> None:
        try:
            self.call("bye")
        except (OSError, ShellError):
            return


def _handle_gui_rpc(session: ShellSession, handle: _GuiHandle, req: dict[str, Any]) -> Any:
    op = str(req.get("op", ""))
    if op == "poll_events":
        events: list[dict[str, Any]] = []
        while True:
            try:
                events.append(handle.notify_queue.get_nowait())
            except queue.Empty:
                break
        return events
    if op == "bye":
        handle.stop_event.set()
        return "bye"

    with session._lock:
        if op == "overview":
            return _gui_overview_data(session)
        if op == "paths":
            return _gui_paths_data(
                session, bound=str(req.get("bound", "late")), limit=int(req.get("limit", 25))
            )
        if op == "drc":
            return _gui_drc_rows(session, str(req.get("kind", "All")))
        if op == "objects":
            return _gui_object_rows(
                session,
                kind=str(req.get("kind", "inst")),
                query=str(req.get("q", "")),
                limit=int(req.get("limit", 300)),
            )
        if op == "props":
            return _gui_property_rows(session, str(req.get("kind", "inst")), int(req.get("id", 0)))
        if op == "histogram":
            return _gui_histogram_bins(
                session, bound=str(req.get("bound", "late")), num_bins=int(req.get("bins", 16))
            )
        if op == "layout":
            bound = str(req.get("bound", "late"))
            pidx = int(req.get("path_idx", 0))
            paths = _gui_paths_data(session, bound=bound, limit=25)
            active = paths[max(0, min(len(paths) - 1, pidx))] if paths else None
            return _gui_layout_scene(session, active)
        if op == "cone_expand":
            return _gui_expand_cone(
                session,
                int(req.get("pin_id", INVALID_ID)),
                direction=str(req.get("direction", "auto")),
                max_hops=int(req.get("max_hops", 1)),
                max_neighbors=int(req.get("max_neighbors", 8)),
            )
        if op == "commands":
            return {
                name: {
                    "category": sp.category,
                    "phase": sp.phase,
                    "live": sp.implemented,
                    "man": _format_man_page(sp),
                }
                for name, sp in sorted(session.registry.items())
            }
        if op == "complete":
            comp = OpenEcoCompleter(session)
            matches = comp.candidates(str(req.get("before", "")), str(req.get("token", "")))
            return {"matches": matches, "prefix": comp.common_prefix(matches)}
        if op == "exec":
            raw = str(req.get("cmd", "")).strip()
            if not raw:
                return {"ok": True, "output": "", "mutated": False, "close_self": False}
            head = raw.split()[0]
            if head == "stop_gui":
                return {
                    "ok": True,
                    "output": "Closing Open_Timing_ECO GUI...",
                    "mutated": False,
                    "close_self": True,
                }
            if head == "run_gui":
                return {
                    "ok": True,
                    "output": "Open_Timing_ECO GUI is already running.",
                    "mutated": False,
                    "close_self": False,
                }
            session.history.append(raw)
            try:
                res = session.eval_script(raw)
                close_self = bool(session.exit_requested)
                if close_self:
                    session.exit_requested = False
                return {
                    "ok": True,
                    "output": "" if res is None else str(res),
                    "mutated": any(head.startswith(p) for p in _GUI_MUTATING_PREFIXES),
                    "close_self": close_self,
                }
            except ShellError as exc:
                return {"ok": False, "error": str(exc), "mutated": False, "close_self": False}
            except Exception as exc:  # noqa: BLE001 — fail-loud RPC boundary
                return {
                    "ok": False,
                    "error": f"[E_SHELL_RUNTIME] {type(exc).__name__}: {exc}",
                    "mutated": False,
                    "close_self": False,
                }
    raise ValueError(f"Unknown GUI RPC op: {op!r}")


def _serve_gui_rpc(session: ShellSession, handle: _GuiHandle) -> None:
    srv = handle.server_sock
    srv.settimeout(0.2)
    while not handle.stop_event.is_set():
        try:
            conn, _ = srv.accept()
        except TimeoutError:
            continue
        except OSError:
            break
        with conn:
            conn.settimeout(15.0)
            chunks: list[bytes] = []
            try:
                while True:
                    data = conn.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
                raw = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8")
                if not raw:
                    continue
                req = json.loads(raw)
                res_data = _handle_gui_rpc(session, handle, req)
                reply = json.dumps({"ok": True, "data": res_data}, allow_nan=True) + "\n"
            except Exception as exc:  # noqa: BLE001 — fail-loud IPC boundary
                reply = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n"
            try:
                conn.sendall(reply.encode("utf-8"))
            except OSError:
                continue


def _launch_desktop_gui(
    sock_path: str,
    *,
    mode: str = "schematic",
    bound: str = "late",
    show_grid: bool = False,
    geometry: str = "1440x860",
    title: str = "",
) -> int:
    """Run the standalone Open_Timing_ECO desktop workbench on this process's main thread."""
    try:
        import tkinter as tk
        from tkinter import colorchooser, filedialog, messagebox, ttk
        from tkinter import font as tkfont
    except ImportError:
        print(_gui_missing_tk_message(), file=sys.stderr, flush=True)
        return 2

    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        print("No graphical display found (DISPLAY and WAYLAND_DISPLAY unset).",
              file=sys.stderr, flush=True)
        return 3

    rpc = _GuiRpcClient(sock_path)
    cmd_docs = rpc.commands()
    local_history: list[str] = []

    t = EDA_THEME
    root = tk.Tk()
    win_title = title or f"Open_Timing_ECO {__version__} — Signoff STA & Auto-ECO Workbench"
    root.title(win_title)
    root.geometry(geometry)
    root.minsize(980, 620)
    root.configure(bg=t["chrome_bg"])

    # Pick crisp workstation fonts
    families = set(tkfont.families(root))
    ui_fam = next(
        (f for f in ("Liberation Sans", "DejaVu Sans", "Segoe UI", "Helvetica") if f in families),
        "Helvetica",
    )
    mono_fam = next(
        (
            f
            for f in ("Liberation Mono", "DejaVu Sans Mono", "Consolas", "Courier")
            if f in families
        ),
        "Courier",
    )
    f_ui = (ui_fam, 9)
    f_ui_b = (ui_fam, 9, "bold")
    f_ui_sm = (ui_fam, 8)
    f_mono = (mono_fam, 9)
    f_mono_b = (mono_fam, 9, "bold")
    f_mono_sm = (mono_fam, 8)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=t["chrome_bg"], foreground=t["text"], font=f_ui)
    style.configure("TFrame", background=t["chrome_bg"])
    style.configure("Panel.TFrame", background=t["panel_bg"])
    style.configure("TLabel", background=t["chrome_bg"], foreground=t["text"], font=f_ui)
    style.configure("Muted.TLabel", background=t["chrome_bg"], foreground=t["text_muted"],
                    font=f_ui_sm)
    style.configure("Panel.TLabel", background=t["panel_bg"], foreground=t["text"], font=f_ui)
    style.configure("Header.TLabel", background=t["header_bg"], foreground=t["text"],
                    font=f_ui_b, padding=(4, 2))
    style.configure("TButton", background=t["chrome_bg"], foreground=t["text"],
                    bordercolor=t["border"], lightcolor=t["panel_bg"], darkcolor=t["border"],
                    padding=(6, 2), relief="raised", font=f_ui_sm)
    style.map("TButton",
              background=[("active", t["green_soft"]), ("pressed", t["green_pale"])],
              bordercolor=[("active", t["green"])])
    style.configure("Accent.TButton", background=t["green"], foreground="#FFFFFF",
                    bordercolor=t["green_dark"], padding=(7, 2), font=f_ui_sm)
    style.map("Accent.TButton",
              background=[("active", t["green_dark"]), ("pressed", t["green_dark"])])
    style.configure("TCheckbutton", background=t["chrome_bg"], foreground=t["text"], font=f_ui_sm)
    style.configure("Panel.TCheckbutton", background=t["panel_bg"], foreground=t["text"],
                    font=f_ui_sm)
    style.configure("TRadiobutton", background=t["chrome_bg"], foreground=t["text"], font=f_ui_sm)
    style.configure("TEntry", fieldbackground=t["panel_bg"], foreground=t["text"],
                    bordercolor=t["border"], padding=(3, 1), font=f_mono_sm)
    style.configure("TCombobox", fieldbackground=t["panel_bg"], foreground=t["text"],
                    bordercolor=t["border"], padding=(3, 1), font=f_ui_sm)
    style.configure("TNotebook", background=t["header_bg"], bordercolor=t["border"],
                    tabmargins=(1, 1, 0, 0))
    style.configure("TNotebook.Tab", background=t["header_bg"], foreground=t["text"],
                    bordercolor=t["border"], padding=(6, 3), font=f_ui_sm)
    style.map("TNotebook.Tab",
              background=[("selected", t["panel_bg"]), ("active", t["green_pale"])],
              foreground=[("selected", t["green_dark"])])
    style.configure("Treeview", background=t["panel_bg"], fieldbackground=t["panel_bg"],
                    foreground=t["text"], bordercolor=t["border"], rowheight=19, font=f_mono_sm)
    style.configure("Treeview.Heading", background=t["header_bg"], foreground=t["text"],
                    bordercolor=t["border"], padding=(4, 2), font=f_ui_sm, relief="raised")
    style.map("Treeview",
              background=[("selected", t["green_soft"])],
              foreground=[("selected", t["text"])])
    style.configure("TPanedwindow", background=t["header_bg"])
    style.configure("TScrollbar", background=t["header_bg"], troughcolor=t["chrome_bg"],
                    bordercolor=t["border"], arrowsize=12)

    icons = _build_eda_icons(tk)

    # Mutable workbench state
    state: dict[str, Any] = {
        "mode": mode if mode in ("schematic", "layout", "histogram") else "schematic",
        "bound": bound if bound in ("late", "early") else "late",
        "tool": "select",
        "path_idx": 0,
        "paths": [],
        "selected": None,  # (kind, id, label)
        "layers": {lid: tk.BooleanVar(value=(show_grid if lid == "grid" else default))
                   for lid, _label, _color, default in EDA_LAYER_SPECS},
        "layer_colors": {lid: color for lid, _label, color, _default in EDA_LAYER_SPECS},
        "mask_layer_vars": {},
        "mask_layer_colors": {},
        "mask_sig": (),
        "layout_cache": None,
        "did_initial_fit": False,
        "active_popups": [],
        "show_nets": tk.BooleanVar(value=True),
    }
    state["show_labels"] = state["layers"]["labels"]
    state["show_delays"] = state["layers"]["delays"]
    state.update({
        "scale": 1.0,
        "off_x": 0.0,
        "off_y": 0.0,
        "y_up": False,
        "pan_last": None,
        "zoom_box_start": None,
        "hit_boxes": [],  # (x0, y0, x1, y1, kind, oid, label, node_ref)
        "pin_hits": [],   # dicts with screen (x, y) + real DB pin metadata
        "net_hits": [],   # dicts with screen polyline pts + net metadata
        "hover": None,    # ("pin"|"net"|"inst"|"port", item)
        "ruler_p1": None, # (wx, wy, pin_info|None)
        "ruler_p2": None, # (wx, wy, pin_info|None)
        "ruler_pinned": False,
        "extra_nodes": {},    # key -> laid-out node dict (from pin double-click/menu)
        "extra_edges": [],    # list of real pin-to-pin expanded edges
        "extra_overflow": [], # list of {pin_id, net_short, extra_count}
        "hist_idx": 0,
        "scene_bounds": (0.0, 0.0, 800.0, 420.0),
    })

    mode_var = tk.StringVar(value=state["mode"])
    bound_var = tk.StringVar(value=state["bound"])
    path_num_var = tk.StringVar(value="1")
    drc_filter_var = tk.StringVar(value="All")
    obj_kind_var = tk.StringVar(value="inst")
    obj_filter_var = tk.StringVar(value="")
    layer_filter_var = tk.StringVar(value="")
    man_filter_var = tk.StringVar(value="")
    cmd_var = tk.StringVar(value="")

    # Status bar StringVars
    st_hint_var = tk.StringVar(
        value="Click object to inspect | Drag (Pan/Middle) to pan | Wheel to zoom | Tab completes"
    )
    st_grid_var = tk.StringVar(value="Grid: ON" if show_grid else "Grid: OFF")
    st_xy_var = tk.StringVar(value="XY 0.00, 0.00")
    st_top_var = tk.StringVar(value="Top: (none)")
    st_zoom_var = tk.StringVar(value="Zoom: 100%")
    st_sel_var = tk.StringVar(value="Sel: None")

    # ------------------------------------------------------------------
    # Console helper & shell execution
    # ------------------------------------------------------------------
    def console_write(text: str, tag: str = "out") -> None:
        if not text:
            return
        console_txt.configure(state="normal")
        console_txt.insert("end", text if text.endswith("\n") else text + "\n", tag)
        console_txt.see("end")
        console_txt.configure(state="disabled")

    def exec_cmd(raw: str, *, echo: bool = True) -> None:
        stmt = raw.strip()
        if not stmt:
            return
        if echo:
            console_write(f"{PROMPT}{stmt}", "prompt")
        local_history.append(stmt)
        state["hist_idx"] = len(local_history)
        try:
            resp = rpc.exec_cmd(stmt)
            if resp.get("ok"):
                out_txt = resp.get("output", "")
                if out_txt == "__OTE_CLEAR__":
                    console_txt.configure(state="normal")
                    console_txt.delete("1.0", "end")
                    console_txt.configure(state="disabled")
                elif out_txt:
                    console_write(str(out_txt), "out")
                if resp.get("close_self"):
                    _close_gui()
                    return
                if resp.get("mutated"):
                    refresh_all(refit=True)
            else:
                err_txt = str(resp.get("error", "Command failed"))
                console_write(err_txt, "err")
                st_hint_var.set(err_txt[:140])
        except Exception as exc:  # noqa: BLE001 — fail-loud desktop boundary
            msg = f"[E_GUI_IPC] {type(exc).__name__}: {exc}"
            console_write(msg, "err")
            st_hint_var.set(msg[:140])

    # ------------------------------------------------------------------
    # File dialogs wired to real clean-room parsers
    # ------------------------------------------------------------------
    def dlg_load_lib() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load Liberty (.lib)",
            filetypes=[("Liberty files", "*.lib *.LIB"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_lib {p}")

    def dlg_load_netlist() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load Gate-Level Verilog (.v)",
            filetypes=[("Verilog files", "*.v *.vg *.sv"), ("All files", "*.*")],
        )
        if not p:
            return
        top_win = tk.Toplevel(root)
        top_win.title("Top Module")
        top_win.configure(bg=t["chrome_bg"])
        top_win.transient(root)
        top_win.grab_set()
        ttk.Label(top_win, text="Top module name:").pack(padx=10, pady=(10, 4), anchor="w")
        guess = Path(p).stem
        ent_var = tk.StringVar(value=guess)
        ent = ttk.Entry(top_win, textvariable=ent_var, width=28)
        ent.pack(padx=10, pady=4)
        ent.focus_set()

        def _ok(_evt: Any = None) -> None:
            mod = ent_var.get().strip()
            top_win.destroy()
            if mod:
                exec_cmd(f"load_netlist -top {mod} {p}")

        ent.bind("<Return>", _ok)
        btn_row = ttk.Frame(top_win)
        btn_row.pack(padx=10, pady=8, fill="x")
        ttk.Button(btn_row, text="Load", style="Accent.TButton", command=_ok).pack(
            side="right", padx=(4, 0)
        )
        ttk.Button(btn_row, text="Cancel", command=top_win.destroy).pack(side="right")

    def dlg_load_sdc() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load Timing Constraints (.sdc)",
            filetypes=[("SDC files", "*.sdc *.SDC"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_rules {p}")

    def dlg_load_spef() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load Parasitics (.spef)",
            filetypes=[("SPEF files", "*.spef *.SPEF"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_rc {p}")

    def dlg_load_lef() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load LEF Geometry (.lef)",
            filetypes=[("LEF files", "*.lef *.LEF"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_tech_geom {p}")
            state["layout_cache"] = None
            mode_var.set("layout")
            state["mode"] = "layout"
            fit_view()

    def dlg_load_def() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load DEF Floorplan (.def)",
            filetypes=[("DEF files", "*.def *.DEF"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_floorplan {p}")
            state["layout_cache"] = None
            mode_var.set("layout")
            state["mode"] = "layout"
            fit_view()

    def _dlg_load_gds() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load GDSII Layout (.gds)",
            filetypes=[("GDSII files", "*.gds *.gds2 *.gdsii"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_gds {p}")
            state["layout_cache"] = None
            mode_var.set("layout")
            state["mode"] = "layout"
            fit_view()

    def dlg_load_snap() -> None:
        p = filedialog.askopenfilename(
            parent=root, title="Load OpenECO Snapshot (.oedb)",
            filetypes=[("OpenECO DB", "*.oedb"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"load_snap {p}")

    def dlg_save_snap() -> None:
        p = filedialog.asksaveasfilename(
            parent=root, title="Save OpenECO Snapshot (.oedb)",
            defaultextension=".oedb",
            filetypes=[("OpenECO DB", "*.oedb"), ("All files", "*.*")],
        )
        if p:
            exec_cmd(f"save_snap -path {p}")

    # ------------------------------------------------------------------
    # Pure In-Window Menu Engine (zero X11 override-redirect WSLg leaks!)
    # ------------------------------------------------------------------
    def _close_popups() -> None:
        for pw in list(state["active_popups"]):
            try:
                pw.destroy()
            except tk.TclError:
                continue
        state["active_popups"].clear()

    def _open_inwindow_menu(
        items: list[tuple[Any, ...]], rx: int, ry: int, *, level: int = 0
    ) -> None:
        # Close deeper or equal-level menus first.
        while len(state["active_popups"]) > level:
            old_w = state["active_popups"].pop()
            try:
                old_w.destroy()
            except tk.TclError:
                continue

        popup = tk.Frame(
            root, bg=t["panel_bg"], bd=1, relief="solid",
            highlightbackground=t["green"], highlightthickness=1,
        )
        root.update_idletasks()
        for entry in items:
            kind = entry[0]
            if kind == "sep":
                tk.Frame(popup, bg=t["border_soft"], height=1).pack(fill="x", padx=4, pady=2)
                continue
            if kind == "cmd":
                _k, lbl, fn, enabled = entry
                row = tk.Label(
                    popup, text=lbl, bg=t["panel_bg"],
                    fg=t["text"] if enabled else t["border"],
                    font=f_ui_sm, anchor="w", padx=10, pady=3,
                    cursor="hand2" if enabled else "arrow",
                )
                row.pack(fill="x")
                if enabled:
                    row.bind("<Enter>", lambda _e, r=row: (
                        r.configure(bg=t["green_soft"]),
                        _close_submenus(level + 1),
                    ))
                    row.bind("<Leave>", lambda _e, r=row: r.configure(bg=t["panel_bg"]))
                    row.bind("<Button-1>", lambda _e, f=fn: (_close_popups(), f()))
                continue
            if kind == "check":
                _k, lbl, bvar, fn = entry
                mark = "[x] " if bvar.get() else "[ ] "
                row = tk.Label(
                    popup, text=mark + lbl, bg=t["panel_bg"], fg=t["text"],
                    font=f_ui_sm, anchor="w", padx=10, pady=3, cursor="hand2",
                )
                row.pack(fill="x")
                row.bind("<Enter>", lambda _e, r=row: r.configure(bg=t["green_soft"]))
                row.bind("<Leave>", lambda _e, r=row: r.configure(bg=t["panel_bg"]))
                row.bind("<Button-1>", lambda _e, bv=bvar, f=fn: (
                    _close_popups(), bv.set(not bv.get()), f()
                ))
                continue
            if kind == "sub":
                _k, lbl, sub_items = entry
                row = tk.Label(
                    popup, text=f"{lbl}   >", bg=t["panel_bg"], fg=t["text"],
                    font=f_ui_sm, anchor="w", padx=10, pady=3, cursor="hand2",
                )
                row.pack(fill="x")

                def _open_sub(_e: Any = None, r: Any = row, si: Any = sub_items) -> None:
                    r.configure(bg=t["green_soft"])
                    sx = popup.winfo_x() + popup.winfo_width() - 2
                    sy = popup.winfo_y() + r.winfo_y()
                    _open_inwindow_menu(si, sx, sy, level=level + 1)

                row.bind("<Enter>", _open_sub)
                row.bind("<Leave>", lambda _e, r=row: r.configure(bg=t["panel_bg"]))

        popup.update_idletasks()
        pw = max(140, popup.winfo_reqwidth())
        ph = max(24, popup.winfo_reqheight())
        rw = max(200, root.winfo_width())
        rh = max(200, root.winfo_height())
        px = max(2, min(rx, rw - pw - 4))
        py = max(2, min(ry, rh - ph - 4))
        popup.place(x=px, y=py)
        popup.lift()
        state["active_popups"].append(popup)

    def _close_submenus(from_level: int) -> None:
        while len(state["active_popups"]) > from_level:
            old_w = state["active_popups"].pop()
            try:
                old_w.destroy()
            except tk.TclError:
                continue

    menubar_frame = tk.Frame(root, bg=t["chrome_bg"], bd=1, relief="flat")
    menubar_frame.pack(side="top", fill="x")

    def _add_menu_btn(label: str, items_fn: Callable[[], list[tuple[Any, ...]]]) -> None:
        btn = tk.Label(
            menubar_frame, text=label, bg=t["chrome_bg"], fg=t["text"],
            font=f_ui_sm, padx=8, pady=2, cursor="hand2",
        )
        btn.pack(side="left", padx=1)

        def _toggle(_e: Any = None) -> None:
            _close_popups()
            bx = btn.winfo_rootx() - root.winfo_rootx()
            by = btn.winfo_rooty() - root.winfo_rooty() + btn.winfo_height()
            _open_inwindow_menu(items_fn(), bx, by, level=0)

        btn.bind("<Enter>", lambda _e, b=btn: b.configure(bg=t["green_soft"]))
        btn.bind("<Leave>", lambda _e, b=btn: b.configure(bg=t["chrome_bg"]))
        btn.bind("<Button-1>", _toggle)

    _add_menu_btn("File", lambda: [
        ("cmd", "Load Liberty (.lib)...", dlg_load_lib, True),
        ("cmd", "Load Netlist (.v)...", dlg_load_netlist, True),
        ("cmd", "Load Constraints (.sdc)...", dlg_load_sdc, True),
        ("cmd", "Load Parasitics (.spef)...", dlg_load_spef, True),
        ("sep",),
        ("cmd", "Load LEF (.lef)...", dlg_load_lef, True),
        ("cmd", "Load DEF (.def)...", dlg_load_def, True),
        ("cmd", "Load GDSII (.gds)...", _dlg_load_gds, True),
        ("sep",),
        ("cmd", "Open Snapshot (.oedb)...", dlg_load_snap, True),
        ("cmd", "Save Snapshot (.oedb)...", dlg_save_snap, True),
        ("sep",),
        ("cmd", "Exit GUI", _close_gui, True),
    ])
    _add_menu_btn("Design", lambda: [
        ("cmd", "Bind Design", lambda: exec_cmd("bind_design"), True),
        ("cmd", "Show Summary", lambda: exec_cmd("show_summary"), True),
        ("cmd", "Topology SHA-256", lambda: exec_cmd("show_topo_hash"), True),
        ("cmd", "Audit Timing Graph", lambda: exec_cmd("audit_graph"), True),
    ])
    _add_menu_btn("Timing", lambda: [
        ("cmd", "Run Timing Analysis", lambda: exec_cmd("eval_timing"), True),
        ("cmd", "Run DRC Check", lambda: exec_cmd("eval_drc"), True),
        ("sep",),
        ("cmd", "Show Late Paths", lambda: _switch_bound("late"), True),
        ("cmd", "Show Early Paths", lambda: _switch_bound("early"), True),
    ])
    _add_menu_btn("View", lambda: [
        ("cmd", "Path Schematic   (1)", lambda: _switch_mode("schematic"), True),
        ("cmd", "Physical Layout  (2)", lambda: _switch_mode("layout"), True),
        ("cmd", "Slack Histogram  (3)", lambda: _switch_mode("histogram"), True),
        ("sep",),
        ("cmd", "Zoom In          (+)", lambda: zoom_by(1.25), True),
        ("cmd", "Zoom Out         (-)", lambda: zoom_by(0.8), True),
        ("cmd", "Fit All          (F)", fit_view, True),
        ("cmd", "Toggle Grid      (G)", _toggle_grid, True),
        ("cmd", "Refresh         (F5)", lambda: refresh_all(refit=False), True),
    ])
    _add_menu_btn("Help", lambda: [
        ("cmd", "Command Manuals", lambda: bottom_nb.select(tab_manual), True),
        ("cmd", "Keyboard Shortcuts", lambda: messagebox.showinfo(
            "Open_Timing_ECO GUI Shortcuts",
            "F          Fit entire view\n"
            "Ctrl+U     Physical (um) & Timing (ns/ps) Ruler\n"
            "S / H / Z  Select / Pan / Box-Zoom tool\n"
            "G          Toggle CAD grid\n"
            "L / D / N  Toggle Labels / Delays / Net Names\n"
            "+ / -      Zoom in / out\n"
            "[ / ]      Previous / Next timing path\n"
            "1 / 2 / 3  Schematic / Layout / Histogram\n"
            "Ctrl+L     Focus Console prompt\n"
            "F5         Refresh from live ote_shell DB\n"
            "Esc        Cancel ruler / Clear selection",
            parent=root,
        ), True),
        ("cmd", "About Open_Timing_ECO", lambda: messagebox.showinfo(
            "About Open_Timing_ECO",
            f"Open_Timing_ECO {__version__}\n"
            f"Architecture: {__architecture_id__} {__architecture_version__}\n"
            f"Commands: {len(cmd_docs)}\n"
            "Standalone clean-room signoff STA & Auto-ECO engine.",
            parent=root,
        ), True),
    ])

    root.bind("<FocusOut>", lambda _e: _close_popups())
    root.bind("<Unmap>", lambda _e: _close_popups())

    # ------------------------------------------------------------------
    # Row 1: Primary Icon Toolbar (compact 24x24 flat bordered EDA buttons)
    # ------------------------------------------------------------------
    toolbar = tk.Frame(root, bg=t["chrome_bg"], bd=1, relief="raised")
    toolbar.pack(side="top", fill="x")

    def _tb_sep(parent: Any, orient: str = "v") -> None:
        if orient == "v":
            tk.Frame(parent, bg=t["border"], width=1, height=20).pack(
                side="left", padx=4, pady=2
            )
        else:
            tk.Frame(parent, bg=t["border"], height=1, width=20).pack(
                side="top", padx=2, pady=3
            )

    def _tb_btn(parent: Any, icon_key: str, cmd: Callable[[], None],
                tip: str, side: str = "left") -> tk.Button:
        b = tk.Button(
            parent, image=icons[icon_key], command=cmd,
            bg=t["chrome_bg"], activebackground=t["green_soft"],
            relief="flat", bd=1, width=22, height=22,
            highlightthickness=0, cursor="hand2",
        )
        b.pack(side=side, padx=1, pady=1)
        b.bind("<Enter>", lambda _e, msg=tip: st_hint_var.set(msg))
        return b

    top_badge = tk.Label(
        toolbar, textvariable=st_top_var, bg=t["panel_bg"], fg=t["green_dark"],
        font=f_mono_sm, relief="sunken", bd=1, padx=6, width=20, anchor="w",
    )
    top_badge.pack(side="left", padx=(4, 4), pady=2)
    _tb_sep(toolbar)
    _tb_btn(toolbar, "open_lib", dlg_load_lib, "Load Liberty (.lib)")
    _tb_btn(toolbar, "open_netlist", dlg_load_netlist, "Load Verilog netlist (.v)")
    _tb_btn(toolbar, "open_sdc", dlg_load_sdc, "Load SDC constraints (.sdc)")
    _tb_btn(toolbar, "bind", lambda: exec_cmd("bind_design"), "Bind netlist to Liberty")
    _tb_btn(toolbar, "save", dlg_save_snap, "Save .oedb checkpoint")
    _tb_sep(toolbar)
    _tb_btn(toolbar, "sta", lambda: exec_cmd("eval_timing"), "Run timing analysis (eval_timing)")
    _tb_btn(toolbar, "drc", lambda: exec_cmd("eval_drc"), "Run DRC checks (eval_drc)")
    _tb_sep(toolbar)
    _tb_btn(toolbar, "zoom_in", lambda: zoom_by(1.25), "Zoom in (+)")
    _tb_btn(toolbar, "zoom_out", lambda: zoom_by(0.8), "Zoom out (-)")
    _tb_btn(toolbar, "fit", lambda: fit_view(), "Fit canvas view (F)")
    _tb_btn(toolbar, "grid", lambda: _toggle_grid(), "Toggle CAD grid (G)")
    _tb_sep(toolbar)
    _tb_btn(toolbar, "schematic", lambda: _switch_mode("schematic"), "Path Schematic view")
    _tb_btn(toolbar, "layout", lambda: _switch_mode("layout"), "Physical Layout view")
    _tb_btn(toolbar, "hist", lambda: _switch_mode("histogram"), "Endpoint Slack Histogram")
    _tb_sep(toolbar)
    _tb_btn(toolbar, "clear", lambda: _clear_selection(), "Clear selection (Esc)")
    _tb_btn(toolbar, "refresh", lambda: refresh_all(refit=False), "Refresh workbench (F5)")

    # ------------------------------------------------------------------
    # Row 2: Context Option Strip (matches fc_shell option bar)
    # ------------------------------------------------------------------
    opt_bar = tk.Frame(root, bg=t["chrome_bg"], bd=1, relief="groove")
    opt_bar.pack(side="top", fill="x")

    tk.Label(opt_bar, text="View:", bg=t["chrome_bg"], fg=t["text_muted"],
             font=f_ui_sm).pack(side="left", padx=(6, 2), pady=2)
    for label, val in (
        ("Schematic", "schematic"),
        ("Layout", "layout"),
        ("Histogram", "histogram"),
    ):
        ttk.Radiobutton(
            opt_bar, text=label, value=val, variable=mode_var,
            command=lambda v=val: _switch_mode(v),
        ).pack(side="left", padx=3)

    _tb_sep(opt_bar)
    tk.Label(opt_bar, text="Bound:", bg=t["chrome_bg"], fg=t["text_muted"],
             font=f_ui_sm).pack(side="left", padx=(4, 2))
    ttk.Radiobutton(
        opt_bar, text="Late (Setup)", value="late", variable=bound_var,
        command=lambda: _switch_bound("late"),
    ).pack(side="left", padx=2)
    ttk.Radiobutton(
        opt_bar, text="Early (Hold)", value="early", variable=bound_var,
        command=lambda: _switch_bound("early"),
    ).pack(side="left", padx=2)

    _tb_sep(opt_bar)
    tk.Label(opt_bar, text="Path #:", bg=t["chrome_bg"], fg=t["text_muted"],
             font=f_ui_sm).pack(side="left", padx=(4, 2))
    path_spin = tk.Spinbox(
        opt_bar, from_=1, to=25, width=3, textvariable=path_num_var,
        bg=t["panel_bg"], fg=t["text"], bd=1, relief="solid", font=f_mono_sm,
        command=lambda: _select_path_num(),
    )
    path_spin.pack(side="left", padx=2)
    path_spin.bind("<Return>", lambda _e: _select_path_num())

    _tb_sep(opt_bar)
    ttk.Checkbutton(
        opt_bar, text="Grid", variable=state["layers"]["grid"],
        command=lambda: _sync_grid_label(),
    ).pack(side="left", padx=3)
    ttk.Checkbutton(
        opt_bar, text="Labels", variable=state["show_labels"],
        command=lambda: redraw(),
    ).pack(side="left", padx=3)
    ttk.Checkbutton(
        opt_bar, text="Delays", variable=state["show_delays"],
        command=lambda: redraw(),
    ).pack(side="left", padx=3)
    ttk.Checkbutton(
        opt_bar, text="Nets", variable=state["show_nets"],
        command=lambda: redraw(),
    ).pack(side="left", padx=3)
    ttk.Button(opt_bar, text="Ruler (Ctrl+U)", command=lambda: _toggle_ruler()).pack(
        side="right", padx=3, pady=1
    )
    ttk.Button(opt_bar, text="Clear Sel", command=lambda: _clear_selection()).pack(
        side="right", padx=6, pady=1
    )

    # ------------------------------------------------------------------
    # Bottom Status Bar (classic sunken EDA readouts)
    # ------------------------------------------------------------------
    status_bar = tk.Frame(root, bg=t["status_bg"], bd=1, relief="raised")
    status_bar.pack(side="bottom", fill="x")

    tk.Label(status_bar, textvariable=st_hint_var, bg=t["status_bg"],
             fg=t["text"], font=f_ui_sm, anchor="w").pack(side="left", padx=6, pady=1, fill="x",
                                                          expand=True)
    for var, width in (
        (st_sel_var, 26),
        (st_zoom_var, 11),
        (st_xy_var, 18),
        (st_grid_var, 9),
    ):
        tk.Label(status_bar, textvariable=var, bg=t["panel_bg"], fg=t["text"],
                 font=f_mono_sm, relief="sunken", bd=1, width=width, anchor="w",
                 padx=4).pack(side="right", padx=1, pady=1)

    # ------------------------------------------------------------------
    # Body: Left Vertical Rail + Center Split + Right Inspector Dock
    # ------------------------------------------------------------------
    body = tk.Frame(root, bg=t["chrome_bg"])
    body.pack(side="top", fill="both", expand=True)

    left_rail = tk.Frame(body, bg=t["chrome_bg"], bd=1, relief="raised", width=28)
    left_rail.pack(side="left", fill="y")

    def _rail_btn(icon_key: str, cmd: Callable[[], None], tip: str) -> tk.Button:
        b = tk.Button(
            left_rail, image=icons[icon_key], command=cmd,
            bg=t["chrome_bg"], activebackground=t["green_soft"],
            relief="flat", bd=1, width=22, height=22, highlightthickness=0,
        )
        b.pack(side="top", padx=1, pady=1)
        b.bind("<Enter>", lambda _e, msg=tip: st_hint_var.set(msg))
        return b

    def _set_tool(tool: str) -> None:
        state["tool"] = tool
        cur_map = {
            "select": "left_ptr",
            "pan": "fleur",
            "zoom_box": "plus",
            "ruler": "crosshair",
        }
        canvas.configure(cursor=cur_map.get(tool, "left_ptr"))
        st_hint_var.set(
            "RULER: Click P1 then P2 (snaps to pins for ns/ps timing delta; Esc exits)"
            if tool == "ruler"
            else f"Tool: {tool.upper()}"
        )
        if tool != "ruler":
            _draw_hover_and_ruler()

    _rail_btn("select", lambda: _set_tool("select"), "Select / inspect tool (S)")
    _rail_btn("pan", lambda: _set_tool("pan"), "Pan canvas tool (H)")
    _rail_btn("zoom_box", lambda: _set_tool("zoom_box"), "Box zoom tool (Z)")
    _rail_btn("ruler", lambda: _toggle_ruler(), "Physical & timing ruler (Ctrl+U)")
    _tb_sep(left_rail, orient="h")
    _rail_btn("zoom_in", lambda: zoom_by(1.25), "Zoom in (+)")
    _rail_btn("zoom_out", lambda: zoom_by(0.8), "Zoom out (-)")
    _rail_btn("fit", lambda: fit_view(), "Fit view (F)")
    _rail_btn("grid", lambda: _toggle_grid(), "Toggle grid (G)")
    _tb_sep(left_rail, orient="h")
    _rail_btn("schematic", lambda: _switch_mode("schematic"), "Schematic path mode")
    _rail_btn("layout", lambda: _switch_mode("layout"), "Physical layout mode")
    _rail_btn("hist", lambda: _switch_mode("histogram"), "Slack histogram mode")
    _tb_sep(left_rail, orient="h")
    _rail_btn("fanin", lambda: _trace_selected("in"), "Trace fanin cone of selected pin")
    _rail_btn("fanout", lambda: _trace_selected("out"), "Trace fanout cone of selected pin")
    _rail_btn("sta", lambda: exec_cmd("eval_timing"), "Run timing analysis")
    _rail_btn("clear", lambda: _clear_selection(), "Clear highlight / selection")

    # Main horizontal PanedWindow (Center | Right Inspector)
    h_pane = tk.PanedWindow(
        body, orient="horizontal", bg=t["header_bg"], sashwidth=4, sashrelief="flat"
    )
    h_pane.pack(side="left", fill="both", expand=True)

    # Center vertical PanedWindow (Black CAD Canvas | Bottom Dock)
    v_pane = tk.PanedWindow(
        h_pane, orient="vertical", bg=t["header_bg"], sashwidth=4, sashrelief="flat"
    )
    h_pane.add(v_pane, minsize=560)

    # Pure Black CAD Viewport Frame
    canvas_frame = tk.Frame(v_pane, bg=t["border"], bd=1, relief="sunken")
    canvas = tk.Canvas(
        canvas_frame, bg=t["canvas_bg"], highlightthickness=0, cursor="left_ptr"
    )
    canvas.pack(fill="both", expand=True)
    v_pane.add(canvas_frame, minsize=290, stretch="always")

    # Bottom Tabbed Dock (fc_shell Console / Script Editor / Paths / DRC / Manual)
    bottom_nb = ttk.Notebook(v_pane)
    v_pane.add(bottom_nb, minsize=175, height=230)

    # --- Tab 1: Console ---
    tab_console = ttk.Frame(bottom_nb, style="Panel.TFrame")
    bottom_nb.add(tab_console, text="Console")

    # Pack input bar FIRST so resizing the window down NEVER hides open_timing_eco_shell>!
    c_bar = tk.Frame(tab_console, bg=t["header_bg"], bd=1, relief="sunken")
    c_bar.pack(side="bottom", fill="x")
    tk.Label(c_bar, text=PROMPT, bg=t["header_bg"], fg=t["green_dark"],
             font=f_mono_b).pack(side="left", padx=(4, 2))
    cmd_entry = tk.Entry(
        c_bar, textvariable=cmd_var, bg=t["panel_bg"], fg=t["text"],
        insertbackground=t["green"], relief="flat", font=f_mono,
    )
    cmd_entry.pack(side="left", fill="x", expand=True, padx=2, pady=2)

    c_top = tk.Frame(tab_console, bg=t["panel_bg"])
    c_top.pack(side="top", fill="both", expand=True)
    console_txt = tk.Text(
        c_top, bg=t["panel_bg"], fg=t["text"], font=f_mono_sm,
        wrap="word", bd=0, padx=6, pady=4, state="disabled",
        insertbackground=t["green"], selectbackground=t["green_soft"],
    )
    c_scr = ttk.Scrollbar(c_top, orient="vertical", command=console_txt.yview)
    console_txt.configure(yscrollcommand=c_scr.set)
    console_txt.pack(side="left", fill="both", expand=True)
    c_scr.pack(side="right", fill="y")
    console_txt.tag_configure("prompt", foreground=t["green"], font=(mono_fam, 8, "bold"))
    console_txt.tag_configure("out", foreground=t["text"])
    console_txt.tag_configure("err", foreground="#FFFFFF", background=t["green_dark"],
                              font=(mono_fam, 8, "bold"))
    console_txt.tag_configure("meta", foreground=t["text_muted"])

    def _on_console_enter(_evt: Any = None) -> str:
        raw = cmd_var.get()
        cmd_var.set("")
        exec_cmd(raw)
        return "break"

    def _on_console_tab(_evt: Any = None) -> str:
        line = cmd_var.get()
        pos = cmd_entry.index("insert")
        before = line[:pos]
        tok_start = max(
            before.rfind(" "), before.rfind("\t"), before.rfind(";"), before.rfind("[")
        ) + 1
        token = before[tok_start:]
        matches, pref = rpc.complete(before, token)
        if len(matches) == 1:
            completed = matches[0]
            cmd_var.set(before[:tok_start] + completed + line[pos:])
            cmd_entry.icursor(tok_start + len(completed))
        elif len(matches) > 1:
            if len(pref) > len(token):
                cmd_var.set(before[:tok_start] + pref + line[pos:])
                cmd_entry.icursor(tok_start + len(pref))
            console_write("  ".join(matches[:40]), "meta")
        return "break"

    def _on_console_hist(delta: int) -> str:
        if not local_history:
            return "break"
        idx = max(0, min(len(local_history), state["hist_idx"] + delta))
        state["hist_idx"] = idx
        cmd_var.set("" if idx >= len(local_history) else local_history[idx])
        cmd_entry.icursor("end")
        return "break"

    cmd_entry.bind("<Return>", _on_console_enter)
    cmd_entry.bind("<Tab>", _on_console_tab)
    cmd_entry.bind("<Up>", lambda _e: _on_console_hist(-1))
    cmd_entry.bind("<Down>", lambda _e: _on_console_hist(1))

    # --- Tab 2: Timing Paths + Stage Breakdown ---
    tab_paths = ttk.Frame(bottom_nb, style="Panel.TFrame")
    bottom_nb.add(tab_paths, text="Timing Paths")
    p_split = tk.PanedWindow(
        tab_paths, orient="horizontal", bg=t["header_bg"], sashwidth=4
    )
    p_split.pack(fill="both", expand=True)

    p_left = ttk.Frame(p_split, style="Panel.TFrame")
    paths_tv = ttk.Treeview(
        p_left, columns=("idx", "slack", "stages", "start", "end"),
        show="headings", selectmode="browse",
    )
    for col, hdr, w, anc in (
        ("idx", "#", 34, "center"),
        ("slack", "Slack", 88, "e"),
        ("stages", "Stg", 40, "center"),
        ("start", "Startpoint", 210, "w"),
        ("end", "Endpoint", 210, "w"),
    ):
        paths_tv.heading(col, text=hdr)
        paths_tv.column(col, width=w, anchor=anc)
    p_scr = ttk.Scrollbar(p_left, orient="vertical", command=paths_tv.yview)
    paths_tv.configure(yscrollcommand=p_scr.set)
    paths_tv.pack(side="left", fill="both", expand=True)
    p_scr.pack(side="right", fill="y")
    p_split.add(p_left, minsize=340)

    p_right = ttk.Frame(p_split, style="Panel.TFrame")
    stages_tv = ttk.Treeview(
        p_right, columns=("edge", "incr", "arr", "slew", "pin"),
        show="headings", selectmode="browse",
    )
    for col, hdr, w, anc in (
        ("edge", "E", 26, "center"),
        ("incr", "Incr", 74, "e"),
        ("arr", "Arr", 78, "e"),
        ("slew", "Slew", 70, "e"),
        ("pin", "Pin", 240, "w"),
    ):
        stages_tv.heading(col, text=hdr)
        stages_tv.column(col, width=w, anchor=anc)
    st_scr = ttk.Scrollbar(p_right, orient="vertical", command=stages_tv.yview)
    stages_tv.configure(yscrollcommand=st_scr.set)
    stages_tv.pack(side="left", fill="both", expand=True)
    st_scr.pack(side="right", fill="y")
    p_split.add(p_right, minsize=260)

    # --- Tab 3: DRC Violations ---
    tab_drc = ttk.Frame(bottom_nb, style="Panel.TFrame")
    bottom_nb.add(tab_drc, text="DRC Violations")
    drc_bar = tk.Frame(tab_drc, bg=t["chrome_bg"], bd=1, relief="flat")
    drc_bar.pack(side="top", fill="x")
    tk.Label(drc_bar, text="Kind:", bg=t["chrome_bg"], font=f_ui_sm).pack(
        side="left", padx=(4, 2)
    )
    drc_combo = ttk.Combobox(
        drc_bar, textvariable=drc_filter_var, state="readonly", width=14,
        values=("All", "max_cap", "max_tran", "max_fanout", "mpw", "cgate_setup", "cgate_hold"),
    )
    drc_combo.pack(side="left", padx=2, pady=2)
    drc_combo.bind("<<ComboboxSelected>>", lambda _e: refresh_drc_table())
    ttk.Button(drc_bar, text="Run eval_drc", command=lambda: exec_cmd("eval_drc")).pack(
        side="left", padx=6
    )

    drc_wrap = ttk.Frame(tab_drc, style="Panel.TFrame")
    drc_wrap.pack(fill="both", expand=True)
    drc_tv = ttk.Treeview(
        drc_wrap, columns=("status", "kind", "pin", "limit", "actual", "slack"),
        show="headings", selectmode="browse",
    )
    for col, hdr, w, anc in (
        ("status", "Stat", 48, "center"),
        ("kind", "Check", 96, "w"),
        ("pin", "Pin", 310, "w"),
        ("limit", "Limit", 84, "e"),
        ("actual", "Actual", 84, "e"),
        ("slack", "Slack", 84, "e"),
    ):
        drc_tv.heading(col, text=hdr)
        drc_tv.column(col, width=w, anchor=anc)
    drc_scr = ttk.Scrollbar(drc_wrap, orient="vertical", command=drc_tv.yview)
    drc_tv.configure(yscrollcommand=drc_scr.set)
    drc_tv.pack(side="left", fill="both", expand=True)
    drc_scr.pack(side="right", fill="y")

    # --- Tab 4: Script Editor ---
    tab_script = ttk.Frame(bottom_nb, style="Panel.TFrame")
    bottom_nb.add(tab_script, text="Script Editor")
    sc_bar = tk.Frame(tab_script, bg=t["chrome_bg"])
    sc_bar.pack(side="top", fill="x")
    script_txt = tk.Text(
        tab_script, bg=t["panel_bg"], fg=t["text"], font=f_mono_sm,
        bd=0, padx=6, pady=4, insertbackground=t["green"],
        selectbackground=t["green_soft"], undo=True,
    )

    def _run_script_buf() -> None:
        buf = script_txt.get("1.0", "end").strip()
        if buf:
            bottom_nb.select(tab_console)
            exec_cmd(buf)

    def _open_script() -> None:
        p = filedialog.askopenfilename(parent=root, title="Open Script")
        if p:
            script_txt.delete("1.0", "end")
            script_txt.insert("1.0", Path(p).read_text(encoding="utf-8"))

    def _save_script() -> None:
        p = filedialog.asksaveasfilename(parent=root, title="Save Script", defaultextension=".tcl")
        if p:
            Path(p).write_text(script_txt.get("1.0", "end"), encoding="utf-8")

    ttk.Button(sc_bar, text="Run Buffer", style="Accent.TButton",
               command=_run_script_buf).pack(side="left", padx=4, pady=2)
    ttk.Button(sc_bar, text="Open...", command=_open_script).pack(side="left", padx=2)
    ttk.Button(sc_bar, text="Save...", command=_save_script).pack(side="left", padx=2)
    ttk.Button(sc_bar, text="Clear", command=lambda: script_txt.delete("1.0", "end")).pack(
        side="left", padx=2
    )
    script_txt.pack(fill="both", expand=True)

    # --- Tab 5: Manual (all 213 commands) ---
    tab_manual = ttk.Frame(bottom_nb, style="Panel.TFrame")
    bottom_nb.add(tab_manual, text="Manual")
    man_split = tk.PanedWindow(tab_manual, orient="horizontal", bg=t["header_bg"], sashwidth=4)
    man_split.pack(fill="both", expand=True)

    man_left = ttk.Frame(man_split, style="Panel.TFrame")
    man_ent = ttk.Entry(man_left, textvariable=man_filter_var)
    man_ent.pack(side="top", fill="x", padx=2, pady=2)
    man_list = tk.Listbox(
        man_left, bg=t["panel_bg"], fg=t["text"], selectbackground=t["green_soft"],
        selectforeground=t["text"], font=f_mono_sm, bd=1, relief="sunken",
    )
    man_list.pack(fill="both", expand=True)
    man_split.add(man_left, minsize=180, width=210)

    man_right = ttk.Frame(man_split, style="Panel.TFrame")
    man_txt = tk.Text(
        man_right, bg=t["panel_bg"], fg=t["text"], font=f_mono_sm,
        bd=0, padx=6, pady=4, state="disabled", wrap="word",
    )
    m_scr = ttk.Scrollbar(man_right, orient="vertical", command=man_txt.yview)
    man_txt.configure(yscrollcommand=m_scr.set)
    man_txt.pack(side="left", fill="both", expand=True)
    m_scr.pack(side="right", fill="y")
    man_split.add(man_right, minsize=300)

    def _refresh_manual_list(*_args: Any) -> None:
        q = man_filter_var.get().strip().lower()
        man_list.delete(0, "end")
        for name in sorted(cmd_docs):
            if not q or q in name.lower():
                man_list.insert("end", name)

    def _on_manual_sel(_evt: Any = None) -> None:
        sel = man_list.curselection()
        if not sel:
            return
        name = man_list.get(sel[0])
        info = cmd_docs.get(name)
        if info is None:
            return
        man_txt.configure(state="normal")
        man_txt.delete("1.0", "end")
        man_txt.insert("1.0", info["man"])
        man_txt.configure(state="disabled")

    man_filter_var.trace_add("write", _refresh_manual_list)
    man_list.bind("<<ListboxSelect>>", _on_manual_sel)

    # ------------------------------------------------------------------
    # Right Inspector Dock (fc_shell View Settings / Objects / Properties / Summary)
    # ------------------------------------------------------------------
    right_nb = ttk.Notebook(h_pane)
    h_pane.add(right_nb, minsize=300, width=356)

    # --- View Settings Tab (fc_shell-style Objects | Layers | Settings) ---
    tab_vs = ttk.Frame(right_nb, style="Panel.TFrame")
    right_nb.add(tab_vs, text="View Settings")
    vs_nb = ttk.Notebook(tab_vs)
    vs_nb.pack(fill="both", expand=True, padx=2, pady=2)

    # Sub-tab 1: Objects
    vs_obj_tab = ttk.Frame(vs_nb, style="Panel.TFrame")
    vs_nb.add(vs_obj_tab, text="Objects")
    ttk.Entry(vs_obj_tab, textvariable=layer_filter_var).pack(side="top", fill="x", padx=4, pady=3)
    vs_list_frame = tk.Frame(vs_obj_tab, bg=t["panel_bg"], bd=1, relief="sunken")
    vs_list_frame.pack(fill="both", expand=True, padx=4, pady=(0, 4))

    def _sync_grid_label() -> None:
        st_grid_var.set("Grid: ON" if state["layers"]["grid"].get() else "Grid: OFF")
        redraw()

    def _pick_obj_color(lid: str, sw_widget: Any) -> None:
        cur = state["layer_colors"].get(lid, "#22C55E")
        _rgb, hex_col = colorchooser.askcolor(color=cur, title=f"Color for {lid}", parent=root)
        if hex_col:
            state["layer_colors"][lid] = hex_col
            sw_widget.configure(bg=hex_col)
            redraw()

    def _pick_mask_color(lk: str, sw_widget: Any) -> None:
        cur = state["mask_layer_colors"].get(lk, "#22C55E")
        _rgb, hex_col = colorchooser.askcolor(color=cur, title=f"Color for {lk}", parent=root)
        if hex_col:
            state["mask_layer_colors"][lk] = hex_col
            sw_widget.configure(bg=hex_col)
            redraw()

    def _rebuild_layer_rows(*_args: Any) -> None:
        for child in vs_list_frame.winfo_children():
            child.destroy()
        q = layer_filter_var.get().strip().lower()
        counts = (state["layout_cache"] or {}).get("obj_counts", {})
        for lid, label, default_col, _default in EDA_LAYER_SPECS:
            if q and q not in label.lower() and q not in lid:
                continue
            color = state["layer_colors"].get(lid, default_col)
            row = tk.Frame(vs_list_frame, bg=t["panel_bg"])
            row.pack(fill="x", padx=2, pady=1)
            cnt = counts.get(lid)
            disp_lbl = f"{label} ({cnt})" if cnt is not None else label
            ttk.Checkbutton(
                row, text=disp_lbl, style="Panel.TCheckbutton",
                variable=state["layers"][lid],
                command=_sync_grid_label if lid == "grid" else (lambda: redraw()),
            ).pack(side="left", fill="x", expand=True)
            sw = tk.Frame(
                row, bg=color, width=18, height=12, cursor="hand2",
                highlightbackground=t["border"], highlightthickness=1,
            )
            sw.pack(side="right", padx=3, pady=2)
            sw.bind("<Button-1>", lambda _e, k=lid, w=sw: _pick_obj_color(k, w))

    layer_filter_var.trace_add("write", _rebuild_layer_rows)
    _rebuild_layer_rows()

    vs_btns = ttk.Frame(vs_obj_tab)
    vs_btns.pack(side="bottom", fill="x", padx=4, pady=3)

    def _set_all_layers(val: bool) -> None:
        for var in state["layers"].values():
            var.set(val)
        _sync_grid_label()

    def _reset_obj_colors() -> None:
        for lid, _lbl, col, _def in EDA_LAYER_SPECS:
            state["layer_colors"][lid] = col
        _rebuild_layer_rows()
        redraw()

    ttk.Button(vs_btns, text="All On", command=lambda: _set_all_layers(True)).pack(
        side="left", expand=True, fill="x", padx=(0, 2)
    )
    ttk.Button(vs_btns, text="All Off", command=lambda: _set_all_layers(False)).pack(
        side="left", expand=True, fill="x", padx=2
    )
    ttk.Button(vs_btns, text="Reset Col", command=_reset_obj_colors).pack(
        side="left", expand=True, fill="x", padx=(2, 0)
    )

    # Sub-tab 2: Layers (dynamic DEF / LEF / GDS mask layers with clickable color pickers!)
    vs_lay_tab = ttk.Frame(vs_nb, style="Panel.TFrame")
    vs_nb.add(vs_lay_tab, text="Layers")
    vs_mask_frame = tk.Frame(vs_lay_tab, bg=t["panel_bg"], bd=1, relief="sunken")
    vs_mask_frame.pack(fill="both", expand=True, padx=4, pady=4)

    def _rebuild_mask_layers(entries: list[Any], *, force: bool = False) -> None:
        sig = tuple((lk, cnt) for lk, _c, cnt in entries[:40])
        if not force and sig == state["mask_sig"]:
            return
        state["mask_sig"] = sig
        for child in vs_mask_frame.winfo_children():
            child.destroy()
        if not entries:
            tk.Label(
                vs_mask_frame, text="Load DEF, LEF, or GDS to list mask layers.",
                bg=t["panel_bg"], fg=t["text_muted"], font=f_ui_sm, wraplength=260,
            ).pack(padx=6, pady=10, anchor="w")
            return
        for lk, color, cnt in entries[:40]:
            var = state["mask_layer_vars"].get(lk)
            if var is None:
                var = tk.BooleanVar(value=True)
                state["mask_layer_vars"][lk] = var
            cur_col = state["mask_layer_colors"].setdefault(lk, color)
            row = tk.Frame(vs_mask_frame, bg=t["panel_bg"])
            row.pack(fill="x", padx=2, pady=1)
            lbl = f"{lk} ({cnt})" if cnt else lk
            ttk.Checkbutton(
                row, text=lbl, style="Panel.TCheckbutton",
                variable=var, command=lambda: redraw(),
            ).pack(side="left", fill="x", expand=True)
            sw = tk.Frame(
                row, bg=cur_col, width=18, height=12, cursor="hand2",
                highlightbackground=t["border"], highlightthickness=1,
            )
            sw.pack(side="right", padx=3, pady=2)
            sw.bind("<Button-1>", lambda _e, k=lk, w=sw: _pick_mask_color(k, w))

    _rebuild_mask_layers([], force=True)
    mask_btns = ttk.Frame(vs_lay_tab)
    mask_btns.pack(side="bottom", fill="x", padx=4, pady=3)
    ttk.Button(
        mask_btns, text="All On",
        command=lambda: ([v.set(True) for v in state["mask_layer_vars"].values()], redraw()),
    ).pack(side="left", expand=True, fill="x", padx=(0, 2))
    ttk.Button(
        mask_btns, text="All Off",
        command=lambda: ([v.set(False) for v in state["mask_layer_vars"].values()], redraw()),
    ).pack(side="left", expand=True, fill="x", padx=2)
    ttk.Button(
        mask_btns, text="Reset Col",
        command=lambda: (
            state["mask_layer_colors"].clear(),
            _rebuild_mask_layers(
                (state["layout_cache"] or {}).get("layer_entries", []), force=True
            ),
            redraw(),
        ),
    ).pack(side="left", expand=True, fill="x", padx=(2, 0))

    # Sub-tab 3: Settings
    vs_set_tab = ttk.Frame(vs_nb, style="Panel.TFrame")
    vs_nb.add(vs_set_tab, text="Settings")
    ttk.Label(vs_set_tab, text="Display & Label Settings", style="Header.TLabel").pack(
        fill="x", padx=2, pady=(2, 4)
    )
    for txt_lbl, var_obj in (
        ("Show Background Grid  (G)", state["layers"]["grid"]),
        ("Show Pin / Cell Labels  (L)", state["show_labels"]),
        ("Show Timing Delays  (D)", state["show_delays"]),
        ("Show Net Names  (N)", state["show_nets"]),
        ("Show Critical Path", state["layers"]["crit_path"]),
        ("Show DRC Markers", state["layers"]["drc"]),
    ):
        ttk.Checkbutton(
            vs_set_tab, text=txt_lbl, style="Panel.TCheckbutton",
            variable=var_obj, command=_sync_grid_label,
        ).pack(anchor="w", padx=8, pady=2)
    ttk.Button(vs_set_tab, text="Apply / Fit View", style="Accent.TButton",
               command=lambda: fit_view()).pack(fill="x", padx=8, pady=10)

    # --- Objects Tab ---
    tab_obj = ttk.Frame(right_nb, style="Panel.TFrame")
    right_nb.add(tab_obj, text="Objects")
    obj_top = tk.Frame(tab_obj, bg=t["chrome_bg"])
    obj_top.pack(side="top", fill="x", padx=2, pady=2)
    obj_combo = ttk.Combobox(
        obj_top, textvariable=obj_kind_var, state="readonly", width=10,
        values=("inst", "net", "pin", "port", "cell_def", "clk"),
    )
    obj_combo.pack(side="left", padx=2)
    obj_ent = ttk.Entry(obj_top, textvariable=obj_filter_var)
    obj_ent.pack(side="left", fill="x", expand=True, padx=2)
    obj_wrap = ttk.Frame(tab_obj, style="Panel.TFrame")
    obj_wrap.pack(fill="both", expand=True)
    obj_tv = ttk.Treeview(
        obj_wrap, columns=("id", "name"), show="headings", selectmode="browse"
    )
    obj_tv.heading("id", text="ID")
    obj_tv.column("id", width=52, anchor="e")
    obj_tv.heading("name", text="Name")
    obj_tv.column("name", width=190, anchor="w")
    o_scr = ttk.Scrollbar(obj_wrap, orient="vertical", command=obj_tv.yview)
    obj_tv.configure(yscrollcommand=o_scr.set)
    obj_tv.pack(side="left", fill="both", expand=True)
    o_scr.pack(side="right", fill="y")

    # --- Properties Tab ---
    tab_prop = ttk.Frame(right_nb, style="Panel.TFrame")
    right_nb.add(tab_prop, text="Properties")
    ttk.Label(tab_prop, text="Selected Object Attributes", style="Header.TLabel").pack(
        side="top", fill="x"
    )
    prop_tv = ttk.Treeview(
        tab_prop, columns=("attr", "val"), show="headings", selectmode="browse"
    )
    prop_tv.heading("attr", text="Attribute")
    prop_tv.column("attr", width=105, anchor="w")
    prop_tv.heading("val", text="Value")
    prop_tv.column("val", width=155, anchor="w")
    prop_tv.pack(fill="both", expand=True)

    # --- Summary Tab ---
    tab_sum = ttk.Frame(right_nb, style="Panel.TFrame")
    right_nb.add(tab_sum, text="Summary")
    ttk.Label(tab_sum, text="Design & Timing QoR", style="Header.TLabel").pack(
        side="top", fill="x"
    )
    sum_tv = ttk.Treeview(
        tab_sum, columns=("metric", "val"), show="headings", selectmode="browse"
    )
    sum_tv.heading("metric", text="Metric")
    sum_tv.column("metric", width=112, anchor="w")
    sum_tv.heading("val", text="Value")
    sum_tv.column("val", width=148, anchor="e")
    sum_tv.pack(fill="both", expand=True)
    sum_btns = ttk.Frame(tab_sum)
    sum_btns.pack(side="bottom", fill="x", padx=4, pady=3)
    ttk.Button(sum_btns, text="Run STA", style="Accent.TButton",
               command=lambda: exec_cmd("eval_timing")).pack(
        side="left", expand=True, fill="x", padx=(0, 2)
    )
    ttk.Button(sum_btns, text="Run DRC", command=lambda: exec_cmd("eval_drc")).pack(
        side="left", expand=True, fill="x", padx=(2, 0)
    )

    # ------------------------------------------------------------------
    # Coordinate Transforms & Pure-Black CAD Rendering
    # ------------------------------------------------------------------
    def _w2s(wx: float, wy: float) -> tuple[float, float]:
        sc = state["scale"]
        sx = state["off_x"] + wx * sc
        sy = (state["off_y"] - wy * sc) if state["y_up"] else (state["off_y"] + wy * sc)
        return sx, sy

    def _s2w(sx: float, sy: float) -> tuple[float, float]:
        sc = state["scale"] or 1.0
        wx = (sx - state["off_x"]) / sc
        wy = ((state["off_y"] - sy) / sc) if state["y_up"] else ((sy - state["off_y"]) / sc)
        return wx, wy

    def _ensure_layout_cache() -> dict[str, Any]:
        if state["layout_cache"] is None:
            sc = rpc.layout(state["bound"], state["path_idx"])
            state["layout_cache"] = sc
            _rebuild_mask_layers(sc.get("layer_entries", []))
            _rebuild_layer_rows()
        return state["layout_cache"]

    def _sync_scene_bounds() -> None:
        cur_mode = state["mode"]
        if cur_mode == "schematic":
            state["y_up"] = False
            paths = state["paths"]
            if paths:
                idx = max(0, min(len(paths) - 1, state["path_idx"]))
                sch = _gui_schematic_scene(paths[idx])
                state["scene_bounds"] = (0.0, 0.0, sch["width"], sch["height"])
            else:
                state["scene_bounds"] = (0.0, 0.0, 800.0, 420.0)
        elif cur_mode == "layout":
            state["y_up"] = True
            sc = _ensure_layout_cache()
            state["scene_bounds"] = (
                sc.get("view_box") or sc.get("die") or (0.0, 0.0, 800.0, 420.0)
            )
        else:
            state["y_up"] = False

    def fit_view() -> None:
        _sync_scene_bounds()
        cw = max(100, canvas.winfo_width())
        ch = max(100, canvas.winfo_height())
        x0, y0, x1, y1 = state["scene_bounds"]
        w = max(1.0, x1 - x0)
        h = max(1.0, y1 - y0)
        sc = min((cw * 0.90) / w, (ch * 0.88) / h)
        state["scale"] = max(1e-4, sc)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        state["off_x"] = cw * 0.5 - cx * state["scale"]
        if state["y_up"]:
            state["off_y"] = ch * 0.5 + cy * state["scale"]
        else:
            state["off_y"] = ch * 0.5 - cy * state["scale"]
        st_zoom_var.set(f"Zoom: {int(state['scale'] * 100)}%")
        redraw()

    def zoom_by(factor: float, anchor: tuple[float, float] | None = None) -> None:
        cw = max(100, canvas.winfo_width())
        ch = max(100, canvas.winfo_height())
        ax, ay = anchor if anchor is not None else (cw * 0.5, ch * 0.5)
        wx, wy = _s2w(ax, ay)
        state["scale"] = max(1e-4, min(1000.0, state["scale"] * factor))
        sc = state["scale"]
        state["off_x"] = ax - wx * sc
        state["off_y"] = (ay + wy * sc) if state["y_up"] else (ay - wy * sc)
        st_zoom_var.set(f"Zoom: {int(sc * 100)}%")
        redraw()

    def _draw_grid(cw: int, ch: int) -> None:
        if not state["layers"]["grid"].get():
            return
        step = 28
        gcol = state["layer_colors"].get("grid", t["grid_major"])
        for idx, x in enumerate(range(0, cw + step, step)):
            col = gcol if idx % 4 == 0 else t["grid_minor"]
            canvas.create_line(x, 0, x, ch, fill=col)
        for idx, y in enumerate(range(0, ch + step, step)):
            col = gcol if idx % 4 == 0 else t["grid_minor"]
            canvas.create_line(0, y, cw, y, fill=col)

    def _draw_empty_banner(cw: int, ch: int, line1: str, line2: str) -> None:
        cx, cy = cw * 0.5, ch * 0.5
        canvas.create_rectangle(
            cx - 250, cy - 34, cx + 250, cy + 34,
            fill="#04120A", outline=t["layer_cell"], width=1,
        )
        canvas.create_text(cx, cy - 10, text=line1, fill=t["layer_clk"], font=f_mono_b)
        canvas.create_text(cx, cy + 12, text=line2, fill=t["layer_label"], font=f_mono_sm)

    def _redraw_schematic(cw: int, ch: int) -> None:
        state["y_up"] = False
        paths = state["paths"]
        if not paths:
            state["scene_bounds"] = (0.0, 0.0, 800.0, 420.0)
            _draw_empty_banner(
                cw, ch,
                "NO TIMING PATH LOADED",
                "Use File > Load (.lib/.v/.sdc) or run eval_timing in Console",
            )
            return
        idx = max(0, min(len(paths) - 1, state["path_idx"]))
        path_data = paths[idx]
        scene = _gui_schematic_scene(path_data)
        state["scene_bounds"] = (0.0, 0.0, scene["width"], scene["height"])
        sc = state["scale"]
        lc = state["layer_colors"]
        show_lbl = bool(state["layers"]["labels"].get())
        show_dly = bool(state["show_delays"].get()) and state["layers"]["delays"].get()
        show_net_names = bool(state["show_nets"].get())
        sel = state["selected"]
        sel_pin_id = sel[1] if (sel is not None and sel[0] == "pin") else INVALID_ID
        sel_net_id = sel[1] if (sel is not None and sel[0] == "net") else INVALID_ID

        # Header CAD overlay inside black viewport
        slack_str = rpc.fmt_time(path_data["slack_ps"])
        hdr = (
            f"PATH #{idx + 1} [{path_data['bound'].upper()}]   "
            f"SLACK: {slack_str}   STAGES: {path_data['stage_count']}   "
            f"GATES: {len(scene['nodes'])}"
        )
        canvas.create_text(10, 12, text=hdr, fill=t["layer_clk"], font=f_mono_b, anchor="w")

        # Draw routed exact pin-to-pin orthogonal nets first
        if state["layers"]["nets"].get() or state["layers"]["crit_path"].get():
            for edge in scene["edges"]:
                is_clk = edge["is_clk"]
                if is_clk and not state["layers"]["clocks"].get():
                    continue
                spts = [_w2s(wx, wy) for wx, wy in edge["pts"]]
                flat = [c for pt in spts for c in pt]
                is_net_sel = sel_net_id != INVALID_ID and edge["net_id"] == sel_net_id
                col = (
                    lc["clocks"]
                    if (is_clk or is_net_sel)
                    else (lc["crit_path"] if state["layers"]["crit_path"].get() else lc["nets"])
                )
                lw_net = 3 if is_net_sel else (2 if sc >= 0.45 else 1)
                canvas.create_line(*flat, fill=col, width=lw_net)
                state["net_hits"].append(
                    {
                        "pts": spts,
                        "net_id": edge["net_id"],
                        "net_name": edge["net_name"],
                        "net_short": edge["net_short"],
                        "delay_ps": edge["delay_ps"],
                        "edge": edge["edge"],
                        "src_pin": edge["src_pin"],
                        "dst_pin": edge["dst_pin"],
                    }
                )
                # Label net name above & delay below horizontal gap segment when wide enough
                if len(spts) >= 2 and sc >= 0.50:
                    seg_len = abs(spts[1][0] - spts[0][0])
                    if len(spts) == 2 and seg_len >= 56:
                        mx = (spts[0][0] + spts[1][0]) * 0.5
                        my = spts[0][1]
                        if show_net_names and edge["net_short"]:
                            canvas.create_text(
                                mx, my - 9, text=edge["net_short"][:18],
                                fill=t["layer_net"], font=f_mono_sm,
                            )
                        if show_dly and sc >= 0.58:
                            d_str = rpc.fmt_time(edge["delay_ps"])
                            canvas.create_text(
                                mx, my + 10, text=f"{edge['edge']} {d_str}",
                                fill=t["layer_delay"], font=f_mono_sm,
                            )

        # Draw IEEE/MIL-STD cell / FF / port CAD symbols with exact real pins
        for node in scene["nodes"]:
            is_port = node["is_port"]
            is_seq = node["is_seq"]
            if is_port and not state["layers"]["ports"].get():
                continue
            if is_seq and not state["layers"]["seq"].get():
                continue
            if not is_port and not is_seq and not state["layers"]["cells"].get():
                continue

            x0, y0 = _w2s(node["x"], node["y"])
            x1, y1 = _w2s(node["x"] + node["w"], node["y"] + node["h"])
            is_sel = (
                sel is not None
                and (
                    (is_port and sel[0] == "port" and sel[1] == node["in_pin_id"])
                    or (not is_port and sel[0] == "inst" and sel[1] == node["inst_id"])
                )
            )
            outline = t["layer_crit"] if is_sel else (
                t["layer_port"] if is_port else (t["layer_seq"] if is_seq else t["layer_cell"])
            )
            fill = t["layer_seq_fill"] if is_seq else t["layer_cell_fill"]
            lw = 2 if is_sel else 1
            sym = node["sym"]

            _draw_gate_symbol(
                canvas, sym, x0, y0, x1, y1, fill, outline, lw, t,
                is_sel=is_sel, in_pin=node["in_pin"], out_pin=node["out_pin"],
                sc=sc, f_mono_sm=f_mono_sm, show_lbl=show_lbl,
                node=node, w2s=_w2s, pin_hit_out=state["pin_hits"],
                sel_pin_id=sel_pin_id,
            )
            if show_lbl and sc >= 0.38:
                canvas.create_text(
                    (x0 + x1) * 0.5, y0 - 12,
                    text=node["short_name"][:30], fill=t["layer_label"], font=f_mono_sm,
                )
                ref_y = (y0 + y1) * 0.5 if sym["kind"] == "port" else (
                    (y1 + 20) if sym["kind"] == "dff" and node.get("aux_pins") else (y1 + 11)
                )
                canvas.create_text(
                    (x0 + x1) * 0.5, ref_y,
                    text=node["ref_name"][:22], fill=t["layer_port"], font=f_mono_sm,
                )
            if show_dly and sc >= 0.48 and not is_port:
                arr_txt = rpc.fmt_time(node["out_arr_ps"])
                at_y = (y1 + 33) if sym["kind"] == "dff" and node.get("aux_pins") else (y1 + 24)
                canvas.create_text(
                    (x0 + x1) * 0.5, at_y,
                    text=f"AT {arr_txt}", fill=t["layer_delay"], font=f_mono_sm,
                )

            kind = "port" if is_port else "inst"
            oid = node["in_pin_id"] if is_port else node["inst_id"]
            state["hit_boxes"].append((x0, y0, x1, y1, kind, oid, node["inst_name"], node))

        # Store current primary scene nodes by key for additive cone expansion layout.
        base_by_key: dict[int, dict[str, Any]] = {}
        for bn in scene["nodes"]:
            bk = -(bn["in_pin_id"] + 1) if bn["is_port"] else bn["inst_id"]
            base_by_key[bk] = bn
        state["base_nodes_by_key"] = base_by_key

        # Draw expanded fanin/fanout edges & gates in crisp engineering green!
        if state["extra_nodes"] or state["extra_edges"]:
            all_nodes: dict[int, dict[str, Any]] = dict(base_by_key)
            all_nodes.update(state["extra_nodes"])
            if state["layers"]["nets"].get():
                for ee in state["extra_edges"]:
                    sn = all_nodes.get(ee["src_key"])
                    dn = all_nodes.get(ee["dst_key"])
                    if sn is None or dn is None:
                        continue
                    pa = sn.get("pin_anchors", {}).get(ee["src_pin"])
                    pb = dn.get("pin_anchors", {}).get(ee["dst_pin"])
                    x0w, y0w = (pa["x"], pa["y"]) if pa else (sn["x"] + sn["w"], sn["cy"])
                    x1w, y1w = (pb["x"], pb["y"]) if pb else (dn["x"], dn["cy"])
                    if x1w >= x0w + 8.0:
                        mxw = (x0w + x1w) * 0.5
                        wpts = [(x0w, y0w), (mxw, y0w), (mxw, y1w), (x1w, y1w)]
                    else:
                        mid_yw = min(sn["y"], dn["y"]) - 24.0
                        wpts = [
                            (x0w, y0w), (x0w + 18.0, y0w), (x0w + 18.0, mid_yw),
                            (x1w - 18.0, mid_yw), (x1w - 18.0, y1w), (x1w, y1w),
                        ]
                    spts = [_w2s(wx, wy) for wx, wy in wpts]
                    flat = [c for pt in spts for c in pt]
                    is_nsel = sel_net_id != INVALID_ID and ee["net_id"] == sel_net_id
                    ncol = t["layer_clk"] if (ee["is_clk"] or is_nsel) else t["layer_net"]
                    canvas.create_line(
                        *flat, fill=ncol, width=3 if is_nsel else 1, dash=() if is_nsel else (5, 2)
                    )
                    state["net_hits"].append(
                        {
                            "pts": spts, "net_id": ee["net_id"], "net_name": ee["net_name"],
                            "net_short": ee["net_short"], "delay_ps": math.nan, "edge": "",
                            "src_pin": ee["src_pin"], "dst_pin": ee["dst_pin"],
                        }
                    )
                    if show_net_names and sc >= 0.52 and ee["net_short"] and len(spts) >= 4:
                        mx_s = spts[1][0]
                        my_s = (spts[1][1] + spts[2][1]) * 0.5
                        canvas.create_text(
                            mx_s, my_s - 6, text=ee["net_short"][:16],
                            fill=t["layer_delay"], font=f_mono_sm,
                        )

            for ex_node in state["extra_nodes"].values():
                is_port = ex_node["is_port"]
                is_seq = ex_node["is_seq"]
                x0, y0 = _w2s(ex_node["x"], ex_node["y"])
                x1, y1 = _w2s(ex_node["x"] + ex_node["w"], ex_node["y"] + ex_node["h"])
                is_sel = sel is not None and (
                    (is_port and sel[0] == "port" and sel[1] == ex_node["in_pin_id"])
                    or (not is_port and sel[0] == "inst" and sel[1] == ex_node["inst_id"])
                )
                outline = t["layer_crit"] if is_sel else t["layer_delay"]
                fill = t["layer_seq_fill"] if is_seq else "#05190E"
                _draw_gate_symbol(
                    canvas, ex_node["sym"], x0, y0, x1, y1, fill, outline, 2 if is_sel else 1, t,
                    is_sel=is_sel, in_pin=ex_node["in_pin"], out_pin=ex_node["out_pin"],
                    sc=sc, f_mono_sm=f_mono_sm, show_lbl=show_lbl,
                    node=ex_node, w2s=_w2s, pin_hit_out=state["pin_hits"],
                    sel_pin_id=sel_pin_id,
                )
                if show_lbl and sc >= 0.38:
                    canvas.create_text(
                        (x0 + x1) * 0.5, y0 - 12, text=ex_node["short_name"][:30],
                        fill=t["layer_delay"], font=f_mono_sm,
                    )
                    ry = (y0 + y1) * 0.5 if ex_node["sym"]["kind"] == "port" else (y1 + 11)
                    canvas.create_text(
                        (x0 + x1) * 0.5, ry, text=ex_node["ref_name"][:22],
                        fill=t["layer_port"], font=f_mono_sm,
                    )
                ek = "port" if is_port else "inst"
                eoid = ex_node["in_pin_id"] if is_port else ex_node["inst_id"]
                state["hit_boxes"].append(
                    (x0, y0, x1, y1, ek, eoid, ex_node["inst_name"], ex_node)
                )

            for ov in state["extra_overflow"]:
                for ph in state["pin_hits"]:
                    if ph["id"] == ov["pin_id"]:
                        canvas.create_text(
                            ph["x"] + 8, ph["y"] + 12,
                            text=f"+{ov['extra_count']} more on {ov['net_short']}",
                            fill=t["layer_clk"], font=f_mono_sm, anchor="w",
                        )
                        break

    def _redraw_layout(cw: int, ch: int) -> None:
        state["y_up"] = True
        scene = _ensure_layout_cache()
        if not scene["has_layout"]:
            state["scene_bounds"] = (0.0, 0.0, 800.0, 420.0)
            _draw_empty_banner(
                cw, ch,
                "NO PHYSICAL DEF / LEF / GDS LOADED",
                "Use File > Load DEF / LEF / GDSII... or switch to Schematic",
            )
            return

        lc = state["layer_colors"]
        mvars = state["mask_layer_vars"]
        mcols = state["mask_layer_colors"]
        src = scene.get("source", "def")
        die = scene["die"]
        state["scene_bounds"] = scene.get("view_box") or die
        show_lbl = bool(state["layers"]["labels"].get())

        if src == "gds":
            lcolors = {
                lk: mcols.get(lk, col) for lk, col, _c in scene.get("layer_entries", [])
            }
            # Draw placed SREF cell instances first
            if state["layers"]["cells"].get() and (
                "SREF_CELLS" not in mvars or mvars["SREF_CELLS"].get()
            ):
                scol = lcolors.get("SREF_CELLS", lc["cells"])
                for sname, bx0, by0, bx1, by1 in scene.get("gds_srefs", []):
                    sx0, sy0 = _w2s(bx0, by1)
                    sx1, sy1 = _w2s(bx1, by0)
                    if abs(sx1 - sx0) < 0.7 and abs(sy1 - sy0) < 0.7:
                        continue
                    canvas.create_rectangle(
                        sx0, sy0, sx1, sy1, fill="#05180D", outline=scol, width=1
                    )
                    if show_lbl and (sx1 - sx0) >= 48:
                        canvas.create_text(
                            (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5,
                            text=sname.rsplit("__", 1)[-1][:12],
                            fill=lc["labels"], font=f_mono_sm,
                        )
            # Draw top-level GDS polygons / power rails / routing
            for sh in scene.get("gds_shapes", []):
                lk = sh["layer"]
                if lk in mvars and not mvars[lk].get():
                    continue
                col = lcolors.get(lk, lc["nets"])
                rect = sh.get("rect")
                if rect is not None:
                    sx0, sy0 = _w2s(rect[0], rect[3])
                    sx1, sy1 = _w2s(rect[2], rect[1])
                    if abs(sx1 - sx0) < 0.6 and abs(sy1 - sy0) < 0.6:
                        continue
                    canvas.create_rectangle(sx0, sy0, sx1, sy1, fill="", outline=col, width=1)
                else:
                    spts = [_w2s(wx, wy) for wx, wy in sh["pts"]]
                    flat = [c for pt in spts for c in pt]
                    if sh["kind"] == "boundary" and len(flat) >= 6:
                        canvas.create_polygon(*flat, fill="", outline=col, width=1)
                    elif len(flat) >= 4:
                        canvas.create_line(*flat, fill=col, width=1)
            canvas.create_text(
                10, 12,
                text=(
                    f"GDSII TOP: {scene.get('top_struct', '?')}   "
                    f"SREF CELLS: {len(scene.get('gds_srefs', []))}   "
                    f"SHAPES: {len(scene.get('gds_shapes', []))}"
                ),
                fill=t["layer_clk"], font=f_mono_b, anchor="w",
            )
            return

        if src == "lef":
            m_pin_col = mcols.get("Metal1", lc["ports"])
            for mname, x0, y0, x1, y1, _npins, pshapes, oshapes in scene.get("lef_macros", []):
                sx0, sy0 = _w2s(x0, y1)
                sx1, sy1 = _w2s(x1, y0)
                if state["layers"]["cells"].get():
                    canvas.create_rectangle(
                        sx0, sy0, sx1, sy1, fill=t["layer_cell_fill"],
                        outline=lc["cells"], width=1,
                    )
                if state["layers"]["blockages"].get() and (sx1 - sx0) >= 12:
                    for ox0, oy0, ox1, oy1 in oshapes:
                        ax0, ay0 = _w2s(x0 + ox0, y0 + oy1)
                        ax1, ay1 = _w2s(x0 + ox1, y0 + oy0)
                        canvas.create_rectangle(
                            ax0, ay0, ax1, ay1, fill=lc["blockages"],
                            stipple="gray25", outline="",
                        )
                if state["layers"]["ports"].get() and (sx1 - sx0) >= 10:
                    for plk, px0, py0, px1, py1 in pshapes:
                        if plk in mvars and not mvars[plk].get():
                            continue
                        ax0, ay0 = _w2s(x0 + px0, y0 + py1)
                        ax1, ay1 = _w2s(x0 + px1, y0 + py0)
                        canvas.create_rectangle(
                            ax0, ay0, ax1, ay1, fill="",
                            outline=mcols.get(plk, m_pin_col), width=1,
                        )
                if show_lbl and (sx1 - sx0) >= 34:
                    max_ch = max(4, int((sx1 - sx0) / 6.5))
                    canvas.create_text(
                        (sx0 + sx1) * 0.5, sy1 + 7,
                        text=mname[:max_ch], fill=lc["labels"], font=f_mono_sm,
                    )
            canvas.create_text(
                10, 12,
                text=f"LEF MACRO LIBRARY   MACROS: {len(scene.get('lef_macros', []))}",
                fill=t["layer_clk"], font=f_mono_b, anchor="w",
            )
            return

        # DEF / DB physical view
        if state["layers"]["rows"].get():
            rcol = lc["rows"]
            for row_t in scene["rows"]:
                rx0, ry0, rx1, ry1 = row_t[0], row_t[1], row_t[2], row_t[3]
                ns = int(row_t[4]) if len(row_t) > 4 else 1
                sx0, sy0 = _w2s(rx0, ry1)
                sx1, sy1 = _w2s(rx1, ry0)
                canvas.create_rectangle(
                    sx0, sy0, sx1, sy1,
                    fill="#062112", stipple="gray25", outline=rcol, width=1,
                )
                # Draw individual site vertical tick marks when wide enough
                if ns > 1 and (sx1 - sx0) / ns >= 3.0:
                    step_px = (sx1 - sx0) / ns
                    for si in range(1, min(ns, 200)):
                        tx = sx0 + si * step_px
                        canvas.create_line(tx, sy0, tx, sy1, fill=rcol)
        if state["layers"]["nets"].get() and state["scale"] >= 0.45:
            for tr in scene.get("tracks", []):
                lk = tr["layer"]
                if lk in mvars and not mvars[lk].get():
                    continue
                tcol = mcols.get(lk, "#0E3F24")
                step_stride = max(1, tr["count"] // 24)
                for k in range(0, tr["count"], step_stride):
                    pos_w = tr["start"] + k * tr["step"]
                    if tr["orient"] == "Y":
                        if die[1] <= pos_w <= die[3]:
                            a0, b0 = _w2s(die[0], pos_w)
                            a1, b1 = _w2s(die[2], pos_w)
                            canvas.create_line(a0, b0, a1, b1, fill=tcol, dash=(1, 4))
                    elif die[0] <= pos_w <= die[2]:
                        a0, b0 = _w2s(pos_w, die[1])
                        a1, b1 = _w2s(pos_w, die[3])
                        canvas.create_line(a0, b0, a1, b1, fill=tcol, dash=(1, 4))
        if state["layers"]["blockages"].get():
            for bx0, by0, bx1, by1 in scene["blockages"]:
                sx0, sy0 = _w2s(bx0, by1)
                sx1, sy1 = _w2s(bx1, by0)
                canvas.create_rectangle(
                    sx0, sy0, sx1, sy1, fill=lc["blockages"],
                    stipple="gray25", outline=lc["cells"],
                )
        for c in scene.get("def_comps", []):
            if c["is_seq"] and not state["layers"]["seq"].get():
                continue
            if not c["is_seq"] and not state["layers"]["cells"].get():
                continue
            sx0, sy0 = _w2s(c["x0"], c["y1"])
            sx1, sy1 = _w2s(c["x1"], c["y0"])
            col = lc["seq"] if c["is_seq"] else (
                t["grid_major"] if c["is_fill"] else lc["cells"]
            )
            canvas.create_rectangle(
                sx0, sy0, sx1, sy1,
                fill=t["layer_seq_fill"] if c["is_seq"] else t["layer_cell_fill"],
                outline=col, width=1,
            )
            state["hit_boxes"].append((sx0, sy0, sx1, sy1, "inst", INVALID_ID, c["name"], None))
            if show_lbl and (sx1 - sx0) >= 28:
                canvas.create_text(
                    (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5,
                    text=c["name"][:10], fill=lc["labels"], font=f_mono_sm,
                )
        if state["layers"]["ports"].get():
            pcol = lc["ports"]
            for pt in scene.get("def_pins", []):
                lk = pt["layer"]
                if lk in mvars and not mvars[lk].get():
                    continue
                sx, sy = _w2s(pt["x"], pt["y"])
                canvas.create_rectangle(
                    sx - 3, sy - 3, sx + 3, sy + 3,
                    fill=mcols.get(lk, pcol), outline=lc["die"], width=1,
                )
                if show_lbl and state["scale"] >= 1.1:
                    canvas.create_text(
                        sx + 5, sy, text=pt["name"], fill=lc["labels"],
                        font=f_mono_sm, anchor="w",
                    )
        sel = state["selected"]
        for iid, cx0, cy0, cx1, cy1, is_seq, is_spare in scene["cells"]:
            if is_spare and not state["layers"]["spares"].get():
                continue
            if is_seq and not state["layers"]["seq"].get():
                continue
            if not is_seq and not is_spare and not state["layers"]["cells"].get():
                continue
            sx0, sy0 = _w2s(cx0, cy1)
            sx1, sy1 = _w2s(cx1, cy0)
            is_sel = sel is not None and sel[0] == "inst" and sel[1] == iid
            col = (
                lc["crit_path"]
                if is_sel
                else (lc["spares"] if is_spare else (lc["seq"] if is_seq else lc["cells"]))
            )
            canvas.create_rectangle(
                sx0, sy0, sx1, sy1,
                fill=t["layer_seq_fill"] if is_seq else t["layer_cell_fill"],
                outline=col, width=2 if is_sel else 1,
            )
            state["hit_boxes"].append((sx0, sy0, sx1, sy1, "inst", iid, f"inst#{iid}", None))
        if state["layers"]["die"].get():
            sx0, sy0 = _w2s(die[0], die[3])
            sx1, sy1 = _w2s(die[2], die[1])
            canvas.create_rectangle(sx0, sy0, sx1, sy1, outline=lc["die"], width=1)
        if state["layers"]["crit_path"].get() and len(scene["flightline"]) >= 2:
            flat_f: list[float] = []
            for fx, fy in scene["flightline"]:
                sx, sy = _w2s(fx, fy)
                flat_f.extend((sx, sy))
            canvas.create_line(*flat_f, fill=lc["crit_path"], width=2)
            for fx, fy in scene["flightline"]:
                sx, sy = _w2s(fx, fy)
                canvas.create_oval(
                    sx - 3, sy - 3, sx + 3, sy + 3, fill=t["layer_clk"], outline=lc["crit_path"]
                )

    def _redraw_histogram(cw: int, ch: int) -> None:
        state["y_up"] = False
        hist = rpc.histogram(state["bound"], 16)
        if not hist["bins"]:
            _draw_empty_banner(
                cw, ch,
                "NO ENDPOINT SLACKS AVAILABLE",
                "Load design + SDC and run eval_timing to view slack distribution",
            )
            return
        pad_l, pad_r, pad_t, pad_b = 64, 34, 42, 62
        pw = max(100, cw - pad_l - pad_r)
        ph = max(80, ch - pad_t - pad_b)
        max_c = max(1, max(b["count"] for b in hist["bins"]))
        canvas.create_text(
            pad_l, 16,
            text=(
                f"ENDPOINT SLACK HISTOGRAM [{state['bound'].upper()}]   "
                f"N={hist['count']}   MIN={rpc.fmt_time( hist['min_ps'])}   "
                f"MAX={rpc.fmt_time( hist['max_ps'])}"
            ),
            fill=t["layer_clk"], font=f_mono_b, anchor="w",
        )
        canvas.create_line(pad_l, pad_t, pad_l, pad_t + ph, fill=t["layer_die"])
        canvas.create_line(pad_l, pad_t + ph, pad_l + pw, pad_t + ph, fill=t["layer_die"])
        bw = pw / len(hist["bins"])
        for i, b in enumerate(hist["bins"]):
            bh = (b["count"] / max_c) * (ph - 12)
            x0 = pad_l + i * bw + 3
            x1 = pad_l + (i + 1) * bw - 3
            y1 = pad_t + ph
            y0 = y1 - bh
            if b["failing"]:
                canvas.create_rectangle(
                    x0, y0, x1, y1, fill="#0D2B19", stipple="gray50",
                    outline=t["layer_crit"], width=2,
                )
            else:
                canvas.create_rectangle(
                    x0, y0, x1, y1, fill=t["green"], outline=t["layer_clk"], width=1,
                )
            if b["count"] > 0:
                canvas.create_text(
                    (x0 + x1) * 0.5, y0 - 8, text=str(b["count"]),
                    fill=t["layer_label"], font=f_mono_sm,
                )
            if i % 2 == 0:
                lbl = rpc.fmt_time( b["lo_ps"]).split()[0]
                canvas.create_text(
                    (x0 + x1) * 0.5, y1 + 12, text=lbl,
                    fill=t["layer_delay"], font=f_mono_sm,
                )

    def redraw() -> None:
        canvas.delete("all")
        state["hit_boxes"].clear()
        state["pin_hits"].clear()
        state["net_hits"].clear()
        cw = max(100, canvas.winfo_width())
        ch = max(100, canvas.winfo_height())
        _draw_grid(cw, ch)
        cur_mode = state["mode"]
        if cur_mode == "schematic":
            _redraw_schematic(cw, ch)
        elif cur_mode == "layout":
            _redraw_layout(cw, ch)
        else:
            _redraw_histogram(cw, ch)
        canvas.create_text(
            cw - 10, 12,
            text=f"Open_Timing_ECO {__version__} · ps/pF/um",
            fill=t["grid_major"], font=f_mono_sm, anchor="ne",
        )
        _draw_hover_and_ruler()

    # ------------------------------------------------------------------
    # Refreshers & Event Wiring
    # ------------------------------------------------------------------
    def _inspect_object(kind: str, oid: int, label: str = "") -> None:
        name = label or f"{kind}#{oid}"
        state["selected"] = (kind, oid, name)
        st_sel_var.set(f"Sel: {name[:24]}")
        prop_tv.delete(*prop_tv.get_children())
        for attr, val in rpc.props(kind, oid):
            prop_tv.insert("", "end", values=(attr, val))
        redraw()

    def _clear_selection() -> None:
        state["selected"] = None
        st_sel_var.set("Sel: None")
        prop_tv.delete(*prop_tv.get_children())
        redraw()

    def _switch_mode(new_mode: str) -> None:
        state["mode"] = new_mode
        mode_var.set(new_mode)
        fit_view()

    def _clear_expanded_cone() -> None:
        state["extra_nodes"].clear()
        state["extra_edges"].clear()
        state["extra_overflow"].clear()

    def _switch_bound(new_bound: str) -> None:
        state["bound"] = new_bound
        bound_var.set(new_bound)
        state["path_idx"] = 0
        path_num_var.set("1")
        _clear_expanded_cone()
        refresh_paths_table()
        fit_view()

    def _toggle_grid() -> None:
        cur = bool(state["layers"]["grid"].get())
        state["layers"]["grid"].set(not cur)
        _sync_grid_label()

    def _select_path_num() -> None:
        try:
            n = int(path_num_var.get())
        except ValueError:
            n = 1
        state["path_idx"] = max(0, min(max(0, len(state["paths"]) - 1), n - 1))
        path_num_var.set(str(state["path_idx"] + 1))
        _clear_expanded_cone()
        _populate_stages()
        fit_view()

    def _build_extra_node_geom(nd: dict[str, Any], wx: float, wy: float) -> dict[str, Any]:
        sym = nd["sym"]
        kind = sym["kind"]
        stub = 22.0
        if nd["is_port"]:
            w, h = 86.0, 28.0
            left_ins, aux_pins, outs = [], [], []
        else:
            left_ins, aux_pins, outs = _order_inst_pins(nd.get("inst_pins", []), kind)
            n_l = max(1, len(left_ins))
            if kind in ("aoi", "ao", "oai", "oa"):
                w, h = 146.0, max(86.0, 28.0 + 22.0 * n_l)
            elif kind == "dff":
                w, h = 136.0, max(70.0, 18.0 * n_l + 16.0)
            elif kind in ("inv", "buf"):
                w, h = 96.0, 46.0
            else:
                w, h = (114.0 if n_l <= 2 else 124.0), max(56.0, 20.0 + 16.0 * n_l)
        nd = dict(nd)
        nd.update(
            {
                "x": wx, "y": wy, "w": w, "h": h, "cx": wx + w * 0.5, "cy": wy + h * 0.5,
                "stub": stub, "left_ins": left_ins, "aux_pins": aux_pins, "out_pins": outs,
                "total_pin_count": len(left_ins) + len(aux_pins) + len(outs),
            }
        )
        anchors: dict[str, dict[str, Any]] = {}
        if nd["is_port"]:
            for pk, px, sd, dr in (
                (nd["in_pin"], wx, "left", "in"), (nd["out_pin"], wx + w, "right", "out")
            ):
                anchors[pk] = {
                    "x": px, "y": wy + h * 0.5, "side": sd, "dir": dr, "id": nd["in_pin_id"],
                    "short": pk, "name": nd["inst_name"], "net_id": nd["out_net_id"],
                    "net_short": nd["out_net_short"], "is_inv": False,
                    "is_clk": nd["is_clk"], "arr_ps": math.nan,
                }
        elif kind in ("aoi", "ao", "oai", "oa"):
            grp_lists, grp_sizes = _split_compound_pins(left_ins, sym["groups"])
            nd["sym"] = dict(sym, groups=grp_sizes)
            nd["compound_groups"] = grp_lists
            slot_h = (h * 0.90) / max(1, len(grp_lists))
            for gi, gpins in enumerate(grp_lists):
                gy0 = wy + h * 0.05 + gi * slot_h + 2.0
                gy1 = gy0 + slot_h - 4.0
                for k, p in enumerate(gpins):
                    py = (gy0 + gy1) * 0.5 if len(gpins) == 1 else (
                        gy0 + (gy1 - gy0) * (0.28 + 0.44 * k / (len(gpins) - 1))
                    )
                    anchors[p["short"]] = {
                        "x": wx, "y": py, "side": "left", "dir": "in", **p, "arr_ps": math.nan
                    }
        else:
            for k, p in enumerate(left_ins):
                py = wy + h * 0.5 if len(left_ins) == 1 else (
                    wy + h * (0.19 + 0.62 * k / (len(left_ins) - 1))
                )
                anchors[p["short"]] = {
                    "x": wx, "y": py, "side": "left", "dir": "in", **p, "arr_ps": math.nan
                }
        for k, p in enumerate(aux_pins):
            px = wx + stub + (w - 2.0 * stub) * ((k + 1) / (len(aux_pins) + 1))
            anchors[p["short"]] = {
                "x": px, "y": wy + h + 8.0, "side": "bottom", "dir": "in", **p, "arr_ps": math.nan
            }
        for k, p in enumerate(outs):
            py = wy + h * 0.5 if len(outs) == 1 else (
                wy + h * (0.28 + 0.44 * k / (len(outs) - 1))
            )
            anchors[p["short"]] = {
                "x": wx + w, "y": py, "side": "right", "dir": "out", **p, "arr_ps": math.nan
            }
        nd["pin_anchors"] = anchors
        return nd

    def _expand_pin_cone(
        pin_id: int, direction: str = "auto", max_hops: int = 1
    ) -> None:
        if state["mode"] != "schematic":
            _switch_mode("schematic")
        res = rpc.cone_expand(pin_id, direction=direction, max_hops=max_hops, max_neighbors=8)
        new_nodes = res.get("nodes", [])
        new_edges = res.get("edges", [])
        base_map = state.get("base_nodes_by_key", {})
        occupied: list[tuple[float, float, float, float]] = [
            (n["x"] - 16, n["y"] - 26, n["x"] + n["w"] + 16, n["y"] + n["h"] + 42)
            for n in list(base_map.values()) + list(state["extra_nodes"].values())
        ]

        def _free_spot(x: float, y: float, w: float, h: float, step_y: float) -> float:
            for _ in range(40):
                clash = any(
                    not (x + w < ox0 or x > ox1 or y + h < oy0 or y > oy1)
                    for ox0, oy0, ox1, oy1 in occupied
                )
                if not clash:
                    return y
                y += step_y
            return y

        placed_cnt = 0
        for nd in new_nodes:
            key = nd["key"]
            if key in base_map or key in state["extra_nodes"]:
                continue
            anc = base_map.get(nd.get("anchor_key")) or state["extra_nodes"].get(
                nd.get("anchor_key")
            )
            if anc is None:
                anc = base_map.get(res.get("origin_key"))
            depth = int(nd.get("cone_depth", 1))
            side = nd.get("cone_side", "right")
            est_w, est_h = 148.0, 96.0
            if anc is not None:
                bx = (
                    anc["x"] - depth * 225.0
                    if side == "left"
                    else anc["x"] + anc["w"] + depth * 92.0 + (depth - 1) * 140.0
                )
                by = anc["y"] - 118.0 if side == "right" else anc["y"] - 108.0
            else:
                bx, by = 60.0, 60.0
            wy = _free_spot(bx, by, est_w, est_h, 128.0)
            laid = _build_extra_node_geom(nd, bx, wy)
            state["extra_nodes"][key] = laid
            occupied.append(
                (
                    laid["x"] - 16,
                    laid["y"] - 26,
                    laid["x"] + laid["w"] + 16,
                    laid["y"] + laid["h"] + 42,
                )
            )
            placed_cnt += 1

        seen_e = {(e["src_pin_id"], e["dst_pin_id"]) for e in state["extra_edges"]}
        for ee in new_edges:
            sig = (ee["src_pin_id"], ee["dst_pin_id"])
            if sig not in seen_e:
                seen_e.add(sig)
                state["extra_edges"].append(ee)
        state["extra_overflow"].extend(res.get("overflow", []))

        msg = (
            f"Expanded {res['expanded_dir'].upper()} from {res['origin_pin_name']}: "
            f"+{placed_cnt} gate(s), {len(new_edges)} net link(s)"
        )
        if res.get("overflow"):
            ov0 = res["overflow"][0]
            msg += f"  [+{ov0['extra_count']} more on {ov0['net_short']}]"
        console_write(msg, "meta")
        st_hint_var.set(msg)
        redraw()

    def _trace_selected(direction: str) -> None:
        sel = state["selected"]
        if sel is None:
            st_hint_var.set("Select a pin or instance first to trace cone.")
            return
        if sel[0] == "pin":
            _expand_pin_cone(sel[1], direction=direction, max_hops=1)
        cmd = "trace_cone_in -to" if direction == "in" else "trace_cone_out -from"
        bottom_nb.select(tab_console)
        exec_cmd(f"{cmd} {sel[2]} -hops 3")

    def _populate_stages() -> None:
        stages_tv.delete(*stages_tv.get_children())
        paths = state["paths"]
        if not paths:
            return
        idx = max(0, min(len(paths) - 1, state["path_idx"]))
        for sg in paths[idx]["stages"]:
            stages_tv.insert(
                "", "end",
                values=(
                    sg["edge"],
                    rpc.fmt_time( sg["incr_ps"]),
                    rpc.fmt_time( sg["arr_ps"]),
                    rpc.fmt_time( sg["slew_ps"]),
                    sg["pin_name"],
                ),
            )

    def refresh_summary() -> None:
        ov = rpc.overview()
        st_top_var.set(f"Top: {ov['top'] or '(none)'}")
        sum_tv.delete(*sum_tv.get_children())
        for metric, val in ov["rows"]:
            sum_tv.insert("", "end", values=(metric, val))

    def refresh_paths_table() -> None:
        state["paths"] = rpc.paths(state["bound"], 25)
        paths_tv.delete(*paths_tv.get_children())
        for i, p in enumerate(state["paths"]):
            paths_tv.insert(
                "", "end", iid=str(i),
                values=(
                    i + 1,
                    rpc.fmt_time( p["slack_ps"]),
                    p["stage_count"],
                    p["start"],
                    p["end"],
                ),
            )
        if state["paths"]:
            state["path_idx"] = max(0, min(len(state["paths"]) - 1, state["path_idx"]))
            paths_tv.selection_set(str(state["path_idx"]))
        _populate_stages()

    def refresh_drc_table() -> None:
        drc_tv.delete(*drc_tv.get_children())
        for i, row in enumerate(rpc.drc(drc_filter_var.get())):
            drc_tv.insert(
                "", "end", iid=str(i),
                values=(
                    row["status"],
                    row["kind"],
                    row["pin"],
                    f"{row['limit']:.4f}",
                    f"{row['actual']:.4f}",
                    f"{row['slack']:.4f}",
                ),
            )

    def refresh_objects_table(*_args: Any) -> None:
        obj_tv.delete(*obj_tv.get_children())
        kind = obj_kind_var.get()
        rows = rpc.objects(kind, obj_filter_var.get(), 300)
        for row in rows:
            obj_tv.insert("", "end", iid=f"{kind}:{row['id']}", values=(row["id"], row["name"]))

    def refresh_all(*, refit: bool = False) -> None:
        state["layout_cache"] = None
        refresh_summary()
        refresh_paths_table()
        refresh_drc_table()
        refresh_objects_table()
        if state["mode"] == "layout":
            _ensure_layout_cache()
        else:
            _rebuild_layer_rows()
        if refit:
            fit_view()
        else:
            redraw()

    def _on_path_row(_evt: Any = None) -> None:
        sel = paths_tv.selection()
        if not sel:
            return
        state["path_idx"] = int(sel[0])
        path_num_var.set(str(state["path_idx"] + 1))
        _clear_expanded_cone()
        _populate_stages()
        fit_view()

    def _on_drc_row(_evt: Any = None) -> None:
        sel = drc_tv.selection()
        if not sel:
            return
        rows = rpc.drc(drc_filter_var.get())
        idx = int(sel[0])
        if 0 <= idx < len(rows):
            _inspect_object("pin", rows[idx]["pin_id"], rows[idx]["pin"])

    def _on_obj_row(_evt: Any = None) -> None:
        sel = obj_tv.selection()
        if not sel:
            return
        kind, oid_s = sel[0].split(":", 1)
        _inspect_object(kind, int(oid_s))

    def _on_obj_dbl(_evt: Any = None) -> None:
        sel = obj_tv.selection()
        if not sel:
            return
        kind, oid_s = sel[0].split(":", 1)
        vals = obj_tv.item(sel[0], "values")
        name = str(vals[1]) if len(vals) >= 2 else oid_s
        if kind in ("inst", "net", "pin", "port", "clk"):
            bottom_nb.select(tab_console)
            exec_cmd(f"show_{kind} {name}")

    def _snap_pin(sx: float, sy: float, max_px: float = 12.0) -> dict[str, Any] | None:
        best: dict[str, Any] | None = None
        best_d = max_px
        for ph in state["pin_hits"]:
            d = math.hypot(sx - ph["x"], sy - ph["y"])
            if d <= best_d:
                best_d = d
                best = ph
        return best

    def _hit_test(sx: float, sy: float) -> tuple[str, Any] | None:
        pin = _snap_pin(sx, sy, max_px=9.0)
        if pin is not None and pin["id"] != INVALID_ID:
            return ("pin", pin)
        best_net: dict[str, Any] | None = None
        best_nd = 6.0
        for nh in state["net_hits"]:
            pts = nh["pts"]
            for i in range(len(pts) - 1):
                d = _dist_point_to_segment(
                    sx, sy, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]
                )
                if d <= best_nd:
                    best_nd = d
                    best_net = nh
        if best_net is not None and best_net["net_id"] != INVALID_ID:
            return ("net", best_net)
        for x0, y0, x1, y1, kind, oid, label, node_ref in reversed(state["hit_boxes"]):
            if x0 <= sx <= x1 and y0 <= sy <= y1:
                return (
                    kind,
                    {"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                     "id": oid, "name": label, "node": node_ref},
                )
        return None

    def _lookup_pin_arrival_ps(pin_id: int) -> float:
        paths = state["paths"]
        if not paths or pin_id == INVALID_ID:
            return math.nan
        idx = max(0, min(len(paths) - 1, state["path_idx"]))
        for sg in paths[idx].get("stages", ()):
            if int(sg["pin_id"]) == pin_id:
                return float(sg["arr_ps"])
        return math.nan

    def _draw_hover_and_ruler() -> None:
        canvas.delete("eda_overlay")
        hov = state["hover"]
        if hov is not None and state["tool"] != "ruler":
            hkind, hobj = hov
            if hkind == "pin":
                px, py = hobj["x"], hobj["y"]
                canvas.create_rectangle(
                    px - 6, py - 6, px + 6, py + 6,
                    outline=t["layer_crit"], width=2, tags="eda_overlay",
                )
                canvas.create_oval(
                    px - 3, py - 3, px + 3, py + 3,
                    fill=t["layer_clk"], outline="", tags="eda_overlay",
                )
            elif hkind == "net":
                flat = [c for pt in hobj["pts"] for c in pt]
                canvas.create_line(
                    *flat, fill=t["layer_clk"], width=3, tags="eda_overlay"
                )
            else:
                canvas.create_rectangle(
                    hobj["x0"] - 3, hobj["y0"] - 3, hobj["x1"] + 3, hobj["y1"] + 3,
                    outline=t["layer_clk"], width=1, dash=(4, 2), tags="eda_overlay",
                )

        # Draw Ctrl+U Physical + Timing Ruler overlay!
        p1 = state["ruler_p1"]
        p2 = state["ruler_p2"]
        if p1 is not None and p2 is not None:
            sx1, sy1 = _w2s(p1[0], p1[1])
            sx2, sy2 = _w2s(p2[0], p2[1])
            canvas.create_line(
                sx1, sy1, sx2, sy2, fill=t["layer_crit"], width=1, dash=(5, 3),
                tags="eda_overlay",
            )
            canvas.create_line(
                sx1, sy1, sx2, sy1, fill=t["layer_clk"], width=1, dash=(2, 3),
                tags="eda_overlay",
            )
            canvas.create_line(
                sx2, sy1, sx2, sy2, fill=t["layer_clk"], width=1, dash=(2, 3),
                tags="eda_overlay",
            )
            for rx, ry in ((sx1, sy1), (sx2, sy2)):
                canvas.create_line(rx - 6, ry, rx + 6, ry, fill=t["layer_crit"],
                                   tags="eda_overlay")
                canvas.create_line(rx, ry - 6, rx, ry + 6, fill=t["layer_crit"],
                                   tags="eda_overlay")
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            eucl = math.hypot(dx, dy)
            manh = abs(dx) + abs(dy)
            unit_lbl = "um" if state["mode"] == "layout" else "u"
            phys_line = (
                f"dX={dx:+.2f}{unit_lbl}  dY={dy:+.2f}{unit_lbl}  "
                f"Dist={eucl:.2f}{unit_lbl}  Manh={manh:.2f}{unit_lbl}"
            )
            t1 = _lookup_pin_arrival_ps(p1[2]["id"]) if p1[2] else math.nan
            t2 = _lookup_pin_arrival_ps(p2[2]["id"]) if p2[2] else math.nan
            if math.isfinite(t1) and math.isfinite(t2):
                dt_ps = t2 - t1
                time_line = f"dT={dt_ps * 1e-3:+.4f} ns  ({dt_ps:+.1f} ps)  [pin-to-pin]"
            elif state["mode"] == "layout":
                # Informational rough RC estimate only when no timing pin is snapped
                est_ps = manh * 0.15
                time_line = f"dT_est~{est_ps * 1e-3:.4f} ns ({est_ps:.1f} ps) [snap pins for exact]"
            else:
                time_line = "dT: snap both ends to timing pins for exact ns/ps"
            bx, by = (sx1 + sx2) * 0.5 + 10, (sy1 + sy2) * 0.5 - 30
            box_w = max(280, len(phys_line) * 6.5, len(time_line) * 6.5)
            canvas.create_rectangle(
                bx, by, bx + box_w, by + 36, fill="#04120A",
                outline=t["layer_clk"], width=1, tags="eda_overlay",
            )
            canvas.create_text(
                bx + 6, by + 11, text=phys_line, fill=t["layer_label"],
                font=f_mono_sm, anchor="w", tags="eda_overlay",
            )
            canvas.create_text(
                bx + 6, by + 26, text=time_line, fill=t["layer_clk"],
                font=f_mono_sm, anchor="w", tags="eda_overlay",
            )

    def _toggle_ruler() -> None:
        if state["tool"] == "ruler":
            state["ruler_p1"] = None
            state["ruler_p2"] = None
            state["ruler_pinned"] = False
            _set_tool("select")
        else:
            state["ruler_p1"] = None
            state["ruler_p2"] = None
            state["ruler_pinned"] = False
            _set_tool("ruler")

    def _on_canvas_motion(evt: Any) -> None:
        wx, wy = _s2w(evt.x, evt.y)
        st_xy_var.set(f"XY {wx:.2f}, {wy:.2f}")
        if state["tool"] == "ruler":
            canvas.configure(cursor="crosshair")
            snap = _snap_pin(evt.x, evt.y, max_px=14.0)
            if snap is not None:
                wx, wy = _s2w(snap["x"], snap["y"])
            if state["ruler_p1"] is not None and not state["ruler_pinned"]:
                state["ruler_p2"] = (wx, wy, snap)
                _draw_hover_and_ruler()
            return
        if state["tool"] == "pan":
            canvas.configure(cursor="fleur")
            return
        if state["tool"] == "zoom_box":
            canvas.configure(cursor="plus")
            return

        hit = _hit_test(evt.x, evt.y)
        if hit != state["hover"]:
            state["hover"] = hit
            if hit is None:
                canvas.configure(cursor="left_ptr")
                st_hint_var.set(
                    "Hover pin/net/cell to highlight | Click to select | Ctrl+U ruler | F fit"
                )
            elif hit[0] == "pin":
                p = hit[1]
                canvas.configure(cursor="dotbox")
                st_hint_var.set(
                    f"PIN: {p['name']} ({p['dir']})  net={p['net_short'] or '(open)'}"
                )
            elif hit[0] == "net":
                n = hit[1]
                canvas.configure(cursor="diamond_cross")
                st_hint_var.set(
                    f"NET: {n['net_name']}  delay={rpc.fmt_time(n['delay_ps'])}  "
                    f"({n['src_pin']} -> {n['dst_pin']})"
                )
            else:
                obj = hit[1]
                nd = obj.get("node")
                canvas.configure(cursor="hand2")
                if nd is not None:
                    st_hint_var.set(
                        f"CELL: {obj['name']}  ({nd['ref_name']}, "
                        f"{nd.get('total_pin_count', 0)} pins)"
                    )
                else:
                    st_hint_var.set(f"{hit[0].upper()}: {obj['name']}")
            _draw_hover_and_ruler()

    def _on_canvas_down(evt: Any) -> None:
        _close_popups()
        if state["tool"] == "ruler":
            snap = _snap_pin(evt.x, evt.y, max_px=14.0)
            wx, wy = _s2w(snap["x"], snap["y"]) if snap else _s2w(evt.x, evt.y)
            if state["ruler_p1"] is None or state["ruler_pinned"]:
                state["ruler_p1"] = (wx, wy, snap)
                state["ruler_p2"] = (wx, wy, snap)
                state["ruler_pinned"] = False
            else:
                state["ruler_p2"] = (wx, wy, snap)
                state["ruler_pinned"] = True
            _draw_hover_and_ruler()
            return
        if state["tool"] == "zoom_box":
            state["zoom_box_start"] = (evt.x, evt.y)
            return
        if state["tool"] == "pan":
            state["pan_last"] = (evt.x, evt.y)
            return
        hit = _hit_test(evt.x, evt.y)
        if hit is not None:
            hkind, hobj = hit
            if hkind == "pin":
                _inspect_object("pin", hobj["id"], hobj["name"])
            elif hkind == "net":
                _inspect_object("net", hobj["net_id"], hobj["net_name"])
            else:
                _inspect_object(hkind, hobj["id"], hobj["name"])
            right_nb.select(tab_prop)
            return
        state["pan_last"] = (evt.x, evt.y)

    def _on_canvas_drag(evt: Any) -> None:
        if state["tool"] == "zoom_box" and state["zoom_box_start"] is not None:
            x0, y0 = state["zoom_box_start"]
            canvas.delete("zoom_box")
            canvas.create_rectangle(
                x0, y0, evt.x, evt.y, outline=t["layer_clk"],
                width=1, dash=(4, 2), tags="zoom_box",
            )
            return
        last = state["pan_last"]
        if last is None:
            return
        dx, dy = evt.x - last[0], evt.y - last[1]
        state["off_x"] += dx
        state["off_y"] += dy
        state["pan_last"] = (evt.x, evt.y)
        redraw()

    def _on_canvas_up(evt: Any) -> None:
        if state["tool"] == "zoom_box" and state["zoom_box_start"] is not None:
            x0, y0 = state["zoom_box_start"]
            state["zoom_box_start"] = None
            canvas.delete("zoom_box")
            if abs(evt.x - x0) >= 8 and abs(evt.y - y0) >= 8:
                wx0, wy0 = _s2w(min(x0, evt.x), min(y0, evt.y))
                wx1, wy1 = _s2w(max(x0, evt.x), max(y0, evt.y))
                cw = max(100, canvas.winfo_width())
                ch = max(100, canvas.winfo_height())
                bw = max(1.0, abs(wx1 - wx0))
                bh = max(1.0, abs(wy1 - wy0))
                state["scale"] = max(1e-4, min(1000.0, min(cw / bw, ch / bh) * 0.94))
                cx, cy = (wx0 + wx1) * 0.5, (wy0 + wy1) * 0.5
                state["off_x"] = cw * 0.5 - cx * state["scale"]
                state["off_y"] = (
                    ch * 0.5 + cy * state["scale"]
                    if state["y_up"]
                    else ch * 0.5 - cy * state["scale"]
                )
                st_zoom_var.set(f"Zoom: {int(state['scale'] * 100)}%")
                redraw()
            _set_tool("select")
            return
        state["pan_last"] = None

    def _on_canvas_wheel(evt: Any) -> None:
        if getattr(evt, "num", None) == 4 or getattr(evt, "delta", 0) > 0:
            zoom_by(1.15, (evt.x, evt.y))
        elif getattr(evt, "num", None) == 5 or getattr(evt, "delta", 0) < 0:
            zoom_by(0.87, (evt.x, evt.y))

    paths_tv.bind("<<TreeviewSelect>>", _on_path_row)
    drc_tv.bind("<<TreeviewSelect>>", _on_drc_row)
    obj_tv.bind("<<TreeviewSelect>>", _on_obj_row)
    obj_tv.bind("<Double-1>", _on_obj_dbl)
    obj_combo.bind("<<ComboboxSelected>>", refresh_objects_table)
    obj_filter_var.trace_add("write", refresh_objects_table)

    def _on_canvas_cfg(evt: Any) -> None:
        if (not state["did_initial_fit"]) and evt.width > 120 and evt.height > 120:
            state["did_initial_fit"] = True
            fit_view()
        else:
            redraw()
    canvas.bind("<Configure>", _on_canvas_cfg)
    canvas.bind("<Motion>", _on_canvas_motion)
    canvas.bind("<ButtonPress-1>", _on_canvas_down)
    canvas.bind("<B1-Motion>", _on_canvas_drag)
    canvas.bind("<ButtonRelease-1>", _on_canvas_up)
    canvas.bind("<ButtonPress-2>", lambda e: state.__setitem__("pan_last", (e.x, e.y)))
    canvas.bind("<B2-Motion>", _on_canvas_drag)
    canvas.bind("<ButtonRelease-2>", _on_canvas_up)
    def _on_canvas_dblclick(evt: Any) -> None:
        state["pan_last"] = None
        if state["mode"] != "schematic":
            return
        pin = _snap_pin(evt.x, evt.y, max_px=12.0)
        if pin is not None and pin["id"] != INVALID_ID:
            _inspect_object("pin", pin["id"], pin["name"])
            _expand_pin_cone(pin["id"], direction="auto", max_hops=1)
            return
        hit = _hit_test(evt.x, evt.y)
        if hit is not None and hit[0] == "inst":
            _inspect_object("inst", hit[1]["id"], hit[1]["name"])
            st_hint_var.set(
                f"Tip: double-click a pin dot on {hit[1]['name']} to expand fanin/fanout."
            )

    def _show_context_menu(evt: Any) -> None:
        _close_popups()
        hit = _hit_test(evt.x, evt.y)
        if hit is not None:
            hk, ho = hit
            if hk == "pin":
                _inspect_object("pin", ho["id"], ho["name"])
            elif hk == "net":
                _inspect_object("net", ho["net_id"], ho["net_name"])
            elif ho["id"] != INVALID_ID:
                _inspect_object(hk, ho["id"], ho["name"])

        target_pin_id = INVALID_ID
        target_name = ""
        target_kind = ""
        target_inst_id = INVALID_ID
        target_net_name = ""
        if hit is not None:
            hk, ho = hit
            target_kind = hk
            if hk == "pin":
                target_pin_id = ho["id"]
                target_name = ho["name"]
                target_net_name = ho.get("net_short", "")
            elif hk == "net":
                target_name = ho["net_name"]
                target_net_name = ho["net_short"]
            else:
                target_name = ho["name"]
                target_inst_id = ho["id"]
                nd = ho.get("node")
                if nd is not None:
                    target_pin_id = (
                        nd["in_pin_id"]
                        if nd.get("in_pin_id", INVALID_ID) != INVALID_ID
                        else nd.get("out_pin_id", INVALID_ID)
                    )

        def _remove_expanded() -> None:
            if target_inst_id in state["extra_nodes"]:
                state["extra_nodes"].pop(target_inst_id, None)
                state["extra_edges"] = [
                    e for e in state["extra_edges"]
                    if e["src_key"] != target_inst_id and e["dst_key"] != target_inst_id
                ]
                redraw()

        ff_sub: list[tuple[Any, ...]] = []
        if target_pin_id != INVALID_ID:
            ff_sub.extend([
                ("cmd", "Expand Fanin (1 Level)",
                 lambda p=target_pin_id: _expand_pin_cone(p, "in", 1), True),
                ("cmd", "Expand Fanout (1 Level)",
                 lambda p=target_pin_id: _expand_pin_cone(p, "out", 1), True),
                ("cmd", "Expand Fanin (2 Levels)",
                 lambda p=target_pin_id: _expand_pin_cone(p, "in", 2), True),
                ("cmd", "Expand Fanout (2 Levels)",
                 lambda p=target_pin_id: _expand_pin_cone(p, "out", 2), True),
                ("cmd", "Expand Both (1 Level)",
                 lambda p=target_pin_id: _expand_pin_cone(p, "both", 1), True),
                ("sep",),
            ])
        if target_name:
            ff_sub.extend([
                ("cmd", "Trace Fanin Cone (Console)",
                 lambda nm=target_name: (bottom_nb.select(tab_console),
                                         exec_cmd(f"trace_cone_in -to {nm} -hops 3")), True),
                ("cmd", "Trace Fanout Cone (Console)",
                 lambda nm=target_name: (bottom_nb.select(tab_console),
                                         exec_cmd(f"trace_cone_out -from {nm} -hops 3")), True),
                ("cmd", "Trace Clock Tree (Console)",
                 lambda nm=target_name: (bottom_nb.select(tab_console),
                                         exec_cmd(f"trace_clk -pin {nm}")), True),
            ])
        else:
            ff_sub.append(("cmd", "(Right-click a pin or cell)", lambda: None, False))

        items: list[tuple[Any, ...]] = [
            ("cmd", "Zoom Full (Fit)          F", fit_view, True),
            ("cmd", "Zoom In Tool             +", lambda: zoom_by(1.25), True),
            ("cmd", "Zoom Out Tool            -", lambda: zoom_by(0.8), True),
            ("cmd", "Box Zoom Tool            Z", lambda: _set_tool("zoom_box"), True),
            ("cmd", "Pan Tool                 H", lambda: _set_tool("pan"), True),
            ("cmd", "Ruler (Phys + Timing)  Ctrl+U", _toggle_ruler, True),
            ("sep",),
            ("sub", "Fanin / Fanout", ff_sub),
            ("cmd", "Remove From Schematic   Del", _remove_expanded,
             target_inst_id in state["extra_nodes"]),
            ("cmd", "Show Power / Leakage",
             lambda nm=target_name: (bottom_nb.select(tab_console), exec_cmd(f"show_inst {nm}")),
             target_kind == "inst" and target_inst_id != INVALID_ID),
            ("sep",),
            ("sub", "Collapse", [
                ("cmd", "Collapse Expanded Cone", lambda: (_clear_expanded_cone(), redraw()), True),
                ("cmd", "Clear Ruler", lambda: (
                    state.__setitem__("ruler_p1", None),
                    state.__setitem__("ruler_p2", None),
                    state.__setitem__("ruler_pinned", False),
                    _draw_hover_and_ruler(),
                ), True),
                ("cmd", "Clear Selection   Esc", _esc_action, True),
            ]),
            ("sub", "Markers", [
                ("check", "Background Grid (G)", state["layers"]["grid"], _sync_grid_label),
                ("check", "Labels (L)", state["layers"]["labels"], redraw),
                ("check", "Delays (D)", state["layers"]["delays"], redraw),
                ("check", "Net Names (N)", state["show_nets"], redraw),
                ("check", "Critical Path", state["layers"]["crit_path"], redraw),
                ("check", "DRC Markers", state["layers"]["drc"], redraw),
            ]),
            ("sub", "Show Hierarchy", [
                ("cmd", "Instance Hierarchy", lambda nm=target_name: console_write(
                    "HIER: " + " / ".join(nm.split("/")), "meta"
                ), bool(target_name)),
                ("cmd", "Show Connected Net", lambda nn=target_net_name: (
                    bottom_nb.select(tab_console), exec_cmd(f"show_net *{nn}*")
                ), bool(target_net_name)),
            ]),
            ("cmd", "Cross-Probe to Layout", lambda: _switch_mode("layout"), True),
            ("sub", "ECO", [
                ("cmd", "Check DRC (eval_drc)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("eval_drc")), True),
                ("cmd", "Report Timing Through Pin",
                 lambda nm=target_name: (bottom_nb.select(tab_console),
                                         exec_cmd(f"report_timing -through {nm} -max_paths 3")),
                 bool(target_name)),
                ("sep",),
                ("cmd", "Size / Swap Cell (P3: op_swap)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("man op_swap")), True),
                ("cmd", "Insert Buffer (P3: op_buf_add)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("man op_buf_add")), True),
                ("cmd", "Fix DRC (P4: close_drc)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("man close_drc")), True),
                ("cmd", "Fix Setup (P4: close_late)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("man close_late")), True),
                ("cmd", "Fix Hold (P4: close_early)",
                 lambda: (bottom_nb.select(tab_console), exec_cmd("man close_early")), True),
            ]),
            ("sep",),
            ("cmd", "Export Path Report",
             lambda: (bottom_nb.select(tab_console), exec_cmd("report_timing -max_paths 1")), True),
            ("cmd", "Copy Object Name",
             lambda nm=target_name: (
                 root.clipboard_clear(), root.clipboard_append(nm),
                 st_hint_var.set(f"Copied: {nm}"),
             ), bool(target_name)),
            ("cmd", "Properties", lambda: right_nb.select(tab_prop), hit is not None),
        ]
        rx = canvas.winfo_rootx() - root.winfo_rootx() + evt.x
        ry = canvas.winfo_rooty() - root.winfo_rooty() + evt.y
        _open_inwindow_menu(items, rx, ry, level=0)

    canvas.bind("<Double-Button-1>", _on_canvas_dblclick)
    canvas.bind("<ButtonPress-3>", _show_context_menu)
    canvas.bind("<Button-4>", _on_canvas_wheel)
    canvas.bind("<Button-5>", _on_canvas_wheel)
    canvas.bind("<MouseWheel>", _on_canvas_wheel)

    def _in_text_input() -> bool:
        w = root.focus_get()
        return isinstance(w, (tk.Entry, ttk.Entry, tk.Text, tk.Spinbox))

    def _step_path(delta: int) -> None:
        if not state["paths"]:
            return
        state["path_idx"] = max(0, min(len(state["paths"]) - 1, state["path_idx"] + delta))
        path_num_var.set(str(state["path_idx"] + 1))
        _clear_expanded_cone()
        _populate_stages()
        fit_view()

    def _esc_action() -> None:
        _close_popups()
        state["ruler_p1"] = None
        state["ruler_p2"] = None
        state["ruler_pinned"] = False
        _set_tool("select")
        _clear_selection()

    root.bind("<Key-f>", lambda _e: None if _in_text_input() else fit_view())
    root.bind("<Key-F>", lambda _e: None if _in_text_input() else fit_view())
    root.bind("<Key-g>", lambda _e: None if _in_text_input() else _toggle_grid())
    root.bind("<Key-G>", lambda _e: None if _in_text_input() else _toggle_grid())
    root.bind("<Key-s>", lambda _e: None if _in_text_input() else _set_tool("select"))
    root.bind("<Key-h>", lambda _e: None if _in_text_input() else _set_tool("pan"))
    root.bind("<Key-z>", lambda _e: None if _in_text_input() else _set_tool("zoom_box"))
    root.bind("<Key-l>", lambda _e: None if _in_text_input() else (
        state["show_labels"].set(not state["show_labels"].get()), redraw()
    ))
    root.bind("<Key-d>", lambda _e: None if _in_text_input() else (
        state["show_delays"].set(not state["show_delays"].get()), redraw()
    ))
    root.bind("<Key-n>", lambda _e: None if _in_text_input() else (
        state["show_nets"].set(not state["show_nets"].get()), redraw()
    ))
    root.bind("<plus>", lambda _e: None if _in_text_input() else zoom_by(1.2))
    root.bind("<equal>", lambda _e: None if _in_text_input() else zoom_by(1.2))
    root.bind("<minus>", lambda _e: None if _in_text_input() else zoom_by(0.83))
    root.bind("<bracketleft>", lambda _e: None if _in_text_input() else _step_path(-1))
    root.bind("<bracketright>", lambda _e: None if _in_text_input() else _step_path(1))
    root.bind("<Key-1>", lambda _e: None if _in_text_input() else _switch_mode("schematic"))
    root.bind("<Key-2>", lambda _e: None if _in_text_input() else _switch_mode("layout"))
    root.bind("<Key-3>", lambda _e: None if _in_text_input() else _switch_mode("histogram"))
    root.bind("<Control-u>", lambda _e: _toggle_ruler())
    root.bind("<Control-U>", lambda _e: _toggle_ruler())
    root.bind("<F5>", lambda _e: refresh_all(refit=False))
    root.bind("<Escape>", lambda _e: _esc_action())
    root.bind("<Control-l>", lambda _e: cmd_entry.focus_set())

    # Initial population
    _refresh_manual_list()
    if cmd_docs:
        man_list.selection_set(0)
        _on_manual_sel()
    console_write(
        f"Open_Timing_ECO {__version__} ({__architecture_id__} {__architecture_version__}) — "
        f"standalone desktop GUI ready ({len(cmd_docs)} commands).",
        "meta",
    )
    def _close_gui() -> None:
        _close_popups()
        rpc.bye()
        root.destroy()

    def _poll_ipc() -> None:
        try:
            events = rpc.poll_events()
        except (OSError, ShellError):
            root.destroy()
            return
        for evt in events:
            ev = evt.get("event")
            if ev == "stop":
                root.destroy()
                return
            if ev == "refresh":
                refresh_all(refit=bool(evt.get("refit", True)))
            elif ev == "focus":
                root.deiconify()
                root.lift()
                root.focus_force()
        root.after(100, _poll_ipc)

    root.protocol("WM_DELETE_WINDOW", _close_gui)
    refresh_all(refit=False)
    root.after(80, fit_view)
    root.after(100, _poll_ipc)
    print("READY", flush=True)
    try:
        root.mainloop()
    finally:
        icons.clear()
        state["layers"].clear()
        state["mask_layer_vars"].clear()
        state.pop("show_labels", None)
        state.pop("show_delays", None)
        state.pop("show_nets", None)
    return 0


def _stop_gui_handle(s: ShellSession) -> str:
    handle = s._gui_handle
    if handle is None:
        return "Open_Timing_ECO GUI is not running."
    was_running = handle.proc.poll() is None
    handle.notify_queue.put({"event": "stop"})
    if was_running:
        try:
            handle.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            handle.proc.terminate()
            try:
                handle.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                handle.proc.kill()
                handle.proc.wait(timeout=1.0)
    handle.stop_event.set()
    try:
        handle.server_sock.close()
    except OSError:
        handle.stop_event.set()
    handle.server_thread.join(timeout=1.5)
    for pipe in (handle.proc.stdout, handle.proc.stderr):
        if pipe is not None:
            pipe.close()
    handle.sock_dir.cleanup()
    s._gui_handle = None
    return "Open_Timing_ECO GUI closed." if was_running else "Open_Timing_ECO GUI is not running."


def _h_run_gui(s: ShellSession, a: ParsedArgs) -> str:
    mode = str(a.get("-mode", "schematic"))
    bound = str(a.get("-bound", "late"))
    show_grid = bool(a.flag("-grid")) and not a.flag("-no_grid")
    geometry = str(a.get("-geometry", "1440x860"))
    title = str(a.get("-title", ""))

    # Reap stale handle if user closed the window manually via [X].
    existing = s._gui_handle
    if existing is not None:
        if existing.is_alive():
            existing.notify_queue.put({"event": "focus"})
            return "Open_Timing_ECO GUI is already running. Use 'stop_gui' to close it."
        _stop_gui_handle(s)

    # Check tkinter availability WITHOUT loading libtk/libx11 into ote_shell!
    tk_stub = sys.modules.get("tkinter", ...)
    if tk_stub is None or importlib.util.find_spec("tkinter") is None:
        raise ShellError("E_GUI_UNAVAILABLE", _gui_missing_tk_message())
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        raise ShellError(
            "E_GUI_DISPLAY",
            "No graphical display found (DISPLAY and WAYLAND_DISPLAY are unset).",
        )

    sock_dir = tempfile.TemporaryDirectory(prefix="ote_gui_")
    sock_path = os.path.join(sock_dir.name, "gui.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)

    repo_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{prev_pp}" if prev_pp else repo_root

    cmd = [
        sys.executable, "-m", "openeco.cli.main",
        "--gui-worker", sock_path,
        "--gui-mode", mode,
        "--gui-bound", bound,
        "--gui-geometry", geometry,
    ]
    if show_grid:
        cmd.append("--gui-grid")
    else:
        cmd.append("--gui-no-grid")
    if title:
        cmd.extend(["--gui-title", title])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    handle = _GuiHandle(
        proc=proc,
        sock_dir=sock_dir,
        sock_path=sock_path,
        server_sock=srv,
        server_thread=threading.Thread(target=lambda: None, daemon=True),
        notify_queue=queue.Queue(),
    )
    srv_thread = threading.Thread(
        target=_serve_gui_rpc, args=(s, handle), name="ote-gui-ipc", daemon=True
    )
    handle.server_thread = srv_thread
    s._gui_handle = handle
    srv_thread.start()

    ready_line = ""
    if proc.stdout is not None:
        ready_line = proc.stdout.readline().strip()
    if ready_line != "READY":
        err_txt = proc.stderr.read().strip() if proc.stderr is not None else ""
        _stop_gui_handle(s)
        raise ShellError(
            "E_GUI_UNAVAILABLE" if "python3-tk" in err_txt else "E_GUI_RUNTIME",
            err_txt or f"GUI worker exited unexpectedly (stdout={ready_line!r}).",
        )

    if a.flag("-block"):
        proc.wait()
        _stop_gui_handle(s)
        return "Open_Timing_ECO GUI closed."

    return (
        "Open_Timing_ECO GUI launched in isolated process "
        "(terminal remains interactive; type 'stop_gui' to close)."
    )


def _h_stop_gui(s: ShellSession, _a: ParsedArgs) -> str:
    return _stop_gui_handle(s)


# ---------------------------------------------------------------------------
# Complete 217-Command Registry Builder
# ---------------------------------------------------------------------------


def build_registry() -> dict[str, CommandSpec]:
    """Construct the exact 217-command OpenECO shell registry."""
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
    add("shell_help", "shell", "P0",
        "shell_help [-all] [-live] [-phase P] [-section CAT] [pattern]",
        "Display command categories or search commands matching a wildcard keyword pattern. "
        "Matches exact glob patterns against command names and also searches descriptions, "
        "categories, and switch help when -desc is supplied.",
        [_sw("-all", "flag", "Print one line per command."),
         _sw("-live", "flag", "Show only currently implemented commands."),
         _sw("-desc", "flag", "Also search command descriptions and categories."),
         _sw("-phase", "choice", "Filter by phase tag.",
             choices=("P0", "P1", "P2", "P3", "P4", "P5", "P6")),
         _sw("-section", "str", "Filter by category substring.", metavar="CAT")],
        positionals=["pattern — optional glob/keyword pattern (e.g. *nets*, show_*, *path*)"],
        examples=["shell_help", "shell_help *nets*", "shell_help show_*", "shell_help -live"],
        see_also=["help", "man", "doc_find"],
        handler=_h_shell_help, arg_complete="cmd")
    add("help", "shell", "P0",
        "help [-all] [-live] [-desc] [-phase P] [-section CAT] [pattern]",
        "Search Open_Timing_ECO command names by glob pattern (e.g. help *nets*). "
        "Filters strictly on command names with plural/singular fallback when exact glob has "
        "no hits; pass -desc to also search command descriptions and categories. "
        "Given an exact command name, prints a compact synopsis, switch list, and 'man' pointer.",
        [_sw("-all", "flag", "Print one line per command."),
         _sw("-live", "flag", "Show only currently implemented commands."),
         _sw("-desc", "flag", "Also search command descriptions and categories."),
         _sw("-phase", "choice", "Filter by phase tag.",
             choices=("P0", "P1", "P2", "P3", "P4", "P5", "P6")),
         _sw("-section", "str", "Filter by category substring.", metavar="CAT")],
        positionals=["pattern — command name or wildcard keyword (e.g. *nets*, *timing*)"],
        examples=["help", "help *nets*", "help *path*", "help report_timing", "help -live"],
        see_also=["man", "doc_find", "shell_help"],
        handler=_h_shell_help, arg_complete="cmd")
    add("man", "shell", "P0", "man [-section CAT] [-json] <command>",
        "Display the full formatted manual page for any Open_Timing_ECO command including "
        "description, typed switches, positional arguments, engineering use cases, examples, "
        "diagnostics, and related commands.",
        [_sw("-section", "str", "Limit lookup to a command category.", metavar="CAT"),
         _sw("-json", "flag", "Emit structured JSON manual data.")],
        positionals=["command — exact command name (Tab completes all 217 commands)"],
        examples=["man report_timing", "man run_gui", "man stop_gui", "man help"],
        see_also=["help", "doc_page", "doc_find", "doc_index"],
        handler=_h_doc_page, arg_complete="cmd")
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
    add("load_gds", "io", "P1", "load_gds [-max_shapes N] <file.gds>",
        "Parse a GDSII binary layout stream for viewing in the Open_Timing_ECO Layout canvas "
        "and populating mask layers in the View Settings Layers tab.",
        [_sw("-max_shapes", "int", "Maximum polygons/paths kept for display.", default=20000)],
        examples=["load_gds /home/yash/proj/example_sky130.gds"],
        see_also=["load_tech_geom", "load_floorplan", "run_gui"],
        handler=_h_load_gds, arg_complete="file")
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
    add("report_timing", "timing", "P2",
        "report_timing [-delay_type max|min] [-max_paths N] [-nworst N] "
        "[-from PINS] [-to PINS] [-through PINS] [-group CLK] "
        "[-path_type full|short|summary|end] [-slack_lesser_than VAL] "
        "[-slack_greater_than VAL] [-significant_digits N] "
        "[-input_pins] [-transition_time] [-capacitance] [-nets] [-derate] "
        "[-crosstalk_delta] [-sort_by slack|group] [-nosplit] [-unique_pins] [-json]",
        "Print a classic industry-standard tabular static timing analysis (STA) path report "
        "computed directly from OpenECO-DB and TimingGraphState. Shows Startpoint, Endpoint, "
        "Path Group, Path Type, stage-by-stage Pin/Cap/Trans/Fanout/Incr/Path rows with r/f "
        "edges, clock launch/capture edges, CRPR, uncertainty, library setup/hold time, "
        "data arrival/required time, and MET/VIOLATED slack.",
        [_sw("-delay_type", "choice", "Select setup/late ('max') or hold/early ('min') checks.",
             default="max", choices=("max", "min")),
         _sw("-max_paths", "int", "Maximum total paths to report.", default=1, metavar="N"),
         _sw("-nworst", "int", "Maximum paths reported per unique endpoint.",
             default=1, metavar="N"),
         _sw("-from", "obj", "Filter startpoint pin/inst glob or bag.", metavar="PINS"),
         _sw("-to", "obj", "Filter endpoint pin/inst glob or bag.", metavar="PINS"),
         _sw("-through", "obj", "Require path to traverse matching pin/inst.", metavar="PINS"),
         _sw("-group", "str", "Filter by clock path group name (supports globs).", metavar="CLK"),
         _sw("-path_type", "choice", "Report detail level.", default="full",
             choices=("full", "short", "summary", "end")),
         _sw("-slack_lesser_than", "float", "Keep only paths with slack < VAL (display units).",
             metavar="VAL"),
         _sw("-slack_greater_than", "float", "Keep only paths with slack > VAL (display units).",
             metavar="VAL"),
         _sw("-significant_digits", "int", "Decimal digits printed for timing values.",
             metavar="N"),
         _sw("-input_pins", "flag", "Include intermediate input pins in stage table."),
         _sw("-transition_time", "flag", "Show transition/slew column."),
         _sw("-capacitance", "flag", "Show receiver capacitance and fanout columns."),
         _sw("-nets", "flag", "Print net name rows between driving and sink pins."),
         _sw("-derate", "flag", "Reserved: annotate OCV derate factor (Phase 4+)."),
         _sw("-crosstalk_delta", "flag", "Reserved: annotate SI delta delay (Phase 6)."),
         _sw("-sort_by", "choice", "Sort paths by worst slack or path group.",
             default="slack", choices=("slack", "group")),
         _sw("-nosplit", "flag", "Do not truncate long hierarchical pin names."),
         _sw("-unique_pins", "flag", "Reserved: report unique pin transitions."),
         _sw("-json", "flag", "Emit structured JSON timing report.")],
        examples=[
            "report_timing",
            "report_timing -delay_type max -max_paths 5 -capacitance -transition_time",
            "report_timing -delay_type min -slack_lesser_than 0.0 -max_paths 10",
            "report_timing -path_type end -max_paths 20 -sort_by group",
            "report_timing -nets -nosplit -significant_digits 4",
        ],
        see_also=["show_paths", "show_summary", "eval_timing", "man"],
        handler=_h_report_timing, arg_complete="pin")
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
    add("run_gui", "shell", "P0",
        "run_gui [-mode schematic|layout|histogram] [-bound late|early] "
        "[-no_grid] [-geometry WxH] [-title STR] [-block]",
        "Launch the standalone native Open_Timing_ECO desktop EDA workbench "
        "(green/white/black CAD theme, zero browser required) in a non-blocking "
        "background thread so the terminal prompt remains live and typable. "
        "Close the window with 'stop_gui' or the window close button. "
        "Requires Python tkinter (on Ubuntu/WSL2: sudo apt install -y python3-tk).",
        [_sw("-mode", "choice", "Initial CAD canvas view.",
             choices=("schematic", "layout", "histogram"), default="schematic"),
         _sw("-bound", "choice", "Initial timing check bound.",
             choices=("late", "early"), default="late"),
         _sw("-grid", "flag", "Start with the black canvas background grid visible (default OFF)."),
         _sw("-no_grid", "flag", "Keep background grid hidden (default)."),
         _sw("-geometry", "str", "Initial desktop window size (WxH).", default="1440x860"),
         _sw("-title", "str", "Optional custom desktop window title.", default=""),
         _sw("-block", "flag", "Block the terminal until the GUI window is closed.")],
        examples=[
            "run_gui",
            "run_gui -mode layout",
            "run_gui -mode histogram -bound early -no_grid",
            "run_gui -geometry 1600x920",
        ],
        see_also=["stop_gui", "help", "man", "report_timing"],
        handler=_h_run_gui)
    add("stop_gui", "shell", "P0", "stop_gui",
        "Gracefully close the running Open_Timing_ECO standalone desktop GUI window "
        "and join its UI thread without exiting the terminal shell session.",
        examples=["stop_gui"],
        see_also=["run_gui", "shell_exit", "man"],
        handler=_h_stop_gui)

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
            os_builtins = (
                "ls", "cd", "pwd", "clear", "cat", "grep", "head", "tail",
                "find", "wc", "mkdir", "cp", "mv", "rm", "touch", "less", "which",
            )
            pool = sorted(set(self.session.registry) | set(self.session.aliases) | set(os_builtins))
            return [c for c in pool if c.startswith(text)]

        cmd_name = tokens[0]
        cmd_name = self.session.aliases.get(cmd_name, cmd_name).split()[0]
        spec = self.session.registry.get(cmd_name)
        if spec is None:
            # Complete filesystem paths for Linux commands (e.g. `ls ../pro<Tab>`, `cd ../<Tab>`).
            raw_cmd = cmd_name[1:] if cmd_name.startswith("!") else cmd_name
            if raw_cmd in ("cd", "pwd", "clear") or shutil.which(raw_cmd) is not None:
                return self._complete_paths(text)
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
        f"Open_Timing_ECO {__version__} ({__architecture_id__} {__architecture_version__})\n"
        f"{len(sess.registry)} commands ready. Type 'help *nets*', 'man <cmd>', "
        "'run_gui', 'stop_gui', or press Tab to complete."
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
            head = stmt.split()[0]
            if head in ("run_gui", "stop_gui"):
                res = sess.eval_script(stmt)
            else:
                with sess._lock:
                    res = sess.eval_script(stmt)
            if res is not None and res != "":
                if res == "__OTE_CLEAR__":
                    print("\033[2J\033[H", end="", flush=True)
                else:
                    print(res)
            gui_h = sess._gui_handle
            if (
                gui_h is not None
                and gui_h.is_alive()
                and any(head.startswith(p) for p in _GUI_MUTATING_PREFIXES)
            ):
                gui_h.notify_queue.put({"event": "refresh", "refit": True})
        except ShellError as exc:
            print(str(exc), file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 — fail-loud interactive shell boundary
            print(f"[E_SHELL_RUNTIME] {type(exc).__name__}: {exc}", file=sys.stderr)

    if sess._gui_handle is not None:
        _stop_gui_handle(sess)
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
    parser.add_argument("--gui-worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--gui-mode", default="schematic", help=argparse.SUPPRESS)
    parser.add_argument("--gui-bound", default="late", help=argparse.SUPPRESS)
    parser.add_argument("--gui-geometry", default="1440x860", help=argparse.SUPPRESS)
    parser.add_argument("--gui-grid", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gui-no-grid", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gui-title", default="", help=argparse.SUPPRESS)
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
    if args.gui_worker:
        return _launch_desktop_gui(
            str(args.gui_worker),
            mode=str(args.gui_mode),
            bound=str(args.gui_bound),
            show_grid=bool(args.gui_grid) and not bool(args.gui_no_grid),
            geometry=str(args.gui_geometry),
            title=str(args.gui_title),
        )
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
    "EDA_LAYER_SPECS",
    "EDA_THEME",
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

if __name__ == "__main__":
    raise SystemExit(main())
