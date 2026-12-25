"""Clean-room Tcl-subset evaluator and SDC constraint compiler.

Layer: L1 (parsers)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-B — openeco/parsers/sdc.py
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openeco.db.schema import (
    INVALID_ID,
    CaseVal,
    DesignDB,
    Diag,
    DiagSeverity,
    ExcKind,
    InstFlags,
    NetFlags,
    ParseError,
    PinDir,
    PinFlags,
    UnitConverter,
)


@dataclass(frozen=True)
class SdcCollection:
    """Typed collection handle returned by get_* / all_* SDC queries."""

    kind: str  # "port" | "pin" | "net" | "cell" | "clock" | "lib_cell"
    ids: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)


@dataclass
class SdcStats:
    """Summary statistics returned by parse_sdc()."""

    commands_executed: int = 0
    clocks: int = 0
    generated_clocks: int = 0
    io_delays: int = 0
    ideal_nets: int = 0
    case_analyses: int = 0
    exceptions: int = 0
    derates: int = 0
    drc_limits: int = 0
    clock_groups: int = 0
    unsupported_commands: list[str] = field(default_factory=list)
    diags: list[Diag] = field(default_factory=list)


@dataclass
class _SdcUnits:
    time_unit: str = "ns"
    cap_unit: str = "pF"
    res_unit: str = "kOhm"
    volt_unit: str = "V"
    power_unit: str = "nW"


# ---------------------------------------------------------------------------
# Clean-Room Arithmetic Expression Parser for Tcl `expr` (NO Python eval!)
# ---------------------------------------------------------------------------


def _tokenize_expr(src: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] in ("<=", ">=", "==", "!=", "&&", "||"):
            tokens.append(src[i : i + 2])
            i += 2
            continue
        if ch in "+-*/%()<>!":
            tokens.append(ch)
            i += 1
            continue
        start = i
        while i < n and not src[i].isspace() and src[i] not in "+-*/%()<>!=&|":
            i += 1
        tokens.append(src[start:i])
    return tokens


class _ExprEval:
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
        val = self._and()
        while self._peek() == "||":
            self._next()
            rhs = self._and()
            val = 1.0 if (val != 0.0 or rhs != 0.0) else 0.0
        return val

    def _and(self) -> float:
        val = self._cmp()
        while self._peek() == "&&":
            self._next()
            rhs = self._cmp()
            val = 1.0 if (val != 0.0 and rhs != 0.0) else 0.0
        return val

    def _cmp(self) -> float:
        val = self._add()
        while self._peek() in ("<", "<=", ">", ">=", "==", "!="):
            op = self._next()
            rhs = self._add()
            if op == "<":
                val = 1.0 if val < rhs else 0.0
            elif op == "<=":
                val = 1.0 if val <= rhs else 0.0
            elif op == ">":
                val = 1.0 if val > rhs else 0.0
            elif op == ">=":
                val = 1.0 if val >= rhs else 0.0
            elif op == "==":
                val = 1.0 if val == rhs else 0.0
            else:
                val = 1.0 if val != rhs else 0.0
        return val

    def _add(self) -> float:
        val = self._mul()
        while self._peek() in ("+", "-"):
            op = self._next()
            rhs = self._mul()
            val = val + rhs if op == "+" else val - rhs
        return val

    def _mul(self) -> float:
        val = self._unary()
        while self._peek() in ("*", "/", "%"):
            op = self._next()
            rhs = self._unary()
            if op == "*":
                val *= rhs
            elif op == "/":
                val /= rhs
            else:
                val %= rhs
        return val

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
            val = self._or()
            if self._peek() == ")":
                self._next()
            return val
        return float(tok)


# ---------------------------------------------------------------------------
# Clean-Room Tcl-Subset Evaluator & SDC Compiler
# ---------------------------------------------------------------------------


def _split_tcl_list(text: str) -> list[str]:
    """Split a Tcl list string respecting {braces} and \"quotes\"."""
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


class _SdcInterpreter:
    def __init__(self, db: DesignDB, stats: SdcStats) -> None:
        self.db = db
        self.stats = stats
        self.units = _SdcUnits()
        self.vars: dict[str, Any] = {}
        self.clk_name_to_id: dict[str, int] = {}
        self.exc_order_counter = 0
        self.current_dir = Path(".")
        self.current_path = ""

        # Sync existing clocks into lookup map.
        for cid in range(db.constraints.num_clocks):
            if int(db.constraints.clk_alive[cid]) == 1:
                cname = db.strings.lookup(int(db.constraints.clk_name_str[cid]))
                self.clk_name_to_id[cname] = cid

        # Pre-index verbatim names for O(1) exact get_ports/pins/nets/cells queries.
        s = db.strings
        nl = db.netlist
        lib = db.lib
        self._port_ids: list[int] = []
        self._port_by_name: dict[str, int] = {}
        self._pin_by_name: dict[str, int] = {}
        for pid in range(nl.num_pins):
            if int(nl.pin_alive[pid]) == 0:
                continue
            pname = s.lookup(int(nl.pin_name_str[pid]))
            self._pin_by_name[pname] = pid
            if int(nl.pin_flags[pid]) & int(PinFlags.PORT):
                self._port_ids.append(pid)
                self._port_by_name[pname] = pid
        self._net_by_name: dict[str, int] = {
            s.lookup(int(nl.net_name_str[nid])): nid
            for nid in range(nl.num_nets)
            if int(nl.net_alive[nid]) == 1
        }
        self._inst_by_name: dict[str, int] = {
            s.lookup(int(nl.inst_name_str[iid])): iid
            for iid in range(nl.num_insts)
            if int(nl.inst_alive[iid]) == 1
        }
        self._lib_cell_by_name: dict[str, int] = {
            s.lookup(int(lib.cell_name_str[cid])): cid
            for cid in range(lib.num_cells)
            if int(lib.cell_alive[cid]) == 1
        }

        # Ensure per-pin/per-net/per-cell constraint arrays match DB sizes.
        if len(db.constraints.case_val) < db.netlist.num_pins:
            db.constraints.case_val.resize(db.netlist.num_pins, CaseVal.UNSET)
        if len(db.constraints.ideal_net_mask) < db.netlist.num_nets:
            db.constraints.ideal_net_mask.resize(db.netlist.num_nets, 0)
        if len(db.constraints.dont_use_cell_mask) < db.lib.num_cells:
            db.constraints.dont_use_cell_mask.resize(db.lib.num_cells, 0)

    def _subst_word(self, raw: str) -> Any:
        """Substitute $var and [cmd] inside a double-quoted or bareword token."""
        if "$" not in raw and "[" not in raw and "\\" not in raw:
            return raw

        # Preserve typed SdcCollection when word is solely "[cmd]" or "$var".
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
                return self.eval_command_string(stripped[1:-1])

        if stripped.startswith("$") and stripped.count("$") == 1 and "[" not in stripped:
            vname = stripped[1:]
            if vname.startswith("{") and vname.endswith("}"):
                vname = vname[1:-1]
            if vname.replace("_", "").isalnum():
                if vname not in self.vars:
                    raise ParseError(
                        "E_SDC_VAR", f"Undefined Tcl variable '${vname}'", path=self.current_path
                    )
                return self.vars[vname]

        out: list[str] = []
        i = 0
        n = len(raw)
        while i < n:
            ch = raw[i]
            if ch == "\\" and i + 1 < n:
                nxt = raw[i + 1]
                if nxt == "n":
                    out.append("\n")
                elif nxt == "t":
                    out.append("\t")
                else:
                    out.append(nxt)
                i += 2
                continue
            if ch == "$":
                i += 1
                if i < n and raw[i] == "{":
                    end = raw.find("}", i + 1)
                    if end < 0:
                        raise ParseError(
                            "E_SDC_SYNTAX", "Unterminated ${var}", path=self.current_path
                        )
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
                    raise ParseError(
                        "E_SDC_VAR", f"Undefined Tcl variable '${vname}'", path=self.current_path
                    )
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
                    raise ParseError(
                        "E_SDC_SYNTAX",
                        "Unterminated [command] substitution",
                        path=self.current_path,
                    )
                res = self.eval_command_string(raw[start : i - 1])
                out.append(str(res))
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def _parse_commands(self, script: str) -> list[list[tuple[str, bool]]]:
        """Parse Tcl script into list of commands; each word is (text, needs_subst)."""
        # Handle backslash-newline continuations cleanly outside braces.
        commands: list[list[tuple[str, bool]]] = []
        n = len(script)
        i = 0

        while i < n:
            # Skip leading whitespace / empty lines / semicolons
            while i < n and script[i] in " \t\r\n;":
                i += 1
            if i >= n:
                break
            # Comment line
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
                if (
                    script[i] == "\\"
                    and i + 2 < n
                    and script[i + 1] == "\r"
                    and script[i + 2] == "\n"
                ):
                    i += 3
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
                        raise ParseError(
                            "E_SDC_SYNTAX", "Unterminated '{' brace group", path=self.current_path
                        )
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
                        raise ParseError(
                            "E_SDC_SYNTAX",
                            "Unterminated '\"' quoted string",
                            path=self.current_path,
                        )
                    i += 1
                    words.append(("".join(chars), True))
                else:
                    chars = []
                    bracket_depth = 0
                    while i < n:
                        c = script[i]
                        if c == "\\" and i + 1 < n and script[i + 1] == "\n":
                            break
                        if bracket_depth == 0 and c in " \t\r\n;":
                            break
                        if c == "[":
                            bracket_depth += 1
                        elif c == "]" and bracket_depth > 0:
                            bracket_depth -= 1
                        chars.append(c)
                        i += 1
                    words.append(("".join(chars), True))
            if words:
                commands.append(words)
        return commands

    def eval_script(self, script: str) -> Any:
        last: Any = ""
        for raw_words in self._parse_commands(script):
            cmd_name = str(
                self._subst_word(raw_words[0][0]) if raw_words[0][1] else raw_words[0][0]
            )
            # Control flow takes raw unevaluated body strings.
            if cmd_name == "if":
                last = self._cmd_if(raw_words[1:])
                continue
            if cmd_name == "foreach":
                last = self._cmd_foreach(raw_words[1:])
                continue
            args = [
                self._subst_word(w) if needs_subst else w for w, needs_subst in raw_words[1:]
            ]
            last = self._dispatch(cmd_name, args)
        return last

    def eval_command_string(self, cmd: str) -> Any:
        return self.eval_script(cmd)

    # ------------------------------------------------------------------
    # Tcl Built-ins
    # ------------------------------------------------------------------

    def _cmd_if(self, raw_args: list[tuple[str, bool]]) -> Any:
        idx = 0
        while idx < len(raw_args):
            cond_raw, cond_sub = raw_args[idx]
            cond_str = str(self._subst_word(cond_raw) if cond_sub else self._subst_word(cond_raw))
            idx += 1
            if idx < len(raw_args) and str(raw_args[idx][0]) == "then":
                idx += 1
            if idx >= len(raw_args):
                raise ParseError("E_SDC_SYNTAX", "Missing body in 'if'", path=self.current_path)
            body = raw_args[idx][0]
            idx += 1
            if _ExprEval(_tokenize_expr(cond_str)).eval() != 0.0:
                return self.eval_script(body)
            if idx < len(raw_args):
                kw = str(raw_args[idx][0])
                if kw == "elseif":
                    idx += 1
                    continue
                if kw == "else":
                    idx += 1
                    if idx >= len(raw_args):
                        raise ParseError(
                            "E_SDC_SYNTAX", "Missing body in 'else'", path=self.current_path
                        )
                    return self.eval_script(raw_args[idx][0])
        return ""

    def _cmd_foreach(self, raw_args: list[tuple[str, bool]]) -> Any:
        if len(raw_args) != 3:
            raise ParseError(
                "E_SDC_SYNTAX", "foreach requires var list body", path=self.current_path
            )
        var_name = str(raw_args[0][0])
        lst_val = self._subst_word(raw_args[1][0]) if raw_args[1][1] else raw_args[1][0]
        body = raw_args[2][0]
        if isinstance(lst_val, SdcCollection):
            items: list[Any] = list(lst_val.ids)
        elif isinstance(lst_val, list):
            items = lst_val
        else:
            items = _split_tcl_list(str(lst_val))
        last: Any = ""
        for item in items:
            self.vars[var_name] = item
            last = self.eval_script(body)
        return last

    def _dispatch(self, cmd: str, args: list[Any]) -> Any:
        # Tcl core built-ins
        if cmd == "set":
            if len(args) == 1:
                return self.vars[str(args[0])]
            if len(args) == 2:
                self.vars[str(args[0])] = args[1]
                return args[1]
            raise ParseError("E_SDC_SYNTAX", "set requires 1 or 2 args", path=self.current_path)
        if cmd == "unset":
            for a in args:
                self.vars.pop(str(a), None)
            return ""
        if cmd == "expr":
            expr_str = " ".join(str(a) for a in args)
            val = _ExprEval(_tokenize_expr(expr_str)).eval()
            return int(val) if val.is_integer() else val
        if cmd == "list":
            return list(args)
        if cmd == "llength":
            v = args[0]
            if isinstance(v, (list, SdcCollection)):
                return len(v)
            return len(_split_tcl_list(str(v)))
        if cmd == "lindex":
            v = args[0]
            idx = int(args[1])
            seq = list(v) if isinstance(v, (list, SdcCollection)) else _split_tcl_list(str(v))
            return seq[idx] if 0 <= idx < len(seq) else ""
        if cmd == "lappend":
            name = str(args[0])
            cur = self.vars.get(name, [])
            lst = list(cur) if isinstance(cur, list) else _split_tcl_list(str(cur))
            lst.extend(args[1:])
            self.vars[name] = lst
            return lst
        if cmd == "concat":
            return " ".join(str(a) for a in args)
        if cmd == "append":
            name = str(args[0])
            cur = str(self.vars.get(name, ""))
            cur += "".join(str(a) for a in args[1:])
            self.vars[name] = cur
            return cur
        if cmd == "puts":
            return ""
        if cmd == "string":
            if len(args) >= 3 and args[0] == "equal":
                return 1 if str(args[1]) == str(args[2]) else 0
            if len(args) >= 3 and args[0] == "match":
                return 1 if fnmatch.fnmatchcase(str(args[2]), str(args[1])) else 0
            if len(args) >= 2 and args[0] == "length":
                return len(str(args[1]))
            return ""
        if cmd == "source":
            if not args:
                raise ParseError(
                    "E_SDC_SYNTAX", "source requires a file path", path=self.current_path
                )
            target = Path(str(args[0]))
            if not target.is_absolute():
                target = self.current_dir / target
            if not target.is_file():
                raise ParseError("E_SDC_IO", f"Sourced SDC not found: {target}", path=str(target))
            prev_dir, prev_path = self.current_dir, self.current_path
            self.current_dir, self.current_path = target.parent, str(target)
            try:
                return self.eval_script(target.read_text(encoding="utf-8", errors="strict"))
            finally:
                self.current_dir, self.current_path = prev_dir, prev_path

        # SDC command dispatch
        self.stats.commands_executed += 1
        handler = getattr(self, f"_sdc_{cmd}", None)
        if handler is None:
            if cmd not in self.stats.unsupported_commands:
                self.stats.unsupported_commands.append(cmd)
            self.stats.diags.append(
                Diag(
                    code="W_UNSUPPORTED_SDC_CMD",
                    severity=DiagSeverity.WARNING,
                    message=f"Unsupported SDC command '{cmd}' in {self.current_path}",
                    entity_kind="constraints",
                )
            )
            return ""
        return handler(args)

    # ------------------------------------------------------------------
    # Collection Query Helpers
    # ------------------------------------------------------------------

    def _match_patterns(
        self,
        name: str,
        patterns: list[str],
        *,
        use_regexp: bool,
        nocase: bool,
    ) -> bool:
        if not patterns:
            return True
        for pat in patterns:
            if use_regexp:
                flags = re.IGNORECASE if nocase else 0
                if re.search(pat, name, flags=flags):
                    return True
            else:
                if nocase:
                    if fnmatch.fnmatchcase(name.lower(), pat.lower()):
                        return True
                elif fnmatch.fnmatchcase(name, pat):
                    return True
        return False

    def _parse_query_args(self, args: list[Any]) -> tuple[list[str], bool, bool, bool]:
        patterns: list[str] = []
        use_regexp = False
        nocase = False
        quiet = False
        i = 0
        while i < len(args):
            a = args[i]
            if isinstance(a, str) and a.startswith("-"):
                if a == "-regexp":
                    use_regexp = True
                elif a == "-nocase":
                    nocase = True
                elif a == "-quiet":
                    quiet = True
                elif a in ("-hierarchical", "-hsc"):
                    if a == "-hsc":
                        i += 1
                elif a in ("-filter", "-of_objects"):
                    i += 1
                i += 1
                continue
            if isinstance(a, list):
                patterns.extend(str(x) for x in a)
            else:
                patterns.extend(_split_tcl_list(str(a)))
            i += 1
        return patterns, use_regexp, nocase, quiet

    def _sdc_get_ports(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        if not use_re and not nocase and patterns and all(
            "*" not in p and "?" not in p for p in patterns
        ):
            return SdcCollection(
                "port",
                tuple(self._port_by_name[p] for p in patterns if p in self._port_by_name),
            )
        s = self.db.strings
        nl = self.db.netlist
        ids = [
            pid
            for pid in self._port_ids
            if self._match_patterns(
                s.lookup(int(nl.pin_name_str[pid])), patterns, use_regexp=use_re, nocase=nocase
            )
        ]
        return SdcCollection("port", tuple(ids))

    def _sdc_get_pins(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        if not use_re and not nocase and patterns and all(
            "*" not in p and "?" not in p for p in patterns
        ):
            return SdcCollection(
                "pin",
                tuple(self._pin_by_name[p] for p in patterns if p in self._pin_by_name),
            )
        s = self.db.strings
        nl = self.db.netlist
        ids = [
            pid
            for pid in range(nl.num_pins)
            if int(nl.pin_alive[pid]) == 1
            and self._match_patterns(
                s.lookup(int(nl.pin_name_str[pid])), patterns, use_regexp=use_re, nocase=nocase
            )
        ]
        return SdcCollection("pin", tuple(ids))

    def _sdc_get_nets(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        if not use_re and not nocase and patterns and all(
            "*" not in p and "?" not in p for p in patterns
        ):
            return SdcCollection(
                "net",
                tuple(self._net_by_name[p] for p in patterns if p in self._net_by_name),
            )
        s = self.db.strings
        nl = self.db.netlist
        ids = [
            nid
            for nid in range(nl.num_nets)
            if int(nl.net_alive[nid]) == 1
            and self._match_patterns(
                s.lookup(int(nl.net_name_str[nid])), patterns, use_regexp=use_re, nocase=nocase
            )
        ]
        return SdcCollection("net", tuple(ids))

    def _sdc_get_cells(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        if not use_re and not nocase and patterns and all(
            "*" not in p and "?" not in p for p in patterns
        ):
            return SdcCollection(
                "cell",
                tuple(self._inst_by_name[p] for p in patterns if p in self._inst_by_name),
            )
        s = self.db.strings
        nl = self.db.netlist
        ids = [
            iid
            for iid in range(nl.num_insts)
            if int(nl.inst_alive[iid]) == 1
            and self._match_patterns(
                s.lookup(int(nl.inst_name_str[iid])), patterns, use_regexp=use_re, nocase=nocase
            )
        ]
        return SdcCollection("cell", tuple(ids))

    def _sdc_get_lib_cells(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        if not use_re and not nocase and patterns and all(
            "*" not in p and "?" not in p for p in patterns
        ):
            return SdcCollection(
                "lib_cell",
                tuple(
                    self._lib_cell_by_name[p] for p in patterns if p in self._lib_cell_by_name
                ),
            )
        s = self.db.strings
        lib = self.db.lib
        ids = [
            cid
            for cid in range(lib.num_cells)
            if int(lib.cell_alive[cid]) == 1
            and self._match_patterns(
                s.lookup(int(lib.cell_name_str[cid])), patterns, use_regexp=use_re, nocase=nocase
            )
        ]
        return SdcCollection("lib_cell", tuple(ids))

    def _sdc_get_clocks(self, args: list[Any]) -> SdcCollection:
        patterns, use_re, nocase, _ = self._parse_query_args(args)
        ids = [
            cid
            for cname, cid in self.clk_name_to_id.items()
            if self._match_patterns(cname, patterns, use_regexp=use_re, nocase=nocase)
        ]
        return SdcCollection("clock", tuple(ids))

    def _sdc_all_clocks(self, args: list[Any]) -> SdcCollection:
        _ = args
        return SdcCollection("clock", tuple(self.clk_name_to_id.values()))

    def _sdc_all_inputs(self, args: list[Any]) -> SdcCollection:
        _ = args
        nl = self.db.netlist
        ids = [
            pid
            for pid in range(nl.num_pins)
            if int(nl.pin_alive[pid]) == 1
            and (int(nl.pin_flags[pid]) & int(PinFlags.PORT))
            and int(nl.pin_dir[pid]) in (int(PinDir.INPUT), int(PinDir.INOUT))
        ]
        return SdcCollection("port", tuple(ids))

    def _sdc_all_outputs(self, args: list[Any]) -> SdcCollection:
        _ = args
        nl = self.db.netlist
        ids = [
            pid
            for pid in range(nl.num_pins)
            if int(nl.pin_alive[pid]) == 1
            and (int(nl.pin_flags[pid]) & int(PinFlags.PORT))
            and int(nl.pin_dir[pid]) in (int(PinDir.OUTPUT), int(PinDir.INOUT))
        ]
        return SdcCollection("port", tuple(ids))

    def _sdc_all_registers(self, args: list[Any]) -> SdcCollection:
        _ = args
        nl = self.db.netlist
        ids = [
            iid
            for iid in range(nl.num_insts)
            if int(nl.inst_alive[iid]) == 1 and (int(nl.inst_flags[iid]) & int(InstFlags.SEQ))
        ]
        return SdcCollection("cell", tuple(ids))

    def _resolve_target_ids(self, obj: Any, expected_kind: str) -> list[int]:
        if isinstance(obj, SdcCollection):
            return list(obj.ids)
        if isinstance(obj, int):
            return [obj]
        if isinstance(obj, list):
            ids: list[int] = []
            for item in obj:
                ids.extend(self._resolve_target_ids(item, expected_kind))
            return ids
        name = str(obj).strip()
        if not name:
            return []
        if expected_kind in ("port", "pin"):
            return list(self._sdc_get_pins([name]).ids)
        if expected_kind == "net":
            return list(self._sdc_get_nets([name]).ids)
        if expected_kind == "cell":
            return list(self._sdc_get_cells([name]).ids)
        if expected_kind == "lib_cell":
            return list(self._sdc_get_lib_cells([name]).ids)
        if expected_kind == "clock":
            return list(self._sdc_get_clocks([name]).ids)
        return []

    # ------------------------------------------------------------------
    # SDC Constraint Compilers (Canonical Units!)
    # ------------------------------------------------------------------

    def _sdc_set_units(self, args: list[Any]) -> str:
        i = 0
        while i + 1 < len(args):
            flag = str(args[i])
            val = str(args[i + 1]).strip()
            # Strip leading numeric "1" if passed as "1ns"
            idx = 0
            while idx < len(val) and (val[idx].isdigit() or val[idx] == "."):
                idx += 1
            unit = val[idx:].strip() or val
            if flag == "-time":
                self.units.time_unit = unit
            elif flag == "-capacitance":
                self.units.cap_unit = unit
            elif flag == "-resistance":
                self.units.res_unit = unit
            elif flag == "-voltage":
                self.units.volt_unit = unit
            elif flag == "-power":
                self.units.power_unit = unit
            i += 2
        return ""

    def _sdc_create_clock(self, args: list[Any]) -> str:
        name = ""
        period_raw = math.nan
        waveform: list[float] | None = None
        targets: list[int] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-name":
                name = str(args[i + 1])
                i += 2
            elif a == "-period":
                period_raw = float(args[i + 1])
                i += 2
            elif a == "-waveform":
                wf_raw = args[i + 1]
                items = wf_raw if isinstance(wf_raw, list) else _split_tcl_list(str(wf_raw))
                waveform = [float(x) for x in items]
                i += 2
            elif a == "-add":
                i += 1
            else:
                targets.extend(self._resolve_target_ids(a, "port"))
                i += 1

        if not math.isfinite(period_raw) or period_raw <= 0.0:
            raise ParseError(
                "E_SDC_CLOCK", f"Invalid clock period {period_raw!r}", path=self.current_path
            )
        period_ps = UnitConverter.to_ps(period_raw, self.units.time_unit)
        if waveform and len(waveform) >= 2:
            edge_r = UnitConverter.to_ps(waveform[0], self.units.time_unit)
            edge_f = UnitConverter.to_ps(waveform[1], self.units.time_unit)
        else:
            edge_r = 0.0
            edge_f = period_ps * 0.5

        is_virtual = 1 if not targets else 0
        src_pin = targets[0] if targets else INVALID_ID
        if not name and src_pin != INVALID_ID:
            name = self.db.strings.lookup(int(self.db.netlist.pin_name_str[src_pin]))
        if not name:
            name = f"oeco_clk_{self.db.constraints.num_clocks}"

        con = self.db.constraints
        cid = con.clk_name_str.append(self.db.strings.intern(name))
        con.clk_period.append(period_ps)
        con.clk_edge_rise.append(edge_r)
        con.clk_edge_fall.append(edge_f)
        con.clk_src_pin.append(src_pin)
        con.clk_is_generated.append(0)
        con.clk_is_virtual.append(is_virtual)
        con.clk_master_id.append(INVALID_ID)
        con.clk_alive.append(1)
        if src_pin != INVALID_ID:
            self.db.netlist.pin_flags[src_pin] = (
                int(self.db.netlist.pin_flags[src_pin]) | int(PinFlags.CLOCK)
            )
        self.clk_name_to_id[name] = cid
        self.stats.clocks += 1
        return ""

    def _sdc_create_generated_clock(self, args: list[Any]) -> str:
        name = ""
        master_name = ""
        divide_by = 1.0
        multiply_by = 1.0
        targets: list[int] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-name":
                name = str(args[i + 1])
                i += 2
            elif a == "-master_clock":
                master_name = str(args[i + 1])
                i += 2
            elif a == "-divide_by":
                divide_by = float(args[i + 1])
                i += 2
            elif a == "-multiply_by":
                multiply_by = float(args[i + 1])
                i += 2
            elif a in ("-source", "-edges"):
                i += 2
            elif a in ("-add", "-invert"):
                i += 1
            else:
                targets.extend(self._resolve_target_ids(a, "pin"))
                i += 1

        master_id = self.clk_name_to_id.get(master_name, INVALID_ID)
        if master_id == INVALID_ID and self.clk_name_to_id:
            master_id = next(iter(self.clk_name_to_id.values()))
        con = self.db.constraints
        if master_id != INVALID_ID:
            base_period = float(con.clk_period[master_id])
            period_ps = base_period * divide_by / multiply_by
        else:
            period_ps = math.nan
        src_pin = targets[0] if targets else INVALID_ID
        if not name:
            name = f"oeco_gclk_{con.num_clocks}"

        cid = con.clk_name_str.append(self.db.strings.intern(name))
        con.clk_period.append(period_ps)
        con.clk_edge_rise.append(0.0)
        con.clk_edge_fall.append(period_ps * 0.5 if math.isfinite(period_ps) else math.nan)
        con.clk_src_pin.append(src_pin)
        con.clk_is_generated.append(1)
        con.clk_is_virtual.append(0 if src_pin != INVALID_ID else 1)
        con.clk_master_id.append(master_id)
        con.clk_alive.append(1)
        self.clk_name_to_id[name] = cid
        self.stats.generated_clocks += 1
        return ""

    def _compile_io_delay(self, args: list[Any], *, is_output: bool) -> str:
        clk_id = INVALID_ID
        delay_raw: float | None = None
        targets: list[int] = []
        is_rise = False
        is_fall = False
        is_min = False
        is_max = False
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-clock":
                clk_arg = args[i + 1]
                if isinstance(clk_arg, SdcCollection):
                    clk_id = int(clk_arg.ids[0]) if clk_arg.ids else INVALID_ID
                else:
                    clk_id = self.clk_name_to_id.get(str(clk_arg), INVALID_ID)
                i += 2
            elif a in ("-add_delay", "-clock_fall", "-network_latency_included"):
                i += 1
            elif a == "-rise":
                is_rise = True
                i += 1
            elif a == "-fall":
                is_fall = True
                i += 1
            elif a == "-min":
                is_min = True
                i += 1
            elif a == "-max":
                is_max = True
                i += 1
            elif delay_raw is None and not isinstance(a, SdcCollection):
                delay_raw = float(a)
                i += 1
            else:
                targets.extend(self._resolve_target_ids(a, "port"))
                i += 1

        if delay_raw is None:
            raise ParseError("E_SDC_IO", "Missing IO delay value", path=self.current_path)
        delay_ps = UnitConverter.to_ps(delay_raw, self.units.time_unit)
        con = self.db.constraints
        set_r = is_rise or (not is_rise and not is_fall)
        set_f = is_fall or (not is_rise and not is_fall)
        set_e = is_min or (not is_min and not is_max)
        set_l = is_max or (not is_min and not is_max)

        for pid in targets:
            con.io_pin_id.append(pid)
            con.io_clk_id.append(clk_id)
            con.io_is_output.append(1 if is_output else 0)
            con.io_rise_early.append(delay_ps if (set_r and set_e) else 0.0)
            con.io_rise_late.append(delay_ps if (set_r and set_l) else 0.0)
            con.io_fall_early.append(delay_ps if (set_f and set_e) else 0.0)
            con.io_fall_late.append(delay_ps if (set_f and set_l) else 0.0)
            con.io_alive.append(1)
            self.stats.io_delays += 1
        return ""

    def _sdc_set_input_delay(self, args: list[Any]) -> str:
        return self._compile_io_delay(args, is_output=False)

    def _sdc_set_output_delay(self, args: list[Any]) -> str:
        return self._compile_io_delay(args, is_output=True)

    def _sdc_set_ideal_network(self, args: list[Any]) -> str:
        from collections import deque

        nl = self.db.netlist
        con = self.db.constraints
        lib = self.db.lib
        seed_nets: list[int] = []
        for a in args:
            if isinstance(a, str) and a.startswith("-"):
                continue
            if isinstance(a, SdcCollection) and a.kind == "net":
                seed_nets.extend(a.ids)
            else:
                for pid in self._resolve_target_ids(a, "pin"):
                    nl.pin_flags[pid] = int(nl.pin_flags[pid]) | int(PinFlags.IDEAL)
                    nid = int(nl.pin_net_id[pid])
                    if nid != INVALID_ID:
                        seed_nets.append(nid)

        # Propagate ideal-network mask transitively through combinational gates
        # (e.g. clock-gating cells in Encounter netlists) without crossing seq cells.
        visited: set[int] = set()
        queue: deque[int] = deque(seed_nets)
        while queue:
            nid = queue.popleft()
            if nid in visited or nid == INVALID_ID or nid >= nl.num_nets:
                continue
            visited.add(nid)
            con.ideal_net_mask[nid] = 1
            nl.net_flags[nid] = int(nl.net_flags[nid]) | int(NetFlags.IDEAL)
            self.stats.ideal_nets += 1
            for lp in nl.net_loads_csr.row(nid):
                lp_i = int(lp)
                iid = int(nl.pin_inst_id[lp_i])
                if iid == INVALID_ID or (int(nl.inst_flags[iid]) & int(InstFlags.SEQ)):
                    continue
                for op in nl.inst_pin_csr.row(iid):
                    op_i = int(op)
                    if int(nl.pin_dir[op_i]) == int(PinDir.OUTPUT):
                        out_nid = int(nl.pin_net_id[op_i])
                        if out_nid != INVALID_ID and out_nid not in visited:
                            # Stop if fanout hits a non-clock data cone (check clock-pin reach).
                            if any(
                                (int(nl.pin_flags[int(p)]) & int(PinFlags.CLOCK))
                                or (
                                    int(nl.pin_lib_pin_id[int(p)]) != INVALID_ID
                                    and (
                                        int(lib.pin_flags[int(nl.pin_lib_pin_id[int(p)])])
                                        & int(PinFlags.CLOCK)
                                    )
                                )
                                for p in nl.net_loads_csr.row(out_nid)
                            ):
                                queue.append(out_nid)
        return ""

    def _sdc_set_case_analysis(self, args: list[Any]) -> str:
        if len(args) < 2:
            raise ParseError(
                "E_SDC_SYNTAX",
                "set_case_analysis requires value and target",
                path=self.current_path,
            )
        raw_val = str(args[0]).strip().lower()
        cval = CaseVal.ZERO if raw_val in ("0", "zero") else CaseVal.ONE
        for pid in self._resolve_target_ids(args[1], "pin"):
            self.db.constraints.case_val[pid] = int(cval)
            self.stats.case_analyses += 1
        return ""

    def _compile_exception(
        self,
        args: list[Any],
        kind: ExcKind,
        *,
        takes_value: bool = False,
    ) -> str:
        from_ids: list[int] = []
        thru_ids: list[int] = []
        to_ids: list[int] = []
        value = math.nan
        eff_kind = kind
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("-from", "-rise_from", "-fall_from"):
                from_ids.extend(self._resolve_target_ids(args[i + 1], "pin"))
                i += 2
            elif a in ("-through", "-rise_through", "-fall_through"):
                thru_ids.extend(self._resolve_target_ids(args[i + 1], "pin"))
                i += 2
            elif a in ("-to", "-rise_to", "-fall_to"):
                to_ids.extend(self._resolve_target_ids(args[i + 1], "pin"))
                i += 2
            elif a == "-setup":
                eff_kind = ExcKind.MULTICYCLE_SETUP
                i += 1
            elif a == "-hold":
                eff_kind = ExcKind.MULTICYCLE_HOLD
                i += 1
            elif a in ("-start", "-end", "-reset_path"):
                i += 1
            elif takes_value and math.isnan(value):
                raw_v = float(a)
                value = (
                    UnitConverter.to_ps(raw_v, self.units.time_unit)
                    if kind in (ExcKind.MIN_DELAY, ExcKind.MAX_DELAY)
                    else raw_v
                )
                i += 1
            else:
                i += 1

        has_f = bool(from_ids)
        has_th = bool(thru_ids)
        has_t = bool(to_ids)
        # Blueprint Page 6 exact precedence: F+Th+T > F+T > F+Th > Th+T > F/T/Th
        if has_f and has_th and has_t:
            prio = 5
        elif has_f and has_t:
            prio = 4
        elif has_f and has_th:
            prio = 3
        elif has_th and has_t:
            prio = 2
        elif has_f or has_th or has_t:
            prio = 1
        else:
            prio = 0

        con = self.db.constraints
        con.exc_kind.append(int(eff_kind))
        con.exc_priority.append(prio)
        con.exc_order.append(self.exc_order_counter)
        con.exc_value.append(value)
        con.exc_from_csr.append_row(from_ids)
        con.exc_thru_csr.append_row(thru_ids)
        con.exc_to_csr.append_row(to_ids)
        con.exc_alive.append(1)
        self.exc_order_counter += 1
        self.stats.exceptions += 1
        return ""

    def _sdc_set_false_path(self, args: list[Any]) -> str:
        return self._compile_exception(args, ExcKind.FALSE_PATH)

    def _sdc_set_multicycle_path(self, args: list[Any]) -> str:
        return self._compile_exception(args, ExcKind.MULTICYCLE_SETUP, takes_value=True)

    def _sdc_set_min_delay(self, args: list[Any]) -> str:
        return self._compile_exception(args, ExcKind.MIN_DELAY, takes_value=True)

    def _sdc_set_max_delay(self, args: list[Any]) -> str:
        return self._compile_exception(args, ExcKind.MAX_DELAY, takes_value=True)

    def _sdc_set_timing_derate(self, args: list[Any]) -> str:
        is_early = "-early" in args
        is_late = "-late" in args
        is_clk = "-clock" in args
        is_data = "-data" in args
        val: float | None = None
        for a in args:
            if not (isinstance(a, str) and a.startswith("-")):
                val = float(a)
        if val is None:
            raise ParseError("E_SDC_SYNTAX", "Missing derate factor", path=self.current_path)
        con = self.db.constraints
        set_e = is_early or (not is_early and not is_late)
        set_l = is_late or (not is_early and not is_late)
        set_c = is_clk or (not is_clk and not is_data)
        set_d = is_data or (not is_clk and not is_data)
        if set_c and set_e:
            con.derate_clk_early = val
        if set_c and set_l:
            con.derate_clk_late = val
        if set_d and set_e:
            con.derate_data_early = val
        if set_d and set_l:
            con.derate_data_late = val
        self.stats.derates += 1
        return ""

    def _sdc_set_max_transition(self, args: list[Any]) -> str:
        is_clk = "-clock_path" in args
        val = float([a for a in args if not (isinstance(a, str) and a.startswith("-"))][0])
        val_ps = UnitConverter.to_ps(val, self.units.time_unit)
        if is_clk:
            self.db.constraints.drc_max_tran_clk = val_ps
        else:
            self.db.constraints.drc_max_tran_data = val_ps
        self.stats.drc_limits += 1
        return ""

    def _sdc_set_max_capacitance(self, args: list[Any]) -> str:
        val = float([a for a in args if not (isinstance(a, str) and a.startswith("-"))][0])
        self.db.constraints.drc_max_cap = UnitConverter.to_pf(val, self.units.cap_unit)
        self.stats.drc_limits += 1
        return ""

    def _sdc_set_max_fanout(self, args: list[Any]) -> str:
        val = float([a for a in args if not (isinstance(a, str) and a.startswith("-"))][0])
        self.db.constraints.drc_max_fanout = val
        self.stats.drc_limits += 1
        return ""

    def _sdc_set_dont_use(self, args: list[Any]) -> str:
        for a in args:
            for cid in self._resolve_target_ids(a, "lib_cell"):
                self.db.constraints.dont_use_cell_mask[cid] = 1
        return ""

    def _sdc_set_dont_touch(self, args: list[Any]) -> str:
        for a in args:
            if isinstance(a, SdcCollection) and a.kind == "net":
                for nid in a.ids:
                    self.db.netlist.net_flags[nid] = (
                        int(self.db.netlist.net_flags[nid]) | int(NetFlags.DONT_TOUCH)
                    )
            else:
                for iid in self._resolve_target_ids(a, "cell"):
                    self.db.netlist.inst_flags[iid] = (
                        int(self.db.netlist.inst_flags[iid]) | int(InstFlags.DONT_TOUCH)
                    )
        return ""

    def _sdc_set_clock_groups(self, args: list[Any]) -> str:
        _ = args
        self.stats.clock_groups += 1
        return ""

    def _sdc_set_clock_uncertainty(self, args: list[Any]) -> str:
        _ = args
        return ""

    def _sdc_set_clock_latency(self, args: list[Any]) -> str:
        _ = args
        return ""

    def _sdc_set_load(self, args: list[Any]) -> str:
        _ = args
        return ""

    def _sdc_current_design(self, args: list[Any]) -> str:
        _ = args
        return ""

    def _sdc_set_time_unit(self, args: list[Any]) -> str:
        unit_map = {
            "-seconds": "s",
            "-milliseconds": "ms",
            "-microseconds": "us",
            "-nanoseconds": "ns",
            "-picoseconds": "ps",
            "-femtoseconds": "fs",
        }
        for a in args:
            low = str(a).lower()
            if low in unit_map:
                self.units.time_unit = unit_map[low]
        return ""

    def _sdc_set_input_transition(self, args: list[Any]) -> str:
        _ = args
        return ""


def parse_sdc(paths: str | Path | Sequence[str | Path], db: DesignDB) -> SdcStats:
    """Evaluate one or more SDC files into db.constraints using the clean-room Tcl subset."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    stats = SdcStats()
    interp = _SdcInterpreter(db, stats)
    for path in path_list:
        if not path.is_file():
            raise ParseError("E_SDC_IO", f"SDC file not found: {path}", path=str(path))
        interp.current_dir = path.parent
        interp.current_path = str(path)
        interp.eval_script(path.read_text(encoding="utf-8", errors="strict"))
    return stats


__all__ = ["SdcCollection", "SdcStats", "parse_sdc"]
