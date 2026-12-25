"""Liberty (.lib) deterministic lexer, NLDM/DRC parser, and cell families.

Layer: L1 (parsers)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-B — openeco/parsers/liberty.py
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    ArcKind,
    DesignDB,
    Diag,
    DiagSeverity,
    InstFlags,
    ParseError,
    PinDir,
    PinFlags,
    UnitConverter,
)


@dataclass(frozen=True)
class _Token:
    kind: str  # "IDENT", "STRING", "(", ")", "{", "}", ";", ":", ","
    value: str
    line: int
    col: int


@dataclass
class _LibGroup:
    kind: str
    args: list[str]
    attrs: list[tuple[str, list[str]]] = field(default_factory=list)
    complex_attrs: list[tuple[str, list[str]]] = field(default_factory=list)
    groups: list[_LibGroup] = field(default_factory=list)


@dataclass
class _LibUnits:
    time_scale: float = 1.0
    time_unit: str = "ns"
    cap_scale: float = 1.0
    cap_unit: str = "pF"
    res_scale: float = 1.0
    res_unit: str = "kOhm"
    volt_scale: float = 1.0
    volt_unit: str = "V"
    power_scale: float = 1.0
    power_unit: str = "nW"


@dataclass
class _LutTemplate:
    var1: str = ""
    var2: str = ""
    index_1: list[float] = field(default_factory=list)
    index_2: list[float] = field(default_factory=list)


@dataclass
class LibStats:
    """Summary statistics returned by parse_liberty()."""

    libraries: int = 0
    cells: int = 0
    pins: int = 0
    arcs: int = 0
    luts: int = 0
    families: int = 0
    diags: list[Diag] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Single-Pass Clean-Room Lexer
# ---------------------------------------------------------------------------


_PUNCT = frozenset("(){};:,")


def _tokenize_liberty(text: str, path: str) -> list[_Token]:
    tokens: list[_Token] = []
    n = len(text)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = text[i]
        # Whitespace
        if ch in " \t\f\v":
            i += 1
            col += 1
            continue
        if ch == "\r":
            i += 1
            if i < n and text[i] == "\n":
                i += 1
            line += 1
            col = 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Backslash line continuation
        if ch == "\\":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
                line += 1
                col = 1
                continue
            if i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                i += 3
                line += 1
                col = 1
                continue

        # Comments
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "*":
                start_line, start_col = line, col
                i += 2
                col += 2
                closed = False
                while i < n:
                    if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                        i += 2
                        col += 2
                        closed = True
                        break
                    if text[i] == "\n":
                        line += 1
                        col = 1
                    else:
                        col += 1
                    i += 1
                if not closed:
                    raise ParseError(
                        "E_LIB_COMMENT",
                        "Unterminated /* comment",
                        path=path,
                        line=start_line,
                        col=start_col,
                    )
                continue
            if nxt == "/":
                i += 2
                col += 2
                while i < n and text[i] != "\n":
                    i += 1
                    col += 1
                continue

        # Quoted string
        if ch == '"':
            start_line, start_col = line, col
            i += 1
            col += 1
            chars: list[str] = []
            closed = False
            while i < n:
                sc = text[i]
                if sc == "\\" and i + 1 < n:
                    esc = text[i + 1]
                    if esc == "\n":
                        i += 2
                        line += 1
                        col = 1
                        continue
                    if esc == "\r" and i + 2 < n and text[i + 2] == "\n":
                        i += 3
                        line += 1
                        col = 1
                        continue
                    chars.append(esc)
                    i += 2
                    col += 2
                    continue
                if sc == '"':
                    i += 1
                    col += 1
                    closed = True
                    break
                chars.append(sc)
                if sc == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            if not closed:
                raise ParseError(
                    "E_LIB_STRING",
                    "Unterminated string literal",
                    path=path,
                    line=start_line,
                    col=start_col,
                )
            tokens.append(_Token("STRING", "".join(chars), start_line, start_col))
            continue

        # Single-char punctuation
        if ch in _PUNCT:
            tokens.append(_Token(ch, ch, line, col))
            i += 1
            col += 1
            continue

        # Unquoted identifier / number / expression token
        start = i
        start_line, start_col = line, col
        while i < n and text[i] not in " \t\r\n\f\v" and text[i] not in _PUNCT and text[i] != '"':
            if text[i] == "/" and i + 1 < n and text[i + 1] in "/*":
                break
            if text[i] == "\\" and i + 1 < n and text[i + 1] in "\r\n":
                break
            i += 1
            col += 1
        tokens.append(_Token("IDENT", text[start:i], start_line, start_col))

    return tokens


# ---------------------------------------------------------------------------
# Recursive-Descent Group Parser
# ---------------------------------------------------------------------------


class _LibParser:
    def __init__(self, tokens: list[_Token], path: str) -> None:
        self.tokens = tokens
        self.path = path
        self.pos = 0

    def _peek(self) -> _Token | None:
        if self.pos >= len(self.tokens):
            return None
        return self.tokens[self.pos]

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise ParseError("E_LIB_EOF", "Unexpected end of Liberty file", path=self.path)
        self.pos += 1
        return tok

    def _parse_arg_list(self) -> list[str]:
        args: list[str] = []
        current: list[str] = []
        while True:
            tok = self._next()
            if tok.kind == ")":
                if current:
                    args.append(" ".join(current))
                return args
            if tok.kind == ",":
                if current:
                    args.append(" ".join(current))
                    current = []
                continue
            current.append(tok.value)

    def parse_top_groups(self) -> list[_LibGroup]:
        groups: list[_LibGroup] = []
        while self._peek() is not None:
            groups.append(self._parse_group())
        return groups

    def _parse_group(self) -> _LibGroup:
        name_tok = self._next()
        if name_tok.kind != "IDENT":
            raise ParseError(
                "E_LIB_SYNTAX",
                f"Expected group name, got {name_tok.value!r}",
                path=self.path,
                line=name_tok.line,
                col=name_tok.col,
            )
        lp = self._next()
        if lp.kind != "(":
            raise ParseError(
                "E_LIB_SYNTAX",
                f"Expected '(' after group {name_tok.value!r}, got {lp.value!r}",
                path=self.path,
                line=lp.line,
                col=lp.col,
            )
        args = self._parse_arg_list()
        lb = self._next()
        if lb.kind != "{":
            raise ParseError(
                "E_LIB_SYNTAX",
                f"Expected '{{' opening group {name_tok.value!r}, got {lb.value!r}",
                path=self.path,
                line=lb.line,
                col=lb.col,
            )
        group = _LibGroup(kind=name_tok.value, args=args)
        while True:
            tok = self._peek()
            if tok is None:
                raise ParseError(
                    "E_LIB_EOF",
                    f"Unterminated group {name_tok.value!r}",
                    path=self.path,
                    line=name_tok.line,
                    col=name_tok.col,
                )
            if tok.kind == "}":
                self._next()
                # Tolerate optional trailing semicolon after group close
                nxt = self._peek()
                if nxt is not None and nxt.kind == ";":
                    self._next()
                return group
            if tok.kind == ";":
                self._next()
                continue
            if tok.kind != "IDENT":
                raise ParseError(
                    "E_LIB_SYNTAX",
                    f"Unexpected token {tok.value!r} in group {name_tok.value!r}",
                    path=self.path,
                    line=tok.line,
                    col=tok.col,
                )
            key = self._next()
            sep = self._peek()
            if sep is None:
                raise ParseError(
                    "E_LIB_EOF",
                    f"Unexpected EOF after {key.value!r}",
                    path=self.path,
                    line=key.line,
                    col=key.col,
                )
            if sep.kind == ":":
                self._next()
                vals: list[str] = []
                while True:
                    vt = self._peek()
                    if vt is None or vt.kind in (";", "}"):
                        if vt is not None and vt.kind == ";":
                            self._next()
                        break
                    vals.append(self._next().value)
                group.attrs.append((key.value, vals))
            elif sep.kind == "(":
                self._next()
                cargs = self._parse_arg_list()
                after = self._peek()
                if after is not None and after.kind == "{":
                    self._next()
                    sub = _LibGroup(kind=key.value, args=cargs)
                    self._parse_group_body(sub, key)
                    group.groups.append(sub)
                else:
                    if after is not None and after.kind == ";":
                        self._next()
                    group.complex_attrs.append((key.value, cargs))
            else:
                raise ParseError(
                    "E_LIB_SYNTAX",
                    f"Expected ':' or '(' after {key.value!r}, got {sep.value!r}",
                    path=self.path,
                    line=sep.line,
                    col=sep.col,
                )

    def _parse_group_body(self, group: _LibGroup, open_tok: _Token) -> None:
        while True:
            tok = self._peek()
            if tok is None:
                raise ParseError(
                    "E_LIB_EOF",
                    f"Unterminated group {group.kind!r}",
                    path=self.path,
                    line=open_tok.line,
                    col=open_tok.col,
                )
            if tok.kind == "}":
                self._next()
                nxt = self._peek()
                if nxt is not None and nxt.kind == ";":
                    self._next()
                return
            if tok.kind == ";":
                self._next()
                continue
            if tok.kind != "IDENT":
                raise ParseError(
                    "E_LIB_SYNTAX",
                    f"Unexpected token {tok.value!r} in group {group.kind!r}",
                    path=self.path,
                    line=tok.line,
                    col=tok.col,
                )
            key = self._next()
            sep = self._peek()
            if sep is None:
                raise ParseError(
                    "E_LIB_EOF",
                    f"Unexpected EOF after {key.value!r}",
                    path=self.path,
                    line=key.line,
                    col=key.col,
                )
            if sep.kind == ":":
                self._next()
                vals: list[str] = []
                while True:
                    vt = self._peek()
                    if vt is None or vt.kind in (";", "}"):
                        if vt is not None and vt.kind == ";":
                            self._next()
                        break
                    vals.append(self._next().value)
                group.attrs.append((key.value, vals))
            elif sep.kind == "(":
                self._next()
                cargs = self._parse_arg_list()
                after = self._peek()
                if after is not None and after.kind == "{":
                    self._next()
                    sub = _LibGroup(kind=key.value, args=cargs)
                    self._parse_group_body(sub, key)
                    group.groups.append(sub)
                else:
                    if after is not None and after.kind == ";":
                        self._next()
                    group.complex_attrs.append((key.value, cargs))
            else:
                raise ParseError(
                    "E_LIB_SYNTAX",
                    f"Expected ':' or '(' after {key.value!r}, got {sep.value!r}",
                    path=self.path,
                    line=sep.line,
                    col=sep.col,
                )


# ---------------------------------------------------------------------------
# Unit & Numeric Helpers
# ---------------------------------------------------------------------------


def _parse_unit_spec(spec: str, default_unit: str, path: str) -> tuple[float, str]:
    """Parse Liberty unit string like '1ns', '100ps', '1kohm', '1nW' without regex."""
    s = spec.strip()
    if not s:
        return 1.0, default_unit
    idx = 0
    while idx < len(s) and (s[idx].isdigit() or s[idx] in ".-+"):
        idx += 1
    num_str = s[:idx].strip()
    unit_str = s[idx:].strip() or default_unit
    try:
        scale = float(num_str) if num_str else 1.0
    except ValueError as exc:
        raise ParseError("E_LIB_UNIT", f"Invalid unit spec {spec!r}", path=path) from exc
    return scale, unit_str


def _parse_float_list(raw_items: Sequence[str], path: str) -> list[float]:
    values: list[float] = []
    for item in raw_items:
        for part in item.replace("\n", " ").split(","):
            tok = part.strip()
            if not tok:
                continue
            try:
                values.append(float(tok))
            except ValueError as exc:
                raise ParseError(
                    "E_LIB_NUM", f"Invalid numeric LUT entry {tok!r}", path=path
                ) from exc
    return values


def _attr_map(group: _LibGroup) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, vals in group.attrs:
        out[key] = vals
    return out


def _first_float(attrs: dict[str, list[str]], key: str, default: float = math.nan) -> float:
    vals = attrs.get(key)
    if not vals:
        return default
    try:
        return float(vals[0])
    except ValueError:
        return default


def _first_str(attrs: dict[str, list[str]], key: str, default: str = "") -> str:
    vals = attrs.get(key)
    return " ".join(vals).strip() if vals else default


def _convert_lut_axis(
    values: list[float],
    variable_name: str,
    units: _LibUnits,
) -> list[float]:
    v = variable_name.lower()
    if "cap" in v:
        return [UnitConverter.to_pf(x, units.cap_unit, scale=units.cap_scale) for x in values]
    if "tran" in v or "time" in v or "slew" in v:
        return [UnitConverter.to_ps(x, units.time_unit, scale=units.time_scale) for x in values]
    return list(values)


# ---------------------------------------------------------------------------
# Boolean Function Canonicalization (PDK-Agnostic Cell Families)
# ---------------------------------------------------------------------------


def _tokenize_bool(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    ops = set("()'!~&*|+^")
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ops:
            tokens.append(ch)
            i += 1
            continue
        start = i
        while i < n and not expr[i].isspace() and expr[i] not in ops:
            i += 1
        tokens.append(expr[start:i])
    return tokens


class _BoolParser:
    """Clean-room recursive-descent parser for Liberty Boolean function syntax."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.inputs: list[str] = []

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> tuple[str, object]:
        return self._parse_or()

    def _parse_or(self) -> tuple[str, object]:
        node = self._parse_xor()
        while self._peek() in ("|", "+"):
            self._next()
            rhs = self._parse_xor()
            node = ("or", (node, rhs))
        return node

    def _parse_xor(self) -> tuple[str, object]:
        node = self._parse_and()
        while self._peek() == "^":
            self._next()
            rhs = self._parse_and()
            node = ("xor", (node, rhs))
        return node

    def _parse_and(self) -> tuple[str, object]:
        node = self._parse_unary()
        while True:
            nxt = self._peek()
            if nxt in ("&", "*"):
                self._next()
                rhs = self._parse_unary()
                node = ("and", (node, rhs))
            elif nxt is not None and nxt not in (")", "|", "+", "^"):
                # Implicit juxtaposition AND (common in Liberty: "A B" == "A & B")
                rhs = self._parse_unary()
                node = ("and", (node, rhs))
            else:
                break
        return node

    def _parse_unary(self) -> tuple[str, object]:
        if self._peek() in ("!", "~"):
            self._next()
            return ("not", self._parse_unary())
        node = self._parse_primary()
        while self._peek() == "'":
            self._next()
            node = ("not", node)
        return node

    def _parse_primary(self) -> tuple[str, object]:
        tok = self._peek()
        if tok is None:
            return ("const", 0)
        if tok == "(":
            self._next()
            node = self._parse_or()
            if self._peek() == ")":
                self._next()
            return node
        self._next()
        if tok == "0":
            return ("const", 0)
        if tok == "1":
            return ("const", 1)
        if tok not in self.inputs:
            self.inputs.append(tok)
        return ("var", tok)


def _eval_bool(node: tuple[str, object], env: dict[str, int]) -> int:
    kind, payload = node
    if kind == "const":
        return int(payload)  # type: ignore[arg-type]
    if kind == "var":
        return env.get(str(payload), 0)
    if kind == "not":
        return 1 - _eval_bool(payload, env)  # type: ignore[arg-type]
    lhs, rhs = payload  # type: ignore[misc]
    lv = _eval_bool(lhs, env)
    rv = _eval_bool(rhs, env)
    if kind == "and":
        return lv & rv
    if kind == "or":
        return lv | rv
    return lv ^ rv


def canonical_cell_family_sig(
    in_count: int,
    out_functions: Sequence[str],
    seq_kind: int,
) -> str | None:
    """Compute PDK-agnostic canonical family signature from Boolean truth tables.

    Returns None for cells lacking Boolean output functions (e.g. black-box macros)
    unless sequential (which still hashes pin arity + seq kind).
    """
    if not out_functions and seq_kind == 0:
        return None
    if seq_kind != 0:
        return f"SEQ:{seq_kind}:IN{in_count}:OUT{len(out_functions)}"

    parsed_asts: list[tuple[str, object]] = []
    vars_union: list[str] = []
    for func in out_functions:
        tokens = _tokenize_bool(func)
        if not tokens:
            continue
        bp = _BoolParser(tokens)
        ast_node = bp.parse()
        parsed_asts.append(ast_node)
        for v in bp.inputs:
            if v not in vars_union:
                vars_union.append(v)

    if not parsed_asts:
        return None

    k = len(vars_union)
    if k <= 5:
        # Exact canonicalization across all input permutations.
        best_bits: str | None = None
        for perm in itertools.permutations(vars_union):
            chunks: list[str] = []
            for ast_node in parsed_asts:
                bits: list[str] = []
                for mask in range(1 << k):
                    env = {perm[b]: (mask >> b) & 1 for b in range(k)}
                    bits.append(str(_eval_bool(ast_node, env)))
                chunks.append("".join(bits))
            candidate = "|".join(chunks)
            if best_bits is None or candidate < best_bits:
                best_bits = candidate
        digest = hashlib.sha256(best_bits.encode("ascii")).hexdigest()[:16] if best_bits else "0"
    else:
        # For wide cells (>5 vars), use sorted cofactor weights to avoid k! blow-up.
        weights: list[tuple[int, str]] = []
        for ast_node in parsed_asts:
            ones = 0
            sample_bits: list[str] = []
            for mask in range(min(1 << k, 64)):
                env = {vars_union[b]: (mask >> b) & 1 for b in range(k)}
                val = _eval_bool(ast_node, env)
                ones += val
                sample_bits.append(str(val))
            weights.append((ones, "".join(sample_bits)))
        weights.sort()
        digest = hashlib.sha256(repr(weights).encode("ascii")).hexdigest()[:16]

    return f"COMB:IN{in_count}:OUT{len(parsed_asts)}:TT{digest}"


# ---------------------------------------------------------------------------
# Timing Arc / Direction / LUT Mapping Helpers
# ---------------------------------------------------------------------------


def _map_pin_dir(raw: str) -> PinDir:
    d = raw.strip().lower()
    if d == "input":
        return PinDir.INPUT
    if d == "output":
        return PinDir.OUTPUT
    if d == "inout":
        return PinDir.INOUT
    if d == "internal":
        return PinDir.INTERNAL
    return PinDir.UNKNOWN


def _map_arc_kind(timing_type: str) -> ArcKind:
    t = timing_type.strip().lower()
    if t in ("", "combinational", "rising_edge", "falling_edge", "clear", "preset", "three_state"):
        return ArcKind.CELL
    if t.startswith("setup"):
        return ArcKind.SETUP
    if t.startswith("hold"):
        return ArcKind.HOLD
    if t.startswith("recovery"):
        return ArcKind.RECOVERY
    if t.startswith("removal"):
        return ArcKind.REMOVAL
    if t == "min_pulse_width":
        return ArcKind.MPW
    if t == "clock_gating_setup":
        return ArcKind.CGATE_SETUP
    if t == "clock_gating_hold":
        return ArcKind.CGATE_HOLD
    return ArcKind.CELL


def _map_arc_sense(timing_sense: str) -> int:
    s = timing_sense.strip().lower()
    if s == "positive_unate":
        return 1
    if s == "negative_unate":
        return 2
    if s == "non_unate":
        return 3
    return 0


def _compile_lut(
    lut_grp: _LibGroup,
    templates: dict[str, _LutTemplate],
    units: _LibUnits,
    db: DesignDB,
    path: str,
) -> int:
    tmpl_name = lut_grp.args[0].strip() if lut_grp.args else ""
    tmpl = templates.get(tmpl_name, _LutTemplate())

    idx1_raw: list[float] = list(tmpl.index_1)
    idx2_raw: list[float] = list(tmpl.index_2)
    vals_raw: list[float] = []
    for cname, cargs in lut_grp.complex_attrs:
        if cname == "index_1":
            idx1_raw = _parse_float_list(cargs, path)
        elif cname == "index_2":
            idx2_raw = _parse_float_list(cargs, path)
        elif cname == "values":
            vals_raw = _parse_float_list(cargs, path)

    idx1 = _convert_lut_axis(idx1_raw, tmpl.var1, units)
    idx2 = _convert_lut_axis(idx2_raw, tmpl.var2, units)
    # Preserve negative values for setup/hold/recovery/removal constraint LUTs.
    vals_ps = [
        UnitConverter.to_ps(v, units.time_unit, scale=units.time_scale, check_delay_bounds=False)
        for v in vals_raw
    ]
    ndim = 2 if idx2 else (1 if idx1 else 0)

    lib = db.lib
    lut_id = lib.lut_ndim.append(ndim)
    lib.lut_idx1_csr.append_row(idx1)
    lib.lut_idx2_csr.append_row(idx2)
    lib.lut_vals_csr.append_row(vals_ps)
    return lut_id


def _read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="strict")


def _ingest_library_with_buffers(
    lib_grp: _LibGroup,
    db: DesignDB,
    stats: LibStats,
    path: str,
) -> None:
    """Ingest one library(...) group into LibStore with clean CSR batch assembly."""
    from openeco.db.schema import CSRList

    s = db.strings
    lib = db.lib
    lattrs = _attr_map(lib_grp)
    units = _LibUnits()

    if "time_unit" in lattrs:
        units.time_scale, units.time_unit = _parse_unit_spec(
            _first_str(lattrs, "time_unit"), "ns", path
        )
    if "pulling_resistance_unit" in lattrs:
        units.res_scale, units.res_unit = _parse_unit_spec(
            _first_str(lattrs, "pulling_resistance_unit"), "kOhm", path
        )
    if "voltage_unit" in lattrs:
        units.volt_scale, units.volt_unit = _parse_unit_spec(
            _first_str(lattrs, "voltage_unit"), "V", path
        )
    if "leakage_power_unit" in lattrs:
        units.power_scale, units.power_unit = _parse_unit_spec(
            _first_str(lattrs, "leakage_power_unit"), "nW", path
        )
    for cname, cargs in lib_grp.complex_attrs:
        if cname == "capacitive_load_unit" and len(cargs) >= 2:
            try:
                units.cap_scale = float(cargs[0].strip())
            except ValueError as exc:
                raise ParseError(
                    "E_LIB_UNIT", f"Invalid capacitive_load_unit {cargs!r}", path=path
                ) from exc
            units.cap_unit = cargs[1].strip()

    slew_lo = _first_float(lattrs, "slew_lower_threshold_pct_rise", 10.0) / 100.0
    slew_hi = _first_float(lattrs, "slew_upper_threshold_pct_rise", 90.0) / 100.0
    slew_derate = _first_float(lattrs, "slew_derate_from_library", 1.0)
    nom_v_raw = _first_float(lattrs, "nom_voltage", math.nan)
    nom_v = (
        UnitConverter.to_v(nom_v_raw, units.volt_unit, scale=units.volt_scale)
        if math.isfinite(nom_v_raw) and nom_v_raw > 0.0
        else math.nan
    )
    nom_temp = _first_float(lattrs, "nom_temperature", math.nan)
    nom_proc = _first_float(lattrs, "nom_process", 1.0)

    lib_name = lib_grp.args[0].strip() if lib_grp.args else Path(path).stem
    lib_id = lib.add_lib(
        s.intern(lib_name),
        slew_thresh_lo=slew_lo,
        slew_thresh_hi=slew_hi,
        slew_derate=slew_derate,
        nom_voltage=nom_v,
        nom_temp=nom_temp,
        nom_process=nom_proc,
    )
    stats.libraries += 1

    templates: dict[str, _LutTemplate] = {}
    for sub in lib_grp.groups:
        if sub.kind in ("lu_table_template", "power_lut_template") and sub.args:
            tattrs = _attr_map(sub)
            tmpl = _LutTemplate(
                var1=_first_str(tattrs, "variable_1"),
                var2=_first_str(tattrs, "variable_2"),
            )
            for cname, cargs in sub.complex_attrs:
                if cname == "index_1":
                    tmpl.index_1 = _parse_float_list(cargs, path)
                elif cname == "index_2":
                    tmpl.index_2 = _parse_float_list(cargs, path)
            templates[sub.args[0].strip()] = tmpl

    sig_to_family: dict[str, int] = {}
    family_members: list[list[int]] = []
    for fid in range(lib.num_families):
        sig_str = s.lookup(int(lib.family_sig_str[fid]))
        sig_to_family[sig_str] = fid
        family_members.append([int(x) for x in lib.family_cells_csr.row(fid)])

    cell_pin_updates: dict[int, list[int]] = {}
    pin_arc_updates: dict[int, list[int]] = {}

    for sub in lib_grp.groups:
        if sub.kind != "cell":
            continue
        cname = sub.args[0].strip() if sub.args else ""
        if not cname:
            stats.diags.append(
                Diag(
                    code="W_LIB_EMPTY_CELL",
                    severity=DiagSeverity.WARNING,
                    message="Encountered unnamed cell() group; skipped",
                    entity_kind="lib.cells",
                )
            )
            continue
        cattrs = _attr_map(sub)
        area_raw = _first_float(cattrs, "area", 0.0)
        leak_raw = _first_float(cattrs, "cell_leakage_power", 0.0)
        area = UnitConverter.validate_area_um2(max(0.0, area_raw))
        leakage = (
            UnitConverter.to_nw(max(0.0, leak_raw), units.power_unit, scale=units.power_scale)
            if math.isfinite(leak_raw)
            else 0.0
        )
        fp_name = _first_str(cattrs, "cell_footprint") or _first_str(cattrs, "match_footprint")
        fp_str_id = s.intern(fp_name) if fp_name else INVALID_ID

        seq_kind = 0
        cflags = InstFlags.NONE
        if _first_str(cattrs, "is_macro").lower() == "true":
            cflags |= InstFlags.MACRO
        for cg in sub.groups:
            if cg.kind == "ff":
                cflags |= InstFlags.SEQ
                seq_kind = 1
            elif cg.kind == "latch":
                cflags |= InstFlags.SEQ | InstFlags.LATCH
                seq_kind = 2

        cid = lib.add_cell(
            s.intern(cname),
            lib_id=lib_id,
            footprint_str=fp_str_id,
            area=area,
            leakage=leakage,
            flags=cflags,
        )
        stats.cells += 1

        pin_name_to_id: dict[str, int] = {}
        cell_pin_ids: list[int] = []
        pending_timings: list[tuple[int, _LibGroup]] = []
        in_count = 0
        out_funcs: list[str] = []

        for pg in sub.groups:
            if pg.kind not in ("pin", "bus"):
                continue
            pname = pg.args[0].strip() if pg.args else ""
            if not pname:
                continue
            pattrs = _attr_map(pg)
            pdir = _map_pin_dir(_first_str(pattrs, "direction"))
            if pdir == PinDir.INPUT:
                in_count += 1
            func_str = _first_str(pattrs, "function")
            if pdir in (PinDir.OUTPUT, PinDir.INOUT) and func_str:
                out_funcs.append(func_str)

            base_cap_raw = _first_float(pattrs, "capacitance", 0.0)
            cap_r_raw = _first_float(pattrs, "rise_capacitance", base_cap_raw)
            cap_f_raw = _first_float(pattrs, "fall_capacitance", base_cap_raw)
            cap_r = UnitConverter.to_pf(max(0.0, cap_r_raw), units.cap_unit, scale=units.cap_scale)
            cap_f = UnitConverter.to_pf(max(0.0, cap_f_raw), units.cap_unit, scale=units.cap_scale)

            mt_raw = _first_float(pattrs, "max_transition", math.nan)
            mc_raw = _first_float(pattrs, "max_capacitance", math.nan)
            mf_raw = _first_float(pattrs, "max_fanout", math.nan)
            fl_raw = _first_float(pattrs, "fanout_load", 0.0)
            max_tran = (
                UnitConverter.to_ps(mt_raw, units.time_unit, scale=units.time_scale)
                if math.isfinite(mt_raw)
                else math.nan
            )
            max_cap = (
                UnitConverter.to_pf(max(0.0, mc_raw), units.cap_unit, scale=units.cap_scale)
                if math.isfinite(mc_raw)
                else math.nan
            )

            pflags = PinFlags.NONE
            if _first_str(pattrs, "clock").lower() == "true":
                pflags |= PinFlags.CLOCK

            lpid = lib.add_pin(
                cid,
                s.intern(pname),
                direction=pdir,
                flags=pflags,
                cap_rise=cap_r,
                cap_fall=cap_f,
                max_tran=max_tran,
                max_cap=max_cap,
                max_fanout=mf_raw,
                fanout_load=fl_raw if math.isfinite(fl_raw) else 0.0,
            )
            pin_name_to_id[pname] = lpid
            cell_pin_ids.append(lpid)
            stats.pins += 1

            for tg in pg.groups:
                if tg.kind == "timing":
                    pending_timings.append((lpid, tg))

        pin_arc_lists: dict[int, list[int]] = {pid: [] for pid in cell_pin_ids}
        for to_lpid, tg in pending_timings:
            tattrs = _attr_map(tg)
            rel_name = _first_str(tattrs, "related_pin")
            from_lpid = pin_name_to_id.get(rel_name, INVALID_ID)
            t_type = _first_str(tattrs, "timing_type")
            t_sense = _first_str(tattrs, "timing_sense")
            when_expr = _first_str(tattrs, "when") or _first_str(tattrs, "sdf_cond")

            lut_rise = INVALID_ID
            lut_fall = INVALID_ID
            slew_rise = INVALID_ID
            slew_fall = INVALID_ID
            for lg in tg.groups:
                if lg.kind in ("cell_rise", "rise_constraint"):
                    lut_rise = _compile_lut(lg, templates, units, db, path)
                    stats.luts += 1
                elif lg.kind in ("cell_fall", "fall_constraint"):
                    lut_fall = _compile_lut(lg, templates, units, db, path)
                    stats.luts += 1
                elif lg.kind == "rise_transition":
                    slew_rise = _compile_lut(lg, templates, units, db, path)
                    stats.luts += 1
                elif lg.kind == "fall_transition":
                    slew_fall = _compile_lut(lg, templates, units, db, path)
                    stats.luts += 1

            aid = lib.arc_from_pin_id.append(from_lpid)
            lib.arc_to_pin_id.append(to_lpid)
            lib.arc_kind.append(_map_arc_kind(t_type))
            lib.arc_sense.append(_map_arc_sense(t_sense))
            lib.arc_when_str.append(s.intern(when_expr) if when_expr else INVALID_ID)
            lib.arc_lut_rise_id.append(lut_rise)
            lib.arc_lut_fall_id.append(lut_fall)
            lib.arc_slew_lut_rise_id.append(slew_rise)
            lib.arc_slew_lut_fall_id.append(slew_fall)
            lib.arc_alive.append(1)
            pin_arc_lists[to_lpid].append(aid)
            stats.arcs += 1

        cell_pin_updates[cid] = cell_pin_ids
        for lpid, aids in pin_arc_lists.items():
            pin_arc_updates[lpid] = aids

        sig = canonical_cell_family_sig(in_count, out_funcs, seq_kind)
        if sig is not None:
            fid = sig_to_family.get(sig)
            if fid is None:
                fid = lib.family_sig_str.append(s.intern(sig))
                sig_to_family[sig] = fid
                family_members.append([])
                stats.families += 1
            lib.cell_family_id[cid] = fid
            family_members[fid].append(cid)

    cell_rows = [
        cell_pin_updates.get(c, lib.cell_pin_csr.row(c).tolist()) for c in range(lib.num_cells)
    ]
    lib.cell_pin_csr = CSRList.from_rows(cell_rows, dtype=np.uint32)

    pin_rows = [
        pin_arc_updates.get(p, lib.pin_arc_csr.row(p).tolist()) for p in range(lib.num_pins)
    ]
    lib.pin_arc_csr = CSRList.from_rows(pin_rows, dtype=np.uint32)
    lib.family_cells_csr = CSRList.from_rows(family_members, dtype=np.uint32)


def parse_liberty(paths: str | Path | Sequence[str | Path], db: DesignDB) -> LibStats:
    """Parse one or more Liberty (.lib / .lib.gz) files into db.lib."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    stats = LibStats()
    for path in path_list:
        if not path.is_file():
            raise ParseError("E_LIB_IO", f"Liberty file not found: {path}", path=str(path))
        text = _read_text(path)
        tokens = _tokenize_liberty(text, str(path))
        groups = _LibParser(tokens, str(path)).parse_top_groups()
        for grp in groups:
            if grp.kind != "library":
                raise ParseError(
                    "E_LIB_SYNTAX",
                    f"Expected top-level library() group, got {grp.kind!r}",
                    path=str(path),
                )
            _ingest_library_with_buffers(grp, db, stats, str(path))
    return stats


__all__ = ["LibStats", "canonical_cell_family_sig", "parse_liberty"]
