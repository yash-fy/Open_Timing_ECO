"""IEEE 1364 gate-level Verilog parser and elaborator.

Layer: L1 (parsers)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-B — openeco/parsers/verilog.py
"""

from __future__ import annotations

import gzip
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openeco.db.schema import (
    INVALID_ID,
    CSRList,
    DesignDB,
    Diag,
    DiagSeverity,
    InstFlags,
    NetFlags,
    ParseError,
    PinDir,
    PinFlags,
)

# ---------------------------------------------------------------------------
# Internal AST & Stats
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _VTok:
    kind: str  # "IDENT", "ESCAPED", "NUM", punct char
    value: str
    line: int
    col: int


@dataclass
class _VPortDecl:
    name: str
    direction: PinDir
    msb: int | None = None
    lsb: int | None = None


@dataclass
class _VNetDecl:
    name: str
    msb: int | None = None
    lsb: int | None = None
    const_val: int | None = None  # 0 for supply0, 1 for supply1


@dataclass
class _VInst:
    master: str
    inst_name: str
    named_conns: list[tuple[str, str]]  # (port_name, raw_expr)
    pos_conns: list[str]
    is_named: bool


@dataclass
class _VModule:
    name: str
    ports: list[str] = field(default_factory=list)
    port_decls: dict[str, _VPortDecl] = field(default_factory=dict)
    net_decls: dict[str, _VNetDecl] = field(default_factory=dict)
    assigns: list[tuple[str, str]] = field(default_factory=list)
    insts: list[_VInst] = field(default_factory=list)


@dataclass
class NetlistStats:
    """Summary statistics returned by parse_verilog()."""

    modules: int = 0
    leaf_insts: int = 0
    hier_insts: int = 0
    blackbox_insts: int = 0
    pins: int = 0
    nets: int = 0
    assigns: int = 0
    const_nets: int = 0
    escaped_ids: int = 0
    diags: list[Diag] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Clean-Room IEEE 1364 Gate-Level Lexer
# ---------------------------------------------------------------------------


_VPUNCT = frozenset("(){}[],;:.=#")


def _tokenize_verilog(text: str, path: str) -> tuple[list[_VTok], int]:
    tokens: list[_VTok] = []
    escaped_count = 0
    n = len(text)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = text[i]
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

        # Comments
        if ch == "/" and i + 1 < n:
            if text[i + 1] == "/":
                i += 2
                col += 2
                while i < n and text[i] != "\n":
                    i += 1
                    col += 1
                continue
            if text[i + 1] == "*":
                sl, sc = line, col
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
                        "E_V_COMMENT", "Unterminated /* comment", path=path, line=sl, col=sc
                    )
                continue

        # Compiler directives (`timescale, `celldefine, etc.) ignored to end of line.
        if ch == "`":
            while i < n and text[i] != "\n":
                i += 1
                col += 1
            continue

        # Escaped identifier: starts with '\' and terminates strictly at whitespace.
        if ch == "\\":
            start = i
            sl, sc = line, col
            while i < n and text[i] not in " \t\r\n\f\v":
                i += 1
                col += 1
            tokens.append(_VTok("ESCAPED", text[start:i], sl, sc))
            escaped_count += 1
            continue

        # Based literal starting with apostrophe ('b0, '0, '1) or digits.
        if ch == "'":
            start = i
            sl, sc = line, col
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] in "_xzXZ"):
                i += 1
                col += 1
            tokens.append(_VTok("NUM", text[start:i], sl, sc))
            continue

        if ch.isdigit():
            start = i
            sl, sc = line, col
            while i < n and (text[i].isdigit() or text[i] == "_"):
                i += 1
                col += 1
            if i < n and text[i] == "'":
                i += 1
                col += 1
                while i < n and (text[i].isalnum() or text[i] in "_xzXZ"):
                    i += 1
                    col += 1
            tokens.append(_VTok("NUM", text[start:i], sl, sc))
            continue

        if ch in _VPUNCT:
            tokens.append(_VTok(ch, ch, line, col))
            i += 1
            col += 1
            continue

        # Simple identifier
        if ch.isalpha() or ch in "_$":
            start = i
            sl, sc = line, col
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] in "_$"):
                i += 1
                col += 1
            tokens.append(_VTok("IDENT", text[start:i], sl, sc))
            continue

        raise ParseError(
            "E_V_CHAR", f"Unexpected character {ch!r} in Verilog", path=path, line=line, col=col
        )

    return tokens, escaped_count


# ---------------------------------------------------------------------------
# Recursive-Descent Module Parser
# ---------------------------------------------------------------------------


_DIR_KEYWORDS = {
    "input": PinDir.INPUT,
    "output": PinDir.OUTPUT,
    "inout": PinDir.INOUT,
}
_NET_KEYWORDS = {"wire", "tri", "supply0", "supply1"}


class _VParser:
    def __init__(self, tokens: list[_VTok], path: str) -> None:
        self.tokens = tokens
        self.path = path
        self.pos = 0

    def _peek(self, offset: int = 0) -> _VTok | None:
        idx = self.pos + offset
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return None

    def _next(self) -> _VTok:
        tok = self._peek()
        if tok is None:
            raise ParseError("E_V_EOF", "Unexpected end of Verilog file", path=self.path)
        self.pos += 1
        return tok

    def _expect(self, kind: str) -> _VTok:
        tok = self._next()
        if tok.kind != kind:
            raise ParseError(
                "E_V_SYNTAX",
                f"Expected {kind!r}, got {tok.value!r}",
                path=self.path,
                line=tok.line,
                col=tok.col,
            )
        return tok

    def _parse_range(self) -> tuple[int, int]:
        self._expect("[")
        msb = int(self._expect("NUM").value.replace("_", ""))
        self._expect(":")
        lsb = int(self._expect("NUM").value.replace("_", ""))
        self._expect("]")
        return msb, lsb

    def _read_expr_until(self, stop_kinds: set[str]) -> str:
        parts: list[str] = []
        depth_paren = 0
        depth_brace = 0
        while True:
            tok = self._peek()
            if tok is None:
                raise ParseError("E_V_EOF", "Unexpected EOF in expression", path=self.path)
            if depth_paren == 0 and depth_brace == 0 and tok.kind in stop_kinds:
                return " ".join(parts)
            self._next()
            if tok.kind == "(":
                depth_paren += 1
            elif tok.kind == ")":
                depth_paren -= 1
            elif tok.kind == "{":
                depth_brace += 1
            elif tok.kind == "}":
                depth_brace -= 1
            parts.append(tok.value)

    def parse_modules(self) -> list[_VModule]:
        modules: list[_VModule] = []
        while self._peek() is not None:
            tok = self._next()
            if tok.kind != "IDENT" or tok.value != "module":
                raise ParseError(
                    "E_V_SYNTAX",
                    f"Expected 'module', got {tok.value!r}",
                    path=self.path,
                    line=tok.line,
                    col=tok.col,
                )
            modules.append(self._parse_module())
        return modules

    def _parse_module(self) -> _VModule:
        name_tok = self._next()
        if name_tok.kind not in ("IDENT", "ESCAPED"):
            raise ParseError(
                "E_V_SYNTAX",
                f"Expected module name, got {name_tok.value!r}",
                path=self.path,
                line=name_tok.line,
                col=name_tok.col,
            )
        mod = _VModule(name=name_tok.value)

        # Optional parameter override skip #( ... )
        if self._peek() is not None and self._peek().kind == "#":  # type: ignore[union-attr]
            self._next()
            self._expect("(")
            depth = 1
            while depth > 0:
                t = self._next()
                if t.kind == "(":
                    depth += 1
                elif t.kind == ")":
                    depth -= 1

        # Optional port list
        if self._peek() is not None and self._peek().kind == "(":  # type: ignore[union-attr]
            self._next()
            cur_dir: PinDir | None = None
            cur_range: tuple[int, int] | None = None
            while True:
                tok = self._peek()
                if tok is None:
                    raise ParseError("E_V_EOF", "Unterminated module port list", path=self.path)
                if tok.kind == ")":
                    self._next()
                    break
                if tok.kind == ",":
                    self._next()
                    continue
                if tok.kind == "IDENT" and tok.value in _DIR_KEYWORDS:
                    cur_dir = _DIR_KEYWORDS[self._next().value]
                    if self._peek() is not None and self._peek().value == "wire":  # type: ignore[union-attr]
                        self._next()
                    cur_range = (
                        self._parse_range()
                        if self._peek() is not None and self._peek().kind == "["  # type: ignore[union-attr]
                        else None
                    )
                    continue
                pname_tok = self._next()
                if pname_tok.kind not in ("IDENT", "ESCAPED"):
                    raise ParseError(
                        "E_V_SYNTAX",
                        f"Expected port identifier, got {pname_tok.value!r}",
                        path=self.path,
                        line=pname_tok.line,
                        col=pname_tok.col,
                    )
                mod.ports.append(pname_tok.value)
                if cur_dir is not None:
                    msb, lsb = cur_range if cur_range is not None else (None, None)
                    mod.port_decls[pname_tok.value] = _VPortDecl(pname_tok.value, cur_dir, msb, lsb)
        self._expect(";")

        # Module body
        while True:
            tok = self._peek()
            if tok is None:
                raise ParseError(
                    "E_V_EOF", f"Missing 'endmodule' for {mod.name}", path=self.path
                )
            if tok.kind == "IDENT" and tok.value == "endmodule":
                self._next()
                return mod
            if tok.kind == ";":
                self._next()
                continue
            if tok.kind == "IDENT" and tok.value in _DIR_KEYWORDS:
                pdir = _DIR_KEYWORDS[self._next().value]
                if self._peek() is not None and self._peek().value in _NET_KEYWORDS:  # type: ignore[union-attr]
                    self._next()
                rng = (
                    self._parse_range()
                    if self._peek() is not None and self._peek().kind == "["  # type: ignore[union-attr]
                    else (None, None)
                )
                while True:
                    id_tok = self._next()
                    if id_tok.kind not in ("IDENT", "ESCAPED"):
                        raise ParseError(
                            "E_V_SYNTAX",
                            f"Expected port name, got {id_tok.value!r}",
                            path=self.path,
                            line=id_tok.line,
                            col=id_tok.col,
                        )
                    mod.port_decls[id_tok.value] = _VPortDecl(id_tok.value, pdir, rng[0], rng[1])
                    if id_tok.value not in mod.ports:
                        mod.ports.append(id_tok.value)
                    sep = self._next()
                    if sep.kind == ";":
                        break
                    if sep.kind != ",":
                        raise ParseError(
                            "E_V_SYNTAX",
                            f"Expected ',' or ';', got {sep.value!r}",
                            path=self.path,
                            line=sep.line,
                            col=sep.col,
                        )
                continue
            if tok.kind == "IDENT" and tok.value in _NET_KEYWORDS:
                kw = self._next().value
                const_val = 0 if kw == "supply0" else (1 if kw == "supply1" else None)
                rng = (
                    self._parse_range()
                    if self._peek() is not None and self._peek().kind == "["  # type: ignore[union-attr]
                    else (None, None)
                )
                while True:
                    id_tok = self._next()
                    if id_tok.kind not in ("IDENT", "ESCAPED"):
                        raise ParseError(
                            "E_V_SYNTAX",
                            f"Expected wire name, got {id_tok.value!r}",
                            path=self.path,
                            line=id_tok.line,
                            col=id_tok.col,
                        )
                    mod.net_decls[id_tok.value] = _VNetDecl(
                        id_tok.value, rng[0], rng[1], const_val=const_val
                    )
                    # Skip optional inline net assignment (wire a = b;)
                    if self._peek() is not None and self._peek().kind == "=":  # type: ignore[union-attr]
                        self._next()
                        rhs = self._read_expr_until({",", ";"})
                        mod.assigns.append((id_tok.value, rhs))
                    sep = self._next()
                    if sep.kind == ";":
                        break
                    if sep.kind != ",":
                        raise ParseError(
                            "E_V_SYNTAX",
                            f"Expected ',' or ';', got {sep.value!r}",
                            path=self.path,
                            line=sep.line,
                            col=sep.col,
                        )
                continue
            if tok.kind == "IDENT" and tok.value == "assign":
                self._next()
                lhs = self._read_expr_until({"="})
                self._expect("=")
                rhs = self._read_expr_until({";"})
                self._expect(";")
                mod.assigns.append((lhs, rhs))
                continue

            # Instance: <master> [#(params)] <inst_name> ( port_conns ) ;
            master_tok = self._next()
            if master_tok.kind not in ("IDENT", "ESCAPED"):
                raise ParseError(
                    "E_V_SYNTAX",
                    f"Expected master module/cell name, got {master_tok.value!r}",
                    path=self.path,
                    line=master_tok.line,
                    col=master_tok.col,
                )
            if self._peek() is not None and self._peek().kind == "#":  # type: ignore[union-attr]
                self._next()
                self._expect("(")
                depth = 1
                while depth > 0:
                    t = self._next()
                    if t.kind == "(":
                        depth += 1
                    elif t.kind == ")":
                        depth -= 1
            inst_tok = self._next()
            if inst_tok.kind not in ("IDENT", "ESCAPED"):
                raise ParseError(
                    "E_V_SYNTAX",
                    f"Expected instance name, got {inst_tok.value!r}",
                    path=self.path,
                    line=inst_tok.line,
                    col=inst_tok.col,
                )
            self._expect("(")
            named: list[tuple[str, str]] = []
            pos_conns: list[str] = []
            is_named = False
            while True:
                p = self._peek()
                if p is None:
                    raise ParseError(
                        "E_V_EOF",
                        f"Unterminated port map on instance {inst_tok.value}",
                        path=self.path,
                    )
                if p.kind == ")":
                    self._next()
                    break
                if p.kind == ",":
                    self._next()
                    continue
                if p.kind == ".":
                    is_named = True
                    self._next()
                    port_tok = self._next()
                    self._expect("(")
                    expr = self._read_expr_until({")"})
                    self._expect(")")
                    named.append((port_tok.value, expr))
                else:
                    expr = self._read_expr_until({",", ")"})
                    pos_conns.append(expr)
            self._expect(";")
            mod.insts.append(_VInst(master_tok.value, inst_tok.value, named, pos_conns, is_named))


# ---------------------------------------------------------------------------
# Expression Expansion & Union-Find Alias Resolution
# ---------------------------------------------------------------------------


def _parse_based_literal(tok: str) -> list[str]:
    """Expand Verilog literals (1'b0, 4'hF, 8'd5, '0, '1) into MSB-first bit strings."""
    clean = tok.replace("_", "").strip()
    if clean.startswith("'"):
        val = clean[1:].lower()
        return ["CONST0" if val == "0" else ("CONST1" if val == "1" else "UNCONN")]
    if "'" not in clean:
        num = int(clean)
        return ["CONST0" if num == 0 else "CONST1"]
    width_s, rest = clean.split("'", 1)
    width = int(width_s) if width_s else 1
    if rest[0] in ("s", "S"):
        rest = rest[1:]
    base = rest[0].lower()
    digits = rest[1:].lower()
    if base == "b":
        val_bits = digits
    elif base == "h":
        bits_list: list[str] = []
        for ch in digits:
            if ch in ("x", "z"):
                bits_list.append(ch * 4)
            else:
                bits_list.append(f"{int(ch, 16):04b}")
        val_bits = "".join(bits_list)
    elif base == "o":
        bits_list = []
        for ch in digits:
            if ch in ("x", "z"):
                bits_list.append(ch * 3)
            else:
                bits_list.append(f"{int(ch, 8):03b}")
        val_bits = "".join(bits_list)
    elif base == "d":
        val_bits = bin(int(digits))[2:]
    else:
        return ["UNCONN"] * width

    if len(val_bits) < width:
        val_bits = ("0" * (width - len(val_bits))) + val_bits
    elif len(val_bits) > width:
        val_bits = val_bits[-width:]
    return ["CONST0" if b == "0" else ("CONST1" if b == "1" else "UNCONN") for b in val_bits]


def _bit_names_for_decl(name: str, msb: int | None, lsb: int | None) -> list[str]:
    if msb is None or lsb is None:
        return [name]
    step = -1 if msb >= lsb else 1
    return [f"{name}[{b}]" for b in range(msb, lsb + step, step)]


def _expand_expr(
    raw: str,
    mod: _VModule,
    *,
    path: str = "",
) -> list[str]:
    """Expand a scalar, bus, slice, literal, or concatenation into MSB-first bit names."""
    expr = raw.strip()
    if not expr:
        return []
    if expr.startswith("{") and expr.endswith("}"):
        inner = expr[1:-1].strip()
        items: list[str] = []
        depth_b = 0
        depth_p = 0
        start = 0
        for idx, ch in enumerate(inner):
            if ch == "{":
                depth_b += 1
            elif ch == "}":
                depth_b -= 1
            elif ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p -= 1
            elif ch == "," and depth_b == 0 and depth_p == 0:
                items.extend(_expand_expr(inner[start:idx], mod, path=path))
                start = idx + 1
        items.extend(_expand_expr(inner[start:], mod, path=path))
        return items

    # Based or decimal literal
    first_ch = expr[0]
    if first_ch.isdigit() or first_ch == "'":
        return _parse_based_literal(expr.replace(" ", ""))

    # Compact whitespace around [ : ] for slice expressions like "bus [ 3 : 0 ]"
    if "[" in expr and "]" in expr:
        bracket_idx = expr.find("[")
        base_name = expr[:bracket_idx].strip()
        close_idx = expr.rfind("]")
        sel = expr[bracket_idx + 1 : close_idx].replace(" ", "")
        if ":" in sel:
            msb_s, lsb_s = sel.split(":", 1)
            msb, lsb = int(msb_s), int(lsb_s)
            step = -1 if msb >= lsb else 1
            return [f"{base_name}[{b}]" for b in range(msb, lsb + step, step)]
        return [f"{base_name}[{int(sel)}]"]

    # Plain identifier or full bus name
    ident = expr.strip()
    if ident in mod.net_decls:
        nd = mod.net_decls[ident]
        return _bit_names_for_decl(ident, nd.msb, nd.lsb)
    if ident in mod.port_decls:
        pd = mod.port_decls[ident]
        return _bit_names_for_decl(ident, pd.msb, pd.lsb)
    return [ident]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        cur = x
        while self.parent[cur] != root:
            nxt = self.parent[cur]
            self.parent[cur] = root
            cur = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        # Always keep CONST0/CONST1 as canonical root when merging with tie-off.
        if ra in ("CONST0", "CONST1"):
            self.parent[rb] = ra
        elif rb in ("CONST0", "CONST1"):
            self.parent[ra] = rb
        elif ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


# ---------------------------------------------------------------------------
# Elaborator -> OpenECO-DB NetlistStore
# ---------------------------------------------------------------------------


def _build_lib_lookup(db: DesignDB) -> tuple[dict[str, int], dict[int, dict[str, tuple[int, int]]]]:
    s = db.strings
    lib = db.lib
    cell_by_name: dict[str, int] = {}
    cell_pins: dict[int, dict[str, tuple[int, int]]] = {}
    for cid in range(lib.num_cells):
        if int(lib.cell_alive[cid]) == 0:
            continue
        cname = s.lookup(int(lib.cell_name_str[cid]))
        cell_by_name[cname] = cid
        pmap: dict[str, tuple[int, int]] = {}
        for lpid in lib.cell_pin_csr.row(cid):
            lpid_i = int(lpid)
            pname = s.lookup(int(lib.pin_name_str[lpid_i]))
            pmap[pname] = (lpid_i, int(lib.pin_dir[lpid_i]))
        cell_pins[cid] = pmap
    return cell_by_name, cell_pins


def _elaborate(
    mod_defs: dict[str, _VModule],
    top_name: str,
    db: DesignDB,
    stats: NetlistStats,
) -> None:
    if top_name not in mod_defs:
        raise ParseError("E_V_TOP", f"Top module '{top_name}' not found in Verilog sources")

    s = db.strings
    nl = db.netlist
    lib_cells, lib_pin_map = _build_lib_lookup(db)

    # Register module definitions once.
    mod_name_to_id: dict[str, int] = {}
    mod_inst_lists: dict[int, list[int]] = {}
    mod_port_lists: dict[int, list[int]] = {}
    for mname in sorted(mod_defs):
        mid = nl.add_module(s.intern(mname))
        mod_name_to_id[mname] = mid
        mod_inst_lists[mid] = []
        mod_port_lists[mid] = []
    stats.modules = len(mod_name_to_id)
    nl.top_mod_id = mod_name_to_id[top_name]

    net_name_to_id: dict[str, int] = {}
    net_loads: list[list[int]] = []
    inst_pins_map: dict[int, list[int]] = {}

    def get_or_create_net(canon_name: str) -> int:
        nid = net_name_to_id.get(canon_name)
        if nid is not None:
            return nid
        nflags = NetFlags.NONE
        if canon_name.endswith("::CONST0") or canon_name == "CONST0":
            nflags |= NetFlags.TIED0
            stats.const_nets += 1
        elif canon_name.endswith("::CONST1") or canon_name == "CONST1":
            nflags |= NetFlags.TIED1
            stats.const_nets += 1
        nid = nl.add_net(s.intern(canon_name), flags=nflags)
        net_name_to_id[canon_name] = nid
        net_loads.append([])
        stats.nets += 1
        return nid

    def elaborate_module(
        mod: _VModule,
        hier_prefix: str,
        parent_inst_id: int,
        port_net_bindings: dict[str, int],
    ) -> None:
        mid = mod_name_to_id[mod.name]
        uf = _UnionFind()

        # Mark supply0/supply1 declarations.
        for nd in mod.net_decls.values():
            if nd.const_val is not None:
                c_tag = "CONST0" if nd.const_val == 0 else "CONST1"
                for bit in _bit_names_for_decl(nd.name, nd.msb, nd.lsb):
                    uf.union(bit, c_tag)

        # Collapse assign aliases via Union-Find.
        for lhs_raw, rhs_raw in mod.assigns:
            stats.assigns += 1
            lhs_bits = _expand_expr(lhs_raw, mod)
            rhs_bits = _expand_expr(rhs_raw, mod)
            if len(lhs_bits) != len(rhs_bits):
                # Verilog zero-extends narrower RHS or truncates; match LSB-aligned
                # for literal mismatches? Keep safe minimum pairing + warn.
                stats.diags.append(
                    Diag(
                        code="W_V_ASSIGN_WIDTH",
                        severity=DiagSeverity.WARNING,
                        message=(
                            f"Module '{mod.name}' assign width mismatch: "
                            f"{lhs_raw} ({len(lhs_bits)}) = {rhs_raw} ({len(rhs_bits)})"
                        ),
                        entity_kind="netlist.nets",
                    )
                )
            for lb, rb in zip(reversed(lhs_bits), reversed(rhs_bits), strict=False):
                if lb != "UNCONN" and rb != "UNCONN":
                    uf.union(lb, rb)

        # Map Union-Find equivalence roots to bound parent port nets so assign
        # aliases like `assign y = w;` always stay attached to the port net.
        root_to_binding: dict[str, int] = {}
        for pname, bound_nid in port_net_bindings.items():
            root_to_binding[uf.find(pname)] = bound_nid

        def resolve_local_net(bit_name: str) -> int:
            if bit_name == "UNCONN":
                return INVALID_ID
            root = uf.find(bit_name)
            bound = root_to_binding.get(root)
            if bound is not None:
                return bound
            if bit_name in port_net_bindings:
                return port_net_bindings[bit_name]
            if root in ("CONST0", "CONST1"):
                scoped = root
            else:
                scoped = f"{hier_prefix}/{root}" if hier_prefix else root
            return get_or_create_net(scoped)

        # Top-level module ports become PORT pins.
        if parent_inst_id == INVALID_ID:
            for pname in mod.ports:
                pd = mod.port_decls.get(pname)
                pdir = pd.direction if pd is not None else PinDir.UNKNOWN
                bits = _bit_names_for_decl(pname, pd.msb, pd.lsb) if pd is not None else [pname]
                for bit in bits:
                    nid = resolve_local_net(bit)
                    pid = nl.add_pin(
                        s.intern(bit),
                        inst_id=INVALID_ID,
                        net_id=nid,
                        direction=pdir,
                        flags=PinFlags.PORT,
                    )
                    stats.pins += 1
                    mod_port_lists[mid].append(pid)
                    if nid != INVALID_ID:
                        if pdir == PinDir.INPUT:
                            nl.net_drv_pin_id[nid] = pid
                        else:
                            net_loads[nid].append(pid)

        # Elaborate instantiations.
        for inst in mod.insts:
            full_iname = f"{hier_prefix}/{inst.inst_name}" if hier_prefix else inst.inst_name
            if inst.master in mod_defs:
                # Hierarchical module instance (for MIM tracking).
                sub_mod = mod_defs[inst.master]
                sub_mid = mod_name_to_id[inst.master]
                iid = nl.add_inst(
                    s.intern(full_iname),
                    mod_id=mid,
                    master_mod_id=sub_mid,
                    hier_parent_id=parent_inst_id,
                )
                mod_inst_lists[mid].append(iid)
                inst_pins_map[iid] = []
                stats.hier_insts += 1

                sub_bindings: dict[str, int] = {}
                if inst.is_named:
                    pairs = inst.named_conns
                else:
                    pairs = list(zip(sub_mod.ports, inst.pos_conns, strict=False))
                for p_name, expr in pairs:
                    pd = sub_mod.port_decls.get(p_name)
                    p_bits = (
                        _bit_names_for_decl(p_name, pd.msb, pd.lsb)
                        if pd is not None
                        else [p_name]
                    )
                    e_bits = _expand_expr(expr, mod)
                    for pb, eb in zip(reversed(p_bits), reversed(e_bits), strict=False):
                        nid = resolve_local_net(eb)
                        if nid != INVALID_ID:
                            sub_bindings[pb] = nid
                elaborate_module(sub_mod, full_iname, iid, sub_bindings)
            else:
                # Leaf cell or black-box macro.
                cid = lib_cells.get(inst.master, INVALID_ID)
                cflags = InstFlags.NONE if cid != INVALID_ID else InstFlags.MACRO
                iid = nl.add_inst(
                    s.intern(full_iname),
                    lib_cell_id=cid,
                    mod_id=mid,
                    flags=cflags,
                    hier_parent_id=parent_inst_id,
                )
                mod_inst_lists[mid].append(iid)
                if cid == INVALID_ID:
                    stats.blackbox_insts += 1
                    stats.diags.append(
                        Diag(
                            code="W_BLACKBOX_MACRO",
                            severity=DiagSeverity.WARNING,
                            message=(
                                f"Leaf instance '{full_iname}' master '{inst.master}' not found "
                                "in LibStore; created as black-box macro"
                            ),
                            entity_kind="netlist.insts",
                            entity_id=iid,
                        )
                    )
                else:
                    nl.inst_flags[iid] = int(nl.inst_flags[iid]) | int(db.lib.cell_flags[cid])
                    stats.leaf_insts += 1

                pmap = lib_pin_map.get(cid, {}) if cid != INVALID_ID else {}
                pin_ids_here: list[int] = []

                if inst.is_named:
                    conn_pairs = inst.named_conns
                else:
                    ordered_lpins = (
                        [
                            s.lookup(int(db.lib.pin_name_str[int(lp)]))
                            for lp in db.lib.cell_pin_csr.row(cid)
                        ]
                        if cid != INVALID_ID
                        else [f"P{k}" for k in range(len(inst.pos_conns))]
                    )
                    conn_pairs = list(zip(ordered_lpins, inst.pos_conns, strict=False))

                for p_name, expr in conn_pairs:
                    lpid, pdir_i = pmap.get(p_name, (INVALID_ID, int(PinDir.UNKNOWN)))
                    pdir = PinDir(pdir_i)
                    bits = _expand_expr(expr, mod)
                    if not bits:
                        # Unconnected pin (.Q())
                        pid = nl.add_pin(
                            s.intern(f"{full_iname}/{p_name}"),
                            inst_id=iid,
                            lib_pin_id=lpid,
                            net_id=INVALID_ID,
                            direction=pdir,
                            flags=PinFlags.BLACKBOX if cid == INVALID_ID else PinFlags.NONE,
                        )
                        pin_ids_here.append(pid)
                        stats.pins += 1
                        continue
                    for idx_b, eb in enumerate(bits):
                        nid = resolve_local_net(eb)
                        pin_label = (
                            f"{full_iname}/{p_name}"
                            if len(bits) == 1
                            else f"{full_iname}/{p_name}[{idx_b}]"
                        )
                        pflags = PinFlags.BLACKBOX if cid == INVALID_ID else PinFlags.NONE
                        if eb == "CONST0":
                            pflags |= PinFlags.CONST0
                        elif eb == "CONST1":
                            pflags |= PinFlags.CONST1
                        pid = nl.add_pin(
                            s.intern(pin_label),
                            inst_id=iid,
                            lib_pin_id=lpid,
                            net_id=nid,
                            direction=pdir,
                            flags=pflags,
                        )
                        pin_ids_here.append(pid)
                        stats.pins += 1
                        if nid != INVALID_ID:
                            if pdir in (PinDir.OUTPUT, PinDir.INOUT):
                                nl.net_drv_pin_id[nid] = pid
                            else:
                                net_loads[nid].append(pid)

                inst_pins_map[iid] = pin_ids_here

    elaborate_module(mod_defs[top_name], "", INVALID_ID, {})

    # Flush CSR lists once after elaboration.
    nl.mod_inst_csr = CSRList.from_rows(
        [mod_inst_lists[m] for m in range(nl.num_mods)], dtype=np.uint32
    )
    nl.mod_port_pin_csr = CSRList.from_rows(
        [mod_port_lists[m] for m in range(nl.num_mods)], dtype=np.uint32
    )
    nl.inst_pin_csr = CSRList.from_rows(
        [inst_pins_map.get(i, []) for i in range(nl.num_insts)], dtype=np.uint32
    )
    nl.net_loads_csr = CSRList.from_rows(net_loads, dtype=np.uint32)


def _read_verilog_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="strict")


def parse_verilog(
    paths: str | Path | Sequence[str | Path],
    top: str,
    db: DesignDB,
) -> NetlistStats:
    """Parse one or more IEEE 1364 gate-level Verilog files and elaborate `top`."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    stats = NetlistStats()
    mod_defs: dict[str, _VModule] = {}

    for path in path_list:
        if not path.is_file():
            raise ParseError("E_V_IO", f"Verilog file not found: {path}", path=str(path))
        text = _read_verilog_text(path)
        tokens, esc_cnt = _tokenize_verilog(text, str(path))
        stats.escaped_ids += esc_cnt
        for mod in _VParser(tokens, str(path)).parse_modules():
            mod_defs[mod.name] = mod

    _elaborate(mod_defs, top, db, stats)
    return stats


__all__ = ["NetlistStats", "parse_verilog"]
