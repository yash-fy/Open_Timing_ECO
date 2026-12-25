"""AST import linter enforcing Page 4 strict acyclic layer DAG and clean-room rules.

Enforces:
1. Exact Page 4 module skeleton (34 named modules + 9 __init__.py markers).
2. Layer-by-layer allowed/forbidden imports (resolving absolute and relative imports).
3. File-level acyclicity across openeco/**/*.py (no import cycles).
4. Clean-room boundary: openeco/ must never import tests/ or external EDA tools.
5. Allowed third-party dependencies in openeco/: stdlib + numpy only.
6. Zero bare `except:` and zero `except ...: pass` in openeco/.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENECO_ROOT = REPO_ROOT / "openeco"

EXPECTED_INIT_FILES: frozenset[str] = frozenset(
    {
        "openeco/__init__.py",
        "openeco/db/__init__.py",
        "openeco/parsers/__init__.py",
        "openeco/engine/__init__.py",
        "openeco/dmsa/__init__.py",
        "openeco/eco/__init__.py",
        "openeco/rollout/__init__.py",
        "openeco/rollout/emitters/__init__.py",
        "openeco/cli/__init__.py",
    }
)

EXPECTED_NAMED_MODULES: frozenset[str] = frozenset(
    {
        # L0: db (5)
        "openeco/db/schema.py",
        "openeco/db/journal.py",
        "openeco/db/binding.py",
        "openeco/db/mim_tracker.py",
        "openeco/db/checkpoint.py",
        # L1: parsers (5)
        "openeco/parsers/liberty.py",
        "openeco/parsers/verilog.py",
        "openeco/parsers/sdc.py",
        "openeco/parsers/spef.py",
        "openeco/parsers/lef_def.py",
        # L2: engine (6)
        "openeco/engine/delay_calc.py",
        "openeco/engine/timing_graph.py",
        "openeco/engine/incremental.py",
        "openeco/engine/pba.py",
        "openeco/engine/drv.py",
        "openeco/engine/si.py",
        # L3: dmsa (3)
        "openeco/dmsa/manager.py",
        "openeco/dmsa/worker.py",
        "openeco/dmsa/session.py",
        # L4: eco (8)
        "openeco/eco/options.py",
        "openeco/eco/transforms.py",
        "openeco/eco/rc_split.py",
        "openeco/eco/physical_legalizer.py",
        "openeco/eco/drc_fixer.py",
        "openeco/eco/timing_fixer.py",
        "openeco/eco/power_fixer.py",
        "openeco/eco/diagnostics.py",
        # L5: rollout (6)
        "openeco/rollout/change_list.py",
        "openeco/rollout/incremental_loop.py",
        "openeco/rollout/emitters/opensta_tcl.py",
        "openeco/rollout/emitters/generic_pt_tcl.py",
        "openeco/rollout/emitters/openroad_tcl.py",
        "openeco/rollout/emitters/verilog_patch.py",
        # L5: cli (1)
        "openeco/cli/main.py",
    }
)

ALLOWED_THIRD_PARTY: frozenset[str] = frozenset({"numpy"})

FORBIDDEN_EXTERNAL_TOPLEVELS: frozenset[str] = frozenset(
    {
        "tests",
        "opensta",
        "sta",
        "opendb",
        "odb",
        "openroad",
        "openroad_app",
        "ord",
        "openlane",
        "primetime",
        "pt_shell",
        "innovus",
        "calibre",
        "klayout",
        "yosys",
        "pyslang",
        "pyverilog",
    }
)


def _path_to_module(rel_path: str) -> str:
    """Convert repo-relative .py path to dotted Python module name."""
    parts = Path(rel_path).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _module_layer(module_name: str) -> str:
    """Return top-level openeco layer name ('root', 'db', 'parsers', ...)."""
    if module_name == "openeco":
        return "root"
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "openeco":
        return "external"
    return parts[1]


def _resolve_import_targets(
    tree: ast.AST,
    module_name: str,
    is_package_init: bool,
) -> list[tuple[str, int]]:
    """Return (resolved_module_or_symbol, lineno) for every import in AST."""
    targets: list[tuple[str, int]] = []
    package_parts = module_name.split(".") if is_package_init else module_name.split(".")[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                ascend = node.level - 1
                if ascend > len(package_parts):
                    targets.append((f"<relative-escape:{node.level}>", node.lineno))
                    continue
                base_parts = package_parts[: len(package_parts) - ascend]
                if node.module:
                    base_parts.extend(node.module.split("."))
                base = ".".join(base_parts)
            else:
                base = node.module or ""

            if not base:
                for alias in node.names:
                    targets.append((alias.name, node.lineno))
                continue

            if node.names and not any(alias.name == "*" for alias in node.names):
                for alias in node.names:
                    candidate = f"{base}.{alias.name}"
                    targets.append((candidate, node.lineno))
            else:
                targets.append((base, node.lineno))
    return targets


def _is_target_allowed_for_layer(
    src_layer: str,
    target: str,
    known_modules: set[str],
) -> tuple[bool, str]:
    """Validate one resolved import target against Page 4 rules."""
    if target.startswith("<relative-escape:"):
        return False, f"relative import escapes package root ({target})"

    top = target.split(".")[0]
    if top in FORBIDDEN_EXTERNAL_TOPLEVELS:
        return False, f"forbidden external/test import '{target}'"

    if top != "openeco":
        if top in sys.stdlib_module_names or top == "__future__":
            return True, ""
        if top in ALLOWED_THIRD_PARTY:
            return True, ""
        return False, f"non-stdlib dependency '{top}' is not in ALLOWED_THIRD_PARTY"

    # Normalize symbol import (e.g. openeco.db.schema.DesignDB -> openeco.db.schema)
    normalized = target
    while normalized not in known_modules and "." in normalized:
        normalized = normalized.rsplit(".", 1)[0]

    dst_layer = _module_layer(normalized)

    if src_layer == "root":
        return True, ""
    if src_layer == "db":
        if dst_layer == "db":
            return True, ""
        return False, f"db/ may only import stdlib, numpy, or db/ (got '{normalized}')"
    if src_layer == "parsers":
        if dst_layer == "parsers" or normalized == "openeco.db.schema":
            return True, ""
        return False, f"parsers/ may only import db/schema.py or parsers/ (got '{normalized}')"
    if src_layer == "engine":
        if dst_layer in {"db", "engine"}:
            return True, ""
        return False, f"engine/ may only import db/ or engine/ (got '{normalized}')"
    if src_layer == "dmsa":
        if dst_layer in {"db", "engine", "dmsa"} or normalized == "openeco.eco.transforms":
            return True, ""
        return (
            False,
            f"dmsa/ may only import db/, engine/, dmsa/, or eco/transforms.py (got '{normalized}')",
        )
    if src_layer == "eco":
        if dst_layer in {"db", "engine", "dmsa", "eco"} or (
            normalized == "openeco.rollout.change_list"
        ):
            return True, ""
        return (
            False,
            f"eco/ may only import db/, engine/, dmsa/, eco/, or rollout/change_list.py "
            f"(got '{normalized}')",
        )
    if src_layer == "rollout":
        if dst_layer in {"db", "eco", "dmsa", "rollout"} or normalized == "openeco.parsers.spef":
            return True, ""
        return (
            False,
            f"rollout/ may only import db/, parsers/spef.py, eco/, dmsa/, or rollout/ "
            f"(got '{normalized}')",
        )
    if src_layer == "cli":
        if dst_layer in {"root", "db", "parsers", "engine", "dmsa", "eco", "rollout", "cli"}:
            return True, ""
        return False, f"cli/ disallowed import '{normalized}'"

    return False, f"unknown layer '{src_layer}' importing '{normalized}'"


def _find_bare_except_pass(tree: ast.AST) -> list[tuple[int, str]]:
    """Detect bare `except:` and `except ...: pass` handlers."""
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                violations.append((node.lineno, "bare except: handler is forbidden"))
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                violations.append((node.lineno, "silent except ...: pass handler is forbidden"))
    return violations


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return any directed import cycles found via DFS."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 0:
                dfs(nxt)
            elif nxt_state == 1:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
        stack.pop()
        state[node] = 2

    for mod in sorted(graph):
        if state.get(mod, 0) == 0:
            dfs(mod)
    return cycles


def lint_sources(sources: dict[str, str]) -> list[str]:
    """Lint mapping {repo_rel_path: source_text} and return human-readable violations."""
    known_modules = {_path_to_module(rel) for rel in sources}
    violations: list[str] = []
    dep_graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

    for rel_path, text in sorted(sources.items()):
        mod_name = _path_to_module(rel_path)
        is_init = Path(rel_path).name == "__init__.py"
        src_layer = _module_layer(mod_name)
        tree = ast.parse(text, filename=rel_path)

        for lineno, msg in _find_bare_except_pass(tree):
            violations.append(f"{rel_path}:{lineno}: {msg}")

        for target, lineno in _resolve_import_targets(tree, mod_name, is_init):
            ok, reason = _is_target_allowed_for_layer(src_layer, target, known_modules)
            if not ok:
                violations.append(f"{rel_path}:{lineno}: {reason}")
                continue
            if target.startswith("openeco"):
                resolved = target
                while resolved not in known_modules and "." in resolved:
                    resolved = resolved.rsplit(".", 1)[0]
                if resolved in known_modules and resolved != mod_name:
                    dep_graph[mod_name].add(resolved)

    for cycle in _find_cycles(dep_graph):
        violations.append("import cycle detected: " + " -> ".join(cycle))
    return violations


def _collect_openeco_sources() -> dict[str, str]:
    """Read all Python files under openeco/."""
    sources: dict[str, str] = {}
    for py_file in sorted(OPENECO_ROOT.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        sources[rel] = py_file.read_text(encoding="utf-8")
    return sources


def test_exact_page4_module_inventory() -> None:
    """Verify openeco/ matches the exact 34 named modules and 9 __init__.py markers."""
    actual = {p.relative_to(REPO_ROOT).as_posix() for p in OPENECO_ROOT.rglob("*.py")}
    expected = EXPECTED_INIT_FILES | EXPECTED_NAMED_MODULES
    assert len(EXPECTED_NAMED_MODULES) == 34
    assert actual == expected, (
        f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
    )


def test_openeco_layer_dag_and_clean_room() -> None:
    """Enforce acyclic DAG, clean-room rules, and no bare except:pass across openeco/."""
    violations = lint_sources(_collect_openeco_sources())
    assert not violations, "Layer DAG / clean-room violations:\n" + "\n".join(violations)


def test_linter_catches_forbidden_imports_and_cycles() -> None:
    """Self-test ensuring the AST linter catches every class of rule violation."""
    base = {
        "openeco/__init__.py": "",
        "openeco/db/__init__.py": "",
        "openeco/db/schema.py": "",
        "openeco/db/binding.py": "",
        "openeco/parsers/__init__.py": "",
        "openeco/parsers/liberty.py": "",
        "openeco/parsers/spef.py": "",
        "openeco/engine/__init__.py": "",
        "openeco/engine/delay_calc.py": "",
        "openeco/dmsa/__init__.py": "",
        "openeco/dmsa/manager.py": "",
        "openeco/eco/__init__.py": "",
        "openeco/eco/transforms.py": "",
        "openeco/eco/drc_fixer.py": "",
        "openeco/rollout/__init__.py": "",
        "openeco/rollout/change_list.py": "",
        "openeco/rollout/emitters/__init__.py": "",
        "openeco/rollout/emitters/opensta_tcl.py": "",
        "openeco/cli/__init__.py": "",
        "openeco/cli/main.py": "",
    }

    bad_cases = [
        ("openeco/db/schema.py", "from openeco.parsers import liberty\n", "db/ may only import"),
        ("openeco/db/schema.py", "from ..parsers import spef\n", "db/ may only import"),
        ("openeco/db/schema.py", "import opensta\n", "forbidden external/test import"),
        ("openeco/db/schema.py", "import odb\n", "forbidden external/test import"),
        ("openeco/db/schema.py", "import openroad\n", "forbidden external/test import"),
        ("openeco/cli/main.py", "import tests.verify_opensta\n", "forbidden external/test import"),
        (
            "openeco/parsers/liberty.py",
            "from openeco.db import binding\n",
            "parsers/ may only import db/schema.py",
        ),
        (
            "openeco/engine/delay_calc.py",
            "from openeco.parsers.spef import x\n",
            "engine/ may only import",
        ),
        (
            "openeco/dmsa/manager.py",
            "from openeco.rollout.emitters import opensta_tcl\n",
            "dmsa/ may only import",
        ),
        (
            "openeco/eco/transforms.py",
            "from openeco.cli import main\n",
            "eco/ may only import",
        ),
        (
            "openeco/rollout/change_list.py",
            "from openeco.parsers import liberty\n",
            "rollout/ may only import",
        ),
        ("openeco/db/schema.py", "import pandas\n", "not in ALLOWED_THIRD_PARTY"),
        ("openeco/db/schema.py", "try:\n    pass\nexcept:\n    return\n", "bare except:"),
        (
            "openeco/db/schema.py",
            "try:\n    x = 1\nexcept ValueError:\n    pass\n",
            "silent except ...: pass",
        ),
    ]

    for rel, code, expected_substr in bad_cases:
        trial = dict(base)
        trial[rel] = code
        errs = lint_sources(trial)
        assert any(expected_substr in e for e in errs), (
            f"Expected '{expected_substr}' for {rel}:\n{code}\nGot: {errs}"
        )

    # File-level cycle detection (dmsa/manager <-> eco/transforms)
    cyclic = dict(base)
    cyclic["openeco/dmsa/manager.py"] = "from openeco.eco import transforms\n"
    cyclic["openeco/eco/transforms.py"] = "from openeco.dmsa import manager\n"
    cycle_errs = lint_sources(cyclic)
    assert any("import cycle detected:" in e for e in cycle_errs), cycle_errs


def test_linter_accepts_legal_cross_layer_edges() -> None:
    """Verify valid Page 4 cross-layer edges pass without false positives."""
    legal = {
        "openeco/__init__.py": "",
        "openeco/db/__init__.py": "",
        "openeco/db/schema.py": "import numpy as np\n",
        "openeco/parsers/__init__.py": "",
        "openeco/parsers/spef.py": "from openeco.db.schema import DesignDB\n",
        "openeco/engine/__init__.py": "",
        "openeco/engine/delay_calc.py": "from openeco.db import schema\n",
        "openeco/dmsa/__init__.py": "",
        "openeco/dmsa/manager.py": (
            "from openeco.db import schema\n"
            "from openeco.engine import delay_calc\n"
            "from openeco.eco import transforms\n"
        ),
        "openeco/eco/__init__.py": "",
        "openeco/eco/transforms.py": (
            "from openeco.db.schema import DesignDB\n"
            "from openeco.engine import delay_calc\n"
            "from openeco.rollout.change_list import ChangeList\n"
        ),
        "openeco/eco/drc_fixer.py": "from openeco.dmsa import manager\n",
        "openeco/rollout/__init__.py": "",
        "openeco/rollout/change_list.py": "from openeco.db.schema import DesignDB\n",
        "openeco/rollout/incremental_loop.py": (
            "from openeco.parsers.spef import apply_spef_overlay\n"
            "from openeco.dmsa import manager\n"
            "from openeco.eco import drc_fixer\n"
        ),
        "openeco/cli/__init__.py": "",
        "openeco/cli/main.py": (
            "from openeco.db import schema\n"
            "from openeco.parsers import spef\n"
            "from openeco.engine import delay_calc\n"
            "from openeco.dmsa import manager\n"
            "from openeco.eco import drc_fixer\n"
            "from openeco.rollout import incremental_loop\n"
        ),
    }
    assert lint_sources(legal) == []
