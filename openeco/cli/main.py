"""Unified OpenECO CLI entrypoint (ingest | check | report | eco | emit | loop).

Layer: L5 (cli)
Phase: P3 (expanded P4-P5; minimal CLI stub in P0)
Blueprint: OECO-ARCH-001 Part IV-G — openeco/cli/main.py

Exit codes:
- 0: closed / success
- 1: error
- 2: open violations remain
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from openeco import __architecture_id__, __architecture_version__, __version__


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
    subparsers = parser.add_subparsers(dest="command")
    for cmd, help_text in (
        ("ingest", "Parse and bind inputs into .oedb / .oecos (Phase 1+)"),
        ("check", "Run check_timing and check_eco diagnostics (Phase 2+)"),
        ("report", "Report WNS/TNS/top-N/DRV/PBA summaries (Phase 2+)"),
        ("eco", "Run ordered DRC -> Setup -> Hold -> Power ECO (Phase 4+)"),
        ("emit", "Emit OpenSTA/PT/OpenROAD/Verilog patches from ChangeList (Phase 3+)"),
        ("loop", "Run incremental STA -> ECO -> P&R -> eco.spef loop (Phase 5+)"),
    ):
        subparsers.add_parser(cmd, help=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `openeco` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    raise NotImplementedError(
        f"Command 'openeco {args.command}' is not yet implemented in Phase 0 (v{__version__})."
    )


__all__ = ["build_parser", "main"]
