"""Offline black-box OpenSTA verification oracle (stub for Phase 0).

Blueprint: OECO-ARCH-001 Part V (Page 15) — tests/verify_opensta.py

Isolation contract:
- NEVER imported by anything inside openeco/ (enforced by test_layer_dag.py).
- Invokes `openeco` CLI and external `sta` binary solely as separate subprocesses.
- Zero bindings or runtime coupling to OpenSTA, OpenDB, or OpenROAD.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True)
class CorrelationTolerance:
    """Correlation pass/fail tolerances vs independent OpenSTA (Blueprint Page 15)."""

    tier: str
    count_diff_max: int
    stage_delay_pct_max: float
    stage_delay_ps_max: float | None
    total_cap_pct_max: float | None
    slack_pct_max: float
    slack_ps_max: float | None
    drv_f1_min: float
    internal_replay_ps_max: float = 0.0


TOLERANCE_MATRIX: Final[dict[str, CorrelationTolerance]] = {
    "analytical": CorrelationTolerance(
        tier="analytical",
        count_diff_max=0,
        stage_delay_pct_max=0.05,
        stage_delay_ps_max=None,
        total_cap_pct_max=0.01,
        slack_pct_max=0.05,
        slack_ps_max=None,
        drv_f1_min=1.0,
    ),
    "zero_wire": CorrelationTolerance(
        tier="zero_wire",
        count_diff_max=0,
        stage_delay_pct_max=0.5,
        stage_delay_ps_max=1.0,
        total_cap_pct_max=0.1,
        slack_pct_max=1.0,
        slack_ps_max=2.0,
        drv_f1_min=1.0,
    ),
    "spef": CorrelationTolerance(
        tier="spef",
        count_diff_max=0,
        stage_delay_pct_max=1.0,
        stage_delay_ps_max=5.0,
        total_cap_pct_max=0.5,
        slack_pct_max=1.0,
        slack_ps_max=5.0,
        drv_f1_min=0.99,
    ),
    "post_eco": CorrelationTolerance(
        tier="post_eco",
        count_diff_max=0,
        stage_delay_pct_max=1.0,
        stage_delay_ps_max=5.0,
        total_cap_pct_max=None,
        slack_pct_max=1.0,
        slack_ps_max=5.0,
        drv_f1_min=1.0,
    ),
}


def find_opensta_binary(explicit_path: str | None = None) -> str | None:
    """Locate the external `sta` executable without importing or linking it."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return str(candidate) if candidate.is_file() else None
    return shutil.which("sta")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for offline pre-ECO and post-ECO verification."""
    parser = argparse.ArgumentParser(
        prog="verify_opensta",
        description="Offline black-box OpenSTA parity oracle for OpenECO (Phase 0 stub).",
    )
    parser.add_argument(
        "--sta-bin",
        default=None,
        help="Path to external OpenSTA binary (defaults to searching PATH for 'sta').",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON verification summary.",
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    matrix = sub.add_parser("matrix", help="Print the frozen Page 15 tolerance matrix as JSON.")
    matrix.set_defaults(mode="matrix")

    for mode_name, desc in (
        ("baseline", "Compare pre-ECO OpenECO report vs fresh OpenSTA subprocess (Phase 1-2)."),
        ("rollout", "Replay emitted eco_opensta.tcl / patched.v in fresh OpenSTA (Phase 3-5)."),
    ):
        p = sub.add_parser(mode_name, help=desc)
        p.add_argument("--lib", action="append", default=[], help="Liberty (.lib) input file.")
        p.add_argument("--verilog", action="append", default=[], help="Gate-level Verilog file.")
        p.add_argument("--sdc", action="append", default=[], help="SDC constraint file.")
        p.add_argument("--spef", default=None, help="Optional SPEF parasitic file.")
        p.add_argument("--top", default=None, help="Top module name.")
        p.add_argument(
            "--tier",
            choices=tuple(TOLERANCE_MATRIX),
            default="spef" if mode_name == "baseline" else "post_eco",
            help="Correlation tolerance tier from Blueprint Page 15.",
        )
        if mode_name == "rollout":
            p.add_argument("--eco-tcl", default=None, help="Emitted OpenSTA ECO Tcl patch.")
            p.add_argument("--patched-verilog", default=None, help="Emitted patched Verilog.")
    return parser


def _write_json(path: Path | None, payload: dict[str, object]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main(argv: Sequence[str] | None = None) -> int:
    """Run offline oracle CLI stub."""
    args = build_parser().parse_args(argv)
    if args.mode == "matrix":
        payload = {tier: asdict(tol) for tier, tol in TOLERANCE_MATRIX.items()}
        _write_json(args.json_out, payload)
        return 0

    sta_bin = find_opensta_binary(args.sta_bin)
    if sta_bin is None:
        _write_json(
            args.json_out,
            {
                "status": "error",
                "code": "E_ORACLE_STA_NOT_FOUND",
                "mode": args.mode,
                "message": "External 'sta' binary not found. Install OpenSTA or pass --sta-bin.",
            },
        )
        return 1

    raise NotImplementedError(
        f"Offline OpenSTA oracle mode '{args.mode}' (tier='{args.tier}', sta='{sta_bin}') "
        "is stubbed in Phase 0; baseline capture activates in Phase 1-2."
    )


if __name__ == "__main__":
    sys.exit(main())
