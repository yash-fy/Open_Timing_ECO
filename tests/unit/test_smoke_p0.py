"""Phase 0 smoke tests for golden specs, deferred SI stub, CLI, and oracle stub."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openeco.cli.main import main as cli_main
from openeco.db.schema import DesignDB
from openeco.engine.si import compute_si_deltas

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
ORACLE_SCRIPT = REPO_ROOT / "tests" / "verify_opensta.py"

EXPECTED_GOLDEN_IDS = (
    "g01_inv_chain",
    "g02_fanout_sideload",
    "g03_reconvergent_pba",
    "g04_rc_pi_ceff",
    "g05_exceptions_mim",
)


def test_golden_placeholder_specs_valid() -> None:
    for gid in EXPECTED_GOLDEN_IDS:
        spec_path = GOLDEN_DIR / gid / "spec.json"
        assert spec_path.is_file(), f"Missing golden spec: {spec_path}"
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        assert data["schema"] == "openeco.golden_spec/1.0"
        assert data["id"] == gid
        assert data["status"] == "placeholder"
        assert data["expected_files"]
        assert data["target_physics"]


def test_si_stub_returns_zero_deltas() -> None:
    db = DesignDB()
    db.timing.arc_u.extend([0, 0])
    report = compute_si_deltas(db)
    assert report.enabled is False
    assert report.num_aggressor_edges == 0
    np.testing.assert_array_equal(report.arc_delta_ps, np.zeros(2, dtype=np.float64))


def test_cli_stub_help_and_unimplemented_command() -> None:
    assert cli_main([]) == 0
    with pytest.raises(NotImplementedError):
        cli_main(["ingest"])


def test_verify_opensta_oracle_matrix_and_missing_sta() -> None:
    res = subprocess.run(
        [sys.executable, str(ORACLE_SCRIPT), "matrix"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    matrix = json.loads(res.stdout)
    assert set(matrix) == {"analytical", "zero_wire", "spef", "post_eco"}
    assert matrix["zero_wire"]["drv_f1_min"] == 1.0

    missing = subprocess.run(
        [sys.executable, str(ORACLE_SCRIPT), "--sta-bin", "/nonexistent/sta", "baseline"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    payload = json.loads(missing.stdout)
    assert payload["code"] == "E_ORACLE_STA_NOT_FOUND"
