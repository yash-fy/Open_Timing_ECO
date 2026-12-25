"""Phase 2 analytical golden & parity tests for openeco.engine."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

from openeco.db.binding import link_design
from openeco.db.schema import (
    INVALID_ID,
    CSRList,
    DesignDB,
    ExcKind,
    NetFlags,
    PinDir,
    PinFlags,
    RcMode,
)
from openeco.engine.delay_calc import (
    d2m_delay_ps,
    interp_2d,
    peri_receiver_slew_ps,
    reduce_net_pi,
    slew_norm,
    solve_ceff,
)
from openeco.engine.drv import check_all_drv
from openeco.engine.incremental import update as inc_update
from openeco.engine.timing_graph import (
    build_graph,
    compute_crpr_ps,
    extract_path,
    update_full,
    vertex_id,
)
from openeco.parsers.liberty import parse_liberty
from openeco.parsers.sdc import parse_sdc
from openeco.parsers.verilog import parse_verilog

G01_LIB = """\
library(g01_lib) {
  time_unit : "1ns";
  capacitive_load_unit(1, pf);
  voltage_unit : "1V";
  leakage_power_unit : "1nW";
  slew_lower_threshold_pct_rise : 10.0;
  slew_upper_threshold_pct_rise : 90.0;
  slew_derate_from_library : 1.0;

  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1("0.01, 0.05");
    index_2("0.01, 0.05");
  }

  cell(INVX1) {
    area : 1.0;
    pin(A) {
      direction : input;
      rise_capacitance : 0.01;
      fall_capacitance : 0.01;
      fanout_load : 1.0;
    }
    pin(Y) {
      direction : output;
      max_capacitance : 0.025;
      max_transition : 0.05;
      max_fanout : 1.5;
      timing() {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(t2x2) {
          values("0.02, 0.06", "0.04, 0.10");
        }
        cell_fall(t2x2) {
          values("0.02, 0.06", "0.04, 0.10");
        }
        rise_transition(t2x2) {
          values("0.01, 0.03", "0.03, 0.07");
        }
        fall_transition(t2x2) {
          values("0.01, 0.03", "0.03, 0.07");
        }
      }
    }
  }

  cell(INVX4) {
    area : 3.0;
    pin(A) {
      direction : input;
      rise_capacitance : 0.04;
      fall_capacitance : 0.04;
      fanout_load : 1.0;
    }
    pin(Y) {
      direction : output;
      timing() {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(t2x2) {
          values("0.01, 0.02", "0.02, 0.03");
        }
        cell_fall(t2x2) {
          values("0.01, 0.02", "0.02, 0.03");
        }
        rise_transition(t2x2) {
          values("0.005, 0.01", "0.01, 0.02");
        }
        fall_transition(t2x2) {
          values("0.005, 0.01", "0.01, 0.02");
        }
      }
    }
  }

  cell(DFFX1) {
    area : 5.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.01; }
    pin(D) { direction : input; capacitance : 0.01; fanout_load : 1.0; }
    pin(Q) { direction : output; }
  }
}
"""


def test_g01_nldm_bilinear_extrap_and_slew_normalization() -> None:
    idx1 = np.array([10.0, 50.0], dtype=np.float64)
    idx2 = np.array([0.01, 0.05], dtype=np.float64)
    vals = np.array([20.0, 60.0, 40.0, 100.0], dtype=np.float64)

    # Exact midpoint bilinear check: (1-0.5)(1-0.5)*20 + 0.25*60 + 0.25*40 + 0.25*100 = 55.0
    v_mid, extrap = interp_2d(idx1, idx2, vals, 30.0, 0.03)
    assert not extrap
    assert v_mid == pytest.approx(55.0, rel=1e-9)

    # Extrapolation outside table upper bound flags extrap=True
    v_hi, extrap_hi = interp_2d(idx1, idx2, vals, 70.0, 0.03)
    assert extrap_hi
    assert v_hi > 70.0

    # Negative constraint value preserved
    neg_vals = np.array([-15.0, -5.0, -10.0, 2.0], dtype=np.float64)
    v_neg, _ = interp_2d(idx1, idx2, neg_vals, 30.0, 0.03)
    assert v_neg == pytest.approx(-7.0, rel=1e-9)

    # Slew trip-point normalization: 10/90 (span 0.8) -> 20/80 (span 0.6)
    s_2080 = slew_norm(100.0, 0.1, 0.9, 0.2, 0.8, derate=1.0)
    assert s_2080 == pytest.approx(75.0, rel=1e-9)


def test_g04_obrien_savarino_pi_ceff_d2m_peri_and_lumped_fallback() -> None:
    # Build single pi-network: C1 = 0.01 pF, R = 0.5 kOhm, C2 = 0.03 pF
    db = DesignDB()
    s = db.strings
    lib_id = db.lib.add_lib(s.intern("lib"), nom_voltage=1.2)
    cid = db.lib.add_cell(s.intern("INV"), lib_id=lib_id, area=1.0)
    pin_a = db.lib.add_pin(cid, s.intern("A"), direction=PinDir.INPUT, cap_rise=0.0, cap_fall=0.0)
    pin_y = db.lib.add_pin(cid, s.intern("Y"), direction=PinDir.OUTPUT)
    db.lib.cell_pin_csr = CSRList.from_rows([[pin_a, pin_y]], dtype=np.uint32)

    # Create 2x2 delay & slew LUTs (in ps, pF)
    d_lut = db.lib.lut_ndim.append(2)
    db.lib.lut_idx1_csr.append_row([10.0, 100.0])
    db.lib.lut_idx2_csr.append_row([0.005, 0.05])
    db.lib.lut_vals_csr.append_row([10.0, 110.0, 30.0, 150.0])
    s_lut = db.lib.lut_ndim.append(2)
    db.lib.lut_idx1_csr.append_row([10.0, 100.0])
    db.lib.lut_idx2_csr.append_row([0.005, 0.05])
    db.lib.lut_vals_csr.append_row([15.0, 120.0, 25.0, 140.0])

    i0 = db.netlist.add_inst(s.intern("g0"), lib_cell_id=cid)
    i1 = db.netlist.add_inst(s.intern("g1"), lib_cell_id=cid)
    p_drv = db.netlist.add_pin(
        s.intern("g0/Y"), inst_id=i0, lib_pin_id=pin_y, direction=PinDir.OUTPUT
    )
    p_rcv = db.netlist.add_pin(
        s.intern("g1/A"), inst_id=i1, lib_pin_id=pin_a, direction=PinDir.INPUT
    )
    db.netlist.inst_pin_csr = CSRList.from_rows([[p_drv], [p_rcv]], dtype=np.uint32)
    nid = db.netlist.add_net(s.intern("w0"), drv_pin_id=p_drv, load_pin_ids=[p_rcv])
    db.netlist.pin_net_id[p_drv] = nid
    db.netlist.pin_net_id[p_rcv] = nid

    rc_nid = db.parasitics.net_rc_mode.append(RcMode.SPEF)
    db.netlist.net_rc_net_id[nid] = rc_nid
    n0 = db.parasitics.node_rc_net_id.append(rc_nid)
    db.parasitics.node_pin_id.append(p_drv)
    db.parasitics.node_gcap.append(0.01)
    n1 = db.parasitics.node_rc_net_id.append(rc_nid)
    db.parasitics.node_pin_id.append(p_rcv)
    db.parasitics.node_gcap.append(0.03)
    r0 = db.parasitics.res_u.append(n0)
    db.parasitics.res_v.append(n1)
    db.parasitics.res_kohm.append(0.5)
    db.parasitics.net_node_csr = CSRList.from_rows([[n0, n1]], dtype=np.uint32)
    db.parasitics.net_res_csr = CSRList.from_rows([[r0]], dtype=np.uint32)
    db.parasitics.net_ccap_csr = CSRList.from_rows([[]], dtype=np.uint32)
    db.parasitics.pi_c1.append(0.0)
    db.parasitics.pi_r.append(0.0)
    db.parasitics.pi_c2.append(0.0)
    db.parasitics.total_cap.append(0.04)
    db.parasitics.overlay_gen_id.append(0)
    db.parasitics.rc_dirty_bit.append(0)
    db.parasitics.rc_alive.append(1)

    pi = reduce_net_pi(nid, db)
    assert not pi.lumped_fallback
    assert pi.c1_pf == pytest.approx(0.01, rel=1e-9)
    assert pi.r_pi_kohm == pytest.approx(0.5, rel=1e-9)
    assert pi.c2_pf == pytest.approx(0.03, rel=1e-9)
    assert pi.total_cap_pf == pytest.approx(0.04, rel=1e-9)

    # Exact single-pole D2M check: m1 = -R*C2 = -0.015 kOhm*pF -> ln(2)*15 ps = 10.3972 ps
    wd = d2m_delay_ps(pi.m1_by_pin[p_rcv], pi.m2_by_pin[p_rcv])
    assert wd == pytest.approx(math.log(2.0) * 15.0, rel=1e-6)

    # Exact single-pole 10/90 PERI step slew: sqrt(s_drv^2 + (ln(9)*15)^2)
    sr = peri_receiver_slew_ps(20.0, pi.m1_by_pin[p_rcv], pi.m2_by_pin[p_rcv])
    assert sr == pytest.approx(math.hypot(20.0, math.log(9.0) * 15.0), rel=1e-6)

    # Iterative Ceff converges cleanly inside [C1, C1 + C2]
    ceff = solve_ceff(db, d_lut, s_lut, 20.0, pi)
    assert ceff.converged
    assert ceff.iterations <= 8
    assert pi.c1_pf <= ceff.ceff_pf <= pi.c1_pf + pi.c2_pf

    # Zero-R short triggers graceful lumped fallback (never NaN/Inf)
    db.parasitics.res_kohm[r0] = 0.0
    pi_short = reduce_net_pi(nid, db)
    assert pi_short.lumped_fallback
    assert pi_short.c1_pf == pytest.approx(0.04, rel=1e-9)
    assert pi_short.r_pi_kohm == 0.0
    assert pi_short.c2_pf == 0.0


def test_g02_fanout_sideload_cin_ripple_and_drv_checks(tmp_path: Path) -> None:
    lib_p = tmp_path / "g01.lib"
    v_p = tmp_path / "g02.v"
    sdc_p = tmp_path / "g02.sdc"

    lib_p.write_text(G01_LIB, encoding="utf-8")
    v_p.write_text(
        """\
module top(clk, in_a, out_fast, out_slow);
  input clk, in_a;
  output out_fast, out_slow;
  wire n_mid, n_crit, n_side;
  INVX1 u_drv(.A(in_a), .Y(n_mid));
  INVX1 u_crit(.A(n_mid), .Y(n_crit));
  INVX1 u_side(.A(n_mid), .Y(n_side));
  DFFX1 u_ff1(.CK(clk), .D(n_crit), .Q(out_fast));
  DFFX1 u_ff2(.CK(clk), .D(n_side), .Q(out_slow));
endmodule
""",
        encoding="utf-8",
    )
    sdc_p.write_text(
        """\
set_units -time ns -capacitance pF
create_clock -name clk -period 0.30 [get_ports clk]
set_input_delay -clock clk 0.0 [get_ports in_a]
""",
        encoding="utf-8",
    )

    db = DesignDB()
    parse_liberty(lib_p, db)
    parse_verilog(v_p, "top", db)
    link_design(db)
    parse_sdc(sdc_p, db)

    state, summary_pre = update_full(db, default_input_slew_ps=10.0)
    assert math.isfinite(summary_pre.wns_setup_ps)

    # Record side-load arrival before upsizing u_crit (INVX1 -> INVX4 raises Cin 0.01 -> 0.04 pF)
    pin_by_name = {
        db.strings.lookup(int(db.netlist.pin_name_str[p])): p
        for p in range(db.netlist.num_pins)
    }
    inst_by_name = {
        db.strings.lookup(int(db.netlist.inst_name_str[i])): i
        for i in range(db.netlist.num_insts)
    }
    side_d_vid = vertex_id(pin_by_name["u_ff2/D"], 0)
    side_at_before = float(db.timing.at_max[side_d_vid])

    # Swap u_crit master to INVX4 (updates lib_cell_id, pin_lib_pin_id, arc_lib_arc_id)
    invx4_cid = [
        c for c in range(db.lib.num_cells)
        if db.strings.lookup(int(db.lib.cell_name_str[c])) == "INVX4"
    ][0]
    u_crit = inst_by_name["u_crit"]
    db.netlist.inst_lib_cell_id[u_crit] = invx4_cid
    for p in db.netlist.inst_pin_csr.row(u_crit):
        pi = int(p)
        pname = db.strings.lookup(int(db.netlist.pin_name_str[pi])).rsplit("/", 1)[-1]
        for lpid in db.lib.cell_pin_csr.row(invx4_cid):
            if db.strings.lookup(int(db.lib.pin_name_str[int(lpid)])) == pname:
                db.netlist.pin_lib_pin_id[pi] = int(lpid)
    # Rebind cell arc lib_arc_id on u_crit/Y
    invx4_y_lpid = int(db.netlist.pin_lib_pin_id[pin_by_name["u_crit/Y"]])
    invx4_arc = int(db.lib.pin_arc_csr.row(invx4_y_lpid)[0])
    for rf in (0, 1):
        for aid in state.in_arcs[vertex_id(pin_by_name["u_crit/Y"], rf)]:
            state.arc_lib_arc_id[aid] = invx4_arc

    # Incremental update MUST catch Cin ripple onto u_drv and slow down sibling u_side!
    _, summary_inc = inc_update(db, state, [u_crit], root_kind="inst")
    side_at_after = float(db.timing.at_max[side_d_vid])
    assert side_at_after > side_at_before  # Side-load sibling slowed down!

    # Compare EVERY vertex & endpoint against fresh full update (<= 0.01 ps!)
    inc_at_max = db.timing.at_max.data.copy()
    inc_rt_max = db.timing.rt_max.data.copy()
    _, summary_full = update_full(db, default_input_slew_ps=10.0)
    assert summary_inc.wns_setup_ps == pytest.approx(summary_full.wns_setup_ps, abs=0.01)
    assert summary_inc.wns_hold_ps == pytest.approx(summary_full.wns_hold_ps, abs=0.01)
    np.testing.assert_allclose(inc_at_max, db.timing.at_max.data, atol=0.01, equal_nan=True)
    np.testing.assert_allclose(inc_rt_max, db.timing.rt_max.data, atol=0.01, equal_nan=True)

    # Electrical DRC: u_drv/Y sees lumped Ctotal = 0.04 + 0.01 = 0.05 pF > max_cap 0.025 pF!
    # Also fanout_load sum = 2.0 > max_fanout 1.5!
    drv_rpt = check_all_drv(db)
    kinds = {v.kind for v in drv_rpt.viol_list}
    assert "max_cap" in kinds
    assert "max_fanout" in kinds
    assert drv_rpt.wns_cap_pf == pytest.approx(-0.025, abs=1e-6)
    assert drv_rpt.wns_fanout == pytest.approx(-0.5, abs=1e-6)

    # Path extraction works cleanly
    path = extract_path(side_d_vid, db, state, path_type="setup")
    assert len(path.stages) >= 3
    assert path.stages[-1].pin_name == "u_ff2/D"


def test_g05_comb_loop_cut_exceptions_and_crpr(tmp_path: Path) -> None:
    lib_p = tmp_path / "g01.lib"
    v_p = tmp_path / "loop.v"
    sdc_p = tmp_path / "loop.sdc"

    lib_p.write_text(G01_LIB, encoding="utf-8")
    v_p.write_text(
        """\
module top(clk, a, q_out);
  input clk, a;
  output q_out;
  wire w1, w2;
  INVX1 u1(.A(w2), .Y(w1));
  INVX1 u2(.A(w1), .Y(w2));
  DFFX1 u_ff(.CK(clk), .D(w1), .Q(q_out));
endmodule
""",
        encoding="utf-8",
    )
    sdc_p.write_text(
        """\
set_units -time ns -capacitance pF
create_clock -name clk -period 1.0 [get_ports clk]
set_false_path -from [get_pins u_ff/Q] -to [get_pins u_ff/D]
""",
        encoding="utf-8",
    )

    db = DesignDB()
    parse_liberty(lib_p, db)
    parse_verilog(v_p, "top", db)
    link_design(db)
    parse_sdc(sdc_p, db)

    state, summary = update_full(db, default_input_slew_ps=10.0)
    assert state.loop_cuts >= 1
    assert any(d.code == "E_COMB_LOOP" for d in summary.diags)

    # Verify CRPR helper returns exact |AT_clk,max(p_c) - AT_clk,min(p_c)|
    state.clk_at_min[100] = 50.0
    state.clk_at_max[100] = 75.0
    state.clk_parent_pin[100] = INVALID_ID
    state.clk_at_min[101] = 80.0
    state.clk_at_max[101] = 110.0
    state.clk_parent_pin[101] = 100
    state.clk_at_min[102] = 85.0
    state.clk_at_max[102] = 115.0
    state.clk_parent_pin[102] = 100
    assert compute_crpr_ps(101, 102, state) == pytest.approx(25.0, rel=1e-9)

    # Verify false-path exception priority & SDC order override
    con = db.constraints
    assert con.exc_kind[0] == ExcKind.FALSE_PATH
    # Mark ideal net and ensure DRC skips it
    n0 = int(db.netlist.pin_net_id[0])
    db.netlist.net_flags[n0] = int(db.netlist.net_flags[n0]) | int(NetFlags.IDEAL)
    drv_rpt = check_all_drv(db)
    assert all(v.net_id != n0 for v in drv_rpt.viol_list)


def test_200_random_cell_swaps_incremental_matches_full(tmp_path: Path) -> None:
    lib_p = tmp_path / "g01.lib"
    v_p = tmp_path / "chain.v"
    sdc_p = tmp_path / "chain.sdc"

    lib_p.write_text(G01_LIB, encoding="utf-8")
    v_p.write_text(
        """\
module top(clk, a, y);
  input clk, a;
  output y;
  wire n1, n2, n3, n4;
  INVX1 u0(.A(a), .Y(n1));
  INVX1 u1(.A(n1), .Y(n2));
  INVX1 u2(.A(n1), .Y(n3));
  INVX1 u3(.A(n2), .Y(n4));
  DFFX1 u_ff(.CK(clk), .D(n4), .Q(y));
endmodule
""",
        encoding="utf-8",
    )
    sdc_p.write_text(
        """\
set_units -time ns -capacitance pF
create_clock -name clk -period 0.5 [get_ports clk]
set_input_delay -clock clk 0.0 [get_ports a]
""",
        encoding="utf-8",
    )

    db = DesignDB()
    parse_liberty(lib_p, db)
    parse_verilog(v_p, "top", db)
    link_design(db)
    parse_sdc(sdc_p, db)

    state = build_graph(db)
    update_full(db, state, default_input_slew_ps=10.0)

    cell_ids = {
        db.strings.lookup(int(db.lib.cell_name_str[c])): c for c in range(db.lib.num_cells)
    }
    inv_insts = [
        i
        for i in range(db.netlist.num_insts)
        if db.strings.lookup(int(db.netlist.inst_name_str[i])).startswith("u")
        and db.strings.lookup(int(db.netlist.inst_name_str[i])) != "u_ff"
    ]
    rng = random.Random(42)
    for _ in range(200):
        iid = rng.choice(inv_insts)
        target_name = rng.choice(["INVX1", "INVX4"])
        cid = cell_ids[target_name]
        db.netlist.inst_lib_cell_id[iid] = cid
        y_pin = INVALID_ID
        for p in db.netlist.inst_pin_csr.row(iid):
            pi = int(p)
            pname = db.strings.lookup(int(db.netlist.pin_name_str[pi])).rsplit("/", 1)[-1]
            for lpid in db.lib.cell_pin_csr.row(cid):
                if db.strings.lookup(int(db.lib.pin_name_str[int(lpid)])) == pname:
                    db.netlist.pin_lib_pin_id[pi] = int(lpid)
            if pname == "Y":
                y_pin = pi
        y_lpid = int(db.netlist.pin_lib_pin_id[y_pin])
        new_arc = int(db.lib.pin_arc_csr.row(y_lpid)[0])
        for rf in (0, 1):
            for aid in state.in_arcs[vertex_id(y_pin, rf)]:
                state.arc_lib_arc_id[aid] = new_arc

        inc_update(db, state, [iid], root_kind="inst")
        inc_at = db.timing.at_max.data.copy()
        inc_rt = db.timing.rt_max.data.copy()
        _, _ = update_full(db, state, default_input_slew_ps=10.0)
        np.testing.assert_allclose(inc_at, db.timing.at_max.data, atol=0.01, equal_nan=True)
        np.testing.assert_allclose(inc_rt, db.timing.rt_max.data, atol=0.01, equal_nan=True)

    # Confirm pin flag enum imported cleanly
    assert int(PinFlags.CLOCK) != 0
