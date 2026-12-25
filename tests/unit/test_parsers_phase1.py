"""Unit tests for Phase 1 clean-room parsers: Liberty, Verilog, SDC, SPEF, LEF/DEF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openeco.db.binding import link_design
from openeco.db.mim_tracker import build_mim_groups
from openeco.db.schema import (
    CaseVal,
    DesignDB,
    ExcKind,
    InstFlags,
    NetFlags,
    Orient,
    ParseError,
    PinDir,
    RcMode,
)
from openeco.parsers.lef_def import parse_def, parse_lef
from openeco.parsers.liberty import canonical_cell_family_sig, parse_liberty
from openeco.parsers.sdc import parse_sdc
from openeco.parsers.spef import apply_spef_overlay, parse_spef
from openeco.parsers.verilog import parse_verilog

SYNTH_LIB = """\
/* Synthetic multi-cell Liberty covering 10/90 slew, LUTs, families, constraints */
library(synth_ss) {
  time_unit : "1ns";
  capacitive_load_unit(1, pf);
  pulling_resistance_unit : "1kohm";
  voltage_unit : "1V";
  leakage_power_unit : "1nW";
  nom_voltage : 1.2;
  nom_temperature : 125;
  slew_lower_threshold_pct_rise : 10.0;
  slew_upper_threshold_pct_rise : 90.0;
  slew_derate_from_library : 1.0;

  lu_table_template(d_2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1("0.01, 0.1");
    index_2("0.001, 0.01");
  }

  cell(INVX1) {
    area : 1.5;
    cell_leakage_power : 2.0;
    cell_footprint : inv;
    pin(A) {
      direction : input;
      rise_capacitance : 0.002;
      fall_capacitance : 0.0025;
      fanout_load : 1.0;
    }
    pin(Y) {
      direction : output;
      function : "!A";
      max_capacitance : 0.05;
      max_transition : 0.2;
      timing() {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(d_2x2) {
          values("0.02, 0.05", \\
                 "0.04, 0.09");
        }
        cell_fall(d_2x2) {
          values("0.018, 0.045", "0.038, 0.085");
        }
        rise_transition(d_2x2) {
          values("0.01, 0.03", "0.02, 0.06");
        }
        fall_transition(d_2x2) {
          values("0.01, 0.028", "0.02, 0.055");
        }
      }
    }
  }

  cell(INV_FAST_ALTNAME) {
    area : 3.0;
    cell_leakage_power : 8.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) { direction : output; function : "A'"; }
  }

  cell(NAND2X1) {
    area : 2.0;
    cell_leakage_power : 3.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(B) { direction : input; capacitance : 0.002; }
    pin(Y) { direction : output; function : "!(A & B)"; }
  }

  cell(NAND2X2_PERM) {
    area : 3.5;
    cell_leakage_power : 5.0;
    pin(X1) { direction : input; capacitance : 0.003; }
    pin(X2) { direction : input; capacitance : 0.003; }
    pin(Z) { direction : output; function : "(X2 * X1)'"; }
  }

  cell(DFFX1) {
    area : 6.0;
    cell_leakage_power : 12.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.002; }
    pin(D) {
      direction : input;
      capacitance : 0.002;
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(d_2x2) {
          values("-0.015, -0.010", "-0.005, 0.002");
        }
      }
    }
    pin(Q) { direction : output; }
  }
}
"""

SYNTH_VERILOG = """\
`timescale 1ns/1ps
module sub_buf(in, out);
  input in;
  output out;
  wire w_alias;
  assign w_alias = in;
  INVX1 u_i0(.A(w_alias), .Y(out));
endmodule

module top(clk, \\bus[0] , \\bus[1] , tie_out, q_out);
  input clk;
  input \\bus[0] , \\bus[1] ;
  output tie_out, q_out;
  wire n1, n2, n_tie;
  wire [1:0] w_pair;
  assign n_tie = 1'b0;
  assign tie_out = n_tie;
  assign w_pair = {\\bus[1] , \\bus[0] };
  sub_buf u_b0(.in(w_pair[0]), .out(n1));
  sub_buf u_b1(.in(w_pair[1]), .out(n2));
  NAND2X1 u_nand(.A(n1), .B(n2), .Y());
  DFFX1 u_ff(.CK(clk), .D(n1), .Q(q_out));
  sp_sram_32x4k u_sram(.CLK(clk), .D(n2));
endmodule
"""

SYNTH_SDC = """\
set_units -time ns -capacitance pF -resistance kohm
set clk_period 2.5
create_clock -name clk_a -period $clk_period -waveform {0.0 1.25} [get_ports clk]
create_clock -name clk_b -period [expr $clk_period * 2] -add [get_ports clk]
create_generated_clock -name clk_div -source [get_ports clk] -divide_by 2 [get_pins u_ff/Q]
set_input_delay -clock clk_a -max 0.4 [get_ports {\\bus[0] \\bus[1]}]
set_output_delay -clock clk_a 0.3 [all_outputs]
set_ideal_network [get_ports clk]
set_case_analysis 1 [get_pins u_nand/B]
set_false_path -from [get_pins u_b0/u_i0/A] -through [get_pins u_b0/u_i0/Y] -to [get_pins u_ff/D]
set_multicycle_path 2 -setup -from [get_pins u_b0/u_i0/A] -to [get_pins u_ff/D]
set_timing_derate -late -data 1.05
set_max_transition 0.25
set_max_capacitance 0.08
set_max_fanout 16
foreach p [list clk_a clk_b] {
  set_clock_groups -asynchronous -group $p
}
"""

SYNTH_SPEF = """\
*SPEF "IEEE 1481-1998"
*DESIGN "top"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER []
*T_UNIT 1 NS
*C_UNIT 1 FF
*R_UNIT 1 OHM
*NAME_MAP
*1 n1
*2 n2
*D_NET *1 3.0
*CONN
*I u_b0/u_i0:Y O
*I u_ff:D I
*CAP
1 *1:1 1.0
2 *1:2 1.0
3 *1:1 *2:1 1.0
*RES
1 *1:1 *1:2 100.0
*END
*D_NET *2 2.0
*CONN
*I u_b1/u_i0:Y O
*CAP
1 *2:1 1.0
*RES
1 *2:1 *2:2 50.0
*END
"""

SYNTH_ECO_SPEF = """\
*SPEF "IEEE 1481-1998"
*DESIGN "top"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER []
*T_UNIT 1 NS
*C_UNIT 1 PF
*R_UNIT 1 KOHM
*NAME_MAP
*99 n1
*D_NET *99 0.010
*CONN
*I u_b0/u_i0:Y O
*I u_ff:D I
*CAP
1 *99:1 0.005
2 *99:2 0.005
*RES
1 *99:1 *99:2 0.25
*END
"""

SYNTH_LEF = """\
VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  SIZE 0.5 BY 2.0 ;
END core
MACRO INVX1
  SIZE 1.0 BY 2.0 ;
  SYMMETRY X Y ;
  OBS
    RECT 0.0 0.0 1.0 2.0 ;
  END
END INVX1
MACRO NAND2X1
  SIZE 1.5 BY 2.0 ;
  SYMMETRY X Y ;
END NAND2X1
MACRO DFFX1
  SIZE 3.0 BY 2.0 ;
  SYMMETRY X Y ;
END DFFX1
"""

SYNTH_DEF = """\
VERSION 5.8 ;
DESIGN top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 10000 ) ;
ROW r0 core 0 0 N DO 40 BY 1 STEP 500 2000 ;
ROW r1 core 0 2000 FS DO 40 BY 1 STEP 500 2000 ;
COMPONENTS 4 ;
  - u_b0/u_i0 INVX1 + PLACED ( 1000 0 ) N ;
  - u_b1/u_i0 INVX1 + PLACED ( 3000 0 ) N ;
  - u_nand NAND2X1 + PLACED ( 5000 2000 ) FS ;
  - u_ff DFFX1 + FIXED ( 8000 2000 ) FS ;
END COMPONENTS
BLOCKAGES 1 ;
  - PLACEMENT + HARD RECT ( 15000 0 ) ( 18000 4000 ) ;
END BLOCKAGES
END DESIGN
"""


def test_liberty_parser_units_negative_constraints_and_cell_families(tmp_path: Path) -> None:
    lib_path = tmp_path / "synth.lib"
    lib_path.write_text(SYNTH_LIB, encoding="utf-8")

    db = DesignDB()
    stats = parse_liberty(lib_path, db)
    assert stats.libraries == 1
    assert stats.cells == 5
    assert stats.arcs == 2
    assert stats.luts == 5

    # Unit conversion checks: 1ns -> 1000 ps, 1pF -> 1.0 pF, 1.2V -> 1.2V
    assert db.lib.lib_slew_thresh_lo[0] == pytest.approx(0.1)
    assert db.lib.lib_slew_thresh_hi[0] == pytest.approx(0.9)
    assert db.lib.lib_nom_voltage[0] == pytest.approx(1.2)
    assert db.lib.pin_cap_rise[0] == pytest.approx(0.002)
    assert db.lib.pin_cap_fall[0] == pytest.approx(0.0025)
    # 0.02 ns -> 20 ps
    assert db.lib.lut_vals_csr.row(0)[0] == pytest.approx(20.0)
    # Negative hold constraint preserved: -0.015 ns -> -15 ps
    hold_lut_id = int(db.lib.arc_lut_rise_id[1])
    assert db.lib.lut_vals_csr.row(hold_lut_id)[0] == pytest.approx(-15.0)

    # PDK-agnostic Boolean family clustering ignores cell & pin names!
    assert db.lib.cell_family_id[0] == db.lib.cell_family_id[1]  # INVX1 == INV_FAST_ALTNAME
    assert db.lib.cell_family_id[2] == db.lib.cell_family_id[3]  # NAND2X1 == NAND2X2_PERM
    assert db.lib.cell_family_id[0] != db.lib.cell_family_id[2]
    assert int(db.lib.cell_flags[4]) & int(InstFlags.SEQ)
    assert canonical_cell_family_sig(2, ["!(A&B)"], 0) == canonical_cell_family_sig(
        2, ["(Y*X)'"], 0
    )
    assert db.validate() == []


def test_full_phase1_pipeline_verilog_sdc_spef_overlay_lef_def(tmp_path: Path) -> None:
    lib_p = tmp_path / "synth.lib"
    v_p = tmp_path / "top.v"
    sdc_p = tmp_path / "top.sdc"
    spef_p = tmp_path / "top.spef"
    eco_spef_p = tmp_path / "eco.spef"
    lef_p = tmp_path / "tech.lef"
    def_p = tmp_path / "top.def"

    lib_p.write_text(SYNTH_LIB, encoding="utf-8")
    v_p.write_text(SYNTH_VERILOG, encoding="utf-8")
    sdc_p.write_text(SYNTH_SDC, encoding="utf-8")
    spef_p.write_text(SYNTH_SPEF, encoding="utf-8")
    eco_spef_p.write_text(SYNTH_ECO_SPEF, encoding="utf-8")
    lef_p.write_text(SYNTH_LEF, encoding="utf-8")
    def_p.write_text(SYNTH_DEF, encoding="utf-8")

    db = DesignDB()
    parse_liberty(lib_p, db)
    v_stats = parse_verilog(v_p, "top", db)
    assert v_stats.modules == 2
    assert v_stats.hier_insts == 2
    assert v_stats.leaf_insts == 4
    assert v_stats.blackbox_insts == 1
    assert v_stats.assigns == 5  # 3 in top + 1 per sub_buf instance (x2)
    assert v_stats.escaped_ids >= 2
    assert db.strings.has(r"\bus[0]")
    assert db.strings.has(r"\bus[1]")

    lef_stats = parse_lef(lef_p, db)
    assert lef_stats.macros == 3
    assert lef_stats.sites == 1
    assert lef_stats.obs_rects == 1

    def_stats = parse_def(def_p, db, spare_patterns=("u_b1/*",))
    assert def_stats.rows == 2
    assert def_stats.components_placed == 3
    assert def_stats.components_fixed == 1
    assert def_stats.spares_found == 1
    assert def_stats.blockages == 1
    assert def_stats.overlaps == 0
    assert db.physical.die_box == (0.0, 0.0, 20.0, 10.0)
    assert db.physical.inst_orient[2] == Orient.FS

    bind_rpt = link_design(db)
    assert bind_rpt.blackbox_insts == 1
    mim_rpt = build_mim_groups(db)
    assert mim_rpt.num_groups == 1  # u_b0 and u_b1 share sub_buf

    sdc_stats = parse_sdc(sdc_p, db)
    assert sdc_stats.clocks == 2  # clk_a and clk_b on same port via -add!
    assert sdc_stats.generated_clocks == 1
    assert db.constraints.clk_period[0] == pytest.approx(2500.0)
    assert db.constraints.clk_period[1] == pytest.approx(5000.0)
    assert db.constraints.clk_period[2] == pytest.approx(5000.0)
    assert sdc_stats.case_analyses == 1
    assert sdc_stats.exceptions == 2
    assert db.constraints.exc_kind[0] == ExcKind.FALSE_PATH
    assert db.constraints.exc_priority[0] == 5  # F+Th+T
    assert db.constraints.exc_kind[1] == ExcKind.MULTICYCLE_SETUP
    assert db.constraints.exc_priority[1] == 4  # F+T
    assert db.constraints.derate_data_late == pytest.approx(1.05)
    assert db.constraints.drc_max_tran_data == pytest.approx(250.0)
    assert db.constraints.drc_max_cap == pytest.approx(0.08)
    assert db.constraints.drc_max_fanout == pytest.approx(16.0)
    assert sdc_stats.clock_groups == 2

    # Verify case_analysis landed on u_nand/B and clk net marked IDEAL.
    pin_by_name = {
        db.strings.lookup(int(db.netlist.pin_name_str[pid])): pid
        for pid in range(db.netlist.num_pins)
    }
    nand_b = pin_by_name["u_nand/B"]
    assert db.constraints.case_val[nand_b] == CaseVal.ONE
    clk_net = int(db.netlist.pin_net_id[pin_by_name["clk"]])
    assert int(db.netlist.net_flags[clk_net]) & int(NetFlags.IDEAL)

    # SPEF parsing: *C_UNIT 1 FF, *R_UNIT 1 OHM -> canonical pF & kOhm
    spef_stats = parse_spef(spef_p, db)
    assert spef_stats.nets_matched == 2
    assert spef_stats.name_map_entries == 2
    assert spef_stats.resistors_added == 2
    assert spef_stats.coupling_caps_added == 1

    net_by_name = {
        db.strings.lookup(int(db.netlist.net_name_str[nid])): nid
        for nid in range(db.netlist.num_nets)
    }
    n1_id = net_by_name["n1"]
    n2_id = net_by_name["n2"]
    rc_n1 = int(db.netlist.net_rc_net_id[n1_id])
    rc_n2 = int(db.netlist.net_rc_net_id[n2_id])
    assert db.parasitics.net_rc_mode[rc_n1] == RcMode.SPEF
    assert db.parasitics.total_cap[rc_n1] == pytest.approx(0.003)  # 3 fF -> 0.003 pF
    n2_cap_before = float(db.parasitics.total_cap[rc_n2])
    n2_gen_before = int(db.parasitics.overlay_gen_id[rc_n2])
    n2_res_before = db.parasitics.net_res_csr.row(rc_n2).copy()

    # Overlay eco.spef with DIFFERENT *NAME_MAP alias (*99 -> n1) and PF/KOHM units!
    db.netlist.net_flags[n1_id] = int(db.netlist.net_flags[n1_id]) | int(NetFlags.NEEDS_ECO_SPEF)
    dirty = apply_spef_overlay(eco_spef_p, db)
    assert n1_id in dirty
    assert db.parasitics.total_cap[rc_n1] == pytest.approx(0.010)
    assert db.parasitics.overlay_gen_id[rc_n1] == 1
    assert not (int(db.netlist.net_flags[n1_id]) & int(NetFlags.NEEDS_ECO_SPEF))
    # Untouched net n2 retains exact prior values!
    assert db.parasitics.total_cap[rc_n2] == n2_cap_before
    assert db.parasitics.overlay_gen_id[rc_n2] == n2_gen_before
    np.testing.assert_array_equal(db.parasitics.net_res_csr.row(rc_n2), n2_res_before)

    assert db.validate() == []
    # Check pin direction enum import wasn't missed & top-level clk is INPUT.
    assert db.netlist.pin_dir[0] == PinDir.INPUT


def test_parsers_fail_loudly_on_syntax_errors(tmp_path: Path) -> None:
    bad_lib = tmp_path / "bad.lib"
    bad_lib.write_text("library(x) { /* unterminated", encoding="utf-8")
    with pytest.raises(ParseError) as e_lib:
        parse_liberty(bad_lib, DesignDB())
    assert e_lib.value.code == "E_LIB_COMMENT"

    bad_v = tmp_path / "bad.v"
    bad_v.write_text("module m(a); input a;", encoding="utf-8")
    with pytest.raises(ParseError) as e_v:
        parse_verilog(bad_v, "m", DesignDB())
    assert e_v.value.code == "E_V_EOF"

    bad_spef = tmp_path / "bad.spef"
    bad_spef.write_text("*D_NET n1 1.0\n*RES\n1 a b 1.0\n", encoding="utf-8")
    with pytest.raises(ParseError) as e_s:
        parse_spef(bad_spef, DesignDB())
    assert e_s.value.code == "E_SPEF_EOF"
