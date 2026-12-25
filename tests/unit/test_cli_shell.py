"""Unit tests for open_timing_eco_shell> (212 commands, switches, docs, Tab completion)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openeco.cli.main import (
    PROMPT,
    ObjBag,
    OpenEcoCompleter,
    ShellError,
    ShellSession,
    build_registry,
    parse_command_args,
)

# Banned Synopsys/PrimeTime signature command names and DMSA terms.
BANNED_NAMES = frozenset(
    {
        "report_timing",
        "report_checks",
        "report_qor",
        "report_constraint",
        "report_global_timing",
        "report_check_types",
        "report_delay_calculation",
        "report_analysis_coverage",
        "get_cells",
        "get_pins",
        "get_nets",
        "get_ports",
        "get_clocks",
        "get_libs",
        "get_lib_cells",
        "get_lib_pins",
        "get_attribute",
        "get_object_name",
        "all_inputs",
        "all_outputs",
        "all_registers",
        "all_clocks",
        "all_fanin",
        "all_fanout",
        "sizeof_collection",
        "filter_collection",
        "sort_collection",
        "index_collection",
        "add_to_collection",
        "remove_from_collection",
        "append_to_collection",
        "foreach_in_collection",
        "fix_eco_drc",
        "fix_eco_timing",
        "fix_eco_power",
        "fix_eco_leakage",
        "size_cell",
        "swap_cell",
        "insert_buffer",
        "remove_buffer",
        "set_app_var",
        "printvar",
        "redirect",
        "suppress_message",
        "unsuppress_message",
        "write_changes",
    }
)

MINI_LIB = """\
library(mini) {
  time_unit : "1ns";
  capacitive_load_unit(1, pf);
  voltage_unit : "1V";
  leakage_power_unit : "1nW";
  lu_table_template(t2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1("0.01, 0.1");
    index_2("0.001, 0.05");
  }
  cell(INVX1) {
    area : 1.5;
    cell_leakage_power : 2.0;
    pin(A) { direction : input; capacitance : 0.002; fanout_load : 1.0; }
    pin(Y) {
      direction : output;
      function : "!A";
      max_capacitance : 0.001;
      timing() {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(t2) { values("0.02, 0.08", "0.04, 0.12"); }
        cell_fall(t2) { values("0.02, 0.08", "0.04, 0.12"); }
        rise_transition(t2) { values("0.01, 0.04", "0.02, 0.06"); }
        fall_transition(t2) { values("0.01, 0.04", "0.02, 0.06"); }
      }
    }
  }
  cell(DFFX1) {
    area : 5.0;
    cell_leakage_power : 8.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.002; }
    pin(D) { direction : input; capacitance : 0.002; }
    pin(Q) { direction : output; }
  }
}
"""

MINI_V = """\
module top(clk, a, y);
  input clk, a;
  output y;
  wire n1, n2;
  INVX1 u0(.A(a), .Y(n1));
  INVX1 u1(.A(n1), .Y(n2));
  DFFX1 u_ff(.CK(clk), .D(n2), .Q(y));
endmodule
"""

MINI_SDC = """\
set_units -time ns -capacitance pF
create_clock -name clk -period 1.0 [get_ports clk]
set_input_delay -clock clk 0.1 [get_ports a]
"""


def test_registry_has_212_original_commands_and_complete_man_pages() -> None:
    reg = build_registry()
    assert len(reg) == 212
    assert PROMPT == "open_timing_eco_shell> "

    # Zero Synopsys signature commands and zero `dmsa` substring.
    assert not (set(reg) & BANNED_NAMES)
    assert not [n for n in reg if "dmsa" in n.lower()]

    sess = ShellSession(registry=reg)
    for name, spec in reg.items():
        assert name.islower() and " " not in name
        assert spec.synopsis.strip(), f"{name} missing synopsis"
        assert spec.description.strip(), f"{name} missing description"
        assert spec.examples, f"{name} missing examples"
        for sw in spec.switches:
            assert sw.name.startswith("-"), f"{name} switch {sw.name} missing '-'"
            assert sw.help.strip(), f"{name} switch {sw.name} missing help"
        page = sess.eval_script(f"doc_page {name}")
        assert "NAME" in page
        assert "SYNOPSIS" in page
        assert "DESCRIPTION" in page
        assert "EXAMPLES" in page


def test_switch_validation_prefix_mutex_help_and_deferred_error() -> None:
    reg = build_registry()
    sess = ShellSession(registry=reg)

    # Unambiguous switch prefix resolution (-lim -> -limit)
    parsed = parse_command_args(reg["show_paths"], ["-lim", "3", "-json"])
    assert parsed.get("-limit") == 3
    assert parsed.flag("-json") is True

    # Unknown switch
    with pytest.raises(ShellError) as e_unk:
        parse_command_args(reg["show_paths"], ["-bogus"])
    assert e_unk.value.code == "E_CMD_ARG"

    # Mutual exclusion
    with pytest.raises(ShellError) as e_mux:
        parse_command_args(reg["show_drc"], ["-cap", "-slew"])
    assert e_mux.value.code == "E_CMD_MUTEX"

    # Universal -help works on deferred commands too
    page = sess.eval_script("close_late -help")
    assert "close_late" in page and "DEFERRED (P4)" in page

    # Calling a deferred command fails loudly with E_CMD_DEFERRED
    with pytest.raises(ShellError) as e_def:
        sess.eval_script("view_boot -workers 2")
    assert e_def.value.code == "E_CMD_DEFERRED"


def test_tab_completion_commands_switches_docs_files_and_db(tmp_path: Path) -> None:
    lib_p = tmp_path / "mini.lib"
    v_p = tmp_path / "mini.v"
    sdc_p = tmp_path / "mini.sdc"
    lib_p.write_text(MINI_LIB, encoding="utf-8")
    v_p.write_text(MINI_V, encoding="utf-8")
    sdc_p.write_text(MINI_SDC, encoding="utf-8")

    sess = ShellSession(registry=build_registry())
    sess.eval_script(f"load_lib {lib_p}")
    sess.eval_script(f"load_netlist -top top {v_p}")
    sess.eval_script("bind_design")
    sess.eval_script(f"load_rules {sdc_p}")

    comp = OpenEcoCompleter(sess)

    # Command prefix & nearest common prefix expansion
    matches = comp.candidates("show_su", "show_su")
    assert matches == ["show_summary"]
    p_matches = comp.candidates("show_p", "show_p")
    assert "show_paths" in p_matches and "show_pin" in p_matches
    assert comp.common_prefix(p_matches) == "show_p"

    # Command inside [ ... ] substitution
    bracket_matches = comp.candidates("bag_len [find_sp", "find_sp")
    assert bracket_matches == ["find_spares"]

    # Switch completion
    sw_matches = comp.candidates("show_paths -w", "-w")
    assert "-with_pins" in sw_matches and "-with_slew" in sw_matches

    # Manual command completion
    doc_matches = comp.candidates("doc_page view_s", "view_s")
    assert "view_stop" in doc_matches and "view_summary" in doc_matches

    # Live DB instance/net completion
    assert comp.candidates("show_inst u_", "u_") == ["u_ff"]
    assert comp.candidates("show_net n", "n") == ["n1", "n2"]

    # Filesystem path completion
    file_matches = comp.candidates(f"load_lib {tmp_path}/min", f"{tmp_path}/min")
    assert str(lib_p) in file_matches


def test_shell_end_to_end_session_and_man_export(tmp_path: Path) -> None:
    lib_p = tmp_path / "mini.lib"
    v_p = tmp_path / "mini.v"
    sdc_p = tmp_path / "mini.sdc"
    out_txt = tmp_path / "summary.txt"
    docs_dir = tmp_path / "docs"
    lib_p.write_text(MINI_LIB, encoding="utf-8")
    v_p.write_text(MINI_V, encoding="utf-8")
    sdc_p.write_text(MINI_SDC, encoding="utf-8")

    sess = ShellSession(registry=build_registry())
    sess.eval_script(f"load_lib {lib_p}")
    sess.eval_script(f"load_netlist -top top {v_p}")
    sess.eval_script("bind_design")
    sess.eval_script(f"load_rules {sdc_p}")
    sess.eval_script("eval_timing")

    # Bag queries, filtering, and properties
    seqs = sess.eval_script("find_inst -match {is_seq == 1}")
    assert isinstance(seqs, ObjBag) and len(seqs) == 1
    assert sess.eval_script("bag_names [find_inst -match {is_seq == 1}]") == ["u_ff"]
    assert sess.eval_script("prop_get [find_inst u0] area") == pytest.approx(1.5)

    # JSON summary, paths, DRC, and redirection
    summ = json.loads(sess.eval_script("show_summary -json"))
    assert summ["drc_viols"] >= 1
    assert summ["wns_late_ps"] > 0.0
    sess.eval_script(f"show_summary > {out_txt}")
    assert out_txt.is_file() and "Late" in out_txt.read_text(encoding="utf-8")

    # Scripting primitives (var_set, math_eval, branch_if, fn_def, alias)
    assert sess.eval_script("var_set x 3; math_eval $x * 4 + 1") == 13
    assert sess.eval_script("branch_if {1 < 2} {shell_echo yes} else {shell_echo no}") == "yes"
    sess.eval_script("fn_def dbl {n} {math_eval $n * 2}")
    assert sess.eval_script("dbl 21") == 42

    # Export all 212 Markdown manual pages
    msg = sess.eval_script(f"doc_export -dir {docs_dir} -format md")
    assert "212" in msg
    assert len(list(docs_dir.glob("*.md"))) == 212
