"""Unit tests for open_timing_eco_shell> (218 commands, switches, docs, Tab completion)."""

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
# Note: `report_timing` was explicitly requested by the user as a live command.
BANNED_NAMES = frozenset(
    {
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


def test_registry_has_218_original_commands_and_complete_man_pages() -> None:
    reg = build_registry()
    assert len(reg) == 218
    for req in ("run_gui", "stop_gui", "report_timing", "man", "help", "load_gds"):
        assert req in reg
    assert PROMPT == "open_timing_eco_shell> "

    # Zero remaining banned Synopsys signature commands and zero `dmsa` substring.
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
        page = sess.eval_script(f"man {name}")
        assert "NAME" in page
        assert "SYNOPSIS" in page
        assert "DESCRIPTION" in page
        assert "OPTIONS / SWITCHES" in page
        assert "USE CASES" in page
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

    # Filesystem path completion (OpenECO + Linux commands like `ls ../pro<Tab>`)
    file_matches = comp.candidates(f"load_lib {tmp_path}/min", f"{tmp_path}/min")
    assert str(lib_p) in file_matches
    ls_matches = comp.candidates(f"ls {tmp_path}/min", f"{tmp_path}/min")
    assert str(lib_p) in ls_matches
    cd_matches = comp.candidates("cd ../Open_Tim", "../Open_Tim")
    assert any(m.startswith("../Open_Timing_ECO") for m in cd_matches)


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

    # Export all 218 Markdown manual pages
    msg = sess.eval_script(f"doc_export -dir {docs_dir} -format md")
    assert "218" in msg
    assert len(list(docs_dir.glob("*.md"))) == 218


def test_help_wildcard_man_report_timing_and_gate_symbols(tmp_path: Path) -> None:
    from openeco.cli.main import _classify_gate_symbol, _draw_gate_symbol

    reg = build_registry()
    sess = ShellSession(registry=reg)

    # `help *nets*` matches ONLY net-named commands (no unrelated description noise).
    net_help = sess.eval_script("help *nets*")
    assert "show_net" in net_help and "load_netlist" in net_help
    assert "report_timing" not in net_help
    assert "bind_design" not in net_help
    assert "show_topo_hash" not in net_help
    # Opt-in `-desc` expands to description/category matches when requested.
    net_desc = sess.eval_script("help -desc *nets*")
    assert "bind_design" in net_desc or "bench_high_fan" in net_desc

    exact_help = sess.eval_script("help report_timing")
    assert "Synopsis :" in exact_help and "man report_timing" in exact_help

    # `man` returns detailed manual page with switches, use cases, and examples.
    man_rt = sess.eval_script("man report_timing")
    assert "-delay_type" in man_rt and "USE CASES" in man_rt and "EXAMPLES" in man_rt

    # `stop_gui` when idle reports clean message.
    assert "not running" in sess.eval_script("stop_gui").lower()

    # Load mini design and verify classic STA tabular `report_timing`.
    lib_p = tmp_path / "mini.lib"
    v_p = tmp_path / "mini.v"
    sdc_p = tmp_path / "mini.sdc"
    lib_p.write_text(MINI_LIB, encoding="utf-8")
    v_p.write_text(MINI_V, encoding="utf-8")
    sdc_p.write_text(MINI_SDC, encoding="utf-8")
    sess.eval_script(f"load_lib {lib_p}")
    sess.eval_script(f"load_netlist -top top {v_p}")
    sess.eval_script("bind_design")
    sess.eval_script(f"load_rules {sdc_p}")
    sess.eval_script("eval_timing")

    rpt = sess.eval_script("report_timing -delay_type max -max_paths 1 -capacitance -nets")
    assert "Startpoint:" in rpt
    assert "Endpoint:" in rpt
    assert "Path Group:" in rpt
    assert "Path Type:  max" in rpt
    assert "data arrival time" in rpt
    assert "data required time" in rpt
    assert "slack (MET)" in rpt or "slack (VIOLATED)" in rpt

    rpt_end = sess.eval_script("report_timing -path_type end -max_paths 5")
    assert "Endpoint" in rpt_end and "Slack" in rpt_end

    rpt_json = json.loads(sess.eval_script("report_timing -json"))
    assert rpt_json and "slack_ps" in rpt_json[0]

    # Verify IEEE/MIL-STD gate symbol classifier across dma_mac + common cell families.
    cases = [
        ("SDFFRHQX1", "D", "Q", True, False, "dff"),
        ("NAND2BXL", "AN", "Y", False, False, "nand"),
        ("AOI2BB1X1", "A0N", "Y", False, False, "aoi"),
        ("AOI21XL", "B0", "Y", False, False, "aoi"),
        ("OAI22XL", "A0", "Y", False, False, "oai"),
        ("INVX1", "A", "Y", False, False, "inv"),
        ("BUFX2", "A", "Y", False, False, "buf"),
        ("XOR2X1", "A", "Y", False, False, "xor"),
        ("XNOR2X1", "A", "Y", False, False, "xnor"),
        ("NOR2X1", "A", "Y", False, False, "nor"),
        ("AND3X1", "A", "Y", False, False, "and"),
        ("OR2X1", "A", "Y", False, False, "or"),
        ("MX2X1", "A", "Y", False, False, "mux"),
    ]

    class _MockCanvas:
        def __init__(self) -> None:
            self.ops = 0

        def create_polygon(self, *args, **kwargs) -> None:
            self.ops += 1

        def create_line(self, *args, **kwargs) -> None:
            self.ops += 1

        def create_oval(self, *args, **kwargs) -> None:
            self.ops += 1

        def create_rectangle(self, *args, **kwargs) -> None:
            self.ops += 1

        def create_text(self, *args, **kwargs) -> None:
            self.ops += 1

    from openeco.cli.main import EDA_THEME

    mc = _MockCanvas()
    for ref, inp, outp, is_seq, is_port, exp_kind in cases:
        sym = _classify_gate_symbol(ref, inp, outp, is_seq=is_seq, is_port=is_port)
        assert sym["kind"] == exp_kind, f"{ref} -> {sym}"
        _draw_gate_symbol(
            mc, sym, 10.0, 10.0, 132.0, 70.0, "#071C10", "#1E824C", 1, EDA_THEME,
            is_sel=False, in_pin=inp, out_pin=outp, sc=1.0, f_mono_sm=None, show_lbl=True,
        )
    assert mc.ops >= len(cases) * 2

    # Verify distance helper and exact pin-to-pin edge connectivity.
    from openeco.cli.main import _dist_point_to_segment, _gui_expand_cone, _gui_paths_data

    assert _dist_point_to_segment(5.0, 3.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(3.0)
    assert _dist_point_to_segment(12.0, 0.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(2.0)

    # Verify transparent Linux command passthrough (pwd, cd, ls, pipe, !cmd)
    # while bogus typos still raise E_CMD_UNKNOWN.
    orig_cwd = sess.eval_script("pwd")
    try:
        assert sess.eval_script(f"cd {tmp_path}") == str(tmp_path)
        assert "mini.lib" in sess.eval_script("ls")
        assert sess.eval_script("echo openeco | tr a-z A-Z") == "OPENECO"
        assert sess.eval_script("!echo ok_bang") == "ok_bang"
    finally:
        sess.eval_script(f"cd {orig_cwd}")
    with pytest.raises(ShellError) as e_bad:
        sess.eval_script("definitely_not_a_cmd_xyz")
    assert e_bad.value.code == "E_CMD_UNKNOWN"

    # Verify auto fanin (input pin) and auto fanout (output pin) expansion on mini design.
    paths_mini = _gui_paths_data(sess, bound="late", limit=1)
    assert paths_mini
    stgs = paths_mini[0]["stages"]
    in_st = next(sg for sg in stgs if not sg["is_port"] and sg["pin_name"].endswith("/A"))
    out_st = next(sg for sg in stgs if not sg["is_port"] and sg["pin_name"].endswith("/Y"))
    fi = _gui_expand_cone(sess, in_st["pin_id"], direction="auto", max_hops=1)
    assert fi["expanded_dir"] == "in" and fi["edges"]
    fo = _gui_expand_cone(sess, out_st["pin_id"], direction="auto", max_hops=1)
    assert fo["expanded_dir"] == "out" and fo["edges"]


def test_standalone_desktop_gui_viewmodel_and_command_contract(tmp_path: Path) -> None:
    import sys

    from openeco.cli.main import (
        EDA_LAYER_SPECS,
        EDA_THEME,
        _gui_drc_rows,
        _gui_histogram_bins,
        _gui_layout_scene,
        _gui_object_rows,
        _gui_overview_data,
        _gui_paths_data,
        _gui_property_rows,
        _gui_schematic_scene,
    )

    # Confirm strict green/white/black palette & desktop-only run_gui switches (no browser flags).
    assert EDA_THEME["canvas_bg"] == "#000000"
    assert EDA_THEME["panel_bg"] == "#FFFFFF"
    assert len(EDA_LAYER_SPECS) >= 12
    reg = build_registry()
    sw_names = {sw.name for sw in reg["run_gui"].switches}
    assert {"-mode", "-bound", "-no_grid", "-geometry", "-title"}.issubset(sw_names)
    assert not (sw_names & {"-port", "-no_open", "-stop"})

    # Load mini design and verify all pure-Python desktop view-model builders.
    lib_p = tmp_path / "mini.lib"
    v_p = tmp_path / "mini.v"
    sdc_p = tmp_path / "mini.sdc"
    lib_p.write_text(MINI_LIB, encoding="utf-8")
    v_p.write_text(MINI_V, encoding="utf-8")
    sdc_p.write_text(MINI_SDC, encoding="utf-8")

    sess = ShellSession(registry=reg)
    sess.eval_script(f"load_lib {lib_p}")
    sess.eval_script(f"load_netlist -top top {v_p}")
    sess.eval_script("bind_design")
    sess.eval_script(f"load_rules {sdc_p}")
    sess.eval_script("eval_timing")
    sess.eval_script("eval_drc")

    ov = _gui_overview_data(sess)
    assert ov["top"] == "top" and ov["insts"] == 3 and ov["drc_viols"] >= 1
    assert any(m == "Setup WNS" for m, _v in ov["rows"])

    paths = _gui_paths_data(sess, bound="late", limit=5)
    assert paths and len(paths[0]["stages"]) >= 2
    scene = _gui_schematic_scene(paths[0])
    assert len(scene["nodes"]) >= 2 and len(scene["edges"]) >= 1
    assert scene["width"] > 0 and scene["height"] > 0

    layout = _gui_layout_scene(sess, paths[0])
    assert layout["has_layout"] is False

    hist = _gui_histogram_bins(sess, bound="late", num_bins=8)
    assert hist["count"] >= 1 and len(hist["bins"]) == 8

    drc = _gui_drc_rows(sess, "All")
    assert drc and drc[0]["status"] == "FAIL"

    objs = _gui_object_rows(sess, "inst", "u")
    assert len(objs) == 3
    props = dict(_gui_property_rows(sess, "inst", objs[0]["id"]))
    assert props["name"] == objs[0]["name"] and "ref_name" in props

    # Verify fail-loud actionable message if tkinter is unavailable.
    saved = sys.modules.get("tkinter", object())
    monkey_prev = sys.modules.get("tkinter")
    sys.modules["tkinter"] = None  # type: ignore[assignment]
    try:
        with pytest.raises(ShellError) as exc_info:
            sess.eval_script("run_gui -mode schematic")
        assert exc_info.value.code == "E_GUI_UNAVAILABLE"
        assert "python3-tk" in str(exc_info.value)
    finally:
        if saved is None or monkey_prev is None:
            sys.modules.pop("tkinter", None)
        else:
            sys.modules["tkinter"] = monkey_prev
