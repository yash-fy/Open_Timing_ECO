"""Unit tests for openeco.db.schema (OpenECO-DB core SoA contract)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openeco.db.schema import (
    CANONICAL_UNITS,
    DELAY_MAX_PS,
    DELAY_MIN_PS,
    INVALID_ID,
    SCHEMA_VERSION,
    ArcKind,
    CaseVal,
    CSRList,
    DesignDB,
    DiagSeverity,
    GrowableArray,
    InstFlags,
    Orient,
    PinDir,
    PinFlags,
    PlaceStatus,
    RcMode,
    StringInterner,
    UnitConverter,
    validate_invariants,
)


class TestStringInterner:
    def test_round_trip_100k_escaped_names(self) -> None:
        interner = StringInterner()
        names = [
            f"\\u_mac/add_unsigned_{i}/bus[{i % 80}] " if i % 3 == 0 else f"u_{i}/n_{i}"
            for i in range(100_000)
        ]
        ids = [interner.intern(name) for name in names]
        assert ids == list(range(100_000))
        assert len(interner) == 100_000
        # Idempotent re-interning returns exact same dense uint32 ID
        assert interner.intern(names[0]) == 0
        assert interner.intern(names[-1]) == 99_999
        # Verbatim lookup preserves backslashes, brackets, and trailing spaces
        for idx in (0, 1, 3, 42, 12_345, 99_999):
            assert interner.lookup(idx) == names[idx]
            assert interner.get(names[idx]) == idx
            assert interner.has(names[idx])
            assert names[idx] in interner

        assert interner.get("missing_net") == INVALID_ID
        assert not interner.has("missing_net")

    def test_from_list_and_error_guards(self) -> None:
        names = ["clk", "\\a[0]", "u_top/g1/Y"]
        interner = StringInterner.from_list(names)
        assert interner.to_list() == names
        with pytest.raises(IndexError):
            interner.lookup(3)
        with pytest.raises(ValueError):
            interner.lookup(INVALID_ID)
        with pytest.raises(OverflowError):
            interner.lookup(-1)
        with pytest.raises(TypeError):
            interner.intern(123)  # type: ignore[arg-type]


class TestUnitConverter:
    def test_time_conversions(self) -> None:
        assert UnitConverter.to_ps(1.0, "ns") == pytest.approx(1000.0)
        assert UnitConverter.to_ps(2.5, "ps") == pytest.approx(2.5)
        assert UnitConverter.to_ps(500.0, "fs") == pytest.approx(0.5)
        assert UnitConverter.to_ps(1.0, "us") == pytest.approx(1e6)
        assert UnitConverter.to_ps(1.0, "µs") == pytest.approx(1e6)
        assert UnitConverter.to_ps(1.0, "ns", scale=10.0) == pytest.approx(10_000.0)
        assert UnitConverter.to_ps(-50.0, "ps", check_delay_bounds=True) == pytest.approx(-50.0)
        with pytest.raises(ValueError):
            UnitConverter.to_ps(DELAY_MAX_PS + 1.0, "ps", check_delay_bounds=True)
        with pytest.raises(ValueError):
            UnitConverter.to_ps(DELAY_MIN_PS - 1.0, "ps", check_delay_bounds=True)

    def test_cap_res_voltage_power_length_area(self) -> None:
        assert UnitConverter.to_pf(1.0, "pF") == pytest.approx(1.0)
        assert UnitConverter.to_pf(25.0, "fF") == pytest.approx(0.025)
        assert UnitConverter.to_pf(0.0, "pF") == pytest.approx(0.0)
        assert UnitConverter.to_pf(2.0, "pf", scale=1.0) == pytest.approx(2.0)

        assert UnitConverter.to_kohm(1000.0, "ohm") == pytest.approx(1.0)
        assert UnitConverter.to_kohm(1000.0, "Ω") == pytest.approx(1.0)
        assert UnitConverter.to_kohm(1.5, "kohm") == pytest.approx(1.5)
        assert UnitConverter.to_kohm(2.0, "kΩ") == pytest.approx(2.0)
        # Case sensitivity: milli vs mega ohm
        assert UnitConverter.to_kohm(1000.0, "mohm") == pytest.approx(1e-3)
        assert UnitConverter.to_kohm(1.0, "Mohm") == pytest.approx(1e3)

        assert UnitConverter.to_v(1.2, "V") == pytest.approx(1.2)
        assert UnitConverter.to_v(800.0, "mV") == pytest.approx(0.8)

        assert UnitConverter.to_nw(1.0, "nW") == pytest.approx(1.0)
        assert UnitConverter.to_nw(2.0, "uW") == pytest.approx(2000.0)
        assert UnitConverter.to_nw(3.0, "µW") == pytest.approx(3000.0)
        assert UnitConverter.to_nw(1.5, "mW") == pytest.approx(1.5e6)
        assert UnitConverter.to_nw(100.0, "pW") == pytest.approx(0.1)

        assert UnitConverter.to_um(1000.0, "nm") == pytest.approx(1.0)
        assert UnitConverter.to_um(2.5, "µm") == pytest.approx(2.5)
        assert UnitConverter.dbu_to_um(2000, 1000) == pytest.approx(2.0)
        assert UnitConverter.dbu_to_um(1500, 2000) == pytest.approx(0.75)

        assert UnitConverter.to_um2(1.5, "um^2") == pytest.approx(1.5)
        assert UnitConverter.to_um2(1.5, "µm²") == pytest.approx(1.5)
        assert UnitConverter.to_um2(1e6, "nm2") == pytest.approx(1.0)

    def test_rejects_nan_inf_bool_negative_and_unknown_units(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, True, False):
            with pytest.raises(ValueError):
                UnitConverter.to_ps(bad, "ps")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            UnitConverter.to_pf(-0.01, "pF")
        with pytest.raises(ValueError):
            UnitConverter.to_kohm(-1.0, "kohm")
        with pytest.raises(ValueError):
            UnitConverter.to_v(0.0, "V")
        with pytest.raises(ValueError):
            UnitConverter.to_v(-1.0, "V")
        with pytest.raises(ValueError):
            UnitConverter.to_nw(-5.0, "nW")
        with pytest.raises(ValueError):
            UnitConverter.to_um2(-1.0, "um^2")
        with pytest.raises(ValueError):
            UnitConverter.dbu_to_um(100, 0)
        with pytest.raises(ValueError):
            UnitConverter.to_ps(1.0, "lightyears")
        with pytest.raises(ValueError):
            UnitConverter.to_ps(1.0, "ns", scale=0.0)


class TestGrowableArray:
    def test_growth_extend_resize_and_rollback_cursor(self) -> None:
        arr = GrowableArray(np.uint32, fill_value=INVALID_ID, min_capacity=4)
        assert len(arr) == 0
        assert arr.capacity == 0

        for i in range(5):
            assert arr.append(i * 10) == i
        # 0 -> 4 -> ceil(4 * 1.5) = 6
        assert arr.capacity >= 6
        assert arr.data.dtype == np.uint32
        assert arr.data.flags.c_contiguous
        np.testing.assert_array_equal(arr.data, [0, 10, 20, 30, 40])

        span = arr.extend([50, 60, 70])
        assert span == (5, 8)
        assert arr.pop() == 70
        assert len(arr) == 7

        arr.resize(9)
        assert arr[7] == INVALID_ID
        assert arr[8] == INVALID_ID

        snap = arr.snapshot()
        arr.set_size(3)
        np.testing.assert_array_equal(arr.data, [0, 10, 20])
        arr.set_size(9)
        np.testing.assert_array_equal(arr.data, snap)

    def test_overflow_guard(self) -> None:
        arr = GrowableArray(np.uint32, max_size=3)
        arr.extend([1, 2, 3])
        with pytest.raises(OverflowError):
            arr.append(4)
        with pytest.raises(OverflowError):
            arr.reserve(4)


class TestCSRList:
    def test_insert_iterate_and_from_arrays(self) -> None:
        rows = [[1, 2, 3], [], [4], [5, 6]]
        csr = CSRList.from_rows(rows, dtype=np.uint32)
        assert csr.num_rows == 4
        assert csr.num_items == 6
        assert csr.to_rows() == rows
        assert csr.row_range(0) == (0, 3)
        assert csr.row_len(1) == 0
        np.testing.assert_array_equal(csr.row(3), [5, 6])
        assert csr.validate("test_csr") == []

        csr.replace_row_inplace(3, [9, 8])
        assert csr.to_rows()[3] == [9, 8]
        with pytest.raises(ValueError):
            csr.replace_row_inplace(3, [9])

        csr.append_empty_rows(2)
        assert csr.num_rows == 6
        assert csr.to_rows()[-2:] == [[], []]

        rebuilt = CSRList.from_arrays(csr.offsets, csr.data)
        np.testing.assert_array_equal(rebuilt.offsets, csr.offsets)
        np.testing.assert_array_equal(rebuilt.data, csr.data)

    def test_rejects_malformed_csr_arrays(self) -> None:
        with pytest.raises(ValueError):
            CSRList.from_arrays(np.array([1, 2], dtype=np.uint32), np.array([10], dtype=np.uint32))
        with pytest.raises(ValueError):
            CSRList.from_arrays(
                np.array([0, 2, 1], dtype=np.uint32), np.array([10], dtype=np.uint32)
            )
        with pytest.raises(ValueError):
            CSRList.from_arrays(
                np.array([0, 3], dtype=np.uint32), np.array([10, 20], dtype=np.uint32)
            )


def _build_synthetic_5_gate_db() -> DesignDB:
    """Build a valid synthetic 5-gate netlist spanning all 6 OpenECO-DB stores."""
    db = DesignDB()
    s = db.strings

    # Library with 1 INV cell (separate rise/fall caps) and 1 DFF cell
    lib_id = db.lib.add_lib(
        s.intern("synth_slow"),
        slew_thresh_lo=0.1,
        slew_thresh_hi=0.9,
        nom_voltage=UnitConverter.to_v(1.2, "V"),
    )
    inv_cid = db.lib.add_cell(
        s.intern("INVX1"),
        lib_id=lib_id,
        area=UnitConverter.to_um2(1.2, "um^2"),
        leakage=UnitConverter.to_nw(2.5, "nW"),
    )
    inv_a = db.lib.add_pin(
        inv_cid,
        s.intern("A"),
        direction=PinDir.INPUT,
        cap_rise=UnitConverter.to_pf(1.2, "fF"),
        cap_fall=UnitConverter.to_pf(1.4, "fF"),
    )
    inv_y = db.lib.add_pin(inv_cid, s.intern("Y"), direction=PinDir.OUTPUT)
    db.lib.cell_pin_csr = CSRList.from_rows([[inv_a, inv_y]], dtype=np.uint32)

    top_id = db.netlist.add_module(s.intern("top"))
    db.netlist.top_mod_id = top_id

    # 5 chained inverters: g0 -> g1 -> g2 -> g3 -> g4
    in_pins: list[int] = []
    out_pins: list[int] = []
    inst_ids: list[int] = []
    inst_pin_rows: list[list[int]] = []
    for i in range(5):
        iid = db.netlist.add_inst(
            s.intern(f"g{i}"),
            lib_cell_id=inv_cid,
            mod_id=top_id,
            flags=InstFlags.DONT_TOUCH if i == 4 else InstFlags.NONE,
        )
        pin_a = db.netlist.add_pin(
            s.intern(f"g{i}/A"),
            inst_id=iid,
            lib_pin_id=inv_a,
            direction=PinDir.INPUT,
        )
        pin_y = db.netlist.add_pin(
            s.intern(f"g{i}/Y"),
            inst_id=iid,
            lib_pin_id=inv_y,
            direction=PinDir.OUTPUT,
            flags=PinFlags.NONE,
        )
        inst_pin_rows.append([pin_a, pin_y])
        in_pins.append(pin_a)
        out_pins.append(pin_y)
        inst_ids.append(iid)

    db.netlist.inst_pin_csr = CSRList.from_rows(inst_pin_rows, dtype=np.uint32)
    db.netlist.mod_inst_csr = CSRList.from_rows([inst_ids], dtype=np.uint32)

    # Connect nets n0..n3 between g[i]/Y and g[i+1]/A with simple RC records
    for i in range(4):
        nid = db.netlist.add_net(
            s.intern(f"n{i}"),
            drv_pin_id=out_pins[i],
            load_pin_ids=[in_pins[i + 1]],
        )
        db.netlist.pin_net_id[out_pins[i]] = nid
        db.netlist.pin_net_id[in_pins[i + 1]] = nid

        rc_nid = db.parasitics.net_rc_mode.append(RcMode.SPEF)
        node0 = db.parasitics.node_rc_net_id.append(rc_nid)
        db.parasitics.node_pin_id.append(out_pins[i])
        db.parasitics.node_gcap.append(UnitConverter.to_pf(0.5, "fF"))
        node1 = db.parasitics.node_rc_net_id.append(rc_nid)
        db.parasitics.node_pin_id.append(in_pins[i + 1])
        db.parasitics.node_gcap.append(UnitConverter.to_pf(0.5, "fF"))
        res0 = db.parasitics.res_u.append(node0)
        db.parasitics.res_v.append(node1)
        db.parasitics.res_kohm.append(UnitConverter.to_kohm(50.0, "ohm"))

        db.parasitics.net_node_csr.append_row([node0, node1])
        db.parasitics.net_res_csr.append_row([res0])
        db.parasitics.net_ccap_csr.append_row([])
        db.parasitics.pi_c1.append(0.0005)
        db.parasitics.pi_r.append(0.05)
        db.parasitics.pi_c2.append(0.0005)
        db.parasitics.total_cap.append(0.001)
        db.parasitics.overlay_gen_id.append(0)
        db.parasitics.rc_dirty_bit.append(0)
        db.parasitics.rc_alive.append(1)

        db.netlist.net_rc_net_id[nid] = rc_nid
        db.netlist.pin_rc_node_id[out_pins[i]] = node0
        db.netlist.pin_rc_node_id[in_pins[i + 1]] = node1

    # Physical placement inside die_box (0, 0, 100, 100) um
    db.physical.die_box = (0.0, 0.0, 100.0, 100.0)
    for i, iid in enumerate(inst_ids):
        pid = db.physical.inst_id.append(iid)
        db.physical.inst_x.append(10.0 * (i + 1))
        db.physical.inst_y.append(20.0)
        db.physical.inst_orient.append(Orient.N)
        db.physical.inst_status.append(PlaceStatus.PLACED)
        db.physical.inst_row_id.append(INVALID_ID)
        db.physical.inst_site_offset.append(INVALID_ID)
        db.physical.inst_alive.append(1)
        db.netlist.inst_phy_id[iid] = pid

    # Constraints (case_val array aligned with pins)
    db.constraints.case_val.resize(db.netlist.num_pins, CaseVal.UNSET)
    db.constraints.ideal_net_mask.resize(db.netlist.num_nets, 0)

    # Minimal timing graph vertices & net arcs
    for p in (out_pins[0], in_pins[1]):
        db.timing.v_pin_id.append(p)
        db.timing.v_is_fall.append(0)
        db.timing.v_level.append(0 if p == out_pins[0] else 1)
        db.timing.at_max.append(0.0)
        db.timing.at_min.append(0.0)
        db.timing.rt_max.append(1000.0)
        db.timing.rt_min.append(0.0)
        db.timing.slew_max.append(20.0)
        db.timing.slew_min.append(15.0)
        db.timing.ceff.append(0.001)
        db.timing.crpr_parent.append(INVALID_ID)
        db.timing.exc_tag.append(0)
        db.timing.dirty.append(0)
    db.timing.arc_u.append(0)
    db.timing.arc_v.append(1)
    db.timing.arc_kind.append(ArcKind.NET)
    db.timing.arc_d_min.append(5.0)
    db.timing.arc_d_max.append(6.0)
    db.timing.arc_delta_si.append(0.0)
    db.timing.arc_cut_loop_mask.append(0)
    db.timing.arc_exc_tag.append(0)
    db.timing.arc_alive.append(1)

    return db


class TestDesignDBAndInvariants:
    def test_empty_db_invariants_and_defaults(self) -> None:
        db = DesignDB()
        assert db.schema_version == SCHEMA_VERSION
        assert db.canonical_units == CANONICAL_UNITS
        assert db.validate() == []
        assert validate_invariants(db) == []
        assert len(db.topology_sha256()) == 64

    def test_synthetic_5_gate_netlist_valid_and_hash_changes_on_mutation(self) -> None:
        db = _build_synthetic_5_gate_db()
        assert db.netlist.num_insts == 5
        assert db.netlist.num_pins == 10
        assert db.netlist.num_nets == 4
        assert db.validate() == []

        # Separate rise vs fall cap preserved
        assert db.lib.pin_cap_rise[0] == pytest.approx(0.0012)
        assert db.lib.pin_cap_fall[0] == pytest.approx(0.0014)

        h0 = db.topology_sha256()
        # Tombstoning keeps IDs intact and changes topology digest
        db.netlist.tombstone_inst(4)
        assert db.netlist.num_insts == 5
        assert db.netlist.live_inst_count == 4
        assert db.topology_sha256() != h0

        # Tombstoning an instance without tombstoning its alive pins triggers E_INV_TOMBSTONED_REF
        diags = db.validate()
        assert any(d.code == "E_INV_TOMBSTONED_REF" for d in diags)
        for pid in db.netlist.inst_pin_csr.row(4):
            db.netlist.tombstone_pin(int(pid))
        # Alive net[3] still references tombstoned load pin g4/A (pin 8)
        diags_net = db.validate()
        assert any(
            d.code == "E_INV_TOMBSTONED_REF" and d.entity_kind == "netlist.nets"
            for d in diags_net
        )
        db.netlist.tombstone_net(3)
        assert db.validate() == []

    def test_invariant_checker_detects_corruptions(self) -> None:
        db = _build_synthetic_5_gate_db()

        # Bad ID bound
        db.netlist.inst_lib_cell_id[0] = 999
        codes = {d.code for d in db.validate() if d.severity == DiagSeverity.ERROR}
        assert "E_INV_ID_RANGE" in codes

        # Negative cap
        db = _build_synthetic_5_gate_db()
        db.lib.pin_cap_rise[0] = -0.1
        assert any(d.code == "E_INV_NUMERIC" for d in db.validate())

        # Out-of-die placement
        db = _build_synthetic_5_gate_db()
        db.physical.inst_x[0] = 150.0
        assert any(d.code == "E_INV_DIE_BOX" for d in db.validate())

        # Bad case_val
        db = _build_synthetic_5_gate_db()
        db.constraints.case_val[0] = 2
        assert any(d.code == "E_INV_FLAG_VALUE" for d in db.validate())

        # Delay bound violation
        db = _build_synthetic_5_gate_db()
        db.timing.arc_d_max[0] = 1e9
        assert any(d.code == "E_INV_DELAY_BOUND" for d in db.validate())

        # SoA array length mismatch
        db = _build_synthetic_5_gate_db()
        db.netlist.inst_alive.append(1)
        assert any(d.code == "E_INV_ARRAY_LEN" for d in db.validate())
