"""Unit tests for Phase 1 DB modules: binding, mim_tracker, and checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openeco.db.binding import link_design, normalize_name
from openeco.db.checkpoint import (
    CheckpointError,
    load_checkpoint,
    save_checkpoint,
    verify_digest,
)
from openeco.db.mim_tracker import (
    MimPolicy,
    build_mim_groups,
    can_modify_mim,
    get_mim_siblings,
    record_uniquify,
    verify_mim_consistency,
)
from openeco.db.schema import (
    INVALID_ID,
    DesignDB,
    InstFlags,
    PinDir,
    PinFlags,
    PlaceStatus,
    UnitConverter,
)


def _make_sample_db() -> DesignDB:
    db = DesignDB()
    s = db.strings
    lib_id = db.lib.add_lib(s.intern("std"), nom_voltage=1.2)
    inv_cid = db.lib.add_cell(s.intern("INVX1"), lib_id=lib_id, area=2.0, leakage=3.5)
    inv_a = db.lib.add_pin(
        inv_cid, s.intern("A"), direction=PinDir.INPUT, cap_rise=0.001, cap_fall=0.0012
    )
    inv_y = db.lib.add_pin(inv_cid, s.intern("Y"), direction=PinDir.OUTPUT)
    db.lib.cell_pin_csr.append_row([])  # replaced below
    from openeco.db.schema import CSRList

    db.lib.cell_pin_csr = CSRList.from_rows([[inv_a, inv_y]], dtype=np.uint32)

    top_id = db.netlist.add_module(s.intern("top"))
    db.netlist.top_mod_id = top_id
    i0 = db.netlist.add_inst(s.intern("g0"), lib_cell_id=inv_cid, mod_id=top_id)
    i1 = db.netlist.add_inst(s.intern("g1"), lib_cell_id=inv_cid, mod_id=top_id)
    bb = db.netlist.add_inst(s.intern("u_sram"), mod_id=top_id)  # unresolved master -> blackbox

    p0a = db.netlist.add_pin(s.intern("g0/A"), inst_id=i0, direction=PinDir.UNKNOWN)
    p0y = db.netlist.add_pin(s.intern("g0/Y"), inst_id=i0, direction=PinDir.OUTPUT)
    p1a = db.netlist.add_pin(s.intern("g1/A"), inst_id=i1, direction=PinDir.INPUT)
    p1y = db.netlist.add_pin(s.intern("g1/Y"), inst_id=i1, direction=PinDir.OUTPUT)
    pbb = db.netlist.add_pin(s.intern("u_sram/Q"), inst_id=bb, direction=PinDir.OUTPUT)

    db.netlist.inst_pin_csr = CSRList.from_rows(
        [[p0a, p0y], [p1a, p1y], [pbb]], dtype=np.uint32
    )
    n_in = db.netlist.add_net(s.intern("n_in"))
    n_mid = db.netlist.add_net(s.intern("n_mid"))
    n_out = db.netlist.add_net(s.intern("n_out"))
    port_in = db.netlist.add_pin(
        s.intern("in"), net_id=n_in, direction=PinDir.INPUT, flags=PinFlags.PORT
    )
    db.netlist.pin_net_id[p0a] = n_in
    db.netlist.pin_net_id[p0y] = n_mid
    db.netlist.pin_net_id[p1a] = n_mid
    db.netlist.pin_net_id[p1y] = n_out
    _ = port_in

    # LEF macro with 10% area mismatch vs Liberty to trigger W_AREA_MISMATCH
    db.physical.macro_name_str.append(s.intern("INVX1"))
    db.physical.macro_w.append(2.2)
    db.physical.macro_h.append(1.0)
    db.physical.macro_sym.append(1)
    db.physical.macro_obs_csr = CSRList.from_rows([[]], dtype=np.float64)
    db.physical.die_box = (0.0, 0.0, 50.0, 50.0)
    db.physical.inst_id.append(i0)
    db.physical.inst_x.append(5.0)
    db.physical.inst_y.append(10.0)
    db.physical.inst_orient.append(0)
    db.physical.inst_status.append(PlaceStatus.PLACED)
    db.physical.inst_row_id.append(INVALID_ID)
    db.physical.inst_site_offset.append(INVALID_ID)
    db.physical.inst_alive.append(1)
    return db


def test_binding_links_pins_blackboxes_and_checks_area() -> None:
    db = _make_sample_db()
    rpt = link_design(db)
    assert rpt.bound_insts == 2
    assert rpt.blackbox_insts == 1
    assert rpt.floating_pins == 1
    assert rpt.bound_def_insts == 1
    assert db.netlist.pin_dir[0] == PinDir.INPUT  # inferred from LibStore
    assert int(db.netlist.inst_flags[2]) & int(InstFlags.MACRO)
    assert int(db.netlist.pin_flags[4]) & int(PinFlags.BLACKBOX)
    codes = {d.code for d in rpt.diags}
    assert "W_BLACKBOX_MACRO" in codes
    assert "W_FLOATING_PIN" in codes
    assert "W_AREA_MISMATCH" in codes
    assert db.validate() == []

    # Delimiter normalization helper
    assert normalize_name(r"\a<0> ") == "a[0]"
    assert normalize_name("u.g1", divider=".") == "u/g1"


def test_mim_nested_forbid_replicate_and_uniquify() -> None:
    db = DesignDB()
    s = db.strings
    top = db.netlist.add_module(s.intern("top"))
    blk = db.netlist.add_module(s.intern("blk"))
    leaf = db.netlist.add_module(s.intern("leaf"))
    db.netlist.top_mod_id = top

    b0 = db.netlist.add_inst(s.intern("b0"), mod_id=top, master_mod_id=blk)
    b1 = db.netlist.add_inst(s.intern("b1"), mod_id=top, master_mod_id=blk)
    a0 = db.netlist.add_inst(
        s.intern("b0/a0"), mod_id=blk, master_mod_id=leaf, hier_parent_id=b0
    )
    a1 = db.netlist.add_inst(
        s.intern("b0/a1"), mod_id=blk, master_mod_id=leaf, hier_parent_id=b0
    )
    a2 = db.netlist.add_inst(
        s.intern("b1/a0"), mod_id=blk, master_mod_id=leaf, hier_parent_id=b1
    )
    a3 = db.netlist.add_inst(
        s.intern("b1/a1"), mod_id=blk, master_mod_id=leaf, hier_parent_id=b1
    )
    _ = (a0, a1, a2, a3)

    rpt = build_mim_groups(db)
    assert rpt.num_groups == 2
    assert rpt.num_mim_instances == 6
    assert verify_mim_consistency(db) == []

    sibs = get_mim_siblings(b0, db)
    np.testing.assert_array_equal(sibs, [b0, b1])

    dec_forbid = can_modify_mim(b0, MimPolicy.FORBID, db)
    assert not dec_forbid.allowed
    assert dec_forbid.reason_code == "W_MIM_BLOCKED"

    dec_rep = can_modify_mim(b0, MimPolicy.REPLICATE, db)
    assert dec_rep.allowed and dec_rep.requires_replicate
    np.testing.assert_array_equal(dec_rep.siblings, [b0, b1])

    dec_uniq = can_modify_mim(b0, MimPolicy.UNIQUIFY, db)
    assert dec_uniq.allowed and dec_uniq.requires_uniquify

    new_mod_id, umap = record_uniquify(blk, b0, db)
    assert new_mod_id != blk
    assert umap[blk] == [new_mod_id]
    assert int(db.netlist.inst_mim_grp_id[b0]) == INVALID_ID
    assert int(db.netlist.inst_mim_grp_id[b1]) == INVALID_ID
    assert verify_mim_consistency(db) == []
    assert db.validate() == []


def test_checkpoint_round_trip_and_corruption_detection(tmp_path: Path) -> None:
    db = _make_sample_db()
    link_design(db)
    # Include NaN field explicitly to prove equal_nan bit-exact reload.
    db.lib.lib_nom_temp.append(float("nan"))
    db.lib.lib_name_str.append(db.strings.intern("extra"))
    db.lib.lib_slew_thresh_lo.append(0.2)
    db.lib.lib_slew_thresh_hi.append(0.8)
    db.lib.lib_slew_derate.append(1.0)
    db.lib.lib_nom_voltage.append(UnitConverter.to_v(0.7, "V"))
    db.lib.lib_nom_process.append(1.0)

    ckpt_path = tmp_path / "design.oedb"
    digest = save_checkpoint(db, ckpt_path)
    assert len(digest) == 64
    assert verify_digest(ckpt_path) is True

    reloaded = load_checkpoint(ckpt_path, mmap=True)
    assert reloaded.topology_sha256() == db.topology_sha256()
    assert reloaded.strings.to_list() == db.strings.to_list()
    assert np.array_equal(
        reloaded.lib.lib_nom_temp.data, db.lib.lib_nom_temp.data, equal_nan=True
    )
    assert np.array_equal(
        reloaded.netlist.net_loads_csr.offsets, db.netlist.net_loads_csr.offsets
    )
    assert np.array_equal(reloaded.netlist.net_loads_csr.data, db.netlist.net_loads_csr.data)
    assert reloaded.physical.die_box == db.physical.die_box
    assert reloaded.validate() == []

    # Flip one byte inside the stored strings.json payload -> must fail loudly.
    raw = bytearray(ckpt_path.read_bytes())
    marker = raw.find(b"INVX1")
    assert marker > 0
    raw[marker] ^= 0x01
    corrupt_path = tmp_path / "corrupt.oedb"
    corrupt_path.write_bytes(bytes(raw))
    assert verify_digest(corrupt_path) is False
    with pytest.raises(CheckpointError) as exc_info:
        load_checkpoint(corrupt_path)
    assert exc_info.value.code == "E_CKPT_CORRUPT"
