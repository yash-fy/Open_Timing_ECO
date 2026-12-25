"""Hierarchy and multiply-instantiated module (MIM) guard.

Layer: L0 (db)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-A — openeco/db/mim_tracker.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from openeco.db.schema import INVALID_ID, DesignDB, Diag, DiagSeverity, InstId, ModuleId


class MimPolicy(StrEnum):
    """Policy governing edits to instances belonging to a MIM group."""

    FORBID = "FORBID"
    REPLICATE = "REPLICATE"
    UNIQUIFY = "UNIQUIFY"


@dataclass(frozen=True)
class MimDecision:
    """Outcome of checking whether an instance may be modified under policy."""

    allowed: bool
    policy: MimPolicy
    reason_code: str
    message: str
    siblings: np.ndarray
    requires_uniquify: bool = False
    requires_replicate: bool = False


@dataclass
class MimReport:
    """Summary returned by build_mim_groups()."""

    num_groups: int = 0
    num_mim_instances: int = 0
    group_to_mod: dict[int, ModuleId] = field(default_factory=dict)
    group_to_insts: dict[int, list[InstId]] = field(default_factory=dict)
    uniquified_map: dict[ModuleId, list[ModuleId]] = field(default_factory=dict)
    diags: list[Diag] = field(default_factory=list)


def _alive_instances_by_master_mod(db: DesignDB) -> dict[ModuleId, list[InstId]]:
    nl = db.netlist
    groups: dict[ModuleId, list[InstId]] = {}
    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        master_mod = int(nl.inst_master_mod_id[iid])
        if master_mod == INVALID_ID:
            continue
        groups.setdefault(master_mod, []).append(iid)
    return groups


def build_mim_groups(db: DesignDB) -> MimReport:
    """Assign dense inst_mim_grp_id values for all multiply-instantiated modules.

    Also covers nested MIMs: both inner and outer hierarchical instances that
    share a master module ID with at least one other live instance receive a
    group ID. Singletons receive INVALID_ID.
    """
    nl = db.netlist
    report = MimReport()

    # Reset existing group IDs deterministically.
    if nl.num_insts > 0:
        nl.inst_mim_grp_id.data[:] = np.uint32(INVALID_ID)

    by_master = _alive_instances_by_master_mod(db)
    next_gid = 0
    for master_mod in sorted(by_master):
        insts = by_master[master_mod]
        if len(insts) < 2:
            continue
        # Only group if master module exists and is alive.
        if master_mod >= nl.num_mods or int(nl.mod_alive[master_mod]) == 0:
            report.diags.append(
                Diag(
                    code="W_MIM_INVALID_MASTER",
                    severity=DiagSeverity.WARNING,
                    message=(
                        f"Instances {insts} reference invalid/dead master module {master_mod}"
                    ),
                    entity_kind="netlist.modules",
                    entity_id=master_mod,
                )
            )
            continue
        for iid in insts:
            nl.inst_mim_grp_id[iid] = next_gid
        report.group_to_mod[next_gid] = master_mod
        report.group_to_insts[next_gid] = list(insts)
        report.num_mim_instances += len(insts)
        next_gid += 1

    report.num_groups = next_gid
    return report


def get_mim_siblings(inst_id: InstId, db: DesignDB) -> np.ndarray:
    """Return sorted uint32 array of live sibling instances in the same MIM group.

    If inst_id is a singleton (mim_group_id == INVALID_ID), returns array([inst_id]).
    """
    nl = db.netlist
    if inst_id < 0 or inst_id >= nl.num_insts:
        raise IndexError(f"inst_id={inst_id} out of range [0, {nl.num_insts})")
    gid = int(nl.inst_mim_grp_id[inst_id])
    if gid == INVALID_ID:
        return np.array([inst_id], dtype=np.uint32)
    mask = (nl.inst_alive.data == 1) & (nl.inst_mim_grp_id.data == np.uint32(gid))
    return np.nonzero(mask)[0].astype(np.uint32)


def can_modify_mim(inst_id: InstId, policy: MimPolicy | str, db: DesignDB) -> MimDecision:
    """Check whether inst_id may be edited under the active MimPolicy."""
    pol = MimPolicy(policy)
    siblings = get_mim_siblings(inst_id, db)
    if siblings.size <= 1:
        return MimDecision(
            allowed=True,
            policy=pol,
            reason_code="OK_SINGLETON",
            message=f"Instance {inst_id} is not in a MIM group.",
            siblings=siblings,
        )

    if pol == MimPolicy.FORBID:
        return MimDecision(
            allowed=False,
            policy=pol,
            reason_code="W_MIM_BLOCKED",
            message=(
                f"Instance {inst_id} belongs to MIM group "
                f"{int(db.netlist.inst_mim_grp_id[inst_id])}"
                f" with {int(siblings.size)} instances; policy=FORBID blocks edit."
            ),
            siblings=siblings,
        )
    if pol == MimPolicy.REPLICATE:
        return MimDecision(
            allowed=True,
            policy=pol,
            reason_code="OK_MIM_REPLICATE",
            message=(
                f"Edit on instance {inst_id} must be replicated across "
                f"{int(siblings.size)} MIM siblings."
            ),
            siblings=siblings,
            requires_replicate=True,
        )
    return MimDecision(
        allowed=True,
        policy=pol,
        reason_code="OK_MIM_UNIQUIFY",
        message=f"Instance {inst_id} must be uniquified before mutation.",
        siblings=siblings,
        requires_uniquify=True,
    )


def _unique_module_name(base_name: str, db: DesignDB) -> str:
    """Generate a collision-free uniquified module name."""
    suffix = 1
    while True:
        candidate = f"{base_name}_oeco_u{suffix}"
        if not db.strings.has(candidate):
            return candidate
        suffix += 1


def record_uniquify(
    mod_id: ModuleId,
    inst_id: InstId,
    db: DesignDB,
    *,
    uniquified_map: dict[ModuleId, list[ModuleId]] | None = None,
) -> tuple[ModuleId, dict[ModuleId, list[ModuleId]]]:
    """Clone mod_id exclusively for inst_id and update MIM group assignments.

    Returns (new_mod_id, updated_uniquified_map).
    """
    nl = db.netlist
    if mod_id < 0 or mod_id >= nl.num_mods:
        raise IndexError(f"mod_id={mod_id} out of range [0, {nl.num_mods})")
    if inst_id < 0 or inst_id >= nl.num_insts:
        raise IndexError(f"inst_id={inst_id} out of range [0, {nl.num_insts})")
    if int(nl.inst_master_mod_id[inst_id]) != mod_id:
        raise ValueError(
            f"inst_id={inst_id} master_mod_id={int(nl.inst_master_mod_id[inst_id])} "
            f"does not match mod_id={mod_id}"
        )

    base_name = db.strings.lookup(int(nl.mod_name_str[mod_id]))
    new_name = _unique_module_name(base_name, db)
    new_name_id = db.strings.intern(new_name)

    orig_insts = nl.mod_inst_csr.row(mod_id).copy()
    orig_ports = nl.mod_port_pin_csr.row(mod_id).copy()
    new_mod_id = nl.add_module(new_name_id, inst_ids=orig_insts, port_pin_ids=orig_ports)

    nl.inst_master_mod_id[inst_id] = new_mod_id
    # Recompute MIM groups so inst_id becomes a singleton and remaining old
    # siblings drop their group ID if only one remains.
    build_mim_groups(db)

    umap = {} if uniquified_map is None else uniquified_map
    umap.setdefault(mod_id, []).append(new_mod_id)
    return new_mod_id, umap


def verify_mim_consistency(db: DesignDB) -> list[Diag]:
    """Verify MIM group assignments agree with live master module IDs."""
    nl = db.netlist
    diags: list[Diag] = []
    seen_group_master: dict[int, int] = {}
    group_counts: dict[int, int] = {}

    for iid in range(nl.num_insts):
        if int(nl.inst_alive[iid]) == 0:
            continue
        gid = int(nl.inst_mim_grp_id[iid])
        if gid == INVALID_ID:
            continue
        master = int(nl.inst_master_mod_id[iid])
        if master == INVALID_ID:
            diags.append(
                Diag(
                    code="E_MIM_INCONSISTENT",
                    severity=DiagSeverity.ERROR,
                    message=f"Instance {iid} has mim_grp_id={gid} but INVALID_ID master module",
                    entity_kind="netlist.insts",
                    entity_id=iid,
                )
            )
            continue
        prev = seen_group_master.get(gid)
        if prev is None:
            seen_group_master[gid] = master
        elif prev != master:
            diags.append(
                Diag(
                    code="E_MIM_INCONSISTENT",
                    severity=DiagSeverity.ERROR,
                    message=(
                        f"MIM group {gid} maps to conflicting masters {prev} and {master} "
                        f"(inst {iid})"
                    ),
                    entity_kind="netlist.insts",
                    entity_id=iid,
                )
            )
        group_counts[gid] = group_counts.get(gid, 0) + 1

    for gid, count in sorted(group_counts.items()):
        if count < 2:
            diags.append(
                Diag(
                    code="W_MIM_STALE_GROUP",
                    severity=DiagSeverity.WARNING,
                    message=f"MIM group {gid} contains only {count} alive instance(s)",
                    entity_kind="netlist.insts",
                    entity_id=gid,
                )
            )
    return diags


__all__ = [
    "MimDecision",
    "MimPolicy",
    "MimReport",
    "build_mim_groups",
    "can_modify_mim",
    "get_mim_siblings",
    "record_uniquify",
    "verify_mim_consistency",
]
