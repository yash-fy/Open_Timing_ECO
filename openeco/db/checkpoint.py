"""Binary snapshot persistence (.oedb) for DMSA workers and fast reload.

Layer: L0 (db)
Phase: P1
Blueprint: OECO-ARCH-001 Part IV-A — openeco/db/checkpoint.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Final

import numpy as np

from openeco.db.schema import (
    CANONICAL_UNITS,
    SCHEMA_VERSION,
    ConstraintStore,
    CSRList,
    DesignDB,
    GrowableArray,
    LibStore,
    NetlistStore,
    ParasiticStore,
    PhysicalStore,
    StringInterner,
    TimingGraph,
)

CHECKPOINT_FORMAT: Final[str] = "openeco.oedb"
SCHEMA_VER: Final[int] = SCHEMA_VERSION
_MANIFEST_NAME: Final[str] = "manifest.json"
_STRINGS_NAME: Final[str] = "strings.json"


class CheckpointError(RuntimeError):
    """Structured error raised on schema mismatch, corruption, or I/O failure."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _array_to_le_npy(arr: np.ndarray) -> bytes:
    """Serialize array as contiguous little-endian .npy bytes."""
    le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.byteorder not in ("<", "|") else arr.dtype
    le_arr = np.ascontiguousarray(arr, dtype=le_dtype)
    buf = io.BytesIO()
    np.save(buf, le_arr, allow_pickle=False)
    return buf.getvalue()


def _iter_store_fields(db: DesignDB) -> list[tuple[str, str, Any]]:
    """Return ordered (store_name, field_name, obj) tuples for all 6 stores."""
    stores = (
        ("lib", db.lib),
        ("netlist", db.netlist),
        ("constraints", db.constraints),
        ("parasitics", db.parasitics),
        ("physical", db.physical),
        ("timing", db.timing),
    )
    items: list[tuple[str, str, Any]] = []
    for store_name, store in stores:
        for field_name, value in vars(store).items():
            if isinstance(value, (GrowableArray, CSRList)):
                items.append((store_name, field_name, value))
    return items


def _collect_scalars(db: DesignDB) -> dict[str, Any]:
    """Collect scalar configuration/metadata fields across DesignDB."""
    return {
        "netlist.top_mod_id": int(db.netlist.top_mod_id),
        "constraints.derate_clk_early": float(db.constraints.derate_clk_early),
        "constraints.derate_clk_late": float(db.constraints.derate_clk_late),
        "constraints.derate_data_early": float(db.constraints.derate_data_early),
        "constraints.derate_data_late": float(db.constraints.derate_data_late),
        "constraints.drc_max_tran_data": float(db.constraints.drc_max_tran_data),
        "constraints.drc_max_tran_clk": float(db.constraints.drc_max_tran_clk),
        "constraints.drc_max_cap": float(db.constraints.drc_max_cap),
        "constraints.drc_max_fanout": float(db.constraints.drc_max_fanout),
        "physical.die_box": list(db.physical.die_box) if db.physical.die_box is not None else None,
        "physical.dbu_per_micron": float(db.physical.dbu_per_micron),
        "physical.spatial_tile_um": float(db.physical.spatial_tile_um),
        "physical.spatial_nx": int(db.physical.spatial_nx),
        "physical.spatial_ny": int(db.physical.spatial_ny),
    }


def _apply_scalars(db: DesignDB, scalars: dict[str, Any]) -> None:
    """Restore scalar fields from manifest."""
    db.netlist.top_mod_id = int(scalars["netlist.top_mod_id"])
    db.constraints.derate_clk_early = float(scalars["constraints.derate_clk_early"])
    db.constraints.derate_clk_late = float(scalars["constraints.derate_clk_late"])
    db.constraints.derate_data_early = float(scalars["constraints.derate_data_early"])
    db.constraints.derate_data_late = float(scalars["constraints.derate_data_late"])
    db.constraints.drc_max_tran_data = float(scalars["constraints.drc_max_tran_data"])
    db.constraints.drc_max_tran_clk = float(scalars["constraints.drc_max_tran_clk"])
    db.constraints.drc_max_cap = float(scalars["constraints.drc_max_cap"])
    db.constraints.drc_max_fanout = float(scalars["constraints.drc_max_fanout"])
    die_box = scalars["physical.die_box"]
    db.physical.die_box = tuple(float(v) for v in die_box) if die_box is not None else None
    db.physical.dbu_per_micron = float(scalars["physical.dbu_per_micron"])
    db.physical.spatial_tile_um = float(scalars["physical.spatial_tile_um"])
    db.physical.spatial_nx = int(scalars["physical.spatial_nx"])
    db.physical.spatial_ny = int(scalars["physical.spatial_ny"])


def save_checkpoint(db: DesignDB, path: str | os.PathLike[str]) -> str:
    """Atomically write DesignDB into a versioned .oedb zip archive.

    Returns the archive SHA-256 hex digest.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    arrays_meta: dict[str, dict[str, Any]] = {}
    payloads: list[tuple[str, bytes]] = []

    strings_blob = json.dumps(db.strings.to_list(), ensure_ascii=False).encode("utf-8")
    strings_sha = _sha256_bytes(strings_blob)
    payloads.append((_STRINGS_NAME, strings_blob))

    for store_name, field_name, obj in _iter_store_fields(db):
        if isinstance(obj, GrowableArray):
            entry_name = f"arrays/{store_name}.{field_name}.npy"
            blob = _array_to_le_npy(obj.data)
            arrays_meta[f"{store_name}.{field_name}"] = {
                "kind": "growable",
                "entry": entry_name,
                "dtype": obj.dtype.newbyteorder("<").str,
                "fill_value": _encode_fill(obj.fill_value),
                "size": int(obj.size),
                "sha256": _sha256_bytes(blob),
            }
            payloads.append((entry_name, blob))
        else:
            off_name = f"arrays/{store_name}.{field_name}.offsets.npy"
            dat_name = f"arrays/{store_name}.{field_name}.data.npy"
            off_blob = _array_to_le_npy(obj.offsets)
            dat_blob = _array_to_le_npy(obj.data)
            arrays_meta[f"{store_name}.{field_name}"] = {
                "kind": "csr",
                "offsets_entry": off_name,
                "data_entry": dat_name,
                "dtype": obj.dtype.newbyteorder("<").str,
                "num_rows": int(obj.num_rows),
                "num_items": int(obj.num_items),
                "offsets_sha256": _sha256_bytes(off_blob),
                "data_sha256": _sha256_bytes(dat_blob),
            }
            payloads.append((off_name, off_blob))
            payloads.append((dat_name, dat_blob))

    manifest = {
        "format": CHECKPOINT_FORMAT,
        "schema_version": SCHEMA_VER,
        "endianness": "little",
        "canonical_units": dict(CANONICAL_UNITS),
        "topology_sha256": db.topology_sha256(),
        "strings": {"entry": _STRINGS_NAME, "sha256": strings_sha, "count": len(db.strings)},
        "scalars": _collect_scalars(db),
        "arrays": arrays_meta,
    }
    manifest_blob = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=True).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(prefix=".oedb_tmp_", suffix=".oedb", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(_MANIFEST_NAME, manifest_blob)
            for entry_name, blob in payloads:
                zf.writestr(entry_name, blob)
        digest = _sha256_bytes(tmp_path.read_bytes())
        os.replace(tmp_path, dst)
        return digest
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _encode_fill(value: Any) -> int | float | str:
    py_val = value.item() if isinstance(value, np.generic) else value
    if isinstance(py_val, float) and np.isnan(py_val):
        return "__nan__"
    return py_val


def _decode_fill(value: Any) -> Any:
    if value == "__nan__":
        return np.nan
    return value


def _read_manifest_and_check_archive(zf: zipfile.ZipFile) -> dict[str, Any]:
    names = set(zf.namelist())
    if _MANIFEST_NAME not in names:
        raise CheckpointError("E_CKPT_CORRUPT", "Checkpoint archive missing manifest.json")
    try:
        manifest = json.loads(zf.read(_MANIFEST_NAME).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError("E_CKPT_CORRUPT", f"Corrupt manifest.json: {exc}") from exc

    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            "E_CKPT_SCHEMA",
            f"Unsupported checkpoint format: {manifest.get('format')!r}",
        )
    if manifest.get("schema_version") != SCHEMA_VER:
        raise CheckpointError(
            "E_CKPT_SCHEMA",
            f"Incompatible schema_version={manifest.get('schema_version')!r}, "
            f"expected {SCHEMA_VER}",
        )
    if manifest.get("endianness") != "little":
        raise CheckpointError(
            "E_CKPT_SCHEMA",
            f"Unsupported endianness: {manifest.get('endianness')!r}",
        )
    return manifest


def verify_digest(path: str | os.PathLike[str]) -> bool:
    """Verify SHA-256 integrity of every payload inside a .oedb checkpoint archive."""
    src = Path(path)
    if not src.is_file():
        return False
    try:
        with zipfile.ZipFile(src, mode="r") as zf:
            manifest = _read_manifest_and_check_archive(zf)
            s_meta = manifest["strings"]
            if _sha256_bytes(zf.read(s_meta["entry"])) != s_meta["sha256"]:
                return False
            for meta in manifest["arrays"].values():
                if meta["kind"] == "growable":
                    if _sha256_bytes(zf.read(meta["entry"])) != meta["sha256"]:
                        return False
                elif meta["kind"] == "csr":
                    if _sha256_bytes(zf.read(meta["offsets_entry"])) != meta["offsets_sha256"]:
                        return False
                    if _sha256_bytes(zf.read(meta["data_entry"])) != meta["data_sha256"]:
                        return False
                else:
                    return False
    except (zipfile.BadZipFile, KeyError, CheckpointError, OSError):
        return False
    return True


def load_checkpoint(path: str | os.PathLike[str], *, mmap: bool = True) -> DesignDB:
    """Load and verify a .oedb checkpoint archive into a fresh DesignDB.

    Raises CheckpointError loudly on schema mismatch or checksum corruption.
    The `mmap` flag is accepted per the frozen API contract; zip archives are
    verified in full and loaded via allow_pickle=False contiguous buffers.
    """
    _ = mmap
    src = Path(path)
    if not src.is_file():
        raise CheckpointError("E_CKPT_IO", f"Checkpoint file not found: {src}")

    try:
        zf = zipfile.ZipFile(src, mode="r")
    except zipfile.BadZipFile as exc:
        raise CheckpointError("E_CKPT_CORRUPT", f"Invalid zip archive {src}: {exc}") from exc

    with zf:
        try:
            manifest = _read_manifest_and_check_archive(zf)

            s_meta = manifest["strings"]
            strings_blob = zf.read(s_meta["entry"])
            if _sha256_bytes(strings_blob) != s_meta["sha256"]:
                raise CheckpointError("E_CKPT_CORRUPT", "SHA-256 mismatch on strings.json")
            names = json.loads(strings_blob.decode("utf-8"))

            db = DesignDB(
                strings=StringInterner.from_list(names),
                lib=LibStore(),
                netlist=NetlistStore(),
                constraints=ConstraintStore(),
                parasitics=ParasiticStore(),
                physical=PhysicalStore(),
                timing=TimingGraph(),
                canonical_units=dict(manifest.get("canonical_units", CANONICAL_UNITS)),
                schema_version=int(manifest["schema_version"]),
            )
            _apply_scalars(db, manifest["scalars"])

            store_map = {
                "lib": db.lib,
                "netlist": db.netlist,
                "constraints": db.constraints,
                "parasitics": db.parasitics,
                "physical": db.physical,
                "timing": db.timing,
            }

            for key, meta in manifest["arrays"].items():
                store_name, field_name = key.split(".", 1)
                store = store_map[store_name]
                if meta["kind"] == "growable":
                    blob = zf.read(meta["entry"])
                    if _sha256_bytes(blob) != meta["sha256"]:
                        raise CheckpointError(
                            "E_CKPT_CORRUPT", f"SHA-256 mismatch on array '{key}'"
                        )
                    arr = np.load(io.BytesIO(blob), allow_pickle=False)
                    ga = GrowableArray(arr.dtype, fill_value=_decode_fill(meta["fill_value"]))
                    ga.extend(arr)
                    setattr(store, field_name, ga)
                elif meta["kind"] == "csr":
                    off_blob = zf.read(meta["offsets_entry"])
                    dat_blob = zf.read(meta["data_entry"])
                    if _sha256_bytes(off_blob) != meta["offsets_sha256"]:
                        raise CheckpointError(
                            "E_CKPT_CORRUPT", f"SHA-256 mismatch on CSR offsets '{key}'"
                        )
                    if _sha256_bytes(dat_blob) != meta["data_sha256"]:
                        raise CheckpointError(
                            "E_CKPT_CORRUPT", f"SHA-256 mismatch on CSR data '{key}'"
                        )
                    off_arr = np.load(io.BytesIO(off_blob), allow_pickle=False)
                    dat_arr = np.load(io.BytesIO(dat_blob), allow_pickle=False)
                    setattr(store, field_name, CSRList.from_arrays(off_arr, dat_arr))
                else:
                    raise CheckpointError("E_CKPT_CORRUPT", f"Unknown entry kind for '{key}'")

            expected_topo = manifest.get("topology_sha256")
            actual_topo = db.topology_sha256()
            if expected_topo is not None and actual_topo != expected_topo:
                raise CheckpointError(
                    "E_CKPT_CORRUPT",
                    f"Topology digest mismatch: expected {expected_topo}, got {actual_topo}",
                )
            return db
        except (zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointError("E_CKPT_CORRUPT", f"Corrupt checkpoint {src}: {exc}") from exc


__all__ = [
    "CHECKPOINT_FORMAT",
    "SCHEMA_VER",
    "CheckpointError",
    "load_checkpoint",
    "save_checkpoint",
    "verify_digest",
]
