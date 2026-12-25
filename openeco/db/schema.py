"""Core OpenECO-DB Structure-of-Arrays (SoA) schema, IDs, units, and invariants.

Layer: L0 (db)
Phase: P0
Blueprint: OECO-ARCH-001 Part II & Part IV-A — openeco/db/schema.py

Design guarantees:
- Standard library + NumPy only (zero upward or external EDA dependencies).
- Dense uint32 IDs with INVALID_ID = 0xFFFFFFFF; never compacted mid-run.
- Deletions use tombstone alive flags (0 = dead, 1 = alive) for UndoJournal stability.
- One canonical internal unit system: ps, pF, kOhm, V, nW, um, um^2.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag, StrEnum
from typing import Any, Final

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Typed ID Aliases
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[int] = 1
INVALID_ID: Final[int] = 0xFFFFFFFF
INVALID_ID_U32: Final[np.uint32] = np.uint32(INVALID_ID)
DEFAULT_GROWTH_FACTOR: Final[float] = 1.5
DEFAULT_MIN_CAPACITY: Final[int] = 16

DELAY_MIN_PS: Final[float] = -1e4
DELAY_MAX_PS: Final[float] = 1e8

CANONICAL_UNITS: Final[dict[str, str]] = {
    "time": "ps",
    "delay": "ps",
    "slew": "ps",
    "capacitance": "pF",
    "resistance": "kOhm",
    "voltage": "V",
    "power": "nW",
    "length": "um",
    "area": "um^2",
}

type InstId = int
type PinId = int
type NetId = int
type ModuleId = int
type LibId = int
type LibCellId = int
type LibPinId = int
type LibArcId = int
type LutId = int
type FamilyId = int
type MimGroupId = int
type RcNetId = int
type RcNodeId = int
type ClkId = int
type ExcId = int
type RowId = int
type MacroId = int
type SiteId = int
type PhyId = int
type VertexId = int
type TimingArcId = int
type StrId = int


# ---------------------------------------------------------------------------
# Enums & Bitflags
# ---------------------------------------------------------------------------


class InstFlags(IntFlag):
    """Per-instance bitflags (stored as uint32)."""

    NONE = 0
    SEQ = 1 << 0
    MACRO = 1 << 1
    DONT_TOUCH = 1 << 2
    SPARE = 1 << 3
    CLOCK_GATE = 1 << 4
    LATCH = 1 << 5
    TIE = 1 << 6
    FIXED = 1 << 7


class PinDir(IntEnum):
    """Pin electrical direction (stored as uint8)."""

    UNKNOWN = 0
    INPUT = 1
    OUTPUT = 2
    INOUT = 3
    INTERNAL = 4


class PinFlags(IntFlag):
    """Per-pin bitflags (stored as uint32)."""

    NONE = 0
    PORT = 1 << 0
    CLOCK = 1 << 1
    CONST0 = 1 << 2
    CONST1 = 1 << 3
    ASYNC = 1 << 4
    IDEAL = 1 << 5
    BLACKBOX = 1 << 6


class NetFlags(IntFlag):
    """Per-net bitflags (stored as uint32)."""

    NONE = 0
    IDEAL = 1 << 0
    CLOCK = 1 << 1
    MULTI_DRV = 1 << 2
    TIED0 = 1 << 3
    TIED1 = 1 << 4
    DONT_TOUCH = 1 << 5
    NEEDS_ECO_SPEF = 1 << 6


class RcMode(IntEnum):
    """Parasitic modeling mode per net (stored as uint8)."""

    NONE = 0
    ZERO = 1
    EST = 2
    SPEF = 3


class Orient(IntEnum):
    """Physical orientation matching LEF/DEF conventions (stored as uint8)."""

    N = 0
    FN = 1
    S = 2
    FS = 3
    W = 4
    FW = 5
    E = 6
    FE = 7


class PlaceStatus(IntEnum):
    """Physical placement status (stored as uint8)."""

    UNPLACED = 0
    PLACED = 1
    FIXED = 2
    COVER = 3


class ArcKind(IntEnum):
    """Timing graph arc classification (stored as uint8)."""

    UNKNOWN = 0
    CELL = 1
    NET = 2
    SETUP = 3
    HOLD = 4
    RECOVERY = 5
    REMOVAL = 6
    MPW = 7
    CGATE_SETUP = 8
    CGATE_HOLD = 9


class CaseVal(IntEnum):
    """Case analysis constraint value per pin (stored as int8)."""

    UNSET = -1
    ZERO = 0
    ONE = 1


class BlockageKind(IntEnum):
    """Placement blockage kind (stored as uint8)."""

    HARD = 0
    SOFT = 1
    PARTIAL = 2


class ExcKind(IntEnum):
    """Timing exception rule type (stored as uint8)."""

    NONE = 0
    FALSE_PATH = 1
    MULTICYCLE_SETUP = 2
    MULTICYCLE_HOLD = 3
    MIN_DELAY = 4
    MAX_DELAY = 5


class DiagSeverity(StrEnum):
    """Severity levels for schema invariant diagnostics."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class Diag:
    """Lightweight structured diagnostic returned by validate_invariants()."""

    code: str
    severity: DiagSeverity
    message: str
    entity_kind: str = ""
    entity_id: int = INVALID_ID
    hint: str = ""


class ParseError(ValueError):
    """Structured parse error raised by clean-room parsers."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        path: str = "",
        line: int = 0,
        col: int = 0,
    ) -> None:
        self.code = code
        self.message = message
        self.path = path
        self.line = line
        self.col = col
        loc = f"{path}:{line}:{col}: " if path and line else (f"{path}: " if path else "")
        super().__init__(f"[{code}] {loc}{message}")


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _require_finite_number(value: float | int, label: str) -> float:
    """Convert numeric scalar to float, rejecting booleans, NaN, and Inf."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a real number, got bool ({value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return result


def _validate_uint32_id(value: int, *, allow_invalid: bool = True, label: str = "id") -> int:
    """Validate that an integer fits in uint32 ID space."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be an integer, got bool ({value!r})")
    ival = int(value)
    if ival < 0 or ival > INVALID_ID:
        raise OverflowError(f"{label}={ival} is outside uint32 range [0, {INVALID_ID}]")
    if not allow_invalid and ival == INVALID_ID:
        raise ValueError(f"{label} cannot be INVALID_ID ({INVALID_ID:#x})")
    return ival


def _hash_array(hasher: Any, arr: np.ndarray) -> None:
    """Feed array shape, dtype, and little-endian raw bytes into a SHA-256 hasher."""
    le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.byteorder not in ("<", "|") else arr.dtype
    le_arr = np.ascontiguousarray(arr, dtype=le_dtype)
    header = f"{le_arr.dtype.str}:{le_arr.shape}:".encode("ascii")
    hasher.update(struct.pack("<Q", len(header)))
    hasher.update(header)
    hasher.update(struct.pack("<Q", le_arr.nbytes))
    hasher.update(le_arr.tobytes())


# ---------------------------------------------------------------------------
# UnitConverter (Canonical Units: ps, pF, kOhm, V, nW, um, um^2)
# ---------------------------------------------------------------------------


_TIME_TO_PS: Final[dict[str, float]] = {
    "fs": 1e-3,
    "ps": 1.0,
    "ns": 1e3,
    "us": 1e6,
    "µs": 1e6,
    "μs": 1e6,
    "ms": 1e9,
    "s": 1e12,
}

_CAP_TO_PF: Final[dict[str, float]] = {
    "ff": 1e-3,
    "pf": 1.0,
    "nf": 1e3,
    "uf": 1e6,
    "µf": 1e6,
    "μf": 1e6,
    "mf": 1e9,
    "f": 1e12,
}

# Resistance is intentionally case-sensitive for m (milli) vs M (mega).
_RES_TO_KOHM: Final[dict[str, float]] = {
    "mohm": 1e-6,
    "mohms": 1e-6,
    "mΩ": 1e-6,
    "mω": 1e-6,
    "ohm": 1e-3,
    "ohms": 1e-3,
    "OHM": 1e-3,
    "OHMS": 1e-3,
    "Ω": 1e-3,
    "ω": 1e-3,
    "kohm": 1.0,
    "kohms": 1.0,
    "kOhm": 1.0,
    "kOhms": 1.0,
    "Kohm": 1.0,
    "Kohms": 1.0,
    "KOHM": 1.0,
    "KOHMS": 1.0,
    "kΩ": 1.0,
    "kω": 1.0,
    "KΩ": 1.0,
    "Kω": 1.0,
    "Mohm": 1e3,
    "Mohms": 1e3,
    "MOHM": 1e3,
    "MOHMS": 1e3,
    "MΩ": 1e3,
    "Mω": 1e3,
}

# Voltage distinguishes mV (milli) from MV (mega).
_VOLT_TO_V: Final[dict[str, float]] = {
    "uv": 1e-6,
    "uV": 1e-6,
    "µv": 1e-6,
    "µV": 1e-6,
    "μv": 1e-6,
    "μV": 1e-6,
    "mv": 1e-3,
    "mV": 1e-3,
    "v": 1.0,
    "V": 1.0,
    "kv": 1e3,
    "kV": 1e3,
    "MV": 1e6,
}

# Power accepts lowercase Liberty units (e.g. 1nw, 1uw, 1mw) and uppercase MW for megawatt.
_POWER_TO_NW: Final[dict[str, float]] = {
    "pw": 1e-3,
    "pW": 1e-3,
    "nw": 1.0,
    "nW": 1.0,
    "uw": 1e3,
    "uW": 1e3,
    "µw": 1e3,
    "µW": 1e3,
    "μw": 1e3,
    "μW": 1e3,
    "mw": 1e6,
    "mW": 1e6,
    "w": 1e9,
    "W": 1e9,
    "kw": 1e12,
    "kW": 1e12,
    "MW": 1e15,
}

_LENGTH_TO_UM: Final[dict[str, float]] = {
    "pm": 1e-6,
    "nm": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "mm": 1e3,
    "cm": 1e4,
    "m": 1e6,
}

_AREA_TO_UM2: Final[dict[str, float]] = {
    "nm2": 1e-6,
    "nm^2": 1e-6,
    "nm²": 1e-6,
    "um2": 1.0,
    "um^2": 1.0,
    "um²": 1.0,
    "µm2": 1.0,
    "µm^2": 1.0,
    "µm²": 1.0,
    "μm2": 1.0,
    "μm^2": 1.0,
    "μm²": 1.0,
    "mm2": 1e6,
    "mm^2": 1e6,
    "mm²": 1e6,
}


class UnitConverter:
    """Convert parsed EDA quantities into canonical OpenECO-DB units.

    Canonical units:
        time / delay / slew -> ps
        capacitance         -> pF
        resistance          -> kOhm
        voltage             -> V
        leakage power       -> nW
        length / coords     -> um
        cell area           -> um^2
    """

    @staticmethod
    def _checked_scale(scale: float | int) -> float:
        s = _require_finite_number(scale, "scale")
        if s <= 0.0:
            raise ValueError(f"unit scale must be > 0, got {s}")
        return s

    @staticmethod
    def _lookup_factor(unit: str, table: dict[str, float], kind: str, *, lower: bool) -> float:
        if not isinstance(unit, str):
            raise TypeError(f"{kind} unit must be a string, got {type(unit).__name__}")
        key = unit.strip()
        if lower:
            key = key.lower()
        if key not in table:
            raise ValueError(f"Unsupported {kind} unit: {unit!r}")
        return table[key]

    @classmethod
    def validate_delay_ps(cls, value_ps: float | int) -> float:
        """Validate a canonical delay value in ps against [-1e4, 1e8]."""
        v = _require_finite_number(value_ps, "delay_ps")
        if v < DELAY_MIN_PS or v > DELAY_MAX_PS:
            raise ValueError(
                f"delay_ps={v} outside allowed range [{DELAY_MIN_PS}, {DELAY_MAX_PS}]"
            )
        return v

    @classmethod
    def validate_cap_pf(cls, value_pf: float | int) -> float:
        """Validate a canonical capacitance value in pF (>= 0.0)."""
        v = _require_finite_number(value_pf, "cap_pf")
        if v < 0.0:
            raise ValueError(f"cap_pf must be >= 0.0, got {v}")
        return v

    @classmethod
    def validate_res_kohm(cls, value_kohm: float | int) -> float:
        """Validate a canonical resistance value in kOhm (>= 0.0)."""
        v = _require_finite_number(value_kohm, "res_kohm")
        if v < 0.0:
            raise ValueError(f"res_kohm must be >= 0.0, got {v}")
        return v

    @classmethod
    def validate_voltage_v(cls, value_v: float | int) -> float:
        """Validate a canonical voltage value in V (> 0.0)."""
        v = _require_finite_number(value_v, "voltage_v")
        if v <= 0.0:
            raise ValueError(f"voltage_v must be > 0.0, got {v}")
        return v

    @classmethod
    def validate_power_nw(cls, value_nw: float | int) -> float:
        """Validate a canonical leakage power value in nW (>= 0.0)."""
        v = _require_finite_number(value_nw, "power_nw")
        if v < 0.0:
            raise ValueError(f"power_nw must be >= 0.0, got {v}")
        return v

    @classmethod
    def validate_length_um(
        cls,
        value_um: float | int,
        *,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> float:
        """Validate a canonical length/coordinate value in um."""
        v = _require_finite_number(value_um, "length_um")
        if lower_bound is not None and v < lower_bound:
            raise ValueError(f"length_um={v} is below lower bound {lower_bound}")
        if upper_bound is not None and v > upper_bound:
            raise ValueError(f"length_um={v} exceeds upper bound {upper_bound}")
        return v

    @classmethod
    def validate_area_um2(cls, value_um2: float | int) -> float:
        """Validate a canonical area value in um^2 (>= 0.0)."""
        v = _require_finite_number(value_um2, "area_um2")
        if v < 0.0:
            raise ValueError(f"area_um2 must be >= 0.0, got {v}")
        return v

    @classmethod
    def to_ps(
        cls,
        value: float | int,
        unit: str = "ps",
        *,
        scale: float | int = 1.0,
        check_delay_bounds: bool = False,
    ) -> float:
        """Convert time/delay/slew to canonical picoseconds (ps)."""
        raw = _require_finite_number(value, "time")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _TIME_TO_PS, "time", lower=True)
        out = _require_finite_number(raw * s * factor, "time_ps")
        if check_delay_bounds:
            return cls.validate_delay_ps(out)
        return out

    @classmethod
    def to_pf(cls, value: float | int, unit: str = "pF", *, scale: float | int = 1.0) -> float:
        """Convert capacitance to canonical picofarads (pF)."""
        raw = _require_finite_number(value, "capacitance")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _CAP_TO_PF, "capacitance", lower=True)
        return cls.validate_cap_pf(raw * s * factor)

    @classmethod
    def to_kohm(cls, value: float | int, unit: str = "kOhm", *, scale: float | int = 1.0) -> float:
        """Convert resistance to canonical kilohms (kOhm)."""
        raw = _require_finite_number(value, "resistance")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _RES_TO_KOHM, "resistance", lower=False)
        return cls.validate_res_kohm(raw * s * factor)

    @classmethod
    def to_v(cls, value: float | int, unit: str = "V", *, scale: float | int = 1.0) -> float:
        """Convert voltage to canonical volts (V)."""
        raw = _require_finite_number(value, "voltage")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _VOLT_TO_V, "voltage", lower=False)
        return cls.validate_voltage_v(raw * s * factor)

    @classmethod
    def to_nw(cls, value: float | int, unit: str = "nW", *, scale: float | int = 1.0) -> float:
        """Convert leakage power to canonical nanowatts (nW)."""
        raw = _require_finite_number(value, "power")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _POWER_TO_NW, "power", lower=False)
        return cls.validate_power_nw(raw * s * factor)

    @classmethod
    def to_um(cls, value: float | int, unit: str = "um", *, scale: float | int = 1.0) -> float:
        """Convert length/coordinate to canonical micrometers (um)."""
        raw = _require_finite_number(value, "length")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _LENGTH_TO_UM, "length", lower=True)
        return cls.validate_length_um(raw * s * factor)

    @classmethod
    def to_um2(cls, value: float | int, unit: str = "um^2", *, scale: float | int = 1.0) -> float:
        """Convert area to canonical square micrometers (um^2)."""
        raw = _require_finite_number(value, "area")
        s = cls._checked_scale(scale)
        factor = cls._lookup_factor(unit, _AREA_TO_UM2, "area", lower=True)
        return cls.validate_area_um2(raw * s * factor)

    @classmethod
    def dbu_to_um(cls, value_dbu: float | int, dbu_per_micron: float | int) -> float:
        """Convert LEF/DEF database units to canonical micrometers (um)."""
        raw = _require_finite_number(value_dbu, "value_dbu")
        dbu = _require_finite_number(dbu_per_micron, "dbu_per_micron")
        if dbu <= 0.0:
            raise ValueError(f"dbu_per_micron must be > 0, got {dbu}")
        return cls.validate_length_um(raw / dbu)


# ---------------------------------------------------------------------------
# StringInterner (Dense uint32 IDs <-> Verbatim Escaped Names)
# ---------------------------------------------------------------------------


class StringInterner:
    """Bijective string table mapping verbatim names to dense uint32 IDs."""

    def __init__(self, initial: Sequence[str] | None = None) -> None:
        self._strings: list[str] = []
        self._to_id: dict[str, int] = {}
        if initial is not None:
            for name in initial:
                self.intern(name)

    def intern(self, name: str) -> StrId:
        """Return existing uint32 ID for name or assign the next dense ID."""
        if not isinstance(name, str):
            raise TypeError(f"Interned name must be str, got {type(name).__name__}")
        existing = self._to_id.get(name)
        if existing is not None:
            return existing
        next_id = len(self._strings)
        if next_id >= INVALID_ID:
            raise OverflowError(f"StringInterner exhausted uint32 ID space at {INVALID_ID}")
        self._strings.append(name)
        self._to_id[name] = next_id
        return next_id

    def get(self, name: str) -> StrId:
        """Return ID for name if present, else INVALID_ID."""
        return self._to_id.get(name, INVALID_ID)

    def lookup(self, str_id: StrId) -> str:
        """Return verbatim string for a dense uint32 ID."""
        sid = _validate_uint32_id(str_id, allow_invalid=False, label="str_id")
        if sid >= len(self._strings):
            raise IndexError(f"str_id={sid} out of range [0, {len(self._strings)})")
        return self._strings[sid]

    def has(self, name: str) -> bool:
        """Return True if name is already interned."""
        return name in self._to_id

    def to_list(self) -> list[str]:
        """Return a shallow copy of the ordered string table."""
        return list(self._strings)

    @classmethod
    def from_list(cls, names: Sequence[str]) -> StringInterner:
        """Construct an interner preserving the exact ID ordering of names."""
        return cls(names)

    def __len__(self) -> int:
        return len(self._strings)

    def __contains__(self, name: object) -> bool:
        return name in self._to_id


# ---------------------------------------------------------------------------
# GrowableArray (Contiguous Typed NumPy Buffer with 1.5x Slack Capacity)
# ---------------------------------------------------------------------------


class GrowableArray:
    """Contiguous 1D typed NumPy buffer with geometric 1.5x growth capacity."""

    def __init__(
        self,
        dtype: Any,
        *,
        fill_value: Any = 0,
        initial_capacity: int = 0,
        min_capacity: int = DEFAULT_MIN_CAPACITY,
        growth_factor: float = DEFAULT_GROWTH_FACTOR,
        max_size: int | None = INVALID_ID,
    ) -> None:
        if initial_capacity < 0:
            raise ValueError(f"initial_capacity must be >= 0, got {initial_capacity}")
        if min_capacity < 1:
            raise ValueError(f"min_capacity must be >= 1, got {min_capacity}")
        if growth_factor <= 1.0:
            raise ValueError(f"growth_factor must be > 1.0, got {growth_factor}")
        if max_size is not None and max_size < 0:
            raise ValueError(f"max_size must be >= 0 or None, got {max_size}")

        self.dtype: np.dtype[Any] = np.dtype(dtype)
        self.fill_value: Any = self.dtype.type(fill_value)
        self._min_capacity: int = min_capacity
        self._growth_factor: float = growth_factor
        self._max_size: int | None = max_size
        if max_size is not None and initial_capacity > max_size:
            raise OverflowError(
                f"initial_capacity={initial_capacity} exceeds max_size={max_size}"
            )
        self._buf: np.ndarray = np.full(initial_capacity, self.fill_value, dtype=self.dtype)
        self._size: int = 0

    @property
    def size(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return int(self._buf.size)

    @property
    def data(self) -> np.ndarray:
        """Zero-copy contiguous view of the active elements [0:size]."""
        return self._buf[: self._size]

    @property
    def raw(self) -> np.ndarray:
        """Full backing buffer including spare capacity."""
        return self._buf

    def reserve(self, min_capacity: int) -> None:
        """Ensure backing buffer holds at least min_capacity elements."""
        if min_capacity < 0:
            raise ValueError(f"min_capacity must be >= 0, got {min_capacity}")
        if self._max_size is not None and min_capacity > self._max_size:
            raise OverflowError(
                f"Requested capacity {min_capacity} exceeds max_size={self._max_size}"
            )
        if min_capacity <= self._buf.size:
            return
        grown = int(math.ceil(self._buf.size * self._growth_factor))
        new_cap = max(min_capacity, self._min_capacity, grown)
        if self._max_size is not None:
            new_cap = min(new_cap, self._max_size)
        new_buf = np.full(new_cap, self.fill_value, dtype=self.dtype)
        if self._size > 0:
            new_buf[: self._size] = self._buf[: self._size]
        self._buf = new_buf

    def append(self, value: Any) -> int:
        """Append one element and return its dense index."""
        if self._max_size is not None and self._size >= self._max_size:
            raise OverflowError(f"GrowableArray exceeded max_size={self._max_size}")
        self.reserve(self._size + 1)
        idx = self._size
        self._buf[idx] = value
        self._size += 1
        return idx

    def extend(self, values: Sequence[Any] | np.ndarray) -> tuple[int, int]:
        """Append a 1D sequence of values and return the [start, end) slice range."""
        arr = np.asarray(values, dtype=self.dtype)
        if arr.ndim != 1:
            raise ValueError(f"extend() expects a 1D sequence, got shape {arr.shape}")
        count = int(arr.size)
        start = self._size
        if count == 0:
            return (start, start)
        end = start + count
        if self._max_size is not None and end > self._max_size:
            raise OverflowError(f"GrowableArray exceeded max_size={self._max_size}")
        self.reserve(end)
        self._buf[start:end] = arr
        self._size = end
        return (start, end)

    def resize(self, new_size: int, fill_value: Any = None) -> None:
        """Grow or shrink logical size, filling newly exposed elements if growing."""
        if new_size < 0:
            raise ValueError(f"new_size must be >= 0, got {new_size}")
        if self._max_size is not None and new_size > self._max_size:
            raise OverflowError(f"new_size={new_size} exceeds max_size={self._max_size}")
        if new_size > self._size:
            self.reserve(new_size)
            fv = self.fill_value if fill_value is None else self.dtype.type(fill_value)
            self._buf[self._size : new_size] = fv
        self._size = new_size

    def set_size(self, new_size: int) -> None:
        """Reset allocator cursor within existing capacity (for UndoJournal rollback)."""
        if new_size < 0 or new_size > self._buf.size:
            raise ValueError(
                f"new_size={new_size} out of allocated capacity [0, {self._buf.size}]"
            )
        self._size = new_size

    def pop(self) -> Any:
        """Remove and return the last active element."""
        if self._size == 0:
            raise IndexError("pop from empty GrowableArray")
        self._size -= 1
        return self._buf[self._size].item()

    def clear(self) -> None:
        """Reset logical size to 0 without freeing backing capacity."""
        self._size = 0

    def snapshot(self) -> np.ndarray:
        """Return an owning contiguous copy of active elements."""
        return self._buf[: self._size].copy()

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, key: Any) -> Any:
        return self.data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.data[key] = value


# ---------------------------------------------------------------------------
# CSRList (Compressed Sparse Row Adjacency List)
# ---------------------------------------------------------------------------


class CSRList:
    """Variable-length adjacency lists stored as CSR (offsets, data) arrays."""

    def __init__(self, dtype: Any = np.uint32, *, fill_value: Any = 0) -> None:
        self._dtype: np.dtype[Any] = np.dtype(dtype)
        # offsets has length num_rows + 1, so uint32 values stay strictly < INVALID_ID.
        self._offsets = GrowableArray(np.uint32, fill_value=0, max_size=INVALID_ID)
        self._offsets.append(0)
        self._data = GrowableArray(self._dtype, fill_value=fill_value, max_size=INVALID_ID)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._dtype

    @property
    def offsets(self) -> np.ndarray:
        """Active uint32 offsets array of length num_rows + 1."""
        return self._offsets.data

    @property
    def data(self) -> np.ndarray:
        """Active flat data array of length offsets[-1]."""
        return self._data.data

    @property
    def num_rows(self) -> int:
        return max(0, len(self._offsets) - 1)

    @property
    def num_items(self) -> int:
        return len(self._data)

    @classmethod
    def empty(cls, dtype: Any = np.uint32) -> CSRList:
        """Create an empty CSRList with the given element dtype."""
        return cls(dtype=dtype)

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[Any]], dtype: Any = np.uint32) -> CSRList:
        """Build a CSRList from a sequence of row sequences."""
        csr = cls(dtype=dtype)
        for values in rows:
            csr.append_row(values)
        return csr

    @classmethod
    def from_arrays(cls, offsets: np.ndarray, data: np.ndarray) -> CSRList:
        """Construct a CSRList from validated (offsets, data) 1D arrays."""
        off_arr = np.asarray(offsets)
        data_arr = np.asarray(data)
        if off_arr.ndim != 1 or data_arr.ndim != 1:
            raise ValueError("CSR offsets and data must both be 1D arrays")
        if off_arr.size < 1:
            raise ValueError("CSR offsets must contain at least one element ([0])")
        if not np.issubdtype(off_arr.dtype, np.integer) or np.issubdtype(off_arr.dtype, np.bool_):
            raise TypeError(f"CSR offsets must be integer dtype, got {off_arr.dtype}")
        if np.any(off_arr < 0) or np.any(off_arr >= INVALID_ID):
            raise OverflowError(f"CSR offsets must lie in [0, {INVALID_ID})")
        off_u32 = off_arr.astype(np.uint32, copy=True)
        if int(off_u32[0]) != 0:
            raise ValueError(f"CSR offsets[0] must be 0, got {int(off_u32[0])}")
        if off_u32.size > 1 and np.any(off_u32[1:] < off_u32[:-1]):
            raise ValueError("CSR offsets must be monotonically non-decreasing")
        if int(off_u32[-1]) != int(data_arr.size):
            raise ValueError(
                f"CSR offsets[-1]={int(off_u32[-1])} does not match len(data)={int(data_arr.size)}"
            )

        csr = cls(dtype=data_arr.dtype)
        csr._offsets.clear()
        csr._offsets.extend(off_u32)
        csr._data.extend(data_arr)
        return csr

    def append_row(self, values: Sequence[Any] | np.ndarray) -> int:
        """Append one variable-length row and return its dense row index."""
        arr = np.asarray(values, dtype=self._dtype)
        if arr.ndim != 1:
            raise ValueError(f"CSR row must be 1D, got shape {arr.shape}")
        if len(self._offsets) >= INVALID_ID:
            raise OverflowError(f"CSRList row count exceeded uint32 limit {INVALID_ID}")
        new_end = len(self._data) + int(arr.size)
        if new_end >= INVALID_ID:
            raise OverflowError(f"CSRList item count exceeded uint32 limit {INVALID_ID}")
        row_id = self.num_rows
        self._data.extend(arr)
        self._offsets.append(new_end)
        return row_id

    def append_empty_rows(self, count: int) -> None:
        """Append count empty rows sharing the current data cursor."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if count == 0:
            return
        if len(self._offsets) + count > INVALID_ID:
            raise OverflowError(f"CSRList row count exceeded uint32 limit {INVALID_ID}")
        end = len(self._data)
        self._offsets.extend(np.full(count, end, dtype=np.uint32))

    def row_range(self, row_id: int) -> tuple[int, int]:
        """Return the half-open [start, end) range in data for row_id."""
        rid = _validate_uint32_id(row_id, allow_invalid=False, label="row_id")
        if rid >= self.num_rows:
            raise IndexError(f"row_id={rid} out of range [0, {self.num_rows})")
        off = self._offsets.data
        return (int(off[rid]), int(off[rid + 1]))

    def row_len(self, row_id: int) -> int:
        """Return the number of items in row_id."""
        start, end = self.row_range(row_id)
        return end - start

    def row(self, row_id: int) -> np.ndarray:
        """Return a zero-copy NumPy slice for row_id."""
        start, end = self.row_range(row_id)
        return self._data.data[start:end]

    def replace_row_inplace(self, row_id: int, values: Sequence[Any] | np.ndarray) -> None:
        """Overwrite an existing row when the replacement length matches exactly."""
        start, end = self.row_range(row_id)
        arr = np.asarray(values, dtype=self._dtype)
        if arr.ndim != 1 or int(arr.size) != (end - start):
            raise ValueError(
                f"replace_row_inplace requires 1D length {end - start}, got shape {arr.shape}"
            )
        self._data.data[start:end] = arr

    def iter_rows(self) -> Iterator[np.ndarray]:
        """Yield zero-copy row views in row order."""
        off = self._offsets.data
        dat = self._data.data
        for i in range(self.num_rows):
            yield dat[int(off[i]) : int(off[i + 1])]

    def to_rows(self) -> list[list[Any]]:
        """Materialize all rows as Python lists."""
        return [row.tolist() for row in self.iter_rows()]

    def validate(self, name: str = "csr") -> list[Diag]:
        """Verify structural CSR invariants and return any Diag errors."""
        diags: list[Diag] = []
        off = self._offsets.data
        dat = self._data.data
        if off.ndim != 1 or dat.ndim != 1:
            diags.append(
                Diag(
                    code="E_INV_CSR",
                    severity=DiagSeverity.ERROR,
                    message=f"{name}: offsets and data must be 1D arrays",
                    entity_kind=name,
                )
            )
            return diags
        if off.size < 1:
            diags.append(
                Diag(
                    code="E_INV_CSR",
                    severity=DiagSeverity.ERROR,
                    message=f"{name}: offsets must have length >= 1",
                    entity_kind=name,
                )
            )
            return diags
        if int(off[0]) != 0:
            diags.append(
                Diag(
                    code="E_INV_CSR",
                    severity=DiagSeverity.ERROR,
                    message=f"{name}: offsets[0] must be 0, got {int(off[0])}",
                    entity_kind=name,
                )
            )
        if off.size > 1 and bool(np.any(off[1:] < off[:-1])):
            diags.append(
                Diag(
                    code="E_INV_CSR",
                    severity=DiagSeverity.ERROR,
                    message=f"{name}: offsets must be monotonically non-decreasing",
                    entity_kind=name,
                )
            )
        if int(off[-1]) != int(dat.size):
            diags.append(
                Diag(
                    code="E_INV_CSR",
                    severity=DiagSeverity.ERROR,
                    message=f"{name}: offsets[-1]={int(off[-1])} != len(data)={int(dat.size)}",
                    entity_kind=name,
                )
            )
        return diags

    def __len__(self) -> int:
        return self.num_rows


# ---------------------------------------------------------------------------
# Domain Store 1: LibStore (Cells, Pins, Arcs, NLDM LUTs, Cell Families)
# ---------------------------------------------------------------------------


@dataclass
class LibStore:
    """SoA store for Liberty libraries, cells, pins, timing arcs, LUTs, and families."""

    # Libraries
    lib_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    lib_slew_thresh_lo: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.1)
    )
    lib_slew_thresh_hi: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.9)
    )
    lib_slew_derate: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=1.0)
    )
    lib_nom_voltage: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    lib_nom_temp: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    lib_nom_process: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=1.0)
    )

    # Cells
    cell_lib_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    cell_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    cell_family_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    cell_footprint_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    cell_area: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    cell_leakage: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    cell_flags: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    cell_pin_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    cell_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Library Pins
    pin_cell_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_dir: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=PinDir.UNKNOWN)
    )
    pin_flags: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    pin_cap_rise: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    pin_cap_fall: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    pin_max_tran: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    pin_max_cap: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    pin_max_fanout: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    pin_fanout_load: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    pin_arc_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    pin_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Timing Arcs
    arc_from_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_to_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_kind: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=ArcKind.UNKNOWN)
    )
    arc_sense: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    arc_when_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_lut_rise_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_lut_fall_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_slew_lut_rise_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_slew_lut_fall_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # NLDM Lookup Tables
    lut_ndim: GrowableArray = field(default_factory=lambda: GrowableArray(np.uint8, fill_value=2))
    lut_idx1_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.float64))
    lut_idx2_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.float64))
    lut_vals_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.float64))

    # Canonical Cell Families (Boolean truth-table hash based)
    family_sig_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    family_cells_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))

    @property
    def num_libs(self) -> int:
        return len(self.lib_name_str)

    @property
    def num_cells(self) -> int:
        return len(self.cell_name_str)

    @property
    def num_pins(self) -> int:
        return len(self.pin_name_str)

    @property
    def num_arcs(self) -> int:
        return len(self.arc_from_pin_id)

    @property
    def num_luts(self) -> int:
        return len(self.lut_ndim)

    @property
    def num_families(self) -> int:
        return len(self.family_sig_str)

    def add_lib(
        self,
        name_str: StrId,
        *,
        slew_thresh_lo: float = 0.1,
        slew_thresh_hi: float = 0.9,
        slew_derate: float = 1.0,
        nom_voltage: float = math.nan,
        nom_temp: float = math.nan,
        nom_process: float = 1.0,
    ) -> LibId:
        """Append one library record and return its dense LibId."""
        lid = self.lib_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.lib_slew_thresh_lo.append(slew_thresh_lo)
        self.lib_slew_thresh_hi.append(slew_thresh_hi)
        self.lib_slew_derate.append(slew_derate)
        self.lib_nom_voltage.append(nom_voltage)
        self.lib_nom_temp.append(nom_temp)
        self.lib_nom_process.append(nom_process)
        return lid

    def add_cell(
        self,
        name_str: StrId,
        *,
        lib_id: LibId = INVALID_ID,
        family_id: FamilyId = INVALID_ID,
        footprint_str: StrId = INVALID_ID,
        area: float = 0.0,
        leakage: float = 0.0,
        flags: int = InstFlags.NONE,
        pin_ids: Sequence[LibPinId] = (),
    ) -> LibCellId:
        """Append one library cell record and return its dense LibCellId."""
        cid = self.cell_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.cell_lib_id.append(_validate_uint32_id(lib_id, label="lib_id"))
        self.cell_family_id.append(_validate_uint32_id(family_id, label="family_id"))
        self.cell_footprint_str.append(_validate_uint32_id(footprint_str, label="footprint_str"))
        self.cell_area.append(UnitConverter.validate_area_um2(area))
        self.cell_leakage.append(UnitConverter.validate_power_nw(leakage))
        self.cell_flags.append(int(flags))
        self.cell_pin_csr.append_row(pin_ids)
        self.cell_alive.append(1)
        return cid

    def add_pin(
        self,
        cell_id: LibCellId,
        name_str: StrId,
        *,
        direction: PinDir = PinDir.UNKNOWN,
        flags: int = PinFlags.NONE,
        cap_rise: float = 0.0,
        cap_fall: float = 0.0,
        max_tran: float = math.nan,
        max_cap: float = math.nan,
        max_fanout: float = math.nan,
        fanout_load: float = 0.0,
        arc_ids: Sequence[LibArcId] = (),
    ) -> LibPinId:
        """Append one library pin record and return its dense LibPinId."""
        pid = self.pin_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.pin_cell_id.append(_validate_uint32_id(cell_id, label="cell_id"))
        self.pin_dir.append(int(direction))
        self.pin_flags.append(int(flags))
        self.pin_cap_rise.append(UnitConverter.validate_cap_pf(cap_rise))
        self.pin_cap_fall.append(UnitConverter.validate_cap_pf(cap_fall))
        self.pin_max_tran.append(max_tran)
        self.pin_max_cap.append(max_cap)
        self.pin_max_fanout.append(max_fanout)
        self.pin_fanout_load.append(fanout_load)
        self.pin_arc_csr.append_row(arc_ids)
        self.pin_alive.append(1)
        return pid


# ---------------------------------------------------------------------------
# Domain Store 2: NetlistStore (HUB — Flat + Hierarchical View)
# ---------------------------------------------------------------------------


@dataclass
class NetlistStore:
    """Central SoA store linking hierarchy, instances, pins, and nets."""

    top_mod_id: ModuleId = INVALID_ID

    # Modules
    mod_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    mod_inst_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    mod_port_pin_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    mod_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Instances
    inst_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_lib_cell_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_mod_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_master_mod_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_phy_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_flags: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    inst_mim_grp_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_hier_parent_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_pin_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    inst_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Pins
    pin_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_inst_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_lib_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_net_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_dir: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=PinDir.UNKNOWN)
    )
    pin_flags: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    pin_rc_node_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    pin_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Nets
    net_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    net_drv_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    net_rc_net_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    net_loads_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    net_flags: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    net_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Tombstone free-lists (populated only on explicit checkpoint compaction).
    inst_free_list: list[InstId] = field(default_factory=list)
    pin_free_list: list[PinId] = field(default_factory=list)
    net_free_list: list[NetId] = field(default_factory=list)

    @property
    def num_mods(self) -> int:
        return len(self.mod_name_str)

    @property
    def num_insts(self) -> int:
        return len(self.inst_name_str)

    @property
    def num_pins(self) -> int:
        return len(self.pin_name_str)

    @property
    def num_nets(self) -> int:
        return len(self.net_name_str)

    @property
    def live_inst_count(self) -> int:
        return int(np.count_nonzero(self.inst_alive.data))

    @property
    def live_pin_count(self) -> int:
        return int(np.count_nonzero(self.pin_alive.data))

    @property
    def live_net_count(self) -> int:
        return int(np.count_nonzero(self.net_alive.data))

    def add_module(
        self,
        name_str: StrId,
        *,
        inst_ids: Sequence[InstId] = (),
        port_pin_ids: Sequence[PinId] = (),
    ) -> ModuleId:
        """Append one module definition and return its dense ModuleId."""
        mid = self.mod_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.mod_inst_csr.append_row(inst_ids)
        self.mod_port_pin_csr.append_row(port_pin_ids)
        self.mod_alive.append(1)
        return mid

    def add_inst(
        self,
        name_str: StrId,
        *,
        lib_cell_id: LibCellId = INVALID_ID,
        mod_id: ModuleId = INVALID_ID,
        master_mod_id: ModuleId = INVALID_ID,
        phy_id: PhyId = INVALID_ID,
        flags: int = InstFlags.NONE,
        mim_grp_id: MimGroupId = INVALID_ID,
        hier_parent_id: InstId = INVALID_ID,
        pin_ids: Sequence[PinId] = (),
    ) -> InstId:
        """Append one instance record and return its dense InstId."""
        iid = self.inst_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.inst_lib_cell_id.append(_validate_uint32_id(lib_cell_id, label="lib_cell_id"))
        self.inst_mod_id.append(_validate_uint32_id(mod_id, label="mod_id"))
        self.inst_master_mod_id.append(_validate_uint32_id(master_mod_id, label="master_mod_id"))
        self.inst_phy_id.append(_validate_uint32_id(phy_id, label="phy_id"))
        self.inst_flags.append(int(flags))
        self.inst_mim_grp_id.append(_validate_uint32_id(mim_grp_id, label="mim_grp_id"))
        self.inst_hier_parent_id.append(
            _validate_uint32_id(hier_parent_id, label="hier_parent_id")
        )
        self.inst_pin_csr.append_row(pin_ids)
        self.inst_alive.append(1)
        return iid

    def add_pin(
        self,
        name_str: StrId,
        *,
        inst_id: InstId = INVALID_ID,
        lib_pin_id: LibPinId = INVALID_ID,
        net_id: NetId = INVALID_ID,
        direction: PinDir = PinDir.UNKNOWN,
        flags: int = PinFlags.NONE,
        rc_node_id: RcNodeId = INVALID_ID,
    ) -> PinId:
        """Append one pin record and return its dense PinId."""
        pid = self.pin_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.pin_inst_id.append(_validate_uint32_id(inst_id, label="inst_id"))
        self.pin_lib_pin_id.append(_validate_uint32_id(lib_pin_id, label="lib_pin_id"))
        self.pin_net_id.append(_validate_uint32_id(net_id, label="net_id"))
        self.pin_dir.append(int(direction))
        self.pin_flags.append(int(flags))
        self.pin_rc_node_id.append(_validate_uint32_id(rc_node_id, label="rc_node_id"))
        self.pin_alive.append(1)
        return pid

    def add_net(
        self,
        name_str: StrId,
        *,
        drv_pin_id: PinId = INVALID_ID,
        rc_net_id: RcNetId = INVALID_ID,
        load_pin_ids: Sequence[PinId] = (),
        flags: int = NetFlags.NONE,
    ) -> NetId:
        """Append one net record and return its dense NetId."""
        nid = self.net_name_str.append(_validate_uint32_id(name_str, label="name_str"))
        self.net_drv_pin_id.append(_validate_uint32_id(drv_pin_id, label="drv_pin_id"))
        self.net_rc_net_id.append(_validate_uint32_id(rc_net_id, label="rc_net_id"))
        self.net_loads_csr.append_row(load_pin_ids)
        self.net_flags.append(int(flags))
        self.net_alive.append(1)
        return nid

    def tombstone_inst(self, inst_id: InstId) -> None:
        """Mark an instance dead without compacting IDs mid-run."""
        iid = _validate_uint32_id(inst_id, allow_invalid=False, label="inst_id")
        if iid >= self.num_insts:
            raise IndexError(f"inst_id={iid} out of range [0, {self.num_insts})")
        self.inst_alive[iid] = 0

    def tombstone_pin(self, pin_id: PinId) -> None:
        """Mark a pin dead without compacting IDs mid-run."""
        pid = _validate_uint32_id(pin_id, allow_invalid=False, label="pin_id")
        if pid >= self.num_pins:
            raise IndexError(f"pin_id={pid} out of range [0, {self.num_pins})")
        self.pin_alive[pid] = 0

    def tombstone_net(self, net_id: NetId) -> None:
        """Mark a net dead without compacting IDs mid-run."""
        nid = _validate_uint32_id(net_id, allow_invalid=False, label="net_id")
        if nid >= self.num_nets:
            raise IndexError(f"net_id={nid} out of range [0, {self.num_nets})")
        self.net_alive[nid] = 0


# ---------------------------------------------------------------------------
# Domain Store 3: ConstraintStore (Clocks, IO Delays, Exceptions, Derates)
# ---------------------------------------------------------------------------


@dataclass
class ConstraintStore:
    """SoA store for SDC clocks, IO delays, case values, exceptions, and derates."""

    # Clocks
    clk_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    clk_period: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    clk_edge_rise: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    clk_edge_fall: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    clk_src_pin: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    clk_is_generated: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    clk_is_virtual: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    clk_master_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    clk_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # I/O delays
    io_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    io_clk_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    io_is_output: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    io_rise_early: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    io_rise_late: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    io_fall_early: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    io_fall_late: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    io_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Per-pin case analysis (int8: -1=unset, 0, 1) and per-net ideal mask (uint8)
    case_val: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.int8, fill_value=CaseVal.UNSET)
    )
    ideal_net_mask: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )

    # Exceptions (from / thru / to, priority, SDC order)
    exc_kind: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=ExcKind.NONE)
    )
    exc_priority: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    exc_order: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    exc_value: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    exc_from_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    exc_thru_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    exc_to_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    exc_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Derates (global scalars; per-path AOCV/POCV deferred to Phase 6)
    derate_clk_early: float = 1.0
    derate_clk_late: float = 1.0
    derate_data_early: float = 1.0
    derate_data_late: float = 1.0

    # Global DRC limits and per-lib-cell dont_use mask
    drc_max_tran_data: float = math.nan
    drc_max_tran_clk: float = math.nan
    drc_max_cap: float = math.nan
    drc_max_fanout: float = math.nan
    dont_use_cell_mask: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )

    @property
    def num_clocks(self) -> int:
        return len(self.clk_name_str)

    @property
    def num_io_delays(self) -> int:
        return len(self.io_pin_id)

    @property
    def num_exceptions(self) -> int:
        return len(self.exc_kind)


# ---------------------------------------------------------------------------
# Domain Store 4: ParasiticStore (RC Trees, pi-Model Cache, eco.spef Overlay)
# ---------------------------------------------------------------------------


@dataclass
class ParasiticStore:
    """SoA store for per-net RC trees, coupling caps, pi-models, and overlays."""

    # Per RC net
    net_rc_mode: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=RcMode.NONE)
    )
    net_node_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    net_res_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    net_ccap_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))
    pi_c1: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    pi_r: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    pi_c2: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    total_cap: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    overlay_gen_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    rc_dirty_bit: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    rc_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # RC nodes
    node_rc_net_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    node_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    node_gcap: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )

    # Resistors (kOhm)
    res_u: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    res_v: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    res_kohm: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )

    # Coupling capacitors (pF, reserved for SI in Phase 6)
    ccap_u: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    ccap_v: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    ccap_pf: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )

    @property
    def num_rc_nets(self) -> int:
        return len(self.net_rc_mode)

    @property
    def num_nodes(self) -> int:
        return len(self.node_rc_net_id)

    @property
    def num_resistors(self) -> int:
        return len(self.res_u)

    @property
    def num_ccaps(self) -> int:
        return len(self.ccap_u)


# ---------------------------------------------------------------------------
# Domain Store 5: PhysicalStore (Rows, Macros, Sites, Spares, Spatial Grid)
# ---------------------------------------------------------------------------


@dataclass
class PhysicalStore:
    """SoA store for die box, rows, site bitmaps, macros, placement, and spares."""

    die_box: tuple[float, float, float, float] | None = None
    dbu_per_micron: float = 1000.0

    # Rows and uint64 site-occupancy bitmaps
    row_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    row_y: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    row_x0: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    row_site_w: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    row_site_h: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    row_num_sites: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    row_orient: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=Orient.N)
    )
    row_occ_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.uint64))

    # Macros
    macro_name_str: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    macro_w: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    macro_h: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    macro_sym: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    macro_obs_csr: CSRList = field(default_factory=lambda: CSRList.empty(np.float64))

    # Per-instance physical placement (indexed by phy_id)
    inst_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_x: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    inst_y: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    inst_orient: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=Orient.N)
    )
    inst_status: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=PlaceStatus.UNPLACED)
    )
    inst_row_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_site_offset: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    inst_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    # Pre-placed spare-cell pool (NetlistStore InstIds)
    spare_pool_ids: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )

    # Placement blockages and halos (um)
    blockage_x0: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    blockage_y0: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    blockage_x1: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    blockage_y1: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    blockage_kind: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=BlockageKind.HARD)
    )
    blockage_halo: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )

    # Coarse 2D spatial hash buckets (CSR of PhyIds)
    spatial_tile_um: float = 0.0
    spatial_nx: int = 0
    spatial_ny: int = 0
    spatial_grid_buckets: CSRList = field(default_factory=lambda: CSRList.empty(np.uint32))

    @property
    def num_rows(self) -> int:
        return len(self.row_name_str)

    @property
    def num_macros(self) -> int:
        return len(self.macro_name_str)

    @property
    def num_placements(self) -> int:
        return len(self.inst_id)

    @property
    def num_blockages(self) -> int:
        return len(self.blockage_x0)


# ---------------------------------------------------------------------------
# Domain Store 6: TimingGraph (Vertex = Pin x R/F, Arcs, AT/RT/Slew/CRPR)
# ---------------------------------------------------------------------------


@dataclass
class TimingGraph:
    """SoA store for the levelized timing graph and propagated timing state."""

    # Vertices (vertex = pin x r/f)
    v_pin_id: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    v_is_fall: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    v_level: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    topo_order: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    at_max: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    at_min: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    rt_max: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    rt_min: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    slew_max: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    slew_min: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    ceff: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    crpr_parent: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    exc_tag: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    dirty: GrowableArray = field(default_factory=lambda: GrowableArray(np.uint8, fill_value=1))

    # Arcs (arc_delta_si reserved for Phase 6 si.py contract)
    arc_u: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_v: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=INVALID_ID)
    )
    arc_kind: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=ArcKind.UNKNOWN)
    )
    arc_d_min: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    arc_d_max: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=np.nan)
    )
    arc_delta_si: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.float64, fill_value=0.0)
    )
    arc_cut_loop_mask: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=0)
    )
    arc_exc_tag: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint32, fill_value=0)
    )
    arc_alive: GrowableArray = field(
        default_factory=lambda: GrowableArray(np.uint8, fill_value=1)
    )

    @property
    def num_vertices(self) -> int:
        return len(self.v_pin_id)

    @property
    def num_arcs(self) -> int:
        return len(self.arc_u)


# ---------------------------------------------------------------------------
# Root Container: DesignDB
# ---------------------------------------------------------------------------


@dataclass
class DesignDB:
    """Single source of truth container owning all OpenECO-DB stores."""

    strings: StringInterner = field(default_factory=StringInterner)
    lib: LibStore = field(default_factory=LibStore)
    netlist: NetlistStore = field(default_factory=NetlistStore)
    constraints: ConstraintStore = field(default_factory=ConstraintStore)
    parasitics: ParasiticStore = field(default_factory=ParasiticStore)
    physical: PhysicalStore = field(default_factory=PhysicalStore)
    timing: TimingGraph = field(default_factory=TimingGraph)
    canonical_units: dict[str, str] = field(default_factory=lambda: dict(CANONICAL_UNITS))
    schema_version: int = SCHEMA_VERSION

    def topology_sha256(self) -> str:
        """Compute deterministic SHA-256 digest of netlist topology and names."""
        h = hashlib.sha256()
        h.update(struct.pack("<II", self.schema_version, self.netlist.top_mod_id))

        # Interned string table (length-prefixed UTF-8)
        names = self.strings.to_list()
        h.update(struct.pack("<Q", len(names)))
        for name in names:
            raw = name.encode("utf-8")
            h.update(struct.pack("<Q", len(raw)))
            h.update(raw)

        nl = self.netlist
        for arr in (
            nl.mod_name_str.data,
            nl.mod_inst_csr.offsets,
            nl.mod_inst_csr.data,
            nl.mod_port_pin_csr.offsets,
            nl.mod_port_pin_csr.data,
            nl.mod_alive.data,
            nl.inst_name_str.data,
            nl.inst_lib_cell_id.data,
            nl.inst_mod_id.data,
            nl.inst_master_mod_id.data,
            nl.inst_flags.data,
            nl.inst_mim_grp_id.data,
            nl.inst_hier_parent_id.data,
            nl.inst_pin_csr.offsets,
            nl.inst_pin_csr.data,
            nl.inst_alive.data,
            nl.pin_name_str.data,
            nl.pin_inst_id.data,
            nl.pin_lib_pin_id.data,
            nl.pin_net_id.data,
            nl.pin_dir.data,
            nl.pin_flags.data,
            nl.pin_alive.data,
            nl.net_name_str.data,
            nl.net_drv_pin_id.data,
            nl.net_loads_csr.offsets,
            nl.net_loads_csr.data,
            nl.net_flags.data,
            nl.net_alive.data,
        ):
            _hash_array(h, arr)
        return h.hexdigest()

    def validate(self) -> list[Diag]:
        """Run full structural and cross-domain invariant validation."""
        return validate_invariants(self)


# ---------------------------------------------------------------------------
# Invariant Validation (Vectorized NumPy Checks)
# ---------------------------------------------------------------------------


def _check_lengths(
    diags: list[Diag],
    table: str,
    expected: int,
    columns: Sequence[tuple[str, int]],
) -> None:
    for col_name, col_len in columns:
        if col_len != expected:
            diags.append(
                Diag(
                    code="E_INV_ARRAY_LEN",
                    severity=DiagSeverity.ERROR,
                    message=f"{table}.{col_name} has length {col_len}, expected {expected}",
                    entity_kind=table,
                )
            )


def _check_id_bounds(
    diags: list[Diag],
    arr: np.ndarray,
    limit: int,
    field_name: str,
    target_name: str,
) -> None:
    if arr.size == 0:
        return
    valid = arr != INVALID_ID_U32
    bad_idxs = np.nonzero(valid & (arr >= np.uint32(limit)))[0]
    if bad_idxs.size > 0:
        first = int(bad_idxs[0])
        diags.append(
            Diag(
                code="E_INV_ID_RANGE",
                severity=DiagSeverity.ERROR,
                message=(
                    f"{field_name}[{first}]={int(arr[first])} out of range "
                    f"for {target_name} (size={limit})"
                ),
                entity_kind=field_name,
                entity_id=first,
            )
        )


def _check_binary_flag(diags: list[Diag], arr: np.ndarray, field_name: str) -> None:
    if arr.size == 0:
        return
    bad_idxs = np.nonzero((arr != 0) & (arr != 1))[0]
    if bad_idxs.size > 0:
        first = int(bad_idxs[0])
        diags.append(
            Diag(
                code="E_INV_FLAG_VALUE",
                severity=DiagSeverity.ERROR,
                message=f"{field_name}[{first}]={int(arr[first])} must be 0 or 1",
                entity_kind=field_name,
                entity_id=first,
            )
        )


def _check_non_negative(diags: list[Diag], arr: np.ndarray, field_name: str) -> None:
    if arr.size == 0:
        return
    bad_idxs = np.nonzero((~np.isfinite(arr)) | (arr < 0.0))[0]
    if bad_idxs.size > 0:
        first = int(bad_idxs[0])
        diags.append(
            Diag(
                code="E_INV_NUMERIC",
                severity=DiagSeverity.ERROR,
                message=f"{field_name}[{first}]={float(arr[first])} must be finite and >= 0.0",
                entity_kind=field_name,
                entity_id=first,
            )
        )


def validate_invariants(db: DesignDB) -> list[Diag]:
    """Validate SoA lengths, CSRs, IDs, tombstones, units, and physical bounds."""
    diags: list[Diag] = []

    if db.schema_version != SCHEMA_VERSION:
        diags.append(
            Diag(
                code="E_INV_SCHEMA_VER",
                severity=DiagSeverity.ERROR,
                message=f"schema_version={db.schema_version}, expected {SCHEMA_VERSION}",
                entity_kind="DesignDB",
            )
        )

    num_strs = len(db.strings)
    lib = db.lib
    nl = db.netlist
    con = db.constraints
    par = db.parasitics
    phy = db.physical
    tg = db.timing

    # 1. Table column length parity
    _check_lengths(
        diags,
        "lib.libs",
        lib.num_libs,
        [
            ("lib_slew_thresh_lo", len(lib.lib_slew_thresh_lo)),
            ("lib_slew_thresh_hi", len(lib.lib_slew_thresh_hi)),
            ("lib_slew_derate", len(lib.lib_slew_derate)),
            ("lib_nom_voltage", len(lib.lib_nom_voltage)),
            ("lib_nom_temp", len(lib.lib_nom_temp)),
            ("lib_nom_process", len(lib.lib_nom_process)),
        ],
    )
    _check_lengths(
        diags,
        "lib.cells",
        lib.num_cells,
        [
            ("cell_lib_id", len(lib.cell_lib_id)),
            ("cell_family_id", len(lib.cell_family_id)),
            ("cell_footprint_str", len(lib.cell_footprint_str)),
            ("cell_area", len(lib.cell_area)),
            ("cell_leakage", len(lib.cell_leakage)),
            ("cell_flags", len(lib.cell_flags)),
            ("cell_pin_csr", lib.cell_pin_csr.num_rows),
            ("cell_alive", len(lib.cell_alive)),
        ],
    )
    _check_lengths(
        diags,
        "lib.pins",
        lib.num_pins,
        [
            ("pin_cell_id", len(lib.pin_cell_id)),
            ("pin_dir", len(lib.pin_dir)),
            ("pin_flags", len(lib.pin_flags)),
            ("pin_cap_rise", len(lib.pin_cap_rise)),
            ("pin_cap_fall", len(lib.pin_cap_fall)),
            ("pin_max_tran", len(lib.pin_max_tran)),
            ("pin_max_cap", len(lib.pin_max_cap)),
            ("pin_max_fanout", len(lib.pin_max_fanout)),
            ("pin_fanout_load", len(lib.pin_fanout_load)),
            ("pin_arc_csr", lib.pin_arc_csr.num_rows),
            ("pin_alive", len(lib.pin_alive)),
        ],
    )
    _check_lengths(
        diags,
        "lib.arcs",
        lib.num_arcs,
        [
            ("arc_to_pin_id", len(lib.arc_to_pin_id)),
            ("arc_kind", len(lib.arc_kind)),
            ("arc_sense", len(lib.arc_sense)),
            ("arc_when_str", len(lib.arc_when_str)),
            ("arc_lut_rise_id", len(lib.arc_lut_rise_id)),
            ("arc_lut_fall_id", len(lib.arc_lut_fall_id)),
            ("arc_slew_lut_rise_id", len(lib.arc_slew_lut_rise_id)),
            ("arc_slew_lut_fall_id", len(lib.arc_slew_lut_fall_id)),
            ("arc_alive", len(lib.arc_alive)),
        ],
    )
    _check_lengths(
        diags,
        "lib.luts",
        lib.num_luts,
        [
            ("lut_idx1_csr", lib.lut_idx1_csr.num_rows),
            ("lut_idx2_csr", lib.lut_idx2_csr.num_rows),
            ("lut_vals_csr", lib.lut_vals_csr.num_rows),
        ],
    )
    _check_lengths(
        diags,
        "lib.families",
        lib.num_families,
        [("family_cells_csr", lib.family_cells_csr.num_rows)],
    )

    _check_lengths(
        diags,
        "netlist.modules",
        nl.num_mods,
        [
            ("mod_inst_csr", nl.mod_inst_csr.num_rows),
            ("mod_port_pin_csr", nl.mod_port_pin_csr.num_rows),
            ("mod_alive", len(nl.mod_alive)),
        ],
    )
    _check_lengths(
        diags,
        "netlist.insts",
        nl.num_insts,
        [
            ("inst_lib_cell_id", len(nl.inst_lib_cell_id)),
            ("inst_mod_id", len(nl.inst_mod_id)),
            ("inst_master_mod_id", len(nl.inst_master_mod_id)),
            ("inst_phy_id", len(nl.inst_phy_id)),
            ("inst_flags", len(nl.inst_flags)),
            ("inst_mim_grp_id", len(nl.inst_mim_grp_id)),
            ("inst_hier_parent_id", len(nl.inst_hier_parent_id)),
            ("inst_pin_csr", nl.inst_pin_csr.num_rows),
            ("inst_alive", len(nl.inst_alive)),
        ],
    )
    _check_lengths(
        diags,
        "netlist.pins",
        nl.num_pins,
        [
            ("pin_inst_id", len(nl.pin_inst_id)),
            ("pin_lib_pin_id", len(nl.pin_lib_pin_id)),
            ("pin_net_id", len(nl.pin_net_id)),
            ("pin_dir", len(nl.pin_dir)),
            ("pin_flags", len(nl.pin_flags)),
            ("pin_rc_node_id", len(nl.pin_rc_node_id)),
            ("pin_alive", len(nl.pin_alive)),
        ],
    )
    _check_lengths(
        diags,
        "netlist.nets",
        nl.num_nets,
        [
            ("net_drv_pin_id", len(nl.net_drv_pin_id)),
            ("net_rc_net_id", len(nl.net_rc_net_id)),
            ("net_loads_csr", nl.net_loads_csr.num_rows),
            ("net_flags", len(nl.net_flags)),
            ("net_alive", len(nl.net_alive)),
        ],
    )

    _check_lengths(
        diags,
        "constraints.clocks",
        con.num_clocks,
        [
            ("clk_period", len(con.clk_period)),
            ("clk_edge_rise", len(con.clk_edge_rise)),
            ("clk_edge_fall", len(con.clk_edge_fall)),
            ("clk_src_pin", len(con.clk_src_pin)),
            ("clk_is_generated", len(con.clk_is_generated)),
            ("clk_is_virtual", len(con.clk_is_virtual)),
            ("clk_master_id", len(con.clk_master_id)),
            ("clk_alive", len(con.clk_alive)),
        ],
    )
    _check_lengths(
        diags,
        "constraints.io_delays",
        con.num_io_delays,
        [
            ("io_clk_id", len(con.io_clk_id)),
            ("io_is_output", len(con.io_is_output)),
            ("io_rise_early", len(con.io_rise_early)),
            ("io_rise_late", len(con.io_rise_late)),
            ("io_fall_early", len(con.io_fall_early)),
            ("io_fall_late", len(con.io_fall_late)),
            ("io_alive", len(con.io_alive)),
        ],
    )
    _check_lengths(
        diags,
        "constraints.exceptions",
        con.num_exceptions,
        [
            ("exc_priority", len(con.exc_priority)),
            ("exc_order", len(con.exc_order)),
            ("exc_value", len(con.exc_value)),
            ("exc_from_csr", con.exc_from_csr.num_rows),
            ("exc_thru_csr", con.exc_thru_csr.num_rows),
            ("exc_to_csr", con.exc_to_csr.num_rows),
            ("exc_alive", len(con.exc_alive)),
        ],
    )

    _check_lengths(
        diags,
        "parasitics.rc_nets",
        par.num_rc_nets,
        [
            ("net_node_csr", par.net_node_csr.num_rows),
            ("net_res_csr", par.net_res_csr.num_rows),
            ("net_ccap_csr", par.net_ccap_csr.num_rows),
            ("pi_c1", len(par.pi_c1)),
            ("pi_r", len(par.pi_r)),
            ("pi_c2", len(par.pi_c2)),
            ("total_cap", len(par.total_cap)),
            ("overlay_gen_id", len(par.overlay_gen_id)),
            ("rc_dirty_bit", len(par.rc_dirty_bit)),
            ("rc_alive", len(par.rc_alive)),
        ],
    )
    _check_lengths(
        diags,
        "parasitics.nodes",
        par.num_nodes,
        [
            ("node_pin_id", len(par.node_pin_id)),
            ("node_gcap", len(par.node_gcap)),
        ],
    )
    _check_lengths(
        diags,
        "parasitics.resistors",
        par.num_resistors,
        [
            ("res_v", len(par.res_v)),
            ("res_kohm", len(par.res_kohm)),
        ],
    )
    _check_lengths(
        diags,
        "parasitics.ccaps",
        par.num_ccaps,
        [
            ("ccap_v", len(par.ccap_v)),
            ("ccap_pf", len(par.ccap_pf)),
        ],
    )

    _check_lengths(
        diags,
        "physical.rows",
        phy.num_rows,
        [
            ("row_y", len(phy.row_y)),
            ("row_x0", len(phy.row_x0)),
            ("row_site_w", len(phy.row_site_w)),
            ("row_site_h", len(phy.row_site_h)),
            ("row_num_sites", len(phy.row_num_sites)),
            ("row_orient", len(phy.row_orient)),
            ("row_occ_csr", phy.row_occ_csr.num_rows),
        ],
    )
    _check_lengths(
        diags,
        "physical.macros",
        phy.num_macros,
        [
            ("macro_w", len(phy.macro_w)),
            ("macro_h", len(phy.macro_h)),
            ("macro_sym", len(phy.macro_sym)),
            ("macro_obs_csr", phy.macro_obs_csr.num_rows),
        ],
    )
    _check_lengths(
        diags,
        "physical.placements",
        phy.num_placements,
        [
            ("inst_x", len(phy.inst_x)),
            ("inst_y", len(phy.inst_y)),
            ("inst_orient", len(phy.inst_orient)),
            ("inst_status", len(phy.inst_status)),
            ("inst_row_id", len(phy.inst_row_id)),
            ("inst_site_offset", len(phy.inst_site_offset)),
            ("inst_alive", len(phy.inst_alive)),
        ],
    )
    _check_lengths(
        diags,
        "physical.blockages",
        phy.num_blockages,
        [
            ("blockage_y0", len(phy.blockage_y0)),
            ("blockage_x1", len(phy.blockage_x1)),
            ("blockage_y1", len(phy.blockage_y1)),
            ("blockage_kind", len(phy.blockage_kind)),
            ("blockage_halo", len(phy.blockage_halo)),
        ],
    )

    _check_lengths(
        diags,
        "timing.vertices",
        tg.num_vertices,
        [
            ("v_is_fall", len(tg.v_is_fall)),
            ("v_level", len(tg.v_level)),
            ("at_max", len(tg.at_max)),
            ("at_min", len(tg.at_min)),
            ("rt_max", len(tg.rt_max)),
            ("rt_min", len(tg.rt_min)),
            ("slew_max", len(tg.slew_max)),
            ("slew_min", len(tg.slew_min)),
            ("ceff", len(tg.ceff)),
            ("crpr_parent", len(tg.crpr_parent)),
            ("exc_tag", len(tg.exc_tag)),
            ("dirty", len(tg.dirty)),
        ],
    )
    _check_lengths(
        diags,
        "timing.arcs",
        tg.num_arcs,
        [
            ("arc_v", len(tg.arc_v)),
            ("arc_kind", len(tg.arc_kind)),
            ("arc_d_min", len(tg.arc_d_min)),
            ("arc_d_max", len(tg.arc_d_max)),
            ("arc_delta_si", len(tg.arc_delta_si)),
            ("arc_cut_loop_mask", len(tg.arc_cut_loop_mask)),
            ("arc_exc_tag", len(tg.arc_exc_tag)),
            ("arc_alive", len(tg.arc_alive)),
        ],
    )

    # 2. CSR integrity
    for csr_name, csr in (
        ("lib.cell_pin_csr", lib.cell_pin_csr),
        ("lib.pin_arc_csr", lib.pin_arc_csr),
        ("lib.lut_idx1_csr", lib.lut_idx1_csr),
        ("lib.lut_idx2_csr", lib.lut_idx2_csr),
        ("lib.lut_vals_csr", lib.lut_vals_csr),
        ("lib.family_cells_csr", lib.family_cells_csr),
        ("netlist.mod_inst_csr", nl.mod_inst_csr),
        ("netlist.mod_port_pin_csr", nl.mod_port_pin_csr),
        ("netlist.inst_pin_csr", nl.inst_pin_csr),
        ("netlist.net_loads_csr", nl.net_loads_csr),
        ("constraints.exc_from_csr", con.exc_from_csr),
        ("constraints.exc_thru_csr", con.exc_thru_csr),
        ("constraints.exc_to_csr", con.exc_to_csr),
        ("parasitics.net_node_csr", par.net_node_csr),
        ("parasitics.net_res_csr", par.net_res_csr),
        ("parasitics.net_ccap_csr", par.net_ccap_csr),
        ("physical.row_occ_csr", phy.row_occ_csr),
        ("physical.macro_obs_csr", phy.macro_obs_csr),
        ("physical.spatial_grid_buckets", phy.spatial_grid_buckets),
    ):
        diags.extend(csr.validate(csr_name))

    # 3. Cross-domain ID bounds
    if nl.top_mod_id != INVALID_ID and nl.top_mod_id >= nl.num_mods:
        diags.append(
            Diag(
                code="E_INV_ID_RANGE",
                severity=DiagSeverity.ERROR,
                message=f"netlist.top_mod_id={nl.top_mod_id} out of range (size={nl.num_mods})",
                entity_kind="netlist.top_mod_id",
            )
        )

    _check_id_bounds(diags, lib.lib_name_str.data, num_strs, "lib.lib_name_str", "strings")
    _check_id_bounds(diags, lib.cell_lib_id.data, lib.num_libs, "lib.cell_lib_id", "lib.libs")
    _check_id_bounds(diags, lib.cell_name_str.data, num_strs, "lib.cell_name_str", "strings")
    _check_id_bounds(
        diags, lib.cell_family_id.data, lib.num_families, "lib.cell_family_id", "lib.families"
    )
    _check_id_bounds(
        diags, lib.cell_footprint_str.data, num_strs, "lib.cell_footprint_str", "strings"
    )
    _check_id_bounds(diags, lib.cell_pin_csr.data, lib.num_pins, "lib.cell_pin_csr", "lib.pins")
    _check_id_bounds(diags, lib.pin_cell_id.data, lib.num_cells, "lib.pin_cell_id", "lib.cells")
    _check_id_bounds(diags, lib.pin_name_str.data, num_strs, "lib.pin_name_str", "strings")
    _check_id_bounds(diags, lib.pin_arc_csr.data, lib.num_arcs, "lib.pin_arc_csr", "lib.arcs")
    _check_id_bounds(
        diags, lib.arc_from_pin_id.data, lib.num_pins, "lib.arc_from_pin_id", "lib.pins"
    )
    _check_id_bounds(diags, lib.arc_to_pin_id.data, lib.num_pins, "lib.arc_to_pin_id", "lib.pins")
    _check_id_bounds(diags, lib.arc_when_str.data, num_strs, "lib.arc_when_str", "strings")
    _check_id_bounds(
        diags, lib.arc_lut_rise_id.data, lib.num_luts, "lib.arc_lut_rise_id", "lib.luts"
    )
    _check_id_bounds(
        diags, lib.arc_lut_fall_id.data, lib.num_luts, "lib.arc_lut_fall_id", "lib.luts"
    )
    _check_id_bounds(
        diags, lib.arc_slew_lut_rise_id.data, lib.num_luts, "lib.arc_slew_lut_rise_id", "lib.luts"
    )
    _check_id_bounds(
        diags, lib.arc_slew_lut_fall_id.data, lib.num_luts, "lib.arc_slew_lut_fall_id", "lib.luts"
    )
    _check_id_bounds(diags, lib.family_sig_str.data, num_strs, "lib.family_sig_str", "strings")
    _check_id_bounds(
        diags, lib.family_cells_csr.data, lib.num_cells, "lib.family_cells_csr", "lib.cells"
    )

    _check_id_bounds(diags, nl.mod_name_str.data, num_strs, "netlist.mod_name_str", "strings")
    _check_id_bounds(diags, nl.mod_inst_csr.data, nl.num_insts, "netlist.mod_inst_csr", "insts")
    _check_id_bounds(
        diags, nl.mod_port_pin_csr.data, nl.num_pins, "netlist.mod_port_pin_csr", "pins"
    )
    _check_id_bounds(diags, nl.inst_name_str.data, num_strs, "netlist.inst_name_str", "strings")
    _check_id_bounds(
        diags, nl.inst_lib_cell_id.data, lib.num_cells, "netlist.inst_lib_cell_id", "lib.cells"
    )
    _check_id_bounds(diags, nl.inst_mod_id.data, nl.num_mods, "netlist.inst_mod_id", "modules")
    _check_id_bounds(
        diags, nl.inst_master_mod_id.data, nl.num_mods, "netlist.inst_master_mod_id", "modules"
    )
    _check_id_bounds(
        diags, nl.inst_phy_id.data, phy.num_placements, "netlist.inst_phy_id", "physical.placements"
    )
    _check_id_bounds(
        diags, nl.inst_hier_parent_id.data, nl.num_insts, "netlist.inst_hier_parent_id", "insts"
    )
    _check_id_bounds(diags, nl.inst_pin_csr.data, nl.num_pins, "netlist.inst_pin_csr", "pins")
    _check_id_bounds(diags, nl.pin_name_str.data, num_strs, "netlist.pin_name_str", "strings")
    _check_id_bounds(diags, nl.pin_inst_id.data, nl.num_insts, "netlist.pin_inst_id", "insts")
    _check_id_bounds(
        diags, nl.pin_lib_pin_id.data, lib.num_pins, "netlist.pin_lib_pin_id", "lib.pins"
    )
    _check_id_bounds(diags, nl.pin_net_id.data, nl.num_nets, "netlist.pin_net_id", "nets")
    _check_id_bounds(
        diags, nl.pin_rc_node_id.data, par.num_nodes, "netlist.pin_rc_node_id", "parasitics.nodes"
    )
    _check_id_bounds(diags, nl.net_name_str.data, num_strs, "netlist.net_name_str", "strings")
    _check_id_bounds(diags, nl.net_drv_pin_id.data, nl.num_pins, "netlist.net_drv_pin_id", "pins")
    _check_id_bounds(
        diags,
        nl.net_rc_net_id.data,
        par.num_rc_nets,
        "netlist.net_rc_net_id",
        "parasitics.rc_nets",
    )
    _check_id_bounds(diags, nl.net_loads_csr.data, nl.num_pins, "netlist.net_loads_csr", "pins")

    _check_id_bounds(diags, con.clk_name_str.data, num_strs, "constraints.clk_name_str", "strings")
    _check_id_bounds(diags, con.clk_src_pin.data, nl.num_pins, "constraints.clk_src_pin", "pins")
    _check_id_bounds(
        diags, con.clk_master_id.data, con.num_clocks, "constraints.clk_master_id", "clocks"
    )
    _check_id_bounds(diags, con.io_pin_id.data, nl.num_pins, "constraints.io_pin_id", "pins")
    _check_id_bounds(diags, con.io_clk_id.data, con.num_clocks, "constraints.io_clk_id", "clocks")

    _check_id_bounds(
        diags, par.net_node_csr.data, par.num_nodes, "parasitics.net_node_csr", "parasitics.nodes"
    )
    _check_id_bounds(
        diags,
        par.net_res_csr.data,
        par.num_resistors,
        "parasitics.net_res_csr",
        "parasitics.resistors",
    )
    _check_id_bounds(
        diags, par.net_ccap_csr.data, par.num_ccaps, "parasitics.net_ccap_csr", "parasitics.ccaps"
    )
    _check_id_bounds(
        diags, par.node_rc_net_id.data, par.num_rc_nets, "parasitics.node_rc_net_id", "rc_nets"
    )
    _check_id_bounds(diags, par.node_pin_id.data, nl.num_pins, "parasitics.node_pin_id", "pins")
    _check_id_bounds(diags, par.res_u.data, par.num_nodes, "parasitics.res_u", "parasitics.nodes")
    _check_id_bounds(diags, par.res_v.data, par.num_nodes, "parasitics.res_v", "parasitics.nodes")
    _check_id_bounds(diags, par.ccap_u.data, par.num_nodes, "parasitics.ccap_u", "parasitics.nodes")
    _check_id_bounds(diags, par.ccap_v.data, par.num_nodes, "parasitics.ccap_v", "parasitics.nodes")

    _check_id_bounds(diags, phy.row_name_str.data, num_strs, "physical.row_name_str", "strings")
    _check_id_bounds(diags, phy.macro_name_str.data, num_strs, "physical.macro_name_str", "strings")
    _check_id_bounds(diags, phy.inst_id.data, nl.num_insts, "physical.inst_id", "insts")
    _check_id_bounds(diags, phy.inst_row_id.data, phy.num_rows, "physical.inst_row_id", "rows")
    _check_id_bounds(
        diags, phy.spare_pool_ids.data, nl.num_insts, "physical.spare_pool_ids", "insts"
    )
    _check_id_bounds(
        diags,
        phy.spatial_grid_buckets.data,
        phy.num_placements,
        "physical.spatial_grid_buckets",
        "physical.placements",
    )

    _check_id_bounds(diags, tg.v_pin_id.data, nl.num_pins, "timing.v_pin_id", "pins")
    _check_id_bounds(
        diags, tg.topo_order.data, tg.num_vertices, "timing.topo_order", "timing.vertices"
    )
    _check_id_bounds(
        diags, tg.crpr_parent.data, tg.num_vertices, "timing.crpr_parent", "timing.vertices"
    )
    _check_id_bounds(diags, tg.arc_u.data, tg.num_vertices, "timing.arc_u", "timing.vertices")
    _check_id_bounds(diags, tg.arc_v.data, tg.num_vertices, "timing.arc_v", "timing.vertices")

    # 4. Binary alive/mask flags and case values
    for flag_name, flag_arr in (
        ("lib.cell_alive", lib.cell_alive.data),
        ("lib.pin_alive", lib.pin_alive.data),
        ("lib.arc_alive", lib.arc_alive.data),
        ("netlist.mod_alive", nl.mod_alive.data),
        ("netlist.inst_alive", nl.inst_alive.data),
        ("netlist.pin_alive", nl.pin_alive.data),
        ("netlist.net_alive", nl.net_alive.data),
        ("constraints.clk_alive", con.clk_alive.data),
        ("constraints.io_alive", con.io_alive.data),
        ("constraints.exc_alive", con.exc_alive.data),
        ("parasitics.rc_alive", par.rc_alive.data),
        ("physical.inst_alive", phy.inst_alive.data),
        ("timing.v_is_fall", tg.v_is_fall.data),
        ("timing.dirty", tg.dirty.data),
        ("timing.arc_cut_loop_mask", tg.arc_cut_loop_mask.data),
        ("timing.arc_alive", tg.arc_alive.data),
    ):
        _check_binary_flag(diags, flag_arr, flag_name)

    if con.case_val.size > 0:
        cv = con.case_val.data
        bad_cv = np.nonzero((cv != CaseVal.UNSET) & (cv != CaseVal.ZERO) & (cv != CaseVal.ONE))[0]
        if bad_cv.size > 0:
            first = int(bad_cv[0])
            diags.append(
                Diag(
                    code="E_INV_FLAG_VALUE",
                    severity=DiagSeverity.ERROR,
                    message=f"constraints.case_val[{first}]={int(cv[first])} must be -1, 0, or 1",
                    entity_kind="constraints.case_val",
                    entity_id=first,
                )
            )

    # 5. Numeric / canonical unit bounds
    _check_non_negative(diags, lib.cell_area.data, "lib.cell_area")
    _check_non_negative(diags, lib.cell_leakage.data, "lib.cell_leakage")
    _check_non_negative(diags, lib.pin_cap_rise.data, "lib.pin_cap_rise")
    _check_non_negative(diags, lib.pin_cap_fall.data, "lib.pin_cap_fall")
    _check_non_negative(diags, par.pi_c1.data, "parasitics.pi_c1")
    _check_non_negative(diags, par.pi_r.data, "parasitics.pi_r")
    _check_non_negative(diags, par.pi_c2.data, "parasitics.pi_c2")
    _check_non_negative(diags, par.total_cap.data, "parasitics.total_cap")
    _check_non_negative(diags, par.node_gcap.data, "parasitics.node_gcap")
    _check_non_negative(diags, par.res_kohm.data, "parasitics.res_kohm")
    _check_non_negative(diags, par.ccap_pf.data, "parasitics.ccap_pf")

    if lib.num_libs > 0 and len(lib.lib_slew_thresh_lo) == len(lib.lib_slew_thresh_hi):
        lo = lib.lib_slew_thresh_lo.data
        hi = lib.lib_slew_thresh_hi.data
        bad_slew = np.nonzero(
            (~np.isfinite(lo)) | (~np.isfinite(hi)) | (lo < 0.0) | (hi > 1.0) | (lo >= hi)
        )[0]
        if bad_slew.size > 0:
            first = int(bad_slew[0])
            diags.append(
                Diag(
                    code="E_INV_NUMERIC",
                    severity=DiagSeverity.ERROR,
                    message=(
                        f"lib slew thresholds [{first}] invalid: lo={float(lo[first])}, "
                        f"hi={float(hi[first])}"
                    ),
                    entity_kind="lib.slew_thresh",
                    entity_id=first,
                )
            )

    if lib.num_libs > 0:
        volts = lib.lib_nom_voltage.data
        bad_v = np.nonzero((~np.isnan(volts)) & ((~np.isfinite(volts)) | (volts <= 0.0)))[0]
        if bad_v.size > 0:
            first = int(bad_v[0])
            diags.append(
                Diag(
                    code="E_INV_NUMERIC",
                    severity=DiagSeverity.ERROR,
                    message=f"lib.lib_nom_voltage[{first}]={float(volts[first])} must be > 0.0",
                    entity_kind="lib.lib_nom_voltage",
                    entity_id=first,
                )
            )

    for delay_name, d_arr in (
        ("timing.arc_d_min", tg.arc_d_min.data),
        ("timing.arc_d_max", tg.arc_d_max.data),
    ):
        if d_arr.size > 0:
            finite = np.isfinite(d_arr)
            bad_inf = np.nonzero((~np.isnan(d_arr)) & (~finite))[0]
            if bad_inf.size > 0:
                first = int(bad_inf[0])
                diags.append(
                    Diag(
                        code="E_INV_DELAY_BOUND",
                        severity=DiagSeverity.ERROR,
                        message=f"{delay_name}[{first}] must be finite or NaN",
                        entity_kind=delay_name,
                        entity_id=first,
                    )
                )
            bad_d = np.nonzero(finite & ((d_arr < DELAY_MIN_PS) | (d_arr > DELAY_MAX_PS)))[0]
            if bad_d.size > 0:
                first = int(bad_d[0])
                diags.append(
                    Diag(
                        code="E_INV_DELAY_BOUND",
                        severity=DiagSeverity.ERROR,
                        message=(
                            f"{delay_name}[{first}]={float(d_arr[first])} outside "
                            f"[{DELAY_MIN_PS}, {DELAY_MAX_PS}] ps"
                        ),
                        entity_kind=delay_name,
                        entity_id=first,
                    )
                )

    # 6. Physical die_box bounds
    if phy.die_box is not None:
        x0, y0, x1, y1 = phy.die_box
        if (
            not all(math.isfinite(c) for c in (x0, y0, x1, y1))
            or x0 >= x1
            or y0 >= y1
        ):
            diags.append(
                Diag(
                    code="E_INV_DIE_BOX",
                    severity=DiagSeverity.ERROR,
                    message=f"physical.die_box={phy.die_box} must be finite with x0<x1 and y0<y1",
                    entity_kind="physical.die_box",
                )
            )
        elif phy.num_placements > 0 and len(phy.inst_x) == phy.num_placements:
            if len(phy.inst_y) == phy.num_placements and len(phy.inst_status) == phy.num_placements:
                if len(phy.inst_alive) == phy.num_placements:
                    placed = (phy.inst_alive.data == 1) & (
                        phy.inst_status.data != PlaceStatus.UNPLACED
                    )
                    xs = phy.inst_x.data
                    ys = phy.inst_y.data
                    oob = placed & (
                        (~np.isfinite(xs))
                        | (~np.isfinite(ys))
                        | (xs < x0)
                        | (xs > x1)
                        | (ys < y0)
                        | (ys > y1)
                    )
                    bad_p = np.nonzero(oob)[0]
                    if bad_p.size > 0:
                        first = int(bad_p[0])
                        diags.append(
                            Diag(
                                code="E_INV_DIE_BOX",
                                severity=DiagSeverity.ERROR,
                                message=(
                                    f"physical placement[{first}]=({float(xs[first])}, "
                                    f"{float(ys[first])}) outside die_box={phy.die_box}"
                                ),
                                entity_kind="physical.placements",
                                entity_id=first,
                            )
                        )

    # 7. Tombstone reference consistency (only when array lengths are valid)
    if (
        len(nl.pin_alive) == nl.num_pins
        and len(nl.pin_inst_id) == nl.num_pins
        and len(nl.inst_alive) == nl.num_insts
    ):
        p_inst = nl.pin_inst_id.data
        alive_pins_with_inst = (nl.pin_alive.data == 1) & (p_inst != INVALID_ID_U32)
        in_range = p_inst < np.uint32(nl.num_insts)
        check_idx = np.nonzero(alive_pins_with_inst & in_range)[0]
        if check_idx.size > 0:
            dead_parent = check_idx[nl.inst_alive.data[p_inst[check_idx]] == 0]
            if dead_parent.size > 0:
                first = int(dead_parent[0])
                diags.append(
                    Diag(
                        code="E_INV_TOMBSTONED_REF",
                        severity=DiagSeverity.ERROR,
                        message=(
                            f"alive pin[{first}] references tombstoned "
                            f"inst[{int(p_inst[first])}]"
                        ),
                        entity_kind="netlist.pins",
                        entity_id=first,
                    )
                )

    if (
        len(nl.net_alive) == nl.num_nets
        and len(nl.net_drv_pin_id) == nl.num_nets
        and len(nl.pin_alive) == nl.num_pins
    ):
        drv = nl.net_drv_pin_id.data
        alive_nets_with_drv = (nl.net_alive.data == 1) & (drv != INVALID_ID_U32)
        in_range = drv < np.uint32(nl.num_pins)
        check_idx = np.nonzero(alive_nets_with_drv & in_range)[0]
        if check_idx.size > 0:
            dead_drv = check_idx[nl.pin_alive.data[drv[check_idx]] == 0]
            if dead_drv.size > 0:
                first = int(dead_drv[0])
                diags.append(
                    Diag(
                        code="E_INV_TOMBSTONED_REF",
                        severity=DiagSeverity.ERROR,
                        message=(
                            f"alive net[{first}] has tombstoned driver pin[{int(drv[first])}]"
                        ),
                        entity_kind="netlist.nets",
                        entity_id=first,
                    )
                )

    if (
        len(nl.net_alive) == nl.num_nets
        and len(nl.pin_alive) == nl.num_pins
        and nl.net_loads_csr.num_rows == nl.num_nets
        and int(nl.net_loads_csr.offsets[-1]) == nl.net_loads_csr.num_items
    ):
        off = nl.net_loads_csr.offsets
        loads = nl.net_loads_csr.data
        alive_nids = np.nonzero(nl.net_alive.data == 1)[0]
        for nid in alive_nids:
            row = loads[int(off[nid]) : int(off[nid + 1])]
            in_range_loads = row[row < np.uint32(nl.num_pins)]
            if in_range_loads.size > 0:
                dead_mask = nl.pin_alive.data[in_range_loads] == 0
                if bool(np.any(dead_mask)):
                    dead_pin = int(in_range_loads[np.nonzero(dead_mask)[0][0]])
                    diags.append(
                        Diag(
                            code="E_INV_TOMBSTONED_REF",
                            severity=DiagSeverity.ERROR,
                            message=(
                                f"alive net[{int(nid)}] references tombstoned load pin[{dead_pin}]"
                            ),
                            entity_kind="netlist.nets",
                            entity_id=int(nid),
                        )
                    )
                    break

    return diags


__all__ = [
    "ArcKind",
    "BlockageKind",
    "CANONICAL_UNITS",
    "CSRList",
    "CaseVal",
    "ClkId",
    "ConstraintStore",
    "DEFAULT_GROWTH_FACTOR",
    "DEFAULT_MIN_CAPACITY",
    "DELAY_MAX_PS",
    "DELAY_MIN_PS",
    "DesignDB",
    "Diag",
    "DiagSeverity",
    "ExcId",
    "ExcKind",
    "FamilyId",
    "GrowableArray",
    "INVALID_ID",
    "INVALID_ID_U32",
    "InstFlags",
    "InstId",
    "LibArcId",
    "LibCellId",
    "LibId",
    "LibPinId",
    "LibStore",
    "LutId",
    "MacroId",
    "MimGroupId",
    "ModuleId",
    "NetFlags",
    "NetId",
    "NetlistStore",
    "Orient",
    "ParasiticStore",
    "ParseError",
    "PhyId",
    "PhysicalStore",
    "PinDir",
    "PinFlags",
    "PinId",
    "PlaceStatus",
    "RcMode",
    "RcNetId",
    "RcNodeId",
    "RowId",
    "SCHEMA_VERSION",
    "SiteId",
    "StrId",
    "StringInterner",
    "TimingArcId",
    "TimingGraph",
    "UnitConverter",
    "VertexId",
    "validate_invariants",
]
