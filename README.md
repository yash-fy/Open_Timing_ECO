# Open_Timing_ECO

Standalone, clean-room, permissively licensed (`Apache-2.0 OR MIT`) signoff static timing analysis (STA) and physically-aware Auto-ECO engine.

Architecture baseline: `OECO-ARCH-001 · v1.0.0-FROZEN` — see [OpenECO_Frozen_Architecture_Blueprint_v1.0.pdf](OpenECO_Frozen_Architecture_Blueprint_v1.0.pdf).

## Current Status

- **Phase 0 (`v0.0-base`)**: Repository scaffold, strict acyclic layer DAG AST linter, `OpenECO-DB` SoA schema (`openeco/db/schema.py`), golden fixture specs (`tests/golden/g01`–`g05`), and offline OpenSTA oracle stub (`tests/verify_opensta.py`).
- Core track: **Python 3.12+ with NumPy Structure-of-Arrays (SoA)** (structured for optional Rust/C++20 hot kernels in Phase 6).

## Frozen Architecture Principles

1. **100% Standalone & Clean-Room**: Zero runtime imports, bindings, or calls to OpenSTA, OpenDB, OpenROAD, or GPL code inside `openeco/`. OpenSTA is used strictly as an offline verification oracle (`tests/verify_opensta.py`) and independent downstream consumer of emitted ECO scripts.
2. **Single Source of Truth (`OpenECO-DB`)**: Flat typed NumPy SoA arrays indexed by dense `uint32` IDs (`INVALID_ID = 0xFFFFFFFF`), CSR adjacency lists, `StringInterner`, and tombstone `alive` bitmasks.
3. **Canonical Internal Units**: Every parsed value is converted once at ingest:

| Quantity | Unit | Dtype | Validation Bound |
| :--- | :--- | :--- | :--- |
| Time / Delay / Slew | `ps` | `float64` | `[-1e4, 1e8]` for delay |
| Capacitance | `pF` | `float64` | `>= 0.0` |
| Resistance | `kΩ` | `float64` | `>= 0.0` |
| Voltage | `V` | `float64` | `> 0.0` |
| Leakage Power | `nW` | `float64` | `>= 0.0` |
| Length / Coords | `µm` | `float64` | finite, inside `die_box` |
| Cell Area | `µm²` | `float64` | `>= 0.0` |

4. **Deterministic Grammars Only**: No regex report scraping.
5. **Transactional Undo Journal**: No magic-number ECO heuristics; speculative moves roll back in O(local cone).
6. **Independent Offline Oracle**: Pre-ECO parity and post-ECO patch replay equivalence verified externally.
7. **Fail-Loud Diagnostics**: Zero bare `except:` or `except ...: pass`.

## Package Layout (34 Named Modules)

```text
openeco/
├── __init__.py
├── db/              # L0 (5): schema, journal, binding, mim_tracker, checkpoint
├── parsers/         # L1 (5): liberty, verilog, sdc, spef, lef_def
├── engine/          # L2 (6): delay_calc, timing_graph, incremental, pba, drv, si
├── dmsa/            # L3 (3): manager, worker, session
├── eco/             # L4 (8): options, transforms, rc_split, physical_legalizer,
│                    #         drc_fixer, timing_fixer, power_fixer, diagnostics
├── rollout/         # L5 (6): change_list, incremental_loop, emitters/{opensta_tcl,
│                    #         generic_pt_tcl, openroad_tcl, verilog_patch}
└── cli/             # L5 (1): main
tests/
├── golden/          # g01–g05 placeholder specs
├── unit/            # Unit tests + AST layer DAG linter
└── verify_opensta.py
```

## Development & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pytest ruff

ruff check openeco tests
pytest -v
```

## Repository Hygiene

- Do **not** commit `proj/` (commercial/Cadence-generated benchmark files), `local_benchmarks/`, `.oedb`/`.oecos` binaries, or editor swap files.
- Final `LICENSE` selection (`Apache-2.0` vs `MIT`) is recorded at architecture freeze sign-off.
