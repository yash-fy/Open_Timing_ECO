# Contributing to OpenECO

OpenECO follows the frozen baseline specification `OECO-ARCH-001 · v1.0.0-FROZEN` ([OpenECO_Frozen_Architecture_Blueprint_v1.0.pdf](OpenECO_Frozen_Architecture_Blueprint_v1.0.pdf)). Changes to the layer DAG, SoA ID contract, canonical units, or phase order require a blueprint revision (`v1.1`).

## Non-Negotiable Rules

1. **Clean-Room Core**: Never import, bind, vendor, or invoke OpenSTA, OpenDB, OpenROAD, commercial EDA tools, or GPL-licensed code inside `openeco/`. External tools are invoked only inside `tests/verify_opensta.py` or as standalone downstream consumers of emitted files.
2. **Single Indigenous Database (`OpenECO-DB`)**: All runtime state lives in flat typed NumPy SoA arrays indexed by dense `uint32` IDs (`INVALID_ID = 0xFFFFFFFF`), CSR `(offsets, data)` lists, `StringInterner`, and tombstone `alive` bitmasks. Do not compact IDs mid-run.
3. **Canonical Units**: Convert all inputs once at parse time into `ps`, `pF`, `kΩ`, `V`, `nW`, `µm`, and `µm²`. Validate via `UnitConverter` (reject `NaN`, `Inf`, booleans, and out-of-domain values).
4. **No Regex Report Scraping**: Parsers must use deterministic lexers and grammars.
5. **No Magic-Number ECO Heuristics**: Timing impact must be evaluated through the engine and undo journal rather than ad-hoc multipliers.
6. **Fail Loudly**: Never use bare `except:` or `except ...: pass`. Emit structured diagnostic codes for unsupported syntax, loops, missing macros, or unfixable violations.
7. **No Legacy `proj/` Commits**: Keep `proj/`, `local_benchmarks/`, `.oedb`, `.oecos`, and swap files untracked (enforced by `.gitignore`).

## Strict Acyclic Layer DAG

Enforced automatically by `tests/unit/test_layer_dag.py`:

| Layer | May Import From | Forbidden Imports |
| :--- | :--- | :--- |
| `db/` | stdlib, `numpy` only | `parsers/`, `engine/`, `eco/`, `dmsa/`, `rollout/`, `cli/` |
| `parsers/` | `db/schema.py` | `engine/`, `eco/`, `dmsa/`, `rollout/`, `cli/`, other `db/` modules |
| `engine/` | `db/` | `parsers/`, `eco/`, `dmsa/`, `rollout/`, `cli/` |
| `dmsa/` | `db/`, `engine/`, `eco/transforms.py` | `parsers/`, `rollout/`, `cli/`, other `eco/` modules |
| `eco/` | `db/`, `engine/`, `dmsa/` (iface), `rollout/change_list.py` | `parsers/`, `cli/`, other `rollout/` modules |
| `rollout/` | `db/`, `parsers/spef.py` (overlay), `eco/`, `dmsa/` | `cli/`, `tests/`, other `parsers/` modules |
| `cli/` | all public facades (`db`, `parsers`, `engine`, `dmsa`, `eco`, `rollout`) | `tests/verify_opensta.py` |
| `tests/` | invokes `openeco` CLI/API & external `sta` separately | must never be imported by `openeco/` |

## Workflow & Checks

- Create a feature branch per task/phase (e.g., `feat/p0-foundation`).
- Keep files LF-terminated (`.gitattributes`).
- Run before opening a PR:

```bash
ruff check openeco tests
pytest -v
```

- Every module in `openeco/` corresponds 1:1 to a blueprint specification card in Part IV; avoid undocumented glue files or hidden singletons.
