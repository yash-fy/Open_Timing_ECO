# OpenECO Golden Benchmark Specs (`g01`–`g05`)

These five directories hold Phase 0 placeholder specifications corresponding to the mandatory analytical golden suite frozen in `OECO-ARCH-001 · v1.0.0-FROZEN` (Page 15).

| ID | Directory | Physics / Bug Locked Down | Phases | RC Mode |
| :--- | :--- | :--- | :--- | :--- |
| `g01` | `g01_inv_chain/` | Hand-solved 2D NLDM bilinear interp, 10/90 ↔ 20/80 slew scaling, setup/hold slack math | P0–P2 | `ZERO` |
| `g02` | `g02_fanout_sideload/` | Hand-solved upsize `Cin` ripple onto predecessor & side-load sibling slowdown | P2–P4 | `ZERO` |
| `g03` | `g03_reconvergent_pba/` | Hand-solved GBA false violation (-35 ps) vs exact PBA (+12 ps) slew coupling + CRPR credit | P2, P5 | `ZERO` |
| `g04` | `g04_rc_pi_ceff/` | Hand-solved O'Brien–Savarino π-model, resistive shielding `Ceff`, D2M, PERI, coupling cap | P2 | `SPEF` |
| `g05` | `g05_exceptions_mim/` | Hand-solved MCP/false-path/min-max precedence, case analysis, comb loop cut, nested MIM | P1–P3 | `ZERO` |

External real benchmarks referenced by the blueprint (`proj/dma_mac_m` and open-PDK physical suite `Sky130HD` / `Nangate45` / `ASAP7`) are kept out of this placeholder table; `proj/` is explicitly gitignored.
