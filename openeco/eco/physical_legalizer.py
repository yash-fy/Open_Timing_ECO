"""Open-site snapping legalizer and Freeze-Silicon spare-cell binding.

Layer: L4 (eco)
Phase: P3 (stub in P0)
Blueprint: OECO-ARCH-001 Part IV-E — openeco/eco/physical_legalizer.py

Contract:
- Spiral expanding search over spatial grid buckets verifying row_occ_bitmap,
  row symmetry, padding, and blockages; 1:1 spare binding in FREEZE_SILICON.
- APIs: find_legal_site(target_xy, cell_id, max_disp, db),
  bind_spare(target_xy, cell_id, max_disp, db),
  check_in_place_resize(inst_id, new_cell_id).
"""

from __future__ import annotations

__all__: list[str] = []
