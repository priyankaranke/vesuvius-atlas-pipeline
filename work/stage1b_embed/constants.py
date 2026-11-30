"""Shared constants, 13-direction 2-vx affinity offset table, and schema definitions for Stage 1B."""
from __future__ import annotations

from typing import Dict, Tuple

# Canonical 13 half-neighborhood 3D offsets in (dz, dy, dx) order (first non-zero > 0).
# Every 26-connected neighbor delta is either in this table or its negation is.
AFFINITY_OFFSETS_ZYX: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 1),    # 0: +X (6-conn)
    (0, 1, -1),   # 1: +Y, -X
    (0, 1, 0),    # 2: +Y (6-conn)
    (0, 1, 1),    # 3: +Y, +X
    (1, -1, -1),  # 4: +Z, -Y, -X
    (1, -1, 0),   # 5: +Z, -Y
    (1, -1, 1),   # 6: +Z, -Y, +X
    (1, 0, -1),   # 7: +Z, -X
    (1, 0, 0),    # 8: +Z (6-conn)
    (1, 0, 1),    # 9: +Z, +X
    (1, 1, -1),   # 10: +Z, +Y, -X
    (1, 1, 0),    # 11: +Z, +Y
    (1, 1, 1),    # 12: +Z, +Y, +X
)

OFFSET_TO_CHANNEL: Dict[Tuple[int, int, int], int] = {
    off: idx for idx, off in enumerate(AFFINITY_OFFSETS_ZYX)
}

DEFAULT_VAL_SCROLLS: Tuple[str, ...] = ("PHerc0257", "PHerc0358", "PHerc0826")
DEFAULT_EMBED_DIM: int = 16
DEFAULT_AFFINITY_SIGMA: float = 1.0
IGNORE_INST_ID: int = 255
