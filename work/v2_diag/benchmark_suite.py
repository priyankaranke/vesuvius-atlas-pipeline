#!/usr/bin/env python3
"""Locked 2-Slab PHerc0211 Benchmark Suite (`benchmark_suite.py`).

Defines the two canonical 1280-vx-tall (shape 1280x5120x6400 = 20 macro-tiles,
exact 640-cube phase-aligned with `pherc0211_full`) PHerc0211 benchmark slabs
so every agent tests Stage 1, Stage 2, TTA, synth-deform, bootstrap, and
fast-refit hypotheses strictly apples-to-apples.

Usage:
  python benchmark_suite.py           # print locked slab definitions & CLI flags
  python benchmark_suite.py --json    # emit JSON spec
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional, Tuple

PHERC0211_SCAN_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
)
PHERC0211_VOXEL_UM = 9.362
PHERC0211_FULL_SHAPE_ZYX = (19416, 7948, 7948)

SLABS: Dict[str, Dict[str, Any]] = {
    "A": {
        "key": "A",
        "name": "Slab A — High-Value Ink / ScrollFiesta Zone",
        "slab_idx": 6,
        # Exact 1280-aligned & 640-aligned, shape=(1280, 5120, 6400) = 20 macro-tiles, 76 active cubes
        # 100% strictly inside ScrollFiesta First Letters region Z=[6656, 10752)
        "bbox_zyx": (7680, 8960, 1280, 6400, 0, 6400),
        "shape_zyx": (1280, 5120, 6400),
        "cube_z_range": (12, 14),
        "active_cubes_v1": 76,
        "atlas15k_patches": 27,
        "role": (
            "Regression guard + continuity/ink ceiling push. Clean mid-scroll geometry "
            "(562 frags/cube, 77.9% band cov in v1 full, 8,211 mm^2 Studio Ink at 15.5% density). "
            "Target: push cov_band 78% -> 90%+, mm2/cube 17 -> 28+, purity >= 0.99, Studio Ink up."
        ),
    },
    "B": {
        "key": "B",
        "name": "Slab B — Hard Tight-Wrap Shattering & Inner-Bend Pocket",
        "slab_idx": 9,
        # Exact match to historical calibration run `pherc0211_cal_surface_model_v32`!
        # Exact 640-aligned with shape=(1280, 5120, 6400) = 20 macro-tiles, 112 active cubes
        "bbox_zyx": (11520, 12800, 640, 5760, 640, 7040),
        "shape_zyx": (1280, 5120, 6400),
        "cube_z_range": (18, 20),
        "active_cubes_v1": 112,
        "atlas15k_patches": 0,
        "role": (
            "Primary bottleneck benchmark (representative of entire upper half Z=[11520,19200) = "
            "53% of PHerc0211 papyrus!). Tight compressed wraps + lower-right inner-bend dark pocket + "
            "0 ATLAS-15k patches: v1 shatters into 2,665 frags/cube (4.7x Slab A), 6,550 splits/cube, "
            "19.2% full-scroll band cov (34% standalone 600-sheet), YET has 17.1% Studio Ink density! "
            "Target: crush frags/cube 2,665 -> <1,000, double ge50mm2_cm2 & cov_band, maintain purity >= 0.985."
        ),
    },
}


def infer_slab_from_bbox(bbox_zyx: Tuple[int, int, int, int, int, int]) -> Optional[str]:
    """Match a standalone slab run bbox (z0, z1, y0, y1, x0, x1) to 'A' or 'B'."""
    z0, z1 = int(bbox_zyx[0]), int(bbox_zyx[1])
    for k, spec in SLABS.items():
        sz0, sz1 = spec["bbox_zyx"][0], spec["bbox_zyx"][1]
        if z0 == sz0 and z1 == sz1:
            return k
    return None


def bbox_cli_args(slab_key: str) -> str:
    b = SLABS[slab_key.upper()]["bbox_zyx"]
    return f"--bbox {b[0]} {b[1]} {b[2]} {b[3]} {b[4]} {b[5]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked 2-Slab PHerc0211 Benchmark Suite")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.json:
        print(json.dumps({
            "scroll": "PHerc0211",
            "scan_url": PHERC0211_SCAN_URL,
            "voxel_um": PHERC0211_VOXEL_UM,
            "slabs": SLABS,
        }, indent=2))
        return
    print("=== PHerc0211 Baseline v2 — Locked 2-Slab Benchmark Suite ===")
    for k, s in SLABS.items():
        b = s["bbox_zyx"]
        print(f"\n[{k}] {s['name']}")
        print(f"    bbox_zyx  : Z=[{b[0]}, {b[1]}), Y=[{b[2]}, {b[3]}), X=[{b[4]}, {b[5]})  shape={s['shape_zyx']}")
        print(f"    CLI       : {bbox_cli_args(k)}")
        print(f"    cubes/GT  : {s['active_cubes_v1']} active 640^3 cubes | {s['atlas15k_patches']} ATLAS-15k patches")
        print(f"    role      : {s['role']}")


if __name__ == "__main__":
    main()
