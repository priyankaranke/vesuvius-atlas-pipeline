#!/usr/bin/env python3
"""PHerc0211 Full-Height Coverage, Continuity & Fragmentation Forensic Audit.

Pure CPU read-only analysis (strict single-thread BLAS/OpenMP per worker, <=12 workers).
Never modifies any live run directory.

Measures:
  1. Full-height Z-by-Z (16 x 1280-vx slabs) + 5-ring Radial audit on `pherc0211_full`:
     - CT scroll mask volume (`ct_mask > 0`), Stage 1 `band >= 0.35`, `band >= 0.50`,
       weak band `0.15 <= band < 0.35`, and band dropout rate.
     - Per-slab `extract_fragments` stats: active cubes, fragments/cube, splits/cube,
       NMS ridge voxels vs kept fragment voxels (`--min-voxels 600` cull rate),
       fragment size distribution, and face-reachability (trapped vs <120 vs >=120 vx).
     - Per-slab `stitch_raccords` & `export` stats: total area, >=20mm2, >=50mm2, >=100mm2,
       top-1200 exported area, largest sheet, median sheet size, and Studio Ink by Z-slab.
     - Exact exported-mesh 4-vx voxel coverage % of `band >= 0.35` (within ±6 vx) and
       of `ct_mask > 0` (within ±8-10 vx), plus extracted-fragment coverage % on key slabs.
  2. Global Export Cutoff Curve (top-600, 1200, 2400, 4000, 6000, >=20mm2, all).
  3. Cross-Scroll Side-by-Side Comparison:
     PHerc0211_full vs PHerc0211_cal_v32 vs PHerc0800_demo_v3 vs PHerc0257_demo_embed.
  4. Cube-Face Stitch Rejection Funnel Probe on 60 dense shared faces across Z=[6400,12800):
     exact breakdown of geom tol vs normal angle vs min_voxels<120 vs recall<0.25 vs
     embed veto vs 1-to-1 reciprocity vs UF conflict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict single-threaded BLAS/OpenMP before importing numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import tifffile
import zarr


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Extract Cube Meta Audit (reads ONLY meta_json from every active cube npz)
# ---------------------------------------------------------------------------

def _read_cube_meta_worker(args: Tuple[str, int]) -> Optional[Dict[str, Any]]:
    cube_path, slab_z = args
    p = Path(cube_path)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
    except Exception:
        return None

    cid = meta["cube_id"]
    cb = meta["core_bounds_zyx"]
    core_z0 = cb[0][0] if isinstance(cb[0], (list, tuple)) else cb[0]
    slab_idx = int(core_z0 // slab_z)
    frags = meta.get("fragments", [])
    n_ridge = int(meta.get("n_ridge_voxels", 0))
    n_micro = int(meta.get("n_micro_patches", 0))
    n_splits = int(meta.get("n_splits", 0))
    n_cl = len(meta.get("cannot_link_pairs", []))

    kept_core_vx = 0
    kept_total_vx = 0
    total_area_mm2 = 0.0

    # Area bins: <0.5, 0.5-1, 1-2, 2-5, 5-10, 10-20, >=20 mm2
    area_edges = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    bin_cnt = [0] * 7
    bin_area = [0.0] * 7

    # Face reachability: 0 strip vx (trapped), 1..119 (too small for stitch), >=120 (stitchable)
    face_cat_cnt = [0, 0, 0]
    face_cat_area = [0.0, 0.0, 0.0]

    # Residual self-stack hits
    n_self_stack = 0

    for f in frags:
        a = float(f.get("area_mm2", 0.0))
        cv = int(f.get("n_core_voxels", 0))
        tv = int(f.get("n_total_voxels", cv))
        kept_core_vx += cv
        kept_total_vx += tv
        total_area_mm2 += a
        if int(f.get("residual_self_stack_hits", 0)) > 0:
            n_self_stack += 1

        bi = 6
        for idx, edge in enumerate(area_edges):
            if a < edge:
                bi = idx
                break
        bin_cnt[bi] += 1
        bin_area[bi] += a

        fvc = f.get("face_voxel_counts", {})
        max_fv = max((int(v) for v in fvc.values()), default=0)
        if max_fv == 0:
            fc = 0
        elif max_fv < 120:
            fc = 1
        else:
            fc = 2
        face_cat_cnt[fc] += 1
        face_cat_area[fc] += a

    return {
        "cube_id": cid,
        "slab_idx": slab_idx,
        "n_ridge_voxels": n_ridge,
        "n_micro_patches": n_micro,
        "n_splits": n_splits,
        "n_cannot_link": n_cl,
        "n_fragments": len(frags),
        "kept_core_vx": kept_core_vx,
        "kept_total_vx": kept_total_vx,
        "total_area_mm2": total_area_mm2,
        "bin_cnt": bin_cnt,
        "bin_area": bin_area,
        "face_cat_cnt": face_cat_cnt,
        "face_cat_area": face_cat_area,
        "n_self_stack": n_self_stack,
        "superpatch_stats": meta.get("superpatch_stats", {}),
    }


def audit_extract_cubes(extract_dir: Path, slab_z: int, workers: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    em = json.loads((extract_dir / "extract_manifest.json").read_text())
    active_paths = [
        (str(extract_dir / c["file"]), slab_z)
        for c in em["cubes"]
        if int(c.get("n_fragments", 0)) > 0
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        results = [r for r in ex.map(_read_cube_meta_worker, active_paths, chunksize=16) if r is not None]

    per_slab: Dict[int, Dict[str, Any]] = {}
    def _empty():
        return {
            "active_cubes": 0,
            "n_ridge_voxels": 0,
            "kept_core_vx": 0,
            "kept_total_vx": 0,
            "n_micro_patches": 0,
            "n_splits": 0,
            "n_cannot_link": 0,
            "n_fragments": 0,
            "total_area_mm2": 0.0,
            "bin_cnt": [0] * 7,
            "bin_area": [0.0] * 7,
            "face_cat_cnt": [0, 0, 0],
            "face_cat_area": [0.0, 0.0, 0.0],
            "n_self_stack": 0,
        }

    tot = _empty()
    for r in results:
        s = r["slab_idx"]
        if s not in per_slab:
            per_slab[s] = _empty()
        for tgt in (per_slab[s], tot):
            tgt["active_cubes"] += 1
            tgt["n_ridge_voxels"] += r["n_ridge_voxels"]
            tgt["kept_core_vx"] += r["kept_core_vx"]
            tgt["kept_total_vx"] += r["kept_total_vx"]
            tgt["n_micro_patches"] += r["n_micro_patches"]
            tgt["n_splits"] += r["n_splits"]
            tgt["n_cannot_link"] += r["n_cannot_link"]
            tgt["n_fragments"] += r["n_fragments"]
            tgt["total_area_mm2"] += r["total_area_mm2"]
            tgt["n_self_stack"] += r["n_self_stack"]
            for i in range(7):
                tgt["bin_cnt"][i] += r["bin_cnt"][i]
                tgt["bin_area"][i] += r["bin_area"][i]
            for i in range(3):
                tgt["face_cat_cnt"][i] += r["face_cat_cnt"][i]
                tgt["face_cat_area"][i] += r["face_cat_area"][i]

    dt = time.perf_counter() - t0
    print(f"[audit] extract cube metas ({len(results)} active cubes) in {dt:.1f}s", flush=True)
    return {"total": tot, "per_slab": per_slab, "params": em.get("params", {}), "elapsed_s": round(dt, 2)}


# ---------------------------------------------------------------------------
# 2. Exported .tifxyz Rasterization onto 4-vx Grid
# ---------------------------------------------------------------------------

def _rasterize_tifxyz_worker(args: Tuple[str, int, int, int, int]) -> Tuple[str, np.ndarray]:
    """Read one .tifxyz directory, bilinearly upsample valid quads 3x, return unique 4-vx coords (N, 3) uint16."""
    tdir_s, stride, D, H, W = args
    tdir = Path(tdir_s)
    name = tdir.name.replace(".tifxyz", "")
    x = tifffile.imread(str(tdir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(tdir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(tdir / "z.tif")).astype(np.float32)
    mp = tdir / "mask.tif"
    if mp.exists():
        m = tifffile.imread(str(mp)) > 0
    else:
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ((x != 0) | (y != 0) | (z != 0))
    m = m & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    pts_z = []
    pts_y = []
    pts_x = []

    # Direct valid vertices
    if m.any():
        pts_z.append(z[m])
        pts_y.append(y[m])
        pts_x.append(x[m])

    # Valid quads upsampled at (1/3, 2/3) x (1/3, 2/3) + edge midpoints -> spacing ~3.3 vx (< 4 vx grid!)
    if m.shape[0] >= 2 and m.shape[1] >= 2:
        q = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
        if q.any():
            z00, z01, z10, z11 = z[:-1, :-1][q], z[:-1, 1:][q], z[1:, :-1][q], z[1:, 1:][q]
            y00, y01, y10, y11 = y[:-1, :-1][q], y[:-1, 1:][q], y[1:, :-1][q], y[1:, 1:][q]
            x00, x01, x10, x11 = x[:-1, :-1][q], x[:-1, 1:][q], x[1:, :-1][q], x[1:, 1:][q]
            # 3x3 interior/edge grid per quad (skip (0,0) already included)
            uvs = [(0.0, 0.333), (0.0, 0.667), (0.333, 0.0), (0.333, 0.333), (0.333, 0.667),
                   (0.667, 0.0), (0.667, 0.333), (0.667, 0.667)]
            for u, v in uvs:
                w00 = (1.0 - u) * (1.0 - v)
                w01 = (1.0 - u) * v
                w10 = u * (1.0 - v)
                w11 = u * v
                pts_z.append(w00 * z00 + w01 * z01 + w10 * z10 + w11 * z11)
                pts_y.append(w00 * y00 + w01 * y01 + w10 * y10 + w11 * y11)
                pts_x.append(w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11)

    if not pts_z:
        return name, np.empty((0, 3), dtype=np.uint16)

    az = np.concatenate(pts_z)
    ay = np.concatenate(pts_y)
    ax = np.concatenate(pts_x)

    D4 = (D + stride - 1) // stride
    H4 = (H + stride - 1) // stride
    W4 = (W + stride - 1) // stride

    iz = np.clip((az / stride).astype(np.int32), 0, D4 - 1)
    iy = np.clip((ay / stride).astype(np.int32), 0, H4 - 1)
    ix = np.clip((ax / stride).astype(np.int32), 0, W4 - 1)

    # Deduplicate per sheet via packed 64-bit key
    keys = (iz.astype(np.int64) << 24) | (iy.astype(np.int64) << 12) | ix.astype(np.int64)
    uk = np.unique(keys)
    out = np.empty((len(uk), 3), dtype=np.uint16)
    out[:, 0] = (uk >> 24).astype(np.uint16)
    out[:, 1] = ((uk >> 12) & 0xFFF).astype(np.uint16)
    out[:, 2] = (uk & 0xFFF).astype(np.uint16)
    return name, out


def load_exported_grid_points(
    tifxyz_dir: Path,
    shape_zyx: Tuple[int, int, int],
    stride: int,
    slab_z: int,
    workers: int,
) -> Dict[int, List[np.ndarray]]:
    """Rasterize all .tifxyz in dir and bucket 4-vx coords by Z-slab."""
    t0 = time.perf_counter()
    D, H, W = shape_zyx
    dirs = sorted(p for p in tifxyz_dir.iterdir() if p.is_dir() and p.name.endswith(".tifxyz"))
    jobs = [(str(d), stride, D, H, W) for d in dirs]
    slab_z4 = slab_z // stride
    by_slab: Dict[int, List[np.ndarray]] = defaultdict(list)
    total_pts = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for _name, pts in ex.map(_rasterize_tifxyz_worker, jobs, chunksize=8):
            if len(pts) == 0:
                continue
            total_pts += len(pts)
            slabs = pts[:, 0].astype(np.int32) // slab_z4
            us = np.unique(slabs)
            for s in us.tolist():
                by_slab[s].append(pts[slabs == s])

    dt = time.perf_counter() - t0
    print(f"[audit] rasterized {len(dirs)} .tifxyz -> {total_pts:,} 4-vx cells in {dt:.1f}s", flush=True)
    return by_slab


def _load_cube_core_pts_worker(args: Tuple[str, int, int, int, int]) -> np.ndarray:
    """Load all extracted core_pos points from one cube npz onto 4-vx grid."""
    cube_path, stride, D, H, W = args
    D4 = (D + stride - 1) // stride
    H4 = (H + stride - 1) // stride
    W4 = (W + stride - 1) // stride
    with np.load(cube_path, allow_pickle=False) as d:
        pts_list = [d[k] for k in d.files if k.endswith("_core_pos") and len(d[k]) > 0]
    if not pts_list:
        return np.empty((0, 3), dtype=np.uint16)
    pts = np.concatenate(pts_list, axis=0)  # (N, 3) in (x, y, z)
    ix = np.clip((pts[:, 0] / stride).astype(np.int32), 0, W4 - 1)
    iy = np.clip((pts[:, 1] / stride).astype(np.int32), 0, H4 - 1)
    iz = np.clip((pts[:, 2] / stride).astype(np.int32), 0, D4 - 1)
    keys = (iz.astype(np.int64) << 24) | (iy.astype(np.int64) << 12) | ix.astype(np.int64)
    uk = np.unique(keys)
    out = np.empty((len(uk), 3), dtype=np.uint16)
    out[:, 0] = (uk >> 24).astype(np.uint16)
    out[:, 1] = ((uk >> 12) & 0xFFF).astype(np.uint16)
    out[:, 2] = (uk & 0xFFF).astype(np.uint16)
    return out


# ---------------------------------------------------------------------------
# 3. Stage 1 Zarr + Voxel Coverage Z-by-Z & Radial Audit
# ---------------------------------------------------------------------------

def _read_zchunk_row_worker(args: Tuple[str, int, int, int, int, int]) -> Tuple[int, np.ndarray, np.ndarray]:
    """Read one Z-chunk row (cz) of stage1.zarr (band & ct_mask) at stride=4."""
    zarr_path, cz, stride, D, H, W = args
    g = zarr.open(zarr_path, mode="r")
    band_arr = g["band"]
    mask_arr = g["ct_mask"]

    z0 = cz * 128
    z1 = min(z0 + 128, D)
    nz4 = len(range(z0, z1, stride))
    H4 = (H + stride - 1) // stride
    W4 = (W + stride - 1) // stride

    b_out = np.zeros((nz4, H4, W4), dtype=np.uint8)
    m_out = np.zeros((nz4, H4, W4), dtype=np.uint8)

    # Enumerate existing non-empty chunk files under ct_mask/{cz}/ and band/{cz}/
    cm_cz_dir = Path(zarr_path) / "ct_mask" / str(cz)
    bd_cz_dir = Path(zarr_path) / "band" / str(cz)
    cy_dirs = set()
    if cm_cz_dir.is_dir():
        cy_dirs.update(p.name for p in cm_cz_dir.iterdir() if p.is_dir())
    if bd_cz_dir.is_dir():
        cy_dirs.update(p.name for p in bd_cz_dir.iterdir() if p.is_dir())

    for cy_s in cy_dirs:
        try:
            cy = int(cy_s)
        except ValueError:
            continue
        cx_files = set()
        d1 = cm_cz_dir / cy_s
        if d1.is_dir():
            cx_files.update(p.name for p in d1.iterdir() if p.is_file())
        d2 = bd_cz_dir / cy_s
        if d2.is_dir():
            cx_files.update(p.name for p in d2.iterdir() if p.is_file())
        y0 = cy * 128
        y1 = min(y0 + 128, H)
        y4_0 = y0 // stride
        for cx_s in cx_files:
            try:
                cx = int(cx_s)
            except ValueError:
                continue
            x0 = cx * 128
            x1 = min(x0 + 128, W)
            x4_0 = x0 // stride
            sub_m = mask_arr[z0:z1, y0:y1, x0:x1][::stride, ::stride, ::stride]
            sub_b = band_arr[z0:z1, y0:y1, x0:x1][::stride, ::stride, ::stride]
            ny4, nx4 = sub_m.shape[1], sub_m.shape[2]
            m_out[:sub_m.shape[0], y4_0:y4_0 + ny4, x4_0:x4_0 + nx4] = sub_m
            b_out[:sub_b.shape[0], y4_0:y4_0 + ny4, x4_0:x4_0 + nx4] = sub_b

    return cz, b_out, m_out


def audit_stage1_and_coverage(
    zarr_path: Path,
    exp_pts_by_slab: Dict[int, List[np.ndarray]],
    extract_dir: Path,
    extract_cov_slabs: List[int],
    slab_z: int,
    stride: int,
    workers: int,
    z_chunk_step: int = 1,
) -> Dict[str, Any]:
    """Compute per-Z-slab and 5-ring radial Stage 1 stats + exported & extracted coverage %."""
    t0 = time.perf_counter()
    g = zarr.open(str(zarr_path), mode="r")
    D, H, W = g["band"].shape
    H4 = (H + stride - 1) // stride
    W4 = (W + stride - 1) // stride
    n_slabs = (D + slab_z - 1) // slab_z
    slab_z4 = slab_z // stride
    vox_scale = (stride ** 3) * z_chunk_step  # approximate L0 voxels per sampled 4-vx cell

    # Fast separable box dilation on 4-vx grid (30x faster than 3D binary_dilation!):
    # size=3 -> ±4 vx Chebyshev (matches band >= 0.35 ribbon half-width ~5-6 vx)
    # size=5 -> ±8 vx Chebyshev (matches ~half papyrus+air wrap pitch ~8-10 vx)
    def _fast_dilate_box(occ_bool: np.ndarray, size: int) -> np.ndarray:
        if not occ_bool.any():
            return occ_bool
        # Tight bbox crop saves ~2-4x memory & time on air borders
        nz_z, nz_y, nz_x = np.nonzero(occ_bool)
        pad = size // 2 + 1
        z_lo = max(0, int(nz_z.min()) - pad)
        z_hi = min(occ_bool.shape[0], int(nz_z.max()) + pad + 1)
        y_lo = max(0, int(nz_y.min()) - pad)
        y_hi = min(occ_bool.shape[1], int(nz_y.max()) + pad + 1)
        x_lo = max(0, int(nz_x.min()) - pad)
        x_hi = min(occ_bool.shape[2], int(nz_x.max()) + pad + 1)
        sub = occ_bool[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi].astype(np.uint8)
        sub = ndimage.maximum_filter1d(sub, size=size, axis=2)
        sub = ndimage.maximum_filter1d(sub, size=size, axis=1)
        sub = ndimage.maximum_filter1d(sub, size=size, axis=0)
        out = np.zeros_like(occ_bool)
        out[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi] = sub > 0
        return out

    # Pre-index extract cube files by Z-slab for extract_cov_slabs
    em = json.loads((extract_dir / "extract_manifest.json").read_text())
    cubes_by_slab: Dict[int, List[str]] = defaultdict(list)
    for c in em["cubes"]:
        if int(c.get("n_fragments", 0)) > 0:
            cz_cube = int(c["cube_id"][0])
            s_idx = (cz_cube * 640) // slab_z
            if s_idx in extract_cov_slabs:
                cubes_by_slab[s_idx].append(str(extract_dir / c["file"]))

    # Pre-compute Y, X coordinate grids on 4-vx grid
    gy4 = (np.arange(H4, dtype=np.float32) * stride)[:, None]
    gx4 = (np.arange(W4, dtype=np.float32) * stride)[None, :]

    slab_stats: List[Dict[str, Any]] = []
    global_radial = [
        {"ct_vx": 0, "band35_vx": 0, "band50_vx": 0, "weak_vx": 0, "exp_hit_band35": 0, "exp_hit_ct": 0}
        for _ in range(5)
    ]

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for s in range(n_slabs):
            ts = time.perf_counter()
            z0 = s * slab_z
            z1 = min(z0 + slab_z, D)
            cz0 = z0 // 128
            cz1 = (z1 + 127) // 128
            cz_list = list(range(cz0, cz1, z_chunk_step))

            # Build exported mesh occupancy grid for this slab (with ±2-cell Z padding!)
            nz4_slab = (z1 - z0 + stride - 1) // stride
            exp_occ = np.zeros((nz4_slab, H4, W4), dtype=bool)
            pts_list = exp_pts_by_slab.get(s, [])
            if pts_list:
                pts = np.concatenate(pts_list, axis=0)
                lz = pts[:, 0].astype(np.int32) - (z0 // stride)
                ok = (lz >= 0) & (lz < nz4_slab)
                exp_occ[lz[ok], pts[ok, 1], pts[ok, 2]] = True

            if exp_occ.any():
                exp_dil1 = _fast_dilate_box(exp_occ, 3)
                exp_dil2 = _fast_dilate_box(exp_occ, 5)
            else:
                exp_dil1 = exp_occ
                exp_dil2 = exp_occ
            del exp_occ

            # Optional: extracted fragments occupancy grid for selected benchmark candidate slabs
            ext_dil1 = None
            if s in extract_cov_slabs and cubes_by_slab.get(s):
                ext_occ = np.zeros((nz4_slab, H4, W4), dtype=bool)
                cjobs = [(cp, stride, D, H, W) for cp in cubes_by_slab[s]]
                for cpts in ex.map(_load_cube_core_pts_worker, cjobs, chunksize=4):
                    if len(cpts) == 0:
                        continue
                    lz = cpts[:, 0].astype(np.int32) - (z0 // stride)
                    ok = (lz >= 0) & (lz < nz4_slab)
                    ext_occ[lz[ok], cpts[ok, 1], cpts[ok, 2]] = True
                ext_dil1 = _fast_dilate_box(ext_occ, 3) if ext_occ.any() else ext_occ
                del ext_occ

            # Read Z-chunks for this slab in parallel
            rjobs = [(str(zarr_path), cz, stride, D, H, W) for cz in cz_list]
            rows = list(ex.map(_read_zchunk_row_worker, rjobs))

            # First pass: compute slab scroll center (cy, cx) and radius R from ct_mask > 0
            ct_proj = np.zeros((H4, W4), dtype=np.int32)
            for _cz, _b, m in rows:
                ct_proj += (m > 0).sum(axis=0, dtype=np.int32)

            total_ct_cells = int(ct_proj.sum())
            if total_ct_cells > 0:
                ys_nz, xs_nz = np.nonzero(ct_proj)
                wts = ct_proj[ys_nz, xs_nz].astype(np.float64)
                cy = float(np.sum(ys_nz * stride * wts) / wts.sum())
                cx = float(np.sum(xs_nz * stride * wts) / wts.sum())
                rad_nz = np.sqrt((ys_nz * stride - cy) ** 2 + (xs_nz * stride - cx) ** 2)
                R_scroll = float(np.percentile(rad_nz, 98))
                R_scroll = max(R_scroll, 100.0)
            else:
                cy, cx, R_scroll = H / 2.0, W / 2.0, 1000.0

            rad_grid = np.sqrt((gy4 - cy) ** 2 + (gx4 - cx) ** 2) / R_scroll
            ring_grid = np.clip((rad_grid * 5.0).astype(np.int8), 0, 4)  # 0..4 (0=innermost 0-20%, 4=outermost 80-100%)

            ct_cnt = 0
            b35_cnt = 0
            b50_cnt = 0
            weak_cnt = 0
            exp_hit_b35 = 0
            exp_hit_ct = 0
            ext_hit_b35 = 0
            radial = [
                {"ct_vx": 0, "band35_vx": 0, "band50_vx": 0, "weak_vx": 0, "exp_hit_band35": 0, "exp_hit_ct": 0}
                for _ in range(5)
            ]

            for cz, b, m in rows:
                cz_z0 = cz * 128
                lz0 = (cz_z0 - z0) // stride
                lz1 = lz0 + b.shape[0]
                ed1 = exp_dil1[lz0:lz1]
                ed2 = exp_dil2[lz0:lz1]

                m_pos = m > 0
                b35 = b >= 89   # 0.35 * 255 = 89.25
                b50 = b >= 128  # 0.50 * 255 = 127.5
                wk = (b >= 38) & (b < 89)  # 0.15 <= band < 0.35

                ct_cnt += int(m_pos.sum())
                b35_cnt += int(b35.sum())
                b50_cnt += int(b50.sum())
                weak_cnt += int(wk.sum())
                exp_hit_b35 += int((b35 & ed1).sum())
                exp_hit_ct += int((m_pos & ed2).sum())

                if ext_dil1 is not None:
                    ext_hit_b35 += int((b35 & ext_dil1[lz0:lz1]).sum())

                # Collapse along Z for fast 2D radial binning
                m_2d = m_pos.sum(axis=0, dtype=np.int32)
                b35_2d = b35.sum(axis=0, dtype=np.int32)
                b50_2d = b50.sum(axis=0, dtype=np.int32)
                wk_2d = wk.sum(axis=0, dtype=np.int32)
                ehb_2d = (b35 & ed1).sum(axis=0, dtype=np.int32)
                ehc_2d = (m_pos & ed2).sum(axis=0, dtype=np.int32)
                for ri in range(5):
                    rm = ring_grid == ri
                    radial[ri]["ct_vx"] += int(m_2d[rm].sum())
                    radial[ri]["band35_vx"] += int(b35_2d[rm].sum())
                    radial[ri]["band50_vx"] += int(b50_2d[rm].sum())
                    radial[ri]["weak_vx"] += int(wk_2d[rm].sum())
                    radial[ri]["exp_hit_band35"] += int(ehb_2d[rm].sum())
                    radial[ri]["exp_hit_ct"] += int(ehc_2d[rm].sum())

            for ri in range(5):
                for k in global_radial[ri]:
                    global_radial[ri][k] += radial[ri][k]

            slab_rec = {
                "slab_idx": s,
                "z0": z0,
                "z1": z1,
                "center_yx": [round(cy, 1), round(cx, 1)],
                "radius_vx": round(R_scroll, 1),
                "ct_mask_Mvx": round(ct_cnt * vox_scale / 1e6, 2),
                "band_ge35_Mvx": round(b35_cnt * vox_scale / 1e6, 2),
                "band_ge50_Mvx": round(b50_cnt * vox_scale / 1e6, 2),
                "band_weak_15_35_Mvx": round(weak_cnt * vox_scale / 1e6, 2),
                "band35_of_ct_pct": round(100.0 * b35_cnt / max(ct_cnt, 1), 2),
                "weak_share_pct": round(100.0 * weak_cnt / max(weak_cnt + b35_cnt, 1), 2),
                "exp_cov_of_band35_pct": round(100.0 * exp_hit_b35 / max(b35_cnt, 1), 2),
                "exp_cov_of_ct_pct": round(100.0 * exp_hit_ct / max(ct_cnt, 1), 2),
                "ext_cov_of_band35_pct": round(100.0 * ext_hit_b35 / max(b35_cnt, 1), 2) if ext_dil1 is not None else None,
                "radial_rings": [
                    {
                        "ring": ri,
                        "band35_of_ct_pct": round(100.0 * radial[ri]["band35_vx"] / max(radial[ri]["ct_vx"], 1), 2),
                        "weak_share_pct": round(100.0 * radial[ri]["weak_vx"] / max(radial[ri]["weak_vx"] + radial[ri]["band35_vx"], 1), 2),
                        "exp_cov_of_band35_pct": round(100.0 * radial[ri]["exp_hit_band35"] / max(radial[ri]["band35_vx"], 1), 2),
                        "exp_cov_of_ct_pct": round(100.0 * radial[ri]["exp_hit_ct"] / max(radial[ri]["ct_vx"], 1), 2),
                    }
                    for ri in range(5)
                ],
                "_raw": {
                    "ct": ct_cnt, "b35": b35_cnt, "b50": b50_cnt, "wk": weak_cnt,
                    "ehb": exp_hit_b35, "ehc": exp_hit_ct, "ext_hb": ext_hit_b35,
                },
            }
            slab_stats.append(slab_rec)
            print(
                f"  [zarr] slab {s:02d} Z=[{z0:5d},{z1:5d}) R={R_scroll:5.0f} | "
                f"band35/ct={slab_rec['band35_of_ct_pct']:5.1f}% weak={slab_rec['weak_share_pct']:4.1f}% | "
                f"exp_cov(band)={slab_rec['exp_cov_of_band35_pct']:5.1f}% exp_cov(ct)={slab_rec['exp_cov_of_ct_pct']:5.1f}%"
                + (f" ext_cov(band)={slab_rec['ext_cov_of_band35_pct']:5.1f}%" if slab_rec['ext_cov_of_band35_pct'] is not None else "")
                + f" ({time.perf_counter()-ts:.1f}s)",
                flush=True,
            )
            del exp_dil1, exp_dil2, ext_dil1

    tot_ct = sum(r["_raw"]["ct"] for r in slab_stats)
    tot_b35 = sum(r["_raw"]["b35"] for r in slab_stats)
    tot_b50 = sum(r["_raw"]["b50"] for r in slab_stats)
    tot_wk = sum(r["_raw"]["wk"] for r in slab_stats)
    tot_ehb = sum(r["_raw"]["ehb"] for r in slab_stats)
    tot_ehc = sum(r["_raw"]["ehc"] for r in slab_stats)

    rad_summary = [
        {
            "ring": ri,
            "label": f"{ri*20}-{(ri+1)*20}%R",
            "ct_Mvx": round(global_radial[ri]["ct_vx"] * vox_scale / 1e6, 1),
            "band35_of_ct_pct": round(100.0 * global_radial[ri]["band35_vx"] / max(global_radial[ri]["ct_vx"], 1), 2),
            "weak_share_pct": round(100.0 * global_radial[ri]["weak_vx"] / max(global_radial[ri]["weak_vx"] + global_radial[ri]["band35_vx"], 1), 2),
            "exp_cov_of_band35_pct": round(100.0 * global_radial[ri]["exp_hit_band35"] / max(global_radial[ri]["band35_vx"], 1), 2),
            "exp_cov_of_ct_pct": round(100.0 * global_radial[ri]["exp_hit_ct"] / max(global_radial[ri]["ct_vx"], 1), 2),
        }
        for ri in range(5)
    ]

    for r in slab_stats:
        r.pop("_raw", None)

    dt = time.perf_counter() - t0
    return {
        "total": {
            "ct_mask_Mvx": round(tot_ct * vox_scale / 1e6, 2),
            "band_ge35_Mvx": round(tot_b35 * vox_scale / 1e6, 2),
            "band_ge50_Mvx": round(tot_b50 * vox_scale / 1e6, 2),
            "band_weak_15_35_Mvx": round(tot_wk * vox_scale / 1e6, 2),
            "band35_of_ct_pct": round(100.0 * tot_b35 / max(tot_ct, 1), 2),
            "weak_share_pct": round(100.0 * tot_wk / max(tot_wk + tot_b35, 1), 2),
            "exp_cov_of_band35_pct": round(100.0 * tot_ehb / max(tot_b35, 1), 2),
            "exp_cov_of_ct_pct": round(100.0 * tot_ehc / max(tot_ct, 1), 2),
        },
        "radial_summary": rad_summary,
        "per_slab": slab_stats,
        "elapsed_s": round(dt, 2),
    }


# ---------------------------------------------------------------------------
# 4. Stitch Manifest, Export Cutoff Curve, Cross-Scroll & Studio Ink Audit
# ---------------------------------------------------------------------------

def parse_studio_log(log_path: Path, index_path: Path) -> Dict[str, Dict[str, float]]:
    """Parse per-sheet Studio Ink stats from studio_index.json (if done) or studio_infer.log."""
    out: Dict[str, Dict[str, float]] = {}
    if index_path.exists():
        d = json.loads(index_path.read_text())
        for name, info in d.get("feuilles", {}).items():
            out[name] = {
                "ink_gt05_mm2": float(info.get("ink_area_mm2_gt05", 0.0)),
                "p99": float(info.get("p99_prob", 0.0)),
                "max": float(info.get("max_prob", 0.0)),
            }
        return out
    if log_path.exists():
        pat = re.compile(
            r"(feuille_\d+):.*max=([0-9.]+)\s+p99=([0-9.]+)\s+ink>0\.5=([0-9.]+)mm\^2"
        )
        for line in log_path.read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                out[m.group(1)] = {
                    "max": float(m.group(2)),
                    "p99": float(m.group(3)),
                    "ink_gt05_mm2": float(m.group(4)),
                }
    return out


def audit_stitch_and_scrolls(
    run_211: Path,
    slab_z: int,
    compare_runs: List[Tuple[str, Path]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[audit] loading pherc0211_full stitch/feuilles_manifest.json ...", flush=True)
    st = json.loads((run_211 / "stitch/feuilles_manifest.json").read_text())
    ex = json.loads((run_211 / "export/export_manifest.json").read_text())
    studio = parse_studio_log(
        run_211 / "studio_infer.log",
        run_211 / "export/studio/studio_index.json",
    )
    print(f"[audit] loaded {len(st['feuilles']):,} feuilles, {len(ex['feuilles'])} exported, {len(studio)} studio-scored in {time.perf_counter()-t0:.1f}s", flush=True)

    exported_names = {f["name"]: f for f in ex["feuilles"]}
    feuilles = st["feuilles"]  # sorted descending by area_mm2
    areas = np.array([float(f["area_mm2"]) for f in feuilles], dtype=np.float64)
    total_area_cm2 = float(areas.sum() / 100.0)

    # Export cutoff curve
    cutoffs = [100, 300, 600, 1200, 2400, 4000, 6000, 8396, 12000, 20000, 50000, len(areas)]
    cutoff_curve = []
    csum = np.cumsum(areas) / 100.0
    for k in cutoffs:
        kk = min(k, len(areas))
        cutoff_curve.append({
            "top_k": int(kk),
            "area_cm2": round(float(csum[kk - 1]), 2),
            "pct_of_total": round(100.0 * float(csum[kk - 1]) / max(total_area_cm2, 1e-6), 2),
            "min_sheet_mm2": round(float(areas[kk - 1]), 2),
        })

    # Per-Z-slab stitch & ink aggregation
    n_slabs = (19416 + slab_z - 1) // slab_z
    per_slab = [
        {
            "slab_idx": s,
            "z0": s * slab_z,
            "z1": min((s + 1) * slab_z, 19416),
            "total_stitched_cm2": 0.0,
            "ge20_cm2": 0.0,
            "ge50_cm2": 0.0,
            "ge100_cm2": 0.0,
            "exported_cm2": 0.0,
            "top1200_cm2": 0.0,
            "top2400_cm2": 0.0,
            "top4000_cm2": 0.0,
            "n_ge20_centered": 0,
            "n_ge50_centered": 0,
            "n_exported_touching": 0,
            "n_top1200_touching": 0,
            "max_feuille_cm2": 0.0,
            "ge20_areas_centered": [],
            "exp_areas_centered": [],
            "studio_scored_sheets": 0,
            "studio_ink_gt05_mm2": 0.0,
            "studio_scored_area_mm2": 0.0,
        }
        for s in range(n_slabs)
    ]

    for idx, f in enumerate(feuilles):
        a_mm2 = float(f["area_mm2"])
        name = f["name"]
        in_exp = name in exported_names
        in_1200 = idx < 1200
        in_2400 = idx < 2400
        in_4000 = idx < 4000
        ge20 = a_mm2 >= 20.0
        ge50 = a_mm2 >= 50.0
        ge100 = a_mm2 >= 100.0

        # Distribute fragment area accurately to each fragment's Z-slab
        slab_fracs: Dict[int, float] = defaultdict(float)
        for fr in f["fragments"]:
            cz = int(fr["cube_id"][0])
            s = min((cz * 640) // slab_z, n_slabs - 1)
            fa = float(fr["area_mm2"])
            slab_fracs[s] += fa

        for s, fa in slab_fracs.items():
            ps = per_slab[s]
            fa_cm2 = fa / 100.0
            ps["total_stitched_cm2"] += fa_cm2
            if ge20:
                ps["ge20_cm2"] += fa_cm2
            if ge50:
                ps["ge50_cm2"] += fa_cm2
            if ge100:
                ps["ge100_cm2"] += fa_cm2
            if in_exp:
                ps["exported_cm2"] += fa_cm2
                ps["n_exported_touching"] += 1
            if in_1200:
                ps["top1200_cm2"] += fa_cm2
                ps["n_top1200_touching"] += 1
            if in_2400:
                ps["top2400_cm2"] += fa_cm2
            if in_4000:
                ps["top4000_cm2"] += fa_cm2
            if a_mm2 / 100.0 > ps["max_feuille_cm2"]:
                ps["max_feuille_cm2"] = a_mm2 / 100.0

        # Centroid Z slab for sheet counts & Studio Ink attribution (weighted by slab area share!)
        if ge20 or in_exp:
            z_mid = 0.5 * (float(f["bbox_xyz_min"][2]) + float(f["bbox_xyz_max"][2]))
            sc = min(max(int(z_mid // slab_z), 0), n_slabs - 1)
            if ge20:
                per_slab[sc]["n_ge20_centered"] += 1
                per_slab[sc]["ge20_areas_centered"].append(a_mm2)
            if ge50:
                per_slab[sc]["n_ge50_centered"] += 1
            if in_exp:
                per_slab[sc]["exp_areas_centered"].append(a_mm2)

        if name in studio and a_mm2 > 0:
            st_ink = studio[name]["ink_gt05_mm2"]
            exp_a = float(exported_names[name]["mesh_area_mm2"]) if name in exported_names else a_mm2
            for s, fa in slab_fracs.items():
                w = fa / a_mm2
                per_slab[s]["studio_ink_gt05_mm2"] += st_ink * w
                per_slab[s]["studio_scored_area_mm2"] += exp_a * w
            # Count sheet in dominant slab
            dom_s = max(slab_fracs.items(), key=lambda kv: kv[1])[0]
            per_slab[dom_s]["studio_scored_sheets"] += 1

    for ps in per_slab:
        g20 = ps.pop("ge20_areas_centered")
        exp_a = ps.pop("exp_areas_centered")
        ps["total_stitched_cm2"] = round(ps["total_stitched_cm2"], 2)
        ps["ge20_cm2"] = round(ps["ge20_cm2"], 2)
        ps["ge50_cm2"] = round(ps["ge50_cm2"], 2)
        ps["ge100_cm2"] = round(ps["ge100_cm2"], 2)
        ps["exported_cm2"] = round(ps["exported_cm2"], 2)
        ps["top1200_cm2"] = round(ps["top1200_cm2"], 2)
        ps["top2400_cm2"] = round(ps["top2400_cm2"], 2)
        ps["top4000_cm2"] = round(ps["top4000_cm2"], 2)
        ps["max_feuille_cm2"] = round(ps["max_feuille_cm2"], 2)
        ps["ge20_med_mm2"] = round(float(np.median(g20)), 2) if g20 else 0.0
        ps["exp_med_mm2"] = round(float(np.median(exp_a)), 2) if exp_a else 0.0
        ps["studio_ink_gt05_mm2"] = round(ps["studio_ink_gt05_mm2"], 2)
        ps["studio_scored_area_mm2"] = round(ps["studio_scored_area_mm2"], 1)
        ps["studio_ink_density_pct"] = round(
            100.0 * ps["studio_ink_gt05_mm2"] / max(ps["studio_scored_area_mm2"], 1.0), 2
        )

    # Build cross-scroll comparison summary
    def _summarize_run(label: str, st_data: Dict[str, Any], ext_data: Dict[str, Any], exp_data: Dict[str, Any]) -> Dict[str, Any]:
        fs = st_data["feuilles"]
        s_sum = st_data["summary"]
        e_sum = ext_data["summary"]
        fa = np.array([float(f["area_mm2"]) for f in fs], dtype=np.float64)
        tot_cm2 = float(fa.sum() / 100.0)
        nc = max(int(e_sum["n_cubes_nonempty"]), 1)
        nf = int(e_sum["n_fragments_total"])
        nspl = int(e_sum["n_splits_total"])
        n_slabs_run = float(ext_data["shape_zyx"][0]) / 1280.0

        # Fragment-level area distribution from feuilles["fragments"]
        frag_areas = np.array(
            [float(fr["area_mm2"]) for f in fs for fr in f["fragments"]],
            dtype=np.float64,
        )
        ge20_mask = fa >= 20.0
        ge50_mask = fa >= 50.0
        ge100_mask = fa >= 100.0
        ge500_mask = fa >= 500.0

        exp_fs = exp_data["feuilles"]
        exp_cm2 = sum(float(f["mesh_area_mm2"]) for f in exp_fs) / 100.0
        exp_frag_cm2 = sum(float(f["area_mm2"]) for f in exp_fs) / 100.0
        mm2_per_cube = [float(f["mesh_area_mm2"]) / max(int(f["n_cubes"]), 1) for f in exp_fs]

        acc_seams = int(s_sum.get("n_accepted_tree_edges", 0)) + int(s_sum.get("n_loop_closure_edges", 0))
        recip = max(int(s_sum.get("n_reciprocal_edges", 1)), 1)
        uf_rej = (
            int(s_sum.get("n_rejected_same_cube_stack", 0))
            + int(s_sum.get("n_rejected_face_contradiction", 0))
            + int(s_sum.get("n_rejected_partner_conflict", 0))
        )

        # Area per slab
        return {
            "label": label,
            "n_slabs_1280": round(n_slabs_run, 2),
            "active_cubes": nc,
            "frags_total": nf,
            "frags_per_cube": round(nf / nc, 1),
            "splits_per_cube": round(nspl / nc, 1),
            "total_area_cm2": round(tot_cm2, 2),
            "area_cm2_per_cube": round(tot_cm2 / nc, 2),
            "frag_area_mean_mm2": round(float(frag_areas.mean()), 3),
            "frag_area_med_mm2": round(float(np.median(frag_areas)), 3),
            "frag_pct_area_lt1mm2": round(100.0 * float(frag_areas[frag_areas < 1.0].sum()) / max(frag_areas.sum(), 1e-6), 2),
            "frag_pct_area_lt5mm2": round(100.0 * float(frag_areas[frag_areas < 5.0].sum()) / max(frag_areas.sum(), 1e-6), 2),
            "frag_pct_area_ge5mm2": round(100.0 * float(frag_areas[frag_areas >= 5.0].sum()) / max(frag_areas.sum(), 1e-6), 2),
            "feuilles_total": len(fs),
            "ge20_count": int(ge20_mask.sum()),
            "ge20_cm2": round(float(fa[ge20_mask].sum() / 100.0), 2),
            "ge20_pct_total": round(100.0 * float(fa[ge20_mask].sum() / 100.0) / max(tot_cm2, 1e-6), 2),
            "ge50_count": int(ge50_mask.sum()),
            "ge50_cm2": round(float(fa[ge50_mask].sum() / 100.0), 2),
            "ge50_pct_total": round(100.0 * float(fa[ge50_mask].sum() / 100.0) / max(tot_cm2, 1e-6), 2),
            "ge100_count": int(ge100_mask.sum()),
            "ge100_cm2": round(float(fa[ge100_mask].sum() / 100.0), 2),
            "ge500_count": int(ge500_mask.sum()),
            "top1_cm2": round(float(fa[0] / 100.0), 2),
            "top1_cubes": int(fs[0]["n_cubes"]),
            "ge20_med_mm2": round(float(np.median(fa[ge20_mask])), 2) if ge20_mask.any() else 0.0,
            "n_exported": len(exp_fs),
            "exported_per_slab": round(len(exp_fs) / max(n_slabs_run, 0.1), 1),
            "exported_mesh_cm2": round(exp_cm2, 2),
            "exported_pct_total": round(100.0 * exp_frag_cm2 / max(tot_cm2, 1e-6), 2),
            "top450_pct_total": round(100.0 * float(fa[:min(450, len(fa))].sum() / 100.0) / max(tot_cm2, 1e-6), 2),
            "mm2_per_cube_exp_med": round(float(np.median(mm2_per_cube)), 2) if mm2_per_cube else 0.0,
            "accepted_seams": acc_seams,
            "seams_per_cube": round(acc_seams / nc, 1),
            "seams_per_frag_pct": round(100.0 * acc_seams / max(nf, 1), 2),
            "uf_rej_pct_of_recip": round(100.0 * uf_rej / recip, 2),
            "embed_scored": int(s_sum.get("n_embed_scored", 0)),
            "embed_rej": int(s_sum.get("n_embed_rejected", 0)),
        }

    ext_211 = json.loads((run_211 / "extract/extract_manifest.json").read_text())
    cross_scroll = [_summarize_run(run_211.name, st, ext_211, ex)]
    del st, ex

    for lbl, rp in compare_runs:
        if not (rp / "stitch/feuilles_manifest.json").exists():
            continue
        print(f"[audit] comparing {lbl} ({rp}) ...", flush=True)
        st_c = json.loads((rp / "stitch/feuilles_manifest.json").read_text())
        ext_c = json.loads((rp / "extract/extract_manifest.json").read_text())
        exp_c = json.loads((rp / "export/export_manifest.json").read_text())
        cross_scroll.append(_summarize_run(lbl, st_c, ext_c, exp_c))
        del st_c, ext_c, exp_c

    return {
        "cutoff_curve": cutoff_curve,
        "per_slab": per_slab,
        "cross_scroll": cross_scroll,
        "studio_n_scored": len(studio),
    }


# ---------------------------------------------------------------------------
# 5. Cube-Face Stitch Rejection Funnel Probe (sampled dense faces)
# ---------------------------------------------------------------------------

def _decode_nrm(nrm_i8: np.ndarray) -> np.ndarray:
    n = nrm_i8.astype(np.float32) / 127.0
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(l, 1e-6)


def _probe_face_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Run detailed stitch rejection breakdown on one shared cube face."""
    cid_a, cid_b, file_a, file_b, fa_name, fb_name, embed_face = args
    tol_vx = 4.0
    min_dot = 0.90
    min_mv = 120
    min_rec = 0.25
    search_gate = 12.0

    counts = {
        "n_frags_a_strip": 0,
        "n_frags_b_strip": 0,
        "aabb_pairs": 0,
        "mutual_nn_ge10": 0,
        "pass_geom": 0,
        "fail_only_min_voxels": 0,
        "fail_only_recall": 0,
        "fail_both_support": 0,
        "fail_dist_4to8_good_angle": 0,
        "fail_angle_080to090_good_dist": 0,
        "fail_other_or_parallel": 0,
        "embed_scored": 0,
        "embed_vetoed": 0,
        "embed_pass_1to1_kept": 0,
        "embed_pass_1toN_rescued": 0,
        "embed_pass_reciprocity_lost": 0,
        # Area-weighted (min of pair fragment areas) for missed good-geom candidates
        "missed_min_vx_pairs_mv30to119": 0,
        "missed_dist4to8_mv_ge120": 0,
        "missed_angle080_mv_ge120": 0,
    }

    with np.load(file_a, allow_pickle=False) as da, np.load(file_b, allow_pickle=False) as db:
        ma = json.loads(str(da["meta_json"]))
        mb = json.loads(str(db["meta_json"]))
        list_a = []
        for f in ma["fragments"]:
            fid = int(f["frag_id"])
            k = f"f{fid}_strip_{fa_name}_pos"
            if k not in da.files:
                continue
            pos = da[k]
            if len(pos) == 0:
                continue
            nrm = _decode_nrm(da[f"f{fid}_strip_{fa_name}_nrm"])
            wt = da[f"f{fid}_strip_{fa_name}_wt"]
            list_a.append((fid, pos, nrm, wt, pos.min(axis=0), pos.max(axis=0)))

        list_b = []
        for f in mb["fragments"]:
            fid = int(f["frag_id"])
            k = f"f{fid}_strip_{fb_name}_pos"
            if k not in db.files:
                continue
            pos = db[k]
            if len(pos) == 0:
                continue
            nrm = _decode_nrm(db[f"f{fid}_strip_{fb_name}_nrm"])
            wt = db[f"f{fid}_strip_{fb_name}_wt"]
            list_b.append((fid, pos, nrm, wt, pos.min(axis=0), pos.max(axis=0)))

        counts["n_frags_a_strip"] = len(list_a)
        counts["n_frags_b_strip"] = len(list_b)
        if not list_a or not list_b:
            return counts

        mina = np.stack([x[4] for x in list_a], axis=0)
        maxa = np.stack([x[5] for x in list_a], axis=0)
        minb = np.stack([x[4] for x in list_b], axis=0)
        maxb = np.stack([x[5] for x in list_b], axis=0)
        ov = (
            (mina[:, None, 0] <= maxb[None, :, 0] + search_gate)
            & (minb[None, :, 0] <= maxa[:, None, 0] + search_gate)
            & (mina[:, None, 1] <= maxb[None, :, 1] + search_gate)
            & (minb[None, :, 1] <= maxa[:, None, 1] + search_gate)
            & (mina[:, None, 2] <= maxb[None, :, 2] + search_gate)
            & (minb[None, :, 2] <= maxa[:, None, 2] + search_gate)
        )
        ov_ia, ov_ib = np.nonzero(ov)
        counts["aabb_pairs"] = int(len(ov_ia))

        trees_a: Dict[int, cKDTree] = {}
        trees_b: Dict[int, cKDTree] = {}
        passing: List[Tuple[int, int, float, Optional[float]]] = []

        for idx_a, idx_b in zip(ov_ia.tolist(), ov_ib.tolist()):
            fid_a, pa, na, wa, _, _ = list_a[idx_a]
            fid_b, pb, nb, wb, _, _ = list_b[idx_b]
            ta = trees_a.get(idx_a)
            if ta is None:
                ta = cKDTree(pa, compact_nodes=False, balanced_tree=False)
                trees_a[idx_a] = ta
            tb = trees_b.get(idx_b)
            if tb is None:
                tb = cKDTree(pb, compact_nodes=False, balanced_tree=False)
                trees_b[idx_b] = tb

            d_ab, nn_ab = tb.query(pa, distance_upper_bound=search_gate)
            va = nn_ab < len(pb)
            if not np.any(va):
                continue
            ia_c = np.flatnonzero(va)
            ib_c = nn_ab[ia_c]
            uib, inv = np.unique(ib_c, return_inverse=True)
            _, nn_ba = ta.query(pb[uib], distance_upper_bound=search_gate)
            mm = nn_ba[inv] == ia_c
            if not np.any(mm):
                continue
            ia = ia_c[mm]
            ib = ib_c[mm]
            w_pair = np.minimum(wa[ia].astype(np.int32), wb[ib].astype(np.int32))
            if int(w_pair.sum()) < 10:
                continue
            counts["mutual_nn_ge10"] += 1

            dists = d_ab[ia]
            abs_dots = np.abs(np.sum(na[ia] * nb[ib], axis=1))
            med_d = float(np.median(dists))
            p75_d = float(np.percentile(dists, 75))
            mean_dot = float(abs_dots.mean())
            min_border = max(min(int(wa.sum()), int(wb.sum())), 1)
            in_tol = (dists <= tol_vx) & (abs_dots >= min_dot * 0.92)
            mv = int(w_pair[in_tol].sum())
            rec = mv / float(min_border)

            dist_ok = (med_d <= tol_vx) and (p75_d <= tol_vx)
            ang_ok = mean_dot >= min_dot
            mv_ok = mv >= min_mv
            rec_ok = rec >= min_rec

            if dist_ok and ang_ok and mv_ok and rec_ok:
                counts["pass_geom"] += 1
                sid = f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}:{fid_a}__{cid_b[0]}_{cid_b[1]}_{cid_b[2]}:{fid_b}"
                score = (mv * rec * mean_dot) / (1.0 + med_d)
                ed = None
                if embed_face and sid in embed_face:
                    counts["embed_scored"] += 1
                    ed = float(embed_face[sid])
                    if ed > 1.8:
                        counts["embed_vetoed"] += 1
                        continue
                    if ed < 0.8:
                        score *= (1.0 + 0.5 * (0.8 - ed) / 0.8)
                passing.append((fid_a, fid_b, score, ed))
            elif dist_ok and ang_ok:
                if (not mv_ok) and rec_ok:
                    counts["fail_only_min_voxels"] += 1
                    if mv >= 30:
                        counts["missed_min_vx_pairs_mv30to119"] += 1
                elif mv_ok and (not rec_ok):
                    counts["fail_only_recall"] += 1
                else:
                    counts["fail_both_support"] += 1
            elif (not dist_ok) and ang_ok and (med_d <= 8.0) and (p75_d <= 10.0):
                counts["fail_dist_4to8_good_angle"] += 1
                mv8 = int(w_pair[(dists <= 8.0) & (abs_dots >= 0.83)].sum())
                if mv8 >= 120:
                    counts["missed_dist4to8_mv_ge120"] += 1
            elif dist_ok and (not ang_ok) and (mean_dot >= 0.80):
                counts["fail_angle_080to090_good_dist"] += 1
                mv_a = int(w_pair[(dists <= tol_vx) & (abs_dots >= 0.75)].sum())
                if mv_a >= 120:
                    counts["missed_angle080_mv_ge120"] += 1
            else:
                counts["fail_other_or_parallel"] += 1

        # Reciprocity breakdown on embed-passing geometric matches
        best_a: Dict[int, Tuple[float, int]] = {}
        best_b: Dict[int, Tuple[float, int]] = {}
        for fa, fb, sc, _ed in passing:
            if fa not in best_a or sc > best_a[fa][0]:
                best_a[fa] = (sc, fb)
            if fb not in best_b or sc > best_b[fb][0]:
                best_b[fb] = (sc, fa)
        for fa, fb, sc, ed in passing:
            is_recip = (best_a[fa][1] == fb) and (best_b[fb][1] == fa)
            if is_recip:
                counts["embed_pass_1to1_kept"] += 1
            elif ed is not None and ed <= 0.70:
                counts["embed_pass_1toN_rescued"] += 1
            else:
                counts["embed_pass_reciprocity_lost"] += 1

    return counts


def probe_face_stitch_funnel(run_211: Path, workers: int, n_faces: int = 60) -> Dict[str, Any]:
    t0 = time.perf_counter()
    em = json.loads((run_211 / "extract/extract_manifest.json").read_text())
    active = {tuple(c["cube_id"]): c for c in em["cubes"] if int(c.get("n_fragments", 0)) >= 1500}

    # Pick dense faces inside Z=[6400, 12800) (cz in 10..19) across +Z, +Y, +X
    cand_faces = []
    pos_faces = [((1, 0, 0), "+Z", "-Z"), ((0, 1, 0), "+Y", "-Y"), ((0, 0, 1), "+X", "-X")]
    for cid, cinfo in sorted(active.items()):
        if not (10 <= cid[0] <= 19):
            continue
        for (dz, dy, dx), fa, fb in pos_faces:
            nb = (cid[0] + dz, cid[1] + dy, cid[2] + dx)
            if nb in active:
                score = min(int(cinfo["n_fragments"]), int(active[nb]["n_fragments"]))
                cand_faces.append((score, cid, nb, str(run_211 / "extract" / cinfo["file"]),
                                   str(run_211 / "extract" / active[nb]["file"]), fa, fb))
    cand_faces.sort(reverse=True)
    # Sample balanced across +Z, +Y, +X (20 each)
    chosen = []
    by_axis = defaultdict(list)
    for item in cand_faces:
        by_axis[item[5]].append(item)
    per_ax = n_faces // 3
    for ax in ("+Z", "+Y", "+X"):
        arr = by_axis[ax]
        if len(arr) > per_ax:
            idxs = np.linspace(0, len(arr) - 1, per_ax, dtype=int)
            chosen.extend(arr[i] for i in idxs)
        else:
            chosen.extend(arr)

    # Index seam_embed_scores.json for only chosen faces
    chosen_keys = {(x[1], x[2]) for x in chosen}
    embed_by_face: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], Dict[str, float]] = defaultdict(dict)
    es_path = run_211 / "seam_embed_scores.json"
    if es_path.exists():
        es_raw = json.loads(es_path.read_text())
        entries = es_raw.get("scores", es_raw) if isinstance(es_raw, dict) else es_raw
        if isinstance(entries, dict):
            it = entries.items()
        else:
            it = ((e["seam_id"], e) for e in entries)
        for sid, val in it:
            if not isinstance(val, dict) or val.get("status", "ok") != "ok":
                continue
            try:
                p1, p2 = sid.split("__")
                ca = tuple(int(v) for v in p1.split(":")[0].split("_"))
                cb = tuple(int(v) for v in p2.split(":")[0].split("_"))
            except Exception:
                continue
            if (ca, cb) in chosen_keys:
                embed_by_face[(ca, cb)][sid] = float(val["embed_dist"])

    jobs = [
        (x[1], x[2], x[3], x[4], x[5], x[6], embed_by_face.get((x[1], x[2]), {}))
        for x in chosen
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        res_list = list(ex.map(_probe_face_worker, jobs))

    tot = defaultdict(int)
    by_ax_tot: Dict[str, Dict[str, int]] = {ax: defaultdict(int) for ax in ("+Z", "+Y", "+X")}
    for item, r in zip(chosen, res_list):
        ax = item[5]
        for k, v in r.items():
            tot[k] += v
            by_ax_tot[ax][k] += v

    dt = time.perf_counter() - t0
    print(f"[audit] probed {len(chosen)} dense shared faces in {dt:.1f}s", flush=True)
    return {
        "n_faces_probed": len(chosen),
        "totals": dict(tot),
        "by_axis": {ax: dict(d) for ax, d in by_ax_tot.items()},
        "elapsed_s": round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="PHerc0211 Full-Height Coverage & Fragmentation Forensic Audit")
    ap.add_argument("--run-211", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_full"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/v2_diag"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--z-chunk-step", type=int, default=2, help="Read every Nth 128-vx Z-chunk (2=50%% exact Z-slices, ~15s)")
    ap.add_argument("--n-probe-faces", type=int, default=60)
    ap.add_argument("--skip-compare", action="store_true", help="Skip re-reading comparison demo runs")
    ap.add_argument("--out-name", default="coverage_audit.json", help="Output JSON filename inside --out-dir")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    slab_z = 1280
    stride = 4

    # 1. Extract cube meta audit
    ext_audit = audit_extract_cubes(args.run_211 / "extract", slab_z=slab_z, workers=args.workers)

    # 2. Rasterize exported .tifxyz onto 4-vx grid
    g = zarr.open(str(args.run_211 / "stage1.zarr"), mode="r")
    shape_zyx = tuple(int(x) for x in g["band"].shape)
    exp_pts = load_exported_grid_points(
        args.run_211 / "export/tifxyz",
        shape_zyx=shape_zyx,
        stride=stride,
        slab_z=slab_z,
        workers=args.workers,
    )

    # 3. Stage 1 + coverage audit (also compute extract coverage on candidate slabs 5,6,7,9)
    # Slab 5=[6400,7680), 6=[7680,8960), 7=[8960,10240), 9=[11520,12800)
    s1_audit = audit_stage1_and_coverage(
        zarr_path=args.run_211 / "stage1.zarr",
        exp_pts_by_slab=exp_pts,
        extract_dir=args.run_211 / "extract",
        extract_cov_slabs=[5, 6, 7, 9],
        slab_z=slab_z,
        stride=stride,
        workers=args.workers,
        z_chunk_step=args.z_chunk_step,
    )
    del exp_pts

    # 4. Stitch manifest, export cutoff curve, Studio Ink by Z, and cross-scroll comparison
    runs_root = args.run_211.parent
    compare_runs = [] if args.skip_compare else [
        ("PHerc0211_cal_v32", runs_root / "pherc0211_cal_surface_model_v32"),
        ("PHerc0800_demo_v3", runs_root / "pherc0800_demo_stage2_v3"),
        ("PHerc0257_demo_embed", runs_root / "pherc0257_demo_slab_stage2_embed"),
    ]
    st_audit = audit_stitch_and_scrolls(args.run_211, slab_z=slab_z, compare_runs=compare_runs)

    # 5. Cube-face stitch rejection funnel probe
    face_probe = (
        probe_face_stitch_funnel(args.run_211, workers=args.workers, n_faces=args.n_probe_faces)
        if args.n_probe_faces > 0
        else {"n_faces_probed": 0, "skipped": True}
    )

    # Combine unified per-slab table
    merged_slabs = []
    for s_row in s1_audit["per_slab"]:
        si = s_row["slab_idx"]
        ex_row = ext_audit["per_slab"].get(si, {})
        st_row = st_audit["per_slab"][si]
        nc = max(int(ex_row.get("active_cubes", 0)), 1)
        n_ridge = int(ex_row.get("n_ridge_voxels", 0))
        kept_vx = int(ex_row.get("kept_total_vx", 0))
        n_frags = int(ex_row.get("n_fragments", 0))
        fcat_a = ex_row.get("face_cat_area", [0.0, 0.0, 0.0])
        tot_fa = max(sum(fcat_a), 1e-6)
        merged_slabs.append({
            **s_row,
            "active_cubes": int(ex_row.get("active_cubes", 0)),
            "frags_per_cube": round(n_frags / nc, 1),
            "splits_per_cube": round(int(ex_row.get("n_splits", 0)) / nc, 1),
            "ridge_kept_pct": round(100.0 * kept_vx / max(n_ridge, 1), 2),
            "trapped_area_pct": round(100.0 * fcat_a[0] / tot_fa, 2),
            "lt120face_area_pct": round(100.0 * fcat_a[1] / tot_fa, 2),
            "extract_cm2": round(float(ex_row.get("total_area_mm2", 0.0)) / 100.0, 2),
            "ge20_cm2": st_row["ge20_cm2"],
            "ge50_cm2": st_row["ge50_cm2"],
            "exported_cm2": st_row["exported_cm2"],
            "top1200_cm2": st_row["top1200_cm2"],
            "top2400_cm2": st_row["top2400_cm2"],
            "top4000_cm2": st_row["top4000_cm2"],
            "max_feuille_cm2": st_row["max_feuille_cm2"],
            "ge20_med_mm2": st_row["ge20_med_mm2"],
            "n_ge20_centered": st_row["n_ge20_centered"],
            "n_exported_touching": st_row["n_exported_touching"],
            "n_top1200_touching": st_row["n_top1200_touching"],
            "studio_scored_sheets": st_row["studio_scored_sheets"],
            "studio_ink_gt05_mm2": st_row["studio_ink_gt05_mm2"],
            "studio_ink_density_pct": st_row["studio_ink_density_pct"],
        })

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "stage1_total": s1_audit["total"],
        "radial_summary": s1_audit["radial_summary"],
        "extract_total": ext_audit["total"],
        "extract_params": ext_audit["params"],
        "cutoff_curve": st_audit["cutoff_curve"],
        "cross_scroll": st_audit["cross_scroll"],
        "studio_n_scored": st_audit["studio_n_scored"],
        "face_stitch_probe": face_probe,
        "per_slab": merged_slabs,
    }

    out_json = args.out_dir / args.out_name
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[audit] DONE in {report['total_elapsed_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
