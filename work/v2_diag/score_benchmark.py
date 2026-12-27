#!/usr/bin/env python3
"""1-command PHerc0211 2-Slab Benchmark Scorer (`score_benchmark.py`).

Scores any standalone single-slab run OR a Z-slab slice of a full-scroll run on
locked PHerc0211 Benchmark Slab A or Slab B, outputting a canonical JSON report
and a single Markdown scoreboard row.

Usage:
  python score_benchmark.py /home/ubuntu/qual-reverse-eng/runs/pherc0211_cal_surface_model_v32
  python score_benchmark.py /home/ubuntu/qual-reverse-eng/runs/pherc0211_full --slab A
  python score_benchmark.py /home/ubuntu/qual-reverse-eng/runs/pherc0211_full --slab B
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import ndimage
import tifffile
import zarr

# Allow sibling import of benchmark_suite.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_suite import SLABS, infer_slab_from_bbox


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


def _rasterize_tifxyz_slab_worker(
    args: Tuple[str, int, int, int, int, int, int, int]
) -> np.ndarray:
    """Bilinearly upsample one .tifxyz 3x and return unique 4-vx coords clipped to slab bbox."""
    tdir_s, stride, z0, z1, y0, y1, x0, x1 = args
    tdir = Path(tdir_s)
    z = tifffile.imread(str(tdir / "z.tif")).astype(np.float32)
    mp = tdir / "mask.tif"
    if mp.exists():
        m = tifffile.imread(str(mp)) > 0
    else:
        m = np.isfinite(z) & (z != 0)
    m = m & np.isfinite(z)
    if not m.any():
        return np.empty((0, 3), dtype=np.uint16)
    # Quick Z-slab bbox skip
    zv = z[m]
    if float(zv.max()) < z0 - 8 or float(zv.min()) > z1 + 8:
        return np.empty((0, 3), dtype=np.uint16)

    x = tifffile.imread(str(tdir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(tdir / "y.tif")).astype(np.float32)
    m = m & np.isfinite(x) & np.isfinite(y)
    if not m.any():
        return np.empty((0, 3), dtype=np.uint16)

    pts_z = [z[m]]
    pts_y = [y[m]]
    pts_x = [x[m]]

    if m.shape[0] >= 2 and m.shape[1] >= 2:
        q = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
        if q.any():
            z00, z01, z10, z11 = z[:-1, :-1][q], z[:-1, 1:][q], z[1:, :-1][q], z[1:, 1:][q]
            y00, y01, y10, y11 = y[:-1, :-1][q], y[:-1, 1:][q], y[1:, :-1][q], y[1:, 1:][q]
            x00, x01, x10, x11 = x[:-1, :-1][q], x[:-1, 1:][q], x[1:, :-1][q], x[1:, 1:][q]
            for u, v in (
                (0.0, 0.333), (0.0, 0.667), (0.333, 0.0), (0.333, 0.333),
                (0.333, 0.667), (0.667, 0.0), (0.667, 0.333), (0.667, 0.667),
            ):
                w00 = (1.0 - u) * (1.0 - v)
                w01 = (1.0 - u) * v
                w10 = u * (1.0 - v)
                w11 = u * v
                pts_z.append(w00 * z00 + w01 * z01 + w10 * z10 + w11 * z11)
                pts_y.append(w00 * y00 + w01 * y01 + w10 * y10 + w11 * y11)
                pts_x.append(w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11)

    az = np.concatenate(pts_z)
    ay = np.concatenate(pts_y)
    ax = np.concatenate(pts_x)
    in_b = (az >= z0) & (az < z1) & (ay >= y0) & (ay < y1) & (ax >= x0) & (ax < x1)
    if not in_b.any():
        return np.empty((0, 3), dtype=np.uint16)

    nz4 = (z1 - z0 + stride - 1) // stride
    ny4 = (y1 - y0 + stride - 1) // stride
    nx4 = (x1 - x0 + stride - 1) // stride

    iz = np.clip(((az[in_b] - z0) / stride).astype(np.int32), 0, nz4 - 1)
    iy = np.clip(((ay[in_b] - y0) / stride).astype(np.int32), 0, ny4 - 1)
    ix = np.clip(((ax[in_b] - x0) / stride).astype(np.int32), 0, nx4 - 1)
    keys = (iz.astype(np.int64) << 24) | (iy.astype(np.int64) << 12) | ix.astype(np.int64)
    uk = np.unique(keys)
    out = np.empty((len(uk), 3), dtype=np.uint16)
    out[:, 0] = (uk >> 24).astype(np.uint16)
    out[:, 1] = ((uk >> 12) & 0xFFF).astype(np.uint16)
    out[:, 2] = (uk & 0xFFF).astype(np.uint16)
    return out


def _read_zchunk_slab_worker(
    args: Tuple[str, int, int, int, int, int, int, int, int, int, int]
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Read one local Z-chunk of stage1.zarr overlapping [z0,z1,y0,y1,x0,x1] at stride=4."""
    zarr_path, cz_loc, oz, oy, ox, z0, z1, y0, y1, x0, x1, stride = args
    g = zarr.open(zarr_path, mode="r")
    band_arr = g["band"]
    mask_arr = g["ct_mask"]
    D, H, W = band_arr.shape

    lz0 = max(cz_loc * 128, z0 - oz)
    lz1 = min((cz_loc + 1) * 128, z1 - oz, D)
    ly0 = max(0, y0 - oy)
    ly1 = min(H, y1 - oy)
    lx0 = max(0, x0 - ox)
    lx1 = min(W, x1 - ox)

    # Align sampling to global stride grid
    sz0 = lz0 + ((stride - ((lz0 + oz - z0) % stride)) % stride)
    sy0 = ly0 + ((stride - ((ly0 + oy - y0) % stride)) % stride)
    sx0 = lx0 + ((stride - ((lx0 + ox - x0) % stride)) % stride)

    ny4 = (y1 - y0 + stride - 1) // stride
    nx4 = (x1 - x0 + stride - 1) // stride
    nz4_c = len(range(sz0, lz1, stride))
    b_out = np.zeros((nz4_c, ny4, nx4), dtype=np.uint8)
    m_out = np.zeros((nz4_c, ny4, nx4), dtype=np.uint8)
    if nz4_c == 0 or ly0 >= ly1 or lx0 >= lx1:
        return (sz0 + oz - z0) // stride, b_out, m_out

    cm_cz = Path(zarr_path) / "ct_mask" / str(cz_loc)
    bd_cz = Path(zarr_path) / "band" / str(cz_loc)
    cy_set = set()
    if cm_cz.is_dir():
        cy_set.update(p.name for p in cm_cz.iterdir() if p.is_dir())
    if bd_cz.is_dir():
        cy_set.update(p.name for p in bd_cz.iterdir() if p.is_dir())

    for cy_s in cy_set:
        try:
            cy = int(cy_s)
        except ValueError:
            continue
        cy_y0 = max(cy * 128, ly0)
        cy_y1 = min((cy + 1) * 128, ly1)
        if cy_y0 >= cy_y1:
            continue
        cx_set = set()
        if (cm_cz / cy_s).is_dir():
            cx_set.update(p.name for p in (cm_cz / cy_s).iterdir() if p.is_file())
        if (bd_cz / cy_s).is_dir():
            cx_set.update(p.name for p in (bd_cz / cy_s).iterdir() if p.is_file())
        cy_sy0 = cy_y0 + ((stride - ((cy_y0 + oy - y0) % stride)) % stride)
        if cy_sy0 >= cy_y1:
            continue
        oy4 = (cy_sy0 + oy - y0) // stride
        for cx_s in cx_set:
            try:
                cx = int(cx_s)
            except ValueError:
                continue
            cx_x0 = max(cx * 128, lx0)
            cx_x1 = min((cx + 1) * 128, lx1)
            if cx_x0 >= cx_x1:
                continue
            cx_sx0 = cx_x0 + ((stride - ((cx_x0 + ox - x0) % stride)) % stride)
            if cx_sx0 >= cx_x1:
                continue
            ox4 = (cx_sx0 + ox - x0) // stride
            sub_m = mask_arr[sz0:lz1:stride, cy_sy0:cy_y1:stride, cx_sx0:cx_x1:stride]
            sub_b = band_arr[sz0:lz1:stride, cy_sy0:cy_y1:stride, cx_sx0:cx_x1:stride]
            m_out[:sub_m.shape[0], oy4:oy4 + sub_m.shape[1], ox4:ox4 + sub_m.shape[2]] = sub_m
            b_out[:sub_b.shape[0], oy4:oy4 + sub_b.shape[1], ox4:ox4 + sub_b.shape[2]] = sub_b

    return (sz0 + oz - z0) // stride, b_out, m_out


def compute_voxel_coverage(
    stage1_zarr: Path,
    tifxyz_dir: Path,
    bbox_zyx: Tuple[int, int, int, int, int, int],
    workers: int = 8,
    stride: int = 4,
) -> Dict[str, float]:
    z0, z1, y0, y1, x0, x1 = bbox_zyx
    nz4 = (z1 - z0 + stride - 1) // stride
    ny4 = (y1 - y0 + stride - 1) // stride
    nx4 = (x1 - x0 + stride - 1) // stride

    # 1. Rasterize all .tifxyz sheets intersecting bbox
    tdirs = sorted(p for p in tifxyz_dir.iterdir() if p.is_dir() and p.name.endswith(".tifxyz"))
    occ = np.zeros((nz4, ny4, nx4), dtype=bool)
    tjobs = [(str(d), stride, z0, z1, y0, y1, x0, x1) for d in tdirs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for pts in ex.map(_rasterize_tifxyz_slab_worker, tjobs, chunksize=8):
            if len(pts) > 0:
                occ[pts[:, 0], pts[:, 1], pts[:, 2]] = True

    def _fast_dilate_box(occ_bool: np.ndarray, size: int) -> np.ndarray:
        if not occ_bool.any():
            return occ_bool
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

    if occ.any():
        dil1 = _fast_dilate_box(occ, 3)
        dil2 = _fast_dilate_box(occ, 5)
    else:
        dil1 = occ
        dil2 = occ
    del occ

    # 2. Read stage1.zarr chunks overlapping bbox
    zattrs = json.loads((stage1_zarr / ".zattrs").read_text())
    oz = int(zattrs.get("z0", 0))
    oy = int(zattrs.get("y0", 0))
    ox = int(zattrs.get("x0", 0))
    g = zarr.open(str(stage1_zarr), mode="r")
    D_arr = int(g["band"].shape[0])
    cz_start = max(0, (z0 - oz) // 128)
    cz_end = min((D_arr + 127) // 128, (z1 - oz + 127) // 128)

    rjobs = [
        (str(stage1_zarr), cz, oz, oy, ox, z0, z1, y0, y1, x0, x1, stride)
        for cz in range(cz_start, cz_end)
    ]
    ct_cnt = 0
    b35_cnt = 0
    wk_cnt = 0
    hit_b35 = 0
    hit_ct = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for lz0, b, m in ex.map(_read_zchunk_slab_worker, rjobs):
            if b.shape[0] == 0:
                continue
            ed1 = dil1[lz0:lz0 + b.shape[0]]
            ed2 = dil2[lz0:lz0 + b.shape[0]]
            m_pos = m > 0
            b35 = b >= 89
            wk = (b >= 38) & (b < 89)
            ct_cnt += int(m_pos.sum())
            b35_cnt += int(b35.sum())
            wk_cnt += int(wk.sum())
            hit_b35 += int((b35 & ed1).sum())
            hit_ct += int((m_pos & ed2).sum())

    return {
        "coverage_of_band_pct": round(100.0 * hit_b35 / max(b35_cnt, 1), 2),
        "coverage_of_ct_pct": round(100.0 * hit_ct / max(ct_cnt, 1), 2),
        "band35_of_ct_pct": round(100.0 * b35_cnt / max(ct_cnt, 1), 2),
        "weak_share_pct": round(100.0 * wk_cnt / max(wk_cnt + b35_cnt, 1), 2),
    }


def parse_studio_metrics(run_dir: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    idx_p = run_dir / "export/studio/studio_index.json"
    if idx_p.exists():
        d = json.loads(idx_p.read_text())
        for name, info in d.get("feuilles", {}).items():
            out[name] = {
                "ink_gt05_mm2": float(info.get("ink_area_mm2_gt05", 0.0)),
                "p99": float(info.get("p99_prob", 0.0)),
            }
        return out
    log_p = run_dir / "studio_infer.log"
    if log_p.exists():
        pat = re.compile(r"(feuille_\d+):.*p99=([0-9.]+)\s+ink>0\.5=([0-9.]+)mm\^2")
        for line in log_p.read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                out[m.group(1)] = {"p99": float(m.group(2)), "ink_gt05_mm2": float(m.group(3))}
    return out


def score_run(
    run_dir: Path,
    slab_key: Optional[str] = None,
    stage1_override: Optional[Path] = None,
    workers: int = 8,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ext_p = run_dir / "extract/extract_manifest.json"
    zattrs_p = run_dir / "stage1.zarr/.zattrs"
    st_m = None
    if ext_p.exists():
        ext_m = json.loads(ext_p.read_text())
        oz, oy, ox = [int(v) for v in ext_m["origin_zyx"]]
        dz, dy, dx = [int(v) for v in ext_m["shape_zyx"]]
    elif zattrs_p.exists():
        ext_m = {}
        za = json.loads(zattrs_p.read_text())
        oz, oy, ox = int(za.get("z0", 0)), int(za.get("y0", 0)), int(za.get("x0", 0))
        dz, dy, dx = [int(v) for v in za["shape_zyx"]]
    else:
        ext_m = {}
        st_m = json.loads((run_dir / "stitch/feuilles_manifest.json").read_text())
        oz, oy, ox = [int(v) for v in st_m["origin_zyx"]]
        dz, dy, dx = [int(v) for v in st_m["shape_zyx"]]
    run_bbox = (oz, oz + dz, oy, oy + dy, ox, ox + dx)

    if slab_key is None or slab_key.lower() == "auto":
        slab_key = infer_slab_from_bbox(run_bbox)
        if slab_key is None:
            raise ValueError(f"Could not auto-detect slab from run bbox {run_bbox}; pass --slab A or --slab B")
    slab_key = slab_key.upper()
    slab = SLABS[slab_key]
    z0, z1, y0, y1, x0, x1 = slab["bbox_zyx"]
    is_full_scroll = dz > 2000

    # Locate stage1.zarr
    stage1_zarr = stage1_override
    if stage1_zarr is None:
        cand = run_dir / "stage1.zarr"
        if cand.exists():
            stage1_zarr = cand
        elif Path(ext_m.get("pred_path", "")).exists():
            stage1_zarr = Path(ext_m["pred_path"])
        else:
            stage1_zarr = Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_full/stage1.zarr")

    # 1. Voxel coverage
    cov = compute_voxel_coverage(
        stage1_zarr=stage1_zarr,
        tifxyz_dir=run_dir / "export/tifxyz",
        bbox_zyx=slab["bbox_zyx"],
        workers=workers,
    )

    # 2. Stitch metrics (if full scroll, slice fragments to [z0, z1) accurately!)
    if st_m is None:
        st_m = json.loads((run_dir / "stitch/feuilles_manifest.json").read_text())
    ex_m = json.loads((run_dir / "export/export_manifest.json").read_text())
    exp_map = {f["name"]: f for f in ex_m["feuilles"]}
    studio = parse_studio_metrics(run_dir)

    cz_lo = z0 // 640
    cz_hi = z1 // 640

    total_stitched_mm2 = 0.0
    ge20_mm2 = 0.0
    ge50_mm2 = 0.0
    slab_feuilles: List[Dict[str, Any]] = []
    studio_ink_mm2 = 0.0
    studio_area_mm2 = 0.0
    studio_n_scored = 0

    for f in st_m["feuilles"]:
        name = f["name"]
        if is_full_scroll:
            slab_area = 0.0
            slab_cubes = set()
            for fr in f["fragments"]:
                cz = int(fr["cube_id"][0])
                if cz_lo <= cz < cz_hi:
                    slab_area += float(fr["area_mm2"])
                    slab_cubes.add(tuple(fr["cube_id"]))
            if slab_area <= 0.0:
                continue
            full_area = max(float(f["area_mm2"]), 1e-6)
            share = slab_area / full_area
            total_stitched_mm2 += slab_area
            if full_area >= 20.0:
                ge20_mm2 += slab_area
            if full_area >= 50.0:
                ge50_mm2 += slab_area
            slab_feuilles.append({
                "name": name,
                "slab_area_mm2": slab_area,
                "full_area_mm2": full_area,
                "slab_cubes": len(slab_cubes),
                "share": share,
                "in_export": name in exp_map,
            })
            if name in studio:
                exp_a = float(exp_map[name]["mesh_area_mm2"]) if name in exp_map else full_area
                studio_ink_mm2 += studio[name]["ink_gt05_mm2"] * share
                studio_area_mm2 += exp_a * share
                if share >= 0.25:
                    studio_n_scored += 1
        else:
            a = float(f["area_mm2"])
            total_stitched_mm2 += a
            if a >= 20.0:
                ge20_mm2 += a
            if a >= 50.0:
                ge50_mm2 += a
            slab_feuilles.append({
                "name": name,
                "slab_area_mm2": a,
                "full_area_mm2": a,
                "slab_cubes": int(f["n_cubes"]),
                "share": 1.0,
                "in_export": name in exp_map,
            })
            if name in studio:
                exp_a = float(exp_map[name]["mesh_area_mm2"]) if name in exp_map else a
                studio_ink_mm2 += studio[name]["ink_gt05_mm2"]
                studio_area_mm2 += exp_a
                studio_n_scored += 1

    slab_feuilles.sort(key=lambda r: r["slab_area_mm2"], reverse=True)
    top100_cm2 = sum(r["slab_area_mm2"] for r in slab_feuilles[:100]) / 100.0
    top1_cm2 = (slab_feuilles[0]["slab_area_mm2"] / 100.0) if slab_feuilles else 0.0

    # Exported sheet purity & mm2/cube (for sheets touching/in this slab)
    exp_slab_names = [r["name"] for r in slab_feuilles if r["in_export"]]
    purities = []
    mm2_per_cube = []
    for nm in exp_slab_names:
        ef = exp_map[nm]
        fa = max(float(ef["area_mm2"]), 1e-6)
        ma = float(ef["mesh_area_mm2"])
        purities.append(ma / fa)
        mm2_per_cube.append(ma / max(int(ef["n_cubes"]), 1))

    # Verify tifxyz
    vf_pass_pct = None
    vf_fold_med = None
    for vp in (run_dir / "export/verify_tifxyz.json", run_dir / "verify_tifxyz.json"):
        if vp.exists():
            vf = json.loads(vp.read_text())
            res = vf.get("results", [])
            if is_full_scroll and exp_slab_names:
                name_set = set(exp_slab_names)
                sub = [r for r in res if Path(r.get("path", "")).name.replace(".tifxyz", "") in name_set]
                if sub:
                    res = sub
            if res:
                vf_pass_pct = round(100.0 * sum(1 for r in res if r.get("ok")) / len(res), 2)
                folds = [float(r["stats"].get("quad_fold_frac", 0.0)) for r in res if "stats" in r]
                if folds:
                    vf_fold_med = round(float(np.median(folds)), 5)
            break

    studio_density_pct = round(100.0 * studio_ink_mm2 / max(studio_area_mm2, 1.0), 2) if studio_area_mm2 > 0 else 0.0

    result = {
        "label": label or run_dir.name,
        "run_dir": str(run_dir),
        "slab": slab_key,
        "slab_name": slab["name"],
        "bbox_zyx": list(slab["bbox_zyx"]),
        "is_full_scroll_slice": is_full_scroll,
        "coverage_of_band_%": cov["coverage_of_band_pct"],
        "coverage_of_ct_%": cov["coverage_of_ct_pct"],
        "band35_of_ct_%": cov["band35_of_ct_pct"],
        "weak_share_%": cov["weak_share_pct"],
        "total_stitched_cm2": round(total_stitched_mm2 / 100.0, 2),
        "ge20mm2_cm2": round(ge20_mm2 / 100.0, 2),
        "ge50mm2_cm2": round(ge50_mm2 / 100.0, 2),
        "top100_cm2": round(top100_cm2, 2),
        "top1_cm2": round(top1_cm2, 2),
        "n_exported_in_slab": len(exp_slab_names),
        "mm2_per_cube_med": round(float(np.median(mm2_per_cube)), 2) if mm2_per_cube else 0.0,
        "purity_med": round(float(np.median(purities)), 4) if purities else 0.0,
        "purity_lt085": int(sum(1 for p in purities[:50] if p < 0.85)),
        "verify_tifxyz_pass_%": vf_pass_pct,
        "quad_fold_med": vf_fold_med,
        "studio_n_scored": studio_n_scored,
        "studio_ink_gt05_mm2": round(studio_ink_mm2, 2),
        "studio_ink_density_%": studio_density_pct,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return result


def format_markdown_row(r: Dict[str, Any], header: bool = True) -> str:
    cols = [
        ("Run", r["label"]),
        ("Slab", r["slab"]),
        ("cov_band%", f"{r['coverage_of_band_%']:.1f}%"),
        ("cov_ct%", f"{r['coverage_of_ct_%']:.1f}%"),
        ("tot_cm2", f"{r['total_stitched_cm2']:.1f}"),
        ("ge50_cm2", f"{r['ge50mm2_cm2']:.1f}"),
        ("top100_cm2", f"{r['top100_cm2']:.1f}"),
        ("top1_cm2", f"{r['top1_cm2']:.2f}"),
        ("mm2/cube", f"{r['mm2_per_cube_med']:.2f}"),
        ("purity", f"{r['purity_med']:.4f}"),
        ("tifxyz%", f"{r['verify_tifxyz_pass_%']:.1f}%" if r["verify_tifxyz_pass_%"] is not None else "N/A"),
        ("ink>0.5_mm2", f"{r['studio_ink_gt05_mm2']:.1f}"),
        ("ink_dens%", f"{r['studio_ink_density_%']:.2f}%"),
    ]
    lines = []
    if header:
        lines.append("| " + " | ".join(k for k, _ in cols) + " |")
        lines.append("|" + "|".join("---:" if i >= 2 else "---" for i in range(len(cols))) + "|")
    lines.append("| " + " | ".join(v for _, v in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a PHerc0211 benchmark slab run.")
    ap.add_argument("run_dir", type=Path, help="Run directory containing extract/, stitch/, export/")
    ap.add_argument("--slab", default="auto", choices=["auto", "A", "B", "a", "b"])
    ap.add_argument("--stage1", type=Path, default=None, help="Optional override path to stage1.zarr")
    ap.add_argument("--label", default=None, help="Display label for Markdown row")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    res = score_run(
        run_dir=args.run_dir,
        slab_key=args.slab,
        stage1_override=args.stage1,
        workers=args.workers,
        label=args.label,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("\n" + format_markdown_row(res, header=True))


if __name__ == "__main__":
    main()
