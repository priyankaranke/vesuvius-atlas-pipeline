#!/usr/bin/env python3
"""Harvest newly discovered clean GT sources into SurfaceModel-v2 `.npz` windows with exact `ignore_mask`.

Sources:
  1. `pherc0211_coh_gold`:
       138 human-verified gold PHerc0211 cards (`106 H_manual + 23 H_submission + 9 L_ls0211`,
       0.0% suspect rate in GOLDCHECK_RESULTS.md, strictly excluding `A_inkscan` and `A_spiral`)
       from `~/fiber-coherence-20261119/coh/export/PHerc0211/` (read-only!), merged with any
       overlapping ATLAS-15k PHerc0211 patches in each 224^3 window.
       Applies exact `ignore_mask` & `ignore_mask_src` from `pherc0211_full/stage1.zarr/band >= 0.15`
       OR bright papyrus CT (`>= 92`) outside the labeled sheet(s) (>4.5 vx), so unlabeled neighboring
       wraps NEVER generate false-negative gradients.
  2. `s3_high_ink_bundles`:
       Verified MULTI-SHEET (`>=2` wraps per 128^3 core) known-GT high-ink S3 segments:
         - `PHerc1667` (Scroll 4, 20 consecutive wraps `w012..w031` @ 9.596um `zarr/2`)
         - `PHercParis4` (Scroll 1, Grand Prize inked segments @ 9.600um `zarr/2`)
         - `PHerc0500P2` (46 segments @ native 9.362um 113keV `zarr/0`)
       Applies exact CT-papyrus `ignore_mask` & `ignore_mask_src` outside labeled wraps (>4.5 vx).
  3. Renders 2D orthogonal visual QC PNGs (`qc_overlays/`) for `@verifier`.

Strict resource discipline: CPU/HTTP only (`<=8` CPU workers, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`),
zero GPU usage, read-only access to all protected directories.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as nd

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from surface_model.prepare_dataset import (  # noqa: E402
    MIN_PTS_IN_CORE,
    SRC_HALO,
    SRC_SIDE,
    extract_patch_grid,
    load_atlas_metadata,
    read_ct_block,
)
from surface_model.targets import (  # noqa: E402
    MARGIN,
    SIDE,
    merge_overlapping_sheets,
    rasterize_all_targets,
)

PHERC0211_SCAN_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
)
GOLD_SOURCE_CLASSES = {"H_manual", "H_submission", "L_ls0211"}

# S3 Scroll configs: (scroll, vol_zarr_url, mesh_match_substr, coord_scale, sub_quad, jump_vx, max_segs, target_windows)
S3_HIGH_INK_CONFIGS = [
    (
        "PHerc1667",
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2",
        "20251217075048-2.399um.tifxyz",
        0.25,
        5,
        20.0,
        20,
        300,
    ),
    (
        "PHercParis4",
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
        "20260411134726-2.4um.tifxyz",
        0.25,
        5,
        20.0,
        24,
        300,
    ),
    (
        "PHerc0500P2",
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0",
        "20250820143440-9.362um.tifxyz",
        1.0,
        20,
        55.0,
        46,
        250,
    ),
]


def _sample_quads(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
    lower_xyz: np.ndarray, upper_xyz: np.ndarray, sub: int,
) -> Tuple[np.ndarray, np.ndarray]:
    normal = np.cross(b - a + d - c, c - a + d - b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    t = (np.arange(sub, dtype=np.float32) + 0.5) / float(sub)
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    pts = (
        a[:, None] * (1.0 - u) * (1.0 - v)
        + b[:, None] * u * (1.0 - v)
        + c[:, None] * (1.0 - u) * v
        + d[:, None] * u * v
    ).reshape(-1, 3)
    nrms = np.repeat(normal, sub * sub, axis=0)
    inside = ((pts >= lower_xyz) & (pts < upper_xyz)).all(axis=1)
    return pts[inside].astype(np.float32, copy=False), nrms[inside].astype(np.float32, copy=False)


def draw_grid_components_in_box(
    grid_xyz: np.ndarray,
    valid_mask: Optional[np.ndarray],
    lower_xyz: np.ndarray,
    upper_xyz: np.ndarray,
    *,
    sub: int,
    jump: float,
    min_pts: int = 32,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Sample valid surface quads inside `[lower_xyz, upper_xyz)`, split by 2D UV connected components.

    Splitting by 2D UV connected components ensures multi-revolution `.tifxyz` meshes (e.g. flatboi wraps)
    produce distinct physical sheet components per pass through the 224^3 box.
    """
    if valid_mask is None:
        valid = (grid_xyz >= 0).all(axis=-1)
    else:
        valid = valid_mask & np.isfinite(grid_xyz).all(axis=-1) & (grid_xyz > 0).all(axis=-1)

    a = grid_xyz[:-1, :-1]
    b = grid_xyz[1:, :-1]
    c = grid_xyz[:-1, 1:]
    d = grid_xyz[1:, 1:]
    pad = max(6.0, jump)
    ok = (
        valid[:-1, :-1]
        & (a[..., 0] >= lower_xyz[0] - pad) & (a[..., 0] < upper_xyz[0] + pad)
        & (a[..., 1] >= lower_xyz[1] - pad) & (a[..., 1] < upper_xyz[1] + pad)
        & (a[..., 2] >= lower_xyz[2] - pad) & (a[..., 2] < upper_xyz[2] + pad)
    )
    if not ok.any():
        return []

    ok &= valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not ok.any():
        return []

    rows = np.where(ok.any(axis=1))[0]
    cols = np.where(ok.any(axis=0))[0]
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    ok_sub = ok[r0:r1, c0:c1]

    a_s = a[r0:r1, c0:c1]
    b_s = b[r0:r1, c0:c1]
    c_s = c[r0:r1, c0:c1]
    d_s = d[r0:r1, c0:c1]
    jump2 = float(jump * jump)
    ok_sub = (
        ok_sub
        & (((a_s - b_s) ** 2).sum(axis=-1) < jump2)
        & (((b_s - d_s) ** 2).sum(axis=-1) < jump2)
        & (((d_s - c_s) ** 2).sum(axis=-1) < jump2)
        & (((c_s - a_s) ** 2).sum(axis=-1) < jump2)
    )
    if not ok_sub.any():
        return []

    lbl, n_comp = nd.label(ok_sub)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for cid in range(1, n_comp + 1):
        m = lbl == cid
        if int(m.sum()) * sub * sub < min_pts:
            continue
        pts, nrm = _sample_quads(a_s[m], b_s[m], c_s[m], d_s[m], lower_xyz, upper_xyz, sub)
        if len(pts) >= min_pts:
            out.append((pts, nrm))
    return out


def draw_grid_in_box(
    grid_xyz: np.ndarray,
    valid_mask: Optional[np.ndarray],
    lower_xyz: np.ndarray,
    upper_xyz: np.ndarray,
    *,
    sub: int,
    jump: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample valid surface quads inside `[lower_xyz, upper_xyz)` with adaptive spacing & edge-jump guard."""
    comps = draw_grid_components_in_box(grid_xyz, valid_mask, lower_xyz, upper_xyz, sub=sub, jump=jump, min_pts=1)
    if not comps:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    return (
        np.concatenate([p for p, _ in comps], axis=0),
        np.concatenate([n for _, n in comps], axis=0),
    )


def deduplicate_sheet_components(
    pts_list: List[np.ndarray],
    nrm_list: List[np.ndarray],
    *,
    overlap_dist_vx: float = 3.5,
    overlap_frac_thr: float = 0.08,
    max_sheets: int = 16,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Keep clean non-overlapping physical sheet components (largest first; drop duplicate/colliding wraps)."""
    from scipy.spatial import cKDTree

    if not pts_list:
        return [], []
    order = sorted(range(len(pts_list)), key=lambda i: len(pts_list[i]), reverse=True)
    kept_pts: List[np.ndarray] = []
    kept_nrm: List[np.ndarray] = []
    kept_trees: List[cKDTree] = []
    for idx in order:
        p = pts_list[idx]
        n = nrm_list[idx]
        step = max(1, len(p) // 1500)
        p_probe = p[::step]
        conflict = False
        for tr in kept_trees:
            d = tr.query(p_probe, distance_upper_bound=overlap_dist_vx)[0]
            if float(np.isfinite(d).mean()) >= overlap_frac_thr:
                conflict = True
                break
        if not conflict:
            kept_pts.append(p)
            kept_nrm.append(n)
            kept_trees.append(cKDTree(p[:: max(1, len(p) // 4000)]))
            if len(kept_pts) >= max_sheets:
                break
    return kept_pts, kept_nrm


def compute_unlabeled_ignore_mask_src(
    ct_src: np.ndarray,
    pts_src_zyx: np.ndarray,
    *,
    stage1_band_src: Optional[np.ndarray] = None,
    ct_papyrus_thr: float = 92.0,
    stage1_band_thr_u8: int = 38,
    protect_dist_vx: float = 4.5,
) -> np.ndarray:
    """Build conservative uint8 `(224,224,224)` ignore_mask_src (1=unlabeled wrap, 0=supervised).

    Computes 3D EDT on a 2x-downsampled 112^3 grid (fast, exact to ~1 vx) to separate labeled sheet
    neighborhoods (`<= protect_dist_vx`) from uncovered bright papyrus or Stage-1 band ridges.
    """
    side = ct_src.shape[0]
    half = side // 2
    labeled_2x = np.zeros((half, half, half), dtype=bool)
    if len(pts_src_zyx) > 0:
        p2 = np.floor(pts_src_zyx * 0.5).astype(np.int32)
        ok = ((p2 >= 0) & (p2 < half)).all(axis=1)
        p2 = p2[ok]
        labeled_2x[p2[:, 0], p2[:, 1], p2[:, 2]] = True

    dist_2x = nd.distance_transform_edt(~labeled_2x).astype(np.float32) * 2.0
    # Upsample 2x nearest to 224^3
    dist_full = np.repeat(np.repeat(np.repeat(dist_2x, 2, axis=0), 2, axis=1), 2, axis=2)
    outside_labeled = dist_full > float(protect_dist_vx)

    suspected = ct_src >= int(round(ct_papyrus_thr))
    if stage1_band_src is not None:
        suspected = suspected | (stage1_band_src >= int(stage1_band_thr_u8))

    unlabeled_raw = outside_labeled & suspected
    if unlabeled_raw.any():
        # Dilate by 2 vx so halos of unlabeled wraps are also masked out, never invading labeled band
        unlabeled_dil = nd.binary_dilation(unlabeled_raw, iterations=2)
        ignore_src = (unlabeled_dil & outside_labeled).astype(np.uint8)
    else:
        ignore_src = np.zeros_like(ct_src, dtype=np.uint8)
    return ignore_src


def _rasterize_external_one(payload):
    (
        fpath_str,
        scroll,
        low_xyz,
        ct_arr,
        stage1_band_src,
        drawn_xyz_list,
        drawn_nrm_list,
        source_tag,
        sample_weight,
        min_sheets,
        ct_papyrus_thr,
        min_sheet_ct_med,
    ) = payload
    fpath = Path(fpath_str)
    low = np.asarray(low_xyz, dtype=np.float32)

    if not drawn_xyz_list:
        fpath.with_suffix(".skip").touch()
        return ("skip_empty", scroll, 0, 0.0)

    # Keep only clean non-overlapping physical sheets (drops duplicate/colliding segments cleanly!)
    drawn_xyz_list, drawn_nrm_list = deduplicate_sheet_components(drawn_xyz_list, drawn_nrm_list)
    if not drawn_xyz_list:
        fpath.with_suffix(".skip").touch()
        return ("skip_empty", scroll, 0, 0.0)

    sheet_ids_per_patch = list(range(1, len(drawn_xyz_list) + 1))
    all_pts_xyz = np.concatenate(drawn_xyz_list, axis=0)
    all_nrm_xyz = np.concatenate(drawn_nrm_list, axis=0)
    all_sid = np.concatenate(
        [np.full(len(p), sid, dtype=np.uint8) for p, sid in zip(drawn_xyz_list, sheet_ids_per_patch)],
        axis=0,
    )

    pts_core_zyx = (all_pts_xyz - low[None, :])[:, ::-1]
    in_core = ((pts_core_zyx >= 0.0) & (pts_core_zyx < float(SIDE))).all(axis=1)
    if int(in_core.sum()) < MIN_PTS_IN_CORE:
        fpath.with_suffix(".skip").touch()
        return ("skip_sparse", scroll, 0, 0.0)

    ct_128 = ct_arr[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]

    # Verify labeled points actually sit on real papyrus (reject air/off-sheet traces)
    pi = np.clip(np.rint(pts_core_zyx[in_core]).astype(np.int32), 0, SIDE - 1)
    sheet_ct_med = float(np.median(ct_128[pi[:, 0], pi[:, 1], pi[:, 2]]))
    if sheet_ct_med < min_sheet_ct_med:
        fpath.with_suffix(".skip").touch()
        return ("skip_air_sheet", scroll, 0, 0.0)

    targs = rasterize_all_targets(ct_128, pts_core_zyx, all_nrm_xyz, all_sid)
    inst = targs["inst_id"]
    k_sheets = int(inst[(inst > 0) & (inst < 255)].max(initial=0))
    if k_sheets < min_sheets:
        fpath.with_suffix(".skip").touch()
        return ("skip_few_sheets", scroll, k_sheets, 0.0)

    # Check inter-sheet collision rate at 2-vx
    n_inst_pos = int((inst > 0).sum())
    n_coll = int((inst == 255).sum())
    if n_inst_pos > 0 and (n_coll / n_inst_pos) > 0.05:
        fpath.with_suffix(".skip").touch()
        return ("skip_collision", scroll, k_sheets, 0.0)

    pts_src_zyx = pts_core_zyx + float(SRC_HALO)
    in_src = ((pts_src_zyx >= 0.0) & (pts_src_zyx < float(SRC_SIDE))).all(axis=1)
    pts_src_zyx = pts_src_zyx[in_src]
    nrm_src = all_nrm_xyz[in_src]
    sid_src = all_sid[in_src]

    # Adaptive CT papyrus threshold if ct_papyrus_thr <= 0
    pap_thr = ct_papyrus_thr if ct_papyrus_thr > 0 else max(55.0, min(95.0, 0.85 * sheet_ct_med))
    ignore_src = compute_unlabeled_ignore_mask_src(
        ct_arr,
        pts_src_zyx,
        stage1_band_src=stage1_band_src,
        ct_papyrus_thr=pap_thr,
    )
    ignore_core = ignore_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]

    # Mask out unlabeled wraps directly in `code` as well (defense-in-depth!)
    code = targs["code"].copy()
    code[ignore_core > 0] = 0
    if int(((code == 1) | (code == 2)).sum()) < 512:
        fpath.with_suffix(".skip").touch()
        return ("skip_low_sup", scroll, k_sheets, 0.0)

    if len(pts_src_zyx) > 65000:
        step = int(np.ceil(len(pts_src_zyx) / 65000.0))
        pts_src_zyx = pts_src_zyx[::step]
        nrm_src = nrm_src[::step]
        sid_src = sid_src[::step]

    tmp = fpath.with_name(fpath.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        ct_src=ct_arr,
        target=targs["target"],
        surface=targs["surface"],
        code=code,
        normal=targs["normal"],
        curv=targs["curv"],
        inst_id=targs["inst_id"],
        adj_pairs=targs["adj_pairs"],
        ignore_mask=ignore_core,
        ignore_mask_src=ignore_src,
        pts_zyx_f16=pts_src_zyx.astype(np.float16),
        pts_nrm_i8=np.rint(np.clip(nrm_src, -1.0, 1.0) * 127.0).astype(np.int8),
        pts_sid_u8=sid_src.astype(np.uint8),
        num_sheets=np.int32(k_sheets),
        low_xyz=np.asarray(low_xyz, dtype=np.int32),
        scroll=np.array(scroll),
        source_tag=np.array(source_tag),
        sample_weight=np.float32(sample_weight),
    )
    os.replace(tmp, fpath)
    return ("ok", scroll, k_sheets, float(ignore_core.mean()))


# ------------------------------------------------------------------ Source 1: coh/export/PHerc0211


def harvest_pherc0211_coh_gold(
    coh_dir: Path,
    atlas_dir: Path,
    stage1_zarr_path: Path,
    out_dir: Path,
    *,
    max_windows: int = 1200,
    fetch_workers: int = 16,
    cpu_workers: int = 8,
    seed: int = 2026,
) -> dict:
    import pyarrow.parquet as pq
    import zarr

    out_dir.mkdir(parents=True, exist_ok=True)
    card_dirs = sorted(coh_dir.glob("PHerc0211-k*"))
    gold_grids: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # (id, xyz, valid, bmin, bmax)
    class_counts: Counter = Counter()
    for cd in card_dirs:
        rec = json.loads((cd / "record.json").read_text(encoding="utf-8"))
        sc = rec.get("source_class", "")
        if sc not in GOLD_SOURCE_CLASSES:
            continue
        if rec.get("decision") != "kept":
            continue
        with np.load(cd / "surface.npz", allow_pickle=False) as s:
            xyz = s["xyz"].astype(np.float32)
            valid = s["valid"].astype(bool)
        pts = xyz[valid]
        if len(pts) < 64:
            continue
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        gold_grids.append((rec["cid"], xyz, valid, bmin, bmax))
        class_counts[sc] += 1

    print(
        f"[coh_gold] Loaded {len(gold_grids)} gold PHerc0211 cards ({dict(class_counts)})",
        flush=True,
    )

    # Also load ATLAS-15k PHerc0211 patches so any overlapping ATLAS sheets in the same 224^3 box are merged!
    shards, meta_rows = load_atlas_metadata(atlas_dir)
    atlas_grids: List[Tuple[str, np.ndarray, None, np.ndarray, np.ndarray]] = []
    p211_by_shard = defaultdict(list)
    for si, ri, sc, _scan, bmin, bmax in meta_rows:
        if sc == "PHerc0211":
            p211_by_shard[si].append((ri, np.asarray(bmin, np.float32), np.asarray(bmax, np.float32)))
    for si, items in sorted(p211_by_shard.items()):
        tbl = pq.read_table(shards[si], columns=["x", "y", "z"])
        for ri, bmin, bmax in items:
            g = extract_patch_grid(tbl, ri)
            atlas_grids.append((f"atlas_{si}_{ri}", g, None, bmin, bmax))
        del tbl

    # Spatial tile index over gold cards (128^3 grid)
    tile_cards: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for idx, (_cid, _xyz, _val, bmin, bmax) in enumerate(gold_grids):
        x0, y0, z0 = (int(v) // SIDE for v in bmin)
        x1, y1, z1 = (int(v) // SIDE for v in bmax)
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    tile_cards[(bx * SIDE, by * SIDE, bz * SIDE)].append(idx)

    # Prioritize multi-card tiles + diverse Z coverage across Z=[2000..17000]
    rng = random.Random(seed)
    tiles = [(len(v), low) for low, v in tile_cards.items()]
    multi = [low for n, low in tiles if n >= 2]
    single = [low for n, low in tiles if n == 1]
    rng.shuffle(multi)
    rng.shuffle(single)
    # Cap at ~1.35x max_windows to account for skips while ensuring broad spatial diversity
    # Stride single-card tiles slightly so we cover all Z-bands evenly
    ordered_lows = multi + single
    if len(ordered_lows) > int(max_windows * 1.4):
        n_m = min(len(multi), int(max_windows * 0.9))
        n_s = int(max_windows * 1.4) - n_m
        ordered_lows = multi[:n_m] + single[:n_s]

    pending = []
    for low in ordered_lows:
        lx, ly, lz = low
        fpath = out_dir / f"PHerc0211_{lx:05d}_{ly:05d}_{lz:05d}.npz"
        if fpath.exists() or fpath.with_suffix(".skip").exists():
            continue
        pending.append((low, fpath))

    print(
        f"[coh_gold] Candidate tiles: {len(tile_cards)} total ({len(multi)} multi-card), "
        f"selected {len(ordered_lows)}, pending {len(pending)}",
        flush=True,
    )

    s1_band = zarr.open(str(stage1_zarr_path), mode="r")["band"] if stage1_zarr_path.is_dir() else None
    s1_shape = np.array(s1_band.shape, dtype=np.int64) if s1_band is not None else None

    def _read_s1_block(low_fetch_xyz: Sequence[int]) -> Optional[np.ndarray]:
        if s1_band is None:
            return None
        lz, ly, lx = int(low_fetch_xyz[2]), int(low_fetch_xyz[1]), int(low_fetch_xyz[0])
        out = np.zeros((SRC_SIDE, SRC_SIDE, SRC_SIDE), dtype=np.uint8)
        z0, z1 = max(0, lz), min(int(s1_shape[0]), lz + SRC_SIDE)
        y0, y1 = max(0, ly), min(int(s1_shape[1]), ly + SRC_SIDE)
        x0, x1 = max(0, lx), min(int(s1_shape[2]), lx + SRC_SIDE)
        if z0 < z1 and y0 < y1 and x0 < x1:
            out[z0 - lz : z1 - lz, y0 - ly : y1 - ly, x0 - lx : x1 - lx] = s1_band[z0:z1, y0:y1, x0:x1]
        return out

    gold_bmins = np.stack([g[3] for g in gold_grids], axis=0)
    gold_bmaxs = np.stack([g[4] for g in gold_grids], axis=0)
    atlas_bmins = np.stack([g[3] for g in atlas_grids], axis=0) if atlas_grids else np.empty((0, 3))
    atlas_bmaxs = np.stack([g[4] for g in atlas_grids], axis=0) if atlas_grids else np.empty((0, 3))

    def _fetch_one(item):
        low, fpath = item
        low_fetch = [v - SRC_HALO for v in low]
        ct = read_ct_block(PHERC0211_SCAN_URL, low_fetch, SRC_SIDE)
        core = ct[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
        if float((core <= 5).mean()) > 0.65:
            fpath.with_suffix(".skip").touch()
            return None
        b1 = _read_s1_block(low_fetch)
        return (low, fpath, ct, b1)

    saved = len([p for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")])
    skipped = 0
    sheet_counts: List[int] = []
    ign_fracs: List[float] = []
    skip_reasons: Counter = Counter()
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ProcessPoolExecutor(
        max_workers=cpu_workers
    ) as cpu_pool:
        for start in range(0, len(pending), 64):
            if saved >= max_windows:
                break
            chunk = pending[start : start + 64]
            fetched = [r for r in net_pool.map(_fetch_one, chunk) if r is not None]
            skipped += len(chunk) - len(fetched)

            tasks = []
            for low, fpath, ct, b1 in fetched:
                low_arr = np.asarray(low, dtype=np.float32)
                box_lo = low_arr - float(SRC_HALO)
                box_hi = low_arr + float(SIDE + SRC_HALO)
                pts_list, nrm_list = [], []

                # Gold coh cards (4-vx spacing -> sub=6, jump=14)
                ghit = np.where(
                    (gold_bmins < box_hi[None, :]).all(axis=1)
                    & (gold_bmaxs + 1.0 > box_lo[None, :]).all(axis=1)
                )[0]
                for gi in ghit:
                    _, xyz, val, _, _ = gold_grids[int(gi)]
                    pts, nrm = draw_grid_in_box(xyz, val, box_lo, box_hi, sub=6, jump=14.0)
                    if len(pts) >= 32:
                        pts_list.append(pts)
                        nrm_list.append(nrm)

                # Overlapping ATLAS-15k PHerc0211 patches (2-vx spacing -> sub=3, jump=6)
                if len(atlas_bmins):
                    ahit = np.where(
                        (atlas_bmins < box_hi[None, :]).all(axis=1)
                        & (atlas_bmaxs + 1.0 > box_lo[None, :]).all(axis=1)
                    )[0]
                    for ai in ahit:
                        _, xyz, _, _, _ = atlas_grids[int(ai)]
                        pts, nrm = draw_grid_in_box(xyz, None, box_lo, box_hi, sub=3, jump=6.0)
                        if len(pts) >= 32:
                            pts_list.append(pts)
                            nrm_list.append(nrm)

                tasks.append(
                    (
                        str(fpath),
                        "PHerc0211",
                        list(low),
                        ct,
                        b1,
                        pts_list,
                        nrm_list,
                        "coh_gold_pherc0211",
                        1.0,
                        1,       # min_sheets=1 (single human-verified sheets + exact ignore_mask!)
                        92.0,    # PHerc0211 Otsu is 100.5 -> mask unlabeled CT>=92 OR stage1>=0.15
                        58.0,    # min_sheet_ct_med
                    )
                )

            for status, _sc, ks, igf in cpu_pool.map(_rasterize_external_one, tasks, chunksize=2):
                if status == "ok":
                    saved += 1
                    sheet_counts.append(ks)
                    ign_fracs.append(igf)
                else:
                    skipped += 1
                    skip_reasons[status] += 1

            dt = time.perf_counter() - t0
            done_n = min(start + len(chunk), len(pending))
            print(
                f"[coh_gold] {done_n}/{len(pending)} | saved={saved} skip={skipped} "
                f"| ign_med={np.median(ign_fracs) if ign_fracs else 0:.2f} | {dt:.0f}s",
                flush=True,
            )

    return {
        "source": "pherc0211_coh_gold",
        "gold_cards": len(gold_grids),
        "class_counts": dict(class_counts),
        "saved_total": saved,
        "skipped": skipped,
        "skip_reasons": dict(skip_reasons),
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "multi_sheet_frac": float(np.mean([k >= 2 for k in sheet_counts])) if sheet_counts else 0.0,
        "median_ignore_frac": round(float(np.median(ign_fracs)), 4) if ign_fracs else 0.0,
    }


# ------------------------------------------------------------------ Source 2: S3 High-Ink Multi-Wrap Bundles


def _s3_ls(bucket: str, prefix: str, delim: str = "/", max_keys: int = 200):
    url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}&delimiter={delim}&max-keys={max_keys}"
    data = urllib.request.urlopen(url, timeout=20).read()
    root = ET.fromstring(data)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    prefs = [e.text for e in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns)]
    keys = [e.text for e in root.findall(".//s3:Contents/s3:Key", ns)]
    return prefs, keys


def _load_s3_tifxyz(murl: str, scale: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import tifffile

    try:
        xs = tifffile.imread(io.BytesIO(urllib.request.urlopen(f"{murl}/x.tif", timeout=45).read())) * scale
        ys = tifffile.imread(io.BytesIO(urllib.request.urlopen(f"{murl}/y.tif", timeout=45).read())) * scale
        zs = tifffile.imread(io.BytesIO(urllib.request.urlopen(f"{murl}/z.tif", timeout=45).read())) * scale
        g = np.stack([xs, ys, zs], axis=-1).astype(np.float32)
        val = np.isfinite(g).all(axis=-1) & (g > 0).all(axis=-1)
        pts = g[val]
        if len(pts) < 64:
            return None
        return g, pts.min(axis=0), pts.max(axis=0)
    except Exception:
        return None


def harvest_s3_high_ink_bundles(
    out_dir: Path,
    *,
    fetch_workers: int = 16,
    cpu_workers: int = 8,
    seed: int = 2026,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    per_scroll = {}

    for scroll, vol_url, mesh_match, scale, sub_quad, jump_vx, max_segs, target_win in S3_HIGH_INK_CONFIGS:
        print(f"[s3_bundles:{scroll}] Discovering S3 segments matching {mesh_match}...", flush=True)
        segs, _ = _s3_ls("vesuvius-challenge-open-data", f"{scroll}/segments/", max_keys=200)

        # Find matching mesh URLs + meta.json bboxes first (fast metadata scan!)
        mesh_urls: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        for sp in segs[:max_segs]:
            mp, _ = _s3_ls("vesuvius-challenge-open-data", sp + "mesh/")
            match = [m for m in mp if mesh_match in m and "-t2" not in m]
            if not match:
                continue
            murl = f"https://vesuvius-challenge-open-data.s3.amazonaws.com/{match[0].rstrip('/')}"
            try:
                meta = json.loads(urllib.request.urlopen(f"{murl}/meta.json", timeout=15).read())
                bb = meta.get("bbox")
                if bb and len(bb) == 2:
                    b0 = np.asarray(bb[0], dtype=np.float32) * scale
                    b1 = np.asarray(bb[1], dtype=np.float32) * scale
                    mesh_urls.append((sp.split("/")[-2], murl, b0, b1))
            except Exception:
                continue

        print(f"[s3_bundles:{scroll}] Found {len(mesh_urls)} segments with valid bbox; downloading tifxyz...", flush=True)
        loaded_meshes: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=min(8, fetch_workers)) as pool:
            futs = [(seg_id, pool.submit(_load_s3_tifxyz, murl, scale)) for seg_id, murl, _, _ in mesh_urls]
            for seg_id, fut in futs:
                res = fut.result()
                if res is not None:
                    g, b0, b1 = res
                    loaded_meshes.append((seg_id, g, b0, b1))

        if len(loaded_meshes) < 2:
            print(f"[s3_bundles:{scroll}] Skipping: only {len(loaded_meshes)} loaded meshes", flush=True)
            per_scroll[scroll] = {"loaded_meshes": len(loaded_meshes), "saved": 0}
            continue

        # Find 128^3 tiles hit by >=2 distinct loaded segments (exact point-level occupancy, not loose bbox!)
        tile_segs: Dict[Tuple[int, int, int], set[int]] = defaultdict(set)
        for midx, (_seg_id, g, _b0, _b1) in enumerate(loaded_meshes):
            val = np.isfinite(g).all(axis=-1) & (g > 0).all(axis=-1)
            pts = g[val]
            # Stride to keep occupancy fast
            step = max(1, len(pts) // 250000)
            p_sub = pts[::step]
            ijk = np.floor(p_sub / float(SIDE)).astype(np.int32)
            uniq = np.unique(ijk, axis=0)
            for bx, by, bz in uniq:
                tile_segs[(int(bx) * SIDE, int(by) * SIDE, int(bz) * SIDE)].add(midx)

        multi_tiles = [(len(s), low) for low, s in tile_segs.items() if len(s) >= 2]
        multi_tiles.sort(key=lambda x: (-x[0], x[1]))
        # Shuffle within sheet-count tiers for broad spatial coverage
        by_cnt = defaultdict(list)
        for c, low in multi_tiles:
            by_cnt[min(c, 4)].append(low)
        ordered = []
        for c in (4, 3, 2):
            items = by_cnt.get(c, [])
            rng.shuffle(items)
            ordered.extend(items)
        ordered = ordered[: int(target_win * 1.5)]

        pending = []
        for low in ordered:
            lx, ly, lz = low
            fpath = out_dir / f"{scroll}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
            if fpath.exists() or fpath.with_suffix(".skip").exists():
                continue
            pending.append((low, fpath))

        print(
            f"[s3_bundles:{scroll}] Loaded {len(loaded_meshes)} meshes | {len(multi_tiles)} multi-sheet 128^3 tiles "
            f"| selected={len(ordered)} pending={len(pending)}",
            flush=True,
        )

        bmins = np.stack([m[2] for m in loaded_meshes], axis=0)
        bmaxs = np.stack([m[3] for m in loaded_meshes], axis=0)

        def _fetch_s3_ct(item):
            low, fpath = item
            low_fetch = [v - SRC_HALO for v in low]
            ct = read_ct_block(vol_url, low_fetch, SRC_SIDE)
            core = ct[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
            if float((core <= 5).mean()) > 0.65:
                fpath.with_suffix(".skip").touch()
                return None
            return (low, fpath, ct)

        saved = len([p for p in out_dir.glob(f"{scroll}_*.npz") if not p.name.endswith(".tmp.npz")])
        skipped = 0
        sheet_counts: List[int] = []
        ign_fracs: List[float] = []
        skip_reasons: Counter = Counter()
        t0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ProcessPoolExecutor(
            max_workers=cpu_workers
        ) as cpu_pool:
            for start in range(0, len(pending), 48):
                if saved >= target_win:
                    break
                chunk = pending[start : start + 48]
                fetched = [r for r in net_pool.map(_fetch_s3_ct, chunk) if r is not None]
                skipped += len(chunk) - len(fetched)

                tasks = []
                for low, fpath, ct in fetched:
                    low_arr = np.asarray(low, dtype=np.float32)
                    box_lo = low_arr - float(SRC_HALO)
                    box_hi = low_arr + float(SIDE + SRC_HALO)
                    pts_list, nrm_list = [], []
                    hits = np.where(
                        (bmins < box_hi[None, :]).all(axis=1)
                        & (bmaxs + 1.0 > box_lo[None, :]).all(axis=1)
                    )[0]
                    for mi in hits:
                        _, g, _, _ = loaded_meshes[int(mi)]
                        comps = draw_grid_components_in_box(g, None, box_lo, box_hi, sub=sub_quad, jump=jump_vx)
                        for pts, nrm in comps:
                            pts_list.append(pts)
                            nrm_list.append(nrm)
                    tasks.append(
                        (
                            str(fpath),
                            scroll,
                            list(low),
                            ct,
                            None,
                            pts_list,
                            nrm_list,
                            f"s3_high_ink_{scroll.lower()}",
                            1.0,
                            2,       # STRICT multi-sheet >=2 wraps per 128^3 core!
                            -1.0,    # Adaptive CT papyrus threshold from labeled sheets
                            50.0,    # min_sheet_ct_med (Paris4/1667 zarr/2 sheets sit around 65-90)
                        )
                    )

                for status, _sc, ks, igf in cpu_pool.map(_rasterize_external_one, tasks, chunksize=2):
                    if status == "ok":
                        saved += 1
                        sheet_counts.append(ks)
                        ign_fracs.append(igf)
                    else:
                        skipped += 1
                        skip_reasons[status] += 1

                dt = time.perf_counter() - t0
                done_n = min(start + len(chunk), len(pending))
                print(
                    f"[s3_bundles:{scroll}] {done_n}/{len(pending)} | saved={saved} skip={skipped} "
                    f"| sheets_med={np.median(sheet_counts) if sheet_counts else 0:.1f} | reasons={dict(skip_reasons)} | {dt:.0f}s",
                    flush=True,
                )

        per_scroll[scroll] = {
            "loaded_meshes": len(loaded_meshes),
            "multi_sheet_tiles": len(multi_tiles),
            "saved_total": saved,
            "skipped": skipped,
            "skip_reasons": dict(skip_reasons),
            "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
            "median_ignore_frac": round(float(np.median(ign_fracs)), 4) if ign_fracs else 0.0,
        }

    return {"source": "s3_high_ink_bundles", "per_scroll": per_scroll}


# ------------------------------------------------------------------ Visual QC Overlay Renderer


def render_qc_contact_sheet(src_dir: Path, out_png: Path, *, max_rows: int = 6, seed: int = 42) -> Optional[Path]:
    from PIL import Image

    paths = sorted(p for p in src_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not paths:
        return None
    rng = random.Random(seed)
    chosen = rng.sample(paths, min(max_rows, len(paths)))
    chosen.sort()

    palette = np.array(
        [
            [0, 0, 0],
            [0, 230, 120],
            [255, 190, 0],
            [80, 170, 255],
            [255, 80, 220],
            [180, 255, 60],
            [255, 120, 60],
            [120, 255, 255],
        ],
        dtype=np.uint8,
    )

    rows_img = []
    for p in chosen:
        with np.load(p, allow_pickle=False) as d:
            ct = d["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
            target = d["target"]
            code = d["code"]
            inst = d["inst_id"]
            ign = d["ignore_mask"] if "ignore_mask" in d else np.zeros_like(code)

        # Pick mid-Z and mid-Y slices
        mz = SIDE // 2
        my = SIDE // 2

        def _overlay(ct2d, tgt2d, code2d, ign2d):
            rgb = np.stack([ct2d, ct2d, ct2d], axis=-1).astype(np.float32)
            # Red tint for ignore_mask==1
            m_ign = ign2d > 0
            rgb[m_ign] = rgb[m_ign] * 0.55 + np.array([220, 40, 40], np.float32) * 0.45
            # Blue tint for code==3 (dark bg)
            m_bg = code2d == 3
            rgb[m_bg] = rgb[m_bg] * 0.75 + np.array([40, 90, 220], np.float32) * 0.25
            # Green for GT target (code==1)
            m_s1 = (code2d == 1) & (tgt2d >= 128)
            rgb[m_s1] = rgb[m_s1] * 0.35 + np.array([30, 255, 90], np.float32) * 0.65
            # Cyan for between-sheets (code==2)
            m_s2 = code2d == 2
            rgb[m_s2] = rgb[m_s2] * 0.30 + np.array([0, 230, 255], np.float32) * 0.70
            return np.clip(rgb, 0, 255).astype(np.uint8)

        c0 = np.stack([ct[mz]] * 3, axis=-1)
        c1 = _overlay(ct[mz], target[mz], code[mz], ign[mz])
        c2 = _overlay(ct[:, my, :], target[:, my, :], code[:, my, :], ign[:, my, :])

        # Upsample 2-vx inst_id at mz//2
        inst2d = np.repeat(np.repeat(inst[mz // 2], 2, axis=0), 2, axis=1)
        c3 = np.stack([ct[mz]] * 3, axis=-1).astype(np.float32) * 0.45
        for k in np.unique(inst2d):
            if k == 0:
                continue
            if k == 255:
                c3[inst2d == k] = [255, 0, 0]
            else:
                col = palette[1 + ((int(k) - 1) % (len(palette) - 1))]
                c3[inst2d == k] = c3[inst2d == k] * 0.3 + col * 0.7
        c3 = np.clip(c3, 0, 255).astype(np.uint8)

        pad = np.full((SIDE, 4, 3), 255, dtype=np.uint8)
        row = np.concatenate([c0, pad, c1, pad, c2, pad, c3], axis=1)
        rows_img.append(row)
        rows_img.append(np.full((4, row.shape[1], 3), 255, dtype=np.uint8))

    sheet = np.concatenate(rows_img[:-1], axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_png)
    return out_png


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coh-dir", type=Path, default=Path("/home/ubuntu/fiber-coherence-20261119/coh/export/PHerc0211"))
    p.add_argument("--atlas-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"))
    p.add_argument("--stage1-zarr", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_full/stage1.zarr"))
    p.add_argument("--out-root", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/v2_data"))
    p.add_argument("--max-coh-windows", type=int, default=1200)
    p.add_argument("--fetch-workers", type=int, default=16)
    p.add_argument("--cpu-workers", type=int, default=8)
    p.add_argument("--skip-coh", action="store_true")
    p.add_argument("--skip-s3", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    summary = {}
    if not args.skip_coh:
        coh_out = args.out_root / "pherc0211_coh_gold"
        summary["pherc0211_coh_gold"] = harvest_pherc0211_coh_gold(
            args.coh_dir,
            args.atlas_dir,
            args.stage1_zarr,
            coh_out,
            max_windows=args.max_coh_windows,
            fetch_workers=args.fetch_workers,
            cpu_workers=args.cpu_workers,
            seed=args.seed,
        )
        render_qc_contact_sheet(coh_out, args.out_root / "qc_overlays" / "qc_pherc0211_coh_gold.png")

    if not args.skip_s3:
        s3_out = args.out_root / "s3_high_ink_bundles"
        summary["s3_high_ink_bundles"] = harvest_s3_high_ink_bundles(
            s3_out,
            fetch_workers=args.fetch_workers,
            cpu_workers=args.cpu_workers,
            seed=args.seed,
        )
        render_qc_contact_sheet(s3_out, args.out_root / "qc_overlays" / "qc_s3_high_ink_bundles.png")

    (args.out_root / "external_gt_harvest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
