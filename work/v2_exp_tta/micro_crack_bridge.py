#!/usr/bin/env python3
"""H3: Intra-Cube Micro-Crack Bridging gated by SurfaceModel 2-vx Embedding Affinity.

Standalone post-processor for extracted Stage 2 cube `.npz` files (never modifies
`work/stage2_stitch/` or live `pherc0211_full/` outputs).

Merges coplanar fragment pairs separated by a narrow 2-4 vx crack inside a 640^3 cube
ONLY when ALL strict physical + embedding safety guards pass:
  1. Hard NOT cannot-link (zero normal-stacking conflict between fragments or their
     merged UF components).
  2. Close 2-vx binned core points within `max_gap_vx` (default 4.5 vx) with at least
     `min_bridge_pairs` (default 6) spatially distinct pairs along the crack.
  3. Strict normal alignment (`|n_p · n_q| >= min_normal_dot`, default 0.96 -> <=16.3 deg)
     with consistent relative sign across all crack pairs.
  4. Strict coplanar tangent alignment: both `|(q - p) · n_p| <= max_coplanar_vx` and
     `|(q - p) · n_q| <= max_coplanar_vx` (default 0.85 vx) — rejects normal-direction jumps.
  5. Strict 2-vx embedding gate along the straight 2-vx grid path from p to q using
     `embed_aff.zarr` (`aff = exp(-d^2 / (2*sigma^2))`, `sigma=1.0`):
     - Upper bound on path embedding distance `sum_k sqrt(-2 ln(aff_k)) <= max_embed_dist`
       (default 0.50, matching `SurfaceModel`'s sharp same-sheet manifold).
     - Every individual 2-vx step along the bridge has `aff_k >= min_step_aff` (default 0.88).
  6. Direct normal-stacking veto between the two candidate fragments (probes along
     `±normal` `2.2..16.0 vx`, lateral `< 2.5 vx`; rejects if >= 4 hits).
  7. Conflict-aware descending-score Union-Find with XOR normal-sign synchronization.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

# Locate stage2_stitch io_utils cleanly (both local `work/` and GH200 layouts)
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "stage2_stitch", Path("/home/ubuntu/qual-reverse-eng/stage2_stitch")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from io_utils import FACE_NAMES, AffinityVolume, build_offset_lut, open_affinity_volume, save_cube_fragments


def _save_npz_fast_z1(out_npz: Path, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> None:
    """Write standard `np.load`-compatible compressed `.npz` with fast zlib level 1 (4-5x faster)."""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.name + f".tmp.{os.getpid()}")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        meta_arr = np.asarray(json.dumps(meta))
        with zf.open("meta_json.npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, meta_arr, allow_pickle=False)
        for k, v in arrays.items():
            with zf.open(f"{k}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(v), allow_pickle=False)
    os.replace(tmp, out_npz)


def _copy_npz_update_meta_z1(in_npz: Path, out_npz: Path, meta: Dict[str, Any]) -> None:
    """Fast no-merge copy: bypasses 16k `np.lib.format.read_array` AST parses and writes zlib level 1."""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.name + f".tmp.{os.getpid()}")
    with zipfile.ZipFile(in_npz, "r") as zin, zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as zout:
        meta_arr = np.asarray(json.dumps(meta))
        with zout.open("meta_json.npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, meta_arr, allow_pickle=False)
        for info in zin.infolist():
            if info.filename == "meta_json.npy":
                continue
            zout.writestr(info.filename, zin.read(info.filename))
    os.replace(tmp, out_npz)


def _decode_nrm(nrm_i8: np.ndarray) -> np.ndarray:
    n = nrm_i8.astype(np.float32) / 127.0
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(l, 1e-6)


def _path_embed_dist_and_min_aff(
    p_xyz: np.ndarray,
    q_xyz: np.ndarray,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    start_2vx_zyx: Tuple[int, int, int],
    origin_l0_zyx: Tuple[int, int, int] = (0, 0, 0),
    sigma: float = 1.0,
) -> Tuple[float, float]:
    """Walk discrete 26-connected 2-vx grid path from p_xyz to q_xyz.

    Returns (cum_dist_upper_bound, min_step_aff).
    Since `aff = exp(-d^2 / (2*sigma^2))`, `d_step = sqrt(-2 * sigma^2 * ln(aff))`,
    and by triangle inequality `||e(p) - e(q)|| <= sum d_step`.
    """
    sz0, sy0, sx0 = start_2vx_zyx
    az0, ay0, ax0 = origin_l0_zyx
    _, aD, aH, aW = aff_u8.shape
    pz = int(math.floor((float(p_xyz[2]) - az0) * 0.5)) - sz0
    py = int(math.floor((float(p_xyz[1]) - ay0) * 0.5)) - sy0
    px = int(math.floor((float(p_xyz[0]) - ax0) * 0.5)) - sx0
    qz = int(math.floor((float(q_xyz[2]) - az0) * 0.5)) - sz0
    qy = int(math.floor((float(q_xyz[1]) - ay0) * 0.5)) - sy0
    qx = int(math.floor((float(q_xyz[0]) - ax0) * 0.5)) - sx0

    dz = qz - pz
    dy = qy - py
    dx = qx - px
    n_steps = max(abs(dz), abs(dy), abs(dx))
    if n_steps == 0:
        return 0.0, 1.0
    if n_steps > 5:
        return 99.0, 0.0

    cz, cy, cx = pz, py, px
    cum_d = 0.0
    min_aff = 1.0
    two_sig2 = 2.0 * sigma * sigma

    for s in range(1, n_steps + 1):
        frac = float(s) / float(n_steps)
        nz = pz + int(round(dz * frac))
        ny = py + int(round(dy * frac))
        nx = px + int(round(dx * frac))
        sdz, sdy, sdx = nz - cz, ny - cy, nx - cx
        if sdz == 0 and sdy == 0 and sdx == 0:
            continue
        if abs(sdz) > 1 or abs(sdy) > 1 or abs(sdx) > 1:
            return 99.0, 0.0
        ch = int(lut_ch[sdz + 1, sdy + 1, sdx + 1])
        if ch < 0:
            return 99.0, 0.0
        if lut_src[sdz + 1, sdy + 1, sdx + 1] == 0:
            rz, ry, rx = cz, cy, cx
        else:
            rz, ry, rx = nz, ny, nx
        if rz < 0 or rz >= aD or ry < 0 or ry >= aH or rx < 0 or rx >= aW:
            return 99.0, 0.0
        val = float(aff_u8[ch, rz, ry, rx]) / 255.0
        if val < min_aff:
            min_aff = val
        if val <= 1e-4:
            return 99.0, 0.0
        cum_d += math.sqrt(max(0.0, -two_sig2 * math.log(val)))
        cz, cy, cx = nz, ny, nx

    return cum_d, min_aff


def _has_normal_stack_overlap(
    pos_small: np.ndarray,
    nrm_small: np.ndarray,
    tree_big: cKDTree,
    pos_big: np.ndarray,
    nrm_big: np.ndarray,
    t_min: float = 2.2,
    t_max: float = 16.0,
    lat_max: float = 2.5,
    min_cos: float = 0.70,
    max_hits: int = 4,
) -> bool:
    """Fast vectorized normal-ray overlap veto between two candidate fragments on 2-vx points."""
    n_pts = len(pos_small)
    if n_pts == 0:
        return False
    step = max(1, n_pts // 128)
    pts = pos_small[::step]
    nrms = nrm_small[::step]
    hits = 0
    lat_max2 = lat_max * lat_max
    for t_probe in (-14.0, -10.0, -6.0, -3.5, 3.5, 6.0, 10.0, 14.0):
        q = pts + t_probe * nrms
        _, idxs = tree_big.query(q, distance_upper_bound=3.5)
        valid = np.flatnonzero(idxs < len(pos_big))
        if len(valid) == 0:
            continue
        jb = idxs[valid]
        dots = np.abs(np.sum(nrms[valid] * nrm_big[jb], axis=1))
        ok = dots >= min_cos
        if not np.any(ok):
            continue
        valid = valid[ok]
        jb = jb[ok]
        v = pos_big[jb] - pts[valid]
        along = np.abs(np.sum(v * nrms[valid], axis=1))
        lat2 = np.sum(v * v, axis=1) - along * along
        hits += int(((along >= t_min) & (along <= t_max) & (lat2 < lat_max2)).sum())
        if hits >= max_hits:
            return True
    return False


def _rebin_core(
    pos: np.ndarray, nrm: np.ndarray, bv: np.ndarray, wt: np.ndarray, bin_size: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep unique 2-vx bins when concatenating merged fragments (weighted average)."""
    if len(pos) == 0 or bin_size <= 1:
        return pos, nrm, bv, wt
    ijk = np.floor(pos / float(bin_size)).astype(np.int64)
    mn = ijk.min(axis=0)
    ijk -= mn
    span = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    uniq = np.empty(len(ks), dtype=bool)
    uniq[0] = True
    uniq[1:] = ks[1:] != ks[:-1]
    if bool(uniq.all()):
        return pos, nrm, bv, wt
    starts = np.flatnonzero(uniq)
    w = wt[order].astype(np.float32)
    w_sum = np.add.reduceat(w, starts)
    inv_w = (1.0 / np.maximum(w_sum, 1.0))[:, None]
    out_pos = np.add.reduceat(pos[order] * w[:, None], starts, axis=0) * inv_w
    out_nrm = np.add.reduceat(nrm[order] * w[:, None], starts, axis=0)
    nlen = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = out_nrm / np.maximum(nlen, 1e-6)
    out_bv = np.rint(np.add.reduceat(bv[order].astype(np.float32) * w, starts) / np.maximum(w_sum, 1.0)).clip(0, 255).astype(np.uint8)
    out_wt = np.minimum(w_sum, 65535).astype(np.uint16)
    return out_pos.astype(np.float32), out_nrm.astype(np.float32), out_bv, out_wt


def _rebin_strip(
    pos: np.ndarray, nrm: np.ndarray, wt: np.ndarray, bin_size: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(pos) == 0 or bin_size <= 1:
        return pos, nrm, wt
    ijk = np.floor(pos / float(bin_size)).astype(np.int64)
    mn = ijk.min(axis=0)
    ijk -= mn
    span = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    uniq = np.empty(len(ks), dtype=bool)
    uniq[0] = True
    uniq[1:] = ks[1:] != ks[:-1]
    if bool(uniq.all()):
        return pos, nrm, wt
    starts = np.flatnonzero(uniq)
    w = wt[order].astype(np.float32)
    w_sum = np.add.reduceat(w, starts)
    inv_w = (1.0 / np.maximum(w_sum, 1.0))[:, None]
    out_pos = np.add.reduceat(pos[order] * w[:, None], starts, axis=0) * inv_w
    out_nrm = np.add.reduceat(nrm[order] * w[:, None], starts, axis=0)
    nlen = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = out_nrm / np.maximum(nlen, 1e-6)
    out_wt = np.minimum(w_sum, 65535).astype(np.uint16)
    return out_pos.astype(np.float32), out_nrm.astype(np.float32), out_wt


def bridge_cube_npz(
    in_npz: Path,
    out_npz: Path,
    aff_vol: AffinityVolume,
    *,
    max_gap_vx: float = 4.5,
    min_normal_dot: float = 0.96,
    max_coplanar_vx: float = 0.85,
    max_embed_dist: float = 0.50,
    min_step_aff: float = 0.88,
    min_bridge_pairs: int = 6,
    min_cannot_link_hits: int = 1,
    sigma: float = 1.0,
) -> Dict[str, Any]:
    """Run H3 micro-crack bridging on one extracted cube `.npz` and write merged `.npz`."""
    t0 = time.perf_counter()
    with np.load(in_npz, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"]))
        n_frags = int(meta["n_fragments"])
        if n_frags <= 1:
            # Copy directly
            arrays = {k: data[k] for k in data.files if k != "meta_json"}
            save_cube_fragments(out_npz, meta, arrays)
            return {
                "cube_id": meta["cube_id"],
                "n_in": n_frags,
                "n_out": n_frags,
                "n_merges": 0,
                "n_cand_pairs": 0,
                "n_veto_stack": 0,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        frags = meta["fragments"]
        core_pos: List[np.ndarray] = []
        core_nrm: List[np.ndarray] = []
        core_bv: List[np.ndarray] = []
        core_wt: List[np.ndarray] = []
        aabbs_min = np.empty((n_frags, 3), dtype=np.float32)
        aabbs_max = np.empty((n_frags, 3), dtype=np.float32)

        for fid in range(n_frags):
            p = np.asarray(data[f"f{fid}_core_pos"], dtype=np.float32)
            n = _decode_nrm(data[f"f{fid}_core_nrm"])
            bv = np.asarray(data[f"f{fid}_core_bv"], dtype=np.uint8)
            wt = np.asarray(data[f"f{fid}_core_wt"], dtype=np.uint16)
            core_pos.append(p)
            core_nrm.append(n)
            core_bv.append(bv)
            core_wt.append(wt)
            if len(p) > 0:
                aabbs_min[fid] = p.min(axis=0)
                aabbs_max[fid] = p.max(axis=0)
            else:
                aabbs_min[fid] = 1e9
                aabbs_max[fid] = -1e9

        # Load strips lazily only if we actually merge, or keep reference inside `with`
        # Build hard cannot-link set
        cl_raw = meta.get("cannot_link_pairs", [])
        cl_adj: Dict[int, Set[int]] = {i: set() for i in range(n_frags)}
        for a, b, hits in cl_raw:
            if int(hits) >= min_cannot_link_hits and a != b:
                ia, ib = int(a), int(b)
                if 0 <= ia < n_frags and 0 <= ib < n_frags:
                    cl_adj[ia].add(ib)
                    cl_adj[ib].add(ia)

        # Read 2-vx affinity subvolume for this cube's core+margin box
        cz0, cz1, cy0, cy1, cx0, cx1 = meta["core_bounds_zyx"]
        pad = 8
        aff_u8, _, start_2vx = aff_vol.read_for_l0_box(
            max(0, cz0 - pad), cz1 + pad,
            max(0, cy0 - pad), cy1 + pad,
            max(0, cx0 - pad), cx1 + pad,
        )
        lut_ch, lut_src = aff_vol.lut_ch, aff_vol.lut_src

        # Fast 100% mathematically exact 3D spatial-cell pre-filter:
        # Any two points within `max_gap_vx` MUST lie in identical or 27-neighbor cells of size
        # `cell >= max_gap_vx` (L_inf distance <= 1 in integer cell coordinates). This eliminates
        # 95%+ of false-positive AABB overlaps between curved concentric sheets and restricts
        # per-pair KDTree queries strictly to points in touching cells (bit-identical output!).
        cell_sz = max(float(max_gap_vx), 6.0)
        non_empty_fids = [fid for fid in range(n_frags) if len(core_pos[fid]) > 0]
        pair_touch_cells: Dict[Tuple[int, int], Set[int]] = {}
        frag_pt_cell_keys: List[Optional[np.ndarray]] = [None] * n_frags

        if len(non_empty_fids) >= 2:
            gmin = aabbs_min[non_empty_fids].min(axis=0)
            gmax = aabbs_max[non_empty_fids].max(axis=0)
            gspan = np.floor((gmax - gmin) / cell_sz).astype(np.int64) + 2
            ny_g = int(gspan[1])
            nx_g = int(gspan[2])

            uniq_ijk_list: List[np.ndarray] = []
            uniq_fid_list: List[np.ndarray] = []
            uniq_key_list: List[np.ndarray] = []

            for fid in non_empty_fids:
                ijk = np.floor((core_pos[fid] - gmin) / cell_sz).astype(np.int64)
                ckeys = (ijk[:, 0] * ny_g + ijk[:, 1]) * nx_g + ijk[:, 2]
                frag_pt_cell_keys[fid] = ckeys
                uk, first_idx = np.unique(ckeys, return_index=True)
                uniq_key_list.append(uk)
                uniq_ijk_list.append(ijk[first_idx].astype(np.float32))
                uniq_fid_list.append(np.full(len(uk), fid, dtype=np.int32))

            all_ijk = np.concatenate(uniq_ijk_list, axis=0)
            all_fid = np.concatenate(uniq_fid_list, axis=0)
            all_key = np.concatenate(uniq_key_list, axis=0)

            cell_tree = cKDTree(all_ijk)
            adj_pairs = cell_tree.query_pairs(r=1.001, p=np.inf, output_type="ndarray")
            if len(adj_pairs) > 0:
                fa = all_fid[adj_pairs[:, 0]]
                fb = all_fid[adj_pairs[:, 1]]
                diff_mask = fa != fb
                if np.any(diff_mask):
                    pa = adj_pairs[diff_mask, 0]
                    pb = adj_pairs[diff_mask, 1]
                    fa = fa[diff_mask]
                    fb = fb[diff_mask]
                    # Canonicalize (i < j) and record touching cell keys of the SMALLER fragment
                    swap = fa > fb
                    fi = np.where(swap, fb, fa)
                    fj = np.where(swap, fa, fb)
                    pi = np.where(swap, pb, pa)
                    pj = np.where(swap, pa, pb)

                    # Deduplicate (fi, fj, touch_cell_of_smaller) in vectorized NumPy
                    frag_lens = np.array([len(p) for p in core_pos], dtype=np.int32)
                    i_smaller = frag_lens[fi] <= frag_lens[fj]
                    touch_key = np.where(i_smaller, all_key[pi], all_key[pj])

                    # Filter out hard cannot-link pairs and group touching cell keys per (i, j)
                    pair_code = (fi.astype(np.int64) << 20) | fj.astype(np.int64)
                    order = np.argsort(pair_code, kind="mergesort")
                    pc_s = pair_code[order]
                    fi_s = fi[order]
                    fj_s = fj[order]
                    tk_s = touch_key[order]
                    change = np.empty(len(pc_s), dtype=bool)
                    change[0] = True
                    change[1:] = pc_s[1:] != pc_s[:-1]
                    starts = np.flatnonzero(change)
                    ends = np.empty_like(starts)
                    ends[:-1] = starts[1:]
                    ends[-1] = len(pc_s)

                    for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
                        ii = int(fi_s[s_idx])
                        jj = int(fj_s[s_idx])
                        if jj in cl_adj[ii]:
                            continue
                        pair_touch_cells[(ii, jj)] = set(tk_s[s_idx:e_idx].tolist())

        # Find all spatially touching, non-cannot-link fragment pairs
        trees: Dict[int, cKDTree] = {}

        def _get_tree(fid: int) -> cKDTree:
            t = trees.get(fid)
            if t is None:
                t = cKDTree(core_pos[fid])
                trees[fid] = t
            return t

        cand_edges: List[Tuple[float, int, int, int, int, float]] = []
        n_cand_pairs = 0
        n_veto_stack = 0

        for (i, j), touch_cells in pair_touch_cells.items():
            if j in cl_adj[i]:
                continue
            n_cand_pairs += 1
            # Query smaller fragment (restricted strictly to cells touching j) against larger fragment's KDTree
            if len(core_pos[i]) <= len(core_pos[j]):
                s_fid = i
                p_s, n_s = core_pos[i], core_nrm[i]
                p_b, n_b = core_pos[j], core_nrm[j]
                tree_b = _get_tree(j)
            else:
                s_fid = j
                p_s, n_s = core_pos[j], core_nrm[j]
                p_b, n_b = core_pos[i], core_nrm[i]
                tree_b = _get_tree(i)

            s_ckeys = frag_pt_cell_keys[s_fid]
            if s_ckeys is not None and len(p_s) > 64:
                tc_arr = np.fromiter(touch_cells, dtype=np.int64, count=len(touch_cells))
                sub_idx = np.flatnonzero(np.isin(s_ckeys, tc_arr))
                if len(sub_idx) < min_bridge_pairs:
                    continue
                dists, nn_sub = tree_b.query(p_s[sub_idx], distance_upper_bound=max_gap_vx)
                local_hit = np.flatnonzero(nn_sub < len(p_b))
                if len(local_hit) < min_bridge_pairs:
                    continue
                hit_s = sub_idx[local_hit]
                hit_b = nn_sub[local_hit]
            else:
                dists, nn = tree_b.query(p_s, distance_upper_bound=max_gap_vx)
                hit_s = np.flatnonzero(nn < len(p_b))
                if len(hit_s) < min_bridge_pairs:
                    continue
                hit_b = nn[hit_s]
            # Vectorized normal & coplanar checks BEFORE affinity lookup
            dots = np.sum(n_s[hit_s] * n_b[hit_b], axis=1)
            adots = np.abs(dots)
            ok_n = adots >= min_normal_dot
            if int(ok_n.sum()) < min_bridge_pairs:
                continue
            hit_s = hit_s[ok_n]
            hit_b = hit_b[ok_n]
            dots = dots[ok_n]

            dvec = p_b[hit_b] - p_s[hit_s]
            proj_s = np.abs(np.sum(dvec * n_s[hit_s], axis=1))
            proj_b = np.abs(np.sum(dvec * n_b[hit_b], axis=1))
            ok_cop = (proj_s <= max_coplanar_vx) & (proj_b <= max_coplanar_vx)
            if int(ok_cop.sum()) < min_bridge_pairs:
                continue
            hit_s = hit_s[ok_cop]
            hit_b = hit_b[ok_cop]
            dots = dots[ok_cop]

            # Require sign consistency across the crack
            mean_signed_dot = float(dots.mean())
            if abs(mean_signed_dot) < min_normal_dot * 0.95:
                continue
            sign_ij = 1 if mean_signed_dot >= 0.0 else -1

            # Strict 2-vx embedding gate along each bridge pair
            good_pairs = 0
            sum_edist = 0.0
            used_b: Set[int] = set()
            for ks, kb in zip(hit_s.tolist(), hit_b.tolist()):
                if kb in used_b:
                    continue
                edist, maff = _path_embed_dist_and_min_aff(
                    p_s[ks], p_b[kb], aff_u8, lut_ch, lut_src, start_2vx,
                    origin_l0_zyx=aff_vol.origin_l0_zyx, sigma=sigma
                )
                if edist <= max_embed_dist and maff >= min_step_aff:
                    good_pairs += 1
                    sum_edist += edist
                    used_b.add(kb)

            if good_pairs < min_bridge_pairs:
                continue

            # Direct normal-stacking overlap veto between the two fragments
            if _has_normal_stack_overlap(p_s, n_s, tree_b, p_b, n_b):
                n_veto_stack += 1
                cl_adj[i].add(j)
                cl_adj[j].add(i)
                continue

            mean_edist = sum_edist / float(good_pairs)
            score = float(good_pairs) / (0.1 + mean_edist)
            cand_edges.append((score, i, j, sign_ij, good_pairs, mean_edist))

        # Conflict-aware descending-score Union-Find with parity sync
        cand_edges.sort(key=lambda x: -x[0])
        parent = list(range(n_frags))
        parity = [0] * n_frags
        comp_members: Dict[int, List[int]] = {i: [i] for i in range(n_frags)}
        comp_conf: Dict[int, Set[int]] = {i: set(cl_adj[i]) for i in range(n_frags)}

        def uf_find(u: int) -> Tuple[int, int]:
            root = u
            p_acc = 0
            while parent[root] != root:
                p_acc ^= parity[root]
                root = parent[root]
            return root, p_acc

        n_merges = 0
        for score, u, v, sign_uv, gp, med in cand_edges:
            ru, pu = uf_find(u)
            rv, pv = uf_find(v)
            if ru == rv:
                continue
            # Conflict check: does any member of rv conflict with ru?
            if not comp_conf[ru].isdisjoint(comp_members[rv]):
                continue
            if not comp_conf[rv].isdisjoint(comp_members[ru]):
                continue
            eflip = 1 if sign_uv < 0 else 0
            rel = pu ^ pv ^ eflip
            if len(comp_members[ru]) < len(comp_members[rv]):
                ru, rv = rv, ru
            parent[rv] = ru
            parity[rv] = rel
            comp_members[ru].extend(comp_members.pop(rv))
            comp_conf[ru].update(comp_conf.pop(rv))
            n_merges += 1

        if n_merges == 0:
            meta["h3_bridge_stats"] = {
                "n_in": n_frags, "n_out": n_frags, "n_merges": 0,
                "n_cand_pairs": n_cand_pairs, "n_veto_stack": n_veto_stack,
            }
            _copy_npz_update_meta_z1(in_npz, out_npz, meta)
            return {
                "cube_id": meta["cube_id"],
                "n_in": n_frags,
                "n_out": n_frags,
                "n_merges": 0,
                "n_cand_pairs": n_cand_pairs,
                "n_veto_stack": n_veto_stack,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # Rebuild merged fragments sorted by descending area
        groups: List[Tuple[float, List[int]]] = []
        for root, mems in comp_members.items():
            area_sum = sum(float(frags[m]["area_mm2"]) for m in mems)
            groups.append((area_sum, mems))
        groups.sort(key=lambda x: -x[0])

        old_to_new: Dict[int, int] = {}
        new_frags_meta: List[Dict[str, Any]] = []
        new_arrays: Dict[str, np.ndarray] = {}
        core_bin = int(meta.get("core_bin_size", 2))
        strip_bin = int(meta.get("strip_bin_size", 2))

        for new_fid, (_, mems) in enumerate(groups):
            for m in mems:
                old_to_new[m] = new_fid
            if len(mems) == 1:
                m0 = mems[0]
                fm = dict(frags[m0])
                fm["frag_id"] = new_fid
                new_frags_meta.append(fm)
                for suf in ("core_pos", "core_nrm", "core_bv", "core_wt"):
                    new_arrays[f"f{new_fid}_{suf}"] = data[f"f{m0}_{suf}"]
                for fname in FACE_NAMES:
                    kp = f"f{m0}_strip_{fname}_pos"
                    if kp in data:
                        new_arrays[f"f{new_fid}_strip_{fname}_pos"] = data[kp]
                        new_arrays[f"f{new_fid}_strip_{fname}_nrm"] = data[f"f{m0}_strip_{fname}_nrm"]
                        new_arrays[f"f{new_fid}_strip_{fname}_wt"] = data[f"f{m0}_strip_{fname}_wt"]
                continue

            # Merge multiple fragments with synchronized normal sign
            ps, ns, bvs, wts = [], [], [], []
            tot_core_vx = 0
            tot_vx = 0
            tot_area_vx2 = 0.0
            tot_area_mm2 = 0.0
            sum_band_w = 0.0
            tot_res_stack = 0
            flips: Dict[int, int] = {}
            for m in mems:
                _, pm = uf_find(m)
                flips[m] = pm
                ps.append(core_pos[m])
                ns.append(-core_nrm[m] if pm == 1 else core_nrm[m])
                bvs.append(core_bv[m])
                wts.append(core_wt[m])
                fm = frags[m]
                tot_core_vx += int(fm["n_core_voxels"])
                tot_vx += int(fm["n_total_voxels"])
                tot_area_vx2 += float(fm["area_vx2"])
                tot_area_mm2 += float(fm["area_mm2"])
                sum_band_w += float(fm["mean_band"]) * int(fm["n_core_voxels"])
                tot_res_stack += int(fm.get("residual_self_stack_hits", 0))

            c_pos = np.concatenate(ps, axis=0)
            c_nrm = np.concatenate(ns, axis=0)
            c_bv = np.concatenate(bvs, axis=0)
            c_wt = np.concatenate(wts, axis=0)
            # Canonicalize dominant normal direction
            mean_n = c_nrm.mean(axis=0)
            dom_ax = int(np.argmax(np.abs(mean_n)))
            global_flip = 1 if mean_n[dom_ax] < 0 else 0
            if global_flip:
                c_nrm = -c_nrm
            c_pos, c_nrm, c_bv, c_wt = _rebin_core(c_pos, c_nrm, c_bv, c_wt, core_bin)
            new_arrays[f"f{new_fid}_core_pos"] = c_pos
            new_arrays[f"f{new_fid}_core_nrm"] = np.clip(np.rint(c_nrm * 127.0), -127, 127).astype(np.int8)
            new_arrays[f"f{new_fid}_core_bv"] = c_bv
            new_arrays[f"f{new_fid}_core_wt"] = c_wt

            face_voxel_counts: Dict[str, int] = {}
            for fname in FACE_NAMES:
                sps, sns, swts = [], [], []
                f_cnt = 0
                for m in mems:
                    f_cnt += int(frags[m]["face_voxel_counts"].get(fname, 0))
                    kp = f"f{m}_strip_{fname}_pos"
                    if kp in data:
                        sp = np.asarray(data[kp], dtype=np.float32)
                        sn = _decode_nrm(data[f"f{m}_strip_{fname}_nrm"])
                        if (flips[m] ^ global_flip) == 1:
                            sn = -sn
                        sw = np.asarray(data[f"f{m}_strip_{fname}_wt"], dtype=np.uint16)
                        sps.append(sp)
                        sns.append(sn)
                        swts.append(sw)
                face_voxel_counts[fname] = f_cnt
                if sps:
                    sp_all, sn_all, sw_all = _rebin_strip(
                        np.concatenate(sps, axis=0),
                        np.concatenate(sns, axis=0),
                        np.concatenate(swts, axis=0),
                        strip_bin,
                    )
                    new_arrays[f"f{new_fid}_strip_{fname}_pos"] = sp_all
                    new_arrays[f"f{new_fid}_strip_{fname}_nrm"] = np.clip(np.rint(sn_all * 127.0), -127, 127).astype(np.int8)
                    new_arrays[f"f{new_fid}_strip_{fname}_wt"] = sw_all

            bmin = c_pos.min(axis=0).tolist()
            bmax = c_pos.max(axis=0).tolist()
            new_frags_meta.append(
                {
                    "frag_id": int(new_fid),
                    "n_core_voxels": int(tot_core_vx),
                    "n_total_voxels": int(tot_vx),
                    "n_core_binned": int(len(c_pos)),
                    "area_vx2": round(float(tot_area_vx2), 2),
                    "area_mm2": round(float(tot_area_mm2), 4),
                    "mean_band": round(sum_band_w / max(tot_core_vx, 1), 4),
                    "residual_self_stack_hits": int(tot_res_stack),
                    "bbox_xyz_min": [round(v, 2) for v in bmin],
                    "bbox_xyz_max": [round(v, 2) for v in bmax],
                    "face_voxel_counts": face_voxel_counts,
                }
            )

        # Remap & aggregate cannot_link_pairs onto new fragment IDs
        cl_agg: Dict[Tuple[int, int], int] = {}
        for a, b, hits in cl_raw:
            na = old_to_new.get(int(a))
            nb = old_to_new.get(int(b))
            if na is None or nb is None or na == nb:
                continue
            key = (na, nb) if na < nb else (nb, na)
            cl_agg[key] = cl_agg.get(key, 0) + int(hits)
        new_cl = [[a, b, h] for (a, b), h in sorted(cl_agg.items())]

        new_meta = dict(meta)
        new_meta["n_fragments"] = len(new_frags_meta)
        new_meta["fragments"] = new_frags_meta
        new_meta["cannot_link_pairs"] = new_cl
        new_meta["h3_bridge_stats"] = {
            "n_in": n_frags,
            "n_out": len(new_frags_meta),
            "n_merges": n_merges,
            "n_cand_pairs": n_cand_pairs,
            "n_veto_stack": n_veto_stack,
        }
        _save_npz_fast_z1(out_npz, new_meta, new_arrays)
        return {
            "cube_id": meta["cube_id"],
            "n_in": n_frags,
            "n_out": len(new_frags_meta),
            "n_merges": n_merges,
            "n_cand_pairs": n_cand_pairs,
            "n_veto_stack": n_veto_stack,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
