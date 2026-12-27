"""Conflict-free cross-cube raccord stitcher -> assembled global `feuilles`.

Matches per-cube extracted fragments across every face-adjacent cube pair
(sharing a 2*halo = 64-vx overlap zone [-halo, +halo] across their common face):
  1. Parallel (`--jobs N`) KDTree mutual nearest neighbors in each shared overlap strip
     with lazy `.npz` face-strip loading (~30-100x faster on 64-core GH200!):
     - median & 75th-percentile symmetric distance <= tol_vx (default 4.0 vx)
     - mean |n_A · n_B| >= min_normal_dot (default 0.90)
     - minimum overlap support (>= min_matched_voxels, default 120, and
       >= min_overlap_recall, default 0.25, on the smaller border strip)
  2. Optional Stage 1B 2-vx Embedding Seam Oracle integration:
     - `--dump-candidates <json>`: exports all geometrically passing cross-cube
       candidate seams (`seam_id`, `midpoint_xyz`, `points_a_xyz`, `points_b_xyz`
       within ±48 vx of midpoint) for `score_seams_embed.py` (centered 128^3 GPU
       embedding oracle).
     - `--embed-seams <json>`: ingests `seam_embed_scores.json` (`embed_dist`,
       `embed_prob`, `status`), rejecting sheet-skip seams (`embed_dist > max_embed_dist`,
       default 1.8) and boosting confident same-sheet seams (`embed_dist < boost_embed_dist`,
       default 0.8) BEFORE 1-to-1 mutual-best reciprocity and Union-Find ordering!
  3. 1-to-1 mutual-best-match reciprocity per shared face (rejects 1-to-2 merges).
  4. Control-loop global assembly (descending-score Union-Find):
     - Constraint A: Hard same-cube normal-stacking cannot-link check.
     - Constraint B: Cross-face contradictory parallel-offset seam check.
     - Constraint C: Indirect reciprocal partner conflict check.
  5. Spanning-tree BFS normal orientation propagation across every `feuille`
     so all constituent fragments share a globally consistent outward normal sign.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import struct
import sys
import time
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

import stage2_accel as _cpp_accel

_STAGE1B_DIR = Path(__file__).resolve().parent.parent / "stage1b_embed"
if str(_STAGE1B_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE1B_DIR))

_RESCUE_KIND_FROM_CODE = {1: "polluted_p75", 2: "low_recall", 3: "small_mv"}


# Positive neighbor offsets so each undirected shared face is visited once
POS_FACES = (
    ((1, 0, 0), "+Z", "-Z"),
    ((0, 1, 0), "+Y", "-Y"),
    ((0, 0, 1), "+X", "-X"),
)


def _init_single_thread_blas() -> None:
    """Prevent BLAS/OpenMP thread oversubscription inside ProcessPoolExecutor workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _decode_normals(nrm_i8: np.ndarray) -> np.ndarray:
    n = nrm_i8.astype(np.float32) / 127.0
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(l, 1e-6)


_WORKER_NPZ_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_WORKER_NPZ_CACHE_PID: int = -1
_WORKER_NPZ_CACHE_MAX = 64
_FORK_CL_CSR: Optional[Tuple[np.ndarray, np.ndarray]] = None


class _CSRCannotLinkLookup:
    """O(log deg) drop-in `set`-like lookup over symmetric sorted CSR `(indptr, nbrs)`."""
    __slots__ = ("indptr", "nbrs")

    def __init__(self, indptr: np.ndarray, nbrs: np.ndarray) -> None:
        self.indptr = indptr
        self.nbrs = nbrs

    def __contains__(self, pair: Tuple[int, int]) -> bool:
        u, v = pair
        s = int(self.indptr[u])
        e = int(self.indptr[u + 1])
        if s >= e:
            return False
        seg = self.nbrs[s:e]
        idx = int(np.searchsorted(seg, v))
        return idx < (e - s) and int(seg[idx]) == v


def _read_cube_meta_worker(task: Tuple[str, Dict[str, Any]]) -> Tuple[Tuple[int, int, int], str, Dict[str, Any], Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Read cube meta_json in parallel processes (avoids GIL on 25M cannot_link_pairs JSON!)."""
    ext_dir_s, rec = task
    cid = tuple(int(v) for v in rec["cube_id"])
    cpath = os.path.join(ext_dir_s, rec["file"])
    with np.load(cpath, allow_pickle=False) as d:
        cmeta = json.loads(str(d["meta_json"]))
    raw_cl = cmeta.pop("cannot_link_pairs", None)
    if raw_cl:
        arr = np.asarray(raw_cl, dtype=np.int32)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            cl_fa = np.ascontiguousarray(arr[:, 0], dtype=np.int32)
            cl_fb = np.ascontiguousarray(arr[:, 1], dtype=np.int32)
            cl_hits = np.ascontiguousarray(arr[:, 2], dtype=np.int32) if arr.shape[1] >= 3 else np.full(len(arr), 999999, dtype=np.int32)
        else:
            cl_fa = np.empty(0, dtype=np.int32)
            cl_fb = np.empty(0, dtype=np.int32)
            cl_hits = np.empty(0, dtype=np.int32)
    else:
        cl_fa = np.empty(0, dtype=np.int32)
        cl_fb = np.empty(0, dtype=np.int32)
        cl_hits = np.empty(0, dtype=np.int32)
    return cid, cpath, cmeta, rec, cl_fa, cl_fb, cl_hits


def _get_cached_npz(path_str: str) -> Any:
    global _WORKER_NPZ_CACHE_PID
    pid = os.getpid()
    if pid != _WORKER_NPZ_CACHE_PID:
        # Never share forked parent ZipFile FDs across child processes!
        _WORKER_NPZ_CACHE.clear()
        _WORKER_NPZ_CACHE_PID = pid
    d = _WORKER_NPZ_CACHE.get(path_str)
    if d is not None:
        _WORKER_NPZ_CACHE.move_to_end(path_str)
        return d
    d = np.load(path_str, allow_pickle=False)
    _WORKER_NPZ_CACHE[path_str] = d
    if len(_WORKER_NPZ_CACHE) > _WORKER_NPZ_CACHE_MAX:
        _, old_d = _WORKER_NPZ_CACHE.popitem(last=False)
        try:
            old_d.close()
        except Exception:
            pass
    return d


def _sample_points_near_midpoint(
    pos: np.ndarray,
    midpoint: np.ndarray,
    half_win: float = 48.0,
    max_pts: int = 64,
    return_array: bool = False,
) -> Any:
    """Select up to `max_pts` spatially well-distributed L0 (x, y, z) points within
    `±half_win` voxels of `midpoint` along every axis (fits cleanly in 128^3 window)."""
    if len(pos) == 0:
        return np.empty((0, 3), dtype=np.float32) if return_array else []
    in_win = np.all(np.abs(pos - midpoint[None, :]) <= half_win, axis=1)
    pts = pos[in_win]
    if len(pts) == 0:
        d2 = np.sum((pos - midpoint[None, :]) ** 2, axis=1)
        order = np.argsort(d2)[: min(max_pts, len(pos))]
        pts = pos[order]
    elif len(pts) > max_pts:
        key = (
            np.floor(pts[:, 2] / 4.0) * 1e6
            + np.floor(pts[:, 1] / 4.0) * 1e3
            + np.floor(pts[:, 0] / 4.0)
        )
        order = np.argsort(key)
        idx = np.linspace(0, len(pts) - 1, max_pts, dtype=np.int32)
        pts = pts[order[idx]]
    if return_array:
        return np.ascontiguousarray(np.round(pts.astype(np.float64), 2), dtype=np.float32)
    return [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in pts]


def _select_face_medoid(
    mids: np.ndarray,
    axis_xyz: int,
    face_coord: float,
) -> np.ndarray:
    """Pick an ACTUAL on-surface matched point closest to the shared cube face.

    Fixes off-surface coordinate-wise median bugs on curved/horseshoe strips (which caused
    `insufficient_points` / `n_valid=0` in `score_seams_embed.py` and `±24 vx` face-cache misses).
    """
    d_face = np.abs(mids[:, axis_xyz] - float(face_coord))
    sub = mids[d_face <= 8.0]
    if len(sub) == 0:
        sub = mids[d_face <= 16.0]
    if len(sub) == 0:
        sub = mids
    med0 = np.median(sub, axis=0)
    best_i = int(np.argmin(np.sum((sub - med0[None, :]) ** 2, axis=1)))
    return sub[best_i].astype(np.float32)


def _subsample_spatial(pts: np.ndarray, max_pts: int = 64, return_array: bool = False) -> Any:
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32) if return_array else []
    if len(pts) > max_pts:
        key = (
            np.floor(pts[:, 2] / 4.0) * 1e6
            + np.floor(pts[:, 1] / 4.0) * 1e3
            + np.floor(pts[:, 0] / 4.0)
        )
        order = np.argsort(key)
        idx = np.linspace(0, len(pts) - 1, max_pts, dtype=np.int32)
        pts = pts[order[idx]]
    if return_array:
        return np.ascontiguousarray(np.round(pts.astype(np.float64), 2), dtype=np.float32)
    return [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in pts]


def _sample_points_near_face_medoid(
    core_pos: np.ndarray,
    strip_pos: np.ndarray,
    midpoint: np.ndarray,
    axis_xyz: int,
    face_coord: float,
    side_sign: int,
    face_slab_half: float = 22.0,
    half_win: float = 44.0,
    max_pts: int = 64,
    return_array: bool = False,
) -> Any:
    """Sample up to `max_pts` disjoint Cube-A/Cube-B points within `±face_slab_half` of the
    shared cube face AND `±half_win` of the on-surface medoid (100% inside `face_embed_cache`
    AND `128^3` GPU windows, with strictly disjoint Cube A `< face_coord` vs Cube B `>= face_coord`).
    """
    fc = float(face_coord)
    # 1) Primary: core_pos strictly inside this cube's side of the face slab
    if len(core_pos) > 0:
        d_f = np.abs(core_pos[:, axis_xyz] - fc)
        in_slab = (d_f <= face_slab_half) & np.all(np.abs(core_pos - midpoint[None, :]) <= half_win, axis=1)
        pts = core_pos[in_slab]
        if len(pts) >= 8:
            return _subsample_spatial(pts, max_pts=max_pts, return_array=return_array)

    # 2) Secondary: strip_pos restricted STRICTLY to this cube's own half-space (zero self-overlap!)
    if len(strip_pos) > 0:
        side_ok = (strip_pos[:, axis_xyz] < fc) if side_sign < 0 else (strip_pos[:, axis_xyz] >= fc)
        d_f = np.abs(strip_pos[:, axis_xyz] - fc)
        in_slab = side_ok & (d_f <= face_slab_half) & np.all(np.abs(strip_pos - midpoint[None, :]) <= half_win, axis=1)
        pts = strip_pos[in_slab]
        if len(pts) >= 8:
            return _subsample_spatial(pts, max_pts=max_pts, return_array=return_array)

    # 3) Fallback: legacy ±48 vx window around medoid
    out = _sample_points_near_midpoint(core_pos, midpoint, half_win=48.0, max_pts=max_pts, return_array=return_array)
    if len(out) < 8:
        out = _sample_points_near_midpoint(strip_pos, midpoint, half_win=48.0, max_pts=max_pts, return_array=return_array)
    return out


def _score_face_pair(
    pos_a: np.ndarray,
    nrm_a: np.ndarray,
    wt_a: np.ndarray,
    tree_a: cKDTree,
    pos_b: np.ndarray,
    nrm_b: np.ndarray,
    wt_b: np.ndarray,
    tree_b: cKDTree,
    tol_vx: float,
    min_normal_dot: float,
    min_matched_voxels: int,
    min_overlap_recall: float,
    search_gate: float,
    corner_min_voxels: int = 50,
    collect_geometry: bool = False,
    enable_low_recall: bool = False,
    rescue_min_recall: float = 0.08,
    enable_small_mv: bool = False,
    small_mv_min_voxels: int = 35,
) -> Tuple[Dict[str, Any] | None, bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """Score candidate fragment pair (A, B) across a shared overlap strip."""
    d_ab, nn_ab = tree_b.query(pos_a, distance_upper_bound=search_gate)
    valid_a = nn_ab < len(pos_b)
    if not np.any(valid_a):
        return None, False, None, None

    # Query tree_a ONLY at the unique pos_b indices actually matched by pos_a (100% bit-identical!)
    ia_cand = np.flatnonzero(valid_a)
    ib_cand = nn_ab[ia_cand]
    uniq_ib, inv_ib = np.unique(ib_cand, return_inverse=True)
    _d_ba, nn_ba_u = tree_a.query(pos_b[uniq_ib], distance_upper_bound=search_gate)
    mutual_mask = nn_ba_u[inv_ib] == ia_cand
    if not np.any(mutual_mask):
        return None, False, None, None

    ia = ia_cand[mutual_mask]
    ib = ib_cand[mutual_mask]
    dists = d_ab[ia]
    dots = np.sum(nrm_a[ia] * nrm_b[ib], axis=1)
    abs_dots = np.abs(dots)
    w_pair = np.minimum(wt_a[ia].astype(np.int32), wt_b[ib].astype(np.int32))

    diff = pos_b[ib] - pos_a[ia]
    n_disp = np.abs(np.sum(diff * nrm_a[ia], axis=1))
    lat_disp = np.sqrt(np.maximum(dists * dists - n_disp * n_disp, 0.0))

    par_mask = (abs_dots >= 0.80) & (lat_disp <= max(3.0, 0.75 * tol_vx)) & (n_disp > tol_vx)
    par_voxels = int(w_pair[par_mask].sum())
    total_a = int(wt_a.sum())
    total_b = int(wt_b.sum())
    min_border = max(min(total_a, total_b), 1)
    is_contradiction = (
        par_voxels >= max(min_matched_voxels // 2, 40)
        and (par_voxels / min_border) >= 0.15
        and float(np.median(dists)) > tol_vx
    )

    med_dist = float(np.median(dists))
    p75_dist = float(np.percentile(dists, 75))
    mean_abs_dot = float(abs_dots.mean())

    in_tol = (dists <= tol_vx) & (abs_dots >= min_normal_dot * 0.92)
    matched_voxels = int(w_pair[in_tol].sum())
    recall = float(matched_voxels) / float(min_border)

    std_ok = (
        med_dist <= tol_vx
        and p75_dist <= tol_vx
        and mean_abs_dot >= min_normal_dot
        and matched_voxels >= min_matched_voxels
        and recall >= min_overlap_recall
    )
    corner_ok = (
        (not std_ok)
        and corner_min_voxels > 0
        and corner_min_voxels < min_matched_voxels
        and med_dist <= min(2.5, 0.75 * tol_vx)
        and p75_dist <= min(3.0, tol_vx)
        and mean_abs_dot >= max(min_normal_dot, 0.93)
        and matched_voxels >= corner_min_voxels
        and recall >= max(0.20, min_overlap_recall * 0.80)
    )

    if std_ok or corner_ok:
        ia_m = ia[in_tol]
        ib_m = ib[in_tol]
        sign_ab = 1 if float(dots[in_tol].mean()) >= 0.0 else -1
        score = (matched_voxels * recall * mean_abs_dot) / (1.0 + med_dist)
        res: Dict[str, Any] = {
            "score": float(score),
            "geom_score": float(score),
            "median_dist_vx": round(med_dist, 4),
            "p75_dist_vx": round(p75_dist, 4),
            "mean_abs_dot": round(mean_abs_dot, 4),
            "matched_voxels": int(matched_voxels),
            "overlap_recall": round(recall, 4),
            "sign_ab": int(sign_ab),
            "is_corner": bool(corner_ok),
        }
        if collect_geometry:
            mids = 0.5 * (pos_a[ia_m] + pos_b[ib_m])
            mid_xyz = np.median(mids, axis=0).astype(np.float32)
            res["_midpoint_xyz"] = mid_xyz
        return res, False, ia_m, ib_m

    # Stage 2 v3.3 opt-in rescue candidates (strictly coplanar in-tol geometry;
    # ALWAYS gated on strict SurfaceModel 2-vx embedding confirmation downstream!).
    if (enable_low_recall or enable_small_mv) and (not is_contradiction) and np.any(in_tol):
        if (par_voxels / float(min_border)) < 0.10:
            ia_m = ia[in_tol]
            ib_m = ib[in_tol]
            d_in = dists[in_tol]
            ad_in = abs_dots[in_tol]
            med_in = float(np.median(d_in))
            p75_in = float(np.percentile(d_in, 75))
            dot_in = float(ad_in.mean())
            tight_med = min(2.0, 0.5 * tol_vx)
            tight_dot = max(min_normal_dot, 0.94)
            if med_in <= tight_med and dot_in >= tight_dot:
                nd_a = n_disp[in_tol]
                nd_b = np.abs(np.sum(diff[in_tol] * nrm_b[ib_m], axis=1))
                nd_max = np.maximum(nd_a, nd_b)
                nd_med = float(np.median(nd_max))
                nd_p75 = float(np.percentile(nd_max, 75))
                if nd_med <= 1.5 and nd_p75 <= 2.0:
                    rescue_kind: Optional[str] = None
                    if (
                        enable_low_recall
                        and matched_voxels >= min_matched_voxels
                        and recall >= min_overlap_recall
                        and p75_in <= min(2.8, 0.70 * tol_vx)
                    ):
                        rescue_kind = "polluted_p75"
                    elif (
                        enable_low_recall
                        and matched_voxels >= min_matched_voxels
                        and recall >= rescue_min_recall
                        and recall < min_overlap_recall
                        and p75_in <= min(2.8, 0.70 * tol_vx)
                    ):
                        rescue_kind = "low_recall"
                    elif (
                        enable_small_mv
                        and small_mv_min_voxels > 0
                        and small_mv_min_voxels < min_matched_voxels
                        and matched_voxels >= small_mv_min_voxels
                        and matched_voxels < min_matched_voxels
                        and recall >= min_overlap_recall
                        and p75_in <= min(2.5, 0.625 * tol_vx)
                    ):
                        rescue_kind = "small_mv"

                    if rescue_kind is not None:
                        sign_ab = 1 if float(dots[in_tol].mean()) >= 0.0 else -1
                        score = (matched_voxels * max(recall, 0.05) * dot_in) / (1.0 + med_in)
                        res_v33: Dict[str, Any] = {
                            "score": float(score),
                            "geom_score": float(score),
                            "median_dist_vx": round(med_in, 4),
                            "p75_dist_vx": round(p75_in, 4),
                            "mean_abs_dot": round(dot_in, 4),
                            "median_normal_disp_vx": round(nd_med, 4),
                            "matched_voxels": int(matched_voxels),
                            "overlap_recall": round(recall, 4),
                            "sign_ab": int(sign_ab),
                            "is_corner": False,
                            "is_v33_rescue": True,
                            "v33_rescue_kind": rescue_kind,
                        }
                        if collect_geometry:
                            mids = 0.5 * (pos_a[ia_m] + pos_b[ib_m])
                            mid_xyz = np.median(mids, axis=0).astype(np.float32)
                            res_v33["_midpoint_xyz"] = mid_xyz
                        return res_v33, False, ia_m, ib_m

    return None, is_contradiction, None, None


def _select_face_edges_from_raw(
    cid_a: Tuple[int, int, int],
    cid_b: Tuple[int, int, int],
    fa_name: str,
    fb_name: str,
    raw_matches: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]],
    raw_contra: List[Tuple[int, int]],
    len_a_by_u: Dict[int, int],
    len_b_by_u: Dict[int, int],
    *,
    tol_vx: float,
    min_normal_dot: float,
    min_matched_voxels: int,
    allow_one_to_many: bool,
    max_strip_overlap: float,
    cl_a_set: Set[Tuple[int, int]],
    cl_b_set: Set[Tuple[int, int]],
    embed_scores_face: Optional[Dict[str, Dict[str, Any]]],
    max_embed_dist: float,
    boost_embed_dist: float,
    embed_rescue_1toN: bool,
    rescue_embed_dist: float,
    rescue_max_strip_overlap: float,
    embed_rescue_corners: bool,
    corner_embed_dist: float,
    embed_rescue_low_recall: bool,
    embed_rescue_small_mv: bool,
    embed_rescue_MtoN: bool,
    v33_rescue_embed_dist: float,
) -> Dict[str, Any]:
    """Apply Stage 1B embed scores and conflict-free face edge selection on raw geometric matches."""
    contra_pairs: List[Tuple[int, int]] = list(raw_contra)
    face_matches: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = []
    n_embed_scored = 0
    n_embed_rejected = 0
    n_embed_boosted = 0

    for ua, ub, info_src, ia_m, ib_m in raw_matches:
        is_v33_cand = bool(info_src.get("is_v33_rescue", False))
        if is_v33_cand and embed_scores_face is None:
            continue
        info = dict(info_src)
        seam_id = info["seam_id"]
        if embed_scores_face is not None:
            es = embed_scores_face.get(seam_id)
            if es is not None and es.get("status", "ok") == "ok":
                n_embed_scored += 1
                e_dist = float(es["embed_dist"])
                e_prob = float(es.get("embed_prob", np.exp(-0.5 * e_dist * e_dist)))
                info["embed_dist"] = round(e_dist, 4)
                info["embed_prob"] = round(e_prob, 4)
                if is_v33_cand:
                    eff_max_ed = min(v33_rescue_embed_dist, max_embed_dist)
                elif info.get("is_corner"):
                    eff_max_ed = min(1.2, max_embed_dist)
                else:
                    eff_max_ed = max_embed_dist
                if e_dist > eff_max_ed:
                    n_embed_rejected += 1
                    if e_dist > max_embed_dist:
                        contra_pairs.append((ua, ub))
                    continue
                if e_dist < boost_embed_dist:
                    n_embed_boosted += 1
                    info["score"] = float(info["geom_score"]) * (1.5 + e_prob)
                else:
                    info["score"] = float(info["geom_score"]) * max(0.25, e_prob)
            elif is_v33_cand:
                continue
        face_matches.append((ua, ub, info, ia_m, ib_m))

    edges: List[Dict[str, Any]] = []
    partners: List[Tuple[int, str, int]] = []
    n_one_to_many = 0
    n_rescued_1toN = 0
    n_rescued_corners = 0
    n_rescued_low_recall = 0
    n_rescued_small_mv = 0
    n_rescued_polluted_p75 = 0
    n_rescued_MtoN = 0
    use_v32_v33_select = bool(
        embed_rescue_1toN
        or embed_rescue_corners
        or embed_rescue_low_recall
        or embed_rescue_small_mv
        or embed_rescue_MtoN
    )
    if face_matches:
        if use_v32_v33_select:
            filtered: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = []
            v33_secondary: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = []
            for ua, ub, info, ia_m, ib_m in face_matches:
                if info.get("is_v33_rescue", False):
                    rk = info.get("v33_rescue_kind", "")
                    if rk == "polluted_p75":
                        filtered.append((ua, ub, info, ia_m, ib_m))
                    else:
                        v33_secondary.append((ua, ub, info, ia_m, ib_m))
                    continue
                if info.get("is_corner", False):
                    if not embed_rescue_corners:
                        continue
                    ed = info.get("embed_dist")
                    if ed is None or float(ed) > corner_embed_dist:
                        continue
                    if (
                        float(info["median_dist_vx"]) > min(2.0, 0.5 * tol_vx)
                        or float(info["p75_dist_vx"]) > min(2.5, 0.75 * tol_vx)
                        or float(info["mean_abs_dot"]) < max(min_normal_dot, 0.94)
                    ):
                        continue
                filtered.append((ua, ub, info, ia_m, ib_m))

            if filtered or v33_secondary:
                best_for_a_v32: Dict[int, Tuple[float, int, Dict[str, Any], np.ndarray, np.ndarray]] = {}
                best_for_b_v32: Dict[int, Tuple[float, int, Dict[str, Any], np.ndarray, np.ndarray]] = {}
                for ua, ub, info, ia_m, ib_m in filtered:
                    sc = float(info["score"])
                    if ua not in best_for_a_v32 or sc > best_for_a_v32[ua][0]:
                        best_for_a_v32[ua] = (sc, ub, info, ia_m, ib_m)
                    if ub not in best_for_b_v32 or sc > best_for_b_v32[ub][0]:
                        best_for_b_v32[ub] = (sc, ua, info, ia_m, ib_m)

                used_a_v32: Dict[int, np.ndarray] = {}
                used_b_v32: Dict[int, np.ndarray] = {}
                partners_a_v32: Dict[int, List[int]] = {}
                partners_b_v32: Dict[int, List[int]] = {}
                accepted_pairs: Set[Tuple[int, int]] = set()

                for ua in sorted(best_for_a_v32.keys()):
                    _, ub, info, ia_m, ib_m = best_for_a_v32[ua]
                    if ub in best_for_b_v32 and best_for_b_v32[ub][1] == ua:
                        accepted_pairs.add((ua, ub))
                        partners.append((ua, fa_name, ub))
                        partners.append((ub, fb_name, ua))
                        partners_a_v32.setdefault(ua, []).append(ub)
                        partners_b_v32.setdefault(ub, []).append(ua)
                        ua_u = used_a_v32.get(ua)
                        if ua_u is None:
                            ua_u = np.zeros(len_a_by_u[ua], dtype=bool)
                            used_a_v32[ua] = ua_u
                        if ia_m.size > 0:
                            ua_u[ia_m] = True
                        ub_u = used_b_v32.get(ub)
                        if ub_u is None:
                            ub_u = np.zeros(len_b_by_u[ub], dtype=bool)
                            used_b_v32[ub] = ub_u
                        if ib_m.size > 0:
                            ub_u[ib_m] = True
                        if info.get("is_corner", False):
                            n_rescued_corners += 1
                        if info.get("v33_rescue_kind") == "polluted_p75":
                            n_rescued_polluted_p75 += 1
                        edges.append(
                            {
                                "u": ua, "v": ub,
                                "cube_a": list(cid_a), "cube_b": list(cid_b),
                                "face_a": fa_name, "face_b": fb_name,
                                **info,
                            }
                        )

                if embed_rescue_1toN and filtered:
                    tight_med = min(2.0, 0.5 * tol_vx)
                    tight_p75 = min(3.0, 0.75 * tol_vx)
                    tight_dot = max(min_normal_dot, 0.94)
                    rem = [item for item in filtered if (item[0], item[1]) not in accepted_pairs]
                    rem.sort(key=lambda item: (-float(item[2]["score"]), item[0], item[1]))
                    for ua, ub, info, ia_m, ib_m in rem:
                        ed = info.get("embed_dist")
                        if ed is None or float(ed) > rescue_embed_dist:
                            continue
                        if (
                            float(info["median_dist_vx"]) > tight_med
                            or float(info["p75_dist_vx"]) > tight_p75
                            or float(info["mean_abs_dot"]) < tight_dot
                        ):
                            continue
                        pa_list = partners_a_v32.get(ua)
                        pb_list = partners_b_v32.get(ub)
                        a_unpaired = not pa_list
                        b_unpaired = not pb_list
                        if not (a_unpaired or b_unpaired):
                            continue
                        if b_unpaired and best_for_b_v32[ub][1] != ua:
                            continue
                        if a_unpaired and best_for_a_v32[ua][1] != ub:
                            continue
                        if pa_list and any((min(ub, ob), max(ub, ob)) in cl_b_set for ob in pa_list):
                            continue
                        if pb_list and any((min(ua, oa), max(ua, oa)) in cl_a_set for oa in pb_list):
                            continue

                        ua_u = used_a_v32.get(ua)
                        if ua_u is not None and ia_m.size > 0:
                            if float(np.count_nonzero(ua_u[ia_m])) / float(ia_m.size) > rescue_max_strip_overlap:
                                continue
                        ub_u = used_b_v32.get(ub)
                        if ub_u is not None and ib_m.size > 0:
                            if float(np.count_nonzero(ub_u[ib_m])) / float(ib_m.size) > rescue_max_strip_overlap:
                                continue

                        accepted_pairs.add((ua, ub))
                        if not pa_list:
                            partners.append((ua, fa_name, ub))
                        if not pb_list:
                            partners.append((ub, fb_name, ua))
                        partners_a_v32.setdefault(ua, []).append(ub)
                        partners_b_v32.setdefault(ub, []).append(ua)
                        if ua_u is None:
                            ua_u = np.zeros(len_a_by_u[ua], dtype=bool)
                            used_a_v32[ua] = ua_u
                        if ia_m.size > 0:
                            ua_u[ia_m] = True
                        if ub_u is None:
                            ub_u = np.zeros(len_b_by_u[ub], dtype=bool)
                            used_b_v32[ub] = ub_u
                        if ib_m.size > 0:
                            ub_u[ib_m] = True
                        info_out = dict(info)
                        info_out["is_embed_rescued_1toN"] = True
                        n_one_to_many += 1
                        n_rescued_1toN += 1
                        if info_out.get("is_corner", False):
                            n_rescued_corners += 1
                        if info_out.get("v33_rescue_kind") == "polluted_p75":
                            n_rescued_polluted_p75 += 1
                        edges.append(
                            {
                                "u": ua, "v": ub,
                                "cube_a": list(cid_a), "cube_b": list(cid_b),
                                "face_a": fa_name, "face_b": fb_name,
                                **info_out,
                            }
                        )

                if embed_rescue_low_recall or embed_rescue_small_mv or embed_rescue_MtoN:
                    tight_med_33 = min(2.0, 0.5 * tol_vx)
                    tight_p75_33 = min(2.8, 0.70 * tol_vx)
                    tight_dot_33 = max(min_normal_dot, 0.94)
                    v33_pool: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = list(v33_secondary)
                    if embed_rescue_MtoN:
                        for item in filtered:
                            if (item[0], item[1]) not in accepted_pairs:
                                v33_pool.append(item)
                    v33_pool.sort(key=lambda item: (-float(item[2]["score"]), item[0], item[1]))
                    for ua, ub, info, ia_m, ib_m in v33_pool:
                        if (ua, ub) in accepted_pairs:
                            continue
                        ed = info.get("embed_dist")
                        if ed is None or float(ed) > v33_rescue_embed_dist:
                            continue
                        if (
                            float(info["median_dist_vx"]) > tight_med_33
                            or float(info["p75_dist_vx"]) > tight_p75_33
                            or float(info["mean_abs_dot"]) < tight_dot_33
                        ):
                            continue
                        pa_list = partners_a_v32.get(ua)
                        pb_list = partners_b_v32.get(ub)
                        a_unpaired = not pa_list
                        b_unpaired = not pb_list
                        is_mton = (not a_unpaired) and (not b_unpaired)
                        is_v33_r = bool(info.get("is_v33_rescue", False))
                        rk = str(info.get("v33_rescue_kind", ""))
                        if is_mton:
                            if not embed_rescue_MtoN:
                                continue
                            if rk == "small_mv" or int(info["matched_voxels"]) < min_matched_voxels:
                                continue
                        elif not is_v33_r:
                            continue
                        if pa_list and any((min(ub, ob), max(ub, ob)) in cl_b_set for ob in pa_list):
                            continue
                        if pb_list and any((min(ua, oa), max(ua, oa)) in cl_a_set for oa in pb_list):
                            continue

                        ua_u = used_a_v32.get(ua)
                        if ua_u is not None and ia_m.size > 0:
                            if float(np.count_nonzero(ua_u[ia_m])) / float(ia_m.size) > rescue_max_strip_overlap:
                                continue
                        ub_u = used_b_v32.get(ub)
                        if ub_u is not None and ib_m.size > 0:
                            if float(np.count_nonzero(ub_u[ib_m])) / float(ib_m.size) > rescue_max_strip_overlap:
                                continue

                        accepted_pairs.add((ua, ub))
                        if not pa_list:
                            partners.append((ua, fa_name, ub))
                        if not pb_list:
                            partners.append((ub, fb_name, ua))
                        partners_a_v32.setdefault(ua, []).append(ub)
                        partners_b_v32.setdefault(ub, []).append(ua)
                        if ua_u is None:
                            ua_u = np.zeros(len_a_by_u[ua], dtype=bool)
                            used_a_v32[ua] = ua_u
                        if ia_m.size > 0:
                            ua_u[ia_m] = True
                        if ub_u is None:
                            ub_u = np.zeros(len_b_by_u[ub], dtype=bool)
                            used_b_v32[ub] = ub_u
                        if ib_m.size > 0:
                            ub_u[ib_m] = True
                        info_out = dict(info)
                        info_out["is_v33_rescued"] = True
                        if is_mton:
                            info_out["is_MtoN_bridge"] = True
                            n_rescued_MtoN += 1
                            n_one_to_many += 1
                        elif (not a_unpaired) or (not b_unpaired):
                            info_out["is_embed_rescued_1toN"] = True
                            n_one_to_many += 1
                        if rk == "low_recall":
                            n_rescued_low_recall += 1
                        elif rk == "small_mv":
                            n_rescued_small_mv += 1
                        elif rk == "polluted_p75":
                            n_rescued_polluted_p75 += 1
                        edges.append(
                            {
                                "u": ua, "v": ub,
                                "cube_a": list(cid_a), "cube_b": list(cid_b),
                                "face_a": fa_name, "face_b": fb_name,
                                **info_out,
                            }
                        )
        elif allow_one_to_many:
            face_matches.sort(key=lambda item: (-item[2]["score"], item[0], item[1]))
            used_a: Dict[int, np.ndarray] = {}
            used_b: Dict[int, np.ndarray] = {}
            partners_a: Dict[int, List[int]] = {}
            partners_b: Dict[int, List[int]] = {}

            for ua, ub, info, ia_m, ib_m in face_matches:
                pa_list = partners_a.get(ua)
                if pa_list and any((min(ub, ob), max(ub, ob)) in cl_b_set for ob in pa_list):
                    continue
                pb_list = partners_b.get(ub)
                if pb_list and any((min(ua, oa), max(ua, oa)) in cl_a_set for oa in pb_list):
                    continue

                ua_used = used_a.get(ua)
                if ua_used is not None and ia_m.size > 0:
                    if float(np.count_nonzero(ua_used[ia_m])) / float(ia_m.size) > max_strip_overlap:
                        continue
                ub_used = used_b.get(ub)
                if ub_used is not None and ib_m.size > 0:
                    if float(np.count_nonzero(ub_used[ib_m])) / float(ib_m.size) > max_strip_overlap:
                        continue

                is_secondary = bool(pa_list or pb_list)
                if is_secondary:
                    if (
                        float(info["median_dist_vx"]) > min(2.5, 0.75 * tol_vx)
                        or float(info["mean_abs_dot"]) < max(min_normal_dot, 0.93)
                    ):
                        continue
                    if "embed_dist" in info and float(info["embed_dist"]) > min(1.2, max_embed_dist):
                        continue
                    n_one_to_many += 1
                if not pa_list:
                    partners.append((ua, fa_name, ub))
                if not pb_list:
                    partners.append((ub, fb_name, ua))
                partners_a.setdefault(ua, []).append(ub)
                partners_b.setdefault(ub, []).append(ua)
                if ua_used is None:
                    ua_used = np.zeros(len_a_by_u[ua], dtype=bool)
                    used_a[ua] = ua_used
                if ia_m.size > 0:
                    ua_used[ia_m] = True
                if ub_used is None:
                    ub_used = np.zeros(len_b_by_u[ub], dtype=bool)
                    used_b[ub] = ub_used
                if ib_m.size > 0:
                    ub_used[ib_m] = True
                edges.append(
                    {
                        "u": ua, "v": ub,
                        "cube_a": list(cid_a), "cube_b": list(cid_b),
                        "face_a": fa_name, "face_b": fb_name,
                        **info,
                    }
                )
        else:
            best_for_a: Dict[int, Tuple[float, int, Dict[str, Any]]] = {}
            best_for_b: Dict[int, Tuple[float, int, Dict[str, Any]]] = {}
            for ua, ub, info, _, _ in face_matches:
                sc = info["score"]
                if ua not in best_for_a or sc > best_for_a[ua][0]:
                    best_for_a[ua] = (sc, ub, info)
                if ub not in best_for_b or sc > best_for_b[ub][0]:
                    best_for_b[ub] = (sc, ua, info)

            for ua, (_, ub, info) in best_for_a.items():
                if ub in best_for_b and best_for_b[ub][1] == ua:
                    partners.append((ua, fa_name, ub))
                    partners.append((ub, fb_name, ua))
                    edges.append(
                        {
                            "u": ua, "v": ub,
                            "cube_a": list(cid_a), "cube_b": list(cid_b),
                            "face_a": fa_name, "face_b": fb_name,
                            **info,
                        }
                    )

    return {
        "edges": edges,
        "partners": partners,
        "contra_pairs": contra_pairs,
        "embed_counts": (n_embed_scored, n_embed_rejected, n_embed_boosted),
        "n_one_to_many": n_one_to_many,
        "n_rescued_1toN": n_rescued_1toN,
        "n_rescued_corners": n_rescued_corners,
        "n_rescued_low_recall": n_rescued_low_recall,
        "n_rescued_small_mv": n_rescued_small_mv,
        "n_rescued_polluted_p75": n_rescued_polluted_p75,
        "n_rescued_MtoN": n_rescued_MtoN,
    }


def _eval_shared_face_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate all overlapping fragment pairs across one shared cube face lazily.

    Uses C++17 2-level spatial-grid exact matcher when available (~50-100x faster
    than Python+SciPy cKDTree, 100% exact mutual NN semantics).
    """
    cid_a = tuple(job["cid_a"])
    cid_b = tuple(job["cid_b"])
    fa_name = job["fa_name"]
    fb_name = job["fb_name"]
    frags_a: List[Tuple[int, int]] = job["frags_a"]  # (fid_a, ua)
    frags_b: List[Tuple[int, int]] = job["frags_b"]  # (fid_b, ub)
    tol_vx = float(job["tol_vx"])
    min_normal_dot = float(job["min_normal_dot"])
    min_matched_voxels = int(job["min_matched_voxels"])
    min_overlap_recall = float(job["min_overlap_recall"])
    search_gate = float(job["search_gate"])
    corner_min_voxels = int(job["corner_min_voxels"])
    allow_one_to_many = bool(job["allow_one_to_many"])
    max_strip_overlap = float(job["max_strip_overlap"])
    if _FORK_CL_CSR is not None and job["cl_a_pairs"] is None:
        cl_a_set: Any = _CSRCannotLinkLookup(_FORK_CL_CSR[0], _FORK_CL_CSR[1])
        cl_b_set: Any = cl_a_set
    else:
        cl_a_set = set(job["cl_a_pairs"]) if job["cl_a_pairs"] else set()
        cl_b_set = set(job["cl_b_pairs"]) if job["cl_b_pairs"] else set()
    want_dump = bool(job["want_dump"])
    want_dump_bin = bool(job.get("want_dump_bin", False))
    want_raw_cache = bool(job.get("want_raw_cache", False))
    embed_scores_face: Optional[Dict[str, Dict[str, Any]]] = job["embed_scores_face"]
    max_embed_dist = float(job["max_embed_dist"])
    boost_embed_dist = float(job["boost_embed_dist"])
    embed_rescue_1toN = bool(job.get("embed_rescue_1toN", False))
    rescue_embed_dist = float(job.get("rescue_embed_dist", 0.70))
    rescue_max_strip_overlap = float(job.get("rescue_max_strip_overlap", 0.02))
    embed_rescue_corners = bool(job.get("embed_rescue_corners", False))
    corner_embed_dist = float(job.get("corner_embed_dist", 0.85))
    embed_rescue_low_recall = bool(job.get("embed_rescue_low_recall", False))
    rescue_min_recall = float(job.get("rescue_min_recall", 0.08))
    embed_rescue_small_mv = bool(job.get("embed_rescue_small_mv", False))
    small_mv_min_voxels = int(job.get("small_mv_min_voxels", 35))
    embed_rescue_MtoN = bool(job.get("embed_rescue_MtoN", False))
    v33_rescue_embed_dist = float(job.get("v33_rescue_embed_dist", 0.65))
    face_medoid_samples = bool(job.get("face_medoid_samples", False))
    face_axis_xyz = int(job.get("face_axis_xyz", -1))
    face_coord = float(job.get("face_coord", 0.0))

    raw_contra: List[Tuple[int, int]] = []
    dumped: List[Dict[str, Any]] = []
    dumped_bin: Optional[Tuple[Any, ...]] = None
    raw_matches: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = []
    len_a_by_u: Dict[int, int] = {}
    len_b_by_u: Dict[int, int] = {}
    use_cpp = _cpp_accel.is_available()
    compact_face_cache: Optional[Tuple[Any, ...]] = None

    da = _get_cached_npz(job["file_a"])
    db = _get_cached_npz(job["file_b"])
    if True:
        if use_cpp:
            meta_a: List[Tuple[int, int, np.ndarray]] = []  # (fid, ua, pos)
            a_pos_l: List[np.ndarray] = []
            a_nrm_l: List[np.ndarray] = []
            a_wt_l: List[np.ndarray] = []
            a_off = [0]
            for fid_a, ua in frags_a:
                pos = da[f"f{fid_a}_strip_{fa_name}_pos"]
                if len(pos) == 0:
                    continue
                nrm_i8 = da[f"f{fid_a}_strip_{fa_name}_nrm"]
                wt = da[f"f{fid_a}_strip_{fa_name}_wt"]
                meta_a.append((fid_a, ua, pos))
                len_a_by_u[ua] = len(pos)
                a_pos_l.append(pos)
                a_nrm_l.append(nrm_i8)
                a_wt_l.append(wt)
                a_off.append(a_off[-1] + len(pos))

            meta_b: List[Tuple[int, int, np.ndarray]] = []
            b_pos_l: List[np.ndarray] = []
            b_nrm_l: List[np.ndarray] = []
            b_wt_l: List[np.ndarray] = []
            b_off = [0]
            for fid_b, ub in frags_b:
                pos = db[f"f{fid_b}_strip_{fb_name}_pos"]
                if len(pos) == 0:
                    continue
                nrm_i8 = db[f"f{fid_b}_strip_{fb_name}_nrm"]
                wt = db[f"f{fid_b}_strip_{fb_name}_wt"]
                meta_b.append((fid_b, ub, pos))
                len_b_by_u[ub] = len(pos)
                b_pos_l.append(pos)
                b_nrm_l.append(nrm_i8)
                b_wt_l.append(wt)
                b_off.append(b_off[-1] + len(pos))

            if not meta_a or not meta_b:
                return {
                    "edges": [], "partners": [], "contra_pairs": [], "dumped": [],
                    "dumped_bin": None,
                    "embed_counts": (0, 0, 0), "n_one_to_many": 0, "raw_face_cache": None,
                }

            (
                m_ia, m_ib, m_score, m_med, m_p75, m_dot, m_nd,
                m_mv, m_rec, m_sign, m_flags, m_off, m_len,
                ia_m_flat, ib_m_flat, c_ia, c_ib,
            ) = _cpp_accel.match_shared_face_cpp(
                np.asarray(a_off, dtype=np.int32),
                np.concatenate(a_pos_l, axis=0),
                np.concatenate(a_nrm_l, axis=0),
                np.concatenate(a_wt_l, axis=0),
                np.asarray(b_off, dtype=np.int32),
                np.concatenate(b_pos_l, axis=0),
                np.concatenate(b_nrm_l, axis=0),
                np.concatenate(b_wt_l, axis=0),
                tol_vx=tol_vx,
                min_normal_dot=min_normal_dot,
                min_matched_voxels=min_matched_voxels,
                min_overlap_recall=min_overlap_recall,
                search_gate=search_gate,
                corner_min_voxels=corner_min_voxels,
                enable_low_recall=embed_rescue_low_recall,
                rescue_min_recall=rescue_min_recall,
                enable_small_mv=embed_rescue_small_mv,
                small_mv_min_voxels=small_mv_min_voxels,
            )

            for idx_a, idx_b in zip(c_ia.tolist(), c_ib.tolist()):
                raw_contra.append((meta_a[idx_a][1], meta_b[idx_b][1]))

            # Cache core_pos loads within this face so fragments with multiple matches decompress ONCE!
            core_a_cache: Dict[int, np.ndarray] = {}
            core_b_cache: Dict[int, np.ndarray] = {}
            da_files = set(da.files) if want_dump else None
            db_files = set(db.files) if want_dump else None

            n_m = len(m_ia)
            if want_dump and want_dump_bin and n_m > 0:
                db_u = np.empty(n_m, dtype=np.int32)
                db_v = np.empty(n_m, dtype=np.int32)
                db_fa = np.empty(n_m, dtype=np.int32)
                db_fb = np.empty(n_m, dtype=np.int32)
                db_mid = np.empty((n_m, 3), dtype=np.float32)
                db_pa_len = np.empty(n_m, dtype=np.uint8)
                db_pb_len = np.empty(n_m, dtype=np.uint8)
                db_pa_list: List[np.ndarray] = []
                db_pb_list: List[np.ndarray] = []

            for k in range(n_m):
                idx_a = int(m_ia[k])
                idx_b = int(m_ib[k])
                fid_a, ua, pa = meta_a[idx_a]
                fid_b, ub, pb = meta_b[idx_b]
                fl = int(m_flags[k])
                is_corner = bool(fl & 1)
                is_v33 = bool(fl & 2)
                rk_code = (fl >> 2) & 3
                seam_id = (
                    f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}:{fid_a}"
                    f"__{cid_b[0]}_{cid_b[1]}_{cid_b[2]}:{fid_b}"
                )
                sc_val = float(m_score[k])
                info: Dict[str, Any] = {
                    "seam_id": seam_id,
                    "score": sc_val,
                    "geom_score": sc_val,
                    "median_dist_vx": round(float(m_med[k]), 4),
                    "p75_dist_vx": round(float(m_p75[k]), 4),
                    "mean_abs_dot": round(float(m_dot[k]), 4),
                    "matched_voxels": int(m_mv[k]),
                    "overlap_recall": round(float(m_rec[k]), 4),
                    "sign_ab": int(m_sign[k]),
                    "is_corner": is_corner,
                }
                if is_v33:
                    info["median_normal_disp_vx"] = round(float(m_nd[k]), 4)
                    info["is_v33_rescue"] = True
                    info["v33_rescue_kind"] = _RESCUE_KIND_FROM_CODE.get(rk_code, "")

                o0 = int(m_off[k])
                o1 = o0 + int(m_len[k])
                ia_m = ia_m_flat[o0:o1]
                ib_m = ib_m_flat[o0:o1]

                if want_dump:
                    if fid_a not in core_a_cache:
                        ca_key = f"f{fid_a}_core_pos"
                        core_a_cache[fid_a] = da[ca_key] if ca_key in da_files else pa
                    if fid_b not in core_b_cache:
                        cb_key = f"f{fid_b}_core_pos"
                        core_b_cache[fid_b] = db[cb_key] if cb_key in db_files else pb
                    pts_a_src = core_a_cache[fid_a]
                    pts_b_src = core_b_cache[fid_b]
                    mids_m = 0.5 * (pa[ia_m] + pb[ib_m])
                    if face_medoid_samples and face_axis_xyz >= 0 and len(ia_m) > 0:
                        mid_xyz = _select_face_medoid(mids_m, face_axis_xyz, face_coord)
                        pts_a = _sample_points_near_face_medoid(
                            pts_a_src, pa, mid_xyz, face_axis_xyz, face_coord, side_sign=-1,
                            face_slab_half=22.0, half_win=44.0, max_pts=64, return_array=want_dump_bin,
                        )
                        pts_b = _sample_points_near_face_medoid(
                            pts_b_src, pb, mid_xyz, face_axis_xyz, face_coord, side_sign=+1,
                            face_slab_half=22.0, half_win=44.0, max_pts=64, return_array=want_dump_bin,
                        )
                    else:
                        mid_xyz = np.median(mids_m, axis=0).astype(np.float32)
                        pts_a = _sample_points_near_midpoint(pts_a_src, mid_xyz, half_win=48.0, max_pts=64, return_array=want_dump_bin)
                        pts_b = _sample_points_near_midpoint(pts_b_src, mid_xyz, half_win=48.0, max_pts=64, return_array=want_dump_bin)
                        if len(pts_a) < 8:
                            pts_a = _sample_points_near_midpoint(pa, mid_xyz, half_win=48.0, max_pts=64, return_array=want_dump_bin)
                        if len(pts_b) < 8:
                            pts_b = _sample_points_near_midpoint(pb, mid_xyz, half_win=48.0, max_pts=64, return_array=want_dump_bin)
                    if want_dump_bin:
                        db_u[k] = ua
                        db_v[k] = ub
                        db_fa[k] = fid_a
                        db_fb[k] = fid_b
                        db_mid[k, 0] = round(float(mid_xyz[0]), 2)
                        db_mid[k, 1] = round(float(mid_xyz[1]), 2)
                        db_mid[k, 2] = round(float(mid_xyz[2]), 2)
                        db_pa_len[k] = len(pts_a)
                        db_pb_len[k] = len(pts_b)
                        if len(pts_a) > 0:
                            db_pa_list.append(pts_a)
                        if len(pts_b) > 0:
                            db_pb_list.append(pts_b)
                    else:
                        dumped.append(
                            {
                                "seam_id": seam_id,
                                "u": int(ua),
                                "v": int(ub),
                                "cube_a": list(cid_a),
                                "frag_a": int(fid_a),
                                "cube_b": list(cid_b),
                                "frag_b": int(fid_b),
                                "face_a": fa_name,
                                "face_b": fb_name,
                                "geom_score": round(float(info["geom_score"]), 4),
                                "median_dist_vx": info["median_dist_vx"],
                                "p75_dist_vx": info["p75_dist_vx"],
                                "mean_abs_dot": info["mean_abs_dot"],
                                "matched_voxels": info["matched_voxels"],
                                "overlap_recall": info["overlap_recall"],
                                "midpoint_xyz": [round(float(v), 2) for v in mid_xyz.tolist()],
                                "points_a_xyz": pts_a,
                                "points_b_xyz": pts_b,
                            }
                        )

                raw_matches.append((ua, ub, info, ia_m, ib_m))

            if want_dump and want_dump_bin and n_m > 0:
                dumped_bin = (
                    cid_a, cid_b, fa_name, fb_name,
                    db_u, db_v, db_fa, db_fb,
                    np.round(m_score.astype(np.float64), 4).astype(np.float32),
                    np.round(m_med.astype(np.float64), 4).astype(np.float32),
                    np.round(m_p75.astype(np.float64), 4).astype(np.float32),
                    np.round(m_dot.astype(np.float64), 4).astype(np.float32),
                    m_mv.astype(np.int32, copy=False),
                    np.round(m_rec.astype(np.float64), 4).astype(np.float32),
                    db_mid,
                    np.concatenate(db_pa_list, axis=0) if db_pa_list else np.empty((0, 3), dtype=np.float32),
                    db_pa_len,
                    np.concatenate(db_pb_list, axis=0) if db_pb_list else np.empty((0, 3), dtype=np.float32),
                    db_pb_len,
                )

            if want_raw_cache and (n_m > 0 or len(raw_contra) > 0):
                # Ultra-compact zero-dict face cache (~20x smaller than raw Python dicts!):
                # Exact lossless pruning: only store ia_m/ib_m for fragments appearing >=2 times on this face!
                ma_u = np.asarray([x[1] for x in meta_a], dtype=np.int32)
                ma_fid = np.asarray([x[0] for x in meta_a], dtype=np.int32)
                ma_len = np.asarray([len(x[2]) for x in meta_a], dtype=np.int32)
                mb_u = np.asarray([x[1] for x in meta_b], dtype=np.int32)
                mb_fid = np.asarray([x[0] for x in meta_b], dtype=np.int32)
                mb_len = np.asarray([len(x[2]) for x in meta_b], dtype=np.int32)

                dt_a = np.uint16 if (ma_len.size == 0 or int(ma_len.max()) < 65535) else np.int32
                dt_b = np.uint16 if (mb_len.size == 0 or int(mb_len.max()) < 65535) else np.int32
                if n_m > 0:
                    cnt_a = np.bincount(m_ia, minlength=len(meta_a))
                    cnt_b = np.bincount(m_ib, minlength=len(meta_b))
                    keep_a = cnt_a[m_ia] >= 2
                    keep_b = cnt_b[m_ib] >= 2
                    ia_off_c = np.zeros(n_m + 1, dtype=np.int32)
                    ib_off_c = np.zeros(n_m + 1, dtype=np.int32)
                    ia_parts: List[np.ndarray] = []
                    ib_parts: List[np.ndarray] = []
                    cur_a = 0
                    cur_b = 0
                    for k in range(n_m):
                        o0 = int(m_off[k])
                        ln = int(m_len[k])
                        if keep_a[k] and ln > 0:
                            ia_parts.append(ia_m_flat[o0 : o0 + ln].astype(dt_a, copy=False))
                            cur_a += ln
                        ia_off_c[k + 1] = cur_a
                        if keep_b[k] and ln > 0:
                            ib_parts.append(ib_m_flat[o0 : o0 + ln].astype(dt_b, copy=False))
                            cur_b += ln
                        ib_off_c[k + 1] = cur_b
                    ia_flat_c = np.concatenate(ia_parts) if ia_parts else np.empty(0, dtype=dt_a)
                    ib_flat_c = np.concatenate(ib_parts) if ib_parts else np.empty(0, dtype=dt_b)
                else:
                    ia_off_c = np.zeros(1, dtype=np.int32)
                    ib_off_c = np.zeros(1, dtype=np.int32)
                    ia_flat_c = np.empty(0, dtype=dt_a)
                    ib_flat_c = np.empty(0, dtype=dt_b)

                compact_face_cache = (
                    "v2", cid_a, cid_b, fa_name, fb_name,
                    ma_u, ma_fid, ma_len, mb_u, mb_fid, mb_len,
                    m_ia.astype(np.int32, copy=False), m_ib.astype(np.int32, copy=False),
                    m_score.astype(np.float64, copy=False),
                    m_med.astype(np.float32, copy=False),
                    m_p75.astype(np.float32, copy=False),
                    m_dot.astype(np.float32, copy=False),
                    m_nd.astype(np.float32, copy=False),
                    m_mv.astype(np.int32, copy=False),
                    m_rec.astype(np.float32, copy=False),
                    m_sign.astype(np.int8, copy=False),
                    m_flags.astype(np.uint8, copy=False),
                    ia_off_c, ia_flat_c, ib_off_c, ib_flat_c,
                    np.asarray([c[0] for c in raw_contra], dtype=np.int32) if raw_contra else np.empty(0, dtype=np.int32),
                    np.asarray([c[1] for c in raw_contra], dtype=np.int32) if raw_contra else np.empty(0, dtype=np.int32),
                )
        else:
            list_a: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for fid_a, ua in frags_a:
                pos = da[f"f{fid_a}_strip_{fa_name}_pos"]
                if len(pos) == 0:
                    continue
                nrm = _decode_normals(da[f"f{fid_a}_strip_{fa_name}_nrm"])
                wt = da[f"f{fid_a}_strip_{fa_name}_wt"]
                len_a_by_u[ua] = len(pos)
                list_a.append((fid_a, ua, pos, nrm, wt, pos.min(axis=0), pos.max(axis=0)))

            list_b: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for fid_b, ub in frags_b:
                pos = db[f"f{fid_b}_strip_{fb_name}_pos"]
                if len(pos) == 0:
                    continue
                nrm = _decode_normals(db[f"f{fid_b}_strip_{fb_name}_nrm"])
                wt = db[f"f{fid_b}_strip_{fb_name}_wt"]
                len_b_by_u[ub] = len(pos)
                list_b.append((fid_b, ub, pos, nrm, wt, pos.min(axis=0), pos.max(axis=0)))

            if not list_a or not list_b:
                return {
                    "edges": [], "partners": [], "contra_pairs": [], "dumped": [],
                    "embed_counts": (0, 0, 0), "n_one_to_many": 0, "raw_face_cache": None,
                }

            mina_arr = np.stack([x[5] for x in list_a], axis=0)
            maxa_arr = np.stack([x[6] for x in list_a], axis=0)
            minb_arr = np.stack([x[5] for x in list_b], axis=0)
            maxb_arr = np.stack([x[6] for x in list_b], axis=0)

            ov = (
                (mina_arr[:, None, 0] <= maxb_arr[None, :, 0] + search_gate)
                & (minb_arr[None, :, 0] <= maxa_arr[:, None, 0] + search_gate)
                & (mina_arr[:, None, 1] <= maxb_arr[None, :, 1] + search_gate)
                & (minb_arr[None, :, 1] <= maxa_arr[:, None, 1] + search_gate)
                & (mina_arr[:, None, 2] <= maxb_arr[None, :, 2] + search_gate)
                & (minb_arr[None, :, 2] <= maxa_arr[:, None, 2] + search_gate)
            )
            ov_ia, ov_ib = np.nonzero(ov)
            if len(ov_ia) == 0:
                return {
                    "edges": [], "partners": [], "contra_pairs": [], "dumped": [],
                    "embed_counts": (0, 0, 0), "n_one_to_many": 0, "raw_face_cache": None,
                }

            trees_a: Dict[int, cKDTree] = {}
            trees_b: Dict[int, cKDTree] = {}
            da_files = set(da.files) if want_dump else None
            db_files = set(db.files) if want_dump else None

            for idx_a, idx_b in zip(ov_ia.tolist(), ov_ib.tolist()):
                fid_a, ua, pa, na, wa, _, _ = list_a[idx_a]
                fid_b, ub, pb, nb, wb, _, _ = list_b[idx_b]
                ta = trees_a.get(idx_a)
                if ta is None:
                    ta = cKDTree(pa, compact_nodes=False, balanced_tree=False)
                    trees_a[idx_a] = ta
                tb = trees_b.get(idx_b)
                if tb is None:
                    tb = cKDTree(pb, compact_nodes=False, balanced_tree=False)
                    trees_b[idx_b] = tb

                info, is_contra, ia_m, ib_m = _score_face_pair(
                    pa, na, wa, ta, pb, nb, wb, tb,
                    tol_vx=tol_vx,
                    min_normal_dot=min_normal_dot,
                    min_matched_voxels=min_matched_voxels,
                    min_overlap_recall=min_overlap_recall,
                    search_gate=search_gate,
                    corner_min_voxels=corner_min_voxels,
                    collect_geometry=want_dump,
                    enable_low_recall=embed_rescue_low_recall,
                    rescue_min_recall=rescue_min_recall,
                    enable_small_mv=embed_rescue_small_mv,
                    small_mv_min_voxels=small_mv_min_voxels,
                )
                if is_contra:
                    raw_contra.append((ua, ub))
                elif info is not None:
                    seam_id = (
                        f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}:{fid_a}"
                        f"__{cid_b[0]}_{cid_b[1]}_{cid_b[2]}:{fid_b}"
                    )
                    info["seam_id"] = seam_id
                    if want_dump:
                        mid_xyz = info.pop("_midpoint_xyz")
                        ca_key = f"f{fid_a}_core_pos"
                        cb_key = f"f{fid_b}_core_pos"
                        pts_a_src = da[ca_key] if ca_key in da_files else pa
                        pts_b_src = db[cb_key] if cb_key in db_files else pb
                        if face_medoid_samples and face_axis_xyz >= 0 and ia_m is not None and len(ia_m) > 0:
                            mids_m = 0.5 * (pa[ia_m] + pb[ib_m])
                            mid_xyz = _select_face_medoid(mids_m, face_axis_xyz, face_coord)
                            pts_a = _sample_points_near_face_medoid(
                                pts_a_src, pa, mid_xyz, face_axis_xyz, face_coord, side_sign=-1,
                                face_slab_half=22.0, half_win=44.0, max_pts=64,
                            )
                            pts_b = _sample_points_near_face_medoid(
                                pts_b_src, pb, mid_xyz, face_axis_xyz, face_coord, side_sign=+1,
                                face_slab_half=22.0, half_win=44.0, max_pts=64,
                            )
                        else:
                            pts_a = _sample_points_near_midpoint(pts_a_src, mid_xyz, half_win=48.0, max_pts=64)
                            pts_b = _sample_points_near_midpoint(pts_b_src, mid_xyz, half_win=48.0, max_pts=64)
                            if len(pts_a) < 8:
                                pts_a = _sample_points_near_midpoint(pa, mid_xyz, half_win=48.0, max_pts=64)
                            if len(pts_b) < 8:
                                pts_b = _sample_points_near_midpoint(pb, mid_xyz, half_win=48.0, max_pts=64)
                        dumped.append(
                            {
                                "seam_id": seam_id,
                                "u": int(ua),
                                "v": int(ub),
                                "cube_a": list(cid_a),
                                "frag_a": int(fid_a),
                                "cube_b": list(cid_b),
                                "frag_b": int(fid_b),
                                "face_a": fa_name,
                                "face_b": fb_name,
                                "geom_score": round(float(info["geom_score"]), 4),
                                "median_dist_vx": info["median_dist_vx"],
                                "p75_dist_vx": info["p75_dist_vx"],
                                "mean_abs_dot": info["mean_abs_dot"],
                                "matched_voxels": info["matched_voxels"],
                                "overlap_recall": info["overlap_recall"],
                                "midpoint_xyz": [round(float(v), 2) for v in mid_xyz.tolist()],
                                "points_a_xyz": pts_a,
                                "points_b_xyz": pts_b,
                            }
                        )
                    raw_matches.append((ua, ub, info, ia_m.astype(np.int32, copy=False), ib_m.astype(np.int32, copy=False)))

    sel = _select_face_edges_from_raw(
        cid_a, cid_b, fa_name, fb_name, raw_matches, raw_contra, len_a_by_u, len_b_by_u,
        tol_vx=tol_vx, min_normal_dot=min_normal_dot, min_matched_voxels=min_matched_voxels,
        allow_one_to_many=allow_one_to_many, max_strip_overlap=max_strip_overlap,
        cl_a_set=cl_a_set, cl_b_set=cl_b_set,
        embed_scores_face=embed_scores_face,
        max_embed_dist=max_embed_dist, boost_embed_dist=boost_embed_dist,
        embed_rescue_1toN=embed_rescue_1toN, rescue_embed_dist=rescue_embed_dist,
        rescue_max_strip_overlap=rescue_max_strip_overlap,
        embed_rescue_corners=embed_rescue_corners, corner_embed_dist=corner_embed_dist,
        embed_rescue_low_recall=embed_rescue_low_recall, embed_rescue_small_mv=embed_rescue_small_mv,
        embed_rescue_MtoN=embed_rescue_MtoN, v33_rescue_embed_dist=v33_rescue_embed_dist,
    )
    sel["dumped"] = dumped
    sel["dumped_bin"] = dumped_bin
    if compact_face_cache is not None:
        sel["raw_face_cache"] = compact_face_cache
    elif want_raw_cache and (raw_matches or raw_contra):
        compact_matches = []
        for ua, ub, info, ia_m, ib_m in raw_matches:
            dt_a = np.uint16 if len_a_by_u.get(ua, 0) < 65535 else np.int32
            dt_b = np.uint16 if len_b_by_u.get(ub, 0) < 65535 else np.int32
            compact_matches.append((ua, ub, info, ia_m.astype(dt_a, copy=False), ib_m.astype(dt_b, copy=False)))
        sel["raw_face_cache"] = (cid_a, cid_b, fa_name, fb_name, len_a_by_u, len_b_by_u, compact_matches, raw_contra)
    else:
        sel["raw_face_cache"] = None
    return sel


def _replay_face_cache_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Unpack a compact v2 (or legacy v1) face-cache record and apply Pass-2 edge selection."""
    rec, cl_a_pairs, cl_b_pairs, es_face, cfg = task
    if rec[0] == "v2":
        (
            _ver, cid_a, cid_b, fa_name, fb_name,
            ma_u, ma_fid, ma_len, mb_u, mb_fid, mb_len,
            m_ia, m_ib, m_score, m_med, m_p75, m_dot, m_nd, m_mv, m_rec, m_sign, m_flags,
            ia_off_c, ia_flat_c, ib_off_c, ib_flat_c, c_ua, c_ub,
        ) = rec
        len_a_by_u = {int(u): int(l) for u, l in zip(ma_u.tolist(), ma_len.tolist())}
        len_b_by_u = {int(u): int(l) for u, l in zip(mb_u.tolist(), mb_len.tolist())}
        ca_prefix = f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}:"
        cb_prefix = f"__{cid_b[0]}_{cid_b[1]}_{cid_b[2]}:"
        ma_u_l = ma_u.tolist()
        ma_f_l = ma_fid.tolist()
        mb_u_l = mb_u.tolist()
        mb_f_l = mb_fid.tolist()
        m_ia_l = m_ia.tolist()
        m_ib_l = m_ib.tolist()
        m_sc_l = m_score.tolist()
        m_med_l = m_med.tolist()
        m_p75_l = m_p75.tolist()
        m_dot_l = m_dot.tolist()
        m_nd_l = m_nd.tolist()
        m_mv_l = m_mv.tolist()
        m_rec_l = m_rec.tolist()
        m_sgn_l = m_sign.tolist()
        m_flg_l = m_flags.tolist()
        ia_off_l = ia_off_c.tolist()
        ib_off_l = ib_off_c.tolist()
        raw_matches: List[Tuple[int, int, Dict[str, Any], np.ndarray, np.ndarray]] = []
        for k in range(len(m_ia_l)):
            ia_i = m_ia_l[k]
            ib_i = m_ib_l[k]
            ua = ma_u_l[ia_i]
            ub = mb_u_l[ib_i]
            fl = m_flg_l[k]
            is_corner = bool(fl & 1)
            is_v33 = bool(fl & 2)
            rk_code = (fl >> 2) & 3
            seam_id = f"{ca_prefix}{ma_f_l[ia_i]}{cb_prefix}{mb_f_l[ib_i]}"
            sc_val = float(m_sc_l[k])
            info: Dict[str, Any] = {
                "seam_id": seam_id,
                "score": sc_val,
                "geom_score": sc_val,
                "median_dist_vx": round(float(m_med_l[k]), 4),
                "p75_dist_vx": round(float(m_p75_l[k]), 4),
                "mean_abs_dot": round(float(m_dot_l[k]), 4),
                "matched_voxels": int(m_mv_l[k]),
                "overlap_recall": round(float(m_rec_l[k]), 4),
                "sign_ab": int(m_sgn_l[k]),
                "is_corner": is_corner,
            }
            if is_v33:
                info["median_normal_disp_vx"] = round(float(m_nd_l[k]), 4)
                info["is_v33_rescue"] = True
                info["v33_rescue_kind"] = _RESCUE_KIND_FROM_CODE.get(rk_code, "")
            ia_m = ia_flat_c[ia_off_l[k] : ia_off_l[k + 1]]
            ib_m = ib_flat_c[ib_off_l[k] : ib_off_l[k + 1]]
            raw_matches.append((ua, ub, info, ia_m, ib_m))
        raw_contra = list(zip(c_ua.tolist(), c_ub.tolist()))
    else:
        cid_a, cid_b, fa_name, fb_name, len_a_by_u, len_b_by_u, raw_matches, raw_contra = rec

    if _FORK_CL_CSR is not None and cl_a_pairs is None:
        cl_a_set_r: Any = _CSRCannotLinkLookup(_FORK_CL_CSR[0], _FORK_CL_CSR[1])
        cl_b_set_r: Any = cl_a_set_r
    else:
        cl_a_set_r = set(cl_a_pairs) if cl_a_pairs else set()
        cl_b_set_r = set(cl_b_pairs) if cl_b_pairs else set()

    return _select_face_edges_from_raw(
        cid_a, cid_b, fa_name, fb_name, raw_matches, raw_contra, len_a_by_u, len_b_by_u,
        cl_a_set=cl_a_set_r, cl_b_set=cl_b_set_r,
        embed_scores_face=es_face,
        **cfg,
    )


def _compute_4cycle_support(
    candidate_edges: List[Dict[str, Any]],
    frag_cube_id: List[Tuple[int, int, int]],
    max_witness_embed_dist: float = 1.2,
    max_witness_med_dist: float = 2.0,
    min_witness_dot: float = 0.94,
) -> List[int]:
    """Count sign-consistent cube-corner 4-cycles supporting each candidate edge."""
    n_e = len(candidate_edges)
    if n_e == 0:
        return []

    adj: Dict[int, List[Tuple[int, int, Tuple[int, int, int]]]] = {}
    edge_lookup: Dict[Tuple[int, int], int] = {}

    for e in candidate_edges:
        u, v = int(e["u"]), int(e["v"])
        cu, cv = frag_cube_id[u], frag_cube_id[v]
        delta = (cv[0] - cu[0], cv[1] - cu[1], cv[2] - cu[2])
        ed = e.get("embed_dist")
        if ed is not None:
            is_good = float(ed) <= max_witness_embed_dist and float(e["median_dist_vx"]) <= 3.0
        else:
            is_good = (
                float(e["median_dist_vx"]) <= max_witness_med_dist
                and float(e["mean_abs_dot"]) >= min_witness_dot
            )
        if is_good:
            s = int(e["sign_ab"])
            adj.setdefault(u, []).append((v, s, delta))
            adj.setdefault(v, []).append((u, s, (-delta[0], -delta[1], -delta[2])))
            edge_lookup[(u, v)] = s
            edge_lookup[(v, u)] = s

    support = [0] * n_e
    for idx, e in enumerate(candidate_edges):
        u, v = int(e["u"]), int(e["v"])
        cu, cv = frag_cube_id[u], frag_cube_id[v]
        d1 = (cv[0] - cu[0], cv[1] - cu[1], cv[2] - cu[2])
        s_uv = int(e["sign_ab"])
        nbrs_u = adj.get(u)
        nbrs_v = adj.get(v)
        if not nbrs_u or not nbrs_v:
            continue
        v_by_d2: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
        for w2, s_vw2, d2 in nbrs_v:
            if w2 == u:
                continue
            if abs(d2[0]) == abs(d1[0]) and abs(d2[1]) == abs(d1[1]) and abs(d2[2]) == abs(d1[2]):
                continue
            v_by_d2.setdefault(d2, []).append((w2, s_vw2))
        if not v_by_d2:
            continue
        cnt = 0
        for w1, s_uw1, d2 in nbrs_u:
            if w1 == v:
                continue
            cands_w2 = v_by_d2.get(d2)
            if not cands_w2:
                continue
            for w2, s_vw2 in cands_w2:
                s_w1w2 = edge_lookup.get((w1, w2))
                if s_w1w2 is not None and (s_uv * s_uw1 * s_w1w2 * s_vw2 == 1):
                    cnt += 1
        support[idx] = cnt
    return support


def _assign_tiered_sort_key(
    edge: Dict[str, Any],
    boost_embed_dist: float = 0.8,
) -> Tuple[int, int, float, int, int]:
    """Deterministic tiered confidence sort key for Stage 2 v3.2/v3.3 Union-Find."""
    ed = edge.get("embed_dist")
    cyc = int(edge.get("cycle_support", 0))
    med = float(edge.get("median_dist_vx", 9.9))
    dot = float(edge.get("mean_abs_dot", 0.0))
    sc = float(edge.get("score", 0.0))

    if edge.get("is_v33_rescued") or edge.get("is_MtoN_bridge"):
        edf = float(ed) if ed is not None else 9.9
        if cyc >= 1 and edf <= 0.65 and med <= 2.0 and dot >= 0.94:
            tier = 1
        else:
            tier = 2
        return (tier, -min(cyc, 4), -sc, int(edge["u"]), int(edge["v"]))

    if ed is not None:
        edf = float(ed)
        if edf < boost_embed_dist and cyc >= 1 and med <= 2.0 and dot >= 0.94:
            tier = 0
        elif edf < boost_embed_dist and med <= 2.5 and dot >= 0.93:
            tier = 1
        elif (edf <= 1.2) or (cyc >= 1 and edf <= 1.5):
            tier = 2
        else:
            tier = 3
    else:
        if cyc >= 1 and med <= 1.5 and dot >= 0.96:
            tier = 0
        elif cyc >= 1 and med <= 2.5 and dot >= 0.93:
            tier = 1
        elif med <= 1.5 and dot >= 0.95:
            tier = 2
        else:
            tier = 3

    return (tier, -min(cyc, 4), -sc, int(edge["u"]), int(edge["v"]))


def _load_embed_seam_scores_by_face(
    path: str | Path,
) -> Tuple[int, Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]]:
    """Load `seam_embed_scores.bin` (SEAMS001) or legacy `.json`, grouped by `(cube_a_str, cube_b_str)`."""
    p = Path(path)
    try:
        from seam_io import is_binary_scores_file, read_scores_binary
        if is_binary_scores_file(p):
            fs = read_scores_binary(p)
            grouped: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
            ca = fs.cube_a
            cb = fs.cube_b
            fa = fs.frag_a
            fb = fs.frag_b
            ed = fs.embed_dist
            ep = fs.embed_prob
            st = fs.status_code
            for i in range(fs.n):
                if st[i] != 0:
                    continue
                ca_s = f"{int(ca[i, 0])}_{int(ca[i, 1])}_{int(ca[i, 2])}"
                cb_s = f"{int(cb[i, 0])}_{int(cb[i, 1])}_{int(cb[i, 2])}"
                sid = f"{ca_s}:{int(fa[i])}__{cb_s}:{int(fb[i])}"
                grouped.setdefault((ca_s, cb_s), {})[sid] = {
                    "status": "ok",
                    "embed_dist": float(ed[i]),
                    "embed_prob": float(ep[i]),
                }
            return fs.n, grouped
    except ImportError:
        pass

    embed_scores = _load_embed_seam_scores(p)
    return len(embed_scores), _group_embed_scores_by_face(embed_scores)


def _load_embed_seam_scores(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load `seam_embed_scores.json` produced by `stage1b_embed/score_seams_embed.py`."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload.get("scores", payload)
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                out[str(k)] = v
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "seam_id" in item:
                out[str(item["seam_id"])] = item
    return out


def _group_embed_scores_by_face(
    embed_scores: Dict[str, Dict[str, Any]]
) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    """Group `seam_id` entries by `(cube_a_str, cube_b_str)` so each face worker
    only pickles its own tiny score subset."""
    grouped: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for sid, val in embed_scores.items():
        if "__" not in sid:
            continue
        left, right = sid.split("__", 1)
        ca_s = left.split(":", 1)[0]
        cb_s = right.split(":", 1)[0]
        grouped.setdefault((ca_s, cb_s), {})[sid] = val
    return grouped


def _build_sorted_csr_from_pairs(n_nodes: int, pairs_u: np.ndarray, pairs_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build symmetric sorted-neighbor CSR `(indptr, nbrs)` in O(E log E) vectorized NumPy."""
    if pairs_u.size == 0:
        return np.zeros(n_nodes + 1, dtype=np.int32), np.empty(0, dtype=np.int32)
    src = np.concatenate([pairs_u, pairs_v]).astype(np.int32, copy=False)
    dst = np.concatenate([pairs_v, pairs_u]).astype(np.int32, copy=False)
    keys = (src.astype(np.uint64) << 32) | dst.astype(np.uint64)
    if _cpp_accel.is_available():
        order = _cpp_accel.radix_argsort_u64_cpp(keys)
    else:
        order = np.argsort(keys)
    ks = keys[order]
    uniq = np.empty(ks.size, dtype=bool)
    uniq[0] = True
    uniq[1:] = ks[1:] != ks[:-1]
    ks = ks[uniq]
    src_u = (ks >> 32).astype(np.int32)
    dst_u = (ks & 0xFFFFFFFF).astype(np.int32)
    counts = np.bincount(src_u, minlength=n_nodes).astype(np.int32)
    indptr = np.empty(n_nodes + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return indptr, np.ascontiguousarray(dst_u, dtype=np.int32)


def stitch_extracted_cubes(
    extract_dir: str | Path,
    out_dir: str | Path,
    tol_vx: float = 4.0,
    min_normal_dot: float = 0.90,
    min_matched_voxels: int = 120,
    min_overlap_recall: float = 0.25,
    search_gate: float = 12.0,
    corner_min_voxels: int = 50,
    allow_one_to_many: bool = True,
    max_strip_overlap: float = 0.05,
    min_cannot_link_hits: int = 12,
    dump_candidates_path: Optional[str | Path] = None,
    dump_min_feuille_area_mm2: float = 0.0,
    embed_seams_path: Optional[str | Path] = None,
    max_embed_dist: float = 1.8,
    boost_embed_dist: float = 0.8,
    embed_rescue_1toN: bool = False,
    rescue_embed_dist: float = 0.70,
    rescue_max_strip_overlap: float = 0.02,
    embed_rescue_corners: bool = False,
    corner_embed_dist: float = 0.85,
    embed_rescue_low_recall: bool = False,
    rescue_min_recall: float = 0.08,
    embed_rescue_small_mv: bool = False,
    small_mv_min_voxels: int = 35,
    embed_rescue_MtoN: bool = False,
    v33_rescue_embed_dist: float = 0.65,
    face_medoid_samples: bool = False,
    tiered_uf: bool = False,
    save_face_cache_path: Optional[str | Path] = None,
    load_face_cache_path: Optional[str | Path] = None,
    skip_manifest: bool = False,
    legacy_json: bool = False,
    workers: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Assemble per-cube fragments into conflict-free global `feuilles`."""
    t0 = time.perf_counter()
    ext_p = Path(extract_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    with open(ext_p / "extract_manifest.json", "r", encoding="utf-8") as f:
        ext_manifest = json.load(f)

    if embed_seams_path:
        n_emb_loaded, embed_by_face = _load_embed_seam_scores_by_face(embed_seams_path)
        if verbose:
            print(
                f"[stitch] loaded {n_emb_loaded} Stage 1B seam embedding scores from {embed_seams_path}",
                flush=True,
            )
    else:
        embed_by_face = None

    # 1. Index all non-empty cubes in parallel processes (eliminates GIL on 25M cannot-link JSON!)
    cube_files: Dict[Tuple[int, int, int], Path] = {}
    cube_metas: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    frag_info: List[Dict[str, Any]] = []
    cube_fid_to_uid: Dict[Tuple[Tuple[int, int, int], int], int] = {}

    nonempty_recs = [rec for rec in ext_manifest["cubes"] if rec["n_fragments"] > 0]
    ext_dir_s = str(ext_p)

    if workers > 1 and len(nonempty_recs) >= 16:
        n_mw = min(32, workers, len(nonempty_recs))
        with ProcessPoolExecutor(max_workers=n_mw, initializer=_init_single_thread_blas) as meta_ex:
            loaded_cubes = list(
                meta_ex.map(
                    _read_cube_meta_worker,
                    ((ext_dir_s, r) for r in nonempty_recs),
                    chunksize=max(1, min(16, len(nonempty_recs) // (n_mw * 4) + 1)),
                )
            )
    else:
        loaded_cubes = [_read_cube_meta_worker((ext_dir_s, r)) for r in nonempty_recs]

    cube_fid_luts: Dict[Tuple[int, int, int], Tuple[np.ndarray, int]] = {}
    raw_cl_by_cube: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for cid, cpath_s, cmeta, rec, cl_fa, cl_fb, cl_hits in loaded_cubes:
        cube_files[cid] = Path(cpath_s)
        cube_metas[cid] = cmeta
        fms = cmeta["fragments"]
        max_fid = 0
        for fm in fms:
            fid = int(fm["frag_id"])
            if fid > max_fid:
                max_fid = fid
            uid = len(frag_info)
            cube_fid_to_uid[(cid, fid)] = uid
            frag_info.append(
                {
                    "uid": uid,
                    "cube_id": list(cid),
                    "cube_file": rec["file"],
                    "frag_id": fid,
                    "n_core_voxels": int(fm["n_core_voxels"]),
                    "area_vx2": float(fm["area_vx2"]),
                    "area_mm2": float(fm["area_mm2"]),
                    "bbox_xyz_min": fm["bbox_xyz_min"],
                    "bbox_xyz_max": fm["bbox_xyz_max"],
                    "face_voxel_counts": fm["face_voxel_counts"],
                }
            )
        if len(cl_fa) > 0:
            lut = np.full(max_fid + 1, -1, dtype=np.int32)
            for fm in fms:
                fid = int(fm["frag_id"])
                lut[fid] = cube_fid_to_uid[(cid, fid)]
            cube_fid_luts[cid] = (lut, max_fid)
            raw_cl_by_cube[cid] = (cl_fa, cl_fb, cl_hits)

    n_uids = len(frag_info)
    prune_cl = bool(min_cannot_link_hits > 0 and n_uids > 200)

    # Vectorized C-speed cannot-link mapping -> sorted CSR (0 Python tuple loops!)
    cl_u_chunks: List[np.ndarray] = []
    cl_v_chunks: List[np.ndarray] = []
    cube_cl_uv: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for cid, (cl_fa, cl_fb, cl_hits) in raw_cl_by_cube.items():
        if prune_cl:
            keep = cl_hits >= min_cannot_link_hits
            if not np.any(keep):
                continue
            cl_fa = cl_fa[keep]
            cl_fb = cl_fb[keep]
        lut, _ = cube_fid_luts[cid]
        ua = lut[cl_fa]
        ub = lut[cl_fb]
        cl_u_chunks.append(ua)
        cl_v_chunks.append(ub)
        cube_cl_uv[cid] = (ua, ub)

    cl_u_all = np.concatenate(cl_u_chunks) if cl_u_chunks else np.empty(0, dtype=np.int32)
    cl_v_all = np.concatenate(cl_v_chunks) if cl_v_chunks else np.empty(0, dtype=np.int32)
    cl_indptr, cl_nbrs = _build_sorted_csr_from_pairs(n_uids, cl_u_all, cl_v_all)
    if verbose:
        n_cl = int(cl_nbrs.size) // 2
        print(
            f"[stitch] loaded {len(cube_files)} non-empty cubes, {n_uids} fragments, "
            f"{n_cl} within-cube normal-stacking cannot-link pairs (workers={workers})",
            flush=True,
        )

    # 2. Build deterministic list of independent shared-face jobs (or replay Pass 1 face-match cache!)
    want_dump = dump_candidates_path is not None
    want_dump_bin = bool(
        want_dump
        and Path(dump_candidates_path).suffix.lower() == ".bin"
        and (not legacy_json)
        and _cpp_accel.is_available()
    )
    want_raw_cache = save_face_cache_path is not None
    ext_origin_zyx = [int(v) for v in ext_manifest["origin_zyx"]]
    ext_phase_zyx = [int(v) for v in ext_manifest.get("phase_zyx", [0, 0, 0])]
    ext_cube_size = int(ext_manifest["cube_size"])

    candidate_edges: List[Dict[str, Any]] = []
    dumped_candidates: List[Dict[str, Any]] = []
    dumped_bin_chunks: List[Tuple[Any, ...]] = []
    face_best_partner: Dict[Tuple[int, str], int] = {}
    contra_u_list: List[int] = []
    contra_v_list: List[int] = []
    n_contradictions = 0
    n_embed_scored = 0
    n_embed_rejected = 0
    n_embed_boosted = 0
    n_one_to_many_edges = 0
    n_rescued_1toN_edges = 0
    n_rescued_corner_edges = 0
    n_rescued_low_recall_edges = 0
    n_rescued_small_mv_edges = 0
    n_rescued_polluted_p75_edges = 0
    n_rescued_MtoN_edges = 0
    saved_face_records: List[Any] = []

    use_loaded_cache = bool(
        load_face_cache_path is not None
        and Path(load_face_cache_path).is_file()
        and (not want_dump)
    )
    need_face_cl = bool(
        allow_one_to_many
        or (embed_by_face is not None and (embed_rescue_1toN or embed_rescue_low_recall or embed_rescue_small_mv or embed_rescue_MtoN))
    )
    import multiprocessing as _mp
    use_fork_cl = bool(need_face_cl and (workers <= 1 or _mp.get_start_method() == "fork"))
    global _FORK_CL_CSR
    _FORK_CL_CSR = (cl_indptr, cl_nbrs) if use_fork_cl else None

    def _cube_cl_pairs_fallback(cid: Tuple[int, int, int]) -> List[Tuple[int, int]]:
        uv = cube_cl_uv.get(cid)
        if uv is None:
            return []
        ua_a, ub_a = uv
        lo = np.minimum(ua_a, ub_a).tolist()
        hi = np.maximum(ua_a, ub_a).tolist()
        return list(zip(lo, hi))

    t_faces = time.perf_counter()

    if use_loaded_cache:
        with open(load_face_cache_path, "rb") as fcf:
            cache_obj = pickle.load(fcf)
        n_faces_evaluated = int(cache_obj["n_faces_evaluated"])
        raw_face_list = cache_obj["faces"]
        if verbose:
            print(
                f"[stitch] replaying {len(raw_face_list)}/{n_faces_evaluated} cached shared faces from {load_face_cache_path} "
                f"(loaded in {time.perf_counter() - t_faces:.2f}s)",
                flush=True,
            )
        replay_cfg = {
            "tol_vx": tol_vx,
            "min_normal_dot": min_normal_dot,
            "min_matched_voxels": min_matched_voxels,
            "allow_one_to_many": allow_one_to_many,
            "max_strip_overlap": max_strip_overlap,
            "max_embed_dist": max_embed_dist,
            "boost_embed_dist": boost_embed_dist,
            "embed_rescue_1toN": embed_rescue_1toN,
            "rescue_embed_dist": rescue_embed_dist,
            "rescue_max_strip_overlap": rescue_max_strip_overlap,
            "embed_rescue_corners": embed_rescue_corners,
            "corner_embed_dist": corner_embed_dist,
            "embed_rescue_low_recall": embed_rescue_low_recall,
            "embed_rescue_small_mv": embed_rescue_small_mv,
            "embed_rescue_MtoN": embed_rescue_MtoN,
            "v33_rescue_embed_dist": v33_rescue_embed_dist,
        }
        replay_tasks = []
        for rec in raw_face_list:
            cid_a = rec[1] if rec[0] == "v2" else rec[0]
            cid_b = rec[2] if rec[0] == "v2" else rec[1]
            ca_str = f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}"
            cb_str = f"{cid_b[0]}_{cid_b[1]}_{cid_b[2]}"
            es_face = embed_by_face.get((ca_str, cb_str), {}) if embed_by_face is not None else None
            cl_a_arg = None if use_fork_cl else (_cube_cl_pairs_fallback(cid_a) if need_face_cl else [])
            cl_b_arg = None if use_fork_cl else (_cube_cl_pairs_fallback(cid_b) if need_face_cl else [])
            replay_tasks.append((rec, cl_a_arg, cl_b_arg, es_face, replay_cfg))

        if workers > 1 and len(replay_tasks) >= 32:
            n_rw = min(workers, 32, len(replay_tasks))
            with ProcessPoolExecutor(max_workers=n_rw, initializer=_init_single_thread_blas) as rex:
                replay_iter = rex.map(_replay_face_cache_worker, replay_tasks, chunksize=max(1, min(32, len(replay_tasks) // (n_rw * 4) + 1)))
                replay_results = list(replay_iter)
        else:
            replay_results = [_replay_face_cache_worker(t) for t in replay_tasks]

        for res in replay_results:
            candidate_edges.extend(res["edges"])
            for u_p, fname_p, v_p in res["partners"]:
                face_best_partner[(u_p, fname_p)] = v_p
            for ua, ub in res["contra_pairs"]:
                contra_u_list.append(ua)
                contra_v_list.append(ub)
            n_contradictions += len(res["contra_pairs"])
            es_c, er_c, eb_c = res["embed_counts"]
            n_embed_scored += es_c
            n_embed_rejected += er_c
            n_embed_boosted += eb_c
            n_one_to_many_edges += int(res.get("n_one_to_many", 0))
            n_rescued_1toN_edges += int(res.get("n_rescued_1toN", 0))
            n_rescued_corner_edges += int(res.get("n_rescued_corners", 0))
            n_rescued_low_recall_edges += int(res.get("n_rescued_low_recall", 0))
            n_rescued_small_mv_edges += int(res.get("n_rescued_small_mv", 0))
            n_rescued_polluted_p75_edges += int(res.get("n_rescued_polluted_p75", 0))
            n_rescued_MtoN_edges += int(res.get("n_rescued_MtoN", 0))
        if verbose:
            print(
                f"[stitch] replayed {n_faces_evaluated} faces in {time.perf_counter() - t_faces:.2f}s "
                f"| edges={len(candidate_edges)} (1-to-many={n_one_to_many_edges})",
                flush=True,
            )
    else:
        face_jobs: List[Dict[str, Any]] = []
        sorted_cids = sorted(cube_files.keys())
        for cid_a in sorted_cids:
            meta_a = cube_metas[cid_a]
            ca_str = f"{cid_a[0]}_{cid_a[1]}_{cid_a[2]}"
            for (dz, dy, dx), fa_name, fb_name in POS_FACES:
                cid_b = (cid_a[0] + dz, cid_a[1] + dy, cid_a[2] + dx)
                if cid_b not in cube_files:
                    continue
                meta_b = cube_metas[cid_b]
                frags_a = [
                    (int(fm["frag_id"]), cube_fid_to_uid[(cid_a, int(fm["frag_id"]))])
                    for fm in meta_a["fragments"]
                    if fm["face_voxel_counts"].get(fa_name, 0) > 0
                ]
                frags_b = [
                    (int(fm["frag_id"]), cube_fid_to_uid[(cid_b, int(fm["frag_id"]))])
                    for fm in meta_b["fragments"]
                    if fm["face_voxel_counts"].get(fb_name, 0) > 0
                ]
                if not frags_a or not frags_b:
                    continue
                cb_str = f"{cid_b[0]}_{cid_b[1]}_{cid_b[2]}"
                es_face = embed_by_face.get((ca_str, cb_str), {}) if embed_by_face is not None else None
                axis_zyx = 0 if dz != 0 else (1 if dy != 0 else 2)
                axis_xyz = 2 - axis_zyx
                c_hi = max(cid_a[axis_zyx], cid_b[axis_zyx])
                ph_ax = ext_phase_zyx[axis_zyx] % ext_cube_size
                if ph_ax > 0:
                    f_coord = float(ext_origin_zyx[axis_zyx] + ph_ax + (c_hi - 1) * ext_cube_size)
                else:
                    f_coord = float(ext_origin_zyx[axis_zyx] + c_hi * ext_cube_size)
                face_jobs.append(
                    {
                        "cid_a": cid_a,
                        "cid_b": cid_b,
                        "fa_name": fa_name,
                        "fb_name": fb_name,
                        "file_a": str(cube_files[cid_a]),
                        "file_b": str(cube_files[cid_b]),
                        "frags_a": frags_a,
                        "frags_b": frags_b,
                        "tol_vx": tol_vx,
                        "min_normal_dot": min_normal_dot,
                        "min_matched_voxels": min_matched_voxels,
                        "min_overlap_recall": min_overlap_recall,
                        "search_gate": search_gate,
                        "corner_min_voxels": corner_min_voxels,
                        "allow_one_to_many": allow_one_to_many,
                        "max_strip_overlap": max_strip_overlap,
                        "cl_a_pairs": None if use_fork_cl else (_cube_cl_pairs_fallback(cid_a) if need_face_cl else []),
                        "cl_b_pairs": None if use_fork_cl else (_cube_cl_pairs_fallback(cid_b) if need_face_cl else []),
                        "want_dump": want_dump,
                        "want_dump_bin": want_dump_bin,
                        "want_raw_cache": want_raw_cache,
                        "embed_scores_face": es_face,
                        "max_embed_dist": max_embed_dist,
                        "boost_embed_dist": boost_embed_dist,
                        "embed_rescue_1toN": embed_rescue_1toN,
                        "rescue_embed_dist": rescue_embed_dist,
                        "rescue_max_strip_overlap": rescue_max_strip_overlap,
                        "embed_rescue_corners": embed_rescue_corners,
                        "corner_embed_dist": corner_embed_dist,
                        "embed_rescue_low_recall": embed_rescue_low_recall,
                        "rescue_min_recall": rescue_min_recall,
                        "embed_rescue_small_mv": embed_rescue_small_mv,
                        "small_mv_min_voxels": small_mv_min_voxels,
                        "embed_rescue_MtoN": embed_rescue_MtoN,
                        "v33_rescue_embed_dist": v33_rescue_embed_dist,
                        "face_medoid_samples": face_medoid_samples,
                        "face_axis_xyz": axis_xyz,
                        "face_coord": f_coord,
                    }
                )

        n_faces_evaluated = len(face_jobs)

        def _ingest_face_res(idx_f: int, res: Dict[str, Any]) -> None:
            nonlocal n_contradictions, n_embed_scored, n_embed_rejected, n_embed_boosted
            nonlocal n_one_to_many_edges, n_rescued_1toN_edges, n_rescued_corner_edges
            nonlocal n_rescued_low_recall_edges, n_rescued_small_mv_edges
            nonlocal n_rescued_polluted_p75_edges, n_rescued_MtoN_edges
            candidate_edges.extend(res["edges"])
            if want_dump_bin:
                db_chunk = res.get("dumped_bin")
                if db_chunk is not None:
                    dumped_bin_chunks.append(db_chunk)
            else:
                dumped_candidates.extend(res["dumped"])
            if want_raw_cache and res.get("raw_face_cache") is not None:
                saved_face_records.append(res["raw_face_cache"])
            for u_p, fname_p, v_p in res["partners"]:
                face_best_partner[(u_p, fname_p)] = v_p
            for ua, ub in res["contra_pairs"]:
                contra_u_list.append(ua)
                contra_v_list.append(ub)
            n_contradictions += len(res["contra_pairs"])
            es_c, er_c, eb_c = res["embed_counts"]
            n_embed_scored += es_c
            n_embed_rejected += er_c
            n_embed_boosted += eb_c
            n_one_to_many_edges += int(res.get("n_one_to_many", 0))
            n_rescued_1toN_edges += int(res.get("n_rescued_1toN", 0))
            n_rescued_corner_edges += int(res.get("n_rescued_corners", 0))
            n_rescued_low_recall_edges += int(res.get("n_rescued_low_recall", 0))
            n_rescued_small_mv_edges += int(res.get("n_rescued_small_mv", 0))
            n_rescued_polluted_p75_edges += int(res.get("n_rescued_polluted_p75", 0))
            n_rescued_MtoN_edges += int(res.get("n_rescued_MtoN", 0))
            if verbose and n_faces_evaluated >= 50 and (idx_f % 200 == 0 or idx_f == n_faces_evaluated):
                print(
                    f"[stitch] faces [{idx_f}/{n_faces_evaluated}] "
                    f"({100.0 * idx_f / n_faces_evaluated:.1f}%) in {time.perf_counter() - t_faces:.1f}s "
                    f"| edges={len(candidate_edges)} (1-to-many={n_one_to_many_edges})",
                    flush=True,
                )

        if workers > 1 and n_faces_evaluated > 1:
            # Ensure C++ accelerator is compiled ONCE before spawning workers
            _cpp_accel.is_available()
            with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_single_thread_blas
            ) as ex:
                results_iter = ex.map(
                    _eval_shared_face_worker,
                    face_jobs,
                    chunksize=max(1, min(8, n_faces_evaluated // (workers * 4) + 1)),
                )
                for idx_f, res in enumerate(results_iter, start=1):
                    _ingest_face_res(idx_f, res)
        else:
            for idx_f, job in enumerate(face_jobs, start=1):
                _ingest_face_res(idx_f, _eval_shared_face_worker(job))

        if want_raw_cache:
            fc_p = Path(save_face_cache_path)
            fc_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_fc = fc_p.with_name(fc_p.name + ".tmp")
            with open(tmp_fc, "wb") as fcf:
                pickle.dump(
                    {"n_faces_evaluated": n_faces_evaluated, "faces": saved_face_records},
                    fcf,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp_fc, fc_p)
            if verbose:
                print(
                    f"[stitch] saved Pass-1 face-match cache ({len(saved_face_records)} faces, "
                    f"{fc_p.stat().st_size / 1e6:.1f} MB) -> {fc_p}",
                    flush=True,
                )

    frag_cube_id: List[Tuple[int, int, int]] = [tuple(fi["cube_id"]) for fi in frag_info]
    n_4cycle_supported = 0
    if tiered_uf:
        cyc_sup = _compute_4cycle_support(candidate_edges, frag_cube_id)
        for e, cs in zip(candidate_edges, cyc_sup):
            e["cycle_support"] = int(cs)
            if cs > 0:
                n_4cycle_supported += 1
        candidate_edges.sort(key=lambda e: _assign_tiered_sort_key(e, boost_embed_dist=boost_embed_dist))
    else:
        candidate_edges.sort(key=lambda e: -e["score"])

    # 3. Control-Loop Global Assembly (Descending-Score Union-Find with Hard Constraints)
    n_ce = len(candidate_edges)
    accepted_edges: List[Dict[str, Any]] = []
    loop_edges: List[Dict[str, Any]] = []
    rejected_same_cube_stack = 0
    rejected_face_contradiction = 0
    rejected_partner_conflict = 0

    if _cpp_accel.is_available():
        # Build flat CSR for face_contradictions and partner_adj
        if contra_u_list:
            fc_indptr, fc_nbrs = _build_sorted_csr_from_pairs(
                n_uids,
                np.asarray(contra_u_list, dtype=np.int32),
                np.asarray(contra_v_list, dtype=np.int32),
            )
        else:
            fc_indptr = np.zeros(n_uids + 1, dtype=np.int32)
            fc_nbrs = np.empty(0, dtype=np.int32)

        pt_counts = np.zeros(n_uids, dtype=np.int32)
        if face_best_partner:
            pt_by_u: Dict[int, List[int]] = {}
            for (a_u, _fname), w in face_best_partner.items():
                pt_by_u.setdefault(a_u, []).append(w)
            pt_indptr = np.zeros(n_uids + 1, dtype=np.int32)
            for a_u, wl in pt_by_u.items():
                pt_counts[a_u] = len(wl)
            np.cumsum(pt_counts, out=pt_indptr[1:])
            pt_nbrs = np.empty(int(pt_indptr[n_uids]), dtype=np.int32)
            for a_u, wl in pt_by_u.items():
                s0 = int(pt_indptr[a_u])
                pt_nbrs[s0 : s0 + len(wl)] = wl
        else:
            pt_indptr = np.zeros(n_uids + 1, dtype=np.int32)
            pt_nbrs = np.empty(0, dtype=np.int32)

        frag_cube_flat = np.asarray(frag_cube_id, dtype=np.int32).reshape(-1, 3) if n_uids > 0 else np.empty((0, 3), dtype=np.int32)
        edge_u_arr = np.empty(n_ce, dtype=np.int32)
        edge_v_arr = np.empty(n_ce, dtype=np.int32)
        edge_skip_c = np.zeros(n_ce, dtype=np.uint8)
        for idx_e, edge in enumerate(candidate_edges):
            edge_u_arr[idx_e] = int(edge["u"])
            edge_v_arr[idx_e] = int(edge["v"])
            _ed_val = float(edge.get("embed_dist", 99.0))
            if edge.get("is_v33_rescued") or edge.get("is_MtoN_bridge"):
                _skip_c = bool(tiered_uf and int(edge.get("cycle_support", 0)) >= 1 and _ed_val <= 0.55)
            else:
                _skip_c = (_ed_val < boost_embed_dist) or (
                    tiered_uf and int(edge.get("cycle_support", 0)) >= 1 and _ed_val <= 1.1
                )
            if _skip_c:
                edge_skip_c[idx_e] = 1

        edge_status, parent_arr = _cpp_accel.stitch_global_uf_cpp(
            n_uids, frag_cube_flat,
            edge_u_arr, edge_v_arr, edge_skip_c,
            cl_indptr, cl_nbrs,
            fc_indptr, fc_nbrs,
            pt_indptr, pt_nbrs,
        )
        for idx_e, st in enumerate(edge_status.tolist()):
            if st == 3:
                accepted_edges.append(candidate_edges[idx_e])
            elif st == 4:
                loop_edges.append(candidate_edges[idx_e])
            elif st == 0:
                rejected_same_cube_stack += 1
            elif st == 1:
                rejected_face_contradiction += 1
            elif st == 2:
                rejected_partner_conflict += 1

        parent = parent_arr.tolist()
        def find(x: int) -> int:
            return parent[x]

        # Build multi-fragment components & singleton roots fast using NumPy bincount
        comp_counts = np.bincount(parent_arr, minlength=n_uids)
        multi_roots = set(np.flatnonzero(comp_counts > 1).tolist())
        comp_members: Dict[int, List[int]] = {}
        if multi_roots:
            multi_nodes = np.flatnonzero(comp_counts[parent_arr] > 1)
            for u_i in multi_nodes.tolist():
                comp_members.setdefault(parent[u_i], []).append(u_i)
        singleton_roots = np.flatnonzero(comp_counts == 1).tolist()
    else:
        cannot_link_adj: Dict[int, Set[int]] = {
            u: set(cl_nbrs[cl_indptr[u] : cl_indptr[u + 1]].tolist()) for u in range(n_uids)
        }
        face_contradictions: Dict[int, Set[int]] = {u: set() for u in range(n_uids)}
        for ua, ub in zip(contra_u_list, contra_v_list):
            face_contradictions[ua].add(ub)
            face_contradictions[ub].add(ua)

        partner_adj: List[List[Tuple[int, Tuple[int, int, int]]]] = [[] for _ in range(n_uids)]
        for a_u in range(n_uids):
            p_list: List[Tuple[int, Tuple[int, int, int]]] = []
            for fname in ("-Z", "+Z", "-Y", "+Y", "-X", "+X"):
                w = face_best_partner.get((a_u, fname))
                if w is not None:
                    p_list.append((w, frag_cube_id[w]))
            partner_adj[a_u] = p_list

        parent = list(range(n_uids))
        comp_members = {u: [u] for u in range(n_uids)}
        comp_member_sets: Dict[int, Set[int]] = {u: {u} for u in range(n_uids)}
        comp_cubes: Dict[int, Dict[Tuple[int, int, int], Set[int]]] = {
            u: {frag_cube_id[u]: {u}} for u in range(n_uids)
        }

        def find(x: int) -> int:
            r = x
            while parent[r] != r:
                r = parent[r]
            while parent[x] != r:
                nxt = parent[x]
                parent[x] = r
                x = nxt
            return r

        for edge in candidate_edges:
            u = edge["u"]
            v = edge["v"]
            ru = find(u)
            rv = find(v)
            if ru == rv:
                loop_edges.append(edge)
                continue

            small_r, big_r = (ru, rv) if len(comp_members[ru]) <= len(comp_members[rv]) else (rv, ru)
            small_m = comp_members[small_r]
            big_cubes = comp_cubes[big_r]
            big_m_set = comp_member_sets[big_r]

            conflict = False
            for a in small_m:
                ca = frag_cube_id[a]
                bc = big_cubes.get(ca)
                if bc is not None:
                    cl_a = cannot_link_adj[a]
                    if cl_a and not cl_a.isdisjoint(bc):
                        conflict = True
                        break
            if conflict:
                rejected_same_cube_stack += 1
                continue

            for a in small_m:
                fc_a = face_contradictions[a]
                if fc_a and not fc_a.isdisjoint(big_m_set):
                    conflict = True
                    break
            if conflict:
                rejected_face_contradiction += 1
                continue

            _ed_val = float(edge.get("embed_dist", 99.0))
            if edge.get("is_v33_rescued") or edge.get("is_MtoN_bridge"):
                _skip_c = bool(
                    tiered_uf and int(edge.get("cycle_support", 0)) >= 1 and _ed_val <= 0.55
                )
            else:
                _skip_c = (_ed_val < boost_embed_dist) or (
                    tiered_uf and int(edge.get("cycle_support", 0)) >= 1 and _ed_val <= 1.1
                )
            if not _skip_c:
                for a in small_m:
                    for w, cw in partner_adj[a]:
                        if w in big_m_set:
                            continue
                        bc = big_cubes.get(cw)
                        if bc is not None:
                            cl_w = cannot_link_adj[w]
                            if cl_w and not cl_w.isdisjoint(bc):
                                conflict = True
                                break
                    if conflict:
                        break
                if conflict:
                    rejected_partner_conflict += 1
                    continue

            parent[small_r] = big_r
            comp_members[big_r].extend(small_m)
            big_m_set.update(small_m)
            for cid_k, uids_k in comp_cubes[small_r].items():
                big_cubes.setdefault(cid_k, set()).update(uids_k)
            del comp_members[small_r]
            del comp_member_sets[small_r]
            del comp_cubes[small_r]
            accepted_edges.append(edge)

        singleton_roots = [r for r, m in comp_members.items() if len(m) == 1]
        comp_members = {r: m for r, m in comp_members.items() if len(m) > 1}

    # 4. Build adjacency of accepted edges & propagate consistent global normal signs via BFS
    adj: Dict[int, List[Tuple[int, int, Dict[str, Any]]]] = {}
    for edge in accepted_edges:
        u, v, s = edge["u"], edge["v"], edge["sign_ab"]
        adj.setdefault(u, []).append((v, s, edge))
        adj.setdefault(v, []).append((u, s, edge))

    comp_edges: Dict[int, List[Dict[str, Any]]] = {}
    for edge in accepted_edges:
        r = find(edge["u"])
        comp_edges.setdefault(r, []).append(edge)
    for edge in loop_edges:
        r = find(edge["u"])
        comp_edges.setdefault(r, []).append(edge)

    n_multi = len(comp_members)
    n_sing = len(singleton_roots)
    n_feuilles_total = n_multi + n_sing

    # Always build the multi-fragment feuilles (only ~46k on full scroll — <0.5s!)
    multi_feuilles: List[Dict[str, Any]] = []
    for root, members in comp_members.items():
        seed = max(members, key=lambda uid: frag_info[uid]["area_mm2"])
        normal_signs: Dict[int, int] = {seed: 1}
        q = deque([seed])
        while q:
            cur = q.popleft()
            cur_s = normal_signs[cur]
            for nxt, rel_s, _ in adj.get(cur, ()):
                if nxt not in normal_signs:
                    normal_signs[nxt] = cur_s * rel_s
                    q.append(nxt)

        f_edges = comp_edges.get(root, [])
        loop_sign_conflicts = 0
        for e in f_edges:
            if normal_signs[e["u"]] * normal_signs[e["v"]] != e["sign_ab"]:
                loop_sign_conflicts += 1

        uniq_cubes = {frag_cube_id[u] for u in members}
        area_mm2 = sum(frag_info[u]["area_mm2"] for u in members)
        area_vx2 = sum(frag_info[u]["area_vx2"] for u in members)
        n_voxels = sum(frag_info[u]["n_core_voxels"] for u in members)

        bmin0 = min(frag_info[u]["bbox_xyz_min"][0] for u in members)
        bmin1 = min(frag_info[u]["bbox_xyz_min"][1] for u in members)
        bmin2 = min(frag_info[u]["bbox_xyz_min"][2] for u in members)
        bmax0 = max(frag_info[u]["bbox_xyz_max"][0] for u in members)
        bmax1 = max(frag_info[u]["bbox_xyz_max"][1] for u in members)
        bmax2 = max(frag_info[u]["bbox_xyz_max"][2] for u in members)
        seam_meds = [e["median_dist_vx"] for e in f_edges]
        seam_dots = [e["mean_abs_dot"] for e in f_edges]

        multi_feuilles.append(
            {
                "n_cubes": len(uniq_cubes),
                "n_fragments": len(members),
                "area_mm2": round(float(area_mm2), 4),
                "area_cm2": round(float(area_mm2) / 100.0, 5),
                "area_vx2": round(float(area_vx2), 2),
                "n_voxels": int(n_voxels),
                "bbox_xyz_min": [round(float(bmin0), 2), round(float(bmin1), 2), round(float(bmin2), 2)],
                "bbox_xyz_max": [round(float(bmax0), 2), round(float(bmax1), 2), round(float(bmax2), 2)],
                "n_seams": len(f_edges),
                "seam_median_err_vx": round(float(np.median(seam_meds)), 4) if seam_meds else 0.0,
                "seam_max_err_vx": round(float(max(seam_meds)), 4) if seam_meds else 0.0,
                "seam_mean_normal_dot": round(float(np.mean(seam_dots)), 4) if seam_dots else 1.0,
                "loop_sign_conflicts": int(loop_sign_conflicts),
                "fragments": [
                    {
                        "uid": int(u),
                        "cube_id": frag_info[u]["cube_id"],
                        "cube_file": frag_info[u]["cube_file"],
                        "frag_id": frag_info[u]["frag_id"],
                        "normal_sign": int(normal_signs[u]),
                        "area_mm2": frag_info[u]["area_mm2"],
                        "n_core_voxels": frag_info[u]["n_core_voxels"],
                    }
                    for u in sorted(members)
                ],
                "seams": f_edges,
            }
        )

    # Fast vectorized sorting of ALL multi + singleton feuilles by (-round(area_mm2,4), -n_voxels)
    s_uid_arr = np.asarray(singleton_roots, dtype=np.int32)
    s_area_mm2 = np.fromiter((frag_info[u]["area_mm2"] for u in singleton_roots), dtype=np.float64, count=n_sing)
    s_area_r4 = np.round(s_area_mm2, 4)
    s_n_vox = np.fromiter((frag_info[u]["n_core_voxels"] for u in singleton_roots), dtype=np.int32, count=n_sing)

    m_area_r4 = np.fromiter((d["area_mm2"] for d in multi_feuilles), dtype=np.float64, count=n_multi)
    m_n_vox = np.fromiter((d["n_voxels"] for d in multi_feuilles), dtype=np.int32, count=n_multi)

    all_area_r4 = np.concatenate([m_area_r4, s_area_r4]) if n_feuilles_total > 0 else np.empty(0, dtype=np.float64)
    all_n_vox = np.concatenate([m_n_vox, s_n_vox]) if n_feuilles_total > 0 else np.empty(0, dtype=np.int32)
    all_is_multi = np.empty(n_feuilles_total, dtype=np.uint8)
    all_is_multi[:n_multi] = 1
    all_is_multi[n_multi:] = 0
    all_local_idx = np.empty(n_feuilles_total, dtype=np.int32)
    if n_multi > 0:
        all_local_idx[:n_multi] = np.arange(n_multi, dtype=np.int32)
    if n_sing > 0:
        all_local_idx[n_multi:] = np.arange(n_sing, dtype=np.int32)

    if n_feuilles_total > 0:
        sort_ord = np.lexsort((-all_n_vox, -all_area_r4))
        order_is_multi = all_is_multi[sort_ord]
        order_idx = all_local_idx[sort_ord]
        total_area_cm2 = round(float(all_area_r4.sum()) / 100.0, 4)
    else:
        order_is_multi = np.empty(0, dtype=np.uint8)
        order_idx = np.empty(0, dtype=np.int32)
        total_area_cm2 = 0.0

    def _make_singleton_dict(u: int, rank: int) -> Dict[str, Any]:
        fi = frag_info[u]
        area_mm2 = fi["area_mm2"]
        bmin = fi["bbox_xyz_min"]
        bmax = fi["bbox_xyz_max"]
        return {
            "name": f"feuille_{rank:03d}",
            "rank": rank,
            "n_cubes": 1,
            "n_fragments": 1,
            "area_mm2": round(float(area_mm2), 4),
            "area_cm2": round(float(area_mm2) / 100.0, 5),
            "area_vx2": round(float(fi["area_vx2"]), 2),
            "n_voxels": int(fi["n_core_voxels"]),
            "bbox_xyz_min": [round(float(bmin[0]), 2), round(float(bmin[1]), 2), round(float(bmin[2]), 2)],
            "bbox_xyz_max": [round(float(bmax[0]), 2), round(float(bmax[1]), 2), round(float(bmax[2]), 2)],
            "n_seams": 0,
            "seam_median_err_vx": 0.0,
            "seam_max_err_vx": 0.0,
            "seam_mean_normal_dot": 1.0,
            "loop_sign_conflicts": 0,
            "fragments": [
                {
                    "uid": int(u),
                    "cube_id": fi["cube_id"],
                    "cube_file": fi["cube_file"],
                    "frag_id": fi["frag_id"],
                    "normal_sign": 1,
                    "area_mm2": area_mm2,
                    "n_core_voxels": fi["n_core_voxels"],
                }
            ],
            "seams": [],
        }

    use_fast_manifest_writer = bool(_cpp_accel.is_available() and n_sing > 5000)
    build_all_py_feuilles = bool((not skip_manifest) and (not use_fast_manifest_writer))
    if build_all_py_feuilles:
        feuilles: List[Dict[str, Any]] = []
        for r0 in range(n_feuilles_total):
            rank = r0 + 1
            idx_l = int(order_idx[r0])
            if order_is_multi[r0]:
                feuilles.append({"name": f"feuille_{rank:03d}", "rank": rank, **multi_feuilles[idx_l]})
            else:
                feuilles.append(_make_singleton_dict(int(s_uid_arr[idx_l]), rank))
    else:
        n_ge20 = int(np.searchsorted(-all_area_r4[sort_ord], -20.0, side="right")) if n_feuilles_total > 0 else 0
        n_py = min(n_feuilles_total, max(10, n_ge20))
        feuilles = []
        for r0 in range(n_py):
            rank = r0 + 1
            idx_l = int(order_idx[r0])
            if order_is_multi[r0]:
                feuilles.append({"name": f"feuille_{rank:03d}", "rank": rank, **multi_feuilles[idx_l]})
            else:
                feuilles.append(_make_singleton_dict(int(s_uid_arr[idx_l]), rank))

    if want_dump:
        cand_p = Path(dump_candidates_path)
        cand_p.parent.mkdir(parents=True, exist_ok=True)
        use_bin_dump = (cand_p.suffix.lower() == ".bin") and (not legacy_json)
        if want_dump_bin and use_bin_dump:
            from seam_io import FACE_NAME_TO_CODE, FlatCandidates, write_candidates_binary
            if dumped_bin_chunks:
                n_raw_dump = sum(len(ch[4]) for ch in dumped_bin_chunks)
                c_u = np.concatenate([ch[4] for ch in dumped_bin_chunks])
                c_v = np.concatenate([ch[5] for ch in dumped_bin_chunks])
                c_ca = np.concatenate([np.broadcast_to(np.asarray(ch[0], dtype=np.int16), (len(ch[4]), 3)) for ch in dumped_bin_chunks], axis=0)
                c_cb = np.concatenate([np.broadcast_to(np.asarray(ch[1], dtype=np.int16), (len(ch[4]), 3)) for ch in dumped_bin_chunks], axis=0)
                c_fa = np.concatenate([ch[6] for ch in dumped_bin_chunks])
                c_fb = np.concatenate([ch[7] for ch in dumped_bin_chunks])
                c_face_a = np.concatenate([np.full(len(ch[4]), FACE_NAME_TO_CODE[ch[2]], dtype=np.int8) for ch in dumped_bin_chunks])
                c_face_b = np.concatenate([np.full(len(ch[4]), FACE_NAME_TO_CODE[ch[3]], dtype=np.int8) for ch in dumped_bin_chunks])
                c_gs = np.concatenate([ch[8] for ch in dumped_bin_chunks])
                c_med = np.concatenate([ch[9] for ch in dumped_bin_chunks])
                c_p75 = np.concatenate([ch[10] for ch in dumped_bin_chunks])
                c_dot = np.concatenate([ch[11] for ch in dumped_bin_chunks])
                c_mv = np.concatenate([ch[12] for ch in dumped_bin_chunks])
                c_rec = np.concatenate([ch[13] for ch in dumped_bin_chunks])
                c_mid = np.concatenate([ch[14] for ch in dumped_bin_chunks], axis=0)
                c_pa_len = np.concatenate([ch[16] for ch in dumped_bin_chunks])
                c_pb_len = np.concatenate([ch[18] for ch in dumped_bin_chunks])
                pa_nonempty = [ch[15] for ch in dumped_bin_chunks if len(ch[15]) > 0]
                pb_nonempty = [ch[17] for ch in dumped_bin_chunks if len(ch[17]) > 0]
                c_pa_xyz = np.concatenate(pa_nonempty, axis=0) if pa_nonempty else np.empty((0, 3), dtype=np.float32)
                c_pb_xyz = np.concatenate(pb_nonempty, axis=0) if pb_nonempty else np.empty((0, 3), dtype=np.float32)

                c_pa_off = np.zeros(n_raw_dump + 1, dtype=np.int32)
                np.cumsum(c_pa_len, out=c_pa_off[1:])
                c_pb_off = np.zeros(n_raw_dump + 1, dtype=np.int32)
                np.cumsum(c_pb_len, out=c_pb_off[1:])

                if dump_min_feuille_area_mm2 > 0.0:
                    root_area_arr = np.zeros(n_uids, dtype=np.float64)
                    for root, members in comp_members.items():
                        root_area_arr[root] = sum(frag_info[u]["area_mm2"] for u in members)
                    if n_sing > 0:
                        root_area_arr[s_uid_arr] = s_area_mm2
                    par_np = np.asarray([find(i) for i in range(n_uids)], dtype=np.int32)
                    keep_idx = np.flatnonzero(
                        np.maximum(root_area_arr[par_np[c_u]], root_area_arr[par_np[c_v]]) >= dump_min_feuille_area_mm2
                    )
                else:
                    keep_idx = np.arange(n_raw_dump, dtype=np.int32)

                if len(keep_idx) > 0:
                    km = c_mid[keep_idx]
                    cz = np.floor(km[:, 2] / 128.0).astype(np.int64)
                    cy = np.floor(km[:, 1] / 128.0).astype(np.int64)
                    cx = np.floor(km[:, 0] / 128.0).astype(np.int64)
                    skey = ((cz + 1024) << 42) | ((cy + 1024) << 21) | (cx + 1024)
                    ord_k = np.argsort(skey, kind="mergesort")
                    sel_idx = keep_idx[ord_k]
                else:
                    sel_idx = keep_idx

                n_kept = len(sel_idx)
                if n_kept > 0:
                    new_pa_len = c_pa_len[sel_idx]
                    new_pb_len = c_pb_len[sel_idx]
                    new_pa_off = np.zeros(n_kept + 1, dtype=np.int32)
                    np.cumsum(new_pa_len, out=new_pa_off[1:])
                    new_pb_off = np.zeros(n_kept + 1, dtype=np.int32)
                    np.cumsum(new_pb_len, out=new_pb_off[1:])
                    tot_pa = int(new_pa_off[-1])
                    tot_pb = int(new_pb_off[-1])
                    if tot_pa > 0:
                        base_a = np.repeat(c_pa_off[sel_idx], new_pa_len)
                        intra_a = np.arange(tot_pa, dtype=np.int32) - np.repeat(new_pa_off[:-1], new_pa_len)
                        new_pa_xyz = c_pa_xyz[base_a + intra_a]
                    else:
                        new_pa_xyz = np.empty((0, 3), dtype=np.float32)
                    if tot_pb > 0:
                        base_b = np.repeat(c_pb_off[sel_idx], new_pb_len)
                        intra_b = np.arange(tot_pb, dtype=np.int32) - np.repeat(new_pb_off[:-1], new_pb_len)
                        new_pb_xyz = c_pb_xyz[base_b + intra_b]
                    else:
                        new_pb_xyz = np.empty((0, 3), dtype=np.float32)
                else:
                    new_pa_off = np.zeros(1, dtype=np.int32)
                    new_pb_off = np.zeros(1, dtype=np.int32)
                    new_pa_xyz = np.empty((0, 3), dtype=np.float32)
                    new_pb_xyz = np.empty((0, 3), dtype=np.float32)

                cand_meta = {
                    "schema_version": 1,
                    "extract_dir": str(ext_p),
                    "scan_url": ext_manifest.get("scan_url"),
                    "voxel_um": float(ext_manifest["voxel_um"]),
                    "origin_zyx": ext_manifest["origin_zyx"],
                    "phase_zyx": ext_manifest.get("phase_zyx", [0, 0, 0]),
                    "cube_size": int(ext_manifest["cube_size"]),
                    "halo": int(ext_manifest["halo"]),
                    "dump_min_feuille_area_mm2": float(dump_min_feuille_area_mm2),
                    "n_candidates_raw": int(n_raw_dump),
                    "n_candidates": int(n_kept),
                }
                fc_dump = FlatCandidates(
                    meta=cand_meta,
                    u=c_u[sel_idx], v=c_v[sel_idx],
                    cube_a=c_ca[sel_idx], cube_b=c_cb[sel_idx],
                    frag_a=c_fa[sel_idx], frag_b=c_fb[sel_idx],
                    face_a=c_face_a[sel_idx], face_b=c_face_b[sel_idx],
                    geom_score=c_gs[sel_idx], median_dist_vx=c_med[sel_idx],
                    p75_dist_vx=c_p75[sel_idx], mean_abs_dot=c_dot[sel_idx],
                    matched_voxels=c_mv[sel_idx], overlap_recall=c_rec[sel_idx],
                    midpoint_xyz=c_mid[sel_idx],
                    pts_a_off=new_pa_off, pts_a_xyz=new_pa_xyz,
                    pts_b_off=new_pb_off, pts_b_xyz=new_pb_xyz,
                )
                write_candidates_binary(cand_p, fc_dump)
            else:
                n_raw_dump = 0
                n_kept = 0
                cand_meta = {
                    "schema_version": 1, "extract_dir": str(ext_p),
                    "scan_url": ext_manifest.get("scan_url"),
                    "voxel_um": float(ext_manifest["voxel_um"]),
                    "origin_zyx": ext_manifest["origin_zyx"],
                    "phase_zyx": ext_manifest.get("phase_zyx", [0, 0, 0]),
                    "cube_size": int(ext_manifest["cube_size"]),
                    "halo": int(ext_manifest["halo"]),
                    "dump_min_feuille_area_mm2": float(dump_min_feuille_area_mm2),
                    "n_candidates_raw": 0, "n_candidates": 0,
                }
                fc_dump = FlatCandidates(
                    meta=cand_meta,
                    u=np.empty(0, dtype=np.int32), v=np.empty(0, dtype=np.int32),
                    cube_a=np.empty((0, 3), dtype=np.int16), cube_b=np.empty((0, 3), dtype=np.int16),
                    frag_a=np.empty(0, dtype=np.int32), frag_b=np.empty(0, dtype=np.int32),
                    face_a=np.empty(0, dtype=np.int8), face_b=np.empty(0, dtype=np.int8),
                    geom_score=np.empty(0, dtype=np.float32), median_dist_vx=np.empty(0, dtype=np.float32),
                    p75_dist_vx=np.empty(0, dtype=np.float32), mean_abs_dot=np.empty(0, dtype=np.float32),
                    matched_voxels=np.empty(0, dtype=np.int32), overlap_recall=np.empty(0, dtype=np.float32),
                    midpoint_xyz=np.empty((0, 3), dtype=np.float32),
                    pts_a_off=np.zeros(1, dtype=np.int32), pts_a_xyz=np.empty((0, 3), dtype=np.float32),
                    pts_b_off=np.zeros(1, dtype=np.int32), pts_b_xyz=np.empty((0, 3), dtype=np.float32),
                )
                write_candidates_binary(cand_p, fc_dump)
            if verbose:
                print(
                    f"[stitch] dumped {n_kept}/{n_raw_dump} spatially-sorted "
                    f"candidate seams (min_feuille_area={dump_min_feuille_area_mm2:.1f} mm^2, "
                    f"fmt=bin) -> {cand_p}",
                    flush=True,
                )
        else:
            cand_out = dumped_candidates
            if dump_min_feuille_area_mm2 > 0.0:
                root_area: Dict[int, float] = {
                    root: sum(frag_info[u]["area_mm2"] for u in members)
                    for root, members in comp_members.items()
                }
                for u in singleton_roots:
                    root_area[u] = frag_info[u]["area_mm2"]
                cand_out = [
                    c for c in dumped_candidates
                    if max(root_area[find(c["u"])], root_area[find(c["v"])]) >= dump_min_feuille_area_mm2
                ]
            cand_out.sort(
                key=lambda c: (
                    int(c["midpoint_xyz"][2] // 128.0),
                    int(c["midpoint_xyz"][1] // 128.0),
                    int(c["midpoint_xyz"][0] // 128.0),
                    c["seam_id"],
                )
            )
            cand_meta = {
                "schema_version": 1,
                "extract_dir": str(ext_p),
                "scan_url": ext_manifest.get("scan_url"),
                "voxel_um": float(ext_manifest["voxel_um"]),
                "origin_zyx": ext_manifest["origin_zyx"],
                "phase_zyx": ext_manifest.get("phase_zyx", [0, 0, 0]),
                "cube_size": int(ext_manifest["cube_size"]),
                "halo": int(ext_manifest["halo"]),
                "dump_min_feuille_area_mm2": float(dump_min_feuille_area_mm2),
                "n_candidates_raw": len(dumped_candidates),
                "n_candidates": len(cand_out),
            }
            if use_bin_dump:
                from seam_io import candidates_from_json_payload, write_candidates_binary
                fc_dump = candidates_from_json_payload({**cand_meta, "candidates": cand_out})
                write_candidates_binary(cand_p, fc_dump)
            else:
                tmp_p = cand_p.with_suffix(".tmp.json")
                cand_payload = {**cand_meta, "candidates": cand_out}
                with open(tmp_p, "w", encoding="utf-8") as cf:
                    json.dump(cand_payload, cf, separators=(",", ":"))
                os.replace(tmp_p, cand_p)
            if verbose:
                print(
                    f"[stitch] dumped {len(cand_out)}/{len(dumped_candidates)} spatially-sorted "
                    f"candidate seams (min_feuille_area={dump_min_feuille_area_mm2:.1f} mm^2, "
                    f"fmt={'bin' if use_bin_dump else 'json'}) -> {cand_p}",
                    flush=True,
                )

    result = {
        "extract_dir": str(ext_p),
        "scan_url": ext_manifest.get("scan_url"),
        "origin_zyx": ext_manifest["origin_zyx"],
        "phase_zyx": ext_manifest.get("phase_zyx", [0, 0, 0]),
        "shape_zyx": ext_manifest["shape_zyx"],
        "voxel_um": float(ext_manifest["voxel_um"]),
        "cube_size": int(ext_manifest["cube_size"]),
        "halo": int(ext_manifest["halo"]),
        "params": {
            "tol_vx": tol_vx,
            "min_normal_dot": min_normal_dot,
            "min_matched_voxels": min_matched_voxels,
            "min_overlap_recall": min_overlap_recall,
            "search_gate": search_gate,
            "corner_min_voxels": corner_min_voxels,
            "allow_one_to_many": allow_one_to_many,
            "max_strip_overlap": max_strip_overlap,
            "min_cannot_link_hits": min_cannot_link_hits,
            "embed_seams_path": str(embed_seams_path) if embed_seams_path else None,
            "max_embed_dist": max_embed_dist,
            "boost_embed_dist": boost_embed_dist,
            "embed_rescue_1toN": embed_rescue_1toN,
            "rescue_embed_dist": rescue_embed_dist,
            "rescue_max_strip_overlap": rescue_max_strip_overlap,
            "embed_rescue_corners": embed_rescue_corners,
            "corner_embed_dist": corner_embed_dist,
            "embed_rescue_low_recall": embed_rescue_low_recall,
            "rescue_min_recall": rescue_min_recall,
            "embed_rescue_small_mv": embed_rescue_small_mv,
            "small_mv_min_voxels": small_mv_min_voxels,
            "embed_rescue_MtoN": embed_rescue_MtoN,
            "v33_rescue_embed_dist": v33_rescue_embed_dist,
            "face_medoid_samples": face_medoid_samples,
            "tiered_uf": tiered_uf,
            "workers": workers,
        },
        "summary": {
            "n_cubes_nonempty": len(cube_files),
            "n_fragments_input": n_uids,
            "n_faces_evaluated": n_faces_evaluated,
            "n_reciprocal_edges": len(candidate_edges),
            "n_one_to_many_edges": n_one_to_many_edges,
            "n_rescued_1toN_edges": n_rescued_1toN_edges,
            "n_rescued_corner_edges": n_rescued_corner_edges,
            "n_rescued_low_recall_edges": n_rescued_low_recall_edges,
            "n_rescued_small_mv_edges": n_rescued_small_mv_edges,
            "n_rescued_polluted_p75_edges": n_rescued_polluted_p75_edges,
            "n_rescued_MtoN_edges": n_rescued_MtoN_edges,
            "n_4cycle_supported_edges": n_4cycle_supported,
            "n_accepted_tree_edges": len(accepted_edges),
            "n_loop_closure_edges": len(loop_edges),
            "n_face_contradictions_detected": n_contradictions,
            "n_embed_scored": n_embed_scored,
            "n_embed_rejected": n_embed_rejected,
            "n_embed_boosted": n_embed_boosted,
            "n_rejected_same_cube_stack": rejected_same_cube_stack,
            "n_rejected_face_contradiction": rejected_face_contradiction,
            "n_rejected_partner_conflict": rejected_partner_conflict,
            "n_feuilles": n_feuilles_total,
            "total_area_cm2": total_area_cm2,
            "top_feuille_area_mm2": feuilles[0]["area_mm2"] if feuilles else 0.0,
            "top_feuille_cubes": feuilles[0]["n_cubes"] if feuilles else 0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "feuilles": feuilles,
    }

    if not skip_manifest:
        tmp_m = out_p / "feuilles_manifest.json.tmp"
        if use_fast_manifest_writer:
            header_obj = {k: v for k, v in result.items() if k != "feuilles"}
            prefix_str = json.dumps(header_obj, separators=(",", ":"))[:-1] + ',"feuilles":['
            prefix_bytes = prefix_str.encode("utf-8")
            suffix_bytes = b"]}"

            multi_parts = [json.dumps(d, separators=(",", ":"))[1:].encode("utf-8") for d in multi_feuilles]
            multi_off = np.zeros(n_multi + 1, dtype=np.int64)
            pos_b = 0
            for i_m, b_m in enumerate(multi_parts):
                pos_b += len(b_m)
                multi_off[i_m + 1] = pos_b
            multi_blob = b"".join(multi_parts)

            cf_to_id: Dict[str, int] = {}
            cf_parts: List[bytes] = []
            s_cfile_idx = np.empty(n_sing, dtype=np.int32)
            s_cube_zyx = np.empty((n_sing, 3), dtype=np.int32)
            s_frag_id = np.empty(n_sing, dtype=np.int32)
            s_area_vx2 = np.empty(n_sing, dtype=np.float64)
            s_bmin = np.empty((n_sing, 3), dtype=np.float64)
            s_bmax = np.empty((n_sing, 3), dtype=np.float64)
            for i_s, u in enumerate(singleton_roots):
                fi = frag_info[u]
                cf_s = fi["cube_file"]
                cf_id = cf_to_id.get(cf_s)
                if cf_id is None:
                    cf_id = len(cf_parts)
                    cf_to_id[cf_s] = cf_id
                    cf_parts.append(cf_s.encode("utf-8"))
                s_cfile_idx[i_s] = cf_id
                cid = fi["cube_id"]
                s_cube_zyx[i_s, 0] = cid[0]
                s_cube_zyx[i_s, 1] = cid[1]
                s_cube_zyx[i_s, 2] = cid[2]
                s_frag_id[i_s] = fi["frag_id"]
                s_area_vx2[i_s] = fi["area_vx2"]
                b0 = fi["bbox_xyz_min"]
                b1 = fi["bbox_xyz_max"]
                s_bmin[i_s, 0] = b0[0]; s_bmin[i_s, 1] = b0[1]; s_bmin[i_s, 2] = b0[2]
                s_bmax[i_s, 0] = b1[0]; s_bmax[i_s, 1] = b1[1]; s_bmax[i_s, 2] = b1[2]

            cf_off = np.zeros(len(cf_parts) + 1, dtype=np.int32)
            p_cf = 0
            for i_c, b_c in enumerate(cf_parts):
                p_cf += len(b_c)
                cf_off[i_c + 1] = p_cf
            cfiles_blob = b"".join(cf_parts)

            ok_w = _cpp_accel.write_feuilles_manifest_cpp(
                tmp_m,
                prefix_bytes, suffix_bytes,
                order_is_multi, order_idx,
                multi_blob, multi_off,
                s_uid_arr, s_cube_zyx, s_cfile_idx, cfiles_blob, cf_off,
                s_frag_id, s_n_vox, s_area_mm2, s_area_vx2, s_bmin, s_bmax,
            )
            if not ok_w:
                raise RuntimeError(f"write_feuilles_manifest_cpp failed for {tmp_m}")
            os.replace(tmp_m, out_p / "feuilles_manifest.json")

            ge20_feuilles = [fd for fd in feuilles if fd["area_mm2"] >= 20.0]
            tmp_ge20 = out_p / "feuilles_manifest_ge20.json.tmp"
            with open(tmp_ge20, "w", encoding="utf-8") as gf:
                json.dump({**header_obj, "feuilles": ge20_feuilles}, gf, separators=(",", ":"))
            os.replace(tmp_ge20, out_p / "feuilles_manifest_ge20.json")
        else:
            with open(tmp_m, "w", encoding="utf-8") as f:
                json.dump(result, f, separators=(",", ":"))
            os.replace(tmp_m, out_p / "feuilles_manifest.json")

    if verbose:
        print(
            f"[stitch] done in {time.perf_counter() - t0:.2f}s: "
            f"{n_feuilles_total} feuilles, total_area={result['summary']['total_area_cm2']:.2f} cm^2, "
            f"accepted={len(accepted_edges)}+{len(loop_edges)} seams, "
            f"embed(scored={n_embed_scored}, rej={n_embed_rejected}, boost={n_embed_boosted}), "
            f"rejected(stack={rejected_same_cube_stack}, face={rejected_face_contradiction}, "
            f"partner={rejected_partner_conflict})",
            flush=True,
        )
        for fd in feuilles[:10]:
            print(
                f"  {fd['name']}: {fd['n_cubes']} cubes ({fd['n_fragments']} frags) | "
                f"{fd['area_mm2']:.1f} mm^2 | seam_med={fd['seam_median_err_vx']:.2f} vx",
                flush=True,
            )

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Conflict-free cross-cube raccord stitcher.")
    ap.add_argument("--extract-dir", required=True, help="Directory produced by extract_fragments.py")
    ap.add_argument("--out", required=True, help="Output directory for feuilles_manifest.json")
    ap.add_argument("--tol-vx", type=float, default=4.0, help="Cross-cube raccord distance tolerance in vx (default: 4.0)")
    ap.add_argument("--min-normal-dot", type=float, default=0.90, help="Min mean |n_A · n_B| (default: 0.90)")
    ap.add_argument("--min-matched-voxels", type=int, default=120, help="Min mutually matched voxels in strip (default: 120)")
    ap.add_argument("--min-recall", type=float, default=0.25, help="Min overlap-strip recall on smaller border (default: 0.25)")
    ap.add_argument("--search-gate", type=float, default=12.0, help="Max KDTree query radius in vx (default: 12.0)")
    ap.add_argument("--corner-min-voxels", type=int, default=50, help="Min matched voxels for tight oblique corner seams (default: 50; 0 to disable)")
    ap.add_argument("--strict-one-to-one", action="store_true", help="Disable conflict-free 1-to-many stitching (revert to strict 1-to-1 reciprocity)")
    ap.add_argument("--max-strip-overlap", type=float, default=0.05, help="Max strip overlap fraction for 1-to-many secondary partners (default: 0.05)")
    ap.add_argument("--min-cannot-link-hits", type=int, default=12, help="Min within-cube ray hits for cannot-link pruning on real cubes (default: 12)")
    ap.add_argument("--dump-candidates", type=str, default=None, help="Dump candidate seams (.bin or .json) for Stage 1B score_seams_embed.py")
    ap.add_argument("--dump-min-feuille-area-mm2", type=float, default=0.0, help="Only dump candidate seams incident to geometric feuilles >= this area in mm^2 (default: 0.0 = all)")
    ap.add_argument("--embed-seams", type=str, default=None, help="Ingest Stage 1B seam_embed_scores.bin/.json to veto skips & boost matches")
    ap.add_argument("--max-embed-dist", type=float, default=1.8, help="Reject seams with embed_dist > max_embed_dist (default: 1.8)")
    ap.add_argument("--boost-embed-dist", type=float, default=0.8, help="Boost seams with embed_dist < boost_embed_dist (default: 0.8)")
    ap.add_argument("--embed-rescue-1toN", dest="embed_rescue_1toN", action="store_true", help="v3.2: Embedding-gated spatially-disjoint half-reciprocal 1-to-many rescue (default: off)")
    ap.add_argument("--rescue-embed-dist", type=float, default=0.70, help="v3.2: Max embed_dist for 1-to-many rescue (default: 0.70)")
    ap.add_argument("--rescue-max-strip-overlap", type=float, default=0.02, help="v3.2: Max strip overlap for 1-to-many rescue (default: 0.02)")
    ap.add_argument("--embed-rescue-corners", action="store_true", help="v3.2: Require strict embedding confirmation for oblique corner seams (default: off)")
    ap.add_argument("--corner-embed-dist", type=float, default=0.85, help="v3.2: Max embed_dist for corner rescue (default: 0.85)")
    ap.add_argument("--tiered-uf", action="store_true", help="v3.2: Sign-consistent 4-cycle support + tiered confidence Union-Find (default: off)")
    ap.add_argument("--v32-stitch", action="store_true", help="v3.2 preset: enables --embed-rescue-1toN, --tiered-uf, and (if corner_min_voxels>0) --embed-rescue-corners")
    ap.add_argument("--embed-rescue-low-recall", action="store_true", help="v3.3: Embedding-confirmed rescue of tight coplanar low-recall & tail-polluted-p75 seams (default: off)")
    ap.add_argument("--rescue-min-recall", type=float, default=0.08, help="v3.3: Min overlap recall for --embed-rescue-low-recall (default: 0.08)")
    ap.add_argument("--embed-rescue-small-mv", action="store_true", help="v3.3: Embedding-confirmed rescue of tight coplanar small-fragment seams (default: off)")
    ap.add_argument("--small-mv-min-voxels", type=int, default=35, help="v3.3: Min matched voxels for --embed-rescue-small-mv (default: 35)")
    ap.add_argument("--embed-rescue-MtoN", dest="embed_rescue_MtoN", action="store_true", help="v3.3: Embedding-confirmed spatially-disjoint staggered-crack M-to-N bridge seams (default: off)")
    ap.add_argument("--v33-rescue-embed-dist", type=float, default=0.65, help="v3.3: Strict max embed_dist for v3.3 rescued/M-to-N seams (default: 0.65)")
    ap.add_argument("--face-medoid-samples", action="store_true", help="v3.3: On-surface near-face medoid + ±22vx disjoint core sampling for candidate dumps (eliminates insufficient_points & boosts face_embed_cache hit rate; default: off)")
    ap.add_argument("--v33-stitch", action="store_true", help="v3.3 preset: enables --v32-stitch + --embed-rescue-low-recall + --embed-rescue-small-mv + --embed-rescue-MtoN + --face-medoid-samples")
    ap.add_argument("--save-face-cache", type=str, default=None, help="Save Pass 1 raw geometric face matches for instant Pass 2 replay")
    ap.add_argument("--load-face-cache", type=str, default=None, help="Load Pass 1 face-match cache on Pass 2 (skips .npz reading & KD-tree matching)")
    ap.add_argument("--skip-manifest", action="store_true", help="Skip writing feuilles_manifest.json (useful on Pass 1 when only dumping candidates/face-cache)")
    ap.add_argument("--legacy-json", action="store_true", help="Force legacy JSON format for --dump-candidates")
    ap.add_argument("--jobs", "--workers", dest="workers", type=int, default=1, help="Parallel worker processes across shared cube faces (default: 1)")
    args = ap.parse_args()

    use_v32 = bool(args.v32_stitch or args.v33_stitch)
    use_1toN = bool(args.embed_rescue_1toN or use_v32)
    use_tiered = bool(args.tiered_uf or use_v32)
    use_corners = bool(args.embed_rescue_corners or (use_v32 and args.corner_min_voxels > 0))
    use_low_recall = bool(args.embed_rescue_low_recall or args.v33_stitch)
    use_small_mv = bool(args.embed_rescue_small_mv or args.v33_stitch)
    use_MtoN = bool(args.embed_rescue_MtoN or args.v33_stitch)
    use_face_medoid = bool(args.face_medoid_samples or args.v33_stitch)

    stitch_extracted_cubes(
        extract_dir=args.extract_dir,
        out_dir=args.out,
        tol_vx=args.tol_vx,
        min_normal_dot=args.min_normal_dot,
        min_matched_voxels=args.min_matched_voxels,
        min_overlap_recall=args.min_recall,
        search_gate=args.search_gate,
        corner_min_voxels=args.corner_min_voxels,
        allow_one_to_many=not args.strict_one_to_one,
        max_strip_overlap=args.max_strip_overlap,
        min_cannot_link_hits=args.min_cannot_link_hits,
        dump_candidates_path=args.dump_candidates,
        dump_min_feuille_area_mm2=args.dump_min_feuille_area_mm2,
        embed_seams_path=args.embed_seams,
        max_embed_dist=args.max_embed_dist,
        boost_embed_dist=args.boost_embed_dist,
        embed_rescue_1toN=use_1toN,
        rescue_embed_dist=args.rescue_embed_dist,
        rescue_max_strip_overlap=args.rescue_max_strip_overlap,
        embed_rescue_corners=use_corners,
        corner_embed_dist=args.corner_embed_dist,
        embed_rescue_low_recall=use_low_recall,
        rescue_min_recall=args.rescue_min_recall,
        embed_rescue_small_mv=use_small_mv,
        small_mv_min_voxels=args.small_mv_min_voxels,
        embed_rescue_MtoN=use_MtoN,
        v33_rescue_embed_dist=args.v33_rescue_embed_dist,
        face_medoid_samples=use_face_medoid,
        tiered_uf=use_tiered,
        save_face_cache_path=args.save_face_cache,
        load_face_cache_path=args.load_face_cache,
        skip_manifest=args.skip_manifest,
        legacy_json=args.legacy_json,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
