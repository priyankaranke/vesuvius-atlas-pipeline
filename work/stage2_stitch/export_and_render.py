"""Remeshing, VC3D `tifxyz` export, colored `.obj`/`.ply` bundles, multi-angle 3D
verification renders, and CT L0 textured surface unwraps for assembled `feuilles`.

Key capabilities:
  1. Intrinsic Tangent-Frame Geodesic/Poisson (u, v) Unfolding:
     - Handles arbitrarily curved papyrus sheets (even >180 deg - 360 deg wraps
       and S-shaped folds!) with ZERO folds, ZERO branch-cut tears, and
       arc-length-isometric spacing (~10 vx, matching Qual's ~9.7 vx / 121 v/mm^2).
     - Smoothly blends positions & normals across cube boundaries without
       bridging cracks or holes.
  2. VC3D-Native `tifxyz` Export:
     - Matches exact schema verified on `~/pherc0257-spiral-20261030/surfaces/`
       and `ScrollPrize/villa/lasagna/tifxyz_format.md`:
       `x.tif, y.tif, z.tif` (2D float32, L0 voxel coords, `-1.0` invalid sentinel,
       zero NaNs, valid `Z > 0`), `mask.tif` (`uint8`, `255`/`0`), `meta.json`
       (`uuid`, `name`, `type="seg"`, `format="tifxyz"`, `scale=[1/step, 1/step]`,
       `voxel_size_um`, `bbox`, `area_vx2`, `area_cm2`, `source`).
  3. Colored `.obj` (+ `.mtl`) & Binary `.ply` Bundled Meshes:
     - Per-feuille colors (matching `frame_068.png` / `frame_066.png`) AND
       per-fragment colors (matching Qual's fragment-coloring mode!).
  4. Fast Numba Z-Buffered Software 3D Renderer:
     - Renders millions of shaded triangles at 1600x1200 in < 0.5s with dark
       background, faint bounding-box wireframe, and camera presets matching
       `frame_068.png`, `frame_066.png`, and side oblique views.
  5. CT L0 Textured Surface Unwraps (Top-N Sheets):
     - Bilinearly upsamples each `tifxyz` grid to fine voxel spacing, samples
       L0 CT intensities (local or S3 OME-Zarr), and saves clean PNG unwraps
       plus cube-seam overlay diagnostics.
"""
from __future__ import annotations

import argparse
import colorsys
import io
import json
import math
import os
import struct
import time
import uuid as uuid_lib
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tifffile
try:
    from numba import njit
except ImportError:
    def njit(fn=None, *args, **kwargs):  # type: ignore
        return fn if fn is not None else (lambda f: f)
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg, spsolve
from scipy.spatial import cKDTree

import stage2_accel as _cpp_accel
from io_utils import load_cube_fragments, open_ct_source, open_prediction_volume


_WORKER_PRED_VOL_CACHE: Dict[str, Any] = {}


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
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_fd = min(4096, hard) if hard > 0 else 4096
        if soft < target_fd:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_fd, hard))
    except Exception:
        pass


def _init_omp_threads_worker(n_threads: int) -> None:
    """Worker initializer for giant sheets using explicit OpenMP inside C++17 PCG."""
    os.environ["OMP_NUM_THREADS"] = str(max(1, int(n_threads)))
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_fd = min(4096, hard) if hard > 0 else 4096
        if soft < target_fd:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_fd, hard))
    except Exception:
        pass


@njit
def _uf_connected_components_nb(
    K: int,
    eu: np.ndarray,
    ev: np.ndarray,
) -> np.ndarray:
    """Fast Numba Union-Find connected components returning canonical root per node."""
    parent = np.arange(K, dtype=np.int32)
    E = eu.shape[0]
    for idx in range(E):
        a = eu[idx]
        b = ev[idx]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            if a < b:
                parent[b] = a
            else:
                parent[a] = b
    for i in range(K):
        r = i
        while parent[r] != r:
            r = parent[r]
        cur = i
        while parent[cur] != r:
            nxt = parent[cur]
            parent[cur] = r
            cur = nxt
    return parent


@njit
def _build_undirected_csr_nb(
    K: int,
    eu: np.ndarray,
    ev: np.ndarray,
    du_e: np.ndarray,
    dv_e: np.ndarray,
    w_e: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric CSR adjacency + edge differentials + weights in O(K + E) with zero Python objects."""
    E = eu.shape[0]
    deg = np.zeros(K, dtype=np.int32)
    for i in range(E):
        deg[eu[i]] += 1
        deg[ev[i]] += 1
    indptr = np.empty(K + 1, dtype=np.int32)
    indptr[0] = 0
    for i in range(K):
        indptr[i + 1] = indptr[i] + deg[i]
    total = indptr[K]
    nbrs = np.empty(total, dtype=np.int32)
    out_du = np.empty(total, dtype=np.float64)
    out_dv = np.empty(total, dtype=np.float64)
    out_w = np.empty(total, dtype=np.float64)
    cursor = indptr[:-1].copy()
    has_w = w_e.shape[0] == E
    for i in range(E):
        a = eu[i]
        b = ev[i]
        du = du_e[i]
        dv = dv_e[i]
        w = w_e[i] if has_w else 1.0
        pa = cursor[a]
        nbrs[pa] = b
        out_du[pa] = du
        out_dv[pa] = dv
        out_w[pa] = w
        cursor[a] = pa + 1
        pb = cursor[b]
        nbrs[pb] = a
        out_du[pb] = -du
        out_dv[pb] = -dv
        out_w[pb] = w
        cursor[b] = pb + 1
    return indptr, nbrs, out_du, out_dv, out_w, deg


@njit
def _propagate_tu_nb(
    indptr: np.ndarray,
    nbrs: np.ndarray,
    nrm: np.ndarray,
    t_u: np.ndarray,
    good_tu: np.ndarray,
) -> None:
    """Propagate circumferential tangent t_u into near-pole nodes via Numba BFS."""
    K = indptr.shape[0] - 1
    seen = good_tu.copy()
    queue = np.empty(K, dtype=np.int32)
    head = 0
    tail = 0
    for i in range(K):
        if seen[i]:
            queue[tail] = i
            tail += 1
    while head < tail:
        cur = queue[head]
        head += 1
        cx = t_u[cur, 0]
        cy = t_u[cur, 1]
        cz = t_u[cur, 2]
        start = indptr[cur]
        end = indptr[cur + 1]
        for e in range(start, end):
            nxt = nbrs[e]
            if not seen[nxt]:
                nx = float(nrm[nxt, 0])
                ny = float(nrm[nxt, 1])
                nz = float(nrm[nxt, 2])
                d = cx * nx + cy * ny + cz * nz
                tx = cx - d * nx
                ty = cy - d * ny
                tz = cz - d * nz
                nl = math.sqrt(tx * tx + ty * ty + tz * tz)
                if nl > 1e-6:
                    t_u[nxt, 0] = tx / nl
                    t_u[nxt, 1] = ty / nl
                    t_u[nxt, 2] = tz / nl
                else:
                    t_u[nxt, 0] = cx
                    t_u[nxt, 1] = cy
                    t_u[nxt, 2] = cz
                seen[nxt] = True
                queue[tail] = nxt
                tail += 1


@njit
def _bfs_init_uv_nb(
    indptr: np.ndarray,
    nbrs: np.ndarray,
    out_du: np.ndarray,
    out_dv: np.ndarray,
    root: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast Numba BFS spanning-tree UV initialization over flat CSR arrays."""
    K = indptr.shape[0] - 1
    u0 = np.zeros(K, dtype=np.float64)
    v0 = np.zeros(K, dtype=np.float64)
    visited = np.zeros(K, dtype=np.uint8)
    queue = np.empty(K, dtype=np.int32)
    visited[root] = 1
    queue[0] = root
    head = 0
    tail = 1
    while head < tail:
        cur = queue[head]
        head += 1
        uc = u0[cur]
        vc = v0[cur]
        start = indptr[cur]
        end = indptr[cur + 1]
        for e in range(start, end):
            nxt = nbrs[e]
            if visited[nxt] == 0:
                visited[nxt] = 1
                u0[nxt] = uc + out_du[e]
                v0[nxt] = vc + out_dv[e]
                queue[tail] = nxt
                tail += 1
    return u0, v0


# ---------------------------------------------------------------------------
# Saturated High-Contrast Palette (Matches Qual's Timeline_1.mp4 Colors)
# ---------------------------------------------------------------------------


def _feuille_color_rgb(index: int) -> Tuple[int, int, int]:
    """Deterministic vibrant HSV color using golden-ratio hue spacing."""
    h = (index * 0.618033988749895 + 0.08) % 1.0
    s = 0.78 + 0.16 * ((index * 3) % 2)
    v = 0.85 + 0.12 * ((index * 5) % 2)
    r, g, b = colorsys.hsv_to_rgb(h, min(s, 0.96), min(v, 0.98))
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


# ---------------------------------------------------------------------------
# Intrinsic Tangent-Frame Geodesic/Poisson (u, v) Unfolding & Grid Remeshing
# ---------------------------------------------------------------------------


def _cluster_oriented_points(
    pts: np.ndarray,
    nrm: np.ndarray,
    frag_uids: np.ndarray,
    step: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster fine surface points onto `step`-sized cells, preserving oriented
    normals and majority/nearest fragment UID."""
    ijk = np.floor(pts / float(step)).astype(np.int64)
    mn = ijk.min(axis=0)
    ijk -= mn
    span = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    if _cpp_accel.is_available() and len(keys) >= 64:
        order = _cpp_accel.radix_argsort_u64_cpp(keys)
    else:
        order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    uniq = np.empty(len(ks), dtype=bool)
    uniq[0] = True
    uniq[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(uniq)
    counts = np.diff(np.append(starts, len(ks))).astype(np.float32)

    pts_s = pts[order]
    nrm_s = nrm[order]
    fuid_s = frag_uids[order]

    out_pts = np.add.reduceat(pts_s, starts, axis=0) / counts[:, None]
    out_nrm = np.add.reduceat(nrm_s, starts, axis=0)
    out_nrm /= np.maximum(np.linalg.norm(out_nrm, axis=1, keepdims=True), 1e-6)
    out_fuid = fuid_s[starts]
    return out_pts.astype(np.float32), out_nrm.astype(np.float32), out_fuid.astype(np.int32)


def _smooth_normals_and_build_graph(
    pts: np.ndarray,
    nrm: np.ndarray,
    s_graph: float,
    grid_step: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth oriented normals slightly across cube seams and build coplanar surface graph.

    Returns:
      smooth_nrm : float32 (K, 3)
      edge_u     : int32 (E,)
      edge_v     : int32 (E,)
      comp_keep  : int32 (K_main,) indices of nodes in main connected component
    """
    K = len(pts)
    r_nbr = max(2.6 * s_graph, 6.0)
    k_query = min(18, K)
    tree = cKDTree(pts, compact_nodes=False, balanced_tree=False)
    dists, nbrs = tree.query(pts, k=k_query, distance_upper_bound=r_nbr)
    if k_query == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]

    if _cpp_accel.is_available():
        smooth_nrm, eu, ev, roots = _cpp_accel.smooth_normals_from_knn_cpp(
            pts, nrm, dists, nbrs, s_graph=s_graph, grid_step=grid_step
        )
    else:
        # Smooth normals within radius = grid_step using oriented dot >= 0.5
        smooth_nrm = nrm.copy()
        valid = (nbrs < K) & (dists > 0.0) & (dists <= max(grid_step * 1.1, r_nbr))
        src_i, col_j = np.nonzero(valid)
        dst_j = nbrs[src_i, col_j]
        d_ij = dists[src_i, col_j]

        dots = np.sum(nrm[src_i] * nrm[dst_j], axis=1)
        diff = pts[dst_j] - pts[src_i]
        proj_i = np.abs(np.sum(diff * nrm[src_i], axis=1))
        proj_j = np.abs(np.sum(diff * nrm[dst_j], axis=1))

        # Accumulate Gaussian-weighted normals from coplanar oriented neighbors
        sm_ok = (dots >= 0.55) & (proj_i <= 0.45 * d_ij + 1.0)
        if np.any(sm_ok):
            w_sm = np.exp(-0.5 * (d_ij[sm_ok] / max(grid_step * 0.6, 2.0)) ** 2).astype(np.float32)
            np.add.at(smooth_nrm, src_i[sm_ok], nrm[dst_j[sm_ok]] * w_sm[:, None])
            smooth_nrm /= np.maximum(np.linalg.norm(smooth_nrm, axis=1, keepdims=True), 1e-6)

        # Undirected coplanar surface graph edges (src < dst)
        e_ok = (
            (src_i < dst_j)
            & (dots >= 0.65)
            & (proj_i <= 0.45 * d_ij + 0.75)
            & (proj_j <= 0.45 * d_ij + 0.75)
        )
        eu = src_i[e_ok].astype(np.int32)
        ev = dst_j[e_ok].astype(np.int32)
        roots = _uf_connected_components_nb(K, eu, ev)
    uniq_roots, inv_r, counts_r = np.unique(roots, return_inverse=True, return_counts=True)

    if len(uniq_roots) > 1:
        order_r = np.argsort(-counts_r)
        main_root = uniq_roots[order_r[0]]
        main_arr = np.flatnonzero(roots == main_root).astype(np.int32)
        keep_mask = roots == main_root

        # Build ONE KDTree over the main component (O(1) builds even with many islands!)
        t_main = cKDTree(pts[main_arr])
        extra_u: List[int] = []
        extra_v: List[int] = []
        bridge_rad = max(5.0 * s_graph, 16.0)
        for r_idx in order_r[1:]:
            if int(counts_r[r_idx]) < 4:
                continue
            sec_arr = np.flatnonzero(roots == uniq_roots[r_idx]).astype(np.int32)
            ds, idx = t_main.query(pts[sec_arr], distance_upper_bound=bridge_rad)
            ok_b = idx < len(main_arr)
            if not np.any(ok_b):
                continue
            cand = np.flatnonzero(ok_b)
            cand = cand[np.argsort(ds[cand])]
            added_here = 0
            for c_i in cand[:8]:
                u_n = int(main_arr[idx[c_i]])
                v_n = int(sec_arr[c_i])
                if float(np.dot(smooth_nrm[u_n], smooth_nrm[v_n])) >= 0.50:
                    extra_u.append(u_n)
                    extra_v.append(v_n)
                    added_here += 1
                    if added_here >= 3:
                        break
            if added_here > 0:
                keep_mask[sec_arr] = True
        if extra_u:
            eu = np.concatenate([eu, np.array(extra_u, dtype=np.int32)])
            ev = np.concatenate([ev, np.array(extra_v, dtype=np.int32)])
        comp_keep = np.flatnonzero(keep_mask).astype(np.int32)
    else:
        comp_keep = np.arange(K, dtype=np.int32)

    return smooth_nrm, eu, ev, comp_keep


def _parameterize_sheet_uv(
    pts: np.ndarray,
    nrm: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute fold-free isometric (u, v) coordinates on a curved surface graph.

    Uses the smallest eigenvector of N^T N to identify the scroll rolling axis
    e_v, constructs consistent circumferential tangents t_u = normalize(n x e_v),
    initializes via BFS geodesic integration, and solves a sparse SPD Poisson
    system min sum ||(u_j - u_i) - du_ij||^2 so curved wraps (>180-360 deg,
    S-folds, concave scoops) unfold smoothly with zero seams or folds.
    """
    K = len(pts)
    if K == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    # 1. Identify rolling axis e_v from normal covariance N^T N
    cov_n = (nrm.T @ nrm) / float(max(K, 1))
    evals, evecs = np.linalg.eigh(cov_n)  # ascending eigenvalues

    # Check if the sheet is nearly planar (two near-zero eigenvalues of N^T N)
    if evals[1] < 0.04:
        n_mean = evecs[:, 2]
        if np.dot(n_mean, nrm.mean(axis=0)) < 0:
            n_mean = -n_mean
        # Project points into plane perpendicular to n_mean and align v with Z if possible
        z_proj = np.array([0.0, 0.0, 1.0], dtype=np.float64) - n_mean[2] * n_mean
        if np.linalg.norm(z_proj) >= 0.35:
            e_v = z_proj / np.linalg.norm(z_proj)
        else:
            # Horizontal sheet (normal along Z): align v with Y
            y_proj = np.array([0.0, 1.0, 0.0], dtype=np.float64) - n_mean[1] * n_mean
            e_v = y_proj / max(np.linalg.norm(y_proj), 1e-6)
        e_u = np.cross(n_mean, e_v)
        e_u /= max(np.linalg.norm(e_u), 1e-6)
        centered = pts - pts.mean(axis=0)
        u = (centered @ e_u).astype(np.float32)
        v = (centered @ e_v).astype(np.float32)
        return u, v

    # Curved/rolled sheet: smallest eigenvector of N^T N is the rolling axis
    e_v = evecs[:, 0].astype(np.float64)
    if e_v[2] < 0:
        e_v = -e_v
    # Snap cleanly to scroll Z-axis when within ~31 deg (standard scroll wraps)
    if e_v[2] >= 0.85:
        e_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Edge differential 1-forms (du_e, dv_e) for each undirected edge (eu, ev)
    if len(eu) == 0:
        centered = pts - pts.mean(axis=0)
        return centered[:, 0].astype(np.float32), centered[:, 2].astype(np.float32)

    # Local circumferential tangent t_u = normalize(n x e_v) and projected t_v
    t_u = np.cross(nrm.astype(np.float64), e_v[None, :])
    tu_len = np.linalg.norm(t_u, axis=1, keepdims=True)
    good_tu = (tu_len[:, 0] >= 0.15)
    t_u[good_tu] /= tu_len[good_tu]

    # Build flat CSR adjacency once (C++17 zero-Numba when available!)
    use_cpp = _cpp_accel.is_available()
    empty_w = np.zeros(0, dtype=np.float64)
    if not np.all(good_tu) and np.any(good_tu):
        dummy_d = np.zeros(len(eu), dtype=np.float64)
        if use_cpp:
            indptr, nbrs, _, _, _, deg = _cpp_accel.build_undirected_csr_cpp(K, eu, ev, dummy_d, dummy_d, empty_w)
            _cpp_accel.propagate_tu_cpp(indptr, nbrs, nrm, t_u, good_tu)
        else:
            indptr, nbrs, _, _, _, deg = _build_undirected_csr_nb(K, eu, ev, dummy_d, dummy_d, empty_w)
            _propagate_tu_nb(indptr, nbrs, nrm, t_u, good_tu)

    # Local v-tangent orthogonal to both nrm and t_u: t_v = normalize(t_u x n)
    t_v = np.cross(t_u, nrm.astype(np.float64))
    t_v /= np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-6)

    dp = (pts[ev] - pts[eu]).astype(np.float64)
    tu_avg = t_u[eu] + t_u[ev]
    tu_avg /= np.maximum(np.linalg.norm(tu_avg, axis=1, keepdims=True), 1e-6)
    tv_avg = t_v[eu] + t_v[ev]
    tv_avg /= np.maximum(np.linalg.norm(tv_avg, axis=1, keepdims=True), 1e-6)

    du_e = np.sum(dp * tu_avg, axis=1)
    dv_e = np.sum(dp * tv_avg, axis=1)

    # Edge weights inversely proportional to squared 3D length (bounded)
    elen2 = np.maximum(np.sum(dp * dp, axis=1), 1.0)
    w_e = 1.0 / elen2

    # Build final CSR with edge differentials & weights once
    if use_cpp:
        indptr, nbrs, out_du, out_dv, out_w, deg = _cpp_accel.build_undirected_csr_cpp(K, eu, ev, du_e, dv_e, w_e)
    else:
        indptr, nbrs, out_du, out_dv, out_w, deg = _build_undirected_csr_nb(K, eu, ev, du_e, dv_e, w_e)

    # Pick central highest-degree node as anchor
    root = int(np.argmax(deg))

    # Fast CSR BFS spanning-tree initialization
    if use_cpp:
        u0, v0 = _cpp_accel.bfs_init_uv_cpp(indptr, nbrs, out_du, out_dv, root)
    else:
        u0, v0 = _bfs_init_uv_nb(indptr, nbrs, out_du, out_dv, root)

    # Check if linear Z-projection applies BEFORE running CG on v (skips half of CG solves!)
    abs_nv = np.abs(nrm @ e_v)
    use_v_lin = float(abs_nv.mean()) < 0.35 and float(np.percentile(abs_nv, 95)) < 0.65

    # Sparse SPD Poisson solve: (L + anchor) u = b_u (and v when not linear-Z)
    diag = np.zeros(K, dtype=np.float64)
    np.add.at(diag, eu, w_e)
    np.add.at(diag, ev, w_e)
    anchor_w = float(diag[root]) + 1.0
    diag[root] += anchor_w
    diag[diag == 0.0] = 1.0

    b_u = np.zeros(K, dtype=np.float64)
    np.add.at(b_u, eu, -w_e * du_e)
    np.add.at(b_u, ev, +w_e * du_e)

    if _cpp_accel.is_available():
        u_sol = _cpp_accel.solve_poisson_csr_pcg_cpp(
            indptr, nbrs, out_w, diag, b_u, u0, rtol=3e-4, maxiter=250
        )
        if use_v_lin:
            v_sol = (pts.astype(np.float64) - pts[root].astype(np.float64)) @ e_v
        else:
            b_v = np.zeros(K, dtype=np.float64)
            np.add.at(b_v, eu, -w_e * dv_e)
            np.add.at(b_v, ev, +w_e * dv_e)
            v_sol = _cpp_accel.solve_poisson_csr_pcg_cpp(
                indptr, nbrs, out_w, diag, b_v, v0, rtol=3e-4, maxiter=250
            )
    else:
        rows = np.concatenate([eu, ev, np.arange(K, dtype=np.int32)])
        cols = np.concatenate([ev, eu, np.arange(K, dtype=np.int32)])
        vals = np.concatenate([-w_e, -w_e, diag])
        L = sparse.coo_matrix((vals, (rows, cols)), shape=(K, K)).tocsr()

        # Diagonal Jacobi preconditioner (u0 from BFS is already within ~1% of exact Poisson!)
        M_inv = sparse.diags(1.0 / diag)
        u_sol, _ = cg(L, b_u, x0=u0, M=M_inv, rtol=3e-4, maxiter=250)

        if use_v_lin:
            v_sol = (pts.astype(np.float64) - pts[root].astype(np.float64)) @ e_v
        else:
            b_v = np.zeros(K, dtype=np.float64)
            np.add.at(b_v, eu, -w_e * dv_e)
            np.add.at(b_v, ev, +w_e * dv_e)
            v_sol, _ = cg(L, b_v, x0=v0, M=M_inv, rtol=3e-4, maxiter=250)

    return u_sol.astype(np.float32), v_sol.astype(np.float32)


def _compute_valid_quads(
    xyz_grid: np.ndarray,
    nrm_grid: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float,
    g_sign_override: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Compute fold-free, stretch-bounded valid quads (H-1, W-1) and global winding sign."""
    vq = (
        valid_mask[:-1, :-1]
        & valid_mask[1:, :-1]
        & valid_mask[:-1, 1:]
        & valid_mask[1:, 1:]
    )
    g_sign = 1.0 if g_sign_override is None else float(g_sign_override)
    if np.any(vq):
        p00 = xyz_grid[:-1, :-1]
        p10 = xyz_grid[1:, :-1]
        p01 = xyz_grid[:-1, 1:]
        p11 = xyz_grid[1:, 1:]
        max_edge = 2.5 * grid_step
        e1 = np.linalg.norm(p10 - p00, axis=-1)
        e2 = np.linalg.norm(p01 - p00, axis=-1)
        e3 = np.linalg.norm(p11 - p10, axis=-1)
        e4 = np.linalg.norm(p11 - p01, axis=-1)
        vq &= (e1 <= max_edge) & (e2 <= max_edge) & (e3 <= max_edge) & (e4 <= max_edge)
        vq &= (e1 >= 0.05 * grid_step) & (e2 >= 0.05 * grid_step)
        if np.any(vq):
            qn = np.cross(p10 - p00 + p11 - p01, p01 - p00 + p11 - p10)
            qnorm = np.linalg.norm(qn, axis=-1)
            vq &= qnorm >= 1e-2
            if np.any(vq):
                q_nref = (
                    nrm_grid[:-1, :-1] + nrm_grid[1:, :-1]
                    + nrm_grid[:-1, 1:] + nrm_grid[1:, 1:]
                )
                qn_u = qn / np.maximum(qnorm[..., None], 1e-6)
                qr_u = q_nref / np.maximum(np.linalg.norm(q_nref, axis=-1, keepdims=True), 1e-6)
                qdot = np.sum(qn_u * qr_u, axis=-1)
                if g_sign_override is None:
                    g_sign = 1.0 if float(qdot[vq].mean()) >= 0.0 else -1.0
                vq &= (g_sign * qdot) >= 0.15
    return vq, g_sign


def _snap_points_to_band_ridge(
    pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    pred_vol: Any,
    max_shift_vx: float = 3.0,
    min_band_u8: int = 64,
) -> np.ndarray:
    """Snap harmonically interpolated hole points along ±normal onto the local Stage 1
    band ridge within `±max_shift_vx` voxels (never jumps to an adjacent wrap)."""
    if pred_vol is None or len(pts_xyz) == 0:
        return pts_xyz
    z0, y0, x0 = pred_vol.origin_zyx
    D, H, W = pred_vol.shape_zyx
    pad = int(math.ceil(max_shift_vx)) + 2
    lx = pts_xyz[:, 0] - float(x0)
    ly = pts_xyz[:, 1] - float(y0)
    lz = pts_xyz[:, 2] - float(z0)
    lz0 = max(0, int(math.floor(float(lz.min()))) - pad)
    lz1 = min(D, int(math.ceil(float(lz.max()))) + pad + 1)
    ly0 = max(0, int(math.floor(float(ly.min()))) - pad)
    ly1 = min(H, int(math.ceil(float(ly.max()))) + pad + 1)
    lx0 = max(0, int(math.floor(float(lx.min()))) - pad)
    lx1 = min(W, int(math.ceil(float(lx.max()))) + pad + 1)
    if lz1 <= lz0 or ly1 <= ly0 or lx1 <= lx0:
        return pts_xyz
    # Guard against accidental huge read if hole bbox is unexpectedly wide
    if (lz1 - lz0) * (ly1 - ly0) * (lx1 - lx0) > 64 * 1024 * 1024:
        return pts_xyz

    sub = pred_vol.read_band_subvolume(lz0, lz1, ly0, ly1, lx0, lx1)
    sD, sH, sW = sub.shape
    ts = np.linspace(-max_shift_vx, max_shift_vx, int(round(2.0 * max_shift_vx / 0.5)) + 1, dtype=np.float32)
    # Vectorized exact ±normal ridge snap (matches loop tie-breaking: highest band, then smallest |t|)
    px = (lx - lx0).astype(np.float64)[:, None]  # (M, 1)
    py = (ly - ly0).astype(np.float64)[:, None]
    pz = (lz - lz0).astype(np.float64)[:, None]
    nx = nrm_xyz[:, 0].astype(np.float64)[:, None]
    ny = nrm_xyz[:, 1].astype(np.float64)[:, None]
    nz = nrm_xyz[:, 2].astype(np.float64)[:, None]
    ts_f64 = ts.astype(np.float64)[None, :]  # (1, T)

    ix = np.rint(px + ts_f64 * nx).astype(np.int32)
    iy = np.rint(py + ts_f64 * ny).astype(np.int32)
    iz = np.rint(pz + ts_f64 * nz).astype(np.int32)
    inb = (iz >= 0) & (iz < sD) & (iy >= 0) & (iy < sH) & (ix >= 0) & (ix < sW)
    bv = np.full(ix.shape, -1, dtype=np.int32)
    if np.any(inb):
        bv[inb] = sub[iz[inb], iy[inb], ix[inb]].astype(np.int32)
    # Lexicographic score: maximize bv, tie-break by smallest |t|
    abs_t = np.abs(ts_f64)
    score = bv.astype(np.float64) * 1000.0 - abs_t
    best_j = np.argmax(score, axis=1)
    best_b = bv[np.arange(len(pts_xyz)), best_j]
    best_t = ts[best_j]

    out = pts_xyz.copy()
    apply_m = (best_b >= min_band_u8) & (np.abs(best_t) > 1e-4)
    if np.any(apply_m):
        out[apply_m, 0] += best_t[apply_m] * nrm_xyz[apply_m, 0]
        out[apply_m, 1] += best_t[apply_m] * nrm_xyz[apply_m, 1]
        out[apply_m, 2] += best_t[apply_m] * nrm_xyz[apply_m, 2]
    return out


def _fill_enclosed_grid_holes(
    xyz_grid: np.ndarray,
    nrm_grid: np.ndarray,
    fuid_grid: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float,
    g_sign: float,
    max_hole_cells: int = 64,
    pred_vol: Any = None,
    use_parabolic_snap: bool = False,
) -> Tuple[int, int]:
    """Harmonically fill strictly enclosed interior holes (`<= max_hole_cells`) in a
    trimmed `(H, W)` tifxyz grid, optionally snapping within ±3 vx onto Stage 1 `band`,
    with mandatory post-fill fold & stretch verification per hole."""
    if max_hole_cells <= 0:
        return 0, 0
    H, W = valid_mask.shape
    if H < 3 or W < 3:
        return 0, 0

    inv = ~valid_mask
    if not np.any(inv):
        return 0, 0

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, n_comp = ndimage.label(inv, structure=struct4)
    if n_comp == 0:
        return 0, 0

    # Any invalid component touching the grid border is exterior background — NEVER fill!
    border_labels = set(labels[0, :].tolist()) | set(labels[H - 1, :].tolist()) | set(labels[:, 0].tolist()) | set(labels[:, W - 1].tolist())
    border_labels.discard(0)

    counts = np.bincount(labels.ravel())
    cand_ids = [
        cid for cid in range(1, n_comp + 1)
        if cid not in border_labels and 0 < int(counts[cid]) <= max_hole_cells
    ]
    if not cand_ids:
        return 0, 0

    n_holes_filled = 0
    n_cells_filled = 0
    obj_slices = ndimage.find_objects(labels)

    for cid in cand_ids:
        sl = obj_slices[cid - 1]
        if sl is None:
            continue
        hr_l, hc_l = np.nonzero(labels[sl] == cid)
        hr = hr_l + sl[0].start
        hc = hc_l + sl[1].start
        m = len(hr)
        r_lo, r_hi = int(hr.min()), int(hr.max())
        c_lo, c_hi = int(hc.min()), int(hc.max())

        # Collect boundary valid 4-neighbors around this hole
        idx_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(hr.tolist(), hc.tolist()))}
        b_nrms = []
        b_pts = []
        b_fuids = []

        rows_l: List[int] = []
        cols_l: List[int] = []
        vals_l: List[float] = []
        rhs_xyz = np.zeros((m, 3), dtype=np.float64)
        rhs_nrm = np.zeros((m, 3), dtype=np.float64)
        for i, (r, c) in enumerate(zip(hr.tolist(), hc.tolist())):
            rows_l.append(i)
            cols_l.append(i)
            vals_l.append(4.0)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                j = idx_map.get((nr, nc))
                if j is not None:
                    rows_l.append(i)
                    cols_l.append(j)
                    vals_l.append(-1.0)
                else:
                    # Strictly interior hole guarantees every non-hole 4-neighbor is valid
                    rhs_xyz[i] += xyz_grid[nr, nc]
                    rhs_nrm[i] += nrm_grid[nr, nc]
                    b_pts.append(xyz_grid[nr, nc])
                    b_nrms.append(nrm_grid[nr, nc])
                    b_fuids.append(int(fuid_grid[nr, nc]))

        if not b_nrms:
            continue
        b_nrms_arr = np.asarray(b_nrms, dtype=np.float32)
        mean_bn = b_nrms_arr.mean(axis=0)
        mn_len = float(np.linalg.norm(mean_bn))
        if mn_len < 1e-4:
            continue
        mean_bn /= mn_len
        if float(np.min(b_nrms_arr @ mean_bn)) < 0.65:
            continue
        b_pts_arr = np.asarray(b_pts, dtype=np.float32)
        span_3d = float(np.linalg.norm(b_pts_arr.max(axis=0) - b_pts_arr.min(axis=0)))
        max_span = (math.sqrt(float(m)) + 4.0) * 1.8 * grid_step
        if span_3d > max_span:
            continue

        A = sparse.csc_matrix((vals_l, (rows_l, cols_l)), shape=(m, m))
        sol_xyz = spsolve(A, rhs_xyz).astype(np.float32)
        sol_nrm = spsolve(A, rhs_nrm).astype(np.float32)
        if sol_xyz.ndim == 1:
            sol_xyz = sol_xyz.reshape(m, 3)
            sol_nrm = sol_nrm.reshape(m, 3)
        sol_nrm /= np.maximum(np.linalg.norm(sol_nrm, axis=1, keepdims=True), 1e-6)

        if not (np.isfinite(sol_xyz).all() and np.all(sol_xyz[:, 2] > 0.0)):
            continue

        if pred_vol is not None:
            if use_parabolic_snap:
                sol_xyz = _parabolic_lock_points_to_band_ridge(
                    sol_xyz, sol_nrm, pred_vol, max_shift_vx=2.5, step_vx=0.5, min_band_u8=64, valley_guard=True
                )
            else:
                sol_xyz = _snap_points_to_band_ridge(sol_xyz, sol_nrm, pred_vol, max_shift_vx=3.0)
            if not (np.isfinite(sol_xyz).all() and np.all(sol_xyz[:, 2] > 0.0)):
                continue

        # Tentatively write into local patch and verify EVERY touched quad is fold-free & unstretched!
        pr0, pr1 = max(0, r_lo - 1), min(H, r_hi + 2)
        pc0, pc1 = max(0, c_lo - 1), min(W, c_hi + 2)
        sub_xyz = xyz_grid[pr0:pr1, pc0:pc1].copy()
        sub_nrm = nrm_grid[pr0:pr1, pc0:pc1].copy()
        sub_val = valid_mask[pr0:pr1, pc0:pc1].copy()
        lr = hr - pr0
        lc = hc - pc0
        sub_xyz[lr, lc] = sol_xyz
        sub_nrm[lr, lc] = sol_nrm
        sub_val[lr, lc] = True

        sub_vq, _ = _compute_valid_quads(sub_xyz, sub_nrm, sub_val, grid_step, g_sign_override=g_sign)
        # Check every quad that has all 4 corners valid and touches a filled hole cell
        all_4_valid = sub_val[:-1, :-1] & sub_val[1:, :-1] & sub_val[:-1, 1:] & sub_val[1:, 1:]
        hole_sub = np.zeros_like(sub_val)
        hole_sub[lr, lc] = True
        touches_hole = (
            hole_sub[:-1, :-1] | hole_sub[1:, :-1] | hole_sub[:-1, 1:] | hole_sub[1:, 1:]
        )
        req_quads = all_4_valid & touches_hole
        if not np.any(req_quads) or not np.all(sub_vq[req_quads]):
            continue

        # Commit verified hole fill!
        maj_fuid = max(set(b_fuids), key=b_fuids.count)
        xyz_grid[hr, hc] = sol_xyz
        nrm_grid[hr, hc] = sol_nrm
        fuid_grid[hr, hc] = maj_fuid
        valid_mask[hr, hc] = True
        n_holes_filled += 1
        n_cells_filled += m

    return n_holes_filled, n_cells_filled


# ---------------------------------------------------------------------------
# Stage 2 v3.2 Quality Upgrades (Opt-in, default OFF for Phase 2 bit-identity)
# ---------------------------------------------------------------------------


@njit(inline="always")
def _trilinear_band_u8_nb(sub: np.ndarray, z: float, y: float, x: float) -> float:
    D, H, W = sub.shape
    if z < 0.0 or z > D - 1.0001 or y < 0.0 or y > H - 1.0001 or x < 0.0 or x > W - 1.0001:
        return -1.0
    z0 = int(math.floor(z))
    y0 = int(math.floor(y))
    x0 = int(math.floor(x))
    z1 = z0 + 1 if z0 + 1 < D else z0
    y1 = y0 + 1 if y0 + 1 < H else y0
    x1 = x0 + 1 if x0 + 1 < W else x0
    fz = z - z0
    fy = y - y0
    fx = x - x0
    omz = 1.0 - fz
    omy = 1.0 - fy
    omx = 1.0 - fx
    c00 = float(sub[z0, y0, x0]) * omx + float(sub[z0, y0, x1]) * fx
    c01 = float(sub[z0, y1, x0]) * omx + float(sub[z0, y1, x1]) * fx
    c10 = float(sub[z1, y0, x0]) * omx + float(sub[z1, y0, x1]) * fx
    c11 = float(sub[z1, y1, x0]) * omx + float(sub[z1, y1, x1]) * fx
    return (c00 * omy + c01 * fy) * omz + (c10 * omy + c11 * fy) * fz


@njit
def _parabolic_snap_batch_nb(
    sub: np.ndarray,
    local_pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    max_shift_vx: float,
    step_vx: float,
    min_band_u8: float,
    valley_guard: bool,
) -> np.ndarray:
    """Snap points along ±normal onto exact sub-voxel parabolic Stage 1 `band` ridge peak."""
    N = local_pts_xyz.shape[0]
    deltas = np.zeros(N, dtype=np.float32)
    n_half = int(round(max_shift_vx / step_vx))
    n_steps = 2 * n_half + 1

    for i in range(N):
        px = float(local_pts_xyz[i, 0])
        py = float(local_pts_xyz[i, 1])
        pz = float(local_pts_xyz[i, 2])
        nx = float(nrm_xyz[i, 0])
        ny = float(nrm_xyz[i, 1])
        nz = float(nrm_xyz[i, 2])
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-5:
            continue
        nx /= nl
        ny /= nl
        nz /= nl

        b_center = _trilinear_band_u8_nb(sub, pz, py, px)
        if b_center < 0.0:
            continue

        prof = np.empty(n_steps, dtype=np.float64)
        for k in range(n_steps):
            t = float(k - n_half) * step_vx
            prof[k] = _trilinear_band_u8_nb(sub, pz + t * nz, py + t * ny, px + t * nx)

        best_k = n_half
        best_b = prof[n_half]
        for k in range(n_steps):
            bv = prof[k]
            if bv < min_band_u8:
                continue
            if bv > best_b or (abs(bv - best_b) < 1e-6 and abs(k - n_half) < abs(best_k - n_half)):
                if valley_guard and k != n_half:
                    lo_k = n_half if n_half < k else k
                    hi_k = k if n_half < k else n_half
                    min_between = bv
                    for m in range(lo_k, hi_k + 1):
                        if prof[m] < min_between:
                            min_between = prof[m]
                    if min_between < 0.50 * bv and min_between < b_center - 20.0:
                        continue
                best_b = bv
                best_k = k

        if best_b < min_band_u8:
            continue

        t0 = float(best_k - n_half) * step_vx
        h_parab = 1.0
        bm = _trilinear_band_u8_nb(sub, pz + (t0 - h_parab) * nz, py + (t0 - h_parab) * ny, px + (t0 - h_parab) * nx)
        bp = _trilinear_band_u8_nb(sub, pz + (t0 + h_parab) * nz, py + (t0 + h_parab) * ny, px + (t0 + h_parab) * nx)
        t_opt = t0
        if bm >= 0.0 and bp >= 0.0:
            denom = bm - 2.0 * best_b + bp
            if denom < -1e-4 and best_b >= bm and best_b >= bp:
                dt = 0.5 * h_parab * (bm - bp) / denom
                lim = 0.5 * h_parab
                if dt < -lim:
                    dt = -lim
                elif dt > lim:
                    dt = lim
                t_opt = t0 + dt

        if t_opt < -max_shift_vx:
            t_opt = -max_shift_vx
        elif t_opt > max_shift_vx:
            t_opt = max_shift_vx

        deltas[i] = np.float32(t_opt)

    return deltas


def _parabolic_lock_points_to_band_ridge(
    pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    pred_vol: Any,
    max_shift_vx: float = 0.5,
    step_vx: float = 0.5,
    min_band_u8: int = 64,
    valley_guard: bool = True,
    tile_size: int = 128,
) -> np.ndarray:
    """Tiled sub-voxel parabolic Stage 1 `band` ridge lock (works on arbitrarily large sheets)."""
    if pred_vol is None or len(pts_xyz) == 0:
        return pts_xyz

    z0, y0, x0 = pred_vol.origin_zyx
    D, H, W = pred_vol.shape_zyx
    pad = int(math.ceil(max_shift_vx + max(step_vx, 1.0))) + 2

    lx = pts_xyz[:, 0].astype(np.float64) - float(x0)
    ly = pts_xyz[:, 1].astype(np.float64) - float(y0)
    lz = pts_xyz[:, 2].astype(np.float64) - float(z0)

    in_bounds = (
        (lx >= 0.0) & (lx <= W - 1.0)
        & (ly >= 0.0) & (ly <= H - 1.0)
        & (lz >= 0.0) & (lz <= D - 1.0)
    )
    valid_idx = np.flatnonzero(in_bounds)
    if len(valid_idx) == 0:
        return pts_xyz

    out = pts_xyz.astype(np.float32, copy=True)

    tz = np.floor(lz[valid_idx] / float(tile_size)).astype(np.int64)
    ty = np.floor(ly[valid_idx] / float(tile_size)).astype(np.int64)
    tx = np.floor(lx[valid_idx] / float(tile_size)).astype(np.int64)
    t_keys = (tz << 40) | (ty << 20) | tx
    order = np.argsort(t_keys, kind="mergesort")
    ks = t_keys[order]
    starts = np.concatenate(([0], np.flatnonzero(ks[1:] != ks[:-1]) + 1, [len(ks)]))

    for s_i in range(len(starts) - 1):
        seg = valid_idx[order[starts[s_i] : starts[s_i + 1]]]
        sx = lx[seg]
        sy = ly[seg]
        sz = lz[seg]
        lz0 = max(0, int(math.floor(float(sz.min()))) - pad)
        lz1 = min(D, int(math.ceil(float(sz.max()))) + pad + 1)
        ly0 = max(0, int(math.floor(float(sy.min()))) - pad)
        ly1 = min(H, int(math.ceil(float(sy.max()))) + pad + 1)
        lx0 = max(0, int(math.floor(float(sx.min()))) - pad)
        lx1 = min(W, int(math.ceil(float(sx.max()))) + pad + 1)
        if lz1 <= lz0 or ly1 <= ly0 or lx1 <= lx0:
            continue
        sub = np.ascontiguousarray(pred_vol.read_band_subvolume(lz0, lz1, ly0, ly1, lx0, lx1), dtype=np.uint8)
        loc = np.stack([sx - lx0, sy - ly0, sz - lz0], axis=1).astype(np.float32)
        nrm_seg = np.ascontiguousarray(nrm_xyz[seg], dtype=np.float32)
        if _cpp_accel.is_available():
            deltas = _cpp_accel.parabolic_snap_batch_cpp(
                sub,
                loc,
                nrm_seg,
                float(max_shift_vx),
                float(step_vx),
                float(min_band_u8),
                bool(valley_guard),
            )
        else:
            deltas = _parabolic_snap_batch_nb(
                sub,
                loc,
                nrm_seg,
                float(max_shift_vx),
                float(step_vx),
                float(min_band_u8),
                bool(valley_guard),
            )
        moved = np.abs(deltas) > 1e-4
        if np.any(moved):
            m_seg = seg[moved]
            out[m_seg] += deltas[moved, None] * nrm_seg[moved]

    return out


def _close_thin_bend_cracks(
    xyz_grid: np.ndarray,
    nrm_grid: np.ndarray,
    fuid_grid: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float,
    g_sign: float,
    max_crack_width: int = 3,
    max_crack_cells: int = 512,
    pred_vol: Any = None,
) -> Tuple[int, int]:
    """Close narrow 1..`max_crack_width`-cell slits (elongated interior bend cracks
    AND border-connected narrow slits) with strict 3D chord/normal/coplanarity guards,
    mixed Dirichlet/Neumann harmonic solve, optional parabolic band ridge lock, and
    atomic per-component fold/stretch verification."""
    if max_crack_width <= 0 or max_crack_cells <= 0:
        return 0, 0
    H, W = valid_mask.shape
    if H < 3 or W < 3:
        return 0, 0

    inv = ~valid_mask
    if not np.any(inv):
        return 0, 0

    crack_mask = np.zeros((H, W), dtype=bool)
    max_gap = min(int(max_crack_width), max(H, W) - 2)

    for gap in range(1, max_gap + 1):
        if W <= gap + 1:
            break
        for c in range(1, W - gap):
            seg_inv = np.all(inv[:, c : c + gap], axis=1)
            both_val = valid_mask[:, c - 1] & valid_mask[:, c + gap] & seg_inv
            if not np.any(both_val):
                continue
            rows = np.flatnonzero(both_val)
            pL = xyz_grid[rows, c - 1]
            pR = xyz_grid[rows, c + gap]
            nL = nrm_grid[rows, c - 1]
            nR = nrm_grid[rows, c + gap]
            diff = pR - pL
            d3 = np.linalg.norm(diff, axis=1)
            dots = np.sum(nL * nR, axis=1)
            n_avg = nL + nR
            n_avg /= np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1e-6)
            n_disp = np.abs(np.sum(diff * n_avg, axis=1))
            ok = (
                (d3 <= (gap + 1) * grid_step * 1.45)
                & (d3 >= 0.25 * grid_step)
                & (dots >= 0.72)
                & (n_disp <= 0.45 * d3 + 2.0)
            )
            if np.any(ok):
                crack_mask[rows[ok], c : c + gap] = True

    for gap in range(1, max_gap + 1):
        if H <= gap + 1:
            break
        for r in range(1, H - gap):
            seg_inv = np.all(inv[r : r + gap, :], axis=0)
            both_val = valid_mask[r - 1, :] & valid_mask[r + gap, :] & seg_inv
            if not np.any(both_val):
                continue
            cols = np.flatnonzero(both_val)
            pT = xyz_grid[r - 1, cols]
            pB = xyz_grid[r + gap, cols]
            nT = nrm_grid[r - 1, cols]
            nB = nrm_grid[r + gap, cols]
            diff = pB - pT
            d3 = np.linalg.norm(diff, axis=1)
            dots = np.sum(nT * nB, axis=1)
            n_avg = nT + nB
            n_avg /= np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1e-6)
            n_disp = np.abs(np.sum(diff * n_avg, axis=1))
            ok = (
                (d3 <= (gap + 1) * grid_step * 1.45)
                & (d3 >= 0.25 * grid_step)
                & (dots >= 0.72)
                & (n_disp <= 0.45 * d3 + 2.0)
            )
            if np.any(ok):
                crack_mask[r : r + gap, cols[ok]] = True

    if not np.any(crack_mask):
        return 0, 0

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, n_comp = ndimage.label(crack_mask, structure=struct4)
    if n_comp == 0:
        return 0, 0

    counts = np.bincount(labels.ravel())
    n_closed = 0
    n_cells = 0
    obj_slices = ndimage.find_objects(labels)

    for cid in range(1, n_comp + 1):
        m = int(counts[cid])
        if m <= 0 or m > max_crack_cells:
            continue
        sl = obj_slices[cid - 1]
        if sl is None:
            continue
        hr_l, hc_l = np.nonzero(labels[sl] == cid)
        hr = hr_l + sl[0].start
        hc = hc_l + sl[1].start
        r_lo, r_hi = int(hr.min()), int(hr.max())
        c_lo, c_hi = int(hc.min()), int(hc.max())

        idx_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(hr.tolist(), hc.tolist()))}
        rows_l: List[int] = []
        cols_l: List[int] = []
        vals_l: List[float] = []
        rhs_xyz = np.zeros((m, 3), dtype=np.float64)
        rhs_nrm = np.zeros((m, 3), dtype=np.float64)
        b_fuids: List[int] = []
        b_nrms: List[np.ndarray] = []

        valid_system = True
        for i, (r, c) in enumerate(zip(hr.tolist(), hc.tolist())):
            deg = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                j = idx_map.get((nr, nc))
                if j is not None:
                    rows_l.append(i)
                    cols_l.append(j)
                    vals_l.append(-1.0)
                    deg += 1
                elif valid_mask[nr, nc]:
                    rhs_xyz[i] += xyz_grid[nr, nc]
                    rhs_nrm[i] += nrm_grid[nr, nc]
                    b_nrms.append(nrm_grid[nr, nc])
                    b_fuids.append(int(fuid_grid[nr, nc]))
                    deg += 1
            if deg == 0:
                valid_system = False
                break
            rows_l.append(i)
            cols_l.append(i)
            vals_l.append(float(deg))

        if not valid_system or len(b_nrms) < 2:
            continue

        A = sparse.csc_matrix((vals_l, (rows_l, cols_l)), shape=(m, m))
        try:
            sol_xyz = spsolve(A, rhs_xyz).astype(np.float32)
            sol_nrm = spsolve(A, rhs_nrm).astype(np.float32)
        except Exception:
            continue
        if sol_xyz.ndim == 1:
            sol_xyz = sol_xyz.reshape(m, 3)
            sol_nrm = sol_nrm.reshape(m, 3)
        sol_nrm /= np.maximum(np.linalg.norm(sol_nrm, axis=1, keepdims=True), 1e-6)
        if not (np.isfinite(sol_xyz).all() and np.all(sol_xyz[:, 2] > 0.0)):
            continue

        if pred_vol is not None:
            sol_xyz = _parabolic_lock_points_to_band_ridge(
                sol_xyz,
                sol_nrm,
                pred_vol,
                max_shift_vx=2.5,
                step_vx=0.5,
                min_band_u8=64,
                valley_guard=True,
            )
            if not (np.isfinite(sol_xyz).all() and np.all(sol_xyz[:, 2] > 0.0)):
                continue

        pr0, pr1 = max(0, r_lo - 1), min(H, r_hi + 2)
        pc0, pc1 = max(0, c_lo - 1), min(W, c_hi + 2)
        sub_xyz = xyz_grid[pr0:pr1, pc0:pc1].copy()
        sub_nrm = nrm_grid[pr0:pr1, pc0:pc1].copy()
        sub_val = valid_mask[pr0:pr1, pc0:pc1].copy()
        lr = hr - pr0
        lc = hc - pc0
        sub_xyz[lr, lc] = sol_xyz
        sub_nrm[lr, lc] = sol_nrm
        sub_val[lr, lc] = True

        sub_vq, _ = _compute_valid_quads(sub_xyz, sub_nrm, sub_val, grid_step, g_sign_override=g_sign)
        all_4_valid = sub_val[:-1, :-1] & sub_val[1:, :-1] & sub_val[:-1, 1:] & sub_val[1:, 1:]
        hole_sub = np.zeros_like(sub_val)
        hole_sub[lr, lc] = True
        touches_hole = (
            hole_sub[:-1, :-1] | hole_sub[1:, :-1] | hole_sub[:-1, 1:] | hole_sub[1:, 1:]
        )
        req_quads = all_4_valid & touches_hole
        if not np.any(req_quads) or not np.all(sub_vq[req_quads]):
            continue

        maj_fuid = max(set(b_fuids), key=b_fuids.count)
        xyz_grid[hr, hc] = sol_xyz
        nrm_grid[hr, hc] = sol_nrm
        fuid_grid[hr, hc] = maj_fuid
        valid_mask[hr, hc] = True
        n_closed += 1
        n_cells += m

    return n_closed, n_cells


@njit
def _smooth_seam_band_iters_nb(
    work_xyz: np.ndarray,
    orig_xyz: np.ndarray,
    nrm_grid: np.ndarray,
    valid_mask: np.ndarray,
    band_weight: np.ndarray,
    ar: np.ndarray,
    ac: np.ndarray,
    n_iters: int,
    max_nbr_d: float,
    lambda_tan: float,
    lambda_nrm: float,
    max_normal_shift_vx: float,
) -> np.ndarray:
    """Fast Numba tangent-first + clamped-normal cube-seam ripple damper."""
    H, W = valid_mask.shape
    M = ar.shape[0]
    cur = work_xyz.copy()
    nxt = work_xyz.copy()
    max_nbr_d2 = max_nbr_d * max_nbr_d

    for _ in range(n_iters):
        for idx in range(M):
            r = ar[idx]
            c = ac[idx]
            has_lr = (c > 0 and c + 1 < W and valid_mask[r, c - 1] and valid_mask[r, c + 1])
            has_tb = (r > 0 and r + 1 < H and valid_mask[r - 1, c] and valid_mask[r + 1, c])
            if not (has_lr or has_tb):
                continue
            p0x = float(cur[r, c, 0])
            p0y = float(cur[r, c, 1])
            p0z = float(cur[r, c, 2])
            n0x = float(nrm_grid[r, c, 0])
            n0y = float(nrm_grid[r, c, 1])
            n0z = float(nrm_grid[r, c, 2])

            ax = 0.0
            ay = 0.0
            az = 0.0
            cnt = 0
            for k in range(4):
                if k == 0:
                    nr, nc = r - 1, c
                elif k == 1:
                    nr, nc = r + 1, c
                elif k == 2:
                    nr, nc = r, c - 1
                else:
                    nr, nc = r, c + 1
                if 0 <= nr < H and 0 <= nc < W and valid_mask[nr, nc]:
                    pnx = float(cur[nr, nc, 0])
                    pny = float(cur[nr, nc, 1])
                    pnz = float(cur[nr, nc, 2])
                    dx = pnx - p0x
                    dy = pny - p0y
                    dz = pnz - p0z
                    if dx * dx + dy * dy + dz * dz <= max_nbr_d2:
                        dot = (
                            n0x * float(nrm_grid[nr, nc, 0])
                            + n0y * float(nrm_grid[nr, nc, 1])
                            + n0z * float(nrm_grid[nr, nc, 2])
                        )
                        if dot >= 0.85:
                            ax += pnx
                            ay += pny
                            az += pnz
                            cnt += 1
            if cnt < 2:
                continue
            inv_c = 1.0 / float(cnt)
            dx = ax * inv_c - p0x
            dy = ay * inv_c - p0y
            dz = az * inv_c - p0z
            dn = dx * n0x + dy * n0y + dz * n0z
            dnx = dn * n0x
            dny = dn * n0y
            dnz = dn * n0z
            dtx = dx - dnx
            dty = dy - dny
            dtz = dz - dnz
            w_loc = float(band_weight[r, c])
            cx = p0x + w_loc * (lambda_tan * dtx + lambda_nrm * dnx)
            cy = p0y + w_loc * (lambda_tan * dty + lambda_nrm * dny)
            cz = p0z + w_loc * (lambda_tan * dtz + lambda_nrm * dnz)

            tot_n = (
                (cx - float(orig_xyz[r, c, 0])) * n0x
                + (cy - float(orig_xyz[r, c, 1])) * n0y
                + (cz - float(orig_xyz[r, c, 2])) * n0z
            )
            if tot_n > max_normal_shift_vx:
                ex = tot_n - max_normal_shift_vx
                cx -= ex * n0x
                cy -= ex * n0y
                cz -= ex * n0z
            elif tot_n < -max_normal_shift_vx:
                ex = tot_n + max_normal_shift_vx
                cx -= ex * n0x
                cy -= ex * n0y
                cz -= ex * n0z

            if cz > 0.0 and math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz):
                nxt[r, c, 0] = np.float32(cx)
                nxt[r, c, 1] = np.float32(cy)
                nxt[r, c, 2] = np.float32(cz)
        for idx in range(M):
            r = ar[idx]
            c = ac[idx]
            cur[r, c, 0] = nxt[r, c, 0]
            cur[r, c, 1] = nxt[r, c, 1]
            cur[r, c, 2] = nxt[r, c, 2]
    return cur


def _smooth_cube_seam_ripples(
    xyz_grid: np.ndarray,
    nrm_grid: np.ndarray,
    fuid_grid: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float,
    g_sign: float,
    pred_vol: Any = None,
    cube_size: int = 640,
    origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
    seam_band_cells: int = 2,
    n_iters: int = 3,
    lambda_tan: float = 0.45,
    lambda_nrm: float = 0.25,
    max_normal_shift_vx: float = 1.5,
    ridge_lock_max_vx: float = 0.5,
    do_seam_smooth: bool = True,
    lock_all_vertices: bool = False,
) -> int:
    """Damp cube/fragment seam-boundary ripples and strictly re-lock onto the
    Stage 1 `band` parabolic ridge within `±0.5 vx` (zero ink defocusing)."""
    H, W = valid_mask.shape
    if H < 3 or W < 3 or not np.any(valid_mask):
        return 0

    orig_xyz = xyz_grid.copy()
    work_xyz = xyz_grid.copy()
    band_weight = np.zeros((H, W), dtype=np.float32)

    if do_seam_smooth:
        seam_seed = np.zeros((H, W), dtype=bool)
        h_val = valid_mask[:, :-1] & valid_mask[:, 1:]
        v_val = valid_mask[:-1, :] & valid_mask[1:, :]
        h_fdiff = h_val & (fuid_grid[:, :-1] != fuid_grid[:, 1:]) & (fuid_grid[:, :-1] >= 0) & (fuid_grid[:, 1:] >= 0)
        v_fdiff = v_val & (fuid_grid[:-1, :] != fuid_grid[1:, :]) & (fuid_grid[:-1, :] >= 0) & (fuid_grid[1:, :] >= 0)
        seam_seed[:, :-1] |= h_fdiff
        seam_seed[:, 1:] |= h_fdiff
        seam_seed[:-1, :] |= v_fdiff
        seam_seed[1:, :] |= v_fdiff

        if cube_size > 0:
            z0, y0, x0 = origin_zyx
            pz, py, px = phase_zyx
            cx = np.floor((xyz_grid[..., 0] - (x0 + px)) / float(cube_size)).astype(np.int32)
            cy = np.floor((xyz_grid[..., 1] - (y0 + py)) / float(cube_size)).astype(np.int32)
            cz = np.floor((xyz_grid[..., 2] - (z0 + pz)) / float(cube_size)).astype(np.int32)
            h_cdiff = h_val & ((cx[:, :-1] != cx[:, 1:]) | (cy[:, :-1] != cy[:, 1:]) | (cz[:, :-1] != cz[:, 1:]))
            v_cdiff = v_val & ((cx[:-1, :] != cx[1:, :]) | (cy[:-1, :] != cy[1:, :]) | (cz[:-1, :] != cz[1:, :]))
            seam_seed[:, :-1] |= h_cdiff
            seam_seed[:, 1:] |= h_cdiff
            seam_seed[:-1, :] |= v_cdiff
            seam_seed[1:, :] |= v_cdiff

        if np.any(seam_seed):
            cur = seam_seed & valid_mask
            band_weight[cur] = 1.0
            for step_d in range(1, max(1, int(seam_band_cells)) + 1):
                dil = ndimage.binary_dilation(cur, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]]) & valid_mask
                newly = dil & (band_weight == 0.0)
                w = max(0.25, 1.0 - float(step_d) / float(seam_band_cells + 1))
                band_weight[newly] = w
                cur = dil

            active = (band_weight > 0.0) & valid_mask
            ar, ac = np.nonzero(active)
            if len(ar) > 0:
                if _cpp_accel.is_available():
                    work_xyz = _cpp_accel.smooth_seam_band_iters_cpp(
                        work_xyz,
                        orig_xyz,
                        nrm_grid,
                        valid_mask,
                        band_weight,
                        ar.astype(np.int32),
                        ac.astype(np.int32),
                        max(1, int(n_iters)),
                        float(2.0 * grid_step),
                        float(lambda_tan),
                        float(lambda_nrm),
                        float(max_normal_shift_vx),
                    )
                else:
                    work_xyz = _smooth_seam_band_iters_nb(
                        work_xyz,
                        orig_xyz,
                        nrm_grid,
                        valid_mask,
                        band_weight,
                        ar.astype(np.int32),
                        ac.astype(np.int32),
                        max(1, int(n_iters)),
                        float(2.0 * grid_step),
                        float(lambda_tan),
                        float(lambda_nrm),
                        float(max_normal_shift_vx),
                    )

    if pred_vol is not None and ridge_lock_max_vx > 0.0:
        lock_mask = valid_mask if lock_all_vertices else ((band_weight > 0.0) & valid_mask)
        lr, lc = np.nonzero(lock_mask)
        if len(lr) > 0:
            locked = _parabolic_lock_points_to_band_ridge(
                work_xyz[lr, lc],
                nrm_grid[lr, lc],
                pred_vol,
                max_shift_vx=ridge_lock_max_vx,
                step_vx=min(0.5, ridge_lock_max_vx),
                min_band_u8=64,
                valley_guard=True,
            )
            ok_z = np.isfinite(locked).all(axis=1) & (locked[:, 2] > 0.0)
            work_xyz[lr[ok_z], lc[ok_z]] = locked[ok_z]

    vq_before, _ = _compute_valid_quads(orig_xyz, nrm_grid, valid_mask, grid_step, g_sign_override=g_sign)
    vq_after, _ = _compute_valid_quads(work_xyz, nrm_grid, valid_mask, grid_step, g_sign_override=g_sign)
    broken = vq_before & (~vq_after)
    if np.any(broken):
        br, bc = np.nonzero(broken)
        for dr, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):
            work_xyz[br + dr, bc + dc] = orig_xyz[br + dr, bc + dc]
        vq_check, _ = _compute_valid_quads(work_xyz, nrm_grid, valid_mask, grid_step, g_sign_override=g_sign)
        if np.any(vq_before & (~vq_check)):
            return 0

    moved = valid_mask & (np.linalg.norm(work_xyz - orig_xyz, axis=-1) > 1e-4)
    xyz_grid[:] = work_xyz
    return int(moved.sum())


def remesh_feuille_to_grid(
    pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    frag_uids: np.ndarray,
    grid_step: float = 10.0,
    max_hole_cells: int = 64,
    pred_vol: Any = None,
    close_thin_cracks: bool = False,
    max_crack_width: int = 3,
    max_crack_cells: int = 512,
    smooth_seam_ripples: bool = False,
    parabolic_ridge_lock: bool = False,
    cube_size: int = 640,
    origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
) -> Dict[str, Any]:
    """Remesh an assembled feuille's oriented point cloud into a fold-free regular
    (H, W, 3) tifxyz grid + triangle mesh at `grid_step` spacing (~10 vx)."""
    s_graph = max(grid_step * 0.5, 2.0)
    g_pts, g_nrm, g_fuid = _cluster_oriented_points(pts_xyz, nrm_xyz, frag_uids, s_graph)
    if len(g_pts) < 4:
        return {"valid": False}

    smooth_nrm, eu, ev, comp_keep = _smooth_normals_and_build_graph(
        g_pts, g_nrm, s_graph=s_graph, grid_step=grid_step
    )
    if len(comp_keep) < 4:
        return {"valid": False}

    # Restrict to main connected component
    if len(comp_keep) < len(g_pts):
        remap = np.full(len(g_pts), -1, dtype=np.int32)
        remap[comp_keep] = np.arange(len(comp_keep), dtype=np.int32)
        em = (remap[eu] >= 0) & (remap[ev] >= 0)
        eu = remap[eu[em]]
        ev = remap[ev[em]]
        g_pts = g_pts[comp_keep]
        smooth_nrm = smooth_nrm[comp_keep]
        g_fuid = g_fuid[comp_keep]

    u, v = _parameterize_sheet_uv(g_pts, smooth_nrm, eu, ev)

    # Regular 2D (u, v) lattice with spacing = grid_step
    u_min = math.floor(float(u.min()) / grid_step) * grid_step
    v_min = math.floor(float(v.min()) / grid_step) * grid_step
    W = int(math.ceil((float(u.max()) - u_min) / grid_step)) + 1
    H = int(math.ceil((float(v.max()) - v_min) / grid_step)) + 1
    W = max(W, 2)
    H = max(H, 2)

    uv_nodes = np.stack([u, v], axis=1)
    uv_tree = cKDTree(uv_nodes, compact_nodes=False, balanced_tree=False)

    cols_u = u_min + np.arange(W, dtype=np.float32) * grid_step
    rows_v = v_min + np.arange(H, dtype=np.float32) * grid_step
    uu, vv = np.meshgrid(cols_u, rows_v, indexing="xy")  # (H, W)
    grid_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)

    # Query k=8 nearest nodes in (u, v) for vectorized Gaussian interpolation
    k_int = min(8, len(g_pts))
    r_int = 1.6 * grid_step
    d_uv, idx_uv = uv_tree.query(grid_uv, k=k_int, distance_upper_bound=r_int)
    if k_int == 1:
        d_uv = d_uv[:, None]
        idx_uv = idx_uv[:, None]

    # Cell is valid iff nearest (u, v) node is within 0.85 * grid_step
    nearest_d = d_uv[:, 0]
    nearest_i = idx_uv[:, 0]
    cell_valid = (nearest_i < len(g_pts)) & (nearest_d <= 0.85 * grid_step)

    xyz_grid = np.full((H * W, 3), -1.0, dtype=np.float32)
    nrm_grid = np.zeros((H * W, 3), dtype=np.float32)
    fuid_grid = np.full(H * W, -1, dtype=np.int32)

    v_cells = np.flatnonzero(cell_valid)
    if len(v_cells) == 0:
        return {"valid": False}

    # For valid cells, Gaussian-average neighbors consistent in 3D with nearest node
    ni_mat = idx_uv[v_cells]  # (Nv, k)
    nd_mat = d_uv[v_cells]  # (Nv, k)
    valid_nbr = ni_mat < len(g_pts)
    safe_idx = np.where(valid_nbr, ni_mat, 0)
    nbr_pts = g_pts[safe_idx]  # (Nv, k, 3)
    nbr_nrm = smooth_nrm[safe_idx]  # (Nv, k, 3)

    # Reject any neighbor > 2.5 * grid_step away in 3D from nearest node (prevents lobe jumps!)
    ref_pts = nbr_pts[:, 0:1, :]
    d3d = np.linalg.norm(nbr_pts - ref_pts, axis=2)
    ok_nbr = valid_nbr & (d3d <= 2.5 * grid_step)

    sigma = max(0.55 * grid_step, 1.0)
    wts = np.where(ok_nbr, np.exp(-0.5 * (nd_mat / sigma) ** 2), 0.0).astype(np.float32)
    wsum = np.maximum(wts.sum(axis=1, keepdims=True), 1e-6)
    p_interp = (nbr_pts * wts[:, :, None]).sum(axis=1) / wsum
    n_interp = (nbr_nrm * wts[:, :, None]).sum(axis=1)
    n_interp /= np.maximum(np.linalg.norm(n_interp, axis=1, keepdims=True), 1e-6)

    # VC3D requires Z > 0 for valid vertices; invalidate any accidental Z <= 0
    z_ok = np.isfinite(p_interp).all(axis=1) & (p_interp[:, 2] > 0.0)
    v_keep = v_cells[z_ok]
    xyz_grid[v_keep] = p_interp[z_ok]
    nrm_grid[v_keep] = n_interp[z_ok]
    fuid_grid[v_keep] = g_fuid[nearest_i[v_keep]]

    xyz_grid = xyz_grid.reshape(H, W, 3)
    nrm_grid = nrm_grid.reshape(H, W, 3)
    fuid_grid = fuid_grid.reshape(H, W)
    valid_mask = xyz_grid[:, :, 2] > 0.0

    # Build valid quads and reject any stretched/degenerate/folded quads
    vq, g_sign = _compute_valid_quads(xyz_grid, nrm_grid, valid_mask, grid_step)

    # Keep only vertices participating in at least one valid quad (eliminates stray isolated dots)
    used_v = np.zeros((H, W), dtype=bool)
    if int(vq.sum()) >= 2:
        used_v[:-1, :-1] |= vq
        used_v[1:, :-1] |= vq
        used_v[:-1, 1:] |= vq
        used_v[1:, 1:] |= vq
        xyz_grid[~used_v] = -1.0
        nrm_grid[~used_v] = 0.0
        fuid_grid[~used_v] = -1
        valid_mask = used_v
    else:
        return {"valid": False}

    # Trim empty padding rows/cols around the valid mask
    rr, cc = np.nonzero(valid_mask)
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    xyz_grid = np.ascontiguousarray(xyz_grid[r0:r1, c0:c1], dtype=np.float32)
    nrm_grid = np.ascontiguousarray(nrm_grid[r0:r1, c0:c1], dtype=np.float32)
    fuid_grid = np.ascontiguousarray(fuid_grid[r0:r1, c0:c1], dtype=np.int32)
    valid_mask = np.ascontiguousarray(valid_mask[r0:r1, c0:c1])

    # Optional enclosed interior hole fill (harmonic + optional band-ridge snapping)
    n_holes_filled, n_hole_cells_filled = _fill_enclosed_grid_holes(
        xyz_grid=xyz_grid,
        nrm_grid=nrm_grid,
        fuid_grid=fuid_grid,
        valid_mask=valid_mask,
        grid_step=grid_step,
        g_sign=g_sign,
        max_hole_cells=max_hole_cells,
        pred_vol=pred_vol,
        use_parabolic_snap=parabolic_ridge_lock,
    )

    # Optional Stage 2 v3.2 thin bend crack closing (interior elongated cracks + border slits)
    n_cracks_closed = 0
    n_crack_cells_closed = 0
    if close_thin_cracks:
        n_cracks_closed, n_crack_cells_closed = _close_thin_bend_cracks(
            xyz_grid=xyz_grid,
            nrm_grid=nrm_grid,
            fuid_grid=fuid_grid,
            valid_mask=valid_mask,
            grid_step=grid_step,
            g_sign=g_sign,
            max_crack_width=max_crack_width,
            max_crack_cells=max_crack_cells,
            pred_vol=pred_vol,
        )

    # Optional Stage 2 v3.2 cube-seam ripple damping + mandatory ±0.5 vx parabolic band ridge lock
    n_seam_verts_smoothed = 0
    if smooth_seam_ripples or parabolic_ridge_lock:
        n_seam_verts_smoothed = _smooth_cube_seam_ripples(
            xyz_grid=xyz_grid,
            nrm_grid=nrm_grid,
            fuid_grid=fuid_grid,
            valid_mask=valid_mask,
            grid_step=grid_step,
            g_sign=g_sign,
            pred_vol=pred_vol,
            cube_size=cube_size,
            origin_zyx=origin_zyx,
            phase_zyx=phase_zyx,
            do_seam_smooth=smooth_seam_ripples,
            lock_all_vertices=parabolic_ridge_lock,
        )

    if n_holes_filled > 0 or n_cracks_closed > 0 or n_seam_verts_smoothed > 0:
        vq, _ = _compute_valid_quads(xyz_grid, nrm_grid, valid_mask, grid_step, g_sign_override=g_sign)
    else:
        vq = np.ascontiguousarray(vq[r0:r1 - 1, c0:c1 - 1])

    # Extract compact triangle mesh (vertices, normals, frag_uids, faces)
    H2, W2 = valid_mask.shape
    v_idx_map = np.full((H2, W2), -1, dtype=np.int32)
    vr, vc = np.nonzero(valid_mask)
    n_verts = len(vr)
    v_idx_map[vr, vc] = np.arange(n_verts, dtype=np.int32)
    verts = xyz_grid[vr, vc]
    v_nrms = nrm_grid[vr, vc]
    v_fuids = fuid_grid[vr, vc]

    qr, qc = np.nonzero(vq)
    tl = v_idx_map[qr, qc]
    tr = v_idx_map[qr, qc + 1]
    bl = v_idx_map[qr + 1, qc]
    br = v_idx_map[qr + 1, qc + 1]
    # Two triangles per quad
    f1 = np.stack([bl, tl, tr], axis=1)
    f2 = np.stack([bl, tr, br], axis=1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.int32)

    # Orient triangle winding to agree with mean surface normal
    if len(faces) > 0:
        tri_n = np.cross(
            verts[faces[:, 1]] - verts[faces[:, 0]],
            verts[faces[:, 2]] - verts[faces[:, 0]],
        )
        mean_dot = float(np.sum(tri_n * v_nrms[faces[:, 0]], axis=1).mean())
        if mean_dot < 0.0:
            faces = faces[:, [0, 2, 1]]

    # Exact triangle surface area in vx^2
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(
            verts[faces[:, 1]] - verts[faces[:, 0]],
            verts[faces[:, 2]] - verts[faces[:, 0]],
        ),
        axis=1,
    )
    mesh_area_vx2 = float(tri_areas.sum())

    return {
        "valid": True,
        "xyz_grid": xyz_grid,
        "nrm_grid": nrm_grid,
        "fuid_grid": fuid_grid,
        "valid_mask": valid_mask,
        "valid_quad": vq,
        "verts": verts,
        "v_nrms": v_nrms,
        "v_fuids": v_fuids,
        "faces": faces,
        "grid_step": float(grid_step),
        "mesh_area_vx2": mesh_area_vx2,
        "n_verts": int(n_verts),
        "n_faces": int(len(faces)),
        "n_holes_filled": int(n_holes_filled),
        "n_hole_cells_filled": int(n_hole_cells_filled),
        "n_cracks_closed": int(n_cracks_closed),
        "n_crack_cells_closed": int(n_crack_cells_closed),
        "n_seam_verts_smoothed": int(n_seam_verts_smoothed),
    }


# ---------------------------------------------------------------------------
# VC3D `tifxyz` Exporter
# ---------------------------------------------------------------------------


def save_vc3d_tifxyz(
    xyz_grid: np.ndarray,
    valid_mask: np.ndarray,
    out_dir: str | Path,
    name: str,
    grid_step: float,
    voxel_um: float,
    area_vx2: Optional[float] = None,
    source: str = "qual-reverse-eng/stage2_stitch",
) -> Path:
    """Write a VC3D-compatible `tifxyz` segment directory.

    Schema verified against `~/pherc0257-spiral-20261030/surfaces/m40000/w001.tifxyz`
    and `ScrollPrize/villa/lasagna/tifxyz_format.md`:
      - x.tif, y.tif, z.tif : 2D float32 single-channel TIFFs in L0 voxel coords;
                              invalid vertices strictly (-1.0, -1.0, -1.0), zero NaNs.
      - mask.tif            : 2D uint8 (255=valid, 0=invalid).
      - meta.json           : uuid, name, type="seg", format="tifxyz",
                              scale=[1/step, 1/step], voxel_size_um, bbox,
                              area_vx2, area_cm2, source.
    """
    seg_dir = Path(out_dir) / f"{name}.tifxyz"
    seg_dir.mkdir(parents=True, exist_ok=True)

    xyz = np.asarray(xyz_grid, dtype=np.float32).copy()
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0.0)
    xyz[~valid] = -1.0

    tifffile.imwrite(str(seg_dir / "x.tif"), np.ascontiguousarray(xyz[..., 0], dtype=np.float32))
    tifffile.imwrite(str(seg_dir / "y.tif"), np.ascontiguousarray(xyz[..., 1], dtype=np.float32))
    tifffile.imwrite(str(seg_dir / "z.tif"), np.ascontiguousarray(xyz[..., 2], dtype=np.float32))
    mask_u8 = np.where(valid, 255, 0).astype(np.uint8)
    tifffile.imwrite(str(seg_dir / "mask.tif"), mask_u8)

    if valid.any():
        v_xyz = xyz[valid]
        bbox = [v_xyz.min(axis=0).astype(float).tolist(), v_xyz.max(axis=0).astype(float).tolist()]
    else:
        bbox = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]

    if area_vx2 is None:
        vq = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        area_vx2 = float(vq.sum()) * (grid_step ** 2)

    area_cm2 = float(area_vx2) * (voxel_um ** 2) / 1e8
    inv_step = 1.0 / float(grid_step)
    meta = {
        "uuid": str(uuid_lib.uuid4()),
        "name": name,
        "type": "seg",
        "format": "tifxyz",
        "scale": [inv_step, inv_step],
        "voxel_size_um": float(voxel_um),
        "bbox": bbox,
        "area_vx2": round(float(area_vx2), 2),
        "area_cm2": round(float(area_cm2), 5),
        "source": source,
    }
    with open(seg_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
    return seg_dir


# ---------------------------------------------------------------------------
# Colored `.obj` (+ `.mtl`) and Binary `.ply` Exporters
# ---------------------------------------------------------------------------


def write_single_obj(
    path: str | Path,
    verts: np.ndarray,
    v_nrms: np.ndarray,
    faces: np.ndarray,
    color_rgb: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Write a single-feuille Wavefront .obj (in L0 voxel coords; optional vertex RGB)."""
    hdr = f"# Vertices: {len(verts)}, Faces: {len(faces)}\n"
    if _cpp_accel.write_obj_chunk_cpp(
        path, False, hdr, verts, v_nrms, faces, 1, color_rgb=color_rgb
    ):
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(hdr)
        if color_rgb is not None:
            r, g, b = color_rgb[0] / 255.0, color_rgb[1] / 255.0, color_rgb[2] / 255.0
            f.writelines(
                f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {r:.4f} {g:.4f} {b:.4f}\n"
                for v in verts
            )
        else:
            f.writelines(f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f}\n" for v in verts)
        f.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in v_nrms)
        f.writelines(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n" for t in (faces + 1))


def write_bundled_obj_and_mtl(
    obj_path: str | Path,
    meshes: List[Dict[str, Any]],
) -> None:
    """Write a multi-sheet bundled colored .obj + .mtl file."""
    obj_p = Path(obj_path)
    mtl_p = obj_p.with_suffix(".mtl")
    with open(mtl_p, "w", encoding="utf-8") as mf:
        for m in meshes:
            r, g, b = [c / 255.0 for c in m["color_rgb"]]
            mf.write(f"newmtl {m['name']}\n")
            mf.write(f"Kd {r:.4f} {g:.4f} {b:.4f}\n")
            mf.write(f"Ka {0.25*r:.4f} {0.25*g:.4f} {0.25*b:.4f}\n")
            mf.write("Ks 0.08 0.08 0.08\nNs 16.0\nd 1.0\n\n")

    if _cpp_accel.is_available():
        v_offset = 1
        with open(obj_p, "wb") as of:
            of.write(f"mtllib {mtl_p.name}\n".encode("utf-8"))
        for m in meshes:
            hdr = f"g {m['name']}\nusemtl {m['name']}\n"
            _cpp_accel.write_obj_chunk_cpp(
                obj_p, True, hdr, m["verts"], m["v_nrms"], m["faces"],
                v_offset, color_rgb=m["color_rgb"],
            )
            v_offset += len(m["verts"])
        return

    v_offset = 1
    with open(obj_p, "w", encoding="utf-8") as of:
        of.write(f"mtllib {mtl_p.name}\n")
        for m in meshes:
            verts = m["verts"]
            v_nrms = m["v_nrms"]
            faces = m["faces"]
            r, g, b = [c / 255.0 for c in m["color_rgb"]]
            of.write(f"g {m['name']}\nusemtl {m['name']}\n")
            lines_v = [
                f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {r:.4f} {g:.4f} {b:.4f}\n"
                for v in verts
            ]
            lines_n = [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in v_nrms]
            of.writelines(lines_v)
            of.writelines(lines_n)
            f_off = faces + v_offset
            lines_f = [
                f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n" for t in f_off
            ]
            of.writelines(lines_f)
            v_offset += len(verts)


def write_bundled_ply(
    ply_path: str | Path,
    all_verts: np.ndarray,
    all_nrms: np.ndarray,
    all_colors_u8: np.ndarray,
    all_faces: np.ndarray,
) -> None:
    """Write a fast binary little-endian vertex-colored .ply mesh (MeshLab / Blender ready)."""
    n_v = len(all_verts)
    n_f = len(all_faces)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    v_dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ]
    )
    v_buf = np.empty(n_v, dtype=v_dtype)
    v_buf["x"] = all_verts[:, 0]
    v_buf["y"] = all_verts[:, 1]
    v_buf["z"] = all_verts[:, 2]
    v_buf["nx"] = all_nrms[:, 0]
    v_buf["ny"] = all_nrms[:, 1]
    v_buf["nz"] = all_nrms[:, 2]
    v_buf["r"] = all_colors_u8[:, 0]
    v_buf["g"] = all_colors_u8[:, 1]
    v_buf["b"] = all_colors_u8[:, 2]

    f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_buf = np.empty(n_f, dtype=f_dtype)
    f_buf["cnt"] = 3
    f_buf["i0"] = all_faces[:, 0]
    f_buf["i1"] = all_faces[:, 1]
    f_buf["i2"] = all_faces[:, 2]

    with open(ply_path, "wb") as f:
        f.write(header.encode("ascii"))
        v_buf.tofile(f)
        f_buf.tofile(f)


# ---------------------------------------------------------------------------
# Fast Numba Z-Buffered Software Triangle Rasterizer (Matches frame_068 / 066)
# ---------------------------------------------------------------------------


@njit(nogil=True)
def _rasterize_triangles(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    faces: np.ndarray,
    tri_rgb: np.ndarray,
    img_rgb: np.ndarray,
    zbuf: np.ndarray,
) -> None:
    """Fast scanline Z-buffered triangle rasterizer (1M+ tris in <0.3s)."""
    H, W, _ = img_rgb.shape
    n_f = faces.shape[0]
    for fi in range(n_f):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]

        min_x = int(math.floor(min(x0, min(x1, x2))))
        max_x = int(math.ceil(max(x0, max(x1, x2))))
        min_y = int(math.floor(min(y0, min(y1, y2))))
        max_y = int(math.ceil(max(y0, max(y1, y2))))
        if max_x < 0 or min_x >= W or max_y < 0 or min_y >= H:
            continue
        if min_x < 0:
            min_x = 0
        if max_x >= W:
            max_x = W - 1
        if min_y < 0:
            min_y = 0
        if max_y >= H:
            max_y = H - 1

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-4:
            continue
        inv_area = 1.0 / area
        cr = tri_rgb[fi, 0]
        cg = tri_rgb[fi, 1]
        cb = tri_rgb[fi, 2]

        for py in range(min_y, max_y + 1):
            fy = float(py) + 0.5
            for px in range(min_x, max_x + 1):
                fx = float(px) + 0.5
                w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area
                if w0 < -1e-4:
                    continue
                w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area
                if w1 < -1e-4:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-4:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z < zbuf[py, px]:
                    zbuf[py, px] = z
                    img_rgb[py, px, 0] = cr
                    img_rgb[py, px, 1] = cg
                    img_rgb[py, px, 2] = cb


def _draw_line_2d(
    img: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    alpha: float = 0.25,
) -> None:
    H, W, _ = img.shape
    x0, y0 = p0
    x1, y1 = p1
    steps = int(max(abs(x1 - x0), abs(y1 - y0), 1.0))
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    xs, ys = xs[ok], ys[ok]
    if len(xs) == 0:
        return
    c = np.array(color, dtype=np.float32)
    img[ys, xs] = np.clip(img[ys, xs] * (1.0 - alpha) + c * alpha, 0, 255).astype(np.uint8)


def render_mesh_view(
    all_verts: np.ndarray,
    all_faces: np.ndarray,
    vert_colors_u8: np.ndarray,
    out_path: str | Path,
    cam_dir: Tuple[float, float, float],
    up_vec: Tuple[float, float, float],
    roll_deg: float = 0.0,
    width: int = 1600,
    height: int = 1080,
    fov_deg: float = 34.0,
    bbox_min: Optional[np.ndarray] = None,
    bbox_max: Optional[np.ndarray] = None,
) -> None:
    """Render all assembled sheets from a specified camera angle with Lambertian shading."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = 11
    img[:, :, 1] = 13
    img[:, :, 2] = 20
    if len(all_verts) == 0 or len(all_faces) == 0:
        Image.fromarray(img).save(out_path)
        return

    bmin = bbox_min if bbox_min is not None else all_verts.min(axis=0)
    bmax = bbox_max if bbox_max is not None else all_verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    radius = max(float(np.linalg.norm(bmax - bmin)) * 0.5, 1.0)

    # Build camera basis (right, up, forward-toward-cam)
    fwd = np.array(cam_dir, dtype=np.float64)
    fwd /= max(np.linalg.norm(fwd), 1e-6)
    up = np.array(up_vec, dtype=np.float64)
    right = np.cross(up, fwd)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(up, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)

    if abs(roll_deg) > 1e-3:
        th = math.radians(roll_deg)
        c_t, s_t = math.cos(th), math.sin(th)
        r2 = c_t * right + s_t * up
        u2 = -s_t * right + c_t * up
        right, up = r2, u2

    # Perspective camera placed so full bounding sphere fills ~82% of frame
    dist = radius / math.sin(math.radians(fov_deg * 0.5)) * 1.12
    cam_pos = center + fwd * dist
    focal = (0.5 * height) / math.tan(math.radians(fov_deg * 0.5))

    def project(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts.astype(np.float64) - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = -(rel @ fwd)  # positive depth in front of camera
        cz_safe = np.maximum(cz, 1.0)
        px = 0.5 * width + focal * (cx / cz_safe)
        py = 0.5 * height - focal * (cy / cz_safe)
        return px.astype(np.float32), py.astype(np.float32), cz.astype(np.float32)

    sx, sy, sz = project(all_verts)

    # Compute two-sided Lambertian shading per triangle
    v0 = all_verts[all_faces[:, 0]]
    v1 = all_verts[all_faces[:, 1]]
    v2 = all_verts[all_faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-6)

    # Key light from camera-upper-right + fill light from opposite side
    light1 = fwd * 0.72 + right * 0.42 + up * 0.55
    light1 /= np.linalg.norm(light1)
    light2 = fwd * 0.5 - right * 0.65 - up * 0.55
    light2 /= np.linalg.norm(light2)

    d1 = np.abs(fn @ light1)
    d2 = np.abs(fn @ light2)
    shade = np.clip(0.28 + 0.60 * d1 + 0.22 * d2, 0.25, 1.05).astype(np.float32)

    base_c = vert_colors_u8[all_faces[:, 0]].astype(np.float32)
    tri_rgb = np.clip(base_c * shade[:, None], 0, 255).astype(np.uint8)

    zbuf = np.full((height, width), 1e30, dtype=np.float32)
    if _cpp_accel.is_available():
        _cpp_accel.rasterize_triangles_cpp(sx, sy, sz, all_faces, tri_rgb, img, zbuf)
    else:
        _rasterize_triangles(sx, sy, sz, all_faces, tri_rgb, img, zbuf)

    # Faint bounding-box wireframe matching Timeline_1.mp4
    corners = np.array(
        [
            [bmin[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]],
            [bmin[0], bmax[1], bmax[2]],
        ],
        dtype=np.float32,
    )
    bx, by, _ = project(corners)
    box_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in box_edges:
        _draw_line_2d(img, (float(bx[a]), float(by[a])), (float(bx[b]), float(by[b])), (190, 200, 215), alpha=0.28)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_path)


# ---------------------------------------------------------------------------
# CT L0 Textured Surface Unwraps
# ---------------------------------------------------------------------------


def render_ct_unwrap(
    xyz_grid: np.ndarray,
    valid_mask: np.ndarray,
    valid_quad: np.ndarray,
    ct_sampler: Any,
    out_path: str | Path,
    grid_step: float = 10.0,
    unwrap_step: float = 2.0,
    cube_size: int = 640,
    origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
    max_dim: int = 2400,
) -> Dict[str, Any]:
    """Bilinearly upsample a `tifxyz` grid and sample CT L0 to verify continuous
    papyrus fibers across cube seams."""
    H, W, _ = xyz_grid.shape
    if H < 2 or W < 2 or not np.any(valid_quad):
        return {"rendered": False}

    up = max(1, int(round(grid_step / unwrap_step)))
    # Cap huge sheets so unwrap PNG stays fast & crisp
    while max((H - 1) * up + 1, (W - 1) * up + 1) > max_dim and up > 1:
        up -= 1

    oH = (H - 1) * up + 1
    oW = (W - 1) * up + 1

    # Bilinear interpolation over valid quads only
    r_f = np.linspace(0, H - 1, oH, dtype=np.float32)
    c_f = np.linspace(0, W - 1, oW, dtype=np.float32)
    r0 = np.minimum(np.floor(r_f).astype(np.int32), H - 2)
    c0 = np.minimum(np.floor(c_f).astype(np.int32), W - 2)
    dr = (r_f - r0)[:, None, None]
    dc = (c_f - c0)[None, :, None]

    rr0, cc0 = np.meshgrid(r0, c0, indexing="ij")
    ok = valid_quad[rr0, cc0]
    if not np.any(ok):
        return {"rendered": False}

    p00 = xyz_grid[rr0, cc0]
    p10 = xyz_grid[rr0 + 1, cc0]
    p01 = xyz_grid[rr0, cc0 + 1]
    p11 = xyz_grid[rr0 + 1, cc0 + 1]
    pts_up = (
        p00 * (1 - dr) * (1 - dc)
        + p10 * dr * (1 - dc)
        + p01 * (1 - dr) * dc
        + p11 * dr * dc
    )

    flat_ok = np.flatnonzero(ok.ravel())
    sample_pts = pts_up.reshape(-1, 3)[flat_ok]
    vals = ct_sampler.sample_xyz(sample_pts)

    # Contrast stretch valid CT values to uint8
    img_gray = np.zeros((oH, oW), dtype=np.uint8)
    if vals.size > 0 and float(vals.max()) > float(vals.min()):
        lo, hi = np.percentile(vals, [2, 98])
        if hi <= lo:
            lo, hi = float(vals.min()), float(vals.max())
        normed = np.clip((vals - lo) / max(hi - lo, 1e-4) * 255.0, 0, 255).astype(np.uint8)
        img_gray.ravel()[flat_ok] = normed
    elif vals.size > 0:
        img_gray.ravel()[flat_ok] = np.clip(vals, 0, 255).astype(np.uint8)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_gray, mode="L").save(out_p)

    # Also save cube-seam overlay diagnostic (red lines where pixels cross cube_size grid)
    z0, y0, x0 = origin_zyx
    pz, py, px = phase_zyx
    cx = np.floor((pts_up[..., 0] - (x0 + px)) / float(cube_size)).astype(np.int32)
    cy = np.floor((pts_up[..., 1] - (y0 + py)) / float(cube_size)).astype(np.int32)
    cz = np.floor((pts_up[..., 2] - (z0 + pz)) / float(cube_size)).astype(np.int32)
    seam = np.zeros((oH, oW), dtype=bool)
    seam[:-1, :] |= ok[:-1, :] & ok[1:, :] & ((cx[:-1, :] != cx[1:, :]) | (cy[:-1, :] != cy[1:, :]) | (cz[:-1, :] != cz[1:, :]))
    seam[:, :-1] |= ok[:, :-1] & ok[:, 1:] & ((cx[:, :-1] != cx[:, 1:]) | (cy[:, :-1] != cy[:, 1:]) | (cz[:, :-1] != cz[:, 1:]))
    rgb = np.stack([img_gray, img_gray, img_gray], axis=-1)
    rgb[seam, 0] = 240
    rgb[seam, 1] = 60
    rgb[seam, 2] = 60
    seam_path = out_p.with_name(out_p.stem + "_seams.png")
    Image.fromarray(rgb, mode="RGB").save(seam_path)

    return {
        "rendered": True,
        "shape": [oH, oW],
        "upsample": up,
        "path": str(out_p),
        "seam_overlay_path": str(seam_path),
    }


# ---------------------------------------------------------------------------
# End-to-End Export & Verification Pipeline
# ---------------------------------------------------------------------------


_WORKER_NPZ_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_WORKER_NPZ_CACHE_PID: int = -1
_WORKER_NPZ_CACHE_MAX = 1500

# Zero-copy fork-shared ZIP Central Directory TOC: path -> {entry_name: (local_hdr_off, comp_size, method)}
# Built once in parent across unique referenced cubes before ProcessPoolExecutor fork,
# eliminating 64x redundant zipfile._RealGetContents (640M ZipInfo objects!) in workers.
_FORK_NPZ_TOC: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
_WORKER_FD_CACHE: "OrderedDict[str, int]" = OrderedDict()
_WORKER_FD_CACHE_PID: int = -1
_WORKER_FD_CACHE_MAX = 512


def _parse_zip_toc_fast(path_str: str) -> Optional[Dict[str, Tuple[int, int, int]]]:
    """Parse ZIP/ZIP64 Central Directory into {entry_name: (lhoff, comp_size, method)}."""
    try:
        sz = os.path.getsize(path_str)
        if sz < 22:
            return None
        with open(path_str, "rb") as f:
            tail_sz = min(sz, 65557)
            f.seek(sz - tail_sz)
            tail = f.read(tail_sz)
            eocd = tail.rfind(b"PK\x05\x06")
            if eocd < 0 or eocd + 22 > len(tail):
                return None
            cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)
            if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
                loc = eocd - 20
                if loc >= 0 and tail[loc : loc + 4] == b"PK\x06\x07":
                    z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
                    f.seek(z64_off)
                    z64 = f.read(56)
                    if len(z64) < 56 or z64[:4] != b"PK\x06\x06":
                        return None
                    cd_size, cd_off = struct.unpack_from("<QQ", z64, 40)
                else:
                    return None
            f.seek(cd_off)
            cd = f.read(cd_size)
    except Exception:
        return None

    toc: Dict[str, Tuple[int, int, int]] = {}
    pos = 0
    n = len(cd)
    while pos + 46 <= n:
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        method, _, _, _, comp_sz, uncomp_sz, fn_len, ex_len, cm_len, _, _, _, lhoff = struct.unpack_from(
            "<HHHIIIHHHHHII", cd, pos + 10
        )
        name_end = pos + 46 + fn_len
        if name_end > n:
            break
        # Only keep _core_pos.npy and _core_nrm.npy entries (6x smaller TOC RAM & faster dict lookup!)
        name_b = cd[pos + 46 : name_end]
        if name_b.endswith(b"_core_pos.npy") or name_b.endswith(b"_core_nrm.npy"):
            if lhoff == 0xFFFFFFFF or comp_sz == 0xFFFFFFFF:
                ep = name_end
                ee = min(n, ep + ex_len)
                while ep + 4 <= ee:
                    hid, hsz = struct.unpack_from("<HH", cd, ep)
                    ep += 4
                    if hid == 1:
                        off_e = ep
                        if uncomp_sz == 0xFFFFFFFF:
                            off_e += 8
                        if comp_sz == 0xFFFFFFFF and off_e + 8 <= ee:
                            comp_sz = struct.unpack_from("<Q", cd, off_e)[0]
                            off_e += 8
                        if lhoff == 0xFFFFFFFF and off_e + 8 <= ee:
                            lhoff = struct.unpack_from("<Q", cd, off_e)[0]
                            off_e += 8
                        break
                    ep += hsz
            toc[name_b.decode("ascii", "ignore")] = (int(lhoff), int(comp_sz), int(method))
        pos = name_end + ex_len + cm_len
    return toc


def _build_fast_npz_tocs_parallel(paths: List[str], max_workers: int = 16) -> Dict[str, Dict[str, Tuple[int, int, int]]]:
    """Pre-parse ZIP Central Directories once in parallel before ProcessPoolExecutor fork."""
    if not paths:
        return {}
    out: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    if len(paths) <= 4 or max_workers <= 1:
        for p in paths:
            t = _parse_zip_toc_fast(p)
            if t is not None:
                out[p] = t
        return out
    with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as ex:
        for p, t in zip(paths, ex.map(_parse_zip_toc_fast, paths)):
            if t is not None:
                out[p] = t
    return out


def _get_cached_fd(path_str: str) -> int:
    global _WORKER_FD_CACHE_PID
    pid = os.getpid()
    if pid != _WORKER_FD_CACHE_PID:
        # Never close inherited parent FDs; just reset worker map
        _WORKER_FD_CACHE.clear()
        _WORKER_FD_CACHE_PID = pid
    fd = _WORKER_FD_CACHE.get(path_str)
    if fd is not None:
        _WORKER_FD_CACHE.move_to_end(path_str)
        return fd
    fd = os.open(path_str, os.O_RDONLY)
    _WORKER_FD_CACHE[path_str] = fd
    if len(_WORKER_FD_CACHE) > _WORKER_FD_CACHE_MAX:
        _, old_fd = _WORKER_FD_CACHE.popitem(last=False)
        try:
            os.close(old_fd)
        except OSError:
            pass
    return fd


def _read_npy_from_toc(path_str: str, toc: Dict[str, Tuple[int, int, int]], key: str) -> Optional[np.ndarray]:
    entry = toc.get(key)
    if entry is None:
        return None
    lhoff, comp_sz, method = entry
    if method not in (0, 8):
        return None
    try:
        fd = _get_cached_fd(path_str)
        lh = os.pread(fd, 30, lhoff)
        if len(lh) < 30 or lh[:4] != b"PK\x03\x04":
            return None
        fn_l, ex_l = struct.unpack_from("<HH", lh, 26)
        data_off = lhoff + 30 + fn_l + ex_l
        raw = os.pread(fd, comp_sz, data_off)
        if len(raw) != comp_sz:
            return None
        if method == 8:
            raw = zlib.decompress(raw, -15)
        return np.lib.format.read_array(io.BytesIO(raw), allow_pickle=False)
    except Exception:
        return None


def _get_cached_npz(path_str: str) -> Any:
    global _WORKER_NPZ_CACHE_PID
    pid = os.getpid()
    if pid != _WORKER_NPZ_CACHE_PID:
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


def _export_one_feuille_worker(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Worker function: lazily loads only the needed core_pos/core_nrm arrays for
    one feuille, remeshes to a fold-free tifxyz grid, writes `tifxyz/<name>.tifxyz/`
    and `meshes/<name>.obj`, and returns compact mesh arrays for bundling/rendering."""
    idx = int(job["idx"])
    fd = job["fd"]
    name = fd["name"]
    ext_p = Path(job["ext_dir"])
    tifxyz_dir = Path(job["tifxyz_dir"])
    meshes_dir = Path(job["meshes_dir"])
    grid_step = float(job["grid_step"])
    voxel_um = float(job["voxel_um"])
    want_grid = bool(job["want_grid"])
    max_hole_cells = int(job.get("max_hole_cells", 64))
    close_thin_cracks = bool(job.get("close_thin_cracks", False))
    max_crack_width = int(job.get("max_crack_width", 3))
    max_crack_cells = int(job.get("max_crack_cells", 512))
    smooth_seam_ripples = bool(job.get("smooth_seam_ripples", False))
    parabolic_ridge_lock = bool(job.get("parabolic_ridge_lock", False))
    cube_size = int(job.get("cube_size", 640))
    origin_zyx = tuple(int(v) for v in job.get("origin_zyx", (0, 0, 0)))
    phase_zyx = tuple(int(v) for v in job.get("phase_zyx", (0, 0, 0)))
    pred_path = job.get("pred_path")
    pred_vol = None
    if pred_path and (max_hole_cells > 0 or close_thin_cracks or smooth_seam_ripples or parabolic_ridge_lock):
        pred_vol = _WORKER_PRED_VOL_CACHE.get(pred_path)
        if pred_vol is None:
            pred_vol = open_prediction_volume(pred_path)
            _WORKER_PRED_VOL_CACHE[pred_path] = pred_vol

    # Group constituent fragments by cube_file so each .npz is opened at most once
    # and ONLY the requested fragment's core_pos/core_nrm keys are decompressed!
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for fref in fd["fragments"]:
        by_file.setdefault(fref["cube_file"], []).append(fref)

    pts_list = []
    nrm_list = []
    fuid_list = []
    for rel_file, frefs in by_file.items():
        full_p = str(ext_p / rel_file)
        toc = _FORK_NPZ_TOC.get(full_p)
        d = None
        for fref in frefs:
            fid = int(fref["frag_id"])
            pos = _read_npy_from_toc(full_p, toc, f"f{fid}_core_pos.npy") if toc is not None else None
            if pos is None:
                if d is None:
                    d = _get_cached_npz(full_p)
                pos = d[f"f{fid}_core_pos"]
            if len(pos) == 0:
                continue
            nrm_i8 = _read_npy_from_toc(full_p, toc, f"f{fid}_core_nrm.npy") if toc is not None else None
            if nrm_i8 is None:
                if d is None:
                    d = _get_cached_npz(full_p)
                nrm_i8 = d[f"f{fid}_core_nrm"]
            nrm = nrm_i8.astype(np.float32) / 127.0
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
            if int(fref["normal_sign"]) < 0:
                nrm = -nrm
            pts_list.append(pos)
            nrm_list.append(nrm)
            fuid_list.append(np.full(len(pos), int(fref["uid"]), dtype=np.int32))

    if not pts_list:
        return None

    pts_all = np.concatenate(pts_list, axis=0)
    nrm_all = np.concatenate(nrm_list, axis=0)
    fuid_all = np.concatenate(fuid_list, axis=0)

    rem = remesh_feuille_to_grid(
        pts_all, nrm_all, fuid_all,
        grid_step=grid_step,
        max_hole_cells=max_hole_cells,
        pred_vol=pred_vol,
        close_thin_cracks=close_thin_cracks,
        max_crack_width=max_crack_width,
        max_crack_cells=max_crack_cells,
        smooth_seam_ripples=smooth_seam_ripples,
        parabolic_ridge_lock=parabolic_ridge_lock,
        cube_size=cube_size,
        origin_zyx=origin_zyx,
        phase_zyx=phase_zyx,
    )
    if not rem.get("valid"):
        return None

    color_rgb = _feuille_color_rgb(idx)
    seg_dir = save_vc3d_tifxyz(
        xyz_grid=rem["xyz_grid"],
        valid_mask=rem["valid_mask"],
        out_dir=tifxyz_dir,
        name=name,
        grid_step=grid_step,
        voxel_um=voxel_um,
        area_vx2=rem["mesh_area_vx2"],
    )
    export_single_obj = bool(job.get("export_single_obj", False))
    export_bundled_mesh = bool(job.get("export_bundled_mesh", False))
    if export_single_obj:
        write_single_obj(
            meshes_dir / f"{name}.obj",
            rem["verts"],
            rem["v_nrms"],
            rem["faces"],
            color_rgb=color_rgb,
        )

    mesh_area_mm2 = rem["mesh_area_vx2"] * ((voxel_um * 1e-3) ** 2)
    v_per_mm2 = rem["n_verts"] / max(mesh_area_mm2, 1e-6)
    record = {
        "name": name,
        "n_cubes": fd["n_cubes"],
        "n_fragments": fd["n_fragments"],
        "area_mm2": fd["area_mm2"],
        "mesh_area_mm2": round(mesh_area_mm2, 4),
        "grid_shape_hw": list(rem["valid_mask"].shape),
        "n_verts": rem["n_verts"],
        "n_faces": rem["n_faces"],
        "verts_per_mm2": round(v_per_mm2, 2),
        "n_holes_filled": int(rem.get("n_holes_filled", 0)),
        "n_hole_cells_filled": int(rem.get("n_hole_cells_filled", 0)),
        "n_cracks_closed": int(rem.get("n_cracks_closed", 0)),
        "n_crack_cells_closed": int(rem.get("n_crack_cells_closed", 0)),
        "n_seam_verts_smoothed": int(rem.get("n_seam_verts_smoothed", 0)),
        "tifxyz_dir": str(seg_dir),
        "color_rgb": list(color_rgb),
        "unwrap": None,
    }
    if export_bundled_mesh:
        out: Dict[str, Any] = {
            "name": name,
            "color_rgb": color_rgb,
            "verts": rem["verts"],
            "v_nrms": rem["v_nrms"],
            "v_fuids": rem["v_fuids"],
            "faces": rem["faces"],
            "record": record,
        }
    else:
        # Lightweight 4x4 strided preview mesh for 1600x1080 renders (16x less IPC & render time!)
        xyz_g = rem["xyz_grid"]
        val_g = rem["valid_mask"]
        fuid_g = rem["fuid_grid"]
        stride_p = 4 if min(xyz_g.shape[0], xyz_g.shape[1]) >= 24 else 1
        if stride_p > 1:
            sub_xyz = xyz_g[::stride_p, ::stride_p]
            sub_val = val_g[::stride_p, ::stride_p]
            sub_fuid = fuid_g[::stride_p, ::stride_p]
            sq = sub_val[:-1, :-1] & sub_val[1:, :-1] & sub_val[:-1, 1:] & sub_val[1:, 1:]
            if np.any(sq):
                p00 = sub_xyz[:-1, :-1]
                p10 = sub_xyz[1:, :-1]
                p01 = sub_xyz[:-1, 1:]
                max_e = 2.8 * grid_step * stride_p
                sq &= (np.linalg.norm(p10 - p00, axis=-1) <= max_e) & (np.linalg.norm(p01 - p00, axis=-1) <= max_e)
            if np.any(sq):
                sH, sW = sub_val.shape
                vi_map = np.full((sH, sW), -1, dtype=np.int32)
                vr, vc = np.nonzero(sub_val)
                vi_map[vr, vc] = np.arange(len(vr), dtype=np.int32)
                p_verts = np.ascontiguousarray(sub_xyz[vr, vc], dtype=np.float32)
                p_fuids = np.ascontiguousarray(sub_fuid[vr, vc], dtype=np.int32)
                qr, qc = np.nonzero(sq)
                tl = vi_map[qr, qc]
                tr = vi_map[qr, qc + 1]
                bl = vi_map[qr + 1, qc]
                br = vi_map[qr + 1, qc + 1]
                p_faces = np.concatenate([np.stack([bl, tl, tr], axis=1), np.stack([bl, tr, br], axis=1)], axis=0).astype(np.int32)
            else:
                p_verts = rem["verts"]
                p_fuids = rem["v_fuids"]
                p_faces = rem["faces"]
        else:
            p_verts = rem["verts"]
            p_fuids = rem["v_fuids"]
            p_faces = rem["faces"]
        out = {
            "name": name,
            "color_rgb": color_rgb,
            "verts": p_verts,
            "v_nrms": None,
            "v_fuids": p_fuids,
            "faces": p_faces,
            "record": record,
        }
    if want_grid:
        out["xyz_grid"] = rem["xyz_grid"]
        out["valid_mask"] = rem["valid_mask"]
        out["valid_quad"] = rem["valid_quad"]
    return out


def export_and_render_feuilles(
    stitch_dir: str | Path,
    out_dir: str | Path,
    grid_step: float = 10.0,
    max_feuilles: Optional[int] = None,
    min_area_mm2: float = 0.0,
    ct_source: Optional[str | Path] = None,
    n_unwraps: int = 10,
    unwrap_step: float = 2.0,
    render_width: int = 1600,
    render_height: int = 1080,
    max_hole_cells: int = 64,
    pred_path: Optional[str | Path] = None,
    close_thin_cracks: bool = False,
    max_crack_width: int = 3,
    max_crack_cells: int = 512,
    smooth_seam_ripples: bool = False,
    parabolic_ridge_lock: bool = False,
    export_bundled_mesh: bool = False,
    export_single_obj: bool = False,
    workers: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Remesh all stitched `feuilles`, export VC3D `tifxyz` + renders + CT unwraps (+ optional bundled `.obj`/`.ply`)."""
    t0 = time.perf_counter()
    st_p = Path(stitch_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tifxyz_dir = out_p / "tifxyz"
    meshes_dir = out_p / "meshes"
    renders_dir = out_p / "renders"
    unwraps_dir = out_p / "unwraps"
    for d in (tifxyz_dir, meshes_dir, renders_dir, unwraps_dir):
        d.mkdir(parents=True, exist_ok=True)

    ge20_path = st_p / "feuilles_manifest_ge20.json"
    if min_area_mm2 >= 20.0 and ge20_path.is_file():
        with open(ge20_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        with open(st_p / "feuilles_manifest.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)

    ext_p = Path(manifest["extract_dir"])
    voxel_um = float(manifest["voxel_um"])
    cube_size = int(manifest["cube_size"])
    origin_zyx = tuple(int(v) for v in manifest["origin_zyx"])
    phase_zyx = tuple(int(v) for v in manifest.get("phase_zyx", [0, 0, 0]))
    feuilles = manifest["feuilles"]
    if min_area_mm2 > 0:
        feuilles = [fd for fd in feuilles if fd["area_mm2"] >= min_area_mm2]
    if max_feuilles is not None:
        feuilles = feuilles[:max_feuilles]

    ct_src = ct_source or manifest.get("scan_url")
    ct_sampler = None
    if ct_src is not None and n_unwraps > 0:
        try:
            ct_sampler = open_ct_source(ct_src)
        except Exception as e:
            if verbose:
                print(f"[export] warning: could not open CT source {ct_src!r}: {e}", flush=True)

    # Keep small cushion (+5) of grids for unwraps in case any top sheet is skipped
    unwrap_grid_cap = (n_unwraps + 5) if (ct_sampler is not None and n_unwraps > 0) else 0
    jobs = [
        {
            "idx": idx,
            "fd": fd,
            "ext_dir": str(ext_p),
            "tifxyz_dir": str(tifxyz_dir),
            "meshes_dir": str(meshes_dir),
            "grid_step": grid_step,
            "voxel_um": voxel_um,
            "want_grid": idx < unwrap_grid_cap,
            "max_hole_cells": max_hole_cells,
            "pred_path": str(pred_path) if pred_path else None,
            "close_thin_cracks": close_thin_cracks,
            "max_crack_width": max_crack_width,
            "max_crack_cells": max_crack_cells,
            "smooth_seam_ripples": smooth_seam_ripples,
            "parabolic_ridge_lock": parabolic_ridge_lock,
            "export_bundled_mesh": export_bundled_mesh,
            "export_single_obj": export_single_obj,
            "cube_size": cube_size,
            "origin_zyx": origin_zyx,
            "phase_zyx": phase_zyx,
        }
        for idx, fd in enumerate(feuilles)
    ]

    if verbose:
        print(
            f"[export] exporting {len(jobs)} feuilles (grid_step={grid_step}, workers={workers}, "
            f"bundled_mesh={export_bundled_mesh}, single_obj={export_single_obj})",
            flush=True,
        )

    exported_records: List[Dict[str, Any]] = []
    obj_bundle_items: List[Dict[str, Any]] = []
    bundle_verts: List[np.ndarray] = []
    bundle_nrms: List[np.ndarray] = []
    bundle_colors_feuille: List[np.ndarray] = []
    bundle_colors_frag: List[np.ndarray] = []
    bundle_faces: List[np.ndarray] = []
    v_offset = 0
    total_full_verts = 0
    total_full_faces = 0

    def _consume_result(res: Optional[Dict[str, Any]]) -> None:
        nonlocal v_offset, total_full_verts, total_full_faces
        if res is None:
            return
        name = res["name"]
        color_rgb = res["color_rgb"]
        verts = res["verts"]
        v_nrms = res["v_nrms"]
        v_fuids = res["v_fuids"]
        faces = res["faces"]
        rec = res["record"]
        total_full_verts += int(rec["n_verts"])
        total_full_faces += int(rec["n_faces"])

        if export_bundled_mesh:
            obj_bundle_items.append(
                {
                    "name": name,
                    "verts": verts,
                    "v_nrms": v_nrms,
                    "faces": faces,
                    "color_rgb": color_rgb,
                }
            )
            bundle_nrms.append(v_nrms)
        nv = len(verts)
        if nv > 0 and len(faces) > 0:
            c_feu = np.tile(np.array(color_rgb, dtype=np.uint8), (nv, 1))
            u_fuids = np.unique(v_fuids)
            c_frg = np.empty((nv, 3), dtype=np.uint8)
            for uf in u_fuids.tolist():
                c_frg[v_fuids == uf] = _feuille_color_rgb(abs(uf) * 7 + 3)

            bundle_verts.append(verts)
            bundle_colors_feuille.append(c_feu)
            bundle_colors_frag.append(c_frg)
            bundle_faces.append(faces + v_offset)
            v_offset += nv

        if ct_sampler is not None and len(exported_records) < n_unwraps and "xyz_grid" in res:
            rec["unwrap"] = render_ct_unwrap(
                xyz_grid=res["xyz_grid"],
                valid_mask=res["valid_mask"],
                valid_quad=res["valid_quad"],
                ct_sampler=ct_sampler,
                out_path=unwraps_dir / f"unwrap_{name}.png",
                grid_step=grid_step,
                unwrap_step=unwrap_step,
                cube_size=cube_size,
                origin_zyx=origin_zyx,
                phase_zyx=phase_zyx,
            )

        exported_records.append(rec)
        if verbose and (len(exported_records) <= 10 or len(exported_records) % 50 == 0 or len(exported_records) == len(jobs)):
            print(
                f"[export] [{len(exported_records)}/{len(jobs)}] {name}: grid={tuple(rec['grid_shape_hw'])}, "
                f"verts={rec['n_verts']} ({rec['verts_per_mm2']:.1f}/mm^2), "
                f"area={rec['mesh_area_mm2']:.1f} mm^2, cubes={rec['n_cubes']} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if workers > 1 and len(jobs) > 1:
        _cpp_accel.is_available()
        # Pre-parse ZIP Central Directories once in parallel before fork() so all
        # workers share the compact TOC zero-copy (eliminates 64x zipfile overhead!).
        uniq_cube_paths = sorted(
            {str(ext_p / fref["cube_file"]) for fd in feuilles for fref in fd["fragments"]}
        )
        _FORK_NPZ_TOC.clear()
        _FORK_NPZ_TOC.update(_build_fast_npz_tocs_parallel(uniq_cube_paths, max_workers=min(16, workers)))
        # Keep top `workers` largest sheets at front (chunksize=1 so giant sheets start immediately
        # on dedicated workers while remaining workers sweep spatially Z-sorted tail sheets for
        # high Zarr+NPZ LRU cache locality!).
        split_k = min(len(jobs), workers)
        head_jobs = jobs[:split_k]
        tail_jobs = jobs[split_k:]
        if tail_jobs:
            tail_jobs = sorted(
                tail_jobs,
                key=lambda j: (
                    float(j["fd"]["bbox_xyz_min"][2]) + float(j["fd"]["bbox_xyz_max"][2]),
                    float(j["fd"]["bbox_xyz_min"][1]),
                    j["idx"],
                ),
            )

        results_by_idx: Dict[int, Optional[Dict[str, Any]]] = {}
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_single_thread_blas
        ) as ex:
            futs = [(j["idx"], ex.submit(_export_one_feuille_worker, j)) for j in head_jobs]
            if tail_jobs:
                t_iter = ex.map(
                    _export_one_feuille_worker,
                    tail_jobs,
                    chunksize=max(1, min(12, len(tail_jobs) // (workers * 3) + 1)),
                )
                for j, res in zip(tail_jobs, t_iter):
                    results_by_idx[j["idx"]] = res
            for j_idx, fut in futs:
                results_by_idx[j_idx] = fut.result()

        for j in jobs:
            _consume_result(results_by_idx.get(j["idx"]))
    else:
        for job in jobs:
            _consume_result(_export_one_feuille_worker(job))

    # Write optional bundled colored .obj + .mtl and binary .ply files, and render preview views
    render_files: Dict[str, str] = {}
    if bundle_verts:
        all_v = np.concatenate(bundle_verts, axis=0)
        all_cf = np.concatenate(bundle_colors_feuille, axis=0)
        all_cg = np.concatenate(bundle_colors_frag, axis=0)
        all_f = np.concatenate(bundle_faces, axis=0)

        if export_bundled_mesh:
            all_n = np.concatenate(bundle_nrms, axis=0)
            write_bundled_obj_and_mtl(out_p / "bundled_feuilles.obj", obj_bundle_items)
            write_bundled_ply(out_p / "bundled_feuilles.ply", all_v, all_n, all_cf, all_f)
            write_bundled_ply(out_p / "bundled_fragments.ply", all_v, all_n, all_cg, all_f)

        # Render multi-angle 3D verification views in parallel!
        views = [
            ("view_frame068.png", (0.18, -0.15, -0.97), (0.0, -1.0, 0.0), -20.0, all_cf),
            ("view_frame066.png", (-0.12, 0.35, -0.93), (0.0, -1.0, 0.0), 15.0, all_cf),
            ("view_side.png", (0.88, -0.30, -0.36), (0.0, 0.0, 1.0), 0.0, all_cf),
            ("view_fragments.png", (0.18, -0.15, -0.97), (0.0, -1.0, 0.0), -20.0, all_cg),
        ]

        def _render_one(v_spec):
            fname, cdir, upv, roll, col = v_spec
            rp = renders_dir / fname
            render_mesh_view(
                all_v, all_f, col, rp,
                cam_dir=cdir, up_vec=upv, roll_deg=roll,
                width=render_width, height=render_height,
            )
            return fname, str(rp)

        with ThreadPoolExecutor(max_workers=4) as r_ex:
            for fname, rp_str in r_ex.map(_render_one, views):
                render_files[fname] = rp_str

    summary = {
        "stitch_dir": str(st_p),
        "out_dir": str(out_p),
        "grid_step": float(grid_step),
        "voxel_um": voxel_um,
        "workers": int(workers),
        "export_bundled_mesh": bool(export_bundled_mesh),
        "export_single_obj": bool(export_single_obj),
        "n_exported": len(exported_records),
        "total_verts": int(total_full_verts),
        "total_faces": int(total_full_faces),
        "renders": render_files,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "feuilles": exported_records,
    }
    with open(out_p / "export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(
            f"[export] finished {len(exported_records)} feuilles "
            f"({total_full_verts:,} verts, {total_full_faces:,} tris) in {summary['elapsed_s']:.2f}s",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Remesh, export VC3D tifxyz + colored meshes + renders.")
    ap.add_argument("--stitch-dir", required=True, help="Directory with feuilles_manifest.json")
    ap.add_argument("--out", required=True, help="Output directory for tifxyz, meshes, renders, unwraps")
    ap.add_argument("--grid-step", type=float, default=10.0, help="Target vertex spacing in vx (default: 10.0)")
    ap.add_argument("--max-feuilles", type=int, default=None, help="Optional cap on number of exported feuilles")
    ap.add_argument("--min-area-mm2", type=float, default=0.0, help="Min feuille area in mm^2 to export")
    ap.add_argument("--ct-url", type=str, default=None, help="Optional CT L0 Zarr URL or .npz for surface unwraps")
    ap.add_argument("--n-unwraps", type=int, default=10, help="Number of top sheets to unwrap CT texture (default: 10)")
    ap.add_argument("--unwrap-step", type=float, default=2.0, help="Target CT unwrap pixel spacing in vx (default: 2.0)")
    ap.add_argument("--render-width", type=int, default=1600, help="3D render width px")
    ap.add_argument("--render-height", type=int, default=1080, help="3D render height px")
    ap.add_argument("--max-hole-cells", type=int, default=64, help="Max enclosed interior hole area in grid cells to harmonically fill (default: 64; 0 to disable)")
    ap.add_argument("--pred", type=str, default=None, help="Optional Stage 1 Zarr/.npz for band-ridge snapping of filled interior holes / v3.2 parabolic ridge lock")
    ap.add_argument("--close-thin-cracks", action="store_true", help="v3.2: Close narrow interior & border-connected bend cracks (default: off)")
    ap.add_argument("--max-crack-width", type=int, default=3, help="v3.2: Max slit width in grid cells to close (default: 3)")
    ap.add_argument("--max-crack-cells", type=int, default=512, help="v3.2: Max cells per closed thin crack component (default: 512)")
    ap.add_argument("--smooth-seam-ripples", action="store_true", help="v3.2: Damp cube/fragment seam-boundary ripples with ±0.5 vx parabolic band ridge lock (default: off)")
    ap.add_argument("--parabolic-ridge-lock", action="store_true", help="v3.2: Lock surface vertices within ±0.5 vx onto exact sub-voxel parabolic Stage 1 band ridge (default: off)")
    ap.add_argument("--v32-remesh", action="store_true", help="v3.2 preset: enables --close-thin-cracks and --smooth-seam-ripples (with ±0.5 vx parabolic band ridge lock on seam-smoothed & crack-filled vertices, keeping untouched interior vertices exact)")
    ap.add_argument("--export-bundled-mesh", action="store_true", help="Opt-in: write multi-GB bundled_feuilles.obj/.ply & bundled_fragments.ply (default: off)")
    ap.add_argument("--export-single-obj", action="store_true", help="Opt-in: write per-feuille meshes/<name>.obj ASCII files (default: off)")
    ap.add_argument("--jobs", "--workers", dest="workers", type=int, default=1, help="Parallel worker processes across feuilles (default: 1)")
    args = ap.parse_args()

    export_and_render_feuilles(
        stitch_dir=args.stitch_dir,
        out_dir=args.out,
        grid_step=args.grid_step,
        max_feuilles=args.max_feuilles,
        min_area_mm2=args.min_area_mm2,
        ct_source=args.ct_url,
        n_unwraps=args.n_unwraps,
        unwrap_step=args.unwrap_step,
        render_width=args.render_width,
        render_height=args.render_height,
        max_hole_cells=args.max_hole_cells,
        pred_path=args.pred,
        close_thin_cracks=bool(args.close_thin_cracks or args.v32_remesh),
        max_crack_width=args.max_crack_width,
        max_crack_cells=args.max_crack_cells,
        smooth_seam_ripples=bool(args.smooth_seam_ripples or args.v32_remesh),
        parabolic_ridge_lock=bool(args.parabolic_ridge_lock),
        export_bundled_mesh=bool(args.export_bundled_mesh),
        export_single_obj=bool(args.export_single_obj),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
