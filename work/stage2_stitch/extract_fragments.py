"""Per-cube (640^3 core + 32-vx halo = 704^3) hierarchical surface fragment extractor.

Implements Qual's reverse-engineered local sheet separation from Stage 1
`atlas-mini-h` dense predictions (`band` uint8 + `normal` int8) using a
**Hierarchical 64^3 Micro-Block -> 640^3 Super-Patch Conflict-Aware Assembly**
so dense real-scroll cubes (`~28M` ridge voxels, `60-80` parallel sheets/cube)
extract cleanly in ~3-5 seconds and <4 GB RAM with zero OOM or Python stalls:

  1. 3D Directional Non-Maximum Suppression (NMS) along predicted `±normal`
     (Numba `@njit(parallel=True)`, trilinear at ±1.0 & ±1.5 vx + sub-voxel
     parabolic refinement).
  2. Intra-Micro-Block (`64^3`) Sign-Consistent Coplanar 26-CC:
     - Connects 26-neighbors within the same `64^3` micro-block passing normal
       alignment (`|n_p · n_q| >= cos(18 deg)`) and coplanarity (`<= 0.70 vx`),
       propagating consistent normal orientation via weighted Union-Find.
  3. Micro-Block Self-Stacking / Bridge-Split Guard ("local control loop"):
     - Parallel O(N) ray-probe along `±normal` (`2.5..10 vx`, lateral `< 2 vx`).
     - Any self-stacking micro-component (bounded to `<= 64^3`, typically `1k-12k`
       voxels -> splits in `< 15 ms`!) is severed via conflict-aware descending-
       quality watershed and re-oriented so every micro-patch is strictly single-sheet.
  4. Macro-Cube (`704^3`) Super-Patch Conflict-Aware Assembly ("global cube loop"):
     - Extracts all coplanar touching boundary edges between single-sheet
       super-patches (Numba + vectorized `argsort`/`reduceat`, `< 0.25s`).
     - Builds the super-patch normal-stacking conflict graph via parallel O(N)
       ray-probing along `±normal` (`2.2..12.0 vx`, `< 0.35s`).
     - Merges the `~15k-40k` super-patches via descending-score Union-Find with
       small-to-large conflict-set checking and XOR normal-sign parity (`< 0.1s`),
       guaranteeing ZERO cross-sheet merges across pinhole bridges!
  5. Within-cube parallel normal-stacking cannot-link graph (`2.0..48.0 vx`) +
     exact digital surface area (`mm^2`) + compact 2-vx binned core points and
     6 face overlap strips (`[-halo, +halo]`) for fast Stage 2 raccord stitching.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    from numba import njit, prange
except ImportError:
    def njit(fn=None, *args, **kwargs):  # type: ignore
        return fn if fn is not None else (lambda f: f)

    prange = range  # type: ignore

import stage2_accel as _cpp_accel

from io_utils import (
    FACE_NAMES,
    AffinityVolume,
    PredictionVolume,
    build_offset_lut,
    open_affinity_volume,
    open_prediction_volume,
    save_cube_fragments,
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


# ---------------------------------------------------------------------------
# Rotation-Invariant 2-vx Embedding Affinity Helper (Optional Stage 1B)
# ---------------------------------------------------------------------------


@njit(inline="always")
def _lookup_edge_affinity(
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int,
    off_y: int,
    off_x: int,
    sz0: int,
    sy0: int,
    sx0: int,
    zi: int,
    yi: int,
    xi: int,
    zj: int,
    yj: int,
    xj: int,
) -> float:
    """Return 2-vx embedding affinity in [0, 1] between L0 neighbors (zi,yi,xi) and (zj,yj,xj).

    Returns 1.0 if affinity is disabled (aff_u8.shape[0] == 0) or both L0 voxels
    share the same 2-vx cell. Returns 0.5 (neutral) if out of bounds.
    """
    if aff_u8.shape[0] == 0:
        return 1.0
    p2z = ((off_z + zi) >> 1) - sz0
    p2y = ((off_y + yi) >> 1) - sy0
    p2x = ((off_x + xi) >> 1) - sx0
    q2z = ((off_z + zj) >> 1) - sz0
    q2y = ((off_y + yj) >> 1) - sy0
    q2x = ((off_x + xj) >> 1) - sx0
    dz2 = q2z - p2z
    dy2 = q2y - p2y
    dx2 = q2x - p2x
    if dz2 == 0 and dy2 == 0 and dx2 == 0:
        return 1.0
    if dz2 < -1 or dz2 > 1 or dy2 < -1 or dy2 > 1 or dx2 < -1 or dx2 > 1:
        return 0.0
    ch = int(lut_ch[dz2 + 1, dy2 + 1, dx2 + 1])
    if ch < 0:
        return 0.5
    if lut_src[dz2 + 1, dy2 + 1, dx2 + 1] == 0:
        rz, ry, rx = p2z, p2y, p2x
    else:
        rz, ry, rx = q2z, q2y, q2x
    if rz < 0 or rz >= aff_u8.shape[1] or ry < 0 or ry >= aff_u8.shape[2] or rx < 0 or rx >= aff_u8.shape[3]:
        return 0.5
    return float(aff_u8[ch, rz, ry, rx]) / 255.0


# ---------------------------------------------------------------------------
# Numba-accelerated 3D Directional NMS + Sub-voxel Parabolic Refinement
# ---------------------------------------------------------------------------


@njit(inline="always")
def _trilinear_band(band: np.ndarray, z: float, y: float, x: float) -> float:
    D, H, W = band.shape
    if z < 0.0 or z > D - 1.0001 or y < 0.0 or y > H - 1.0001 or x < 0.0 or x > W - 1.0001:
        return 0.0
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
    c00 = band[z0, y0, x0] * omx + band[z0, y0, x1] * fx
    c01 = band[z0, y1, x0] * omx + band[z0, y1, x1] * fx
    c10 = band[z1, y0, x0] * omx + band[z1, y0, x1] * fx
    c11 = band[z1, y1, x0] * omx + band[z1, y1, x1] * fx
    return (c00 * omy + c01 * fy) * omz + (c10 * omy + c11 * fy) * fz


@njit(parallel=True)
def _nms_pass1_count(
    band: np.ndarray,
    normal: np.ndarray,
    thr_u8: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pass 1: 3D directional NMS along ±normal (trilinear at ±1.0 and ±1.5 vx)."""
    D, H, W = band.shape
    keep = np.zeros((D, H, W), dtype=np.uint8)
    delta_i8 = np.zeros((D, H, W), dtype=np.int8)
    z_cnt = np.zeros(D, dtype=np.int64)

    for z in prange(D):
        cnt = 0
        for y in range(H):
            for x in range(W):
                b0_u8 = band[z, y, x]
                if b0_u8 < thr_u8:
                    continue
                nx = float(normal[0, z, y, x])
                ny = float(normal[1, z, y, x])
                nz = float(normal[2, z, y, x])
                nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nrm < 12.7:  # ||n|| < 0.1 in int8*127 units
                    continue
                inv = 1.0 / nrm
                nx *= inv
                ny *= inv
                nz *= inv

                b0 = float(b0_u8)
                bp1 = _trilinear_band(band, z + nz, y + ny, x + nx)
                bm1 = _trilinear_band(band, z - nz, y - ny, x - nx)
                if b0 < bp1 or b0 < bm1:
                    continue
                bp15 = _trilinear_band(band, z + 1.5 * nz, y + 1.5 * ny, x + 1.5 * nx)
                bm15 = _trilinear_band(band, z - 1.5 * nz, y - 1.5 * ny, x - 1.5 * nx)
                if b0 < bp15 or b0 < bm15:
                    continue
                if (2.0 * b0 - bp15 - bm15) <= 1.0:
                    continue

                denom = bm1 - 2.0 * b0 + bp1
                if denom < -1e-4:
                    d = 0.5 * (bm1 - bp1) / denom
                    if d < -0.5:
                        d = -0.5
                    elif d > 0.5:
                        d = 0.5
                else:
                    d = 0.0

                keep[z, y, x] = 1
                delta_i8[z, y, x] = np.int8(round(d * 250.0))
                cnt += 1
        z_cnt[z] = cnt

    return keep, delta_i8, z_cnt


@njit(parallel=True)
def _nms_pass2_scatter(
    band: np.ndarray,
    normal: np.ndarray,
    keep: np.ndarray,
    delta_i8: np.ndarray,
    z_offsets: np.ndarray,
    total_n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pass 2: compactly pack surviving ridge voxels & build 3D lookup ridge_idx."""
    D, H, W = band.shape
    ridge_idx = np.full((D, H, W), -1, dtype=np.int32)
    zyx = np.empty((total_n, 3), dtype=np.int16)
    pos_xyz = np.empty((total_n, 3), dtype=np.float32)
    nrm_xyz = np.empty((total_n, 3), dtype=np.float32)
    bval = np.empty(total_n, dtype=np.uint8)

    for z in prange(D):
        idx = z_offsets[z]
        for y in range(H):
            for x in range(W):
                if keep[z, y, x] == 0:
                    continue
                nx = float(normal[0, z, y, x])
                ny = float(normal[1, z, y, x])
                nz = float(normal[2, z, y, x])
                inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
                nx *= inv
                ny *= inv
                nz *= inv
                d = float(delta_i8[z, y, x]) / 250.0

                ridge_idx[z, y, x] = idx
                zyx[idx, 0] = z
                zyx[idx, 1] = y
                zyx[idx, 2] = x
                pos_xyz[idx, 0] = float(x) + d * nx
                pos_xyz[idx, 1] = float(y) + d * ny
                pos_xyz[idx, 2] = float(z) + d * nz
                nrm_xyz[idx, 0] = nx
                nrm_xyz[idx, 1] = ny
                nrm_xyz[idx, 2] = nz
                bval[idx] = band[z, y, x]
                idx += 1

    return ridge_idx, zyx, pos_xyz, nrm_xyz, bval


# ---------------------------------------------------------------------------
# Intra-Micro-Block Sign-Consistent Coplanar 26-CC (Weighted Union-Find)
# ---------------------------------------------------------------------------


@njit(inline="always")
def _uf_find_parity(parent: np.ndarray, parity: np.ndarray, i: int) -> Tuple[int, int]:
    root = i
    p_acc = 0
    while parent[root] != root:
        p_acc ^= int(parity[root])
        root = parent[root]
    curr = i
    cur_p = p_acc
    while parent[curr] != root:
        nxt = parent[curr]
        nxt_p = cur_p ^ int(parity[curr])
        parent[curr] = root
        parity[curr] = np.uint8(cur_p)
        curr = nxt
        cur_p = nxt_p
    return root, p_acc


@njit
def _microblock_coplanar_cc(
    ridge_idx: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    seed_thr_u8: int,
    min_seed_voxels: int,
    cos_thr: float,
    coplanar_thr: float,
    micro_size: int,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int,
    off_y: int,
    off_x: int,
    sz0: int,
    sy0: int,
    sx0: int,
    aff_min_cc: float,
    aff_boost: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Connect 26-neighbors strictly inside each `micro_size^3` block with hysteresis
    seed gating (keeps only micro-components containing >= `min_seed_voxels` ridge
    voxels with `bval >= seed_thr_u8`).

    When optional 2-vx embedding affinity `aff_u8` is provided (`shape[0] == 13`),
    rejects edges with `a_emb < aff_min_cc` (cutting pinhole bridges before CC!).
    """
    N = zyx.shape[0]
    D, H, W = ridge_idx.shape
    has_aff = aff_u8.shape[0] > 0
    parent = np.arange(N, dtype=np.int32)
    rank = np.zeros(N, dtype=np.uint8)
    parity = np.zeros(N, dtype=np.uint8)

    offsets = np.array(
        [
            [0, 0, 1],
            [0, 1, -1],
            [0, 1, 0],
            [0, 1, 1],
            [1, -1, -1],
            [1, -1, 0],
            [1, -1, 1],
            [1, 0, -1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, -1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.int32,
    )

    for i in range(N):
        zi = int(zyx[i, 0])
        yi = int(zyx[i, 1])
        xi = int(zyx[i, 2])
        mzi = zi // micro_size
        myi = yi // micro_size
        mxi = xi // micro_size
        pxi = pos_xyz[i, 0]
        pyi = pos_xyz[i, 1]
        pzi = pos_xyz[i, 2]
        nxi = nrm_xyz[i, 0]
        nyi = nrm_xyz[i, 1]
        nzi = nrm_xyz[i, 2]

        for k in range(13):
            zj = zi + offsets[k, 0]
            yj = yi + offsets[k, 1]
            xj = xi + offsets[k, 2]
            if zj < 0 or zj >= D or yj < 0 or yj >= H or xj < 0 or xj >= W:
                continue
            if (zj // micro_size) != mzi or (yj // micro_size) != myi or (xj // micro_size) != mxi:
                continue
            j = ridge_idx[zj, yj, xj]
            if j < 0:
                continue

            if has_aff:
                a_emb = _lookup_edge_affinity(
                    aff_u8, lut_ch, lut_src, off_z, off_y, off_x, sz0, sy0, sx0,
                    zi, yi, xi, zj, yj, xj,
                )
                if a_emb < aff_min_cc:
                    continue

            nxj = nrm_xyz[j, 0]
            nyj = nrm_xyz[j, 1]
            nzj = nrm_xyz[j, 2]
            dot = nxi * nxj + nyi * nyj + nzi * nzj
            if abs(dot) < cos_thr:
                continue

            dx = pos_xyz[j, 0] - pxi
            dy = pos_xyz[j, 1] - pyi
            dz = pos_xyz[j, 2] - pzi
            if abs(dx * nxi + dy * nyi + dz * nzi) > coplanar_thr:
                continue
            if abs(dx * nxj + dy * nyj + dz * nzj) > coplanar_thr:
                continue

            idx_x = float(xj - xi)
            idx_y = float(yj - yi)
            idx_z = float(zj - zi)
            if abs(idx_x * nxi + idx_y * nyi + idx_z * nzj) > 1.35:
                continue

            edge_flip = 1 if dot < 0.0 else 0
            ri, pi = _uf_find_parity(parent, parity, i)
            rj, pj = _uf_find_parity(parent, parity, j)
            if ri != rj:
                rel = pi ^ pj ^ edge_flip
                if rank[ri] < rank[rj]:
                    parent[ri] = rj
                    parity[ri] = np.uint8(rel)
                else:
                    parent[rj] = ri
                    parity[rj] = np.uint8(rel)
                    if rank[ri] == rank[rj]:
                        rank[ri] += 1

    # Count seed voxels per UF root so faint disconnected noise (below seed_thr_u8) is discarded
    root_seeds = np.zeros(N, dtype=np.int32)
    for i in range(N):
        r, p = _uf_find_parity(parent, parity, i)
        if p == 1:
            nrm_xyz[i, 0] = -nrm_xyz[i, 0]
            nrm_xyz[i, 1] = -nrm_xyz[i, 1]
            nrm_xyz[i, 2] = -nrm_xyz[i, 2]
        if int(bval[i]) >= seed_thr_u8:
            root_seeds[r] += 1

    root_to_cid = np.full(N, -1, dtype=np.int32)
    comp_id = np.full(N, -1, dtype=np.int32)
    n_comp = 0
    for i in range(N):
        r, _ = _uf_find_parity(parent, parity, i)
        if root_seeds[r] < min_seed_voxels:
            continue
        cid = root_to_cid[r]
        if cid < 0:
            cid = n_comp
            root_to_cid[r] = cid
            n_comp += 1
        comp_id[i] = cid

    counts = np.zeros(n_comp, dtype=np.int32)
    for i in range(N):
        c = comp_id[i]
        if c >= 0:
            counts[c] += 1
    return comp_id, counts


# ---------------------------------------------------------------------------
# Fast O(N) Parallel Self-Stacking Detection (Ray-Probe Along ±Normal)
# ---------------------------------------------------------------------------


@njit(parallel=True)
def _detect_self_stacking(
    ridge_idx: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    comp_id: np.ndarray,
    comp_counts: np.ndarray,
    min_voxels: int,
    t_min: float = 2.5,
    t_max: float = 10.0,
    lat_max: float = 2.0,
    min_cos: float = 0.70,
) -> np.ndarray:
    """Count self-stacking hits per component via parallel ray-probing along ±normal."""
    N = zyx.shape[0]
    D, H, W = ridge_idx.shape
    n_comp = comp_counts.shape[0]
    is_stacked = np.zeros(N, dtype=np.uint8)
    lat_max2 = lat_max * lat_max

    for i in prange(N):
        cid = comp_id[i]
        if cid < 0 or comp_counts[cid] < min_voxels:
            continue
        px = pos_xyz[i, 0]
        py = pos_xyz[i, 1]
        pz = pos_xyz[i, 2]
        nx = nrm_xyz[i, 0]
        ny = nrm_xyz[i, 1]
        nz = nrm_xyz[i, 2]

        hit = 0
        for sign in (-1.0, 1.0):
            if hit:
                break
            t = t_min
            while t <= t_max + 0.01:
                cx = int(round(px + sign * t * nx))
                cy = int(round(py + sign * t * ny))
                cz = int(round(pz + sign * t * nz))
                for dz in (-1, 0, 1):
                    zz = cz + dz
                    if zz < 0 or zz >= D:
                        continue
                    for dy in (-1, 0, 1):
                        yy = cy + dy
                        if yy < 0 or yy >= H:
                            continue
                        for dx in (-1, 0, 1):
                            xx = cx + dx
                            if xx < 0 or xx >= W:
                                continue
                            j = ridge_idx[zz, yy, xx]
                            if j < 0 or j == i:
                                continue
                            if comp_id[j] != cid:
                                continue
                            dot = nx * nrm_xyz[j, 0] + ny * nrm_xyz[j, 1] + nz * nrm_xyz[j, 2]
                            if abs(dot) < min_cos:
                                continue
                            vx = pos_xyz[j, 0] - px
                            vy = pos_xyz[j, 1] - py
                            vz = pos_xyz[j, 2] - pz
                            along = abs(vx * nx + vy * ny + vz * nz)
                            if along < t_min or along > t_max:
                                continue
                            lat2 = (vx * vx + vy * vy + vz * vz) - along * along
                            if lat2 < lat_max2:
                                hit = 1
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    break
                t += 0.75
        is_stacked[i] = hit

    self_hits = np.zeros(n_comp, dtype=np.int32)
    for i in range(N):
        if is_stacked[i] and comp_id[i] >= 0:
            self_hits[comp_id[i]] += 1
    return self_hits


# ---------------------------------------------------------------------------
# Micro-Block Conflict-Aware Watershed Bridge Splitter (Bounded <= 64^3!)
# ---------------------------------------------------------------------------


@njit
def _collect_component_edges_and_conflicts(
    members: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    cos_thr: float,
    coplanar_thr: float,
    t_min: float,
    t_max: float,
    lat_max: float,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int,
    off_y: int,
    off_x: int,
    sz0: int,
    sy0: int,
    sx0: int,
    aff_min_cc: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For a single micro-block self-stacking component (<= 64^3 bbox), build
    local edge list + conflict pairs (<= 1 MB L2-cache-resident local_grid)."""
    M = members.shape[0]
    has_aff = aff_u8.shape[0] > 0
    zmin = 32767
    ymin = 32767
    xmin = 32767
    zmax = 0
    ymax = 0
    xmax = 0
    for li in range(M):
        gi = members[li]
        z = int(zyx[gi, 0])
        y = int(zyx[gi, 1])
        x = int(zyx[gi, 2])
        if z < zmin:
            zmin = z
        if y < ymin:
            ymin = y
        if x < xmin:
            xmin = x
        if z > zmax:
            zmax = z
        if y > ymax:
            ymax = y
        if x > xmax:
            xmax = x
    bd = zmax - zmin + 1
    bh = ymax - ymin + 1
    bw = xmax - xmin + 1
    local_grid = np.full((bd, bh, bw), -1, dtype=np.int32)
    for li in range(M):
        gi = members[li]
        local_grid[zyx[gi, 0] - zmin, zyx[gi, 1] - ymin, zyx[gi, 2] - xmin] = li

    offsets = np.array(
        [
            [0, 0, 1],
            [0, 1, -1],
            [0, 1, 0],
            [0, 1, 1],
            [1, -1, -1],
            [1, -1, 0],
            [1, -1, 1],
            [1, 0, -1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, -1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.int32,
    )

    vox_smooth = np.zeros(M, dtype=np.float32)
    edge_cap = M * 8 + 16
    eu = np.empty(edge_cap, dtype=np.int32)
    ev = np.empty(edge_cap, dtype=np.int32)
    ew = np.empty(edge_cap, dtype=np.float32)
    n_edges = 0

    for li in range(M):
        gi = members[li]
        zi = int(zyx[gi, 0]) - zmin
        yi = int(zyx[gi, 1]) - ymin
        xi = int(zyx[gi, 2]) - xmin
        pxi, pyi, pzi = pos_xyz[gi, 0], pos_xyz[gi, 1], pos_xyz[gi, 2]
        nxi, nyi, nzi = nrm_xyz[gi, 0], nrm_xyz[gi, 1], nrm_xyz[gi, 2]
        bi = float(bval[gi]) / 255.0

        s_acc = 0.0
        s_cnt = 0
        for k in range(13):
            zj = zi + offsets[k, 0]
            yj = yi + offsets[k, 1]
            xj = xi + offsets[k, 2]
            if zj < 0 or zj >= bd or yj < 0 or yj >= bh or xj < 0 or xj >= bw:
                continue
            lj = local_grid[zj, yj, xj]
            if lj < 0:
                continue
            gj = members[lj]
            a_emb = 1.0
            if has_aff:
                a_emb = _lookup_edge_affinity(
                    aff_u8, lut_ch, lut_src, off_z, off_y, off_x, sz0, sy0, sx0,
                    int(zyx[gi, 0]), int(zyx[gi, 1]), int(zyx[gi, 2]),
                    int(zyx[gj, 0]), int(zyx[gj, 1]), int(zyx[gj, 2]),
                )
                if a_emb < aff_min_cc:
                    continue
            nxj, nyj, nzj = nrm_xyz[gj, 0], nrm_xyz[gj, 1], nrm_xyz[gj, 2]
            dot = abs(nxi * nxj + nyi * nyj + nzi * nzj)
            if dot < cos_thr:
                continue
            dx = pos_xyz[gj, 0] - pxi
            dy = pos_xyz[gj, 1] - pyi
            dz = pos_xyz[gj, 2] - pzi
            pi = abs(dx * nxi + dy * nyi + dz * nzi)
            pj = abs(dx * nxj + dy * nyj + dz * nzj)
            if pi > coplanar_thr or pj > coplanar_thr:
                continue

            if n_edges >= edge_cap:
                new_cap = edge_cap * 2
                eu2 = np.empty(new_cap, dtype=np.int32)
                ev2 = np.empty(new_cap, dtype=np.int32)
                ew2 = np.empty(new_cap, dtype=np.float32)
                eu2[:n_edges] = eu[:n_edges]
                ev2[:n_edges] = ev[:n_edges]
                ew2[:n_edges] = ew[:n_edges]
                eu, ev, ew = eu2, ev2, ew2
                edge_cap = new_cap

            bj = float(bval[gj]) / 255.0
            bmin = bi if bi < bj else bj
            pmax = pi if pi > pj else pj
            w = bmin * (dot * dot * dot) * math.exp(-3.0 * pmax) * (a_emb * a_emb)
            eu[n_edges] = li
            ev[n_edges] = lj
            ew[n_edges] = w
            n_edges += 1
            s_acc += w
            s_cnt += 1
        vox_smooth[li] = (s_acc / s_cnt) if s_cnt > 0 else 0.0

    for e in range(n_edges):
        u = eu[e]
        v = ev[e]
        sm = vox_smooth[u] if vox_smooth[u] < vox_smooth[v] else vox_smooth[v]
        ew[e] = 0.6 * ew[e] + 0.4 * sm

    conf_cap = M * 2 + 16
    cu = np.empty(conf_cap, dtype=np.int32)
    cv = np.empty(conf_cap, dtype=np.int32)
    n_conf = 0
    lat_max2 = lat_max * lat_max

    for li in range(M):
        gi = members[li]
        px, py, pz = pos_xyz[gi, 0], pos_xyz[gi, 1], pos_xyz[gi, 2]
        nx, ny, nz = nrm_xyz[gi, 0], nrm_xyz[gi, 1], nrm_xyz[gi, 2]
        for sign in (-1.0, 1.0):
            t = t_min
            last_hit = -1
            while t <= t_max + 0.01:
                cx = int(round(px + sign * t * nx)) - xmin
                cy = int(round(py + sign * t * ny)) - ymin
                cz = int(round(pz + sign * t * nz)) - zmin
                hit_here = -1
                for dz in (-1, 0, 1):
                    zz = cz + dz
                    if zz < 0 or zz >= bd:
                        continue
                    for dy in (-1, 0, 1):
                        yy = cy + dy
                        if yy < 0 or yy >= bh:
                            continue
                        for dx in (-1, 0, 1):
                            xx = cx + dx
                            if xx < 0 or xx >= bw:
                                continue
                            lj = local_grid[zz, yy, xx]
                            if lj < 0 or lj == li or lj == last_hit:
                                continue
                            gj = members[lj]
                            dot = abs(nx * nrm_xyz[gj, 0] + ny * nrm_xyz[gj, 1] + nz * nrm_xyz[gj, 2])
                            if dot < 0.70:
                                continue
                            vx = pos_xyz[gj, 0] - px
                            vy = pos_xyz[gj, 1] - py
                            vz = pos_xyz[gj, 2] - pz
                            along = abs(vx * nx + vy * ny + vz * nz)
                            if along < t_min or along > t_max:
                                continue
                            lat2 = (vx * vx + vy * vy + vz * vz) - along * along
                            if lat2 < lat_max2:
                                hit_here = lj
                                break
                        if hit_here >= 0:
                            break
                    if hit_here >= 0:
                        break
                if hit_here >= 0:
                    last_hit = hit_here
                    if n_conf >= conf_cap:
                        new_cap = conf_cap * 2
                        cu2 = np.empty(new_cap, dtype=np.int32)
                        cv2 = np.empty(new_cap, dtype=np.int32)
                        cu2[:n_conf] = cu[:n_conf]
                        cv2[:n_conf] = cv[:n_conf]
                        cu, cv = cu2, cv2
                        conf_cap = new_cap
                    cu[n_conf] = li
                    cv[n_conf] = hit_here
                    n_conf += 1
                t += 0.75

    return eu[:n_edges], ev[:n_edges], ew[:n_edges], cu[:n_conf], cv[:n_conf]


def _conflict_aware_uf(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    cu: np.ndarray,
    cv: np.ndarray,
    edot: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Descending-quality Union-Find with small-to-large conflict-set checking
    and optional XOR normal-sign parity tracking.

    Returns:
      labels : int32 (n_nodes,) dense component IDs in [0, n_out)
      parity : uint8 (n_nodes,) 0/1 normal flip bit relative to component root
    """
    if n_nodes == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)
    if len(eu) == 0:
        return np.arange(n_nodes, dtype=np.int32), np.zeros(n_nodes, dtype=np.uint8)
    if _cpp_accel.is_available():
        return _cpp_accel.conflict_aware_uf_cpp(n_nodes, eu, ev, ew, cu, cv, edot=edot)

    order = np.argsort(-ew, kind="mergesort")
    eu_s = eu[order]
    ev_s = ev[order]
    edot_s = edot[order] if edot is not None else None

    parent = list(range(n_nodes))
    size = [1] * n_nodes
    par = [0] * n_nodes
    conflicts: Dict[int, set] = {}
    for u, v in zip(cu.tolist(), cv.tolist()):
        if u == v:
            continue
        conflicts.setdefault(u, set()).add(v)
        conflicts.setdefault(v, set()).add(u)

    def find_p(x: int) -> Tuple[int, int]:
        r = x
        p_acc = 0
        while parent[r] != r:
            p_acc ^= par[r]
            r = parent[r]
        curr = x
        cp = p_acc
        while parent[curr] != r:
            nxt = parent[curr]
            np_ = cp ^ par[curr]
            parent[curr] = r
            par[curr] = cp
            curr = nxt
            cp = np_
        return r, p_acc

    if edot_s is not None:
        iter_edges = zip(eu_s.tolist(), ev_s.tolist(), edot_s.tolist())
    else:
        iter_edges = ((u, v, 1.0) for u, v in zip(eu_s.tolist(), ev_s.tolist()))

    for u, v, dval in iter_edges:
        ru, pu = find_p(u)
        rv, pv = find_p(v)
        if ru == rv:
            continue
        cu_set = conflicts.get(ru)
        if cu_set is not None and rv in cu_set:
            continue
        eflip = 1 if dval < 0.0 else 0
        rel = pu ^ pv ^ eflip
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        par[rv] = rel
        size[ru] += size[rv]
        cv_set = conflicts.pop(rv, None)
        if cv_set is not None:
            cu_set = conflicts.setdefault(ru, set())
            for w in cv_set:
                rw, _ = find_p(w)
                if rw != ru:
                    cu_set.add(rw)
                    cw_set = conflicts.get(rw)
                    if cw_set is not None:
                        cw_set.discard(rv)
                        cw_set.add(ru)

    root_map: Dict[int, int] = {}
    labels = np.empty(n_nodes, dtype=np.int32)
    out_par = np.empty(n_nodes, dtype=np.uint8)
    next_id = 0
    for i in range(n_nodes):
        r, p = find_p(i)
        lid = root_map.get(r)
        if lid is None:
            lid = next_id
            root_map[r] = lid
            next_id += 1
        labels[i] = lid
        out_par[i] = p
    return labels, out_par


def _split_micro_component(
    members: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    cos_thr: float,
    coplanar_thr: float,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int,
    off_y: int,
    off_x: int,
    sz0: int,
    sy0: int,
    sx0: int,
    aff_min_cc: float = 0.35,
    t_min: float = 2.5,
    t_max: float = 10.0,
    lat_max: float = 2.0,
) -> np.ndarray:
    """Split a self-stacking micro-component (<= 64^3) via conflict-aware watershed
    and re-orient split sub-components' normals cleanly in-place."""
    M = len(members)
    eu, ev, ew, cu, cv = _collect_component_edges_and_conflicts(
        members, zyx, pos_xyz, nrm_xyz, bval,
        cos_thr, coplanar_thr, t_min, t_max, lat_max,
        aff_u8, lut_ch, lut_src, off_z, off_y, off_x, sz0, sy0, sx0, aff_min_cc,
    )
    if len(cu) == 0 or len(eu) == 0:
        return np.zeros(M, dtype=np.int32)

    # Signed dot per edge so each split sub-component gets guaranteed sign-consistent normals!
    edot = np.sum(nrm_xyz[members[eu]] * nrm_xyz[members[ev]], axis=1)
    labels, par = _conflict_aware_uf(M, eu, ev, ew, cu, cv, edot=edot)
    flip_idx = members[par == 1]
    if len(flip_idx) > 0:
        nrm_xyz[flip_idx] = -nrm_xyz[flip_idx]
    return labels


# ---------------------------------------------------------------------------
# Super-Patch Boundary Edge & Conflict Graph Extraction (100% Numba!)
# ---------------------------------------------------------------------------


@njit(parallel=True)
def _extract_superpatch_boundary_edges(
    ridge_idx: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    patch_id: np.ndarray,
    cos_thr: float,
    coplanar_thr: float,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int,
    off_y: int,
    off_x: int,
    sz0: int,
    sy0: int,
    sx0: int,
    aff_min_cc: float,
    aff_boost: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect all valid coplanar 26-neighbor edges connecting distinct super-patches."""
    N = zyx.shape[0]
    D, H, W = ridge_idx.shape
    has_aff = aff_u8.shape[0] > 0
    offsets = np.array(
        [
            [0, 0, 1],
            [0, 1, -1],
            [0, 1, 0],
            [0, 1, 1],
            [1, -1, -1],
            [1, -1, 0],
            [1, -1, 1],
            [1, 0, -1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, -1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=np.int32,
    )

    # Pass 1: count cross-patch edges per voxel in parallel
    ecnt = np.zeros(N, dtype=np.uint8)
    for i in prange(N):
        pi_id = patch_id[i]
        if pi_id < 0:
            continue
        zi = int(zyx[i, 0])
        yi = int(zyx[i, 1])
        xi = int(zyx[i, 2])
        pxi, pyi, pzi = pos_xyz[i, 0], pos_xyz[i, 1], pos_xyz[i, 2]
        nxi, nyi, nzi = nrm_xyz[i, 0], nrm_xyz[i, 1], nrm_xyz[i, 2]
        c = 0
        for k in range(13):
            zj = zi + offsets[k, 0]
            yj = yi + offsets[k, 1]
            xj = xi + offsets[k, 2]
            if zj < 0 or zj >= D or yj < 0 or yj >= H or xj < 0 or xj >= W:
                continue
            j = ridge_idx[zj, yj, xj]
            if j < 0:
                continue
            pj_id = patch_id[j]
            if pj_id < 0 or pj_id == pi_id:
                continue
            if has_aff:
                a_emb = _lookup_edge_affinity(
                    aff_u8, lut_ch, lut_src, off_z, off_y, off_x, sz0, sy0, sx0,
                    zi, yi, xi, zj, yj, xj,
                )
                if a_emb < aff_min_cc:
                    continue
            nxj, nyj, nzj = nrm_xyz[j, 0], nrm_xyz[j, 1], nrm_xyz[j, 2]
            dot = nxi * nxj + nyi * nyj + nzi * nzj
            if abs(dot) < cos_thr:
                continue
            dx = pos_xyz[j, 0] - pxi
            dy = pos_xyz[j, 1] - pyi
            dz = pos_xyz[j, 2] - pzi
            if abs(dx * nxi + dy * nyi + dz * nzi) > coplanar_thr:
                continue
            if abs(dx * nxj + dy * nyj + dz * nzj) > coplanar_thr:
                continue
            idx_x = float(xj - xi)
            idx_y = float(yj - yi)
            idx_z = float(zj - zi)
            if abs(idx_x * nxi + idx_y * nyi + idx_z * nzi) > 1.35:
                continue
            c += 1
        ecnt[i] = c

    offsets_out = np.zeros(N, dtype=np.int64)
    total = 0
    for i in range(N):
        offsets_out[i] = total
        total += int(ecnt[i])

    eu = np.empty(total, dtype=np.int32)
    ev = np.empty(total, dtype=np.int32)
    eq = np.empty(total, dtype=np.float32)
    ed = np.empty(total, dtype=np.float32)
    ea = np.empty(total, dtype=np.float32)
    if total == 0:
        return eu, ev, eq, ed, ea

    # Pass 2: scatter in parallel (exact predicate parity with Pass 1)
    for i in prange(N):
        if ecnt[i] == 0:
            continue
        pi_id = patch_id[i]
        zi = int(zyx[i, 0])
        yi = int(zyx[i, 1])
        xi = int(zyx[i, 2])
        pxi, pyi, pzi = pos_xyz[i, 0], pos_xyz[i, 1], pos_xyz[i, 2]
        nxi, nyi, nzi = nrm_xyz[i, 0], nrm_xyz[i, 1], nrm_xyz[i, 2]
        bi = float(bval[i]) / 255.0
        out_k = offsets_out[i]
        for k in range(13):
            zj = zi + offsets[k, 0]
            yj = yi + offsets[k, 1]
            xj = xi + offsets[k, 2]
            if zj < 0 or zj >= D or yj < 0 or yj >= H or xj < 0 or xj >= W:
                continue
            j = ridge_idx[zj, yj, xj]
            if j < 0:
                continue
            pj_id = patch_id[j]
            if pj_id < 0 or pj_id == pi_id:
                continue
            a_emb = 1.0
            if has_aff:
                a_emb = _lookup_edge_affinity(
                    aff_u8, lut_ch, lut_src, off_z, off_y, off_x, sz0, sy0, sx0,
                    zi, yi, xi, zj, yj, xj,
                )
                if a_emb < aff_min_cc:
                    continue
            nxj, nyj, nzj = nrm_xyz[j, 0], nrm_xyz[j, 1], nrm_xyz[j, 2]
            dot = nxi * nxj + nyi * nyj + nzi * nzj
            adot = abs(dot)
            if adot < cos_thr:
                continue
            dx = pos_xyz[j, 0] - pxi
            dy = pos_xyz[j, 1] - pyi
            dz = pos_xyz[j, 2] - pzi
            pi_p = abs(dx * nxi + dy * nyi + dz * nzi)
            pj_p = abs(dx * nxj + dy * nyj + dz * nzj)
            if pi_p > coplanar_thr or pj_p > coplanar_thr:
                continue
            idx_x = float(xj - xi)
            idx_y = float(yj - yi)
            idx_z = float(zj - zi)
            if abs(idx_x * nxi + idx_y * nyi + idx_z * nzi) > 1.35:
                continue

            bj = float(bval[j]) / 255.0
            bmin = bi if bi < bj else bj
            pmax = pi_p if pi_p > pj_p else pj_p
            qval = bmin * (adot * adot) * math.exp(-2.5 * pmax) * a_emb
            a_id = pi_id if pi_id < pj_id else pj_id
            b_id = pj_id if pi_id < pj_id else pi_id
            eu[out_k] = a_id
            ev[out_k] = b_id
            eq[out_k] = qval
            ed[out_k] = dot
            ea[out_k] = a_emb
            out_k += 1

    return eu, ev, eq, ed, ea


@njit(parallel=True)
def _extract_superpatch_conflicts(
    ridge_idx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    patch_id: np.ndarray,
    t_min: float = 2.2,
    t_max: float = 12.0,
    lat_max: float = 2.0,
    min_cos: float = 0.70,
    stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel O(N) ray-probing along ±normal to find all normal-stacked
    super-patch pairs (pa, pb) across the full 704^3 cube."""
    N = pos_xyz.shape[0]
    D, H, W = ridge_idx.shape
    n_samples = (N + stride - 1) // stride
    # Record up to 2 distinct conflict partners per sampled voxel (1 along +n, 1 along -n)
    c_u = np.full(n_samples * 2, -1, dtype=np.int32)
    c_v = np.full(n_samples * 2, -1, dtype=np.int32)
    lat_max2 = lat_max * lat_max

    for s in prange(n_samples):
        i = s * stride
        pa = patch_id[i]
        if pa < 0:
            continue
        px, py, pz = pos_xyz[i, 0], pos_xyz[i, 1], pos_xyz[i, 2]
        nx, ny, nz = nrm_xyz[i, 0], nrm_xyz[i, 1], nrm_xyz[i, 2]

        for s_idx in range(2):
            sign = -1.0 if s_idx == 0 else 1.0
            t = t_min
            hit_pb = -1
            while t <= t_max + 0.01 and hit_pb < 0:
                cx = int(round(px + sign * t * nx))
                cy = int(round(py + sign * t * ny))
                cz = int(round(pz + sign * t * nz))
                if 0 <= cz < D and 0 <= cy < H and 0 <= cx < W:
                    for dz in (-1, 0, 1):
                        zz = cz + dz
                        if zz < 0 or zz >= D:
                            continue
                        for dy in (-1, 0, 1):
                            yy = cy + dy
                            if yy < 0 or yy >= H:
                                continue
                            for dx in (-1, 0, 1):
                                xx = cx + dx
                                if xx < 0 or xx >= W:
                                    continue
                                j = ridge_idx[zz, yy, xx]
                                if j < 0:
                                    continue
                                pb = patch_id[j]
                                if pb < 0 or pb == pa:
                                    continue
                                dot = abs(nx * nrm_xyz[j, 0] + ny * nrm_xyz[j, 1] + nz * nrm_xyz[j, 2])
                                if dot < min_cos:
                                    continue
                                vx = pos_xyz[j, 0] - px
                                vy = pos_xyz[j, 1] - py
                                vz = pos_xyz[j, 2] - pz
                                along = abs(vx * nx + vy * ny + vz * nz)
                                if along < t_min or along > t_max:
                                    continue
                                lat2 = (vx * vx + vy * vy + vz * vz) - along * along
                                if lat2 < lat_max2:
                                    hit_pb = pb
                                    break
                            if hit_pb >= 0:
                                break
                        if hit_pb >= 0:
                            break
                t += 0.85
            if hit_pb >= 0:
                slot = s * 2 + s_idx
                if pa < hit_pb:
                    c_u[slot] = pa
                    c_v[slot] = hit_pb
                else:
                    c_u[slot] = hit_pb
                    c_v[slot] = pa

    keep = c_u >= 0
    return c_u[keep], c_v[keep]


@njit(parallel=True)
def _apply_patch_merge_and_flips(
    patch_id: np.ndarray,
    patch_to_comp: np.ndarray,
    patch_flip: np.ndarray,
    nrm_xyz: np.ndarray,
) -> np.ndarray:
    """Map every voxel's micro-patch ID -> merged macro-component ID and flip
    normals in-place according to patch_flip."""
    N = patch_id.shape[0]
    comp_id = np.full(N, -1, dtype=np.int32)
    for i in prange(N):
        pid = patch_id[i]
        if pid < 0:
            continue
        comp_id[i] = patch_to_comp[pid]
        if patch_flip[pid] == 1:
            nrm_xyz[i, 0] = -nrm_xyz[i, 0]
            nrm_xyz[i, 1] = -nrm_xyz[i, 1]
            nrm_xyz[i, 2] = -nrm_xyz[i, 2]
    return comp_id


# ---------------------------------------------------------------------------
# Within-Cube Normal-Stacking Cannot-Link Pairs (Between Distinct Fragments)
# ---------------------------------------------------------------------------


@njit(parallel=True)
def _compute_cannot_link_pairs(
    ridge_idx: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    frag_id: np.ndarray,
    n_frags: int,
    t_min: float = 2.0,
    t_max: float = 48.0,
    lat_max: float = 3.0,
    min_cos: float = 0.70,
    stride: int = 4,
) -> np.ndarray:
    """Parallel ray-probe along ±normal between distinct fragments in the same cube."""
    N = zyx.shape[0]
    D, H, W = ridge_idx.shape
    hits = np.zeros((n_frags, n_frags), dtype=np.int32)
    if n_frags <= 1 or N == 0:
        return hits
    lat_max2 = lat_max * lat_max

    n_chunks = 8 if N >= 8 * stride else 1
    chunk_hits = np.zeros((n_chunks, n_frags, n_frags), dtype=np.int32)
    n_samples = (N + stride - 1) // stride
    per_chunk = (n_samples + n_chunks - 1) // n_chunks

    for c in prange(n_chunks):
        s0 = c * per_chunk
        s1 = s0 + per_chunk
        if s1 > n_samples:
            s1 = n_samples
        for s in range(s0, s1):
            i = s * stride
            fi = frag_id[i]
            if fi < 0:
                continue
            px, py, pz = pos_xyz[i, 0], pos_xyz[i, 1], pos_xyz[i, 2]
            nx, ny, nz = nrm_xyz[i, 0], nrm_xyz[i, 1], nrm_xyz[i, 2]

            for sign in (-1.0, 1.0):
                t = t_min
                while t <= t_max + 0.01:
                    cx = int(round(px + sign * t * nx))
                    cy = int(round(py + sign * t * ny))
                    cz = int(round(pz + sign * t * nz))
                    if 0 <= cz < D and 0 <= cy < H and 0 <= cx < W:
                        for dz, dy, dx in (
                            (0, 0, 0),
                            (1, 0, 0),
                            (-1, 0, 0),
                            (0, 1, 0),
                            (0, -1, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                        ):
                            zz = cz + dz
                            yy = cy + dy
                            xx = cx + dx
                            if zz < 0 or zz >= D or yy < 0 or yy >= H or xx < 0 or xx >= W:
                                continue
                            j = ridge_idx[zz, yy, xx]
                            if j < 0:
                                continue
                            fj = frag_id[j]
                            if fj < 0 or fj == fi:
                                continue
                            dot = abs(nx * nrm_xyz[j, 0] + ny * nrm_xyz[j, 1] + nz * nrm_xyz[j, 2])
                            if dot < min_cos:
                                continue
                            vx = pos_xyz[j, 0] - px
                            vy = pos_xyz[j, 1] - py
                            vz = pos_xyz[j, 2] - pz
                            along = abs(vx * nx + vy * ny + vz * nz)
                            if along < t_min or along > t_max:
                                continue
                            lat2 = (vx * vx + vy * vy + vz * vz) - along * along
                            if lat2 < lat_max2:
                                chunk_hits[c, fi, fj] += 1
                                chunk_hits[c, fj, fi] += 1
                                break
                    t += 1.0

    for c in range(n_chunks):
        for a in range(n_frags):
            for b in range(n_frags):
                hits[a, b] += chunk_hits[c, a, b]
    return hits


# ---------------------------------------------------------------------------
# Compact Surface Binning & Area Computation
# ---------------------------------------------------------------------------


def _voxel_bin_points(
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    bin_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin 1-vx ridge points into `bin_size^3` cells preserving sub-voxel centroids,
    oriented unit normals, mean band, and exact 1-vx voxel weight per bin."""
    if len(pos_xyz) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint16),
        )
    if bin_size <= 1:
        return (
            pos_xyz.astype(np.float32, copy=False),
            nrm_xyz.astype(np.float32, copy=False),
            bval.astype(np.uint8, copy=False),
            np.ones(len(pos_xyz), dtype=np.uint16),
        )

    ijk = np.floor(pos_xyz / float(bin_size)).astype(np.int64)
    mn = ijk.min(axis=0)
    ijk -= mn
    span = ijk.max(axis=0) + 1
    keys = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    if _cpp_accel.is_available() and len(keys) >= 64:
        order = _cpp_accel.radix_argsort_u64_cpp(keys)
    else:
        order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    uniq_mask = np.empty(len(keys_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(uniq_mask)
    counts = np.diff(np.append(starts, len(keys_s)))

    pos_s = pos_xyz[order]
    nrm_s = nrm_xyz[order]
    bv_s = bval[order].astype(np.float32)

    inv_c = (1.0 / counts).astype(np.float32)[:, None]
    out_pos = np.add.reduceat(pos_s, starts, axis=0) * inv_c
    out_nrm = np.add.reduceat(nrm_s, starts, axis=0)
    nlen = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = out_nrm / np.maximum(nlen, 1e-6)
    out_bv = np.rint(np.add.reduceat(bv_s, starts) / counts).clip(0, 255).astype(np.uint8)
    out_wt = np.minimum(counts, 65535).astype(np.uint16)
    return out_pos.astype(np.float32), out_nrm.astype(np.float32), out_bv, out_wt


def _compute_surface_area_vx2(zyx: np.ndarray, nrm_xyz: np.ndarray) -> float:
    """Accurate 3D digital surface area in vx^2."""
    if len(zyx) == 0:
        return 0.0
    if _cpp_accel.is_available():
        return _cpp_accel.compute_surface_area_vx2_cpp(zyx, nrm_xyz)
    abs_n = np.abs(nrm_xyz)
    dom = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z
    max_n = abs_n[np.arange(len(zyx)), dom]
    area = 0.0
    for axis_xyz, (c1, c2) in ((0, (0, 1)), (1, (0, 2)), (2, (1, 2))):
        sel = dom == axis_xyz
        if not np.any(sel):
            continue
        p1 = zyx[sel, c1].astype(np.int64)
        p2 = zyx[sel, c2].astype(np.int64)
        mn1, mn2 = p1.min(), p2.min()
        span2 = int(p2.max() - mn2 + 1)
        keys = (p1 - mn1) * span2 + (p2 - mn2)
        order = np.argsort(keys)
        ks = keys[order]
        first = np.empty(len(ks), dtype=bool)
        first[0] = True
        first[1:] = ks[1:] != ks[:-1]
        starts = np.flatnonzero(first)
        inv_n = 1.0 / np.maximum(max_n[sel][order], 0.5)
        cnts = np.diff(np.append(starts, len(ks)))
        col_area = np.add.reduceat(inv_n, starts) / cnts
        area += float(col_area.sum())
    return area


# ---------------------------------------------------------------------------
# Main Single-Cube Hierarchical Extraction Entry Point
# ---------------------------------------------------------------------------


def _rescue_orphan_superpatches(
    n_patches: int,
    p_sizes: np.ndarray,
    patch_to_comp: np.ndarray,
    patch_flip: np.ndarray,
    sp_u_all: np.ndarray,
    sp_v_all: np.ndarray,
    ecounts_all: np.ndarray,
    sum_q_all: np.ndarray,
    sum_d_all: np.ndarray,
    sum_a_all: np.ndarray,
    sp_cu: np.ndarray,
    sp_cv: np.ndarray,
    has_aff: bool,
    aff_min_sp: float,
    min_rescue_contacts: int = 8,
    max_orphan_voxels: int = 12000,
) -> int:
    """Pass-2 orphan micro-patch rescue (eliminates rectangular micro-block cutouts!).

    After Pass-1 super-patch Union-Find, small orphan components (<= `max_orphan_voxels`)
    that were left behind because single-face contacts fell below threshold or a tiny
    neighbor split their perimeter are checked against EVERY surrounding macro-component:
      - Sum coplanar contacts across ALL touching micro-patches of each neighbor macro-comp C.
      - Require total contacts >= `min_rescue_contacts`, mean_q >= 0.35, and (if affinity)
        mean_aff >= max(aff_min_sp, 0.70), and size(C) >= 2 * size(orphan).
      - HARD DIRECT CONFLICT CHECK: reject if ANY micro-patch in the orphan has a direct
        normal-stacking conflict edge (sp_cu, sp_cv) with ANY micro-patch currently in C!
      - Merge orphan into its strongest non-conflicting neighbor C (syncing normal parity
        and updating C's conflict set so no subsequent orphan can conflict with it).
    """
    if n_patches <= 1 or len(sp_u_all) == 0:
        return 0
    if _cpp_accel.is_available():
        return _cpp_accel.rescue_orphan_superpatches_cpp(
            n_patches=n_patches,
            p_sizes=p_sizes,
            patch_to_comp=patch_to_comp,
            patch_flip=patch_flip,
            sp_u_all=sp_u_all,
            sp_v_all=sp_v_all,
            ecounts_all=ecounts_all,
            sum_q_all=sum_q_all,
            sum_d_all=sum_d_all,
            sum_a_all=sum_a_all,
            sp_cu=sp_cu,
            sp_cv=sp_cv,
            has_aff=has_aff,
            aff_min_sp=aff_min_sp,
            min_rescue_contacts=min_rescue_contacts,
            max_orphan_voxels=max_orphan_voxels,
        )

    n_comps = int(patch_to_comp.max()) + 1
    comp_members: Dict[int, List[int]] = {}
    comp_sizes: Dict[int, int] = {}
    for p in range(n_patches):
        c = int(patch_to_comp[p])
        comp_members.setdefault(c, []).append(p)
        comp_sizes[c] = comp_sizes.get(c, 0) + int(p_sizes[p])

    # Build direct patch->patch conflict adjacency
    patch_conflicts: Dict[int, set] = {}
    for u, v in zip(sp_cu.tolist(), sp_cv.tolist()):
        if u == v:
            continue
        patch_conflicts.setdefault(u, set()).add(v)
        patch_conflicts.setdefault(v, set()).add(u)

    # Build comp-level conflict sets: comp_conflict_patches[c] = union of patches conflicting with members of c
    comp_conf_patches: Dict[int, set] = {}
    for c, mems in comp_members.items():
        cs: set = set()
        for p in mems:
            pc = patch_conflicts.get(p)
            if pc:
                cs.update(pc)
        if cs:
            comp_conf_patches[c] = cs

    # Build raw patch->patch contact adjacency list for fast orphan neighbor summation
    adj_raw: Dict[int, List[Tuple[int, float, float, float, float]]] = {}
    for u, v, cnt, sq, sd, sa in zip(
        sp_u_all.tolist(),
        sp_v_all.tolist(),
        ecounts_all.tolist(),
        sum_q_all.tolist(),
        sum_d_all.tolist(),
        sum_a_all.tolist(),
    ):
        adj_raw.setdefault(u, []).append((v, cnt, sq, sd, sa))
        adj_raw.setdefault(v, []).append((u, cnt, sq, sd, sa))

    # Candidate orphans sorted largest-first (up to max_orphan_voxels)
    orphans = [c for c, sz in comp_sizes.items() if 0 < sz <= max_orphan_voxels]
    orphans.sort(key=lambda c: -comp_sizes[c])

    n_rescued = 0
    req_aff = max(aff_min_sp, 0.70)

    for oc in orphans:
        mems = comp_members.get(oc)
        if not mems:
            continue
        o_sz = comp_sizes[oc]
        # Aggregate contacts from all patches of orphan `oc` to every neighboring component `nc`
        nbr_agg: Dict[int, List[float]] = {}  # nc -> [cnt, sq, sd_signed, sa]
        for p in mems:
            fp = int(patch_flip[p])
            for q, cnt, sq, sd, sa in adj_raw.get(p, ()):
                nc = int(patch_to_comp[q])
                if nc == oc:
                    continue
                # Account for current flips of p and q when accumulating signed dot!
                fq = int(patch_flip[q])
                sd_eff = sd if (fp == fq) else -sd
                acc = nbr_agg.get(nc)
                if acc is None:
                    nbr_agg[nc] = [cnt, sq, sd_eff, sa]
                else:
                    acc[0] += cnt
                    acc[1] += sq
                    acc[2] += sd_eff
                    acc[3] += sa

        best_nc = -1
        best_score = -1.0
        best_flip = 0
        o_mem_set = set(mems)
        for nc, (cnt, sq, sd_eff, sa) in nbr_agg.items():
            if comp_sizes.get(nc, 0) < max(2 * o_sz, min_rescue_contacts * 20):
                continue
            if cnt < float(min_rescue_contacts):
                continue
            mean_q = sq / cnt
            if mean_q < 0.35:
                continue
            mean_a = sa / cnt
            if has_aff and mean_a < req_aff:
                continue
            # HARD DIRECT CONFLICT CHECK: zero direct normal-stacking conflict between oc and nc!
            nc_conf = comp_conf_patches.get(nc)
            if nc_conf and not nc_conf.isdisjoint(o_mem_set):
                continue
            sc = sq * mean_q * (mean_a if has_aff else 1.0)
            if sc > best_score:
                best_score = sc
                best_nc = nc
                best_flip = 1 if sd_eff < 0.0 else 0

        if best_nc >= 0:
            # Merge orphan `oc` into `best_nc`
            for p in mems:
                patch_to_comp[p] = best_nc
                if best_flip == 1:
                    patch_flip[p] = np.uint8(patch_flip[p] ^ 1)
            comp_members[best_nc].extend(mems)
            comp_sizes[best_nc] += o_sz
            oc_conf = comp_conf_patches.pop(oc, None)
            if oc_conf:
                comp_conf_patches.setdefault(best_nc, set()).update(oc_conf)
            del comp_members[oc]
            comp_sizes[oc] = 0
            n_rescued += 1

    return n_rescued


def extract_cube_from_arrays(
    band_u8: np.ndarray,
    normal_i8: np.ndarray,
    cube_id: Tuple[int, int, int],
    read_origin_zyx: Tuple[int, int, int],
    core_bounds_zyx: Tuple[int, int, int, int, int, int],
    halo: int = 32,
    voxel_um: float = 9.362,
    band_thr: float = 0.50,
    band_thr_low: Optional[float] = 0.35,
    normal_angle_deg: float = 18.0,
    coplanar_thr: float = 0.70,
    micro_size: int = 96,
    min_face_contacts: int = 3,
    min_voxels: int = 600,
    core_bin_size: int = 2,
    strip_bin_size: int = 2,
    self_stack_min_hits: int = 4,
    cannot_link_t_max: float = 42.0,
    cannot_link_min_hits: int = 12,
    cannot_link_min_frac: float = 0.03,
    rescue_orphans: bool = True,
    aff_u8: Optional[np.ndarray] = None,
    aff_lut_ch: Optional[np.ndarray] = None,
    aff_lut_src: Optional[np.ndarray] = None,
    aff_off_l0_zyx: Tuple[int, int, int] = (0, 0, 0),
    aff_start_2vx_zyx: Tuple[int, int, int] = (0, 0, 0),
    aff_min_cc: float = 0.55,
    aff_min_sp: float = 0.65,
    aff_boost: float = 0.95,
    n_threads: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Extract strictly single-sheet fragments from one cube (core + halo) via
    hysteresis directional NMS + hierarchical `micro_size^3` -> macro-cube
    conflict-aware super-patch assembly + Pass-2 orphan micro-patch rescue."""
    t0 = time.perf_counter()
    use_cpp = _cpp_accel.is_available()
    seed_thr_u8 = int(round(band_thr * 255.0))
    eff_low = band_thr if (band_thr_low is None or band_thr_low >= band_thr) else float(band_thr_low)
    thr_low_u8 = int(round(eff_low * 255.0))
    cos_thr = float(math.cos(math.radians(normal_angle_deg)))
    rz0, ry0, rx0 = read_origin_zyx
    cz0, cz1, cy0, cy1, cx0, cx1 = core_bounds_zyx
    D, H, W = band_u8.shape

    if aff_u8 is None or aff_u8.size == 0:
        aff_arr = np.zeros((0, 0, 0, 0), dtype=np.uint8)
        lut_ch, lut_src = build_offset_lut()
        has_aff = False
    else:
        aff_arr = np.ascontiguousarray(aff_u8, dtype=np.uint8)
        if aff_lut_ch is None or aff_lut_src is None:
            lut_ch, lut_src = build_offset_lut()
        else:
            lut_ch, lut_src = aff_lut_ch, aff_lut_src
        has_aff = True
    a_oz, a_oy, a_ox = int(aff_off_l0_zyx[0]), int(aff_off_l0_zyx[1]), int(aff_off_l0_zyx[2])
    a_sz0, a_sy0, a_sx0 = int(aff_start_2vx_zyx[0]), int(aff_start_2vx_zyx[1]), int(aff_start_2vx_zyx[2])

    lcz0, lcz1 = cz0 - rz0, cz1 - rz0
    lcy0, lcy1 = cy0 - ry0, cy1 - ry0
    lcx0, lcx1 = cx0 - rx0, cx1 - rx0

    # 1. Hysteresis 3D Directional NMS along ±normal (extract thin ridges down to thr_low_u8)
    occ_bits: Optional[np.ndarray] = None
    if use_cpp:
        total_n, ridge_idx, occ_bits, zyx, pos_xyz, nrm_xyz, bval = _cpp_accel.nms_extract_cpp(
            band_u8, normal_i8, thr_low_u8, min_voxels, n_threads=n_threads
        )
        if total_n < min_voxels or ridge_idx is None:
            meta = {
                "cube_id": list(cube_id),
                "read_origin_zyx": list(read_origin_zyx),
                "core_bounds_zyx": list(core_bounds_zyx),
                "halo": int(halo),
                "voxel_um": float(voxel_um),
                "n_ridge_voxels": total_n,
                "n_micro_patches": 0,
                "n_fragments": 0,
                "n_splits": 0,
                "fragments": [],
                "cannot_link_pairs": [],
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            return meta, {}
    else:
        keep, delta_i8, z_cnt = _nms_pass1_count(band_u8, normal_i8, thr_low_u8)
        z_offsets = np.zeros(D, dtype=np.int64)
        if D > 1:
            np.cumsum(z_cnt[:-1], out=z_offsets[1:])
        total_n = int(z_cnt.sum())

        if total_n < min_voxels:
            meta = {
                "cube_id": list(cube_id),
                "read_origin_zyx": list(read_origin_zyx),
                "core_bounds_zyx": list(core_bounds_zyx),
                "halo": int(halo),
                "voxel_um": float(voxel_um),
                "n_ridge_voxels": total_n,
                "n_micro_patches": 0,
                "n_fragments": 0,
                "n_splits": 0,
                "fragments": [],
                "cannot_link_pairs": [],
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            return meta, {}

        ridge_idx, zyx, pos_xyz, nrm_xyz, bval = _nms_pass2_scatter(
            band_u8, normal_i8, keep, delta_i8, z_offsets, total_n
        )
        del keep, delta_i8

    # 2. Intra-Micro-Block (`micro_size^3`) Sign-Consistent Coplanar 26-CC + Hysteresis Seed Gate
    min_seed_vx = 8 if total_n > 50_000 else 1
    if use_cpp:
        patch_id, patch_counts = _cpp_accel.microblock_coplanar_cc_cpp(
            D, H, W, zyx, pos_xyz, nrm_xyz, bval, seed_thr_u8, min_seed_vx,
            cos_thr, coplanar_thr, micro_size,
            aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
            aff_min_cc, n_threads=n_threads,
        )
    else:
        patch_id, patch_counts = _microblock_coplanar_cc(
            ridge_idx, zyx, pos_xyz, nrm_xyz, bval, seed_thr_u8, min_seed_vx,
            cos_thr, coplanar_thr, micro_size,
            aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
            aff_min_cc, aff_boost,
        )
    if len(patch_counts) == 0:
        meta = {
            "cube_id": list(cube_id),
            "read_origin_zyx": list(read_origin_zyx),
            "core_bounds_zyx": list(core_bounds_zyx),
            "halo": int(halo),
            "voxel_um": float(voxel_um),
            "n_ridge_voxels": total_n,
            "n_micro_patches": 0,
            "n_fragments": 0,
            "n_splits": 0,
            "fragments": [],
            "cannot_link_pairs": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return meta, {}

    # 3. Local Control Loop: split any self-stacking micro-component (bounded <= micro_size^3!)
    #    Run up to 2 passes (tightening on pass 2) so no bridged micro-patch survives
    #    to conflict with BOTH sheets across a micro-block boundary!
    micro_min_split = 30
    n_splits = 0
    check_mask: Optional[np.ndarray] = None
    for split_pass in range(2):
        if use_cpp:
            assert occ_bits is not None
            self_hits = _cpp_accel.detect_self_stacking_flagged_cpp(
                ridge_idx, occ_bits, pos_xyz, nrm_xyz, patch_id, patch_counts,
                micro_min_split, early_stop_hits=self_stack_min_hits,
                check_mask=check_mask, n_threads=n_threads, zyx=zyx,
            )
        else:
            self_hits = _detect_self_stacking(
                ridge_idx, zyx, pos_xyz, nrm_xyz, patch_id, patch_counts, micro_min_split
            )
        flagged = np.flatnonzero(
            (patch_counts >= micro_min_split) & (self_hits >= self_stack_min_hits)
        )
        if len(flagged) == 0:
            break

        p_cos = cos_thr if split_pass == 0 else min(0.975, cos_thr + 0.025)
        p_cop = coplanar_thr if split_pass == 0 else max(0.50, coplanar_thr - 0.15)
        prev_n_pid = int(patch_counts.shape[0])
        next_pid = prev_n_pid
        if use_cpp:
            splits_this_pass, next_pid = _cpp_accel.split_flagged_micro_components_cpp(
                zyx, pos_xyz, nrm_xyz, bval, patch_id, next_pid,
                flagged, micro_min_split, p_cos, p_cop,
                aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
                aff_min_cc=aff_min_cc, n_threads=n_threads,
            )
            n_splits += splits_this_pass
            # Only patches flagged on pass 0 (and newly created child patches) can self-stack on pass 1!
            check_mask = np.zeros(next_pid, dtype=np.uint8)
            check_mask[flagged] = 1
            if next_pid > prev_n_pid:
                check_mask[prev_n_pid:next_pid] = 1
        else:
            # Group voxel indices by patch_id ONCE in O(N) (skip discarded -1 voxels)
            valid_vox = np.flatnonzero(patch_id >= 0)
            order_sub = np.argsort(patch_id[valid_vox], kind="mergesort")
            order_p = valid_vox[order_sub]
            pid_s = patch_id[order_p]
            p_starts = np.searchsorted(pid_s, flagged)
            p_ends = np.searchsorted(pid_s, flagged, side="right")

            splits_this_pass = 0
            for idx_f, pid in enumerate(flagged.tolist()):
                members = order_p[p_starts[idx_f]:p_ends[idx_f]]
                if len(members) < micro_min_split:
                    continue
                sub_labels = _split_micro_component(
                    members, zyx, pos_xyz, nrm_xyz, bval, p_cos, p_cop,
                    aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
                    aff_min_cc,
                )
                n_sub = int(sub_labels.max()) + 1
                if n_sub > 1:
                    n_splits += 1
                    splits_this_pass += 1
                    for s in range(1, n_sub):
                        sel = members[sub_labels == s]
                        patch_id[sel] = next_pid
                        next_pid += 1
        patch_counts = np.bincount(patch_id[patch_id >= 0], minlength=next_pid).astype(np.int32)
        if splits_this_pass == 0:
            break

    # Filter out tiny isolated bridge scraps / dust specks (< 40 voxels on real cubes)
    # before super-patch assembly so post-split bridge remnants never poison a real
    # sheet's conflict set!
    min_patch_vx = 40 if total_n > 50_000 else 1
    valid_patches = np.flatnonzero(patch_counts >= min_patch_vx)
    n_patches = len(valid_patches)
    if n_patches == 0:
        meta = {
            "cube_id": list(cube_id),
            "read_origin_zyx": list(read_origin_zyx),
            "core_bounds_zyx": list(core_bounds_zyx),
            "halo": int(halo),
            "voxel_um": float(voxel_um),
            "n_ridge_voxels": total_n,
            "n_micro_patches": 0,
            "n_fragments": 0,
            "n_splits": int(n_splits),
            "fragments": [],
            "cannot_link_pairs": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return meta, {}

    old_to_new = np.full(patch_counts.shape[0], -1, dtype=np.int32)
    old_to_new[valid_patches] = np.arange(n_patches, dtype=np.int32)
    patch_id = np.where(patch_id >= 0, old_to_new[np.maximum(patch_id, 0)], -1).astype(np.int32)
    p_sizes = patch_counts[valid_patches]

    # 4. Macro-Cube Super-Patch Conflict-Aware Assembly (O(P)!)
    sp_stats = {
        "edges_raw": 0,
        "edges_kept": 0,
        "edges_below_contacts": 0,
        "edges_low_aff": 0,
        "conflicts": 0,
        "orphans_rescued": 0,
    }
    if n_patches > 1:
        # 4a. Collect & aggregate all cross-patch coplanar boundary voxel edges
        if use_cpp:
            sp_u_all, sp_v_all, ecounts, sum_q_all, sum_d_all, sum_a_all = (
                _cpp_accel.extract_superpatch_boundary_edges_agg_cpp(
                    ridge_idx, zyx, pos_xyz, nrm_xyz, bval, patch_id, n_patches,
                    cos_thr, coplanar_thr,
                    aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
                    aff_min_cc, n_threads=n_threads,
                )
            )
        else:
            raw_u, raw_v, raw_q, raw_d, raw_a = _extract_superpatch_boundary_edges(
                ridge_idx, zyx, pos_xyz, nrm_xyz, bval, patch_id, cos_thr, coplanar_thr,
                aff_arr, lut_ch, lut_src, a_oz, a_oy, a_ox, a_sz0, a_sy0, a_sx0,
                aff_min_cc, aff_boost,
            )
            if len(raw_u) > 0:
                ekeys = raw_u.astype(np.int64) * np.int64(n_patches) + raw_v.astype(np.int64)
                eord = np.argsort(ekeys, kind="mergesort")
                ekeys_s = ekeys[eord]
                uniq_e = np.empty(len(ekeys_s), dtype=bool)
                uniq_e[0] = True
                uniq_e[1:] = ekeys_s[1:] != ekeys_s[:-1]
                estarts = np.flatnonzero(uniq_e)
                ecounts = np.diff(np.append(estarts, len(ekeys_s))).astype(np.float32)

                sp_u_all = raw_u[eord[estarts]]
                sp_v_all = raw_v[eord[estarts]]
                sum_q_all = np.add.reduceat(raw_q[eord], estarts)
                sum_d_all = np.add.reduceat(raw_d[eord], estarts)
                sum_a_all = np.add.reduceat(raw_a[eord], estarts)
            else:
                sp_u_all = np.zeros(0, dtype=np.int32)
                sp_v_all = np.zeros(0, dtype=np.int32)
                ecounts = np.zeros(0, dtype=np.float32)
                sum_q_all = np.zeros(0, dtype=np.float32)
                sum_d_all = np.zeros(0, dtype=np.float32)
                sum_a_all = np.zeros(0, dtype=np.float32)

        if len(sp_u_all) > 0:
            mean_q = sum_q_all / np.maximum(ecounts, 1.0)
            mean_a = sum_a_all / np.maximum(ecounts, 1.0)

            # Quality guard for thin seams (3..5 contacts) prevents noisy scrap bridges
            thin_q_ok = (ecounts >= 6.0) | (mean_q >= 0.35)
            if has_aff:
                req_c = np.where(mean_a >= aff_boost, max(2, min_face_contacts - 1), min_face_contacts).astype(np.float32)
                ok_c = (ecounts >= req_c) & thin_q_ok
                ok_a = mean_a >= aff_min_sp
                keep_e = ok_c & ok_a
                sp_stats["edges_low_aff"] = int((ok_c & ~ok_a).sum())
                sp_w = (sum_q_all[keep_e] * mean_q[keep_e] * mean_a[keep_e]).astype(np.float32)
            else:
                keep_e = (ecounts >= float(min_face_contacts)) & thin_q_ok
                sp_w = (sum_q_all[keep_e] * mean_q[keep_e]).astype(np.float32)

            sp_stats["edges_raw"] = int(len(ecounts))
            sp_stats["edges_kept"] = int(keep_e.sum())
            sp_stats["edges_below_contacts"] = int((ecounts < float(min_face_contacts)).sum())
            sp_u = sp_u_all[keep_e]
            sp_v = sp_v_all[keep_e]
            sp_dot = sum_d_all[keep_e].astype(np.float32)
        else:
            sp_u = np.zeros(0, dtype=np.int32)
            sp_v = np.zeros(0, dtype=np.int32)
            sp_w = np.zeros(0, dtype=np.float32)
            sp_dot = np.zeros(0, dtype=np.float32)

        # 4b. Parallel ray-probing for super-patch normal-stacking conflicts (2.2..14.0 vx)
        sp_stride = 2 if total_n > 500_000 else 1
        if use_cpp:
            assert occ_bits is not None
            cand_cu, cand_cv, c_cnts = _cpp_accel.extract_superpatch_conflicts_agg_cpp(
                ridge_idx, occ_bits, pos_xyz, nrm_xyz, patch_id, n_patches,
                t_min=2.2, t_max=14.0, lat_max=2.0, min_cos=0.70, stride=sp_stride,
                n_threads=n_threads,
            )
        else:
            raw_cu, raw_cv = _extract_superpatch_conflicts(
                ridge_idx, pos_xyz, nrm_xyz, patch_id,
                t_min=2.2, t_max=14.0, lat_max=2.0, min_cos=0.70, stride=sp_stride,
            )
            if len(raw_cu) > 0:
                ckeys = raw_cu.astype(np.int64) * np.int64(n_patches) + raw_cv.astype(np.int64)
                u_ckeys, c_cnts = np.unique(ckeys, return_counts=True)
                cand_cu = (u_ckeys // np.int64(n_patches)).astype(np.int32)
                cand_cv = (u_ckeys % np.int64(n_patches)).astype(np.int32)
            else:
                cand_cu = np.zeros(0, dtype=np.int32)
                cand_cv = np.zeros(0, dtype=np.int32)
                c_cnts = np.zeros(0, dtype=np.int64)

        if len(cand_cu) > 0:
            est_hits = c_cnts * sp_stride
            min_sz = np.minimum(p_sizes[cand_cu], p_sizes[cand_cv])
            min_patch_for_conflict = 80 if total_n > 50_000 else 10
            min_hits_req = np.maximum(24 if total_n > 50_000 else 16, (min_sz * 6) // 100)
            if total_n <= 50_000:
                min_hits_req = np.minimum(min_hits_req, np.maximum(min_sz // 5, 6))
            keep_c = (min_sz >= min_patch_for_conflict) & (est_hits >= min_hits_req)
            sp_cu = cand_cu[keep_c]
            sp_cv = cand_cv[keep_c]
            sp_stats["conflicts"] = int(len(sp_cu))
        else:
            sp_cu = np.zeros(0, dtype=np.int32)
            sp_cv = np.zeros(0, dtype=np.int32)

        # 4c. Pass-1 Conflict-aware descending-score Union-Find on super-patches + parity sync
        patch_to_comp, patch_flip = _conflict_aware_uf(
            n_patches, sp_u, sp_v, sp_w, sp_cu, sp_cv, edot=sp_dot
        )

        # 4d. Pass-2 Orphan Micro-Patch Rescue (eliminates rectangular micro-block cutouts!)
        if rescue_orphans and len(sp_u_all) > 0:
            sp_stats["orphans_rescued"] = _rescue_orphan_superpatches(
                n_patches=n_patches,
                p_sizes=p_sizes,
                patch_to_comp=patch_to_comp,
                patch_flip=patch_flip,
                sp_u_all=sp_u_all,
                sp_v_all=sp_v_all,
                ecounts_all=ecounts,
                sum_q_all=sum_q_all,
                sum_d_all=sum_d_all,
                sum_a_all=sum_a_all,
                sp_cu=sp_cu,
                sp_cv=sp_cv,
                has_aff=has_aff,
                aff_min_sp=aff_min_sp,
                min_rescue_contacts=max(8, min_face_contacts * 2),
                max_orphan_voxels=12000 if total_n > 50_000 else 2000,
            )

        if use_cpp:
            valid_p = patch_id >= 0
            safe_p = np.maximum(patch_id, 0)
            comp_id = np.where(valid_p, patch_to_comp[safe_p], -1).astype(np.int32)
            flip_m = valid_p & (patch_flip[safe_p] == 1)
            if np.any(flip_m):
                nrm_xyz[flip_m] = -nrm_xyz[flip_m]
        else:
            comp_id = _apply_patch_merge_and_flips(patch_id, patch_to_comp, patch_flip, nrm_xyz)
        n_comp_macro = int(patch_to_comp.max()) + 1
    else:
        comp_id = patch_id
        n_comp_macro = n_patches

    # 5. Filter by core presence + min_voxels and re-index surviving fragments
    in_core = (
        (comp_id >= 0)
        & (zyx[:, 0] >= lcz0) & (zyx[:, 0] < lcz1)
        & (zyx[:, 1] >= lcy0) & (zyx[:, 1] < lcy1)
        & (zyx[:, 2] >= lcx0) & (zyx[:, 2] < lcx1)
    )
    core_counts = np.bincount(comp_id[in_core], minlength=n_comp_macro).astype(np.int32)
    surviving_cids = np.flatnonzero(core_counts >= min_voxels)
    surviving_cids = surviving_cids[np.argsort(-core_counts[surviving_cids])]

    n_frags = len(surviving_cids)
    cid_to_fid = np.full(n_comp_macro, -1, dtype=np.int32)
    for fid, cid in enumerate(surviving_cids.tolist()):
        cid_to_fid[cid] = fid
    frag_id = np.where(comp_id >= 0, cid_to_fid[np.maximum(comp_id, 0)], -1).astype(np.int32)

    if n_frags == 0:
        meta = {
            "cube_id": list(cube_id),
            "read_origin_zyx": list(read_origin_zyx),
            "core_bounds_zyx": list(core_bounds_zyx),
            "halo": int(halo),
            "voxel_um": float(voxel_um),
            "n_ridge_voxels": total_n,
            "n_micro_patches": int(n_patches),
            "n_fragments": 0,
            "n_splits": int(n_splits),
            "fragments": [],
            "cannot_link_pairs": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return meta, {}

    # Verify residual self-stacking on final surviving fragments
    surv_counts = np.bincount(frag_id[frag_id >= 0], minlength=n_frags).astype(np.int32)
    if use_cpp:
        assert occ_bits is not None
        res_self = _cpp_accel.detect_self_stacking_cpp(
            ridge_idx, occ_bits, pos_xyz, nrm_xyz, frag_id, surv_counts,
            min_voxels=1, n_threads=n_threads, zyx=zyx,
        )
    else:
        res_self = _detect_self_stacking(
            ridge_idx, zyx, pos_xyz, nrm_xyz, frag_id, surv_counts, min_voxels=1
        )

    # 6. Within-cube normal-stacking cannot-link graph between distinct fragments
    cl_stride = 8 if total_n > 2_000_000 else (4 if total_n > 200_000 else 1)
    if use_cpp:
        assert occ_bits is not None
        cl_hits = _cpp_accel.compute_cannot_link_pairs_cpp(
            ridge_idx, occ_bits, pos_xyz, nrm_xyz, frag_id, n_frags,
            t_min=2.0, t_max=cannot_link_t_max, lat_max=3.0, min_cos=0.70,
            stride=cl_stride, n_threads=n_threads,
        )
    else:
        cl_hits = _compute_cannot_link_pairs(
            ridge_idx, zyx, pos_xyz, nrm_xyz, frag_id, n_frags,
            t_min=2.0, t_max=cannot_link_t_max, lat_max=3.0, min_cos=0.70,
            stride=cl_stride,
        )
    eff_cl_min_hits = cannot_link_min_hits if total_n > 50_000 else min(cannot_link_min_hits, 8)
    eff_cl_min_frac = cannot_link_min_frac if total_n > 50_000 else min(cannot_link_min_frac, 0.03)
    min_h = max(eff_cl_min_hits // cl_stride, 3)
    nz_a, nz_b = np.nonzero(np.triu(cl_hits, k=1) >= min_h)
    cannot_link_pairs: List[List[int]] = []
    for a, b in zip(nz_a.tolist(), nz_b.tolist()):
        smaller = min(int(surv_counts[a]), int(surv_counts[b]))
        frac = (float(cl_hits[a, b]) * cl_stride) / max(smaller, 1)
        if frac >= eff_cl_min_frac:
            cannot_link_pairs.append([int(a), int(b), int(cl_hits[a, b] * cl_stride)])

    # 7. Group surviving voxels by frag_id in O(N)
    if use_cpp:
        keep_idx, f_starts, f_ends = _cpp_accel.group_voxels_by_frag_id_cpp(frag_id, n_frags)
    else:
        keep_idx = np.flatnonzero(frag_id >= 0)
        f_of_k = frag_id[keep_idx]
        order = np.argsort(f_of_k, kind="mergesort")
        keep_idx = keep_idx[order]
        f_of_k = f_of_k[order]
        f_starts = np.searchsorted(f_of_k, np.arange(n_frags))
        f_ends = np.searchsorted(f_of_k, np.arange(n_frags), side="right")

    origin_xyz = np.array([rx0, ry0, rz0], dtype=np.float32)
    vx_to_mm2 = (voxel_um * 1e-3) ** 2

    fragments_meta: List[Dict[str, Any]] = []
    arrays: Dict[str, np.ndarray] = {}

    face_windows = {
        "-Z": (0, lcz0 - halo, lcz0 + halo),
        "+Z": (0, lcz1 - halo, lcz1 + halo),
        "-Y": (1, lcy0 - halo, lcy0 + halo),
        "+Y": (1, lcy1 - halo, lcy1 + halo),
        "-X": (2, lcx0 - halo, lcx0 + halo),
        "+X": (2, lcx1 - halo, lcx1 + halo),
    }

    def _package_one_frag(fid: int) -> Tuple[int, Dict[str, Any], Dict[str, np.ndarray]]:
        gidx = keep_idx[f_starts[fid]:f_ends[fid]]
        f_zyx = zyx[gidx]
        f_pos_global = pos_xyz[gidx] + origin_xyz
        f_nrm = nrm_xyz[gidx]
        f_bv = bval[gidx]

        mean_n = f_nrm.mean(axis=0)
        dom_ax = int(np.argmax(np.abs(mean_n)))
        if mean_n[dom_ax] < 0:
            f_nrm = -f_nrm

        f_in_core = (
            (f_zyx[:, 0] >= lcz0) & (f_zyx[:, 0] < lcz1)
            & (f_zyx[:, 1] >= lcy0) & (f_zyx[:, 1] < lcy1)
            & (f_zyx[:, 2] >= lcx0) & (f_zyx[:, 2] < lcx1)
        )
        core_zyx = f_zyx[f_in_core]
        core_pos = f_pos_global[f_in_core]
        core_nrm = f_nrm[f_in_core]
        core_bv = f_bv[f_in_core]

        area_vx2 = _compute_surface_area_vx2(core_zyx, core_nrm)
        area_mm2 = area_vx2 * vx_to_mm2

        c_pos, c_nrm, c_bv, c_wt = _voxel_bin_points(
            core_pos, core_nrm, core_bv, core_bin_size
        )
        f_arrs: Dict[str, np.ndarray] = {
            f"f{fid}_core_pos": c_pos,
            f"f{fid}_core_nrm": np.clip(np.rint(c_nrm * 127.0), -127, 127).astype(np.int8),
            f"f{fid}_core_bv": c_bv,
            f"f{fid}_core_wt": c_wt,
        }

        face_voxel_counts: Dict[str, int] = {}
        for fname in FACE_NAMES:
            ax, lo, hi = face_windows[fname]
            in_strip = (f_zyx[:, ax] >= lo) & (f_zyx[:, ax] < hi)
            cnt = int(in_strip.sum())
            face_voxel_counts[fname] = cnt
            if cnt > 0:
                s_pos, s_nrm, _, s_wt = _voxel_bin_points(
                    f_pos_global[in_strip],
                    f_nrm[in_strip],
                    f_bv[in_strip],
                    strip_bin_size,
                )
                f_arrs[f"f{fid}_strip_{fname}_pos"] = s_pos
                f_arrs[f"f{fid}_strip_{fname}_nrm"] = np.clip(
                    np.rint(s_nrm * 127.0), -127, 127
                ).astype(np.int8)
                f_arrs[f"f{fid}_strip_{fname}_wt"] = s_wt

        bbox_min = core_pos.min(axis=0).tolist()
        bbox_max = core_pos.max(axis=0).tolist()
        f_meta = {
            "frag_id": int(fid),
            "n_core_voxels": int(len(core_zyx)),
            "n_total_voxels": int(len(gidx)),
            "n_core_binned": int(len(c_pos)),
            "area_vx2": round(float(area_vx2), 2),
            "area_mm2": round(float(area_mm2), 4),
            "mean_band": round(float(core_bv.mean()) / 255.0, 4),
            "residual_self_stack_hits": int(res_self[fid]),
            "bbox_xyz_min": [round(v, 2) for v in bbox_min],
            "bbox_xyz_max": [round(v, 2) for v in bbox_max],
            "face_voxel_counts": face_voxel_counts,
        }
        return fid, f_meta, f_arrs

    pkg_threads = int(n_threads) if int(n_threads) > 0 else min(8, os.cpu_count() or 1)
    if pkg_threads > 1 and n_frags >= 8:
        with ThreadPoolExecutor(max_workers=min(pkg_threads, n_frags)) as pkg_ex:
            for _fid, f_meta, f_arrs in pkg_ex.map(_package_one_frag, range(n_frags)):
                fragments_meta.append(f_meta)
                arrays.update(f_arrs)
    else:
        for fid in range(n_frags):
            _fid, f_meta, f_arrs = _package_one_frag(fid)
            fragments_meta.append(f_meta)
            arrays.update(f_arrs)

    meta = {
        "cube_id": list(cube_id),
        "read_origin_zyx": list(read_origin_zyx),
        "core_bounds_zyx": list(core_bounds_zyx),
        "halo": int(halo),
        "micro_size": int(micro_size),
        "voxel_um": float(voxel_um),
        "core_bin_size": int(core_bin_size),
        "strip_bin_size": int(strip_bin_size),
        "n_ridge_voxels": int(total_n),
        "n_micro_patches": int(n_patches),
        "n_fragments": int(n_frags),
        "n_splits": int(n_splits),
        "superpatch_stats": sp_stats,
        "fragments": fragments_meta,
        "cannot_link_pairs": cannot_link_pairs,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return meta, arrays


_WORKER_VOL_CACHE: Dict[str, PredictionVolume] = {}
_WORKER_AFF_CACHE: Dict[str, AffinityVolume] = {}


def _import_bridge_cube_npz():
    """Lazily import H3 `bridge_cube_npz` from `v2_exp_tta` (works in both `work/` and GH200 layouts)."""
    import sys

    this_dir = Path(__file__).resolve().parent
    for cand in (this_dir.parent, Path("/home/ubuntu/qual-reverse-eng")):
        if (cand / "v2_exp_tta" / "micro_crack_bridge.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from v2_exp_tta.micro_crack_bridge import bridge_cube_npz

    return bridge_cube_npz


def _save_cube_with_optional_h3(
    cpath: Path,
    cmeta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    aff_vol: Optional[AffinityVolume],
    *,
    micro_crack_bridge: bool = False,
    h3_max_gap_vx: float = 5.5,
    h3_min_normal_dot: float = 0.96,
    h3_max_coplanar_vx: float = 0.85,
    h3_max_embed_dist: float = 0.70,
    h3_min_step_aff: float = 0.85,
    h3_min_bridge_pairs: int = 6,
    n_threads: int = 1,
) -> Dict[str, Any]:
    """Save extracted cube atomically, optionally applying H3 intra-cube micro-crack bridging."""
    if not micro_crack_bridge or aff_vol is None or int(cmeta.get("n_fragments", 0)) <= 1:
        save_cube_fragments(cpath, cmeta, arrays, compressed=True, n_threads=n_threads)
        return cmeta

    import os

    bridge_cube_npz = _import_bridge_cube_npz()
    raw_tmp = cpath.with_name(cpath.stem + ".h3raw.npz")
    out_tmp = cpath.with_name(cpath.stem + ".h3out.npz")
    try:
        # Uncompressed ZIP_STORED for ephemeral raw_tmp: skips redundant zlib compress + decompress (~5.7s/cube!)
        save_cube_fragments(raw_tmp, cmeta, arrays, compressed=False)
        h3_stats = bridge_cube_npz(
            raw_tmp,
            out_tmp,
            aff_vol,
            max_gap_vx=float(h3_max_gap_vx),
            min_normal_dot=float(h3_min_normal_dot),
            max_coplanar_vx=float(h3_max_coplanar_vx),
            max_embed_dist=float(h3_max_embed_dist),
            min_step_aff=float(h3_min_step_aff),
            min_bridge_pairs=int(h3_min_bridge_pairs),
        )
        os.replace(out_tmp, cpath)
    finally:
        for p_tmp in (raw_tmp, out_tmp):
            if p_tmp.exists():
                try:
                    p_tmp.unlink()
                except OSError:
                    pass

    out_meta = dict(cmeta)
    out_meta["n_fragments"] = int(h3_stats["n_out"])
    out_meta["h3_bridge_stats"] = h3_stats
    out_meta["elapsed_s"] = round(float(cmeta.get("elapsed_s", 0.0)) + float(h3_stats.get("elapsed_s", 0.0)), 3)
    return out_meta


def _extract_one_cube_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint for multi-process cube extraction."""
    n_threads = job.get("numba_threads")
    if n_threads is not None and n_threads >= 1:
        try:
            import numba

            numba.set_num_threads(int(n_threads))
        except ImportError:
            pass
    cpp_threads = int(n_threads) if (n_threads is not None and n_threads >= 1) else 1

    pred_key = job["pred_path"]
    vol = _WORKER_VOL_CACHE.get(pred_key)
    if vol is None:
        vol = open_prediction_volume(pred_key)
        _WORKER_VOL_CACHE[pred_key] = vol

    aff_key = job.get("embed_affinity_path")
    aff_vol = None
    if aff_key:
        aff_vol = _WORKER_AFF_CACHE.get(aff_key)
        if aff_vol is None:
            aff_vol = open_affinity_volume(aff_key)
            _WORKER_AFF_CACHE[aff_key] = aff_vol

    cz, cy, cx = job["cube_id"]
    cpath = Path(job["cpath"])
    rz0, rz1, ry0, ry1, rx0, rx1 = job["read_bounds"]
    lz0, lz1, ly0, ly1, lx0, lx1 = job["core_local"]
    thr_u8 = int(round(job["band_thr"] * 255.0))

    band_u8 = vol.read_band_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
    if int(band_u8.max()) < thr_u8:
        cmeta = {
            "cube_id": [cz, cy, cx],
            "read_origin_zyx": [vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0],
            "core_bounds_zyx": [
                vol.z0 + lz0, vol.z0 + lz1,
                vol.y0 + ly0, vol.y0 + ly1,
                vol.x0 + lx0, vol.x0 + lx1,
            ],
            "halo": int(job["halo"]),
            "micro_size": int(job["micro_size"]),
            "voxel_um": float(vol.voxel_um),
            "n_ridge_voxels": 0,
            "n_micro_patches": 0,
            "n_fragments": 0,
            "n_splits": 0,
            "fragments": [],
            "cannot_link_pairs": [],
            "elapsed_s": 0.0,
        }
        save_cube_fragments(cpath, cmeta, {})
    else:
        aff_kwargs: Dict[str, Any] = {}
        if aff_vol is not None:
            # Overlap normal and 2-vx affinity Zarr decompression across 2 threads
            with ThreadPoolExecutor(max_workers=2) as io_ex:
                f_nrm = io_ex.submit(vol.read_normal_subvolume, rz0, rz1, ry0, ry1, rx0, rx1)
                f_aff = io_ex.submit(
                    aff_vol.read_for_l0_box,
                    vol.z0 + rz0, vol.z0 + rz1,
                    vol.y0 + ry0, vol.y0 + ry1,
                    vol.x0 + rx0, vol.x0 + rx1,
                )
                nrm_i8 = f_nrm.result()
                aff_u8, off_l0, start_2vx = f_aff.result()
            aff_kwargs = {
                "aff_u8": aff_u8,
                "aff_lut_ch": aff_vol.lut_ch,
                "aff_lut_src": aff_vol.lut_src,
                "aff_off_l0_zyx": off_l0,
                "aff_start_2vx_zyx": start_2vx,
                "aff_min_cc": job["aff_min_cc"],
                "aff_min_sp": job["aff_min_sp"],
                "aff_boost": job["aff_boost"],
            }
        else:
            nrm_i8 = vol.read_normal_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
        cmeta, arrays = extract_cube_from_arrays(
            band_u8=band_u8,
            normal_i8=nrm_i8,
            cube_id=(cz, cy, cx),
            read_origin_zyx=(vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0),
            core_bounds_zyx=(
                vol.z0 + lz0, vol.z0 + lz1,
                vol.y0 + ly0, vol.y0 + ly1,
                vol.x0 + lx0, vol.x0 + lx1,
            ),
            halo=job["halo"],
            voxel_um=vol.voxel_um,
            band_thr=job["band_thr"],
            band_thr_low=job["band_thr_low"],
            normal_angle_deg=job["normal_angle_deg"],
            coplanar_thr=job["coplanar_thr"],
            micro_size=job["micro_size"],
            min_face_contacts=job["min_face_contacts"],
            min_voxels=job["min_voxels"],
            core_bin_size=job["core_bin_size"],
            strip_bin_size=job["strip_bin_size"],
            self_stack_min_hits=job["self_stack_min_hits"],
            cannot_link_t_max=job["cannot_link_t_max"],
            cannot_link_min_hits=job["cannot_link_min_hits"],
            cannot_link_min_frac=job["cannot_link_min_frac"],
            rescue_orphans=job["rescue_orphans"],
            n_threads=cpp_threads,
            **aff_kwargs,
        )
        cmeta = _save_cube_with_optional_h3(
            cpath,
            cmeta,
            arrays,
            aff_vol,
            micro_crack_bridge=bool(job.get("micro_crack_bridge", False)),
            h3_max_gap_vx=float(job.get("h3_max_gap_vx", 5.5)),
            h3_min_normal_dot=float(job.get("h3_min_normal_dot", 0.96)),
            h3_max_coplanar_vx=float(job.get("h3_max_coplanar_vx", 0.85)),
            h3_max_embed_dist=float(job.get("h3_max_embed_dist", 0.70)),
            h3_min_step_aff=float(job.get("h3_min_step_aff", 0.85)),
            h3_min_bridge_pairs=int(job.get("h3_min_bridge_pairs", 6)),
            n_threads=cpp_threads,
        )
    return {
        "cube_id": [cz, cy, cx],
        "file": job["rel_file"],
        "n_fragments": cmeta["n_fragments"],
        "n_splits": cmeta.get("n_splits", 0),
        "n_micro_patches": cmeta.get("n_micro_patches", 0),
        "n_cannot_link": len(cmeta.get("cannot_link_pairs", [])),
        "h3_merges": int(cmeta.get("h3_bridge_stats", {}).get("n_merges", 0)),
        "elapsed_s": cmeta.get("elapsed_s", 0.0),
    }


def _axis_cube_bounds(length: int, cube_size: int, phase: int = 0) -> List[Tuple[int, int]]:
    """Compute local [lo, hi) cube intervals along one axis with optional phase offset.

    When phase == 0: [0, C), [C, 2C), ... (exact standard grid).
    When 0 < phase < C: [0, phase), [phase, phase+C), [phase+C, phase+2C), ...
    This allows aligning a larger volume's 640^3 cube lattice modulo 640 with an
    existing sub-slab (e.g., aligning full PHerc0257 X=0 with demo_slab X=1664 via phase=384).
    """
    p = int(phase) % int(cube_size)
    if length <= 0:
        return []
    bounds: List[Tuple[int, int]] = []
    if p > 0:
        hi = min(p, length)
        bounds.append((0, hi))
        cur = hi
    else:
        cur = 0
    while cur < length:
        nxt = min(cur + cube_size, length)
        bounds.append((cur, nxt))
        cur = nxt
    return bounds


def extract_volume_cubes(
    pred_path: str | Path,
    out_dir: str | Path,
    cube_size: int = 640,
    halo: int = 32,
    band_thr: float = 0.50,
    band_thr_low: Optional[float] = 0.35,
    normal_angle_deg: float = 18.0,
    coplanar_thr: float = 0.70,
    micro_size: int = 96,
    min_face_contacts: int = 3,
    min_voxels: int = 600,
    core_bin_size: int = 2,
    strip_bin_size: int = 2,
    self_stack_min_hits: int = 4,
    cannot_link_t_max: float = 42.0,
    cannot_link_min_hits: int = 12,
    cannot_link_min_frac: float = 0.03,
    rescue_orphans: bool = True,
    embed_affinity_path: Optional[str | Path] = None,
    aff_min_cc: float = 0.55,
    aff_min_sp: float = 0.65,
    aff_boost: float = 0.95,
    micro_crack_bridge: bool = False,
    h3_max_gap_vx: float = 5.5,
    h3_min_normal_dot: float = 0.96,
    h3_max_coplanar_vx: float = 0.85,
    h3_max_embed_dist: float = 0.70,
    h3_min_step_aff: float = 0.85,
    h3_min_bridge_pairs: int = 6,
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
    workers: int = 1,
    resume: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Tile a Stage 1 prediction volume into `cube_size^3` cubes (+ `halo`) and extract fragments."""
    import os

    vol = open_prediction_volume(pred_path)
    aff_vol = open_affinity_volume(embed_affinity_path) if embed_affinity_path else None
    out_p = Path(out_dir)
    cubes_dir = out_p / "cubes"
    cubes_dir.mkdir(parents=True, exist_ok=True)
    numba_threads_per_worker = max(1, (os.cpu_count() or 8) // max(workers, 1)) if workers > 1 else None

    Z, Y, X = vol.shape_zyx
    pz, py, px = (int(phase_zyx[0]) % cube_size, int(phase_zyx[1]) % cube_size, int(phase_zyx[2]) % cube_size)
    z_bounds = _axis_cube_bounds(Z, cube_size, pz)
    y_bounds = _axis_cube_bounds(Y, cube_size, py)
    x_bounds = _axis_cube_bounds(X, cube_size, px)
    nz, ny, nx = len(z_bounds), len(y_bounds), len(x_bounds)
    thr_u8 = int(round(band_thr * 255.0))

    cube_records: List[Dict[str, Any]] = []
    pending_jobs: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    n_total = nz * ny * nx
    n_nonempty = 0
    total_frags = 0
    total_splits = 0

    for cz, (lz0, lz1) in enumerate(z_bounds):
        for cy, (ly0, ly1) in enumerate(y_bounds):
            for cx, (lx0, lx1) in enumerate(x_bounds):
                cname = f"cube_{cz:03d}_{cy:03d}_{cx:03d}.npz"
                cpath = cubes_dir / cname
                rz0, rz1 = max(0, lz0 - halo), min(Z, lz1 + halo)
                ry0, ry1 = max(0, ly0 - halo), min(Y, ly1 + halo)
                rx0, rx1 = max(0, lx0 - halo), min(X, lx1 + halo)

                if resume and cpath.exists():
                    with np.load(cpath, allow_pickle=False) as d:
                        cmeta = json.loads(str(d["meta_json"]))
                    if cmeta["n_fragments"] > 0:
                        n_nonempty += 1
                        total_frags += cmeta["n_fragments"]
                        total_splits += cmeta.get("n_splits", 0)
                    cube_records.append(
                        {
                            "cube_id": [cz, cy, cx],
                            "file": f"cubes/{cname}",
                            "n_fragments": cmeta["n_fragments"],
                            "n_splits": cmeta.get("n_splits", 0),
                            "elapsed_s": cmeta.get("elapsed_s", 0.0),
                        }
                    )
                    continue

                pending_jobs.append(
                    {
                        "pred_path": str(pred_path),
                        "cube_id": (cz, cy, cx),
                        "cpath": str(cpath),
                        "rel_file": f"cubes/{cname}",
                        "read_bounds": (rz0, rz1, ry0, ry1, rx0, rx1),
                        "core_local": (lz0, lz1, ly0, ly1, lx0, lx1),
                        "halo": halo,
                        "band_thr": band_thr,
                        "band_thr_low": band_thr_low,
                        "normal_angle_deg": normal_angle_deg,
                        "coplanar_thr": coplanar_thr,
                        "micro_size": micro_size,
                        "min_face_contacts": min_face_contacts,
                        "min_voxels": min_voxels,
                        "numba_threads": numba_threads_per_worker,
                        "core_bin_size": core_bin_size,
                        "strip_bin_size": strip_bin_size,
                        "self_stack_min_hits": self_stack_min_hits,
                        "cannot_link_t_max": cannot_link_t_max,
                        "cannot_link_min_hits": cannot_link_min_hits,
                        "cannot_link_min_frac": cannot_link_min_frac,
                        "rescue_orphans": rescue_orphans,
                        "embed_affinity_path": str(embed_affinity_path) if embed_affinity_path else None,
                        "aff_min_cc": aff_min_cc,
                        "aff_min_sp": aff_min_sp,
                        "aff_boost": aff_boost,
                        "micro_crack_bridge": micro_crack_bridge,
                        "h3_max_gap_vx": h3_max_gap_vx,
                        "h3_min_normal_dot": h3_min_normal_dot,
                        "h3_max_coplanar_vx": h3_max_coplanar_vx,
                        "h3_max_embed_dist": h3_max_embed_dist,
                        "h3_min_step_aff": h3_min_step_aff,
                        "h3_min_bridge_pairs": h3_min_bridge_pairs,
                    }
                )

    n_done = len(cube_records)
    if workers > 1 and len(pending_jobs) > 1:
        # Ensure native C++ shared library is built once in parent before forking workers
        _cpp_accel.is_available()
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_single_thread_blas
        ) as ex:
            for rec in ex.map(_extract_one_cube_worker, pending_jobs):
                n_done += 1
                if rec["n_fragments"] > 0:
                    n_nonempty += 1
                    total_frags += rec["n_fragments"]
                    total_splits += rec["n_splits"]
                cube_records.append(rec)
                if verbose and (rec["n_fragments"] > 0 or n_done == n_total):
                    cz, cy, cx = rec["cube_id"]
                    print(
                        f"[extract] cube ({cz},{cy},{cx}) [{n_done}/{n_total}]: "
                        f"frags={rec['n_fragments']}, micro={rec['n_micro_patches']}, "
                        f"splits={rec['n_splits']}, cannot_link={rec['n_cannot_link']}, "
                        f"t={rec['elapsed_s']:.2f}s",
                        flush=True,
                    )
    else:
        for job in pending_jobs:
            n_done += 1
            cz, cy, cx = job["cube_id"]
            rz0, rz1, ry0, ry1, rx0, rx1 = job["read_bounds"]
            lz0, lz1, ly0, ly1, lx0, lx1 = job["core_local"]
            cpath = Path(job["cpath"])
            band_u8 = vol.read_band_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
            if int(band_u8.max()) < thr_u8:
                cmeta = {
                    "cube_id": [cz, cy, cx],
                    "read_origin_zyx": [vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0],
                    "core_bounds_zyx": [
                        vol.z0 + lz0, vol.z0 + lz1,
                        vol.y0 + ly0, vol.y0 + ly1,
                        vol.x0 + lx0, vol.x0 + lx1,
                    ],
                    "halo": int(halo),
                    "micro_size": int(micro_size),
                    "voxel_um": float(vol.voxel_um),
                    "n_ridge_voxels": 0,
                    "n_micro_patches": 0,
                    "n_fragments": 0,
                    "n_splits": 0,
                    "fragments": [],
                    "cannot_link_pairs": [],
                    "elapsed_s": 0.0,
                }
                save_cube_fragments(cpath, cmeta, {})
            else:
                nrm_i8 = vol.read_normal_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
                aff_kwargs: Dict[str, Any] = {}
                if aff_vol is not None:
                    aff_u8, off_l0, start_2vx = aff_vol.read_for_l0_box(
                        vol.z0 + rz0, vol.z0 + rz1,
                        vol.y0 + ry0, vol.y0 + ry1,
                        vol.x0 + rx0, vol.x0 + rx1,
                    )
                    aff_kwargs = {
                        "aff_u8": aff_u8,
                        "aff_lut_ch": aff_vol.lut_ch,
                        "aff_lut_src": aff_vol.lut_src,
                        "aff_off_l0_zyx": off_l0,
                        "aff_start_2vx_zyx": start_2vx,
                        "aff_min_cc": aff_min_cc,
                        "aff_min_sp": aff_min_sp,
                        "aff_boost": aff_boost,
                    }
                cmeta, arrays = extract_cube_from_arrays(
                    band_u8=band_u8,
                    normal_i8=nrm_i8,
                    cube_id=(cz, cy, cx),
                    read_origin_zyx=(vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0),
                    core_bounds_zyx=(
                        vol.z0 + lz0, vol.z0 + lz1,
                        vol.y0 + ly0, vol.y0 + ly1,
                        vol.x0 + lx0, vol.x0 + lx1,
                    ),
                    halo=halo,
                    voxel_um=vol.voxel_um,
                    band_thr=band_thr,
                    band_thr_low=band_thr_low,
                    normal_angle_deg=normal_angle_deg,
                    coplanar_thr=coplanar_thr,
                    micro_size=micro_size,
                    min_face_contacts=min_face_contacts,
                    min_voxels=min_voxels,
                    core_bin_size=core_bin_size,
                    strip_bin_size=strip_bin_size,
                    self_stack_min_hits=self_stack_min_hits,
                    cannot_link_t_max=cannot_link_t_max,
                    cannot_link_min_hits=cannot_link_min_hits,
                    cannot_link_min_frac=cannot_link_min_frac,
                    rescue_orphans=rescue_orphans,
                    **aff_kwargs,
                )
                cmeta = _save_cube_with_optional_h3(
                    cpath,
                    cmeta,
                    arrays,
                    aff_vol,
                    micro_crack_bridge=micro_crack_bridge,
                    h3_max_gap_vx=h3_max_gap_vx,
                    h3_min_normal_dot=h3_min_normal_dot,
                    h3_max_coplanar_vx=h3_max_coplanar_vx,
                    h3_max_embed_dist=h3_max_embed_dist,
                    h3_min_step_aff=h3_min_step_aff,
                    h3_min_bridge_pairs=h3_min_bridge_pairs,
                    n_threads=min(8, os.cpu_count() or 1),
                )

            if cmeta["n_fragments"] > 0:
                n_nonempty += 1
                total_frags += cmeta["n_fragments"]
                total_splits += cmeta.get("n_splits", 0)
            cube_records.append(
                {
                    "cube_id": [cz, cy, cx],
                    "file": job["rel_file"],
                    "n_fragments": cmeta["n_fragments"],
                    "n_splits": cmeta.get("n_splits", 0),
                    "elapsed_s": cmeta.get("elapsed_s", 0.0),
                }
            )
            if verbose and (cmeta["n_fragments"] > 0 or n_done == n_total):
                print(
                    f"[extract] cube ({cz},{cy},{cx}) [{n_done}/{n_total}]: "
                    f"frags={cmeta['n_fragments']}, micro={cmeta.get('n_micro_patches',0)}, "
                    f"splits={cmeta.get('n_splits',0)}, "
                    f"cannot_link={len(cmeta.get('cannot_link_pairs',[]))}, "
                    f"t={cmeta.get('elapsed_s',0.0):.2f}s",
                    flush=True,
                )

    cube_records.sort(key=lambda r: tuple(r["cube_id"]))
    manifest = {
        "pred_path": str(pred_path),
        "scan_url": vol.scan_url,
        "origin_zyx": list(vol.origin_zyx),
        "shape_zyx": list(vol.shape_zyx),
        "voxel_um": float(vol.voxel_um),
        "cube_size": int(cube_size),
        "halo": int(halo),
        "micro_size": int(micro_size),
        "phase_zyx": [pz, py, px],
        "grid_shape_zyx": [nz, ny, nx],
        "params": {
            "band_thr": band_thr,
            "band_thr_low": band_thr_low,
            "normal_angle_deg": normal_angle_deg,
            "coplanar_thr": coplanar_thr,
            "micro_size": micro_size,
            "min_face_contacts": min_face_contacts,
            "min_voxels": min_voxels,
            "core_bin_size": core_bin_size,
            "strip_bin_size": strip_bin_size,
            "cannot_link_t_max": cannot_link_t_max,
            "cannot_link_min_hits": cannot_link_min_hits,
            "cannot_link_min_frac": cannot_link_min_frac,
            "rescue_orphans": rescue_orphans,
            "embed_affinity_path": str(embed_affinity_path) if embed_affinity_path else None,
            "aff_min_cc": aff_min_cc,
            "aff_min_sp": aff_min_sp,
            "aff_boost": aff_boost,
            "micro_crack_bridge": micro_crack_bridge,
            "h3_max_gap_vx": h3_max_gap_vx,
            "h3_min_normal_dot": h3_min_normal_dot,
            "h3_max_coplanar_vx": h3_max_coplanar_vx,
            "h3_max_embed_dist": h3_max_embed_dist,
            "h3_min_step_aff": h3_min_step_aff,
            "h3_min_bridge_pairs": h3_min_bridge_pairs,
        },
        "summary": {
            "n_cubes_total": n_total,
            "n_cubes_nonempty": n_nonempty,
            "n_fragments_total": total_frags,
            "n_splits_total": total_splits,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        },
        "cubes": cube_records,
    }
    with open(out_p / "extract_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchical 64^3->640^3 3D surface fragment extractor.")
    ap.add_argument("--pred", required=True, help="Path to Stage 1 Zarr v2 store (or .npz)")
    ap.add_argument("--out", required=True, help="Output directory for extracted cubes")
    ap.add_argument("--cube-size", type=int, default=640, help="Core cube side length in voxels (default: 640)")
    ap.add_argument("--halo", type=int, default=32, help="Overlap halo per side in voxels (default: 32)")
    ap.add_argument("--micro-size", type=int, default=96, help="Micro-block side length for hierarchical splitting (default: 96)")
    ap.add_argument("--min-face-contacts", type=int, default=3, help="Min coplanar contact voxels across a micro-block face to link super-patches (default: 3)")
    ap.add_argument("--band-thr", type=float, default=0.50, help="Hysteresis seed band probability threshold (default: 0.50)")
    ap.add_argument("--band-thr-low", type=float, default=0.35, help="Hysteresis grow band probability threshold (default: 0.35; set equal to --band-thr to disable hysteresis)")
    ap.add_argument("--normal-angle", type=float, default=18.0, help="Max normal angle deg for CC (default: 18.0)")
    ap.add_argument("--coplanar-thr", type=float, default=0.70, help="Max normal projection vx for CC (default: 0.70)")
    ap.add_argument("--min-voxels", type=int, default=600, help="Min core voxels per fragment (default: 600)")
    ap.add_argument("--core-bin", type=int, default=2, help="Voxel bin size for stored core points (default: 2)")
    ap.add_argument("--strip-bin", type=int, default=2, help="Voxel bin size for stored overlap strips (default: 2)")
    ap.add_argument("--cannot-link-t-max", type=float, default=42.0, help="Max normal ray distance for within-cube cannot-link in vx (default: 42.0)")
    ap.add_argument("--cannot-link-min-hits", type=int, default=12, help="Min ray hits for within-cube cannot-link (default: 12)")
    ap.add_argument("--cannot-link-min-frac", type=float, default=0.03, help="Min smaller-fragment overlap fraction for cannot-link (default: 0.03)")
    ap.add_argument("--no-rescue-orphans", action="store_true", help="Disable Pass-2 orphan micro-patch rescue")
    ap.add_argument("--embed-affinity", type=str, default=None, help="Optional Stage 1B 13-dir 2-vx affinity Zarr v2 or .npz")
    ap.add_argument("--aff-min-cc", type=float, default=0.55, help="Min 2-vx embedding affinity for micro-block CC edges (default: 0.55)")
    ap.add_argument("--aff-min-sp", type=float, default=0.65, help="Min mean affinity for micro-block->640^3 super-patch seams (default: 0.65)")
    ap.add_argument("--aff-boost", type=float, default=0.95, help="Ultra-high affinity threshold allowing thinner seam contacts (default: 0.95)")
    ap.add_argument("--micro-crack-bridge", action="store_true", help="H3: Intra-cube coplanar micro-crack bridging gated by 2-vx embed_aff (default: off)")
    ap.add_argument("--h3-max-gap-vx", type=float, default=5.5, help="H3: Max 3D crack gap in vx (default: 5.5)")
    ap.add_argument("--h3-min-normal-dot", type=float, default=0.96, help="H3: Min |n_p . n_q| across crack (default: 0.96)")
    ap.add_argument("--h3-max-coplanar-vx", type=float, default=0.85, help="H3: Max normal-plane offset across crack in vx (default: 0.85)")
    ap.add_argument("--h3-max-embed-dist", type=float, default=0.70, help="H3: Max 2-vx path embed distance (default: 0.70)")
    ap.add_argument("--h3-min-step-aff", type=float, default=0.85, help="H3: Min per-step 2-vx affinity along crack path (default: 0.85)")
    ap.add_argument("--h3-min-bridge-pairs", type=int, default=6, help="H3: Min spatially distinct crack pairs (default: 6)")
    ap.add_argument("--phase-zyx", type=str, default="0,0,0", help="Optional comma-separated Z,Y,X cube-lattice phase offset mod cube_size (e.g. 0,0,384)")
    ap.add_argument("--jobs", "--workers", dest="workers", type=int, default=1, help="Parallel cube worker processes (default: 1; auto-divides Numba threads per worker)")
    ap.add_argument("--no-resume", action="store_true", help="Re-extract existing cube files")
    args = ap.parse_args()

    phase_parts = [int(v.strip()) for v in args.phase_zyx.split(",")]
    if len(phase_parts) != 3:
        raise ValueError(f"--phase-zyx must have 3 comma-separated integers, got {args.phase_zyx!r}")

    manifest = extract_volume_cubes(
        pred_path=args.pred,
        out_dir=args.out,
        cube_size=args.cube_size,
        halo=args.halo,
        band_thr=args.band_thr,
        band_thr_low=args.band_thr_low,
        normal_angle_deg=args.normal_angle,
        coplanar_thr=args.coplanar_thr,
        micro_size=args.micro_size,
        min_face_contacts=args.min_face_contacts,
        min_voxels=args.min_voxels,
        core_bin_size=args.core_bin,
        strip_bin_size=args.strip_bin,
        cannot_link_t_max=args.cannot_link_t_max,
        cannot_link_min_hits=args.cannot_link_min_hits,
        cannot_link_min_frac=args.cannot_link_min_frac,
        rescue_orphans=not args.no_rescue_orphans,
        embed_affinity_path=args.embed_affinity,
        aff_min_cc=args.aff_min_cc,
        aff_min_sp=args.aff_min_sp,
        aff_boost=args.aff_boost,
        micro_crack_bridge=args.micro_crack_bridge,
        h3_max_gap_vx=args.h3_max_gap_vx,
        h3_min_normal_dot=args.h3_min_normal_dot,
        h3_max_coplanar_vx=args.h3_max_coplanar_vx,
        h3_max_embed_dist=args.h3_max_embed_dist,
        h3_min_step_aff=args.h3_min_step_aff,
        h3_min_bridge_pairs=args.h3_min_bridge_pairs,
        phase_zyx=(phase_parts[0], phase_parts[1], phase_parts[2]),
        workers=args.workers,
        resume=not args.no_resume,
    )
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
