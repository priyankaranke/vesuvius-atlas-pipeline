"""Exact GT target rasterization (band, surface, normal, curvature, 2-vx instances) + 3D augmentations.

Coordinate conventions (100% consistent with Qualzz/atlas-mini-h & stage1b_embed):
- Spatial arrays are indexed `(Z, Y, X)`: axis 0 = Z, axis 1 = Y, axis 2 = X.
- Surface normals have 3 channels `(0, 1, 2) = (nx, ny, nz)` in `(X, Y, Z)` order.
- 2-vx grid index is `floor(local_zyx / 2.0)` in `[0, 64)`.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .model import IGNORE_INST_ID

SIDE: int = 128
HALF_SIDE: int = SIDE // 2  # 64
MARGIN: int = 8
HALF: float = 3.0
SHELL: float = 4.5
LATERAL: float = 1.2
NEAR_NORMAL: float = 2.5
MIN_SHEET_VOXELS_2VX: int = 24
ADJ_DIST_2VX: float = 4.0

_INDICES_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_padded_indices(side: int, margin: int) -> np.ndarray:
    key = (int(side), int(margin))
    arr = _INDICES_CACHE.get(key)
    if arr is None:
        arr = np.indices((side,) * 3, dtype=np.float32) + float(margin)
        arr.flags.writeable = False
        _INDICES_CACHE[key] = arr
    return arr


def merge_overlapping_sheets(
    patch_points_xyz: List[np.ndarray],
    *,
    dist_thr: float = 1.5,
    min_close: int = 30,
) -> List[int]:
    """Union-find merging overlapping ATLAS-15k patches belonging to the same physical sheet.

    Matches `Qualzz/atlas-mini-h/train.py:merged()` and `stage1b_embed/prepare_windows.py`.
    """
    n = len(patch_points_xyz)
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    trees = [cKDTree(p, balanced_tree=False, compact_nodes=False) for p in patch_points_xyz]
    bmins = [p.min(axis=0) for p in patch_points_xyz]
    bmaxs = [p.max(axis=0) for p in patch_points_xyz]
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            if (bmaxs[i] + dist_thr < bmins[j]).any() or (bmaxs[j] + dist_thr < bmins[i]).any():
                continue
            small, big = (i, j) if len(patch_points_xyz[i]) <= len(patch_points_xyz[j]) else (j, i)
            step = max(1, len(patch_points_xyz[small]) // 2000)
            # Keep stride <= 4 to match atlas-mini-h sensitivity on smaller patches
            step = min(step, 4)
            close = int(np.isfinite(trees[big].query(patch_points_xyz[small][::step], distance_upper_bound=dist_thr)[0]).sum())
            if close >= min_close:
                root[ri] = rj

    # Compact to contiguous 1..K IDs
    remap: Dict[int, int] = {}
    out: List[int] = []
    for i in range(n):
        r = find(i)
        if r not in remap:
            remap[r] = len(remap) + 1
        out.append(remap[r])
    return out


def compute_curvature_map(normal_f32: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute sign-invariant local bending curvature in `[0, 1]` from GT unit normals `(3, Z, Y, X)`.

    Measures `1 - |n(p) · n_nb|` over 6-connected neighbors inside the valid surface band;
    peaks sharply on high-curvature folds/bends/kinks while staying ~0 on flat sheets.
    """
    n = normal_f32  # (3, Z, Y, X)
    curv = np.zeros(n.shape[1:], dtype=np.float32)
    cnt = np.zeros(n.shape[1:], dtype=np.float32)
    for ax in (0, 1, 2):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax] = slice(None, -1)
        sl_b[ax] = slice(1, None)
        ta, tb = tuple(sl_a), tuple(sl_b)
        both = valid_mask[ta] & valid_mask[tb]
        if not both.any():
            continue
        dot = np.abs(
            n[(0, *ta)] * n[(0, *tb)]
            + n[(1, *ta)] * n[(1, *tb)]
            + n[(2, *ta)] * n[(2, *tb)]
        )
        diff = np.clip(1.0 - dot, 0.0, 1.0) * both
        curv[ta] += diff
        curv[tb] += diff
        cnt[ta] += both
        cnt[tb] += both

    out = np.where(cnt > 0, curv / np.maximum(cnt, 1.0), 0.0)
    # Rescale so ~25-deg neighbor turn (1 - cos(25) ~ 0.094) maps near ~0.75-1.0
    out = np.clip(out * 8.0, 0.0, 1.0)
    return np.rint(255.0 * out).astype(np.uint8)


def rasterize_all_targets(
    ct_128: np.ndarray,
    pts_zyx: np.ndarray,
    normals_xyz: np.ndarray,
    sheet_ids: np.ndarray,
    *,
    inside_mask: Optional[np.ndarray] = None,
    ignore_mask: Optional[np.ndarray] = None,
    side: int = SIDE,
    margin: int = MARGIN,
) -> Dict[str, np.ndarray]:
    """Rasterize ALL Surface-Model GT targets directly in output window `[0, side)` coordinates.

    Args:
        ct_128:      `(side, side, side)` uint8 CT volume in `(Z, Y, X)`.
        pts_zyx:     `(N, 3)` float32 surface points in local `(Z, Y, X)` coords (spanning `[-margin, side+margin)`).
        normals_xyz: `(N, 3)` float32 unit surface normals in `(X, Y, Z)` order.
        sheet_ids:   `(N,)` int/uint8 physical sheet IDs (`>= 1`).
        inside_mask: optional `(side, side, side)` bool mask of valid source-domain voxels (for compression).
        ignore_mask: optional `(side, side, side)` bool/uint8 mask (`>0` = unlabeled/filtered wrap; zero loss).

    Returns dict with:
        target:    uint8 `(side, side, side)` [0..255] 3-vx band target (kept apart between sheets)
        surface:   uint8 `(side, side, side)` [0..255] tight 1-vx ridge target (`clip(1 - d1, 0, 1)`)
        code:      uint8 `(side, side, side)` 0=unsupervised, 1=surface, 2=between-sheets, 3=dark bg
        normal:    int8  `(3, side, side, side)` [-127..127] (nx, ny, nz)
        curv:      uint8 `(side, side, side)` [0..255] GT local bend curvature (for hard-example weighting)
        inst_id:   uint8 `(side//2, side//2, side//2)` 0=bg, 1..K=sheets, 255=collision ignore
        adj_pairs: uint8 `(M, 2)` adjacent sheet ID pairs (< 4 cells at 2-vx = < 8 L0 vx)
    """
    half_side = side // 2
    size = side + 2 * margin
    core = (slice(margin, margin + side),) * 3

    if len(pts_zyx) == 0:
        return {
            "target": np.zeros((side,) * 3, dtype=np.uint8),
            "surface": np.zeros((side,) * 3, dtype=np.uint8),
            "code": np.zeros((side,) * 3, dtype=np.uint8),
            "normal": np.zeros((3, side, side, side), dtype=np.int8),
            "curv": np.zeros((side,) * 3, dtype=np.uint8),
            "inst_id": np.zeros((half_side,) * 3, dtype=np.uint8),
            "adj_pairs": np.empty((0, 2), dtype=np.uint8),
        }

    # --- 1. Full-res 1-vx band / surface / code / normal (exact match to Qualzz/atlas-mini-h) ---
    loc_i = np.rint(pts_zyx).astype(np.int32) + margin
    keep = ((loc_i >= 0) & (loc_i < size)).all(axis=1)
    loc_i = loc_i[keep]
    nrm_k = normals_xyz[keep].astype(np.float32, copy=False)
    sid_k = sheet_ids[keep].astype(np.int32, copy=False)

    mask = np.zeros((size,) * 3, dtype=bool)
    owner = np.full((size,) * 3, -1, dtype=np.int16)
    seed = np.zeros((3, size, size, size), dtype=np.float32)
    z_i, y_i, x_i = loc_i[:, 0], loc_i[:, 1], loc_i[:, 2]
    mask[z_i, y_i, x_i] = True
    owner[z_i, y_i, x_i] = sid_k.astype(np.int16)
    seed[:, z_i, y_i, x_i] = nrm_k.T

    # Per-sheet unique voxels in padded grid for d2 (nearest OTHER sheet)
    voxels_by_sid: Dict[int, np.ndarray] = {}
    for sid in np.unique(sid_k):
        m = sid_k == sid
        lin = z_i[m] * (size * size) + y_i[m] * size + x_i[m]
        u = np.unique(lin)
        uz = u // (size * size)
        rem = u % (size * size)
        uy = rem // size
        ux = rem % size
        voxels_by_sid[int(sid)] = np.stack((uz, uy, ux), axis=1).astype(np.float32)

    distance, index = nd.distance_transform_edt(~mask, return_indices=True)
    d1 = distance[core].astype(np.float32)
    index = index[(slice(None), *core)]
    nearest = seed[:, index[0], index[1], index[2]]  # (3, side, side, side) XYZ
    nid = owner[index[0], index[1], index[2]]

    offset = _get_padded_indices(side, margin) - index.astype(np.float32)
    # offset is (dz, dy, dx), nearest is (nx, ny, nz)
    along = offset[2] * nearest[0] + offset[1] * nearest[1] + offset[0] * nearest[2]
    known = (nearest ** 2).sum(axis=0) > 0.25
    facing = np.where(known, (d1 ** 2 - along ** 2) <= (LATERAL ** 2), d1 <= 1.5)

    d2 = np.full((side,) * 3, np.inf, dtype=np.float32)
    region = d1 <= SHELL
    if len(voxels_by_sid) >= 2:
        max_d2 = float(SHELL + HALF)
        # Build one fast unbalanced cKDTree + AABB per sheet (avoids O(K^2) concatenated tree builds!)
        trees_by_sid = {
            sid: (
                cKDTree(v, balanced_tree=False, compact_nodes=False),
                v.min(axis=0),
                v.max(axis=0),
            )
            for sid, v in voxels_by_sid.items()
        }
        for sid in voxels_by_sid:
            where = region & (nid == sid)
            if not where.any():
                continue
            q_pts = np.argwhere(where).astype(np.float32) + float(margin)
            q_min = q_pts.min(axis=0) - max_d2
            q_max = q_pts.max(axis=0) + max_d2
            best_d = np.full(len(q_pts), np.inf, dtype=np.float32)
            for other_sid, (tree, omin, omax) in trees_by_sid.items():
                if other_sid == sid:
                    continue
                if (omax < q_min).any() or (omin > q_max).any():
                    continue
                cand_d = tree.query(q_pts, distance_upper_bound=max_d2)[0].astype(np.float32, copy=False)
                np.minimum(best_d, cand_d, out=best_d)
            d2[where] = best_d

    target = np.clip(np.minimum(1.0 - d1 / HALF, (d2 - d1) / HALF), 0.0, 1.0)
    # Tight 1-vx ridge center target (also kept apart between sheets!)
    surface = np.clip(np.minimum(1.0 - d1 / 1.25, (d2 - d1) / 1.5), 0.0, 1.0)

    code = np.where(region & facing, np.where((d2 - d1) < HALF, 2, 1), 0).astype(np.uint8)
    sheet_ct = ct_128[d1 <= 1.0]
    if sheet_ct.size:
        dark = ct_128 < (0.5 * float(np.median(sheet_ct)))
    else:
        dark = np.zeros_like(ct_128, dtype=bool)
    code[(code == 0) & (d1 > SHELL) & dark] = 3

    normal_valid = (d1 <= NEAR_NORMAL) & facing & known
    if inside_mask is not None:
        code[~inside_mask] = 0
        normal_valid &= inside_mask
    ign_bool: Optional[np.ndarray] = None
    if ignore_mask is not None:
        ign_bool = np.asarray(ignore_mask) > 0
        code[ign_bool] = 0
        normal_valid &= ~ign_bool

    normal_i8 = np.where(normal_valid[None], np.rint(127.0 * nearest), 0.0).astype(np.int8)
    curv_u8 = compute_curvature_map(nearest, normal_valid)

    # --- 2. Exact 2-vx sheet-instance mask & adjacent pairs (64^3) ---
    inst_id = np.zeros((half_side,) * 3, dtype=np.uint8)
    inside_2vx = None
    if inside_mask is not None:
        inside_2vx = inside_mask.reshape(half_side, 2, half_side, 2, half_side, 2).all(axis=(1, 3, 5))
    ign_2vx = None
    if ign_bool is not None:
        ign_2vx = ign_bool.reshape(half_side, 2, half_side, 2, half_side, 2).any(axis=(1, 3, 5))

    in_core = ((pts_zyx >= 0.0) & (pts_zyx < float(side))).all(axis=1)
    pts_c = pts_zyx[in_core]
    sid_c = sheet_ids[in_core]

    sheet_voxels: List[np.ndarray] = []
    for sid in np.unique(sid_c):
        p2 = np.floor(pts_c[sid_c == sid] * 0.5).astype(np.int32)
        ok2 = ((p2 >= 0) & (p2 < half_side)).all(axis=1)
        if not ok2.any():
            continue
        p2 = p2[ok2]
        lin2 = p2[:, 0] * (half_side * half_side) + p2[:, 1] * half_side + p2[:, 2]
        uniq2 = np.unique(lin2)
        if uniq2.size >= MIN_SHEET_VOXELS_2VX:
            z2 = uniq2 // (half_side * half_side)
            rem2 = uniq2 % (half_side * half_side)
            y2 = rem2 // half_side
            x2 = rem2 % half_side
            sheet_voxels.append(np.stack((z2, y2, x2), axis=1).astype(np.int16))

    sheet_voxels.sort(key=len, reverse=True)
    sheet_voxels = sheet_voxels[:250]

    for k, vox in enumerate(sheet_voxels, start=1):
        z2, y2, x2 = vox[:, 0], vox[:, 1], vox[:, 2]
        cur = inst_id[z2, y2, x2]
        coll = (cur != 0) & (cur != k)
        inst_id[z2[~coll], y2[~coll], x2[~coll]] = np.uint8(k)
        inst_id[z2[coll], y2[coll], x2[coll]] = np.uint8(IGNORE_INST_ID)

    if inside_2vx is not None:
        inst_id[~inside_2vx] = 0
    if ign_2vx is not None:
        inst_id[ign_2vx] = np.where(inst_id[ign_2vx] > 0, np.uint8(IGNORE_INST_ID), np.uint8(0))

    surviving_vox: List[np.ndarray] = []
    clean_inst = np.zeros_like(inst_id)
    clean_inst[inst_id == IGNORE_INST_ID] = np.uint8(IGNORE_INST_ID)
    new_k = 0
    for k in range(1, len(sheet_voxels) + 1):
        coords = np.argwhere(inst_id == k)
        if len(coords) >= MIN_SHEET_VOXELS_2VX:
            new_k += 1
            clean_inst[coords[:, 0], coords[:, 1], coords[:, 2]] = np.uint8(new_k)
            surviving_vox.append(coords.astype(np.float32))

    adj: List[Tuple[int, int]] = []
    if new_k >= 2:
        trees = [cKDTree(v, balanced_tree=False, compact_nodes=False) for v in surviving_vox]
        vmins = [v.min(axis=0) for v in surviving_vox]
        vmaxs = [v.max(axis=0) for v in surviving_vox]
        for i in range(new_k):
            for j in range(i + 1, new_k):
                if (vmaxs[i] + ADJ_DIST_2VX < vmins[j]).any() or (vmaxs[j] + ADJ_DIST_2VX < vmins[i]).any():
                    continue
                small, big = (i, j) if len(surviving_vox[i]) <= len(surviving_vox[j]) else (j, i)
                d = trees[big].query(surviving_vox[small][::2], distance_upper_bound=ADJ_DIST_2VX)[0]
                if np.isfinite(d).any():
                    adj.append((i + 1, j + 1))

    adj_arr = np.array(adj, dtype=np.uint8) if adj else np.empty((0, 2), dtype=np.uint8)
    return {
        "target": np.rint(255.0 * target).astype(np.uint8),
        "surface": np.rint(255.0 * surface).astype(np.uint8),
        "code": code,
        "normal": normal_i8,
        "curv": curv_u8,
        "inst_id": clean_inst,
        "adj_pairs": adj_arr,
    }


def apply_3d_geometric_augment(
    ct: np.ndarray,
    target: np.ndarray,
    surface: np.ndarray,
    code: np.ndarray,
    normal: np.ndarray,
    curv: np.ndarray,
    inst_id: np.ndarray,
    *,
    flip_axes: Tuple[bool, bool, bool],
    rot_k_xy: int,
    ignore_mask: Optional[np.ndarray] = None,
):
    """Exact 3D flip + XY 90-deg rotation with provably equivariant XYZ normal transformation.

    Array axes are `(Z=0, Y=1, X=2)`; normal channels are `(0=nx, 1=ny, 2=nz)`.
    - Flipping axis `a` negates normal component `2 - a`.
    - `np.rot90(..., k=1, axes=(1, 2))` maps `(y, x) -> (W-1-x, y)` => `(nx', ny', nz') = (+ny, -nx, nz)`.
    """
    normal = normal.copy()
    for axis, do_flip in enumerate(flip_axes):
        if do_flip:
            ct = np.flip(ct, axis=axis)
            target = np.flip(target, axis=axis)
            surface = np.flip(surface, axis=axis)
            code = np.flip(code, axis=axis)
            curv = np.flip(curv, axis=axis)
            inst_id = np.flip(inst_id, axis=axis)
            if ignore_mask is not None:
                ignore_mask = np.flip(ignore_mask, axis=axis)
            normal = np.flip(normal, axis=axis + 1).copy()
            normal[2 - axis] *= -1

    k = int(rot_k_xy) % 4
    if k:
        ct = np.rot90(ct, k=k, axes=(1, 2))
        target = np.rot90(target, k=k, axes=(1, 2))
        surface = np.rot90(surface, k=k, axes=(1, 2))
        code = np.rot90(code, k=k, axes=(1, 2))
        curv = np.rot90(curv, k=k, axes=(1, 2))
        inst_id = np.rot90(inst_id, k=k, axes=(1, 2))
        if ignore_mask is not None:
            ignore_mask = np.rot90(ignore_mask, k=k, axes=(1, 2))
        normal = np.rot90(normal, k=k, axes=(2, 3)).copy()
        nx, ny, nz = normal[0].copy(), normal[1].copy(), normal[2].copy()
        if k == 1:
            normal[0], normal[1], normal[2] = ny, -nx, nz
        elif k == 2:
            normal[0], normal[1], normal[2] = -nx, -ny, nz
        elif k == 3:
            normal[0], normal[1], normal[2] = -ny, nx, nz

    base = (
        np.ascontiguousarray(ct),
        np.ascontiguousarray(target),
        np.ascontiguousarray(surface),
        np.ascontiguousarray(code),
        np.ascontiguousarray(normal),
        np.ascontiguousarray(curv),
        np.ascontiguousarray(inst_id),
    )
    if ignore_mask is not None:
        return (*base, np.ascontiguousarray(ignore_mask))
    return base
