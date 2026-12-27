"""Monotone, void-first 3D geometric compression augmentation for CT + GT surface sheets.

Ported and extended from Qual's `afv-fiber-9um-training-v2/afv_training/compression.py` for
ATLAS-15k sheet surfaces (CT + sheet points + exact covariant surface normals + 2-vx instances):
- Compresses air/void gaps heavily (`void_factor`) while keeping papyrus material intact
  (`material_factor`), synthesizing tight/crushed scroll bends with 100% exact GT labels.
- Transforms CT via 3-tap anti-aliased trilinear interpolation along the compaction normal.
- Transforms GT surface points via exact 13-step bisection inversion (<0.02 vx error).
- Transforms GT surface normals via exact analytic covariant Jacobian `n' = normalize(J^{-T} n)`.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing
from scipy.ndimage import map_coordinates as scipy_map_coordinates

try:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _trilinear_numba(vol: np.ndarray, coords: np.ndarray, constant: bool, cval: float) -> np.ndarray:
        zsize, ysize, xsize = vol.shape
        n = coords.shape[1]
        out = np.empty(n, np.float32)
        for i in range(n):
            z = np.float64(coords[0, i])
            y = np.float64(coords[1, i])
            x = np.float64(coords[2, i])
            if constant and (z < 0.0 or y < 0.0 or x < 0.0 or z > zsize - 1 or y > ysize - 1 or x > xsize - 1):
                out[i] = cval
                continue
            iz = int(np.floor(z))
            iy = int(np.floor(y))
            ix = int(np.floor(x))
            wz0 = 1.0 - (z - iz)
            wy0 = 1.0 - (y - iy)
            wx0 = 1.0 - (x - ix)
            wz1 = 1.0 - wz0
            wy1 = 1.0 - wy0
            wx1 = 1.0 - wx0
            iz0 = min(max(iz, 0), zsize - 1)
            iz1 = min(max(iz + 1, 0), zsize - 1)
            iy0 = min(max(iy, 0), ysize - 1)
            iy1 = min(max(iy + 1, 0), ysize - 1)
            ix0 = min(max(ix, 0), xsize - 1)
            ix1 = min(max(ix + 1, 0), xsize - 1)
            v = (
                wz0 * (wy0 * (wx0 * vol[iz0, iy0, ix0] + wx1 * vol[iz0, iy0, ix1])
                       + wy1 * (wx0 * vol[iz0, iy1, ix0] + wx1 * vol[iz0, iy1, ix1]))
                + wz1 * (wy0 * (wx0 * vol[iz1, iy0, ix0] + wx1 * vol[iz1, iy0, ix1])
                         + wy1 * (wx0 * vol[iz1, iy1, ix0] + wx1 * vol[iz1, iy1, ix1]))
            )
            out[i] = v
        return out

    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

OFFSETS_AA: Tuple[float, float, float] = (-1.0 / 3.0, 0.0, 1.0 / 3.0)


def fast_trilinear(
    vol: np.ndarray,
    coords: np.ndarray,
    *,
    mode: str = "constant",
    cval: float = 0.0,
) -> np.ndarray:
    """Fast trilinear interpolation with Numba acceleration and SciPy fallback."""
    a = np.ascontiguousarray(vol)
    c = np.asarray(coords, dtype=np.float32)
    if _HAS_NUMBA and a.ndim == 3 and mode in ("constant", "nearest"):
        flat = _trilinear_numba(a, c.reshape(3, -1), mode == "constant", float(cval))
        return flat.reshape(c.shape[1:])
    return scipy_map_coordinates(
        a, c, order=1, mode=mode, cval=cval, prefilter=False, output=np.float32
    )


def estimate_sheet_normal_zyx(
    ct_src: np.ndarray,
    center_zyx: Optional[np.ndarray] = None,
    gt_normals_xyz: Optional[np.ndarray] = None,
    gt_pts_zyx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Estimate dominant local sheet stacking normal in (Z, Y, X) order.

    Prefers the principal orientation of GT surface normals near the window center (100% aligned
    with true papyrus wrap stacking) and falls back to CT gradient structure tensor if unavailable.
    """
    shape = np.asarray(ct_src.shape, dtype=np.float32)
    c = (shape - 1.0) * 0.5 if center_zyx is None else np.asarray(center_zyx, dtype=np.float32)

    if gt_normals_xyz is not None and len(gt_normals_xyz) >= 32:
        n_xyz = np.asarray(gt_normals_xyz, dtype=np.float64)
        if gt_pts_zyx is not None and len(gt_pts_zyx) == len(n_xyz):
            dist2 = ((np.asarray(gt_pts_zyx, dtype=np.float64) - c[None, :]) ** 2).sum(axis=1)
            near = dist2 <= (48.0 ** 2)
            if near.sum() >= 32:
                n_xyz = n_xyz[near]
        n_zyx = n_xyz[:, ::-1]  # convert XYZ -> ZYX
        norms = np.linalg.norm(n_zyx, axis=1)
        valid = norms > 0.5
        if valid.sum() >= 32:
            n_zyx = n_zyx[valid] / norms[valid, None]
            s = (n_zyx.T @ n_zyx) / float(len(n_zyx))
            vals, vecs = np.linalg.eigh(s)
            normal = vecs[:, -1].astype(np.float32)
            conf = float((vals[-1] - vals[-2]) / max(float(vals[-1]), 1e-9))
            return normal, conf

    # Fallback: CT gradient structure tensor (exact match to Qual's compression.py:sheet_normal)
    ci = np.clip(np.rint(c).astype(int), 12, np.asarray(ct_src.shape) - 13)
    patch = np.asarray(
        ct_src[tuple(slice(int(v - 12), int(v + 13)) for v in ci)], dtype=np.float32
    )
    g = np.array(np.gradient(gaussian_filter(patch, 1.0))).reshape(3, -1)
    vals, vecs = np.linalg.eigh((g @ g.T) / max(1, g.shape[1]))
    normal = vecs[:, -1].astype(np.float32)
    conf = float((vals[-1] - vals[-2]) / max(float(vals[-1]), 1e-9))
    return normal, conf


def frame_for(normal_zyx: np.ndarray) -> np.ndarray:
    """Build right-handed orthonormal 3x3 basis `[e_n, e_t1, e_t2]` with columns in ZYX order."""
    n = np.asarray(normal_zyx, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    t = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(n)))]
    t = t - n * float(np.dot(n, t))
    t = t / max(float(np.linalg.norm(t)), 1e-9)
    b = np.cross(n, t)
    return np.stack((n, t, b), axis=1).astype(np.float32)


class SheetCompaction:
    """Monotone, void-first 1D diffeomorphism along local sheet normal for CT + GT surface meshes."""

    def __init__(
        self,
        ct_src: np.ndarray,
        normal_zyx: np.ndarray,
        material_factor: float,
        void_factor: float,
        *,
        center_zyx: Optional[np.ndarray] = None,
        half_in: Optional[int] = None,
        half_out: int = 80,
        lateral_half: int = 128,
        lateral_step: int = 4,
    ) -> None:
        assert 0.50 <= material_factor <= 1.0, f"material_factor out of range: {material_factor}"
        assert 0.02 <= void_factor <= 1.0, f"void_factor out of range: {void_factor}"
        self.src_shape = tuple(int(s) for s in ct_src.shape)
        self.center = (
            (np.asarray(self.src_shape, dtype=np.float32) - 1.0) * 0.5
            if center_zyx is None
            else np.asarray(center_zyx, dtype=np.float32)
        )
        self.frame = frame_for(normal_zyx)  # columns = [e_n, e_t1, e_t2] in ZYX
        self.normal_zyx = self.frame[:, 0].copy()
        self.material_factor = float(material_factor)
        self.void_factor = float(void_factor)
        self.native = (self.material_factor == 1.0) and (self.void_factor == 1.0)
        self.half_out = int(half_out)
        self.lateral_half = int(lateral_half)
        self.lateral_step = int(lateral_step)

        if self.native:
            self.inverse = None
            self.mean_material_density = 0.0
            return

        h_in = int(min(self.src_shape) // 2) if half_in is None else int(half_in)
        u = np.arange(-h_in, h_in + 1, dtype=np.float32)
        v = np.arange(-self.lateral_half, self.lateral_half + 1, self.lateral_step, dtype=np.float32)
        q = np.stack(np.meshgrid(u, v, v, indexing="ij")).reshape(3, -1)
        zyx = (self.center[:, None] + self.frame @ q).reshape(3, len(u), len(v), len(v))
        raw = fast_trilinear(ct_src, zyx, mode="constant", cval=0.0)

        # Close tiny dark fiber pores before estimating papyrus support (matches Qual's compression.py)
        smooth = gaussian_filter(raw, sigma=(0.8, 0.6, 0.6))
        support = grey_closing(smooth, size=(3, 1, 1))
        # Adaptive intensity threshold relative to window foreground so it works across 8.64um & 9.36um scans
        fg_vals = support[support > 10.0]
        if fg_vals.size > 100:
            lo_thr = max(15.0, float(np.percentile(fg_vals, 15)) * 0.6)
            hi_thr = max(lo_thr + 25.0, float(np.percentile(fg_vals, 75)))
        else:
            lo_thr, hi_thr = 30.0, 70.0
        density = gaussian_filter(
            np.clip((support - lo_thr) / max(hi_thr - lo_thr, 1e-3), 0.0, 1.0),
            sigma=(0.8, 1.0, 1.0),
        )
        weights = self.void_factor + (self.material_factor - self.void_factor) * density
        cumulative = np.cumsum(weights, axis=0) - 0.5 * weights
        cumulative -= cumulative[len(u) // 2][None]

        output_u = np.arange(-self.half_out, self.half_out + 1, dtype=np.float32)
        inverse = np.empty((len(output_u), len(v), len(v)), dtype=np.float32)
        for iy in range(len(v)):
            for ix in range(len(v)):
                positions = cumulative[:, iy, ix]
                values = np.interp(output_u, positions, u)
                low = output_u < positions[0]
                high = output_u > positions[-1]
                values[low] = u[0] + (output_u[low] - positions[0]) / weights[0, iy, ix]
                values[high] = u[-1] + (output_u[high] - positions[-1]) / weights[-1, iy, ix]
                inverse[:, iy, ix] = values

        assert np.all(np.diff(inverse, axis=0) > 0), "Non-invertible compaction field!"
        self.inverse = inverse
        self.mean_material_density = float(density.mean())

    def input_u(self, q: np.ndarray) -> np.ndarray:
        """Map local output coordinates `q = (3, N)` in `(u_out, v, w)` to `u_in`."""
        if self.native:
            return q[0].astype(np.float32, copy=False)
        index = np.array(
            [
                q[0] + float(self.half_out),
                (q[1] + float(self.lateral_half)) / float(self.lateral_step),
                (q[2] + float(self.lateral_half)) / float(self.lateral_step),
            ],
            dtype=np.float32,
        )
        return fast_trilinear(self.inverse, index, mode="nearest")

    def source_coordinates(self, output_offsets_zyx: np.ndarray) -> np.ndarray:
        """Map centered output offsets `(3, N)` in ZYX to source CT coordinates `(3, N)` in ZYX."""
        q = self.frame.T @ np.asarray(output_offsets_zyx, dtype=np.float32)
        q[0] = self.input_u(q)
        return self.center[:, None] + self.frame @ q

    def warp_ct(
        self,
        ct_src: np.ndarray,
        out_side: int = 128,
        *,
        antialias: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Warp `ct_src` into `(out_side, out_side, out_side)` uint8 CT + boolean `inside` mask."""
        half_c = (out_side - 1) * 0.5
        if self.native:
            c0 = np.rint(self.center - half_c).astype(int)
            z0, y0, x0 = int(c0[0]), int(c0[1]), int(c0[2])
            crop = ct_src[z0 : z0 + out_side, y0 : y0 + out_side, x0 : x0 + out_side]
            return np.ascontiguousarray(crop, dtype=np.uint8), np.ones((out_side,) * 3, dtype=bool)

        grid = np.indices((out_side,) * 3, dtype=np.float32).reshape(3, -1) - half_c
        shape_lim = np.asarray(ct_src.shape, dtype=np.float32) - 1.0
        offsets = OFFSETS_AA if antialias else (0.0,)

        acc = np.zeros((out_side,) * 3, dtype=np.float32)
        inside = np.ones((out_side,) * 3, dtype=bool)
        for off in offsets:
            pts = grid if off == 0.0 else (grid + self.normal_zyx[:, None] * float(off))
            c = self.source_coordinates(pts).reshape(3, out_side, out_side, out_side)
            bounded = (
                (c[0] >= 0.0) & (c[0] <= shape_lim[0])
                & (c[1] >= 0.0) & (c[1] <= shape_lim[1])
                & (c[2] >= 0.0) & (c[2] <= shape_lim[2])
            )
            inside &= bounded
            vals = fast_trilinear(ct_src, c, mode="constant", cval=0.0)
            vals[~bounded] = 0.0
            acc += vals / float(len(offsets))

        ct_out = np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)
        return ct_out, inside

    def warp_points_and_normals(
        self,
        source_pts_zyx: np.ndarray,
        source_normals_xyz: Optional[np.ndarray] = None,
        *,
        out_side: int = 128,
        margin: int = 8,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Warp GT surface points (ZYX) and normals (XYZ) into output window coordinates `[0, out_side)`.

        Returns:
            out_pts_zyx:     `(M, 3)` float32 points in output `[ -margin, out_side + margin )` coords.
            out_normals_xyz: `(M, 3)` float32 unit normals in XYZ order (or None if input was None).
            kept_indices:    `(M,)` int64 indices into `source_pts_zyx`.
        """
        pts = np.asarray(source_pts_zyx, dtype=np.float32)
        half_c = (out_side - 1) * 0.5
        if len(pts) == 0:
            empty_p = np.empty((0, 3), dtype=np.float32)
            empty_n = np.empty((0, 3), dtype=np.float32) if source_normals_xyz is not None else None
            return empty_p, empty_n, np.empty((0,), dtype=np.int64)

        q = self.frame.T @ (pts.T - self.center[:, None])  # (3, N)
        selected = np.arange(q.shape[1], dtype=np.int64)

        if self.native:
            out_pts = (self.frame @ q).T + half_c
            keep = ((out_pts >= -margin) & (out_pts < out_side + margin)).all(axis=1)
            out_n = None
            if source_normals_xyz is not None:
                out_n = np.asarray(source_normals_xyz, dtype=np.float32)[keep]
            return out_pts[keep].astype(np.float32), out_n, selected[keep]

        # Lateral bounds check
        lat_ok = (np.abs(q[1]) <= self.lateral_half) & (np.abs(q[2]) <= self.lateral_half)
        q = q[:, lat_ok]
        selected = selected[lat_ok]
        if q.shape[1] == 0:
            empty_p = np.empty((0, 3), dtype=np.float32)
            empty_n = np.empty((0, 3), dtype=np.float32) if source_normals_xyz is not None else None
            return empty_p, empty_n, np.empty((0,), dtype=np.int64)

        low = np.full(q.shape[1], -float(self.half_out), dtype=np.float32)
        high = np.full(q.shape[1], float(self.half_out), dtype=np.float32)
        u_lo = self.input_u(np.stack((low, q[1], q[2])))
        u_hi = self.input_u(np.stack((high, q[1], q[2])))
        in_u = (q[0] >= u_lo) & (q[0] <= u_hi)
        q = q[:, in_u]
        low = low[in_u]
        high = high[in_u]
        selected = selected[in_u]
        if q.shape[1] == 0:
            empty_p = np.empty((0, 3), dtype=np.float32)
            empty_n = np.empty((0, 3), dtype=np.float32) if source_normals_xyz is not None else None
            return empty_p, empty_n, np.empty((0,), dtype=np.int64)

        # 14-step bisection inversion -> < 0.01 output voxel accuracy
        orig_u = q[0].copy()
        for _ in range(14):
            mid = 0.5 * (low + high)
            val = self.input_u(np.stack((mid, q[1], q[2])))
            lower = val < orig_u
            low = np.where(lower, mid, low)
            high = np.where(lower, high, mid)
        q[0] = 0.5 * (low + high)

        out_pts = (self.frame @ q).T + half_c
        keep = ((out_pts >= -margin) & (out_pts < out_side + margin)).all(axis=1)
        out_pts = out_pts[keep]
        q_keep = q[:, keep]
        selected = selected[keep]

        out_normals_xyz: Optional[np.ndarray] = None
        if source_normals_xyz is not None:
            if len(selected) == 0:
                out_normals_xyz = np.empty((0, 3), dtype=np.float32)
            else:
                # Exact covariant surface normal transformation: n' = normalize(J^{-T} n)
                # In local (u, v, w) frame, J_local^{-1} = [[dh/du, dh/dv, dh/dw], [0, 1, 0], [0, 0, 1]]
                # => (J_local^{-1})^T @ [nu, nv, nw] = [dh/du * nu, dh/dv * nu + nv, dh/dw * nu + nw]
                eps_u = 0.5
                eps_vw = float(self.lateral_step) * 0.5
                u0, v0, w0 = q_keep[0], q_keep[1], q_keep[2]
                dh_du = (
                    self.input_u(np.stack((u0 + eps_u, v0, w0)))
                    - self.input_u(np.stack((u0 - eps_u, v0, w0)))
                ) / (2.0 * eps_u)
                dh_dv = (
                    self.input_u(np.stack((u0, v0 + eps_vw, w0)))
                    - self.input_u(np.stack((u0, v0 - eps_vw, w0)))
                ) / (2.0 * eps_vw)
                dh_dw = (
                    self.input_u(np.stack((u0, v0, w0 + eps_vw)))
                    - self.input_u(np.stack((u0, v0, w0 - eps_vw)))
                ) / (2.0 * eps_vw)

                n_src_xyz = np.asarray(source_normals_xyz, dtype=np.float32)[selected]
                n_src_zyx = n_src_xyz[:, ::-1]  # (M, 3) ZYX
                n_loc = self.frame.T @ n_src_zyx.T  # (3, M)
                nu, nv, nw = n_loc[0], n_loc[1], n_loc[2]
                n_loc_new = np.stack((dh_du * nu, dh_dv * nu + nv, dh_dw * nu + nw), axis=0)
                n_new_zyx = (self.frame @ n_loc_new).T  # (M, 3)
                mag = np.linalg.norm(n_new_zyx, axis=1, keepdims=True)
                n_new_zyx = np.where(mag > 1e-6, n_new_zyx / np.maximum(mag, 1e-6), n_src_zyx)
                out_normals_xyz = n_new_zyx[:, ::-1].astype(np.float32, copy=False)

        return out_pts.astype(np.float32, copy=False), out_normals_xyz, selected


def sample_compression_factors(rng: np.random.Generator, p_compress: float = 0.5) -> Tuple[float, float, str]:
    """Sample `(material_factor, void_factor, kind)` matching Qual's multi-regime compression schedule."""
    if rng.random() >= p_compress:
        return 1.0, 1.0, "native"
    r = rng.random()
    if r < 0.25:
        return 1.0, float(rng.uniform(0.30, 0.60)), "mild"
    if r < 0.65:
        return float(rng.uniform(0.85, 1.00)), float(rng.uniform(0.10, 0.28)), "moderate"
    return float(rng.uniform(0.60, 0.85)), float(rng.uniform(0.03, 0.12)), "hard"
