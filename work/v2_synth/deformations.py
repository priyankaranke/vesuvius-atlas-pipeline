"""Exact GT-Preserving 3D Synthetic Geometric & CT Deformation Suite for PHerc0211 Baseline v2.

Implements four composable physical augmentation families targeting observed PHerc0211 weaknesses:
  (A) Smooth Diffeomorphic 3D Bend / Sharp Triangular Corner / Pinch / Wave / Helical Twist
      (`GeometricWarp3D`): analytic triangular + twist diffeomorphism in local sheet frame with
      strictly positive Jacobian determinant (`det(D Psi) > 0` everywhere), exact 1D-Newton forward
      inversion (`< 1e-5 vx`), and closed-form covariant normal transform `n' = normalize(J^{-T} n)`.
  (B) Enhanced Anisotropic Variable-Pitch Crushing (`SheetCompactionV2`): generalizes void-first
      1D compaction with smooth spatial crush gradients (`radial_gradient`, `quadrant_pocket`,
      `uniform`), crushing one quadrant down to 4-6 vx wrap spacing while keeping normal spacing
      elsewhere, with exact covariant fan-tilt normals and guaranteed `det(J) > 0`.
  (C) Physical CT Appearance & Degradation Synthesis (`CTAppearanceDegrader`): localized faint
      papyrus contrast pockets, additive + multiplicative photon shot noise, directional/anisotropic
      blur, synchrotron concentric Z-column ring-artifact streaks, and 3D brightness/gamma drift.
  (D) Synthetic Transverse Micro-Crack & Fracture Injection (`MicroCrackInjector`, optional toggle):
      injects 1-3 vx narrow wavy, spatially-finite dark fissures cutting transversely (>= 50 deg
      from sheet normal) across papyrus wraps while keeping GT sheet identity 100% continuous.

Coordinate conventions (100% consistent with `work/surface_model/`):
- CT arrays & masks: `(Z, Y, X)` order (`axis 0 = Z, axis 1 = Y, axis 2 = X`).
- Surface points `pts_zyx`: `(N, 3)` float32 in `(Z, Y, X)` order.
- Surface normals `nrm_xyz`: `(N, 3)` float32 unit vectors in `(X, Y, Z)` order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, grey_closing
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
            iz = int(math.floor(z))
            iy = int(math.floor(y))
            ix = int(math.floor(x))
            wz1 = z - iz
            wy1 = y - iy
            wx1 = x - ix
            wz0 = 1.0 - wz1
            wy0 = 1.0 - wy1
            wx0 = 1.0 - wx1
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

    @njit(cache=True, nogil=True)
    def _invert_columns_numba(
        cumulative: np.ndarray,
        weights: np.ndarray,
        u_in: np.ndarray,
        u_out: np.ndarray,
    ) -> np.ndarray:
        """Fast monotone 1D piecewise-linear column inversion for SheetCompactionV2."""
        nu_in, ny, nx = cumulative.shape
        nu_out = u_out.shape[0]
        inv = np.empty((nu_out, ny, nx), np.float32)
        u0 = np.float64(u_in[0])
        u_last = np.float64(u_in[nu_in - 1])
        for iy in range(ny):
            for ix in range(nx):
                p0 = np.float64(cumulative[0, iy, ix])
                p_last = np.float64(cumulative[nu_in - 1, iy, ix])
                w0 = np.float64(weights[0, iy, ix])
                w_last = np.float64(weights[nu_in - 1, iy, ix])
                j = 0
                for k in range(nu_out):
                    uo = np.float64(u_out[k])
                    if uo <= p0:
                        inv[k, iy, ix] = np.float32(u0 + (uo - p0) / w0)
                    elif uo >= p_last:
                        inv[k, iy, ix] = np.float32(u_last + (uo - p_last) / w_last)
                    else:
                        while j + 1 < nu_in - 1 and cumulative[j + 1, iy, ix] < uo:
                            j += 1
                        pa = np.float64(cumulative[j, iy, ix])
                        pb = np.float64(cumulative[j + 1, iy, ix])
                        denom = pb - pa
                        t = (uo - pa) / denom if denom > 1e-12 else 0.0
                        inv[k, iy, ix] = np.float32(u_in[j] + t * (u_in[j + 1] - u_in[j]))
        return inv

    @njit(cache=True, nogil=True, fastmath=True)
    def _eval_geom_vw_scalar(
        v: float,
        w: float,
        bend_a: float,
        bend_v0: float,
        bend_r: float,
        bend_taper_w: float,
        bend2_a: float,
        bend2_w0: float,
        bend2_r: float,
        w1_a: float,
        w1_kv: float,
        w1_kw: float,
        w1_ph: float,
        w2_a: float,
        w2_kv: float,
        w2_kw: float,
        w2_ph: float,
        surf_c0: float,
        pinch_a: float,
        pinch_v0: float,
        pinch_w0: float,
        pinch_slat: float,
        lat_a: float,
        lat_v0: float,
        lat_w0: float,
        lat_s: float,
        twist_max: float,
    ) -> Tuple[float, float, float, float, float]:
        """Precompute all (v, w)-only terms once per voxel (hoisted out of AA tap loop!)."""
        if lat_a != 0.0:
            dv = v - lat_v0
            dw = w - lat_w0
            vt = v + lat_a * dv * math.exp(-0.5 * (dv * dv + dw * dw) / (lat_s * lat_s))
        else:
            vt = v

        fsurf = -surf_c0
        if bend_a != 0.0:
            dv1 = v - bend_v0
            d1 = math.sqrt(dv1 * dv1 + bend_r * bend_r) - bend_r
            tw = 1.0 + bend_taper_w * math.tanh(w / 48.0) if bend_taper_w != 0.0 else 1.0
            fsurf += bend_a * d1 * tw
        if bend2_a != 0.0:
            dw2 = w - bend2_w0
            fsurf += bend2_a * (math.sqrt(dw2 * dw2 + bend2_r * bend2_r) - bend2_r)
        if w1_a != 0.0:
            fsurf += w1_a * math.sin(w1_kv * v + w1_kw * w + w1_ph)
        if w2_a != 0.0:
            fsurf += w2_a * math.sin(w2_kv * v + w2_kw * w + w2_ph)

        if pinch_a != 0.0:
            dvp = v - pinch_v0
            dwp = w - pinch_w0
            ep = math.exp(-0.5 * (dvp * dvp + dwp * dwp) / (pinch_slat * pinch_slat))
        else:
            ep = 0.0

        if twist_max != 0.0:
            th = twist_max * math.tanh(w / 48.0)
            cth = math.cos(th)
            sth = math.sin(th)
        else:
            cth = 1.0
            sth = 0.0
        return vt, fsurf, ep, cth, sth

    @njit(cache=True, nogil=True, fastmath=True)
    def _sample_inverse_scalar(
        inv: np.ndarray,
        u1: float,
        v1: float,
        w1: float,
        half_out: float,
        lat_half: float,
        lat_step: float,
    ) -> float:
        nu, ny, nx = inv.shape
        fu = u1 + half_out
        fv = (v1 + lat_half) / lat_step
        fw = (w1 + lat_half) / lat_step
        iv = int(math.floor(fv))
        iw = int(math.floor(fw))
        wv1 = fv - iv
        ww1 = fw - iw
        wv0 = 1.0 - wv1
        ww0 = 1.0 - ww1
        iv0 = min(max(iv, 0), ny - 1)
        iv1 = min(max(iv + 1, 0), ny - 1)
        iw0 = min(max(iw, 0), nx - 1)
        iw1 = min(max(iw + 1, 0), nx - 1)

        if fu < 0.0:
            v_0 = (
                wv0 * (ww0 * inv[0, iv0, iw0] + ww1 * inv[0, iv0, iw1])
                + wv1 * (ww0 * inv[0, iv1, iw0] + ww1 * inv[0, iv1, iw1])
            )
            v_1 = (
                wv0 * (ww0 * inv[1, iv0, iw0] + ww1 * inv[1, iv0, iw1])
                + wv1 * (ww0 * inv[1, iv1, iw0] + ww1 * inv[1, iv1, iw1])
            )
            return v_0 + fu * (v_1 - v_0)
        if fu > float(nu - 1):
            hi = nu - 1
            v_hi = (
                wv0 * (ww0 * inv[hi, iv0, iw0] + ww1 * inv[hi, iv0, iw1])
                + wv1 * (ww0 * inv[hi, iv1, iw0] + ww1 * inv[hi, iv1, iw1])
            )
            v_lo = (
                wv0 * (ww0 * inv[hi - 1, iv0, iw0] + ww1 * inv[hi - 1, iv0, iw1])
                + wv1 * (ww0 * inv[hi - 1, iv1, iw0] + ww1 * inv[hi - 1, iv1, iw1])
            )
            return v_hi + (fu - float(hi)) * (v_hi - v_lo)

        iu = int(math.floor(fu))
        wu1 = fu - iu
        wu0 = 1.0 - wu1
        iu0 = min(max(iu, 0), nu - 1)
        iu1 = min(max(iu + 1, 0), nu - 1)
        return (
            wu0 * (wv0 * (ww0 * inv[iu0, iv0, iw0] + ww1 * inv[iu0, iv0, iw1])
                   + wv1 * (ww0 * inv[iu0, iv1, iw0] + ww1 * inv[iu0, iv1, iw1]))
            + wu1 * (wv0 * (ww0 * inv[iu1, iv0, iw0] + ww1 * inv[iu1, iv0, iw1])
                     + wv1 * (ww0 * inv[iu1, iv1, iw0] + ww1 * inv[iu1, iv1, iw1]))
        )

    @njit(cache=True, nogil=True, fastmath=True)
    def _warp_ct_composed_numba(
        ct_src: np.ndarray,
        ignore_src: np.ndarray,
        has_ignore: bool,
        out_side: int,
        center: np.ndarray,
        frame: np.ndarray,
        # Compaction params
        has_comp: bool,
        comp_inv: np.ndarray,
        comp_half_out: float,
        comp_lat_half: float,
        comp_lat_step: float,
        # Geometric warp params (packed 27-element float64 array)
        has_geom: bool,
        gp: np.ndarray,
        # AA taps along output normal u
        aa_offsets: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero-allocation register-fused 3D CT + ignore_mask warper for (CompactionV2 o GeomWarp3D)."""
        zmax = float(ct_src.shape[0] - 1)
        ymax = float(ct_src.shape[1] - 1)
        xmax = float(ct_src.shape[2] - 1)
        zsz, ysz, xsz = ct_src.shape
        half_c = 0.5 * float(out_side - 1)
        n_taps = aa_offsets.shape[0]
        inv_taps = 1.0 / float(n_taps)

        cz = float(center[0])
        cy = float(center[1])
        cx = float(center[2])

        f00, f01, f02 = float(frame[0, 0]), float(frame[0, 1]), float(frame[0, 2])
        f10, f11, f12 = float(frame[1, 0]), float(frame[1, 1]), float(frame[1, 2])
        f20, f21, f22 = float(frame[2, 0]), float(frame[2, 1]), float(frame[2, 2])

        gp0, gp1, gp2, gp3 = gp[0], gp[1], gp[2], gp[3]
        gp4, gp5, gp6 = gp[4], gp[5], gp[6]
        gp7, gp8, gp9, gp10 = gp[7], gp[8], gp[9], gp[10]
        gp11, gp12, gp13, gp14 = gp[11], gp[12], gp[13], gp[14]
        gp15 = gp[15]
        pinch_a, pinch_u0, pinch_v0, pinch_w0, pinch_su, pinch_slat = (
            gp[16], gp[17], gp[18], gp[19], gp[20], gp[21]
        )
        lat_a, lat_v0, lat_w0, lat_s = gp[22], gp[23], gp[24], gp[25]
        twist_max = gp[26]
        has_pinch = has_geom and (pinch_a != 0.0)
        has_twist = has_geom and (twist_max != 0.0)
        inv_pinch_su = 1.0 / pinch_su if has_pinch else 0.0

        ct_out = np.empty((out_side, out_side, out_side), np.uint8)
        inside = np.empty((out_side, out_side, out_side), np.bool_)
        ign_out = np.empty((out_side, out_side, out_side), np.uint8) if has_ignore else np.empty((1, 1, 1), np.uint8)

        for iz in range(out_side):
            dz = float(iz) - half_c
            uz0 = f00 * dz
            vz0 = f01 * dz
            wz0 = f02 * dz
            for iy in range(out_side):
                dy = float(iy) - half_c
                uzy = uz0 + f10 * dy
                vzy = vz0 + f11 * dy
                wzy = wz0 + f12 * dy
                for ix in range(out_side):
                    dx = float(ix) - half_c
                    u0 = uzy + f20 * dx
                    v0 = vzy + f21 * dx
                    w0 = wzy + f22 * dx

                    # Hoist all (v0, w0)-only trig/exp/sqrt OUTSIDE the AA tap loop!
                    if has_geom:
                        vt, fsurf, ep, cth, sth = _eval_geom_vw_scalar(
                            v0, w0,
                            gp0, gp1, gp2, gp3,
                            gp4, gp5, gp6,
                            gp7, gp8, gp9, gp10,
                            gp11, gp12, gp13, gp14,
                            gp15,
                            pinch_a, pinch_v0, pinch_w0, pinch_slat,
                            lat_a, lat_v0, lat_w0, lat_s,
                            twist_max,
                        )
                        pinch_scale = pinch_a * pinch_su * ep
                    else:
                        vt, fsurf, cth, sth, pinch_scale = v0, 0.0, 1.0, 0.0, 0.0

                    acc = 0.0
                    in_ok = True
                    ign_hit = False

                    for t in range(n_taps):
                        ut = u0 + float(aa_offsets[t])
                        if has_geom:
                            if has_pinch:
                                ut = ut + pinch_scale * math.tanh((ut - pinch_u0) * inv_pinch_su) - fsurf
                            else:
                                ut = ut - fsurf
                            if has_twist:
                                u1 = cth * ut + sth * vt
                                v1 = -sth * ut + cth * vt
                            else:
                                u1 = ut
                                v1 = vt
                        else:
                            u1 = ut
                            v1 = v0

                        if has_comp:
                            u_src = _sample_inverse_scalar(
                                comp_inv, u1, v1, w0, comp_half_out, comp_lat_half, comp_lat_step
                            )
                        else:
                            u_src = u1

                        sz = cz + f00 * u_src + f01 * v1 + f02 * w0
                        sy = cy + f10 * u_src + f11 * v1 + f12 * w0
                        sx = cx + f20 * u_src + f21 * v1 + f22 * w0

                        if sz < 0.0 or sy < 0.0 or sx < 0.0 or sz > zmax or sy > ymax or sx > xmax:
                            in_ok = False
                            continue

                        izs = int(math.floor(sz))
                        iys = int(math.floor(sy))
                        ixs = int(math.floor(sx))
                        wz1_ = sz - izs
                        wy1_ = sy - iys
                        wx1_ = sx - ixs
                        wz0_ = 1.0 - wz1_
                        wy0_ = 1.0 - wy1_
                        wx0_ = 1.0 - wx1_
                        iz0 = min(max(izs, 0), zsz - 1)
                        iz1 = min(max(izs + 1, 0), zsz - 1)
                        iy0 = min(max(iys, 0), ysz - 1)
                        iy1 = min(max(iys + 1, 0), ysz - 1)
                        ix0 = min(max(ixs, 0), xsz - 1)
                        ix1 = min(max(ixs + 1, 0), xsz - 1)

                        val = (
                            wz0_ * (wy0_ * (wx0_ * ct_src[iz0, iy0, ix0] + wx1_ * ct_src[iz0, iy0, ix1])
                                    + wy1_ * (wx0_ * ct_src[iz0, iy1, ix0] + wx1_ * ct_src[iz0, iy1, ix1]))
                            + wz1_ * (wy0_ * (wx0_ * ct_src[iz1, iy0, ix0] + wx1_ * ct_src[iz1, iy0, ix1])
                                      + wy1_ * (wx0_ * ct_src[iz1, iy1, ix0] + wx1_ * ct_src[iz1, iy1, ix1]))
                        )
                        acc += val * inv_taps

                        if has_ignore and not ign_hit:
                            if (
                                ignore_src[iz0, iy0, ix0] > 0 or ignore_src[iz0, iy0, ix1] > 0
                                or ignore_src[iz0, iy1, ix0] > 0 or ignore_src[iz0, iy1, ix1] > 0
                                or ignore_src[iz1, iy0, ix0] > 0 or ignore_src[iz1, iy0, ix1] > 0
                                or ignore_src[iz1, iy1, ix0] > 0 or ignore_src[iz1, iy1, ix1] > 0
                            ):
                                ign_hit = True

                    inside[iz, iy, ix] = in_ok
                    if in_ok:
                        iv_out = int(math.floor(acc + 0.5))
                        if iv_out < 0:
                            iv_out = 0
                        elif iv_out > 255:
                            iv_out = 255
                        ct_out[iz, iy, ix] = np.uint8(iv_out)
                    else:
                        ct_out[iz, iy, ix] = np.uint8(0)
                    if has_ignore:
                        ign_out[iz, iy, ix] = np.uint8(1 if (ign_hit or not in_ok) else 0)

        return ct_out, inside, ign_out

    @njit(cache=True, nogil=True, fastmath=True)
    def _inject_cracks_numba(
        ct_u8: np.ndarray,
        bg_val: float,
        # Each crack row: [nc0, nc1, nc2, t10, t11, t12, t20, t21, t22, cz, cy, cx, w_amp, k1, k2, ph1, ph2, inv2s2, inv2e1, inv2e2, atten]
        cracks: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        """Zero-allocation register-fused transverse wavy micro-crack injector (~2-4 ms on 128^3)."""
        nz, ny, nx = ct_u8.shape
        n_cracks = cracks.shape[0]
        hz = 0.5 * float(nz - 1)
        hy = 0.5 * float(ny - 1)
        hx = 0.5 * float(nx - 1)
        out = np.empty((nz, ny, nx), np.uint8)
        hit_cnt = 0

        for iz in range(nz):
            z0 = float(iz) - hz
            for iy in range(ny):
                y0 = float(iy) - hy
                for ix in range(nx):
                    x0 = float(ix) - hx
                    m_max = 0.0
                    for c in range(n_cracks):
                        dz = z0 - cracks[c, 9]
                        dy = y0 - cracks[c, 10]
                        dx = x0 - cracks[c, 11]
                        dn = cracks[c, 0] * dz + cracks[c, 1] * dy + cracks[c, 2] * dx
                        # Quick reject if far from crack plane (> w_amp + 4*sigma)
                        if abs(dn) > cracks[c, 12] + 6.0:
                            continue
                        c1 = cracks[c, 3] * dz + cracks[c, 4] * dy + cracks[c, 5] * dx
                        c2 = cracks[c, 6] * dz + cracks[c, 7] * dy + cracks[c, 8] * dx
                        wavy = dn + cracks[c, 12] * math.sin(cracks[c, 13] * c1 + cracks[c, 15]) * math.cos(cracks[c, 14] * c2 + cracks[c, 16])
                        prof = math.exp(-(wavy * wavy) * cracks[c, 17])
                        if prof < 1e-3:
                            continue
                        env = math.exp(-(c1 * c1) * cracks[c, 18] - (c2 * c2) * cracks[c, 19]) * 1.45
                        if env > 1.0:
                            env = 1.0
                        val = cracks[c, 20] * prof * env
                        if val > m_max:
                            m_max = val
                    if m_max > 0.25:
                        hit_cnt += 1
                    if m_max > 1e-4:
                        v_f = (1.0 - m_max) * float(ct_u8[iz, iy, ix]) + m_max * bg_val
                        iv_o = int(math.floor(v_f + 0.5))
                        if iv_o < 0:
                            iv_o = 0
                        elif iv_o > 255:
                            iv_o = 255
                        out[iz, iy, ix] = np.uint8(iv_o)
                    else:
                        out[iz, iy, ix] = ct_u8[iz, iy, ix]
        return out, hit_cnt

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
        n_zyx = n_xyz[:, ::-1]  # XYZ -> ZYX
        norms = np.linalg.norm(n_zyx, axis=1)
        valid = norms > 0.5
        if valid.sum() >= 32:
            n_zyx = n_zyx[valid] / norms[valid, None]
            s = (n_zyx.T @ n_zyx) / float(len(n_zyx))
            vals, vecs = np.linalg.eigh(s)
            normal = vecs[:, -1].astype(np.float32)
            conf = float((vals[-1] - vals[-2]) / max(float(vals[-1]), 1e-9))
            return normal, conf

    ci = np.clip(np.rint(c).astype(int), 12, np.asarray(ct_src.shape) - 13)
    patch = np.asarray(
        ct_src[tuple(slice(int(v - 12), int(v + 13)) for v in ci)], dtype=np.float32
    )
    g = np.array(np.gradient(gaussian_filter(patch, 1.0))).reshape(3, -1)
    vals, vecs = np.linalg.eigh((g @ g.T) / max(1, g.shape[1]))
    normal = vecs[:, -1].astype(np.float32)
    conf = float((vals[-1] - vals[-2]) / max(float(vals[-1]), 1e-9))
    return normal, conf


def frame_for(normal_zyx: np.ndarray, tangent_angle: float = 0.0) -> np.ndarray:
    """Build right-handed orthonormal 3x3 basis `[e_n, e_t1, e_t2]` in ZYX order.

    If `normal_zyx` is roughly horizontal (in XY, like real scroll wraps), `e_t2` starts roughly
    aligned with the Z axis (`[1, 0, 0]`) before applying `tangent_angle` rotation in the tangent
    plane, so `tangent_angle=0` bends/corners align naturally with scroll cross-sections!
    """
    n = np.asarray(normal_zyx, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    # Prefer scroll-Z reference axis [1, 0, 0] when not nearly parallel to n
    z_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, z_axis))) < 0.90:
        b0 = z_axis - n * float(np.dot(n, z_axis))
        b0 = b0 / max(float(np.linalg.norm(b0)), 1e-9)
        t0 = np.cross(b0, n)
        t0 = t0 / max(float(np.linalg.norm(t0)), 1e-9)
    else:
        t0 = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(n)))]
        t0 = t0 - n * float(np.dot(n, t0))
        t0 = t0 / max(float(np.linalg.norm(t0)), 1e-9)
        b0 = np.cross(n, t0)

    if tangent_angle != 0.0:
        c = math.cos(float(tangent_angle))
        s = math.sin(float(tangent_angle))
        t1 = c * t0 + s * b0
        t2 = -s * t0 + c * b0
    else:
        t1, t2 = t0, b0

    # Ensure det(frame) == +1 (right-handed)
    if float(np.dot(np.cross(n, t1), t2)) < 0.0:
        t2 = -t2
    return np.stack((n, t1, t2), axis=1).astype(np.float32)


# ==============================================================================
# (A) Smooth Diffeomorphic 3D Bend / Corner / Pinch / Wave / Helical Twist
# ==============================================================================


@dataclass
class GeometricWarp3DParams:
    """Parameters for an analytic, strictly diffeomorphic 3D sheet warp in local `(u, v, w)` frame."""
    # Primary bend or sharp triangular corner: A * (sqrt((v - v0)^2 + r^2) - r) * (1 + taper * tanh(w/48))
    bend_a: float = 0.0
    bend_v0: float = 0.0
    bend_r: float = 16.0
    bend_taper_w: float = 0.0
    # Secondary orthogonal bend along w: A2 * (sqrt((w - w0)^2 + r2^2) - r2)
    bend2_a: float = 0.0
    bend2_w0: float = 0.0
    bend2_r: float = 24.0
    # Two-harmonic wavy buckling / delamination
    w1_a: float = 0.0
    w1_kv: float = 0.0
    w1_kw: float = 0.0
    w1_ph: float = 0.0
    w2_a: float = 0.0
    w2_kv: float = 0.0
    w2_kw: float = 0.0
    w2_ph: float = 0.0
    # Local 3D normal pinch (>0) or delamination pocket (<0), clamped >= -0.55 for det(J) > 0
    pinch_a: float = 0.0
    pinch_u0: float = 0.0
    pinch_v0: float = 0.0
    pinch_w0: float = 0.0
    pinch_su: float = 18.0
    pinch_slat: float = 28.0
    # Lateral pinch/expansion in v, clamped to [-0.40, 0.55] for det(J) > 0
    lat_a: float = 0.0
    lat_v0: float = 0.0
    lat_w0: float = 0.0
    lat_s: float = 32.0
    # Smooth helical twist around w: theta(w) = twist_max * tanh(w/48), det == 1 identically
    twist_max: float = 0.0
    # Human-readable label
    kind: str = "identity"

    def __post_init__(self) -> None:
        self.bend_r = max(float(self.bend_r), 3.0)
        self.bend2_r = max(float(self.bend2_r), 4.0)
        self.pinch_su = max(float(self.pinch_su), 6.0)
        self.pinch_slat = max(float(self.pinch_slat), 10.0)
        self.lat_s = max(float(self.lat_s), 12.0)
        # Hard analytic diffeomorphism guards: guarantee det(D Psi) >= 0.25 everywhere!
        self.pinch_a = float(np.clip(self.pinch_a, -0.55, 2.50))
        self.lat_a = float(np.clip(self.lat_a, -0.40, 0.55))
        self.twist_max = float(np.clip(self.twist_max, -0.50, 0.50))

    def is_identity(self) -> bool:
        return (
            self.bend_a == 0.0 and self.bend2_a == 0.0
            and self.w1_a == 0.0 and self.w2_a == 0.0
            and self.pinch_a == 0.0 and self.lat_a == 0.0
            and self.twist_max == 0.0
        )


class GeometricWarp3D:
    """Exact analytic 3D diffeomorphism synthesizing tight bends, triangular corners, waves,
    local 3D pinches/delaminations, and helical twists from clean papyrus segments.

    Pull-back map (output -> source) in local frame `(u, v, w)`:
        Psi_tri(u, v, w) = (u + p_u(u, v, w) - f_surf(v, w),  v + g_v(v, w),  w)
        Psi_twist(ut, vt, w) = (cos(th(w)) ut + sin(th(w)) vt, -sin(th(w)) ut + cos(th(w)) vt, w)
        Psi = Psi_twist o Psi_tri

    Properties:
    - Strictly diffeomorphic everywhere:
      `det(D Psi) = (1 + dp_u/du) * (1 + dg_v/dv) >= 0.45 * 0.60 = 0.27 > 0`.
    - Exact closed-form analytic Jacobian `D Psi` -> covariant normals accurate to `< 0.01 deg`.
    - Exact 1D-Newton forward inversion `Phi = Psi^{-1}` -> `< 1e-5 vx` point round-trip error.
    """

    def __init__(
        self,
        src_shape: Tuple[int, int, int],
        frame: np.ndarray,
        params: GeometricWarp3DParams,
        *,
        center_zyx: Optional[np.ndarray] = None,
    ) -> None:
        self.src_shape = tuple(int(s) for s in src_shape)
        self.center = (
            (np.asarray(self.src_shape, dtype=np.float32) - 1.0) * 0.5
            if center_zyx is None
            else np.asarray(center_zyx, dtype=np.float32)
        )
        self.frame = np.asarray(frame, dtype=np.float32)
        self.params = params
        self.native = params.is_identity()

        # Center f_surf over [-48, 48]^2 so the deformed patch stays centered inside the 224^3 halo!
        if self.native:
            self.surf_c0 = 0.0
        else:
            vv, ww = np.meshgrid(
                np.linspace(-48.0, 48.0, 17, dtype=np.float64),
                np.linspace(-48.0, 48.0, 17, dtype=np.float64),
                indexing="ij",
            )
            raw_f = self._eval_f_surf_raw(vv, ww)
            self.surf_c0 = float(np.mean(raw_f))

        self._gp = self._pack_params()

    def _pack_params(self) -> np.ndarray:
        p = self.params
        return np.array(
            [
                p.bend_a, p.bend_v0, p.bend_r, p.bend_taper_w,
                p.bend2_a, p.bend2_w0, p.bend2_r,
                p.w1_a, p.w1_kv, p.w1_kw, p.w1_ph,
                p.w2_a, p.w2_kv, p.w2_kw, p.w2_ph,
                self.surf_c0,
                p.pinch_a, p.pinch_u0, p.pinch_v0, p.pinch_w0, p.pinch_su, p.pinch_slat,
                p.lat_a, p.lat_v0, p.lat_w0, p.lat_s,
                p.twist_max,
            ],
            dtype=np.float64,
        )

    def _eval_f_surf_raw(self, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        p = self.params
        out = np.zeros_like(v, dtype=np.float64)
        if p.bend_a != 0.0:
            dv = v - p.bend_v0
            d1 = np.sqrt(dv * dv + p.bend_r * p.bend_r) - p.bend_r
            tw = 1.0 + p.bend_taper_w * np.tanh(w / 48.0) if p.bend_taper_w != 0.0 else 1.0
            out = out + p.bend_a * d1 * tw
        if p.bend2_a != 0.0:
            dw = w - p.bend2_w0
            out = out + p.bend2_a * (np.sqrt(dw * dw + p.bend2_r * p.bend2_r) - p.bend2_r)
        if p.w1_a != 0.0:
            out = out + p.w1_a * np.sin(p.w1_kv * v + p.w1_kw * w + p.w1_ph)
        if p.w2_a != 0.0:
            out = out + p.w2_a * np.sin(p.w2_kv * v + p.w2_kw * w + p.w2_ph)
        return out

    def _eval_f_surf_and_grad(
        self, v: np.ndarray, w: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        f = np.full_like(v, -self.surf_c0, dtype=np.float64)
        df_dv = np.zeros_like(v, dtype=np.float64)
        df_dw = np.zeros_like(v, dtype=np.float64)

        if p.bend_a != 0.0:
            dv = v - p.bend_v0
            rad = np.sqrt(dv * dv + p.bend_r * p.bend_r)
            d1 = rad - p.bend_r
            if p.bend_taper_w != 0.0:
                th_w = np.tanh(w / 48.0)
                tw = 1.0 + p.bend_taper_w * th_w
                dtw_dw = (p.bend_taper_w / 48.0) * (1.0 - th_w * th_w)
                f = f + p.bend_a * d1 * tw
                df_dv = df_dv + p.bend_a * (dv / rad) * tw
                df_dw = df_dw + p.bend_a * d1 * dtw_dw
            else:
                f = f + p.bend_a * d1
                df_dv = df_dv + p.bend_a * (dv / rad)

        if p.bend2_a != 0.0:
            dw = w - p.bend2_w0
            rad2 = np.sqrt(dw * dw + p.bend2_r * p.bend2_r)
            f = f + p.bend2_a * (rad2 - p.bend2_r)
            df_dw = df_dw + p.bend2_a * (dw / rad2)

        if p.w1_a != 0.0:
            ph1 = p.w1_kv * v + p.w1_kw * w + p.w1_ph
            c1 = np.cos(ph1)
            f = f + p.w1_a * np.sin(ph1)
            df_dv = df_dv + (p.w1_a * p.w1_kv) * c1
            df_dw = df_dw + (p.w1_a * p.w1_kw) * c1

        if p.w2_a != 0.0:
            ph2 = p.w2_kv * v + p.w2_kw * w + p.w2_ph
            c2 = np.cos(ph2)
            f = f + p.w2_a * np.sin(ph2)
            df_dv = df_dv + (p.w2_a * p.w2_kv) * c2
            df_dw = df_dw + (p.w2_a * p.w2_kw) * c2

        return f, df_dv, df_dw

    def pullback_local(self, q_out: np.ndarray) -> np.ndarray:
        """Map local output coords `(3, N)` `(u, v, w)` -> local source/mid coords `(u1, v1, w1)`."""
        q = np.asarray(q_out, dtype=np.float64)
        if self.native:
            return q.astype(np.float32)
        p = self.params
        u, v, w = q[0], q[1], q[2]

        if p.lat_a != 0.0:
            dv = v - p.lat_v0
            dw = w - p.lat_w0
            ev = np.exp(-0.5 * (dv * dv + dw * dw) / (p.lat_s * p.lat_s))
            vt = v + p.lat_a * dv * ev
        else:
            vt = v

        fsurf = self._eval_f_surf_raw(v, w) - self.surf_c0
        if p.pinch_a != 0.0:
            dvp = v - p.pinch_v0
            dwp = w - p.pinch_w0
            ep = np.exp(-0.5 * (dvp * dvp + dwp * dwp) / (p.pinch_slat * p.pinch_slat))
            pu = p.pinch_a * p.pinch_su * np.tanh((u - p.pinch_u0) / p.pinch_su) * ep
        else:
            pu = 0.0
        ut = u + pu - fsurf

        if p.twist_max != 0.0:
            th = p.twist_max * np.tanh(w / 48.0)
            cth, sth = np.cos(th), np.sin(th)
            u1 = cth * ut + sth * vt
            v1 = -sth * ut + cth * vt
        else:
            u1, v1 = ut, vt

        return np.stack((u1, v1, w), axis=0).astype(np.float32)

    def forward_local(self, q_in: np.ndarray, *, n_newton: int = 8) -> np.ndarray:
        """Exact forward map `(3, N)` `(u1, v1, w1) -> (u, v, w)` via 1D monotone Newton inversion."""
        q = np.asarray(q_in, dtype=np.float64)
        if self.native:
            return q.astype(np.float32)
        p = self.params
        u1, v1, w = q[0], q[1], q[2]

        # 1. Exact inverse of helical twist
        if p.twist_max != 0.0:
            th = p.twist_max * np.tanh(w / 48.0)
            cth, sth = np.cos(th), np.sin(th)
            ut = cth * u1 - sth * v1
            vt = sth * u1 + cth * v1
        else:
            ut, vt = u1, v1

        # 2. Invert v + g_v(v, w) = vt (strictly monotone: dv_t/dv >= 0.60)
        if p.lat_a != 0.0:
            v = vt.copy()
            inv_s2 = 1.0 / (p.lat_s * p.lat_s)
            dw = w - p.lat_w0
            ew = np.exp(-0.5 * dw * dw * inv_s2)
            for _ in range(n_newton):
                dv = v - p.lat_v0
                ev = np.exp(-0.5 * dv * dv * inv_s2) * ew
                res = v + p.lat_a * dv * ev - vt
                deriv = 1.0 + p.lat_a * (1.0 - dv * dv * inv_s2) * ev
                v = v - res / np.maximum(deriv, 0.2)
        else:
            v = vt

        # 3. Invert u + p_u(u, v, w) = ut + f_surf(v, w) (strictly monotone: du_t/du >= 0.45)
        fsurf = self._eval_f_surf_raw(v, w) - self.surf_c0
        rhs = ut + fsurf
        if p.pinch_a != 0.0:
            dvp = v - p.pinch_v0
            dwp = w - p.pinch_w0
            ep = np.exp(-0.5 * (dvp * dvp + dwp * dwp) / (p.pinch_slat * p.pinch_slat))
            amp = p.pinch_a * ep
            u = rhs.copy()
            for _ in range(n_newton):
                x = (u - p.pinch_u0) / p.pinch_su
                tx = np.tanh(x)
                res = u + amp * p.pinch_su * tx - rhs
                deriv = 1.0 + amp * (1.0 - tx * tx)
                u = u - res / np.maximum(deriv, 0.2)
        else:
            u = rhs

        return np.stack((u, v, w), axis=0).astype(np.float32)

    def pullback_jacobian_and_det_local(
        self, q_out: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact closed-form Jacobian `D Psi_local(q_out)` of shape `(3, 3, N)` and `det(D Psi)` `(N,)`."""
        q = np.asarray(q_out, dtype=np.float64)
        n = q.shape[1]
        if self.native:
            jac = np.zeros((3, 3, n), dtype=np.float64)
            jac[0, 0] = 1.0
            jac[1, 1] = 1.0
            jac[2, 2] = 1.0
            return jac, np.ones(n, dtype=np.float64)

        p = self.params
        u, v, w = q[0], q[1], q[2]

        # D Psi_tri
        if p.lat_a != 0.0:
            dv = v - p.lat_v0
            dw = w - p.lat_w0
            inv_s2 = 1.0 / (p.lat_s * p.lat_s)
            ev = np.exp(-0.5 * (dv * dv + dw * dw) * inv_s2)
            vt = v + p.lat_a * dv * ev
            dvt_dv = 1.0 + p.lat_a * (1.0 - dv * dv * inv_s2) * ev
            dvt_dw = -p.lat_a * (dv * dw * inv_s2) * ev
        else:
            vt = v
            dvt_dv = np.ones(n, dtype=np.float64)
            dvt_dw = np.zeros(n, dtype=np.float64)

        fsurf, df_dv, df_dw = self._eval_f_surf_and_grad(v, w)
        if p.pinch_a != 0.0:
            dvp = v - p.pinch_v0
            dwp = w - p.pinch_w0
            inv_sl2 = 1.0 / (p.pinch_slat * p.pinch_slat)
            ep = np.exp(-0.5 * (dvp * dvp + dwp * dwp) * inv_sl2)
            tx = np.tanh((u - p.pinch_u0) / p.pinch_su)
            pu = p.pinch_a * p.pinch_su * tx * ep
            dut_du = 1.0 + p.pinch_a * (1.0 - tx * tx) * ep
            dut_dv = -pu * (dvp * inv_sl2) - df_dv
            dut_dw = -pu * (dwp * inv_sl2) - df_dw
        else:
            pu = 0.0
            dut_du = np.ones(n, dtype=np.float64)
            dut_dv = -df_dv
            dut_dw = -df_dw

        ut = u + pu - fsurf
        det = dut_du * dvt_dv  # det(D Psi_twist) == 1 identically!

        jac = np.zeros((3, 3, n), dtype=np.float64)
        if p.twist_max != 0.0:
            th_w = np.tanh(w / 48.0)
            th = p.twist_max * th_w
            dth_dw = (p.twist_max / 48.0) * (1.0 - th_w * th_w)
            cth, sth = np.cos(th), np.sin(th)
            u1 = cth * ut + sth * vt
            v1 = -sth * ut + cth * vt
            # Chain rule: D Psi = D Psi_twist @ D Psi_tri
            jac[0, 0] = cth * dut_du
            jac[0, 1] = cth * dut_dv + sth * dvt_dv
            jac[0, 2] = cth * dut_dw + sth * dvt_dw + dth_dw * v1
            jac[1, 0] = -sth * dut_du
            jac[1, 1] = -sth * dut_dv + cth * dvt_dv
            jac[1, 2] = -sth * dut_dw + cth * dvt_dw - dth_dw * u1
            jac[2, 2] = 1.0
        else:
            jac[0, 0] = dut_du
            jac[0, 1] = dut_dv
            jac[0, 2] = dut_dw
            jac[1, 1] = dvt_dv
            jac[1, 2] = dvt_dw
            jac[2, 2] = 1.0

        return jac, det

    def transform_normals_local(
        self, q_out: np.ndarray, n_in_loc: np.ndarray
    ) -> np.ndarray:
        """Exact covariant normal transform in local frame: `n_out = normalize((D Psi)^T n_in)`."""
        if self.native or q_out.shape[1] == 0:
            return n_in_loc.astype(np.float32, copy=False)
        jac, _ = self.pullback_jacobian_and_det_local(q_out)
        n_in = np.asarray(n_in_loc, dtype=np.float64)
        # (D Psi)^T @ n_in: out_i = sum_k jac[k, i] * n_in[k]
        out = np.einsum("kin,kn->in", jac, n_in)
        mag = np.linalg.norm(out, axis=0, keepdims=True)
        out = np.where(mag > 1e-8, out / np.maximum(mag, 1e-8), n_in)
        return out.astype(np.float32)

    def det_jacobian_grid(self, out_side: int = 128, step: int = 4) -> np.ndarray:
        """Evaluate `det(D Psi)` over a 3D grid covering the output cube."""
        half_c = 0.5 * (out_side - 1)
        lin = np.arange(-half_c, half_c + 1e-3, float(step), dtype=np.float32)
        zz, yy, xx = np.meshgrid(lin, lin, lin, indexing="ij")
        offsets = np.stack((zz.ravel(), yy.ravel(), xx.ravel()), axis=0)
        q_out = self.frame.T @ offsets
        _, det = self.pullback_jacobian_and_det_local(q_out)
        return det.reshape(zz.shape).astype(np.float32)

    def source_coordinates(self, output_offsets_zyx: np.ndarray) -> np.ndarray:
        q_out = self.frame.T @ np.asarray(output_offsets_zyx, dtype=np.float32)
        q_in = self.pullback_local(q_out)
        return self.center[:, None] + self.frame @ q_in

    def warp_ct(
        self,
        ct_src: np.ndarray,
        out_side: int = 128,
        *,
        antialias: bool = False,
        ignore_mask_src: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        comp = ComposedDeformation3D(ct_src.shape, self.frame, compaction=None, geom_warp=self, center_zyx=self.center)
        return comp.warp_ct(ct_src, out_side=out_side, antialias=antialias, ignore_mask_src=ignore_mask_src)

    def warp_points_and_normals(
        self,
        source_pts_zyx: np.ndarray,
        source_normals_xyz: Optional[np.ndarray] = None,
        *,
        out_side: int = 128,
        margin: int = 8,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        comp = ComposedDeformation3D(self.src_shape, self.frame, compaction=None, geom_warp=self, center_zyx=self.center)
        return comp.warp_points_and_normals(
            source_pts_zyx, source_normals_xyz, out_side=out_side, margin=margin
        )


# ==============================================================================
# (B) Enhanced Anisotropic Variable-Pitch Crushing (`SheetCompactionV2`)
# ==============================================================================


class SheetCompactionV2:
    """Anisotropic variable-pitch, void-first 1D diffeomorphism along local sheet normal.

    Extends `SheetCompaction` with a smooth 3D spatial crush-intensity field `s(u, v, w) in [0, 1]`:
    - `radial_gradient`: linear smooth ramp compressing one half/quadrant tightly (e.g. 4-6 vx pitch)
      while preserving gentle/native spacing on the opposite side (PHerc0211 radial crush gradient!).
    - `quadrant_pocket`: localized Gaussian crush hotspot in one quadrant of the patch!
    - `uniform`: classic constant void-first compaction (100% compatible with Round-1 `SheetCompaction`).

    Guarantees:
    - `weights(u, v, w) >= void_lo >= 0.02 > 0` => `det(D Psi) = dh/du_out > 0` STRICTLY EVERYWHERE.
    - Exact covariant normals `n' = normalize(J^{-T} n)` including lateral fan-tilt `dh/dv, dh/dw`.
    """

    def __init__(
        self,
        ct_src: np.ndarray,
        frame: np.ndarray,
        material_lo: float,
        void_lo: float,
        *,
        material_hi: float = 1.0,
        void_hi: float = 1.0,
        mode: str = "radial_gradient",
        grad_dir_uvw: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        grad_offset: float = 0.0,
        grad_width: float = 30.0,
        pocket_center_uvw: Tuple[float, float, float] = (0.0, 28.0, 0.0),
        pocket_sigma_uvw: Tuple[float, float, float] = (36.0, 38.0, 38.0),
        center_zyx: Optional[np.ndarray] = None,
        half_in: Optional[int] = None,
        half_out: int = 96,
        lateral_half: int = 120,
        lateral_step: int = 6,
    ) -> None:
        assert 0.45 <= material_lo <= 1.0, f"material_lo out of range: {material_lo}"
        assert 0.02 <= void_lo <= 1.0, f"void_lo out of range: {void_lo}"
        assert 0.45 <= material_hi <= 1.0, f"material_hi out of range: {material_hi}"
        assert 0.02 <= void_hi <= 1.0, f"void_hi out of range: {void_hi}"

        self.src_shape = tuple(int(s) for s in ct_src.shape)
        self.center = (
            (np.asarray(self.src_shape, dtype=np.float32) - 1.0) * 0.5
            if center_zyx is None
            else np.asarray(center_zyx, dtype=np.float32)
        )
        self.frame = np.asarray(frame, dtype=np.float32)
        self.normal_zyx = self.frame[:, 0].copy()
        self.material_lo = float(material_lo)
        self.void_lo = float(void_lo)
        self.material_hi = float(material_hi)
        self.void_hi = float(void_hi)
        self.mode = str(mode)
        self.half_out = int(half_out)
        self.lateral_half = int(lateral_half)
        self.lateral_step = int(lateral_step)
        self.native = (
            self.material_lo == 1.0 and self.void_lo == 1.0
            and self.material_hi == 1.0 and self.void_hi == 1.0
        )

        if self.native:
            self.inverse = None
            self.mean_material_density = 0.0
            self.min_weight = 1.0
            self.max_weight = 1.0
            return

        h_in = int(min(self.src_shape) // 2) if half_in is None else int(half_in)
        u = np.arange(-h_in, h_in + 1, dtype=np.float32)
        v = np.arange(-self.lateral_half, self.lateral_half + 1, self.lateral_step, dtype=np.float32)
        uu, vv, ww = np.meshgrid(u, v, v, indexing="ij")
        q = np.stack((uu.ravel(), vv.ravel(), ww.ravel()), axis=0)
        zyx = (self.center[:, None] + self.frame @ q).reshape(3, len(u), len(v), len(v))
        raw = fast_trilinear(ct_src, zyx, mode="constant", cval=0.0)

        # Estimate papyrus support (void-first density in [0, 1])
        # Fast exact 1D grey_closing(size=(3,1,1)) along axis 0 (6x faster than scipy.ndimage.grey_closing)
        smooth = gaussian_filter(raw, sigma=(0.8, 0.6, 0.6))
        dil = smooth.copy()
        dil[1:] = np.maximum(dil[1:], smooth[:-1])
        dil[:-1] = np.maximum(dil[:-1], smooth[1:])
        support = dil.copy()
        support[1:] = np.minimum(support[1:], dil[:-1])
        support[:-1] = np.minimum(support[:-1], dil[1:])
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

        # Spatial crush-intensity field s(u, v, w) in [0, 1]
        if self.mode == "uniform":
            s_field = np.ones_like(density, dtype=np.float32)
        elif self.mode == "radial_gradient":
            d = np.asarray(grad_dir_uvw, dtype=np.float32)
            d_norm = float(np.linalg.norm(d))
            d = d / max(d_norm, 1e-6)
            proj = d[0] * uu + d[1] * vv + d[2] * ww - float(grad_offset)
            s_field = (1.0 / (1.0 + np.exp(-np.clip(proj / max(float(grad_width), 8.0), -12.0, 12.0)))).astype(np.float32)
        elif self.mode == "quadrant_pocket":
            cu, cv, cw = pocket_center_uvw
            su, sv, sw = (max(float(x), 12.0) for x in pocket_sigma_uvw)
            arg = (
                ((uu - float(cu)) / su) ** 2
                + ((vv - float(cv)) / sv) ** 2
                + ((ww - float(cw)) / sw) ** 2
            )
            s_field = np.exp(-0.5 * arg).astype(np.float32)
        else:
            raise ValueError(f"Unknown SheetCompactionV2 mode: {self.mode!r}")

        void_field = self.void_hi + (self.void_lo - self.void_hi) * s_field
        mat_field = self.material_hi + (self.material_lo - self.material_hi) * s_field
        weights = np.clip(void_field + (mat_field - void_field) * density, 0.02, 1.5).astype(np.float32)

        cumulative = np.cumsum(weights, axis=0, dtype=np.float64) - 0.5 * weights.astype(np.float64)
        cumulative -= cumulative[len(u) // 2][None]
        output_u = np.arange(-self.half_out, self.half_out + 1, dtype=np.float32)

        if _HAS_NUMBA:
            inverse = _invert_columns_numba(
                np.ascontiguousarray(cumulative, dtype=np.float64),
                np.ascontiguousarray(weights, dtype=np.float32),
                np.ascontiguousarray(u, dtype=np.float32),
                np.ascontiguousarray(output_u, dtype=np.float32),
            )
        else:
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

        assert np.all(np.diff(inverse, axis=0) > 0), "Non-invertible SheetCompactionV2 field!"
        self.inverse = np.ascontiguousarray(inverse, dtype=np.float32)
        self.mean_material_density = float(density.mean())
        self.min_weight = float(weights.min())
        self.max_weight = float(weights.max())

    def input_u(self, q: np.ndarray) -> np.ndarray:
        """Map local output/mid coordinates `q = (3, N)` in `(u_out, v, w)` to `u_in` (monotone everywhere)."""
        if self.native:
            return q[0].astype(np.float32, copy=False)
        fu = q[0].astype(np.float32, copy=False) + float(self.half_out)
        fv = (q[1].astype(np.float32, copy=False) + float(self.lateral_half)) / float(self.lateral_step)
        fw = (q[2].astype(np.float32, copy=False) + float(self.lateral_half)) / float(self.lateral_step)
        hi = float(self.inverse.shape[0] - 1)
        fu_clamped = np.clip(fu, 0.0, hi)
        val = fast_trilinear(self.inverse, np.stack((fu_clamped, fv, fw), axis=0), mode="nearest")

        # Strict monotone linear extrapolation beyond [-half_out, +half_out] (zero flat clamping!)
        below = fu < 0.0
        if np.any(below):
            z0 = np.zeros(int(below.sum()), dtype=np.float32)
            z1 = np.ones(int(below.sum()), dtype=np.float32)
            v0 = fast_trilinear(self.inverse, np.stack((z0, fv[below], fw[below]), axis=0), mode="nearest")
            v1 = fast_trilinear(self.inverse, np.stack((z1, fv[below], fw[below]), axis=0), mode="nearest")
            val[below] = v0 + fu[below] * (v1 - v0)
        above = fu > hi
        if np.any(above):
            nh = int(above.sum())
            zh = np.full(nh, hi, dtype=np.float32)
            zm = np.full(nh, hi - 1.0, dtype=np.float32)
            vh = fast_trilinear(self.inverse, np.stack((zh, fv[above], fw[above]), axis=0), mode="nearest")
            vm = fast_trilinear(self.inverse, np.stack((zm, fv[above], fw[above]), axis=0), mode="nearest")
            val[above] = vh + (fu[above] - hi) * (vh - vm)
        return val

    def forward_local_with_normals(
        self,
        q_src: np.ndarray,
        n_src_loc: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Invert `u_src = h(u_mid, v, w)` via 14-step bisection and transform normals covariantly.

        Returns `(q_mid, n_mid_loc, valid_mask)`.
        """
        n_pts = q_src.shape[1]
        if n_pts == 0:
            empty_q = np.empty((3, 0), dtype=np.float32)
            empty_n = np.empty((3, 0), dtype=np.float32) if n_src_loc is not None else None
            return empty_q, empty_n, np.empty((0,), dtype=bool)

        if self.native:
            valid = np.ones(n_pts, dtype=bool)
            return q_src.astype(np.float32, copy=True), (
                None if n_src_loc is None else n_src_loc.astype(np.float32, copy=True)
            ), valid

        lat_ok = (np.abs(q_src[1]) <= self.lateral_half) & (np.abs(q_src[2]) <= self.lateral_half)
        valid = lat_ok.copy()
        idx_ok = np.nonzero(lat_ok)[0]
        if idx_ok.size == 0:
            empty_q = np.empty((3, 0), dtype=np.float32)
            empty_n = np.empty((3, 0), dtype=np.float32) if n_src_loc is not None else None
            return empty_q, empty_n, valid

        q_sub = q_src[:, idx_ok].astype(np.float32, copy=True)
        low = np.full(q_sub.shape[1], -float(self.half_out), dtype=np.float32)
        high = np.full(q_sub.shape[1], float(self.half_out), dtype=np.float32)
        u_lo = self.input_u(np.stack((low, q_sub[1], q_sub[2])))
        u_hi = self.input_u(np.stack((high, q_sub[1], q_sub[2])))
        in_u = (q_sub[0] >= u_lo) & (q_sub[0] <= u_hi)

        valid[idx_ok[~in_u]] = False
        q_sub = q_sub[:, in_u]
        low = low[in_u]
        high = high[in_u]
        if q_sub.shape[1] == 0:
            empty_q = np.empty((3, 0), dtype=np.float32)
            empty_n = np.empty((3, 0), dtype=np.float32) if n_src_loc is not None else None
            return empty_q, empty_n, valid

        orig_u = q_sub[0].copy()
        for _ in range(14):
            mid = 0.5 * (low + high)
            val = self.input_u(np.stack((mid, q_sub[1], q_sub[2])))
            lower = val < orig_u
            low = np.where(lower, mid, low)
            high = np.where(lower, high, mid)
        # Final secant refinement inside [low, high] -> < 1e-4 vx exact piecewise-linear inversion!
        v_lo = self.input_u(np.stack((low, q_sub[1], q_sub[2])))
        v_hi = self.input_u(np.stack((high, q_sub[1], q_sub[2])))
        t = np.clip((orig_u - v_lo) / np.maximum(v_hi - v_lo, 1e-6), 0.0, 1.0)
        q_sub[0] = low + t * (high - low)

        n_mid_loc: Optional[np.ndarray] = None
        if n_src_loc is not None:
            eps_u = 0.5
            eps_vw = float(self.lateral_step) * 0.5
            u0, v0, w0 = q_sub[0], q_sub[1], q_sub[2]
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

            n_sub = n_src_loc[:, valid].astype(np.float32, copy=False)
            nu, nv, nw = n_sub[0], n_sub[1], n_sub[2]
            n_new = np.stack((dh_du * nu, dh_dv * nu + nv, dh_dw * nu + nw), axis=0)
            mag = np.linalg.norm(n_new, axis=0, keepdims=True)
            n_mid_loc = np.where(mag > 1e-6, n_new / np.maximum(mag, 1e-6), n_sub).astype(np.float32)

        return q_sub, n_mid_loc, valid

    def det_jacobian_grid(self) -> np.ndarray:
        """Evaluate `det(D Psi_1) = dh/du_out` everywhere on the inverse lookup grid."""
        if self.native or self.inverse is None:
            return np.ones((1, 1, 1), dtype=np.float32)
        return np.diff(self.inverse, axis=0).astype(np.float32)


# ==============================================================================
# Composed 3D Diffeomorphism (`SheetCompactionV2` o `GeometricWarp3D`)
# ==============================================================================


class ComposedDeformation3D:
    """Exact composition `Phi = Phi_geom o Phi_comp` (pull-back `Psi = Psi_comp o Psi_geom`).

    Single-pass register-fused Numba CT warper + exact covariant normal propagation +
    conservative `ignore_mask_src` warping + strict `det(D Psi) > 0` verification.
    """

    def __init__(
        self,
        src_shape: Tuple[int, int, int],
        frame: np.ndarray,
        *,
        compaction: Optional[SheetCompactionV2] = None,
        geom_warp: Optional[GeometricWarp3D] = None,
        center_zyx: Optional[np.ndarray] = None,
    ) -> None:
        self.src_shape = tuple(int(s) for s in src_shape)
        self.center = (
            (np.asarray(self.src_shape, dtype=np.float32) - 1.0) * 0.5
            if center_zyx is None
            else np.asarray(center_zyx, dtype=np.float32)
        )
        self.frame = np.asarray(frame, dtype=np.float32)
        self.normal_zyx = self.frame[:, 0].copy()
        self.compaction = None if (compaction is None or compaction.native) else compaction
        self.geom_warp = None if (geom_warp is None or geom_warp.native) else geom_warp
        self.native = (self.compaction is None) and (self.geom_warp is None)

    def check_diffeomorphism(self, out_side: int = 128, step: int = 8) -> Tuple[float, float, bool]:
        """Verify strictly positive Jacobian determinant `det(D Psi) > 0` across the output volume.

        Returns `(min_det, max_det, is_valid)`.
        """
        if self.native:
            return 1.0, 1.0, True

        half_c = 0.5 * (out_side - 1)
        lin = np.arange(-half_c, half_c + 1e-3, float(step), dtype=np.float32)
        zz, yy, xx = np.meshgrid(lin, lin, lin, indexing="ij")
        offsets = np.stack((zz.ravel(), yy.ravel(), xx.ravel()), axis=0)
        q_out = self.frame.T @ offsets

        if self.geom_warp is not None:
            _, det_g = self.geom_warp.pullback_jacobian_and_det_local(q_out)
            q_mid = self.geom_warp.pullback_local(q_out)
        else:
            det_g = np.ones(q_out.shape[1], dtype=np.float64)
            q_mid = q_out

        if self.compaction is not None:
            eps = 0.5
            u0, v0, w0 = q_mid[0], q_mid[1], q_mid[2]
            dh_du = (
                self.compaction.input_u(np.stack((u0 + eps, v0, w0)))
                - self.compaction.input_u(np.stack((u0 - eps, v0, w0)))
            ) / (2.0 * eps)
            det_total = det_g * dh_du.astype(np.float64)
        else:
            det_total = det_g

        min_det = float(np.min(det_total))
        max_det = float(np.max(det_total))
        return min_det, max_det, (min_det > 0.0 and np.isfinite(min_det) and np.isfinite(max_det))

    def source_coordinates(self, output_offsets_zyx: np.ndarray) -> np.ndarray:
        """Map centered output offsets `(3, N)` in ZYX to source CT coordinates `(3, N)` in ZYX."""
        q = self.frame.T @ np.asarray(output_offsets_zyx, dtype=np.float32)
        if self.geom_warp is not None:
            q = self.geom_warp.pullback_local(q)
        if self.compaction is not None:
            q = q.copy()
            q[0] = self.compaction.input_u(q)
        return self.center[:, None] + self.frame @ q

    def warp_ct(
        self,
        ct_src: np.ndarray,
        out_side: int = 128,
        *,
        antialias: Optional[bool] = None,
        ignore_mask_src: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Warp `ct_src` (and optional `ignore_mask_src`) into `(out_side, out_side, out_side)`.

        When `antialias=None` ("auto"), uses 3-tap AA along local sheet normal whenever compaction
        or positive pinch (`pinch_a > 0.35`) is active, and 1-tap for pure volume-preserving warps.
        """
        half_c = 0.5 * (out_side - 1)
        if self.native:
            c0 = np.rint(self.center - half_c).astype(int)
            z0, y0, x0 = int(c0[0]), int(c0[1]), int(c0[2])
            crop = np.ascontiguousarray(
                ct_src[z0 : z0 + out_side, y0 : y0 + out_side, x0 : x0 + out_side], dtype=np.uint8
            )
            inside = np.ones((out_side,) * 3, dtype=bool)
            ign_out = None
            if ignore_mask_src is not None:
                ign_out = np.ascontiguousarray(
                    (ignore_mask_src[z0 : z0 + out_side, y0 : y0 + out_side, x0 : x0 + out_side] > 0).astype(np.uint8)
                )
            return crop, inside, ign_out

        if antialias is None:
            use_aa = (self.compaction is not None) or (
                self.geom_warp is not None and self.geom_warp.params.pinch_a > 0.35
            )
        else:
            use_aa = bool(antialias)

        aa_offsets = np.asarray(OFFSETS_AA if use_aa else (0.0,), dtype=np.float64)

        if _HAS_NUMBA:
            ct_c = np.ascontiguousarray(ct_src)
            has_ign = ignore_mask_src is not None
            ign_c = (
                np.ascontiguousarray(ignore_mask_src, dtype=np.uint8)
                if has_ign
                else np.zeros((1, 1, 1), dtype=np.uint8)
            )
            has_comp = self.compaction is not None
            comp_inv = (
                self.compaction.inverse
                if has_comp
                else np.zeros((1, 1, 1), dtype=np.float32)
            )
            comp_ho = float(self.compaction.half_out) if has_comp else 0.0
            comp_lh = float(self.compaction.lateral_half) if has_comp else 0.0
            comp_ls = float(self.compaction.lateral_step) if has_comp else 1.0

            has_geom = self.geom_warp is not None
            gp = self.geom_warp._gp if has_geom else np.zeros(27, dtype=np.float64)

            ct_out, inside, ign_raw = _warp_ct_composed_numba(
                ct_c,
                ign_c,
                has_ign,
                int(out_side),
                np.ascontiguousarray(self.center, dtype=np.float64),
                np.ascontiguousarray(self.frame, dtype=np.float64),
                has_comp,
                comp_inv,
                comp_ho,
                comp_lh,
                comp_ls,
                has_geom,
                gp,
                aa_offsets,
            )
            return ct_out, inside, (ign_raw if has_ign else None)

        # Pure NumPy/SciPy fallback (exact parity with Numba kernel)
        grid = np.indices((out_side,) * 3, dtype=np.float32).reshape(3, -1) - half_c
        shape_lim = np.asarray(ct_src.shape, dtype=np.float32) - 1.0
        acc = np.zeros((out_side,) * 3, dtype=np.float32)
        inside = np.ones((out_side,) * 3, dtype=bool)
        ign_hit = np.zeros((out_side,) * 3, dtype=bool) if ignore_mask_src is not None else None

        for off in aa_offsets:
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
            acc += vals / float(len(aa_offsets))
            if ignore_mask_src is not None and ign_hit is not None:
                ign_vals = fast_trilinear(
                    (ignore_mask_src > 0).astype(np.float32), c, mode="constant", cval=1.0
                )
                ign_hit |= (ign_vals > 1e-4) | (~bounded)

        ct_out = np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)
        ct_out[~inside] = 0
        ign_out = None if ign_hit is None else ign_hit.astype(np.uint8)
        return ct_out, inside, ign_out

    def warp_points_and_normals(
        self,
        source_pts_zyx: np.ndarray,
        source_normals_xyz: Optional[np.ndarray] = None,
        *,
        out_side: int = 128,
        margin: int = 8,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Warp GT surface points `(N, 3)` ZYX and normals `(N, 3)` XYZ into output `[0, out_side)`.

        Returns `(out_pts_zyx, out_normals_xyz, kept_indices)`.
        """
        pts = np.asarray(source_pts_zyx, dtype=np.float32)
        half_c = 0.5 * (out_side - 1)
        if len(pts) == 0:
            empty_p = np.empty((0, 3), dtype=np.float32)
            empty_n = np.empty((0, 3), dtype=np.float32) if source_normals_xyz is not None else None
            return empty_p, empty_n, np.empty((0,), dtype=np.int64)

        q = self.frame.T @ (pts.T - self.center[:, None])  # (3, N)
        selected = np.arange(q.shape[1], dtype=np.int64)

        n_loc: Optional[np.ndarray] = None
        if source_normals_xyz is not None:
            n_src_zyx = np.asarray(source_normals_xyz, dtype=np.float32)[:, ::-1]  # XYZ -> ZYX
            n_loc = (self.frame.T @ n_src_zyx.T).astype(np.float32)  # (3, N)

        if self.native:
            out_pts = (self.frame @ q).T + half_c
            keep = ((out_pts >= -margin) & (out_pts < out_side + margin)).all(axis=1)
            out_n = None
            if source_normals_xyz is not None:
                out_n = np.asarray(source_normals_xyz, dtype=np.float32)[keep]
            return out_pts[keep].astype(np.float32), out_n, selected[keep]

        # Stage 1: SheetCompactionV2 forward + covariant normal transform
        if self.compaction is not None:
            q, n_loc, valid = self.compaction.forward_local_with_normals(q, n_loc)
            selected = selected[valid]
            if q.shape[1] == 0:
                empty_p = np.empty((0, 3), dtype=np.float32)
                empty_n = np.empty((0, 3), dtype=np.float32) if source_normals_xyz is not None else None
                return empty_p, empty_n, np.empty((0,), dtype=np.int64)

        # Stage 2: GeometricWarp3D forward + exact analytic covariant normal transform
        if self.geom_warp is not None:
            q = self.geom_warp.forward_local(q)
            if n_loc is not None:
                n_loc = self.geom_warp.transform_normals_local(q, n_loc)

        out_pts = (self.frame @ q).T + half_c
        keep = ((out_pts >= -margin) & (out_pts < out_side + margin)).all(axis=1)
        out_pts = out_pts[keep]
        selected = selected[keep]

        out_normals_xyz: Optional[np.ndarray] = None
        if source_normals_xyz is not None:
            if len(selected) == 0:
                out_normals_xyz = np.empty((0, 3), dtype=np.float32)
            else:
                assert n_loc is not None
                n_zyx = (self.frame @ n_loc[:, keep]).T
                mag = np.linalg.norm(n_zyx, axis=1, keepdims=True)
                n_zyx = np.where(mag > 1e-6, n_zyx / np.maximum(mag, 1e-6), 0.0)
                out_normals_xyz = n_zyx[:, ::-1].astype(np.float32, copy=False)  # ZYX -> XYZ

        return out_pts.astype(np.float32, copy=False), out_normals_xyz, selected


# ==============================================================================
# (C) Physical CT Appearance & Degradation Synthesis
# ==============================================================================


class CTAppearanceDegrader:
    """Synthesizes realistic PHerc0211 micro-CT degradations without altering GT geometry.

    Modes (composable, independently gated by probabilities):
    1. `faint_pocket`: localized or global low-contrast / faint-papyrus contrast attenuation
       (pulls CT toward local mean so papyrus stays faint-but-traceable rather than erased).
    2. `ct_noise`: combined photon shot (multiplicative) + detector readout (additive) noise.
    3. `directional_blur`: isotropic or anisotropic 3D Gaussian blur (optionally pocket-localized).
    4. `ring_artifact`: concentric synchrotron Z-column ring-artifact streaks.
    5. `brightness_drift`: low-frequency 3D cupping/beam-hardening drift + global gamma.
    """

    def __init__(
        self,
        *,
        p_faint_pocket: float = 0.45,
        faint_atten_range: Tuple[float, float] = (0.35, 0.72),
        p_noise: float = 0.60,
        mul_noise_range: Tuple[float, float] = (0.03, 0.13),
        add_noise_range: Tuple[float, float] = (3.0, 15.0),
        p_blur: float = 0.30,
        blur_sigma_range: Tuple[float, float] = (0.55, 1.55),
        p_ring: float = 0.30,
        ring_amp_range: Tuple[float, float] = (6.0, 20.0),
        p_drift: float = 0.55,
        gamma_range: Tuple[float, float] = (0.78, 1.28),
    ) -> None:
        self.p_faint_pocket = float(p_faint_pocket)
        self.faint_atten_range = faint_atten_range
        self.p_noise = float(p_noise)
        self.mul_noise_range = mul_noise_range
        self.add_noise_range = add_noise_range
        self.p_blur = float(p_blur)
        self.blur_sigma_range = blur_sigma_range
        self.p_ring = float(p_ring)
        self.ring_amp_range = ring_amp_range
        self.p_drift = float(p_drift)
        self.gamma_range = gamma_range

    @staticmethod
    def _smooth_pocket_mask(
        shape: Tuple[int, int, int],
        rng: np.random.Generator,
        *,
        n_pockets: int = 1,
        sigma_range: Tuple[float, float] = (20.0, 44.0),
    ) -> np.ndarray:
        """Fast separable 3D Gaussian pocket mask in `[0, 1]` (~0.5 ms on 128^3)."""
        nz, ny, nx = shape
        zz = np.arange(nz, dtype=np.float32)
        yy = np.arange(ny, dtype=np.float32)
        xx = np.arange(nx, dtype=np.float32)
        mask = np.zeros(shape, dtype=np.float32)
        for _ in range(n_pockets):
            cz = float(rng.uniform(0.15 * nz, 0.85 * nz))
            cy = float(rng.uniform(0.15 * ny, 0.85 * ny))
            cx = float(rng.uniform(0.15 * nx, 0.85 * nx))
            sz = float(rng.uniform(*sigma_range))
            sy = float(rng.uniform(*sigma_range))
            sx = float(rng.uniform(*sigma_range))
            ez = np.exp(-0.5 * ((zz - cz) / sz) ** 2)
            ey = np.exp(-0.5 * ((yy - cy) / sy) ** 2)
            ex = np.exp(-0.5 * ((xx - cx) / sx) ** 2)
            m = ez[:, None, None] * ey[None, :, None] * ex[None, None, :]
            mask = np.maximum(mask, m)
        return mask

    def apply(
        self,
        ct_u8: np.ndarray,
        rng: np.random.Generator,
        *,
        force_modes: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Apply sampled physical CT degradations to a `(Z, Y, X)` uint8 volume."""
        ctf = ct_u8.astype(np.float32, copy=True)
        shape = ctf.shape
        applied: Dict[str, object] = {}

        def _want(name: str, prob: float) -> bool:
            if force_modes is not None:
                return name in force_modes
            return float(rng.random()) < prob

        # 1. Directional / anisotropic blur (before noise so noise stays sharp like real detector!)
        if _want("directional_blur", self.p_blur):
            aniso = float(rng.random()) < 0.7
            if aniso:
                major = float(rng.uniform(*self.blur_sigma_range))
                minor = float(rng.uniform(0.25, 0.65))
                ax_major = int(rng.integers(0, 3))
                sigmas = [minor, minor, minor]
                sigmas[ax_major] = major
            else:
                s_iso = float(rng.uniform(0.50, 1.15))
                sigmas = [s_iso, s_iso, s_iso]
            blurred = ctf
            for ax, s in enumerate(sigmas):
                if s >= 0.35:
                    blurred = gaussian_filter1d(blurred, sigma=s, axis=ax, mode="nearest")
            if float(rng.random()) < 0.55 and force_modes is None:
                pm = self._smooth_pocket_mask(shape, rng, n_pockets=1, sigma_range=(24.0, 48.0))
                ctf = (1.0 - pm) * ctf + pm * blurred
            else:
                ctf = blurred
            applied["blur_sigmas"] = [round(s, 3) for s in sigmas]

        # 2. Localized or global faint-papyrus contrast attenuation pocket
        if _want("faint_pocket", self.p_faint_pocket):
            atten = float(rng.uniform(*self.faint_atten_range))
            global_faint = (float(rng.random()) < 0.25) and (force_modes is None)
            if global_faint:
                m = np.full(shape, atten, dtype=np.float32)
            else:
                n_p = int(rng.integers(1, 3))
                m = atten * self._smooth_pocket_mask(shape, rng, n_pockets=n_p, sigma_range=(20.0, 46.0))
            local_mean = float(np.mean(ctf))
            shift = float(rng.uniform(-14.0, 14.0))
            ctf = (1.0 - m) * ctf + m * (local_mean + shift)
            applied["faint_atten"] = round(atten, 3)

        # 3. Local 3D brightness / beam-hardening drift + global gamma
        if _want("brightness_drift", self.p_drift):
            gamma = float(rng.uniform(*self.gamma_range))
            ctf = 255.0 * np.power(np.clip(ctf / 255.0, 0.0, 1.0), gamma)
            # Separable low-frequency 3D cosine field (< 1 ms)
            nz, ny, nx = shape
            kz = float(rng.uniform(-0.8, 0.8)) * math.pi / float(nz)
            ky = float(rng.uniform(-0.8, 0.8)) * math.pi / float(ny)
            kx = float(rng.uniform(-0.8, 0.8)) * math.pi / float(nx)
            pz = np.cos(kz * np.arange(nz, dtype=np.float32) + float(rng.uniform(0, 2 * math.pi)))
            py = np.cos(ky * np.arange(ny, dtype=np.float32) + float(rng.uniform(0, 2 * math.pi)))
            px = np.cos(kx * np.arange(nx, dtype=np.float32) + float(rng.uniform(0, 2 * math.pi)))
            drift_field = pz[:, None, None] * py[None, :, None] * px[None, None, :]
            gain = float(rng.uniform(0.90, 1.12))
            beta_mul = float(rng.uniform(0.05, 0.18))
            beta_add = float(rng.uniform(-14.0, 14.0))
            ctf = ctf * (gain + beta_mul * drift_field) + beta_add * drift_field
            applied["gamma"] = round(gamma, 3)

        # 4. Synchrotron concentric Z-column ring-artifact streaks
        if _want("ring_artifact", self.p_ring):
            nz, ny, nx = shape
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(140.0, 750.0))
            cy0 = 0.5 * ny + dist * math.sin(ang)
            cx0 = 0.5 * nx + dist * math.cos(ang)
            yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
            rr = np.sqrt((yy - cy0) ** 2 + (xx - cx0) ** 2)
            r_min, r_max = float(rr.min()), float(rr.max())
            n_rings = int(rng.integers(2, 6))
            ring_2d = np.zeros((ny, nx), dtype=np.float32)
            for _ in range(n_rings):
                r_c = float(rng.uniform(r_min + 6.0, max(r_min + 7.0, r_max - 6.0)))
                w_r = float(rng.uniform(0.9, 2.6))
                amp = float(rng.uniform(*self.ring_amp_range)) * (1.0 if rng.random() < 0.5 else -1.0)
                ring_2d += amp * np.exp(-0.5 * ((rr - r_c) / w_r) ** 2)
            # Slow modulation along Z (detector drift)
            z_mod = (1.0 + 0.15 * np.sin(np.linspace(0.0, float(rng.uniform(1.0, 3.0)), nz, dtype=np.float32))).astype(
                np.float32
            )
            ctf += z_mod[:, None, None] * ring_2d[None, :, :]
            applied["n_rings"] = n_rings

        # 5. Additive + multiplicative CT photon/readout noise
        if _want("ct_noise", self.p_noise):
            s_mul = float(rng.uniform(*self.mul_noise_range))
            s_add = float(rng.uniform(*self.add_noise_range))
            # Use float32 normal noise (2x faster & half RAM vs float64)
            n_add = rng.standard_normal(shape, dtype=np.float32)
            n_mul = rng.standard_normal(shape, dtype=np.float32)
            ctf = ctf * (1.0 + s_mul * n_mul) + s_add * n_add
            applied["noise"] = (round(s_mul, 3), round(s_add, 2))

        ct_out = np.clip(np.rint(ctf), 0.0, 255.0).astype(np.uint8)
        return ct_out, applied


# ==============================================================================
# (D) Synthetic Transverse Micro-Crack & Local Fracture Injection (Optional)
# ==============================================================================


class MicroCrackInjector:
    """Injects 1-3 vx narrow wavy, spatially-finite transverse dark cracks into CT while keeping
    GT sheet identity 100% continuous.

    Physical constraint:
    - Each crack plane normal `n_crack` is sampled at >= 50 deg from the local papyrus sheet
      normal `e_n`, guaranteeing cracks cut *across* sheets rather than mimicking inter-wrap air!
    """

    def __init__(
        self,
        *,
        p_crack: float = 0.35,
        n_cracks_range: Tuple[int, int] = (1, 3),
        width_vx_range: Tuple[float, float] = (1.0, 3.0),
        atten_range: Tuple[float, float] = (0.65, 0.92),
        extent_vx_range: Tuple[float, float] = (24.0, 68.0),
        wave_amp_range: Tuple[float, float] = (1.0, 4.5),
    ) -> None:
        self.p_crack = float(p_crack)
        self.n_cracks_range = n_cracks_range
        self.width_vx_range = width_vx_range
        self.atten_range = atten_range
        self.extent_vx_range = extent_vx_range
        self.wave_amp_range = wave_amp_range

    @staticmethod
    def _sample_transverse_normal(
        rng: np.random.Generator, sheet_normal_zyx: Optional[np.ndarray]
    ) -> np.ndarray:
        """Sample a unit crack normal at >= 50 deg (|dot| <= 0.64) from `sheet_normal_zyx`."""
        if sheet_normal_zyx is None:
            v = rng.normal(0.0, 1.0, size=3)
            return (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)

        en = np.asarray(sheet_normal_zyx, dtype=np.float64)
        en = en / max(float(np.linalg.norm(en)), 1e-6)
        fr = frame_for(en, tangent_angle=float(rng.uniform(0.0, 2.0 * math.pi)))
        # Mix mostly in tangent plane (e_t1, e_t2) with small tilt along e_n (cos(50..90 deg) in [-0.55, 0.55])
        tilt = float(rng.uniform(-0.50, 0.50))
        in_plane = math.sqrt(max(1.0 - tilt * tilt, 0.0))
        v = tilt * fr[:, 0] + in_plane * fr[:, 1]
        return (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)

    def apply(
        self,
        ct_u8: np.ndarray,
        rng: np.random.Generator,
        *,
        sheet_normal_zyx: Optional[np.ndarray] = None,
        force: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        if (not force) and (float(rng.random()) >= self.p_crack):
            return ct_u8, {}

        ctf = ct_u8.astype(np.float32, copy=True)
        nz, ny, nx = ctf.shape
        # Estimate realistic local void / dark intensity from 10th percentile
        bg_val = float(np.percentile(ctf[::2, ::2, ::2], 10))
        bg_val = float(np.clip(bg_val, 2.0, 35.0))

        n_cracks = int(rng.integers(self.n_cracks_range[0], self.n_cracks_range[1] + 1))
        widths = []

        if _HAS_NUMBA:
            crack_params = np.empty((n_cracks, 21), dtype=np.float64)
            for idx in range(n_cracks):
                nc = self._sample_transverse_normal(rng, sheet_normal_zyx)
                fr_c = frame_for(nc, tangent_angle=float(rng.uniform(0.0, 2.0 * math.pi)))
                t1 = fr_c[:, 1]
                t2 = fr_c[:, 2]
                cz = float(rng.uniform(-0.32 * nz, 0.32 * nz))
                cy = float(rng.uniform(-0.32 * ny, 0.32 * ny))
                cx = float(rng.uniform(-0.32 * nx, 0.32 * nx))
                w_amp = float(rng.uniform(*self.wave_amp_range))
                k1 = 2.0 * math.pi / float(rng.uniform(28.0, 64.0))
                k2 = 2.0 * math.pi / float(rng.uniform(32.0, 72.0))
                ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
                ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
                width = float(rng.uniform(*self.width_vx_range))
                sigma_w = max(0.35, 0.45 * width)
                ext1 = float(rng.uniform(*self.extent_vx_range))
                ext2 = float(rng.uniform(*self.extent_vx_range))
                atten = float(rng.uniform(*self.atten_range))
                crack_params[idx] = [
                    nc[0], nc[1], nc[2],
                    t1[0], t1[1], t1[2],
                    t2[0], t2[1], t2[2],
                    cz, cy, cx,
                    w_amp, k1, k2, ph1, ph2,
                    0.5 / (sigma_w * sigma_w),
                    0.5 / (ext1 * ext1),
                    0.5 / (ext2 * ext2),
                    atten,
                ]
                widths.append(round(width, 2))
            ct_out, hit_cnt = _inject_cracks_numba(np.ascontiguousarray(ct_u8), bg_val, crack_params)
            return ct_out, {
                "n_cracks": n_cracks,
                "crack_widths_vx": widths,
                "crack_voxel_frac": round(float(hit_cnt) / float(nz * ny * nx), 5),
            }

        zz = np.arange(nz, dtype=np.float32) - 0.5 * (nz - 1)
        yy = np.arange(ny, dtype=np.float32) - 0.5 * (ny - 1)
        xx = np.arange(nx, dtype=np.float32) - 0.5 * (nx - 1)
        total_crack_mask = np.zeros((nz, ny, nx), dtype=np.float32)

        for _ in range(n_cracks):
            nc = self._sample_transverse_normal(rng, sheet_normal_zyx)
            fr_c = frame_for(nc, tangent_angle=float(rng.uniform(0.0, 2.0 * math.pi)))
            t1 = fr_c[:, 1]
            t2 = fr_c[:, 2]

            # Crack center inside core
            cz = float(rng.uniform(-0.32 * nz, 0.32 * nz))
            cy = float(rng.uniform(-0.32 * ny, 0.32 * ny))
            cx = float(rng.uniform(-0.32 * nx, 0.32 * nx))

            # Signed distance to crack plane (computed via broadcast sums -> super fast!)
            dz = zz - cz
            dy = yy - cy
            dx = xx - cx
            dist_n = (
                (nc[0] * dz)[:, None, None]
                + (nc[1] * dy)[None, :, None]
                + (nc[2] * dx)[None, None, :]
            )
            # In-plane coordinates for waviness & finite crack extent
            coord_t1 = (
                (t1[0] * dz)[:, None, None]
                + (t1[1] * dy)[None, :, None]
                + (t1[2] * dx)[None, None, :]
            )
            coord_t2 = (
                (t2[0] * dz)[:, None, None]
                + (t2[1] * dy)[None, :, None]
                + (t2[2] * dx)[None, None, :]
            )

            # Slight organic waviness so crack isn't a synthetic ruler-straight plane
            w_amp = float(rng.uniform(*self.wave_amp_range))
            k1 = 2.0 * math.pi / float(rng.uniform(28.0, 64.0))
            k2 = 2.0 * math.pi / float(rng.uniform(32.0, 72.0))
            ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
            ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
            wavy_dist = dist_n + w_amp * np.sin(k1 * coord_t1 + ph1) * np.cos(k2 * coord_t2 + ph2)

            width = float(rng.uniform(*self.width_vx_range))
            sigma_w = max(0.35, 0.45 * width)
            profile = np.exp(-0.5 * (wavy_dist / sigma_w) ** 2)

            # Finite ellipsoidal crack extent (smooth taper at tips!)
            ext1 = float(rng.uniform(*self.extent_vx_range))
            ext2 = float(rng.uniform(*self.extent_vx_range))
            env = np.exp(-0.5 * ((coord_t1 / ext1) ** 2 + (coord_t2 / ext2) ** 2))
            # Sharpen envelope interior while keeping smooth tip fade
            env = np.clip(env * 1.45, 0.0, 1.0)

            atten = float(rng.uniform(*self.atten_range))
            total_crack_mask = np.maximum(total_crack_mask, atten * profile * env)
            widths.append(round(width, 2))

        # Darken CT inside crack bands toward local void intensity
        ctf = (1.0 - total_crack_mask) * ctf + total_crack_mask * bg_val
        ct_out = np.clip(np.rint(ctf), 0.0, 255.0).astype(np.uint8)
        return ct_out, {
            "n_cracks": n_cracks,
            "crack_widths_vx": widths,
            "crack_voxel_frac": round(float((total_crack_mask > 0.25).mean()), 5),
        }


# ==============================================================================
# Unified Sampling & Plug-In Hook API (`@surface-trainer` #89 + `@fast-refit-eng`)
# ==============================================================================


@dataclass
class SynthDeformConfig:
    """Master configuration for PHerc0211 Baseline v2 synthetic deformation & CT degradation suite.

    Calibrated directly to `@coverage-analyst` #102 & `@data-scout` #97 forensic diagnostics:
    - Upper-Z (`Z >= 11520`, 53.4% of PHerc0211) suffers 4.9x fragmentation due to tighter wrap
      spacing (`gap_p50=4.0 vx`) -> `SheetCompactionV2` + composed warps crush gentle wraps down
      to 4-6 vx with smooth radial/quadrant gradients.
    - Outer-R (`80-100% R`) has 34.5% weak band (`0.15..0.35`) & PHerc0211 has +30% CT noise ->
      `CTAppearanceDegrader` + `MicroCrackInjector` teach unbroken tracing across faint/noisy
      pockets and 1-3 vx transverse micro-cracks.
    """
    # Master probability inside `apply_v2_synth_deform` (1.0 by default since `SurfaceModelDataset`
    # already gates externally via `--p-synth` — avoids accidental double-gating!)
    p_geom_or_compact: float = 1.0
    # Conditional recipe mixture weights:
    #   - compaction_only: anisotropic variable-pitch crushing (radial gradient / quadrant / uniform)
    #   - geom_only: smooth 3D bend / sharp triangular corner / wave / pinch / twist
    #   - composed: SheetCompactionV2 + GeometricWarp3D (hardest crushed-corner / pinched-bend!)
    w_compaction_only: float = 0.35
    w_geom_only: float = 0.30
    w_composed: float = 0.35

    # Relative weights of GeometricWarp3D archetypes:
    # (targets PHerc0211's exact observed weaknesses: triangular corners, tight bends, wavy delam, pinches)
    geom_archetype_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "corner": 0.30,        # Sharp triangular inner-scroll corner (Z=4480..9600!)
            "bend": 0.22,          # Tight cylindrical/saddle inner-scroll bend
            "wave": 0.20,          # Wavy / buckled delamination
            "pinch": 0.16,         # Local 3D wrap pinch or delamination pocket
            "corner_pinch": 0.12,  # Combined sharp corner + local crush pinch + mild twist
        }
    )

    # SheetCompactionV2 mode weights
    compact_mode_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "radial_gradient": 0.45,
            "quadrant_pocket": 0.30,
            "uniform": 0.25,
        }
    )

    # Quality & validity gates
    min_inside_frac: float = 0.78
    min_pts_kept: int = 64
    verify_det_j: bool = True

    # (C) Physical CT appearance degradation
    enable_ct_appearance: bool = True
    p_faint_pocket: float = 0.42
    p_noise: float = 0.58
    p_blur: float = 0.28
    p_ring: float = 0.25
    p_drift: float = 0.50

    # (D) Optional synthetic micro-crack / fracture injection
    enable_cracks: bool = True
    p_crack: float = 0.32

    @classmethod
    def default(cls) -> "SynthDeformConfig":
        return cls()

    @classmethod
    def pherc0211_hard(cls) -> "SynthDeformConfig":
        """Upper-Z & outer-R PHerc0211 profile: 75% tight-wrap compaction + sharp corners + faint/cracked CT."""
        return cls(
            p_geom_or_compact=1.0,
            w_compaction_only=0.35,
            w_geom_only=0.25,
            w_composed=0.40,
            p_faint_pocket=0.50,
            p_noise=0.65,
            p_blur=0.35,
            p_ring=0.30,
            p_drift=0.55,
            enable_cracks=True,
            p_crack=0.38,
        )

    @classmethod
    def mild_refit(cls) -> "SynthDeformConfig":
        """Lighter profile suited for sub-90s Z-band micro-finetuning (`@fast-refit-eng`)."""
        return cls(
            p_geom_or_compact=1.0,
            w_compaction_only=0.35,
            w_geom_only=0.45,
            w_composed=0.20,
            p_faint_pocket=0.30,
            p_noise=0.45,
            p_blur=0.20,
            p_ring=0.20,
            p_drift=0.40,
            enable_cracks=True,
            p_crack=0.20,
        )


def _weighted_choice(rng: np.random.Generator, weights: Dict[str, float]) -> str:
    keys = list(weights.keys())
    vals = np.asarray([max(0.0, float(weights[k])) for k in keys], dtype=np.float64)
    vals /= max(float(vals.sum()), 1e-12)
    return str(keys[int(rng.choice(len(keys), p=vals))])


def sample_geometric_warp_params(
    rng: np.random.Generator,
    archetype: str,
    *,
    gentle: bool = False,
) -> GeometricWarp3DParams:
    """Sample physically realistic `GeometricWarp3DParams` for a chosen PHerc0211 archetype."""
    scale = 0.72 if gentle else 1.0
    sign = 1.0 if rng.random() < 0.5 else -1.0

    if archetype == "corner":
        # Sharp triangular corner/crease (e.g. PHerc0211 Z=4480..9600 inner folds!)
        return GeometricWarp3DParams(
            bend_a=sign * float(rng.uniform(0.48, 1.15)) * scale,
            bend_v0=float(rng.uniform(-22.0, 22.0)),
            bend_r=float(rng.uniform(4.5, 13.0)),
            bend_taper_w=float(rng.uniform(-0.22, 0.22)),
            twist_max=float(rng.uniform(-0.18, 0.18)) * scale if rng.random() < 0.35 else 0.0,
            kind="corner",
        )

    if archetype == "bend":
        # Smooth tight cylindrical/saddle inner-scroll bend
        return GeometricWarp3DParams(
            bend_a=sign * float(rng.uniform(0.45, 1.05)) * scale,
            bend_v0=float(rng.uniform(-26.0, 26.0)),
            bend_r=float(rng.uniform(16.0, 38.0)),
            bend_taper_w=float(rng.uniform(-0.25, 0.25)),
            bend2_a=(1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.10, 0.32)) * scale
            if rng.random() < 0.45
            else 0.0,
            bend2_w0=float(rng.uniform(-20.0, 20.0)),
            bend2_r=float(rng.uniform(22.0, 44.0)),
            twist_max=float(rng.uniform(-0.26, 0.26)) * scale if rng.random() < 0.45 else 0.0,
            kind="bend",
        )

    if archetype == "wave":
        # Wavy / buckled wraps & delaminations
        lam1 = float(rng.uniform(34.0, 88.0))
        ang1 = float(rng.uniform(-0.45, 0.45))
        k1 = 2.0 * math.pi / lam1
        use_h2 = rng.random() < 0.65
        lam2 = float(rng.uniform(22.0, 56.0))
        ang2 = float(rng.uniform(0.0, 2.0 * math.pi))
        k2 = 2.0 * math.pi / lam2
        return GeometricWarp3DParams(
            w1_a=float(rng.uniform(4.0, 12.5)) * scale,
            w1_kv=k1 * math.cos(ang1),
            w1_kw=k1 * math.sin(ang1),
            w1_ph=float(rng.uniform(0.0, 2.0 * math.pi)),
            w2_a=float(rng.uniform(1.8, 5.0)) * scale if use_h2 else 0.0,
            w2_kv=k2 * math.cos(ang2),
            w2_kw=k2 * math.sin(ang2),
            w2_ph=float(rng.uniform(0.0, 2.0 * math.pi)),
            pinch_a=float(rng.uniform(-0.35, 0.45)) * scale if rng.random() < 0.40 else 0.0,
            pinch_u0=float(rng.uniform(-18.0, 18.0)),
            pinch_v0=float(rng.uniform(-24.0, 24.0)),
            pinch_w0=float(rng.uniform(-24.0, 24.0)),
            pinch_su=float(rng.uniform(14.0, 26.0)),
            pinch_slat=float(rng.uniform(22.0, 38.0)),
            kind="wave",
        )

    if archetype == "pinch":
        # Local 3D wrap crush pinch (70%) OR delamination pillow pocket (30%)
        is_crush = rng.random() < 0.72
        pinch_a = (
            float(rng.uniform(0.55, 1.85)) * scale
            if is_crush
            else -float(rng.uniform(0.25, 0.48)) * scale
        )
        return GeometricWarp3DParams(
            pinch_a=pinch_a,
            pinch_u0=float(rng.uniform(-18.0, 18.0)),
            pinch_v0=float(rng.uniform(-26.0, 26.0)),
            pinch_w0=float(rng.uniform(-26.0, 26.0)),
            pinch_su=float(rng.uniform(12.0, 26.0)),
            pinch_slat=float(rng.uniform(20.0, 38.0)),
            lat_a=float(rng.uniform(-0.28, 0.35)) * scale if rng.random() < 0.6 else 0.0,
            lat_v0=float(rng.uniform(-20.0, 20.0)),
            lat_w0=float(rng.uniform(-20.0, 20.0)),
            lat_s=float(rng.uniform(24.0, 42.0)),
            kind="pinch_crush" if is_crush else "pinch_delam",
        )

    # Combined sharp corner + local crush pinch + mild twist
    return GeometricWarp3DParams(
        bend_a=sign * float(rng.uniform(0.45, 0.92)) * scale,
        bend_v0=float(rng.uniform(-18.0, 18.0)),
        bend_r=float(rng.uniform(5.5, 15.0)),
        bend_taper_w=float(rng.uniform(-0.20, 0.20)),
        pinch_a=float(rng.uniform(0.45, 1.35)) * scale,
        pinch_u0=float(rng.uniform(-14.0, 14.0)),
        pinch_v0=float(rng.uniform(-18.0, 18.0)),
        pinch_w0=float(rng.uniform(-18.0, 18.0)),
        pinch_su=float(rng.uniform(14.0, 24.0)),
        pinch_slat=float(rng.uniform(22.0, 36.0)),
        twist_max=float(rng.uniform(-0.22, 0.22)) * scale if rng.random() < 0.5 else 0.0,
        kind="corner_pinch",
    )


def sample_compaction_v2_kwargs(
    rng: np.random.Generator,
    mode: str,
    *,
    gentle: bool = False,
) -> dict:
    """Sample physically realistic `SheetCompactionV2` parameters."""
    r = float(rng.random())
    if gentle or r < 0.25:
        mat_lo = float(rng.uniform(0.88, 1.00))
        void_lo = float(rng.uniform(0.18, 0.45))
    elif r < 0.65:
        mat_lo = float(rng.uniform(0.75, 0.96))
        void_lo = float(rng.uniform(0.08, 0.22))
    else:
        # Extreme radial crush -> drives wrap spacing down to ~4-6 vx!
        mat_lo = float(rng.uniform(0.55, 0.82))
        void_lo = float(rng.uniform(0.03, 0.11))

    if mode == "uniform":
        return {
            "mode": "uniform",
            "material_lo": mat_lo,
            "void_lo": void_lo,
            "material_hi": mat_lo,
            "void_hi": void_lo,
        }

    mat_hi = float(rng.uniform(max(mat_lo, 0.92), 1.00))
    void_hi = float(rng.uniform(max(void_lo + 0.25, 0.62), 1.00))

    if mode == "radial_gradient":
        # Direction in (u, v, w): either wrap-to-wrap radial crush (u), lateral quadrant (v/w), or diagonal
        ang_g = float(rng.uniform(0.0, 2.0 * math.pi))
        du = float(rng.uniform(-0.7, 0.7)) if rng.random() < 0.5 else (1.0 if rng.random() < 0.5 else -1.0)
        rem = math.sqrt(max(1.0 - min(du * du, 0.95), 0.05))
        grad_dir = (du, rem * math.cos(ang_g), rem * math.sin(ang_g))
        return {
            "mode": "radial_gradient",
            "material_lo": mat_lo,
            "void_lo": void_lo,
            "material_hi": mat_hi,
            "void_hi": void_hi,
            "grad_dir_uvw": grad_dir,
            "grad_offset": float(rng.uniform(-16.0, 16.0)),
            "grad_width": float(rng.uniform(20.0, 42.0)),
        }

    # quadrant_pocket
    quad_u = float(rng.uniform(-22.0, 22.0))
    quad_v = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(14.0, 36.0))
    quad_w = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(10.0, 34.0))
    return {
        "mode": "quadrant_pocket",
        "material_lo": mat_lo,
        "void_lo": void_lo,
        "material_hi": mat_hi,
        "void_hi": void_hi,
        "pocket_center_uvw": (quad_u, quad_v, quad_w),
        "pocket_sigma_uvw": (
            float(rng.uniform(28.0, 46.0)),
            float(rng.uniform(28.0, 46.0)),
            float(rng.uniform(28.0, 46.0)),
        ),
    }


def sample_v2_deform_recipe(
    ct_src: np.ndarray,
    nrm_src_xyz: Optional[np.ndarray],
    pts_src_zyx: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    config: Optional[SynthDeformConfig] = None,
) -> Tuple[Optional[ComposedDeformation3D], np.ndarray, str]:
    """Sample a `ComposedDeformation3D` (or `None` for native), plus `(sheet_normal_zyx, kind)`."""
    cfg = SynthDeformConfig.default() if config is None else config
    n_est, _ = estimate_sheet_normal_zyx(
        ct_src, gt_normals_xyz=nrm_src_xyz, gt_pts_zyx=pts_src_zyx
    )
    if float(rng.random()) >= cfg.p_geom_or_compact:
        return None, n_est, "native"

    # Prefer tangent_angle near 0/pi (aligning corners/bends with scroll Z axis) 50% of time, arbitrary 50%
    if float(rng.random()) < 0.50:
        tang_ang = float(rng.uniform(-0.35, 0.35)) + (math.pi if rng.random() < 0.5 else 0.0)
    else:
        tang_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    frame = frame_for(n_est, tangent_angle=tang_ang)

    branch = _weighted_choice(
        rng,
        {
            "compaction_only": cfg.w_compaction_only,
            "geom_only": cfg.w_geom_only,
            "composed": cfg.w_composed,
        },
    )

    comp: Optional[SheetCompactionV2] = None
    geom: Optional[GeometricWarp3D] = None
    tags = []

    if branch in ("compaction_only", "composed"):
        c_mode = _weighted_choice(rng, cfg.compact_mode_weights)
        c_kwargs = sample_compaction_v2_kwargs(rng, c_mode, gentle=(branch == "composed"))
        comp = SheetCompactionV2(ct_src, frame, **c_kwargs)
        tags.append(f"cmp:{c_mode}")

    if branch in ("geom_only", "composed"):
        arch = _weighted_choice(rng, cfg.geom_archetype_weights)
        g_params = sample_geometric_warp_params(rng, arch, gentle=(branch == "composed"))
        geom = GeometricWarp3D(ct_src.shape, frame, g_params)
        tags.append(f"geo:{g_params.kind}")

    deform = ComposedDeformation3D(ct_src.shape, frame, compaction=comp, geom_warp=geom)
    return deform, n_est, "+".join(tags)


def apply_v2_ct_appearance(
    ct_128: np.ndarray,
    rng: np.random.Generator,
    *,
    sheet_normal_zyx: Optional[np.ndarray] = None,
    config: Optional[SynthDeformConfig] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Apply (C) Physical CT Appearance Degradation + (D) Optional Transverse Micro-Cracks.

    Intended to run AFTER `rasterize_all_targets` (and on BOTH native and geometrically deformed
    windows!) so GT `code==3` dark background and continuous GT sheet identity are never corrupted.
    """
    cfg = SynthDeformConfig.default() if config is None else config
    out = ct_128
    meta: Dict[str, object] = {}

    if cfg.enable_ct_appearance:
        degrader = CTAppearanceDegrader(
            p_faint_pocket=cfg.p_faint_pocket,
            p_noise=cfg.p_noise,
            p_blur=cfg.p_blur,
            p_ring=cfg.p_ring,
            p_drift=cfg.p_drift,
        )
        out, app_meta = degrader.apply(out, rng)
        if app_meta:
            meta["appearance"] = app_meta

    if cfg.enable_cracks and cfg.p_crack > 0.0:
        injector = MicroCrackInjector(p_crack=cfg.p_crack)
        out, crack_meta = injector.apply(out, rng, sheet_normal_zyx=sheet_normal_zyx)
        if crack_meta:
            meta["cracks"] = crack_meta

    return out, meta


def apply_ct_degradation(
    ct_128: np.ndarray,
    rng: np.random.Generator,
    *,
    sheet_normal_zyx: Optional[np.ndarray] = None,
    config: Optional[SynthDeformConfig] = None,
) -> np.ndarray:
    """Convenience wrapper returning only the degraded `(128, 128, 128)` uint8 CT volume."""
    ct_out, _ = apply_v2_ct_appearance(
        ct_128, rng, sheet_normal_zyx=sheet_normal_zyx, config=config
    )
    return ct_out


def apply_v2_synth_deform(
    ct_src: np.ndarray,
    pts_src_zyx: np.ndarray,
    nrm_src_xyz: np.ndarray,
    sid_src: np.ndarray,
    rng: np.random.Generator,
    *,
    ignore_mask_src: Optional[np.ndarray] = None,
    out_side: int = 128,
    margin: int = 8,
    config: Optional[SynthDeformConfig] = None,
    apply_appearance: bool = False,
) -> Optional[Dict[str, object]]:
    """Canonical `@surface-trainer` #89 plug-in hook for on-the-fly GT-preserving 3D deformations.

    Args:
        ct_src:          `(S, S, S)` uint8 source CT volume (typically `224^3`).
        pts_src_zyx:     `(N, 3)` float32 GT surface points in source `(Z, Y, X)` coords.
        nrm_src_xyz:     `(N, 3)` float32 unit GT surface normals in `(X, Y, Z)` coords.
        sid_src:         `(N,)` uint8/int sheet IDs (`>= 1`).
        rng:             `np.random.Generator`.
        ignore_mask_src: optional `(S, S, S)` uint8 mask (`1=ignore, 0=supervised`).
        out_side:        output cube side length (default `128`).
        margin:          point retention margin around `[0, out_side)` (default `8`).
        config:          optional `SynthDeformConfig` (defaults to `SynthDeformConfig.default()`).
        apply_appearance: if True, also applies CT appearance + cracks inside this call (default
                         False so caller can rasterize GT targets on clean warped CT first, then
                         call `apply_v2_ct_appearance(ct, rng, sheet_normal_zyx=res["sheet_normal_zyx"])`!).

    Returns:
        Dict with keys `{"ct", "inside", "pts_zyx", "nrm_xyz", "sid", "ignore_mask", "sheet_normal_zyx",
        "kind", "det_j_min", "det_j_max"}`, or `None` to fall back to native crop.
    """
    cfg = SynthDeformConfig.default() if config is None else config
    if pts_src_zyx is None or len(pts_src_zyx) < cfg.min_pts_kept:
        return None

    deform, n_est, kind = sample_v2_deform_recipe(
        ct_src, nrm_src_xyz, pts_src_zyx, rng, config=cfg
    )
    if deform is None:
        return None

    det_min, det_max = 1.0, 1.0
    if cfg.verify_det_j:
        det_min, det_max, is_ok = deform.check_diffeomorphism(out_side=out_side, step=16)
        if not is_ok:
            return None

    ct_w, inside, ign_w = deform.warp_ct(
        ct_src, out_side=out_side, antialias=None, ignore_mask_src=ignore_mask_src
    )
    if float(inside.mean()) < cfg.min_inside_frac:
        return None

    pts_w, nrm_w, kept = deform.warp_points_and_normals(
        pts_src_zyx, nrm_src_xyz, out_side=out_side, margin=margin
    )
    if nrm_w is None or len(pts_w) < cfg.min_pts_kept:
        return None

    sid_w = np.asarray(sid_src)[kept]
    if apply_appearance:
        ct_w, _ = apply_v2_ct_appearance(ct_w, rng, sheet_normal_zyx=n_est, config=cfg)

    return {
        "ct": ct_w,
        "inside": inside,
        "pts_zyx": pts_w,
        "nrm_xyz": nrm_w,
        "sid": sid_w,
        "ignore_mask": ign_w,
        "sheet_normal_zyx": n_est,
        "kind": kind,
        "det_j_min": det_min,
        "det_j_max": det_max,
    }


def apply_v2_synth_deform_hard(
    ct_src: np.ndarray,
    pts_src_zyx: np.ndarray,
    nrm_src_xyz: np.ndarray,
    sid_src: np.ndarray,
    rng: np.random.Generator,
    *,
    ignore_mask_src: Optional[np.ndarray] = None,
    out_side: int = 128,
    margin: int = 8,
    apply_appearance: bool = False,
) -> Optional[Dict[str, object]]:
    """Zero-config entry point for `--synth-deform-module v2_synth.deformations:apply_v2_synth_deform_hard`."""
    return apply_v2_synth_deform(
        ct_src, pts_src_zyx, nrm_src_xyz, sid_src, rng,
        ignore_mask_src=ignore_mask_src,
        out_side=out_side,
        margin=margin,
        config=SynthDeformConfig.pherc0211_hard(),
        apply_appearance=apply_appearance,
    )


def apply_v2_synth_deform_mild(
    ct_src: np.ndarray,
    pts_src_zyx: np.ndarray,
    nrm_src_xyz: np.ndarray,
    sid_src: np.ndarray,
    rng: np.random.Generator,
    *,
    ignore_mask_src: Optional[np.ndarray] = None,
    out_side: int = 128,
    margin: int = 8,
    apply_appearance: bool = False,
) -> Optional[Dict[str, object]]:
    """Zero-config entry point for `--synth-deform-module v2_synth.deformations:apply_v2_synth_deform_mild`."""
    return apply_v2_synth_deform(
        ct_src, pts_src_zyx, nrm_src_xyz, sid_src, rng,
        ignore_mask_src=ignore_mask_src,
        out_side=out_side,
        margin=margin,
        config=SynthDeformConfig.mild_refit(),
        apply_appearance=apply_appearance,
    )
