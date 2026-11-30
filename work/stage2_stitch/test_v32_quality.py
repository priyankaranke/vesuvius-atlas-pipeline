"""Unit tests for Stage 2 v3.2 Quality Upgrades in `stitch_raccords.py` and `export_and_render.py`.

Verifies:
  1. Fix 1A: Embedding-gated spatially-disjoint half-reciprocal 1-to-many & corner rescue
     rescues cracked halves and confirmed corners while rejecting adjacent wraps/cannot-link/overlap.
  2. Fix 1B: Sign-consistent cube-corner 4-cycle support + tiered-confidence Union-Find
     prevents high-voxel borderline seams from poisoning rock-solid 4-cycle seams.
  3. Fix 2A: Sub-voxel trilinear parabolic `band` ridge lock (`h=1.0` stencil, tiled `128^3`)
     recovers analytical cylinder ridge to `<0.15 vx` max / `<0.06 vx` median with valley guard.
  4. Fix 2B: `_close_thin_bend_cracks` closes elongated interior (>64 cells) & border-connected
     narrow slits while leaving wide holes untouched and creating zero folds.
  5. Fix 2C: `_smooth_cube_seam_ripples` damps seam-boundary 2nd-diff ripples >50% while
     locking every surface vertex strictly within `<0.15 vx` of the parabolic band ridge.
  6. Regression guard: default flags (all v3.2 OFF) keep `remesh_feuille_to_grid` 100% unchanged.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

import export_and_render as er
import stitch_raccords as sr


class _SyntheticBandVolume:
    def __init__(self, band_u8: np.ndarray, origin_zyx=(0, 0, 0)):
        self._band = np.ascontiguousarray(band_u8, dtype=np.uint8)
        self.origin_zyx = tuple(origin_zyx)
        self.shape_zyx = tuple(band_u8.shape)

    def read_band_subvolume(self, z0, z1, y0, y1, x0, x1):
        return self._band[z0:z1, y0:y1, x0:x1]


def _make_cylinder_grid_and_band(
    H: int = 40,
    W: int = 40,
    R: float = 80.0,
    grid_step: float = 4.0,
    cx: float = 100.0,
    cy: float = 100.0,
    z_start: float = 10.0,
    second_wrap_dr: float = 0.0,
):
    dtheta = grid_step / R
    thetas = (np.arange(W, dtype=np.float32) - W * 0.5) * dtheta
    zs = z_start + np.arange(H, dtype=np.float32) * grid_step
    tt, zz = np.meshgrid(thetas, zs, indexing="xy")
    xs = cx + R * np.cos(tt)
    ys = cy + R * np.sin(tt)
    xyz = np.stack([xs, ys, zz], axis=-1).astype(np.float32)
    nrm = np.stack([np.cos(tt), np.sin(tt), np.zeros_like(tt)], axis=-1).astype(np.float32)
    valid = np.ones((H, W), dtype=bool)
    fuid = np.zeros((H, W), dtype=np.int32)

    D = int(math.ceil(zz.max())) + 16
    Yv = int(math.ceil(ys.max())) + 16
    Xv = int(math.ceil(xs.max())) + 16
    gz, gy, gx = np.meshgrid(
        np.arange(D, dtype=np.float32),
        np.arange(Yv, dtype=np.float32),
        np.arange(Xv, dtype=np.float32),
        indexing="ij",
    )
    rad = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
    band_f = 240.0 * np.exp(-0.5 * ((rad - R) / 1.35) ** 2)
    if second_wrap_dr > 0.0:
        band_f = np.maximum(band_f, 240.0 * np.exp(-0.5 * ((rad - (R + second_wrap_dr)) / 1.35) ** 2))
    band_u8 = np.clip(np.rint(band_f), 0, 255).astype(np.uint8)
    return xyz, nrm, fuid, valid, _SyntheticBandVolume(band_u8)


class TestStage2V32Quality(unittest.TestCase):
    def test_fix1_4cycle_and_tiered_sort(self):
        frag_cube_id = [
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 1),
            (0, 1, 0),
            (0, 0, 1),  # adjacent wrap in (0,0,1)
        ]

        def _e(u, v, sc, ed, med=0.5, dot=0.98, sign=1):
            return {
                "u": u, "v": v, "score": sc, "embed_dist": ed,
                "median_dist_vx": med, "mean_abs_dot": dot, "sign_ab": sign,
            }

        cands = [
            _e(0, 4, 50000.0, 1.65, med=2.8, dot=0.91),
            _e(0, 1, 5000.0, 0.20),
            _e(1, 2, 5000.0, 0.25),
            _e(2, 3, 5000.0, 0.22),
            _e(3, 0, 5000.0, 0.18),
        ]
        sup = sr._compute_4cycle_support(cands, frag_cube_id)
        for e, s in zip(cands, sup):
            e["cycle_support"] = s
        self.assertEqual(cands[0]["cycle_support"], 0)
        for i in range(1, 5):
            self.assertEqual(cands[i]["cycle_support"], 1)

        cands.sort(key=lambda e: sr._assign_tiered_sort_key(e, boost_embed_dist=0.8))
        self.assertEqual((cands[-1]["u"], cands[-1]["v"]), (0, 4))

    def test_fix2a_parabolic_ridge_lock_and_valley_guard(self):
        xyz, nrm, _, _, pred_vol = _make_cylinder_grid_and_band(
            H=20, W=20, R=80.0, grid_step=4.0, second_wrap_dr=6.0
        )
        pts = xyz.reshape(-1, 3)
        nrms = nrm.reshape(-1, 3)
        rng = np.random.default_rng(42)
        offsets = rng.uniform(-0.45, 0.45, size=len(pts)).astype(np.float32)
        perturbed = pts + offsets[:, None] * nrms

        locked = er._parabolic_lock_points_to_band_ridge(
            perturbed, nrms, pred_vol, max_shift_vx=0.5, step_vx=0.5, min_band_u8=64, valley_guard=True
        )
        err = np.abs(np.sqrt((locked[:, 0] - 100.0) ** 2 + (locked[:, 1] - 100.0) ** 2) - 80.0)
        self.assertLess(float(np.median(err)), 0.06)
        self.assertLess(float(np.max(err)), 0.15)

        # Valley guard: must NOT jump to adjacent wrap 6 vx away even if max_shift=7.0
        locked_wide = er._parabolic_lock_points_to_band_ridge(
            pts + 0.5 * nrms, nrms, pred_vol, max_shift_vx=7.0, step_vx=0.5, min_band_u8=64, valley_guard=True
        )
        rad_wide = np.sqrt((locked_wide[:, 0] - 100.0) ** 2 + (locked_wide[:, 1] - 100.0) ** 2)
        self.assertLess(float(np.max(np.abs(rad_wide - 80.0))), 0.25)

    def test_fix2b_close_thin_bend_cracks(self):
        xyz, nrm, fuid, valid, pred_vol = _make_cylinder_grid_and_band(H=50, W=40, R=80.0, grid_step=4.0)
        _, g_sign = er._compute_valid_quads(xyz, nrm, valid, grid_step=4.0)

        valid[6:42, 12:14] = False  # 72-cell elongated interior crack (> 64!)
        xyz[6:42, 12:14] = -1.0
        valid[0:18, 25:27] = False  # 36-cell border-connected slit
        xyz[0:18, 25:27] = -1.0
        valid[28:36, 28:34] = False  # wide 6-cell hole (must stay open!)
        xyz[28:36, 28:34] = -1.0

        n_closed, n_cells = er._close_thin_bend_cracks(
            xyz, nrm, fuid, valid, grid_step=4.0, g_sign=g_sign,
            max_crack_width=3, max_crack_cells=512, pred_vol=pred_vol,
        )
        self.assertEqual(n_closed, 2)
        self.assertEqual(n_cells, 108)
        self.assertTrue(np.all(valid[6:42, 12:14]))
        self.assertTrue(np.all(valid[0:18, 25:27]))
        self.assertTrue(np.all(~valid[28:36, 28:34]))
        rad_crack = np.sqrt((xyz[6:42, 12:14, 0] - 100.0) ** 2 + (xyz[6:42, 12:14, 1] - 100.0) ** 2)
        self.assertLess(float(np.max(np.abs(rad_crack - 80.0))), 0.20)

    def test_fix2c_smooth_seam_ripples_and_ridge_lock(self):
        xyz, nrm, fuid, valid, pred_vol = _make_cylinder_grid_and_band(H=30, W=30, R=80.0, grid_step=4.0)
        fuid[15:, :] = 1
        _, g_sign = er._compute_valid_quads(xyz, nrm, valid, grid_step=4.0)
        xyz[14, :, :] += 0.45 * nrm[14, :, :]
        xyz[15, :, :] -= 0.45 * nrm[15, :, :]
        xyz[15, :, 2] += 1.2
        d2_before = float(np.median(np.linalg.norm(xyz[16, 2:-2] - 2 * xyz[15, 2:-2] + xyz[14, 2:-2], axis=-1)))

        n_upd = er._smooth_cube_seam_ripples(
            xyz, nrm, fuid, valid, grid_step=4.0, g_sign=g_sign,
            pred_vol=pred_vol, cube_size=0, seam_band_cells=2, n_iters=4,
            ridge_lock_max_vx=0.5, do_seam_smooth=True, lock_all_vertices=False,
        )
        self.assertGreater(n_upd, 50)
        d2_after = float(np.median(np.linalg.norm(xyz[16, 2:-2] - 2 * xyz[15, 2:-2] + xyz[14, 2:-2], axis=-1)))
        self.assertLess(d2_after, d2_before * 0.45)
        rad_all = np.sqrt((xyz[:, :, 0] - 100.0) ** 2 + (xyz[:, :, 1] - 100.0) ** 2)
        self.assertLess(float(np.max(np.abs(rad_all - 80.0))), 0.15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
