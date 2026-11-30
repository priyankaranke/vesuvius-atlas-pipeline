#!/usr/bin/env python3
"""Unit tests for Stage 1 tiling, partition-of-unity blending, sign-invariant
structure-tensor normal blending, macro-tile seam invariance, and Zarr v2 schema.

Runs locally on CPU (no GPU or network required):
  python3 test_tiler.py
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tiling import (
    RollingSlabAccumulator,
    dynamic_fetch_bounds,
    extract_principal_normal,
    global_tile_grid,
    make_1d_blend_weight,
    make_3d_blend_weight,
)


class TestBlendingAndTiling(unittest.TestCase):
    def test_1d_partition_of_unity_and_zero_border(self):
        tile_size, stride, border_crop = 128, 96, 4
        vol_size = 512
        grid = global_tile_grid(vol_size, tile_size, stride)
        w_sum = np.zeros(vol_size, dtype=np.float64)

        for t in grid:
            touch_lo = t == 0
            touch_hi = t + tile_size >= vol_size
            w = make_1d_blend_weight(
                tile_size, stride, border_crop, touch_low=touch_lo, touch_high=touch_hi
            )
            if not touch_lo:
                self.assertTrue(np.all(w[:border_crop] == 0.0))
            if not touch_hi:
                self.assertTrue(np.all(w[tile_size - border_crop :] == 0.0))
            w_sum[t : t + tile_size] += w

        # Every voxel must be covered with strictly positive weight
        self.assertTrue(np.all(w_sum > 0.5))
        # Regular stride interior [0 : grid[-2] + stride] has exact partition of unity == 1.0
        regular_end = grid[-2] + tile_size - (tile_size - stride)
        err = np.max(np.abs(w_sum[:regular_end] - 1.0))
        self.assertLess(err, 1e-6, f"Partition-of-unity max error {err}")

    def test_hann_blending_zero_seam_on_linear_field(self):
        """A linear band field tiled with Hann weights must reconstruct with zero seam error."""
        vol_shape = (192, 192, 192)
        tile_size, stride, border_crop = 128, 96, 4
        zz, yy, xx = np.meshgrid(
            np.linspace(0.1, 0.9, vol_shape[0], dtype=np.float32),
            np.linspace(0.2, 0.8, vol_shape[1], dtype=np.float32),
            np.linspace(0.15, 0.85, vol_shape[2], dtype=np.float32),
            indexing="ij",
        )
        gt_band = (0.3 * zz + 0.4 * yy + 0.3 * xx).astype(np.float32)
        # Constant unit normal along (0.6, 0.8, 0.0) in XYZ
        gt_norm = np.zeros((3, *vol_shape), dtype=np.float32)
        gt_norm[0] = 0.6
        gt_norm[1] = 0.8
        gt_norm[2] = 0.0
        ct = np.full(vol_shape, 128, dtype=np.uint8)

        bbox = (0, vol_shape[0], 0, vol_shape[1], 0, vol_shape[2])
        _, (zs, ys, xs) = dynamic_fetch_bounds(bbox, vol_shape, tile_size, stride, border_crop)

        out_band = np.zeros(vol_shape, dtype=np.uint8)
        out_norm = np.zeros((3, *vol_shape), dtype=np.int8)

        acc = RollingSlabAccumulator(
            bbox, vol_shape, tile_size=tile_size, stride=stride, border_crop=border_crop, chunk_z=64
        )
        for tz in zs:
            acc.flush_ready(tz, lambda a, b: ct[a:b], lambda a, b, bu, ni, mu: (
                out_band.__setitem__(slice(a, b), bu),
                out_norm.__setitem__((slice(None), slice(a, b)), ni),
            ))
            for ty in ys:
                for tx in xs:
                    acc.add_tile(
                        tz, ty, tx,
                        gt_band[tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size],
                        gt_norm[:, tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size],
                    )
        acc.flush_ready(None, lambda a, b: ct[a:b], lambda a, b, bu, ni, mu: (
            out_band.__setitem__(slice(a, b), bu),
            out_norm.__setitem__((slice(None), slice(a, b)), ni),
        ))

        expected_u8 = np.clip(np.rint(gt_band * 255.0), 0, 255).astype(np.uint8)
        max_diff = int(np.max(np.abs(out_band.astype(np.int16) - expected_u8.astype(np.int16))))
        self.assertLessEqual(max_diff, 1, f"Linear field reconstruction drifted by {max_diff} uint8 steps")

    def test_sign_invariant_normal_blending_with_random_flips(self):
        """Structure-tensor normal blending must recover exact unit normals despite random ±n tile flips."""
        rng = np.random.default_rng(42)
        vol_shape = (192, 192, 192)
        tile_size, stride, border_crop = 128, 96, 4

        # Curved 3D cylindrical scroll normal field in XYZ order:
        # radial outward in (X, Y) with a gentle Z tilt!
        zz, yy, xx = np.meshgrid(
            np.arange(vol_shape[0], dtype=np.float32),
            np.arange(vol_shape[1], dtype=np.float32),
            np.arange(vol_shape[2], dtype=np.float32),
            indexing="ij",
        )
        cx, cy = vol_shape[2] / 2.0 + 3.7, vol_shape[1] / 2.0 - 2.3
        dx = xx - cx
        dy = yy - cy
        dz = 0.25 * np.sin(zz / 30.0) * np.sqrt(dx**2 + dy**2 + 1.0)
        mag = np.sqrt(dx**2 + dy**2 + dz**2) + 1e-6
        gt_norm = np.stack([dx / mag, dy / mag, dz / mag], axis=0).astype(np.float32)
        gt_band = np.full(vol_shape, 0.8, dtype=np.float32)
        ct = np.full(vol_shape, 100, dtype=np.uint8)

        bbox = (0, vol_shape[0], 0, vol_shape[1], 0, vol_shape[2])
        _, (zs, ys, xs) = dynamic_fetch_bounds(bbox, vol_shape, tile_size, stride, border_crop)

        out_norm = np.zeros((3, *vol_shape), dtype=np.int8)
        naive_linear = np.zeros((3, *vol_shape), dtype=np.float32)
        naive_w = np.zeros(vol_shape, dtype=np.float32)

        acc = RollingSlabAccumulator(
            bbox, vol_shape, tile_size=tile_size, stride=stride, border_crop=border_crop, chunk_z=64
        )
        for tz in zs:
            acc.flush_ready(tz, lambda a, b: ct[a:b], lambda a, b, bu, ni, mu: (
                out_norm.__setitem__((slice(None), slice(a, b)), ni),
            ))
            for ty in ys:
                for tx in xs:
                    # Flip tile normal sign randomly per tile!
                    sign = float(rng.choice([-1.0, 1.0]))
                    tile_n = sign * gt_norm[:, tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size]
                    acc.add_tile(
                        tz, ty, tx,
                        gt_band[tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size],
                        tile_n,
                    )
                    # Also track naive linear average to prove it would have failed
                    w = make_3d_blend_weight(tile_size, stride, border_crop)
                    naive_linear[:, tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size] += w[None] * tile_n
                    naive_w[tz : tz + tile_size, ty : ty + tile_size, tx : tx + tile_size] += w

        acc.flush_ready(None, lambda a, b: ct[a:b], lambda a, b, bu, ni, mu: (
            out_norm.__setitem__((slice(None), slice(a, b)), ni),
        ))

        rec = out_norm.astype(np.float32) / 127.0
        rec_mag = np.linalg.norm(rec, axis=0)
        self.assertGreater(float(rec_mag.min()), 0.97, "Normal magnitude collapsed (cancellation!)")

        rec_unit = rec / np.maximum(rec_mag[None], 1e-8)
        cos_sim = np.abs((rec_unit * gt_norm).sum(axis=0))
        self.assertGreater(float(cos_sim.min()), 0.998, f"Min |cos|={cos_sim.min():.5f}")
        self.assertGreater(float(cos_sim.mean()), 0.9999)

        # Verify naive linear average indeed suffered severe cancellation in overlap zones
        naive_mag = np.linalg.norm(naive_linear / np.maximum(naive_w[None], 1e-8), axis=0)
        self.assertLess(float(naive_mag.min()), 0.25, "Expected naive linear average to cancel on flipped tiles")

    def test_macro_tile_seam_bit_exact_invariance(self):
        """Splitting a volume into adjacent macro-tiles must produce BIT-IDENTICAL output on the seam."""
        rng = np.random.default_rng(123)
        vol_shape = (192, 256, 192)
        tile_size, stride, border_crop = 128, 96, 4

        # Deterministic per-global-tile mock predictor with random sign flip per tile!
        def mock_predict(tz: int, ty: int, tx: int):
            seed = (tz * 73856093 ^ ty * 19349663 ^ tx * 83492791) & 0xFFFFFFFF
            r = np.random.default_rng(seed)
            # Smoothly varying band + tile-specific perturbation + random ±1 sign flip on normal
            zz, yy, xx = np.meshgrid(
                np.arange(tz, tz + tile_size, dtype=np.float32),
                np.arange(ty, ty + tile_size, dtype=np.float32),
                np.arange(tx, tx + tile_size, dtype=np.float32),
                indexing="ij",
            )
            band = 0.5 + 0.35 * np.sin(xx / 11.0 + yy / 17.0) + 0.05 * r.uniform(-1, 1)
            band = np.clip(band, 0.0, 1.0).astype(np.float32)
            sign = float(r.choice([-1.0, 1.0]))
            nx = np.cos(xx / 23.0)
            ny = np.sin(yy / 29.0)
            nz = 0.2 * np.cos(zz / 31.0)
            n = np.stack([nx, ny, nz], axis=0).astype(np.float32)
            n /= np.linalg.norm(n, axis=0, keepdims=True)
            return band, sign * n

        ct = np.full(vol_shape, 120, dtype=np.uint8)
        ct[:, :10, :] = 2  # air strip to test CT <= 5 masking

        def run_box(bbox):
            z0, z1, y0, y1, x0, x1 = bbox
            _, (zs, ys, xs) = dynamic_fetch_bounds(bbox, vol_shape, tile_size, stride, border_crop)
            b_out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
            n_out = np.zeros((3, z1 - z0, y1 - y0, x1 - x0), dtype=np.int8)
            m_out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
            acc = RollingSlabAccumulator(
                bbox, vol_shape, tile_size=tile_size, stride=stride, border_crop=border_crop, chunk_z=64
            )

            def _w(a, b, bu, ni, mu):
                b_out[a - z0 : b - z0] = bu
                n_out[:, a - z0 : b - z0] = ni
                m_out[a - z0 : b - z0] = mu

            for tz in zs:
                acc.flush_ready(tz, lambda a, b: ct[a:b, y0:y1, x0:x1], _w)
                for ty in ys:
                    for tx in xs:
                        pb, pn = mock_predict(tz, ty, tx)
                        acc.add_tile(tz, ty, tx, pb, pn)
            acc.flush_ready(None, lambda a, b: ct[a:b, y0:y1, x0:x1], _w)
            return b_out, n_out, m_out

        full_b, full_n, full_m = run_box((0, 192, 0, 256, 0, 192))

        # Split along Y=128 AND Z=96 (4 sub-macro-tiles, NOT aligned to stride=96!)
        for z0, z1 in ((0, 96), (96, 192)):
            for y0, y1 in ((0, 128), (128, 256)):
                sb, sn, sm = run_box((z0, z1, y0, y1, 0, 192))
                np.testing.assert_array_equal(sb, full_b[z0:z1, y0:y1, :])
                np.testing.assert_array_equal(sn, full_n[:, z0:z1, y0:y1, :])
                np.testing.assert_array_equal(sm, full_m[z0:z1, y0:y1, :])

        # Verify CT <= 5 air strip is strictly masked to 0
        self.assertTrue(np.all(full_b[:, :10, :] == 0))
        self.assertTrue(np.all(full_n[:, :, :10, :] == 0))
        self.assertTrue(np.all(full_m[:, :10, :] == 0))

    def test_extract_principal_normal_direct(self):
        """Direct check of 6-channel closed-form Cardano eigensolver with opposite signs & edge cases."""
        n_gt = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.6, -0.8, 0.0],
                [1.0 / np.sqrt(3), -1.0 / np.sqrt(3), 1.0 / np.sqrt(3)],
            ],
            dtype=np.float32,
        )
        s6 = np.zeros((6, len(n_gt)), dtype=np.float32)
        for w, sign in ((0.4, 1.0), (0.6, -1.0)):
            n = sign * n_gt.T
            s6[0] += w * n[0] * n[0]
            s6[1] += w * n[0] * n[1]
            s6[2] += w * n[0] * n[2]
            s6[3] += w * n[1] * n[1]
            s6[4] += w * n[1] * n[2]
            s6[5] += w * n[2] * n[2]
        rec = extract_principal_normal(s6)
        cos = np.abs((rec.T * n_gt).sum(axis=1))
        self.assertTrue(np.all(cos > 0.999999), f"cos={cos}")

    def test_cardano_vs_numpy_eigh_and_degenerate_guards(self):
        """Verify Cardano eigensolver matches np.linalg.eigh on 10k noisy PSD tensors & guards zero/iso."""
        rng = np.random.default_rng(7)
        m = 10_000
        # Noisy multi-tile sums of rank-1 outer products with random ± signs
        s6 = np.zeros((6, m), dtype=np.float32)
        base = rng.normal(size=(3, m)).astype(np.float32)
        base /= np.linalg.norm(base, axis=0, keepdims=True)
        for _ in range(4):
            w = rng.uniform(0.1, 1.0, size=m).astype(np.float32)
            sign = rng.choice([-1.0, 1.0], size=m).astype(np.float32)
            n = base + 0.08 * rng.normal(size=(3, m)).astype(np.float32)
            n /= np.linalg.norm(n, axis=0, keepdims=True)
            n *= sign[None]
            s6[0] += w * n[0] * n[0]
            s6[1] += w * n[0] * n[1]
            s6[2] += w * n[0] * n[2]
            s6[3] += w * n[1] * n[1]
            s6[4] += w * n[1] * n[2]
            s6[5] += w * n[2] * n[2]

        rec = extract_principal_normal(s6)
        self.assertTrue(np.isfinite(rec).all())

        # Reference np.linalg.eigh
        mat = np.zeros((m, 3, 3), dtype=np.float64)
        mat[:, 0, 0] = s6[0]
        mat[:, 0, 1] = mat[:, 1, 0] = s6[1]
        mat[:, 0, 2] = mat[:, 2, 0] = s6[2]
        mat[:, 1, 1] = s6[3]
        mat[:, 1, 2] = mat[:, 2, 1] = s6[4]
        mat[:, 2, 2] = s6[5]
        _, vecs = np.linalg.eigh(mat)
        ref = vecs[:, :, 2].astype(np.float32)
        cos = np.abs((rec.T * ref).sum(axis=1))
        self.assertGreater(float(cos.min()), 0.99999, f"min|cos|={cos.min()}")

        # Degenerate guards: zero matrix, isotropic I, multiplicity-2 diag(1,1,0) -> (0,0,0), zero NaNs
        deg = np.array(
            [
                [0.0, 1.0, 1.0],  # xx
                [0.0, 0.0, 0.0],  # xy
                [0.0, 0.0, 0.0],  # xz
                [0.0, 1.0, 1.0],  # yy
                [0.0, 0.0, 0.0],  # yz
                [0.0, 1.0, 0.0],  # zz
            ],
            dtype=np.float32,
        )
        deg_rec = extract_principal_normal(deg)
        self.assertTrue(np.isfinite(deg_rec).all())
        np.testing.assert_array_equal(deg_rec, np.zeros((3, 3), dtype=np.float32))

    def test_normal_min_band_gating_bit_exact_parity(self):
        """Gating stored normals by `normal_min_band=15` must match `normal_min_band=0` bit-for-bit on band>=15."""
        vol_shape = (128, 128, 128)
        zz, yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, 128, dtype=np.float32),
            np.linspace(0.0, 1.0, 128, dtype=np.float32),
            np.linspace(0.0, 1.0, 128, dtype=np.float32),
            indexing="ij",
        )
        band = np.clip(0.5 * xx + 0.5 * yy - 0.25, 0.0, 1.0).astype(np.float32)
        n = np.stack([np.cos(xx), np.sin(yy), 0.2 * np.ones_like(zz)], axis=0).astype(np.float32)
        n /= np.linalg.norm(n, axis=0, keepdims=True)
        ct = np.full(vol_shape, 100, dtype=np.uint8)
        bbox = (0, 128, 0, 128, 0, 128)

        def run(gate):
            out = {}
            acc = RollingSlabAccumulator(bbox, vol_shape, chunk_z=64, normal_min_band=gate)
            acc.add_tile(0, 0, 0, band, n)
            acc.flush_ready(None, lambda a, b: ct[a:b], lambda a, b, bu, ni, mu: out.setdefault("strips", []).append((bu, ni)))
            b_full = np.concatenate([s[0] for s in out["strips"]], axis=0)
            n_full = np.concatenate([s[1] for s in out["strips"]], axis=1)
            return b_full, n_full

        b0, n0 = run(0)
        b15, n15 = run(15)
        np.testing.assert_array_equal(b0, b15)
        keep = b15 >= 15
        drop = b15 < 15
        self.assertTrue(keep.any() and drop.any())
        np.testing.assert_array_equal(n0[:, keep], n15[:, keep])
        self.assertTrue(np.all(n15[:, drop] == 0))


class TestZarrRoundtrip(unittest.TestCase):
    def test_writer_schema_and_resume(self):
        try:
            import zarr  # noqa: F401
        except ImportError:
            self.skipTest("zarr not installed in local CPU Python env")

        from zarr_io import Stage1ZarrWriter

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stage1_test.zarr"
            bbox = (128, 256, 64, 192, 0, 128)
            meta = {"scroll": "PHerc0257", "scan_url": "https://example.invalid/0", "voxel_um": 9.362}
            w = Stage1ZarrWriter(out, bbox_zyx=bbox, metadata=meta, chunk_size=64, resume=False)
            b = np.full((64, 128, 128), 200, dtype=np.uint8)
            n = np.zeros((3, 64, 128, 128), dtype=np.int8)
            n[0] = 127
            m = np.ones((64, 128, 128), dtype=np.uint8)
            w.write_strip(128, 192, 64, 192, 0, 128, b, n, m)
            w.mark_completed((128, 192, 64, 192, 0, 128))

            # Reopen in resume mode
            w2 = Stage1ZarrWriter(out, bbox_zyx=bbox, metadata=meta, chunk_size=64, resume=True)
            self.assertTrue(w2.is_completed((128, 192, 64, 192, 0, 128)))
            self.assertFalse(w2.is_completed((192, 256, 64, 192, 0, 128)))
            self.assertEqual(w2.group.attrs["normal_axis_order"], "xyz")
            self.assertEqual(w2.group.attrs["z0"], 128)
            self.assertEqual(w2.group.attrs["y0"], 64)
            self.assertEqual(w2.group.attrs["x0"], 0)
            self.assertEqual(int(w2.band[0, 0, 0]), 200)
            self.assertEqual(int(w2.normal[0, 0, 0, 0]), 127)


if __name__ == "__main__":
    unittest.main(verbosity=2)
