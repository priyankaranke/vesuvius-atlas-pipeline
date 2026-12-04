#!/usr/bin/env python3
"""Unit & end-to-end tests for scroll-agnostic `work/v2_bootstrap/harvest_scroll_bootstrap.py`."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WORK_DIR = Path(__file__).resolve().parent.parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from v2_bootstrap import harvest_scroll_bootstrap as hsb


def _write_local_zarr_u8(zarr_l0: Path, vol_zyx: np.ndarray, chunk: int = 128) -> None:
    """Write an uncompressed Zarr v2 L0 uint8 volume cleanly without requiring zarr library."""
    zarr_l0.mkdir(parents=True, exist_ok=True)
    Z, Y, X = vol_zyx.shape
    zarray = {
        "chunks": [chunk, chunk, chunk],
        "compressor": None,
        "dimension_separator": "/",
        "dtype": "|u1",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": [Z, Y, X],
        "zarr_format": 2,
    }
    (zarr_l0 / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
    for cz in range((Z + chunk - 1) // chunk):
        for cy in range((Y + chunk - 1) // chunk):
            for cx in range((X + chunk - 1) // chunk):
                blk = np.zeros((chunk, chunk, chunk), dtype=np.uint8)
                sub = vol_zyx[
                    cz * chunk : min(Z, (cz + 1) * chunk),
                    cy * chunk : min(Y, (cy + 1) * chunk),
                    cx * chunk : min(X, (cx + 1) * chunk),
                ]
                blk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                out_p = zarr_l0 / str(cz) / str(cy) / str(cx)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(blk.tobytes())


class TestHarvestScrollBootstrap(unittest.TestCase):
    def test_ct_only_ridge_and_structure_tensor_normals(self) -> None:
        """CT-only fallback detects parallel papyrus wraps, accurate normals, and masks uncovered wraps."""
        rng = np.random.default_rng(7)
        ct = rng.integers(32, 48, size=(hsb.SRC_SIDE, hsb.SRC_SIDE, hsb.SRC_SIDE), dtype=np.uint8)
        # Three parallel bright papyrus sheets along X=90, 114, 146 (thickness ~3 vx, gap ~21-29 vx)
        for xc in (90, 114, 146):
            ct[:, :, xc - 1 : xc + 2] = 175
            ct[:, :, xc - 2] = 115
            ct[:, :, xc + 2] = 115

        band_u8, norm_i8 = hsb.estimate_ct_band_and_normals(ct)
        # Sheet centers must have strong ridge response; air gaps must stay low
        self.assertGreater(float(np.median(band_u8[60:160, 60:160, 90])) / 255.0, 0.75)
        self.assertGreater(float(np.median(band_u8[60:160, 60:160, 146])) / 255.0, 0.75)
        self.assertLess(float(np.median(band_u8[60:160, 60:160, 102])) / 255.0, 0.20)

        # Evaluate kept sheets at X=90 and X=114 with true +X normal
        zz, yy = np.meshgrid(np.arange(16, 208, 2.0), np.arange(16, 208, 2.0), indexing="ij")
        p1 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 90.0)], axis=1).astype(np.float32)
        p2 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 114.0)], axis=1).astype(np.float32)
        n_true = np.zeros_like(p1)
        n_true[:, 0] = 1.0  # XYZ normal = (1, 0, 0)

        st1 = hsb.evaluate_sheet_against_ridge(p1, n_true, band_u8, norm_i8)
        self.assertGreater(st1["band_med"], 0.75)
        self.assertGreater(st1["norm_dot_med"], 0.97)

        # Wrong perpendicular normal must fail normal coherence
        n_wrong = np.zeros_like(p1)
        n_wrong[:, 2] = 1.0
        st_bad = hsb.evaluate_sheet_against_ridge(p1, n_wrong, band_u8, norm_i8)
        self.assertLess(st_bad["norm_dot_med"], 0.25)

        # Uncovered sheet at X=146 must be masked in ignore_mask_src while X=90,114 remain supervised
        ign_src, cov_frac, _ = hsb.build_ignore_mask_src(band_u8, np.concatenate([p1, p2], axis=0))
        self.assertGreater(cov_frac, 0.50)
        self.assertTrue((ign_src[64:160, 64:160, 145:148] == 1).all())
        self.assertTrue((ign_src[64:160, 64:160, 89:92] == 0).all())
        self.assertTrue((ign_src[64:160, 64:160, 113:116] == 0).all())

    def test_adaptive_stratified_candidates_arbitrary_shape(self) -> None:
        """Stratified candidate selection adapts cleanly to any scroll volume dimensions."""
        tile_to_sheets = {
            (0, 0, 0): [0, 1, 2],
            (0, 1, 1): [0, 1],
            (1, 0, 1): [1, 2, 3],
            (1, 1, 0): [0, 2],
            (9, 9, 9): [0, 1, 2],  # out-of-bounds for (256, 256, 256) -> filtered out
        }
        jobs = hsb.select_stratified_candidates(
            tile_to_sheets,
            set(),
            vol_shape_zyx=(256, 256, 256),
            center_xy=(128.0, 128.0),
            target_windows=10,
            oversample=1.0,
        )
        self.assertEqual(len(jobs), 4)
        for j in jobs:
            lx, ly, lz = j["low_xyz"]
            self.assertLessEqual(lx + hsb.SIDE, 256)
            self.assertLessEqual(ly + hsb.SIDE, 256)
            self.assertLessEqual(lz + hsb.SIDE, 256)

    def test_classify_tier_and_collision_guard(self) -> None:
        base = dict(
            n_kept_sheets=3,
            collision_ok=True,
            covered_band_frac=0.72,
            band_med=0.74,
            band_frac035=0.90,
            norm_dot_med=0.95,
            norm_dot_p10=0.86,
            purity_min=0.98,
            purity_max=1.02,
            fold_max=0.0002,
            ct_on_p50=135.0,
            ct_on_std=18.0,
            ct_contrast=35.0,
            ct_nonzero_frac=0.92,
            afv_cov=0.0,
            afv_sheet_frac=float("nan"),
            afv_hv_pres=float("nan"),
            afv_ortho_med=float("nan"),
        )
        tier, w, _ = hsb.classify_window_tier(base, ct_only_mode=True)
        self.assertEqual(tier, "strict_clean")
        self.assertAlmostEqual(w, 1.0)

        tier_f, w_f, _ = hsb.classify_window_tier({**base, "ct_on_p50": 80.0, "ct_contrast": 14.0}, ct_only_mode=True)
        self.assertEqual(tier_f, "strict_faint")
        self.assertAlmostEqual(w_f, 0.95)

        tier_m, w_m, _ = hsb.classify_window_tier({**base, "purity_min": 0.945, "fold_max": 0.0015}, ct_only_mode=True)
        self.assertEqual(tier_m, "medium")
        self.assertAlmostEqual(w_m, 0.80)

        tier_c, _, reason = hsb.classify_window_tier({**base, "collision_ok": False}, ct_only_mode=True)
        self.assertIsNone(tier_c)
        self.assertEqual(reason, "inter_wrap_collision")

    def test_end_to_end_cli_ct_only_zero_disk(self) -> None:
        """Full CLI run without --stage1-zarr harvests clean .npz windows using CT-only fallback."""
        import tifffile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ct_l0 = root / "SyntheticScroll" / "20260101000000-9.000um.zarr" / "0"
            rng = np.random.default_rng(123)
            vol = rng.integers(32, 52, size=(256, 256, 256), dtype=np.uint8)
            # Three bright textured papyrus wraps at X=148, 174, 212 (two covered by draft feuilles, one uncovered!)
            for xc in (148, 174, 212):
                vol[:, :, xc - 1 : xc + 2] = rng.integers(145, 210, size=(256, 256, 3), dtype=np.uint8)
                vol[:, :, xc - 2] = rng.integers(100, 140, size=(256, 256), dtype=np.uint8)
                vol[:, :, xc + 2] = rng.integers(100, 140, size=(256, 256), dtype=np.uint8)
            _write_local_zarr_u8(ct_l0, vol, chunk=128)

            export_dir = root / "export"
            tif_root = export_dir / "tifxyz"
            feuilles_em = []
            verify_res = []
            # Build 2 clean planar 10-vx grids covering X=148 and X=174 across Y,Z in [20, 230]
            U, V = np.meshgrid(np.arange(22, dtype=np.float32) * 10.0 + 20.0, np.arange(22, dtype=np.float32) * 10.0 + 20.0, indexing="ij")
            for idx, xc in enumerate((148.0, 174.0), start=1):
                nm = f"feuille_{idx:03d}"
                fdir = tif_root / f"{nm}.tifxyz"
                fdir.mkdir(parents=True, exist_ok=True)
                X = np.full_like(U, xc)
                mask = np.full(U.shape, 255, dtype=np.uint8)
                tifffile.imwrite(fdir / "x.tif", X)
                tifffile.imwrite(fdir / "y.tif", U)
                tifffile.imwrite(fdir / "z.tif", V)
                tifffile.imwrite(fdir / "mask.tif", mask)
                feuilles_em.append({
                    "name": nm,
                    "area_mm2": 400.0,
                    "mesh_area_mm2": 400.0,
                    "tifxyz_dir": str(fdir),
                })
                verify_res.append({
                    "ok": True,
                    "stats": {
                        "dir": str(fdir),
                        "n_valid": int(U.size),
                        "quad_fold_frac": 0.0,
                        "bbox_actual": [[xc, 20.0, 20.0], [xc, 230.0, 230.0]],
                    },
                })

            (export_dir / "export_manifest.json").write_text(
                json.dumps({"scroll": "SyntheticScroll", "voxel_um": 9.0, "feuilles": feuilles_em}),
                encoding="utf-8",
            )
            (export_dir / "verify_tifxyz.json").write_text(
                json.dumps({"scroll": "SyntheticScroll", "vol_shape_zyx": [256, 256, 256], "results": verify_res}),
                encoding="utf-8",
            )

            out_dir = root / "bootstrap_out"
            rc = hsb.main([
                "--scroll", "SyntheticScroll",
                "--ct-url", str(ct_l0),
                "--export-dir", str(export_dir),
                "--out-dir", str(out_dir),
                "--max-windows", "4",
                "--workers", "1",
                "--fetch-workers", "1",
                "--sub-quad", "5",
                "--qc-per-tier", "0",
            ])
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["scroll"], "SyntheticScroll")
            self.assertEqual(manifest["ridge_mode"], "ct_only_structure_tensor")
            self.assertGreaterEqual(manifest["n_accepted"], 1, f"manifest={manifest}")

            npz_files = list((out_dir / "all").glob("*.npz"))
            self.assertGreaterEqual(len(npz_files), 1)
            with np.load(npz_files[0], allow_pickle=False) as d:
                self.assertEqual(str(d["scroll"]), "SyntheticScroll")
                self.assertEqual(d["ct_src"].shape, (hsb.SRC_SIDE, hsb.SRC_SIDE, hsb.SRC_SIDE))
                self.assertEqual(d["ignore_mask"].shape, (hsb.SIDE, hsb.SIDE, hsb.SIDE))
                self.assertEqual(d["ignore_mask_src"].shape, (hsb.SRC_SIDE, hsb.SRC_SIDE, hsb.SRC_SIDE))
                self.assertGreaterEqual(int(d["num_sheets"]), 2)
                # Uncovered wrap at X=212 must produce non-zero ignore_mask in core/src
                self.assertGreater(int(d["ignore_mask_src"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
