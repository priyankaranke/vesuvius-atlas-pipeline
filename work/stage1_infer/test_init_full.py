#!/usr/bin/env python3
"""Unit tests for `init_full_from_demo.py` (Stage 1 & Stage 1B chunk hardlinking,
global-tile bit-exactness, partial-overlap non-hardlink safety, and `--resume` compatibility).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

STAGE1_DIR = Path(__file__).resolve().parent
STAGE1B_DIR = STAGE1_DIR.parent / "stage1b_embed"
for _p in (STAGE1_DIR, STAGE1B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from init_full_from_demo import init_full_from_demo


class TestInitFullFromDemo(unittest.TestCase):
    def test_global_tile_boundary_exactness(self):
        """Confirm demo_slab Z=9600..15360 macro-tile fetches the EXACT same global tiles
        as a wider full_scroll run (even at Z=9600 and Z=15360 boundaries!)."""
        try:
            from tiling import dynamic_fetch_bounds
        except ImportError:
            self.skipTest("torch not installed in local python")
        vol_shape = (18872, 8388, 8388)
        # Boundary macro-tile at Z=9600..10240 inside demo_slab vs full_scroll
        mt_lo = (9600, 10240, 1280, 2560, 1664, 2944)
        fb_demo, axes_demo = dynamic_fetch_bounds(mt_lo, vol_shape, tile_size=128, stride=96, border_crop=4)
        # Dynamic fetch reaches BELOW 9600 (to 9504) and uses global tile origins anchored at 0!
        self.assertLess(fb_demo[0], 9600)
        self.assertEqual(axes_demo[0][0], 9504)
        # Upper boundary macro-tile Z=14720..15360 reaches ABOVE 15360 (to 15392)!
        mt_hi = (14720, 15360, 1280, 2560, 1664, 2944)
        fb_hi, axes_hi = dynamic_fetch_bounds(mt_hi, vol_shape, tile_size=128, stride=96, border_crop=4)
        self.assertGreater(fb_hi[1], 15360)
        self.assertEqual(axes_hi[0][-1], 15264)

    def test_demo_z_complete_dry_run_plan_for_pherc0257(self):
        """Verify exact PHerc0257 full-scroll dry-run math: Z=[640,18872), Y=[0,8192), X=[0,8388)
        with demo_slab Z=[9600,15360), Y=[1280,7680), X=[1664,7040) -> 0 partial-overlap tiles!"""
        with tempfile.TemporaryDirectory() as tmp:
            demo = Path(tmp) / "demo_stage1.zarr"
            (demo / "band").mkdir(parents=True)
            (demo / "normal").mkdir(parents=True)
            (demo / "ct_mask").mkdir(parents=True)
            (demo / ".zattrs").write_text(json.dumps({
                "bbox_zyx": [9600, 15360, 1280, 7680, 1664, 7040],
                "chunk_size": 128,
                "scan_url": "https://example.invalid/0",
            }))
            (demo / "band" / ".zarray").write_text(json.dumps({"chunks": [128, 128, 128], "dimension_separator": "/"}))
            (demo / "normal" / ".zarray").write_text(json.dumps({"chunks": [3, 128, 128, 128], "dimension_separator": "/"}))
            (demo / "ct_mask" / ".zarray").write_text(json.dumps({"chunks": [128, 128, 128], "dimension_separator": "/"}))

            res = init_full_from_demo(
                kind="stage1",
                demo_dir=demo,
                full_dir=Path(tmp) / "full_stage1.zarr",
                full_bbox=(640, 18872, 0, 8192, 0, 8388),
                slab_z=640,
                block_yx=1280,
                demo_z_complete=True,
                dry_run=True,
            )
            self.assertEqual(res["chunk_offset_zyx"], [70, 10, 13])
            self.assertEqual(res["n_partial_overlap_macro_tiles"], 0)
            # 9 Z-slabs * 7 Y-blocks * 7 X-blocks = 441 macro-tiles in Z=9600..15360 skipped cleanly!
            self.assertEqual(res["n_reusable_macro_tiles"], 9 * 7 * 7)
            # Exact demo_slab chunk count: (5760/128)*(6400/128)*(5376/128) = 45*50*42 = 94,500 chunks
            self.assertEqual(res["n_reusable_chunk_coords"], 45 * 50 * 42)

    def test_stage1_hardlink_and_partial_overlap_safety(self):
        try:
            import zarr
        except ImportError:
            self.skipTest("zarr not installed in local python")
        from zarr_io import Stage1ZarrWriter

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            demo_dir = tmp_p / "demo_stage1.zarr"
            full_dir = tmp_p / "full_stage1.zarr"

            # Demo bbox: Z=256..512, Y=128..384, X=128..512 (chunk=128, slab_z=256, block_yx=256)
            # Note X=128..512 has width 384 (1 full 256-tile X=128..384 + 1 partial 128-strip X=384..512)
            demo_bbox = (256, 512, 128, 384, 128, 512)
            meta = {
                "scroll": "PHerc0257",
                "scan_url": "https://example.invalid/0",
                "voxel_um": 9.362,
                "ct_mask_threshold": 5,
                "normal_min_band": 15,
                "model_repo": "Qualzz20/atlas-mini-h",
                "base_model_repo": "scrollprize/g256",
                "tile_size": 128,
                "stride": 96,
                "border_crop": 4,
                "slab_z": 256,
                "block_yx": 256,
                "batch_size": 16,
                "precision": "bf16",
            }
            dw = Stage1ZarrWriter(demo_dir, bbox_zyx=demo_bbox, chunk_size=128, resume=False, metadata=meta)
            band_v = np.full((256, 256, 384), 177, dtype=np.uint8)
            nrm_v = np.zeros((3, 256, 256, 384), dtype=np.int8)
            nrm_v[2] = 127
            msk_v = np.ones((256, 256, 384), dtype=np.uint8)
            dw.write_strip(256, 512, 128, 384, 128, 512, band_v, nrm_v, msk_v)
            dw.mark_completed((256, 512, 128, 384, 128, 384))
            dw.mark_completed((256, 512, 128, 384, 384, 512))

            # Full bbox: Z=0..768, Y=128..640, X=128..640 -> tile X=128..384 is 100% inside demo,
            # while tile X=384..640 only PARTIALLY overlaps demo (X=384..512)!
            full_bbox = (0, 768, 128, 640, 128, 640)
            res = init_full_from_demo(
                kind="stage1",
                demo_dir=demo_dir,
                full_dir=full_dir,
                full_bbox=full_bbox,
                slab_z=256,
                block_yx=256,
            )
            self.assertEqual(res["n_reusable_macro_tiles"], 1)
            self.assertEqual(res["n_partial_overlap_macro_tiles"], 1)

            # Re-open with Stage1ZarrWriter(resume=True) -> config_hash MUST match!
            fw = Stage1ZarrWriter(full_dir, bbox_zyx=full_bbox, chunk_size=128, resume=True, metadata=meta)
            self.assertTrue(fw.is_completed((256, 512, 128, 384, 128, 384)))
            self.assertFalse(fw.is_completed((256, 512, 128, 384, 384, 640)))

            # Verify bit-exact read at shifted coordinates AND hardlink inode identity!
            g = zarr.open_group(str(full_dir), mode="r")
            sub_b = np.asarray(g["band"][256:512, 0:256, 0:256])
            sub_n = np.asarray(g["normal"][:, 256:512, 0:256, 0:256])
            self.assertTrue(np.all(sub_b == 177))
            self.assertTrue(np.all(sub_n[2] == 127))

            # Hardlink inode check on completed chunk vs ABSENT on partial-overlap chunk!
            src_ok = demo_dir / "band" / "0" / "0" / "0"
            dst_ok = full_dir / "band" / "2" / "0" / "0"
            self.assertEqual(os.stat(src_ok).st_ino, os.stat(dst_ok).st_ino)
            dst_partial = full_dir / "band" / "2" / "0" / "2"
            self.assertFalse(dst_partial.exists(), "Partial-overlap chunk must NOT be hardlinked!")

    def test_stage1b_hardlink_and_resume(self):
        try:
            import zarr
        except ImportError:
            self.skipTest("zarr not installed in local python")
        from infer_embed_affinity import AffinityZarrWriter

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            demo_dir = tmp_p / "demo_aff.zarr"
            full_dir = tmp_p / "full_aff.zarr"
            demo_bbox = (256, 512, 256, 512, 256, 512)
            meta = {
                "scroll": "PHerc0257",
                "scan_url": "https://example.invalid/0",
                "voxel_um": 9.362,
                "sigma": 1.5,
                "affinity_sigma": 1.5,
                "embed_dim": 16,
                "embed_checkpoint": "/tmp/embed.pt",
                "band_gate": 10,
                "tile_size": 128,
                "stride": 96,
                "border_crop": 4,
            }
            dw = AffinityZarrWriter(demo_dir, bbox_l0=demo_bbox, chunk_2vx=64, resume=False, metadata=meta)
            aff = np.full((13, 128, 128, 128), 205, dtype=np.uint8)
            dw.write_strip_2vx(128, 256, 128, 256, 128, 256, aff)
            dw.mark_completed(demo_bbox)

            full_bbox = (0, 768, 0, 512, 0, 512)
            res = init_full_from_demo(
                kind="stage1b",
                demo_dir=demo_dir,
                full_dir=full_dir,
                full_bbox=full_bbox,
                slab_z=256,
                block_yx=256,
            )
            self.assertEqual(res["n_reusable_macro_tiles"], 1)
            fw = AffinityZarrWriter(full_dir, bbox_l0=full_bbox, chunk_2vx=64, resume=True, metadata=meta)
            self.assertTrue(fw.is_completed(demo_bbox))
            g = zarr.open_group(str(full_dir), mode="r")
            self.assertTrue(np.all(np.asarray(g["affinity"][:, 128:256, 128:256, 128:256]) == 205))
            self.assertEqual(
                os.stat(demo_dir / "affinity" / "0" / "0" / "0" / "0").st_ino,
                os.stat(full_dir / "affinity" / "0" / "2" / "2" / "2").st_ino,
            )

            # Also test --demo-z-complete when demo XY straddles full macro-tiles (exact PHerc0257 pattern!)
            full_zc = tmp_p / "full_aff_zc.zarr"
            res_zc = init_full_from_demo(
                kind="stage1b",
                demo_dir=demo_dir,
                full_dir=full_zc,
                full_bbox=(0, 768, 128, 640, 128, 640),
                slab_z=256,
                block_yx=256,
                demo_z_complete=True,
            )
            self.assertEqual(res_zc["n_partial_overlap_macro_tiles"], 0)
            self.assertEqual(res_zc["n_reusable_macro_tiles"], 4)  # all 2x2 XY macro-tiles in Z=256..512!
            self.assertEqual(
                os.stat(demo_dir / "affinity" / "0" / "0" / "0" / "0").st_ino,
                os.stat(full_zc / "affinity" / "0" / "2" / "1" / "1").st_ino,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
