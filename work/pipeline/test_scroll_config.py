#!/usr/bin/env python3
"""Unit tests for scroll-agnostic Zarr metadata, geometry estimation & seed discovery."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import scroll_config as sc


def _write_fake_zarr(
    root: Path,
    shape_zyx=(256, 128, 128),
    chunks_zyx=(64, 64, 64),
    coarse_shape=(64, 32, 32),
    coarse_chunks=(32, 32, 32),
    center_xy_coarse=(18, 14),
    radius_coarse=8,
    z_range_coarse=(10, 54),
) -> Path:
    """Create a local multiscale Zarr v2 with synthetic cylindrical scroll papyrus."""
    root.mkdir(parents=True, exist_ok=True)
    l0 = root / "0"
    l2 = root / "2"
    l0.mkdir(parents=True, exist_ok=True)
    l2.mkdir(parents=True, exist_ok=True)

    (root / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    (root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]},
                            {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4.0, 4.0, 4.0]}]},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (l0 / ".zarray").write_text(
        json.dumps(
            {
                "shape": list(shape_zyx),
                "chunks": list(chunks_zyx),
                "dtype": "|u1",
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": "/",
                "compressor": None,
                "zarr_format": 2,
            }
        ),
        encoding="utf-8",
    )
    (l2 / ".zarray").write_text(
        json.dumps(
            {
                "shape": list(coarse_shape),
                "chunks": list(coarse_chunks),
                "dtype": "|u1",
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": "/",
                "compressor": None,
                "zarr_format": 2,
            }
        ),
        encoding="utf-8",
    )

    # Synthesize cylindrical scroll volume at level 2
    vol = np.zeros(coarse_shape, dtype=np.uint8)
    zz, yy, xx = np.ogrid[: coarse_shape[0], : coarse_shape[1], : coarse_shape[2]]
    cx, cy = center_xy_coarse
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = (zz >= z_range_coarse[0]) & (zz < z_range_coarse[1]) & (dist2 <= radius_coarse ** 2)
    vol[mask] = 120

    # Write level 2 chunks
    cz, cyc, cxc = coarse_chunks
    for iz in range(coarse_shape[0] // cz):
        for iy in range(coarse_shape[1] // cyc):
            for ix in range(coarse_shape[2] // cxc):
                p = l2 / str(iz) / str(iy) / str(ix)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(
                    np.ascontiguousarray(
                        vol[iz * cz : (iz + 1) * cz, iy * cyc : (iy + 1) * cyc, ix * cxc : (ix + 1) * cxc]
                    ).tobytes()
                )
    return l0


class TestScrollConfig(unittest.TestCase):
    def test_detect_and_estimate_local_zarr(self):
        with tempfile.TemporaryDirectory() as td:
            zarr_grp = Path(td) / "PHerc9999" / "volumes" / "20260101120000-8.640um-1.2m-masked.zarr"
            _write_fake_zarr(zarr_grp, shape_zyx=(257, 129, 129))
            # Pass group root (without /0) to test auto-normalization
            cfg = sc.build_scroll_config(str(zarr_grp), pad_vx=8)
            self.assertEqual(cfg["scroll"], "PHerc9999")
            self.assertEqual(cfg["volume_id"], "20260101120000")
            self.assertEqual(cfg["vol_shape_zyx"], [257, 129, 129])
            self.assertAlmostEqual(cfg["voxel_um"], 8.64, places=3)
            self.assertEqual(cfg["voxel_um_source"], "url_regex")
            self.assertEqual(cfg["geometry"]["geometry_source"], "multiscale_level_2")

            # BBox must be even-aligned and strictly within volume bounds
            bbox = cfg["geometry"]["inference_bbox_zyx"]
            self.assertTrue(all(v % 2 == 0 for v in bbox), f"Non-even bbox: {bbox}")
            self.assertLessEqual(bbox[1], 256)
            self.assertLessEqual(bbox[3], 128)
            self.assertLessEqual(bbox[5], 128)
            # Active Z range ~ [40, 216]
            self.assertGreaterEqual(bbox[0], 24)
            self.assertLessEqual(bbox[0], 44)
            self.assertGreaterEqual(bbox[1], 216)

            # Umbilicus center should be close to (18.5 * 4.03, 14.5 * 4.03) ~= (74.5, 58.4)
            ux, uy = cfg["geometry"]["umbilicus_xy"]
            self.assertAlmostEqual(ux, 18.5 * (129.0 / 32.0), delta=6.0)
            self.assertAlmostEqual(uy, 14.5 * (129.0 / 32.0), delta=6.0)
            self.assertGreater(cfg["geometry"]["foreground_frac"], 0.05)

    def test_cli_overrides_and_seed_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            zarr_grp = Path(td) / "custom_scroll" / "20260102000000-7.91um.zarr"
            _write_fake_zarr(zarr_grp)

            # Create fake seed surfaces & packed npz
            seed_dir = Path(td) / "my_seeds" / "PHerc7777" / "seg_001.tifxyz"
            seed_dir.mkdir(parents=True)
            for fn in ("x.tif", "y.tif", "z.tif"):
                (seed_dir / fn).write_bytes(b"fake")
            ds_root = Path(td) / "datasets"
            pool = ds_root / "v2_data" / "custom_pool"
            pool.mkdir(parents=True)
            (pool / "PHerc7777_00000_00000_00000.npz").write_bytes(b"fake")

            cfg = sc.build_scroll_config(
                str(zarr_grp / "0"),
                scroll="PHerc7777",
                voxel_um=7.5,
                umbilicus_xy=(123.4, 567.8),
                bbox_zyx=[11, 201, 5, 101, 7, 103],
                seed_dirs=[Path(td) / "my_seeds"],
                datasets_root=ds_root,
                skip_coarse_scan=True,
            )
            self.assertEqual(cfg["scroll"], "PHerc7777")
            self.assertAlmostEqual(cfg["voxel_um"], 7.5)
            self.assertEqual(cfg["voxel_um_source"], "cli_override")
            self.assertEqual(cfg["geometry"]["umbilicus_xy"], [123.4, 567.8])
            self.assertEqual(cfg["geometry"]["umbilicus_source"], "cli_override")
            self.assertEqual(cfg["geometry"]["inference_bbox_zyx"], [10, 202, 4, 102, 6, 104])
            self.assertEqual(cfg["seeds"]["n_seed_tifxyz"], 1)
            self.assertEqual(len(cfg["seeds"]["packed_npz_pools"]), 1)
            self.assertTrue(cfg["seeds"]["has_any_gt_or_seeds"])


if __name__ == "__main__":
    unittest.main()
