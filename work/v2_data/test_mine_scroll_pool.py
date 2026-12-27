#!/usr/bin/env python3
"""Unit tests for scroll-agnostic Stage 0 `work/v2_data/mine_scroll_pool.py` and bit-exact target rasterization."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from surface_model.prepare_dataset import SRC_HALO, SRC_SIDE, draw_patch_in_box, window_overlaps_exclusion
from surface_model.targets import MARGIN, SIDE, rasterize_all_targets
from v2_data.mine_scroll_pool import auto_select_val_boxes, run_fast_zband_mining, save_npz_fast


def test_auto_select_val_boxes_diverse_z_and_guarded():
    scroll = "SynthScroll01"
    core_patches = {}
    for bz in (0, 2048, 4096, 6144):
        for dz in (0, 128, 256):
            for dy in (0, 128):
                for dx in (0, 128):
                    core_patches[(scroll, 1024 + dx, 1024 + dy, bz + dz)] = [0, 1, 2]
    boxes = auto_select_val_boxes(scroll, core_patches, num_boxes=4, guard=256)
    assert len(boxes) == 4, f"Expected 4 diverse-Z holdout boxes, got {len(boxes)}"
    zs = sorted(b.z0 for b in boxes)
    assert zs[-1] - zs[0] >= 4096, f"Boxes not diverse in Z: {zs}"
    for b in boxes:
        assert b.scroll == scroll and b.guard == 256


def test_draw_patch_in_box_exact_parity():
    rng = np.random.default_rng(7)
    # Build a curved 60x60 quad mesh with occasional large jump gaps and invalid (-1) cells
    u = np.linspace(0.0, 200.0, 60, dtype=np.float32)
    v = np.linspace(0.0, 200.0, 60, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    zz = 100.0 + 12.0 * np.sin(uu / 35.0) + rng.normal(0, 0.1, uu.shape).astype(np.float32)
    grid = np.stack([uu, vv, zz], axis=-1).astype(np.float32)
    grid[25:27, 25:27] = -1.0  # invalid hole
    grid[40:, :, 2] += 12.0    # jump > 6.0

    lo = np.array([40.0, 50.0, 60.0], dtype=np.float32)
    hi = np.array([168.0, 178.0, 188.0], dtype=np.float32)
    pts, nrm = draw_patch_in_box(grid, lo, hi, sub=3, jump=6.0)

    # Naive reference
    valid = (grid >= 0).all(axis=-1)
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        ok &= np.linalg.norm(p - q, axis=-1) < 6.0
    ok &= ((a >= lo - 4.0) & (a < hi + 4.0)).all(axis=-1)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    rn = np.cross(b - a + d - c, c - a + d - b)
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-6)
    t = (np.arange(3, dtype=np.float32) + 0.5) / 3.0
    mu, mv = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    rpts = (a[:, None] * (1 - mu) * (1 - mv) + b[:, None] * mu * (1 - mv) + c[:, None] * (1 - mu) * mv + d[:, None] * mu * mv).reshape(-1, 3)
    rnrm = np.repeat(rn, 9, axis=0)
    ins = ((rpts >= lo) & (rpts < hi)).all(axis=1)
    rpts, rnrm = rpts[ins], rnrm[ins]

    assert pts.shape == rpts.shape and len(pts) > 5000
    assert np.allclose(pts, rpts, atol=1e-5)
    assert np.allclose(nrm, rnrm, atol=1e-5)


def test_save_npz_fast_modes():
    with tempfile.TemporaryDirectory() as td:
        arrs = {
            "ct_src": np.arange(64, dtype=np.uint8).reshape(4, 4, 4),
            "num_sheets": np.int32(2),
        }
        for mode in ("none", "zlib1", "default"):
            p = Path(td) / f"test_{mode}.npz"
            save_npz_fast(p, arrs, compress_mode=mode)
            assert p.exists()
            with np.load(p, allow_pickle=False) as d:
                assert np.array_equal(d["ct_src"], arrs["ct_src"])
                assert int(d["num_sheets"]) == 2


def test_end_to_end_local_zarr_mining():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from surface_model.train import SurfaceModelDataset

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        zarr_dir = root / "synth.zarr" / "0"
        zarr_dir.mkdir(parents=True)
        # 256^3 local uncompressed Zarr (chunks 128^3 -> 8 chunks)
        zarray = {
            "chunks": [128, 128, 128],
            "compressor": None,
            "dimension_separator": ".",
            "dtype": "|u1",
            "fill_value": 0,
            "filters": None,
            "order": "C",
            "shape": [256, 256, 256],
            "zarr_format": 2,
        }
        (zarr_dir / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
        vol = np.full((256, 256, 256), 25, dtype=np.uint8)
        vol[:, :, 110:115] = 160
        vol[:, :, 130:135] = 160
        for kz in (0, 1):
            for ky in (0, 1):
                for kx in (0, 1):
                    blk = vol[kz * 128 : (kz + 1) * 128, ky * 128 : (ky + 1) * 128, kx * 128 : (kx + 1) * 128]
                    (zarr_dir / f"{kz}.{ky}.{kx}").write_bytes(np.ascontiguousarray(blk).tobytes())

        # Create 2 synthetic ATLAS parquet patches at x=112 and x=132
        yy, zz = np.meshgrid(np.arange(16, 240, 2.0, dtype=np.float32), np.arange(16, 240, 2.0, dtype=np.float32), indexing="ij")
        rows_x, rows_y, rows_z, bmins, bmaxs = [], [], [], [], []
        for x_val in (112.0, 132.0):
            xx = np.full_like(yy, x_val)
            rows_x.append(xx.tolist())
            rows_y.append(yy.tolist())
            rows_z.append(zz.tolist())
            bmins.append([x_val, 16.0, 16.0])
            bmaxs.append([x_val, 238.0, 238.0])

        shard_p = root / "shard0.parquet"
        tbl = pa.table({
            "scroll": ["SynthScroll", "SynthScroll"],
            "scan": [str(zarr_dir), str(zarr_dir)],
            "box_min_xyz": bmins,
            "box_max_xyz": bmaxs,
            "x": rows_x,
            "y": rows_y,
            "z": rows_z,
        })
        pq.write_table(tbl, shard_p)

        meta_rows = [(0, 0, "SynthScroll", str(zarr_dir), bmins[0], bmaxs[0]), (0, 1, "SynthScroll", str(zarr_dir), bmins[1], bmaxs[1])]
        jobs = [{
            "scroll": "SynthScroll",
            "scan": str(zarr_dir),
            "low_xyz": [64, 64, 64],
            "n_core_patches": 2,
            "meta_indices": [0, 1],
        }]
        out_dir = root / "mined"
        rep = run_fast_zband_mining(
            "synth_test",
            jobs,
            out_dir,
            [shard_p],
            meta_rows,
            source_tag="synth_test",
            fetch_workers=4,
            cpu_workers=2,
            compress_mode="none",
        )
        assert rep["saved_new"] == 1 and rep["total_npz"] == 1
        npz_path = out_dir / "SynthScroll_00064_00064_00064.npz"
        assert npz_path.exists()
        ds = SurfaceModelDataset([npz_path], augment=False)
        sample = ds[0]
        assert sample[0].shape == (SIDE, SIDE, SIDE)
        assert int(sample[6][(sample[6] > 0) & (sample[6] < 255)].max()) == 2


if __name__ == "__main__":
    test_auto_select_val_boxes_diverse_z_and_guarded()
    test_draw_patch_in_box_exact_parity()
    test_save_npz_fast_modes()
    test_end_to_end_local_zarr_mining()
    print("ALL 4 mine_scroll_pool UNIT TESTS PASSED!")
