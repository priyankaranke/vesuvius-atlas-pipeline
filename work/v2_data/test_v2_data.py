#!/usr/bin/env python3
"""Unit tests for work/v2_data harvesting, ignore_mask safety, and SurfaceModel-v2 schema parity."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from v2_data.harvest_external_gt import (
    _rasterize_external_one,
    compute_unlabeled_ignore_mask_src,
    draw_grid_in_box,
)


def _make_plane_grid(x_const: float, step: float, lo: float = 0.0, hi: float = 224.0) -> np.ndarray:
    coords = np.arange(lo, hi + 1e-3, step, dtype=np.float32)
    yy, zz = np.meshgrid(coords, coords, indexing="ij")
    xx = np.full_like(yy, float(x_const))
    return np.stack([xx, yy, zz], axis=-1)


def test_draw_grid_in_box_adaptive_spacings():
    box_lo = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    box_hi = np.array([128.0, 128.0, 128.0], dtype=np.float32)
    for step, sub, jump in [(2.0, 3, 6.0), (4.0, 6, 14.0), (5.0, 7, 20.0), (20.0, 24, 55.0)]:
        g = _make_plane_grid(64.0, step=step, lo=-20.0, hi=148.0)
        pts, nrm = draw_grid_in_box(g, None, box_lo, box_hi, sub=sub, jump=jump)
        assert len(pts) > 5000, f"Too few points ({len(pts)}) for step={step}"
        assert np.allclose(pts[:, 0], 64.0, atol=1e-3)
        assert np.all((pts >= box_lo) & (pts < box_hi))
        # Normal should point along +/- X
        assert float(np.abs(nrm[:, 0]).mean()) > 0.99


def test_ignore_mask_protects_labeled_and_masks_unlabeled_wraps():
    # 224^3 synthetic CT:
    # - Labeled sheet at x = 112 (core x = 64), CT=150
    # - Unlabeled bright neighboring wrap at x = 132 (core x = 84), CT=160
    # - Unlabeled faint wrap at x = 90 (core x = 42), CT=65, stage1_band=120 (>38)
    # - True dark air elsewhere, CT=20, stage1_band=0
    ct = np.full((224, 224, 224), 20, dtype=np.uint8)
    band = np.zeros((224, 224, 224), dtype=np.uint8)

    ct[:, :, 110:115] = 150
    band[:, :, 110:115] = 220

    ct[:, :, 130:135] = 160       # Unlabeled bright sheet
    ct[:, :, 88:93] = 65          # Unlabeled faint sheet
    band[:, :, 88:93] = 120       # Caught by stage1_band

    # Labeled points only at x=112
    yy, zz = np.meshgrid(np.arange(0, 224, 1.0), np.arange(0, 224, 1.0), indexing="ij")
    pts_src_zyx = np.stack([zz.ravel(), yy.ravel(), np.full(yy.size, 112.0)], axis=1).astype(np.float32)

    ign = compute_unlabeled_ignore_mask_src(ct, pts_src_zyx, stage1_band_src=band, ct_papyrus_thr=92.0)

    # 1. Labeled sheet +-4 vx must NEVER be ignored
    assert ign[:, :, 109:116].sum() == 0, "Labeled sheet band was erroneously masked!"
    # 2. Unlabeled bright wrap MUST be 100% ignored
    assert float(ign[:, :, 130:135].mean()) == 1.0, "Unlabeled bright wrap was not masked!"
    # 3. Unlabeled faint wrap caught by stage1_band MUST be 100% ignored
    assert float(ign[:, :, 88:93].mean()) == 1.0, "Unlabeled faint stage1 wrap was not masked!"
    # 4. Distant dark air (x=20..60) must remain supervised (ignore=0)
    assert float(ign[:, :, 20:60].mean()) == 0.0, "Dark air background was erroneously masked!"


def test_rasterize_external_one_schema_and_dataset_compat():
    from surface_model.train import SurfaceModelDataset

    ct = np.full((224, 224, 224), 20, dtype=np.uint8)
    band = np.zeros((224, 224, 224), dtype=np.uint8)
    # Two labeled sheets at core x=50 (src x=98) and core x=70 (src x=118)
    ct[:, :, 96:101] = 145
    ct[:, :, 116:121] = 145
    # One unlabeled sheet at core x=100 (src x=148)
    ct[:, :, 146:151] = 155
    band[:, :, 146:151] = 200

    low_xyz = [1000, 2000, 3000]
    box_lo = np.array(low_xyz, dtype=np.float32) - 48.0
    box_hi = np.array(low_xyz, dtype=np.float32) + 176.0

    g1 = _make_plane_grid(1050.0, step=4.0, lo=box_lo[1], hi=box_hi[1])
    g1[:, :, 2] = np.linspace(box_lo[2], box_hi[2], g1.shape[1])[None, :]
    g2 = _make_plane_grid(1070.0, step=4.0, lo=box_lo[1], hi=box_hi[1])
    g2[:, :, 2] = np.linspace(box_lo[2], box_hi[2], g2.shape[1])[None, :]

    p1, n1 = draw_grid_in_box(g1, None, box_lo, box_hi, sub=6, jump=14.0)
    p2, n2 = draw_grid_in_box(g2, None, box_lo, box_hi, sub=6, jump=14.0)

    with tempfile.TemporaryDirectory() as td:
        out_npz = Path(td) / "PHerc0211_01000_02000_03000.npz"
        status, sc, ks, igf = _rasterize_external_one(
            (
                str(out_npz),
                "PHerc0211",
                low_xyz,
                ct,
                band,
                [p1, p2],
                [n1, n2],
                "coh_gold_pherc0211",
                1.0,
                2,
                92.0,
                58.0,
            )
        )
        assert status == "ok", f"Unexpected status: {status}"
        assert sc == "PHerc0211" and ks == 2 and igf > 0.02

        with np.load(out_npz, allow_pickle=False) as d:
            for k in (
                "ct_src",
                "target",
                "surface",
                "code",
                "normal",
                "curv",
                "inst_id",
                "adj_pairs",
                "ignore_mask",
                "ignore_mask_src",
                "pts_zyx_f16",
                "pts_nrm_i8",
                "pts_sid_u8",
                "source_tag",
                "sample_weight",
            ):
                assert k in d, f"Missing key {k}"
            # Verify unlabeled sheet at core x=100 has ignore_mask==1 and code==0
            assert float(d["ignore_mask"][:, :, 98:103].mean()) == 1.0
            assert int(d["code"][:, :, 98:103].sum()) == 0
            # Verify labeled sheets at x=50, 70 have code>0 and ignore_mask==0
            assert float(d["ignore_mask"][:, :, 50].mean()) == 0.0
            assert int((d["code"][:, :, 50] > 0).sum()) > 500

        # Verify SurfaceModelDataset loads it cleanly (both eval & augment mode!)
        ds_eval = SurfaceModelDataset([out_npz], augment=False)
        item = ds_eval[0]
        assert item[0].shape == (128, 128, 128)
        ds_aug = SurfaceModelDataset([out_npz], augment=True, p_compress=0.5)
        item_a = ds_aug[0]
        assert item_a[0].shape == (128, 128, 128)


if __name__ == "__main__":
    test_draw_grid_in_box_adaptive_spacings()
    test_ignore_mask_protects_labeled_and_masks_unlabeled_wraps()
    test_rasterize_external_one_schema_and_dataset_compat()
    print("ALL 3 v2_data UNIT TESTS PASSED!")
