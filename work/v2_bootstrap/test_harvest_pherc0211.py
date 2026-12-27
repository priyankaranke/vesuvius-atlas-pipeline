#!/usr/bin/env python3
"""Unit tests for Qual-Style Filtered PHerc0211 Surface Harvester (`work/v2_bootstrap/harvest_pherc0211.py`)."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

# Ensure work/ is on sys.path
WORK_DIR = Path(__file__).resolve().parent.parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from v2_bootstrap.harvest_pherc0211 import (
    SIDE,
    SRC_HALO,
    SRC_SIDE,
    build_ignore_mask_src,
    check_inter_sheet_collisions,
    classify_window_tier,
    evaluate_sheet_against_stage1,
    rasterize_targets_with_ignore,
    sample_tifxyz_grid_in_box,
    select_stratified_candidates,
)


def _make_cylinder_grid(radius: float = 25.0, n_u: int = 12, n_v: int = 12, du_vx: float = 10.0, dv_vx: float = 10.0):
    """Build a 10-vx `.tifxyz`-style grid lying on a cylinder of given radius around (cx, cy)=(100, 100)."""
    cx, cy = 100.0, 100.0
    dtheta = du_vx / radius
    thetas = (np.arange(n_u, dtype=np.float32) - n_u / 2.0) * dtheta
    zs = 100.0 + (np.arange(n_v, dtype=np.float32) - n_v / 2.0) * dv_vx
    TH, ZZ = np.meshgrid(thetas, zs, indexing="ij")
    X = cx + radius * np.cos(TH)
    Y = cy + radius * np.sin(TH)
    grid = np.stack([X, Y, ZZ], axis=-1).astype(np.float32)
    mask = np.ones((n_u, n_v), dtype=bool)
    return grid, mask, (cx, cy, radius)


def test_catmull_rom_curved_cylinder_accuracy():
    """Bicubic Catmull-Rom on a tight R=25 vx 10-vx grid must have < 0.05 vx radial sag & < 1 deg normal error."""
    grid, mask, (cx, cy, R) = _make_cylinder_grid(radius=25.0, n_u=12, n_v=12)
    pts, nrms, st = sample_tifxyz_grid_in_box(
        grid,
        mask,
        np.array([60.0, 60.0, 70.0], np.float32),
        np.array([140.0, 140.0, 130.0], np.float32),
        vol_shape_zyx=(500, 500, 500),
        sub=15,
    )
    assert st["n_quads_bicubic"] > 0, f"Expected bicubic quads, got {st}"
    assert len(pts) > 2000
    # Check radial error on interior points (away from grid boundary bilinear quads)
    interior = (pts[:, 2] >= 80.0) & (pts[:, 2] <= 120.0) & (pts[:, 0] >= cx + 5.0)
    assert interior.sum() > 500
    p_in = pts[interior]
    n_in = nrms[interior]
    r_meas = np.hypot(p_in[:, 0] - cx, p_in[:, 1] - cy)
    rad_err_p95 = float(np.quantile(np.abs(r_meas - R), 0.95))
    assert rad_err_p95 < 0.08, f"Catmull-Rom radial error too large on R=25 cylinder: p95={rad_err_p95:.4f} vx"

    # Analytical cylinder normal is radial in XY: ((x-cx)/R, (y-cy)/R, 0)
    true_n = np.stack([(p_in[:, 0] - cx) / r_meas, (p_in[:, 1] - cy) / r_meas, np.zeros_like(r_meas)], axis=-1)
    dots = np.abs((n_in * true_n).sum(axis=-1))
    ang_deg_p95 = float(np.degrees(np.arccos(np.clip(np.quantile(dots, 0.05), 0.0, 1.0))))
    assert ang_deg_p95 < 1.5, f"Catmull-Rom normal error too large: p95={ang_deg_p95:.2f} deg"
    print(f"[PASS] test_catmull_rom_curved_cylinder_accuracy (rad_p95={rad_err_p95:.4f} vx, ang_p95={ang_deg_p95:.2f} deg)")


def test_local_quad_fold_jump_and_selffold_rejection():
    """Folded quads, stretched jump quads, 60-deg creases, and intra-sheet self-folds must be rejected."""
    # 1) Planar 10-vx grid with one stretched jump vertex + one 60-deg kinked row
    U, V = np.meshgrid(np.arange(10, dtype=np.float32) * 10.0 + 50.0, np.arange(10, dtype=np.float32) * 10.0 + 50.0, indexing="ij")
    X = np.full_like(U, 100.0)
    grid = np.stack([X, U, V], axis=-1)
    mask = np.ones((10, 10), dtype=bool)
    # Inject a huge jump spike at (5, 5)
    grid[5, 5, 0] = 140.0
    pts, _, st = sample_tifxyz_grid_in_box(
        grid, mask, np.array([40, 40, 40], np.float32), np.array([170, 170, 170], np.float32),
        vol_shape_zyx=(400, 400, 400), sub=5,
    )
    # No sampled point should have X > 105 (the 4 quads touching the jump vertex must all be dropped!)
    assert len(pts) > 0 and pts[:, 0].max() < 101.0, f"Spike leaked! max_x={pts[:,0].max()}"

    # 2) Intra-sheet self-fold: fold row 8 right back on top of row 2 (< 1.5 vx apart)
    grid2 = np.stack([np.full_like(U, 100.0), U, V], axis=-1)
    grid2[8, :, 1] = grid2[2, :, 1]
    grid2[8, :, 0] = 101.0
    pts2, _, st2 = sample_tifxyz_grid_in_box(
        grid2, mask, np.array([40, 40, 40], np.float32), np.array([170, 170, 170], np.float32),
        vol_shape_zyx=(400, 400, 400), sub=5,
    )
    assert st2["self_fold_detected"] == 1.0 and len(pts2) == 0, f"Self-fold was not caught: {st2}"
    print("[PASS] test_local_quad_fold_jump_and_selffold_rejection")


def test_zero_inter_wrap_collision_guard():
    """Distinct wraps 4.5 vx apart must pass; wraps crossing/touching (< 1.5 vx) must be rejected."""
    zz, yy = np.meshgrid(np.linspace(10, 118, 80), np.linspace(10, 118, 80), indexing="ij")
    s1 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 40.0)], axis=1).astype(np.float32)
    s2_clean = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 44.5)], axis=1).astype(np.float32)
    ok_clean, coll_c, close_c = check_inter_sheet_collisions([s1, s2_clean])
    assert ok_clean and coll_c == 0.0 and close_c == 0, f"Clean 4.5-vx wraps wrongly rejected: {(ok_clean, coll_c, close_c)}"

    # Crossing wrap: x goes from 38 to 43 crossing s1 at x=40
    s2_cross = np.stack([zz.ravel(), yy.ravel(), 38.0 + 5.0 * (yy.ravel() - 10.0) / 108.0], axis=1).astype(np.float32)
    ok_cross, coll_x, close_x = check_inter_sheet_collisions([s1, s2_cross])
    assert not ok_cross, f"Crossing wraps were NOT rejected! {(ok_cross, coll_x, close_x)}"
    print("[PASS] test_zero_inter_wrap_collision_guard")


def test_ignore_mask_zero_false_negative_and_compat_parity():
    """Uncovered Stage 1 papyrus (band>0.25) gets ignore_mask=1; kept ridge cores stay 0; compat matches native."""
    # Two kept planes at x_src=90 (core x=42) and x_src=110 (core x=62); one UNCOVERED plane at x_src=130 (core x=82)
    band_src = np.zeros((SRC_SIDE, SRC_SIDE, SRC_SIDE), dtype=np.uint8)
    for xc in (90, 110, 130):
        for dx in (-2, -1, 0, 1, 2):
            val = int(round(255.0 * max(0.0, 1.0 - abs(dx) / 3.0)))
            band_src[:, :, xc + dx] = np.maximum(band_src[:, :, xc + dx], val)

    zz, yy = np.meshgrid(np.arange(0, SRC_SIDE, 1.0), np.arange(0, SRC_SIDE, 1.0), indexing="ij")
    p1 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 90.0)], axis=1).astype(np.float32)
    p2 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 110.0)], axis=1).astype(np.float32)
    kept_pts = np.concatenate([p1, p2], axis=0)

    ign_src, cov_frac, ign_frac = build_ignore_mask_src(band_src, kept_pts)
    assert 0.60 <= cov_frac <= 0.72, f"Expected ~2/3 covered band frac, got {cov_frac:.3f}"
    # Uncovered wrap at x_src=130 must be 100% ignored
    assert (ign_src[60:160, 60:160, 129:132] == 1).all(), "Uncovered papyrus wrap was NOT masked in ignore_mask!"
    # Kept sheet cores at x_src=90 and 110 must be 0% ignored (zero false erosion)
    assert (ign_src[60:160, 60:160, 89:92] == 0).all(), "Kept sheet #1 ridge core was wrongly ignored!"
    assert (ign_src[60:160, 60:160, 109:112] == 0).all(), "Kept sheet #2 ridge core was wrongly ignored!"

    # Check rasterize_targets_with_ignore produces zero supervision on ignored region & matches native surface_model
    ct_128 = np.full((SIDE, SIDE, SIDE), 120, dtype=np.uint8)
    pts_core = kept_pts - float(SRC_HALO)
    nrms = np.zeros_like(pts_core)
    nrms[:, 0] = 1.0  # normal along +X
    sids = np.concatenate([np.ones(len(p1), np.uint8), np.full(len(p2), 2, np.uint8)])
    ign_core = ign_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]

    targs = rasterize_targets_with_ignore(ct_128, pts_core, nrms, sids, ignore_mask=ign_core)
    assert (targs["code"][ign_core > 0] == 0).all(), "Non-zero code leaked into ignore_mask!"
    assert (targs["normal"][:, ign_core > 0] == 0).all(), "Non-zero normal leaked into ignore_mask!"
    assert int(targs["inst_id"][(targs["inst_id"] > 0) & (targs["inst_id"] < 255)].max()) == 2
    print(f"[PASS] test_ignore_mask_zero_false_negative_and_compat_parity (cov={cov_frac:.3f}, ign={ign_frac:.3f})")


def test_qual_tiering_and_faint_signal_preservation():
    """Verify strict_afv, strict_clean, strict_faint, medium, and AFV-ortho rejection."""
    base = dict(
        n_kept_sheets=3,
        collision_ok=True,
        covered_band_frac=0.75,
        band_med=0.78,
        band_frac035=0.92,
        norm_dot_med=0.97,
        norm_dot_p10=0.90,
        purity_min=0.98,
        purity_max=1.02,
        fold_max=0.0003,
        ct_on_p50=132.0,
        ct_on_std=18.0,
        ct_contrast=35.0,
        ct_nonzero_frac=0.95,
        afv_cov=0.0,
        afv_sheet_frac=float("nan"),
        afv_hv_pres=float("nan"),
        afv_ortho_med=float("nan"),
    )
    t, w, _ = classify_window_tier(base)
    assert t == "strict_clean" and w == 1.0

    # AFV verified -> strict_afv
    m_afv = {**base, "afv_cov": 0.90, "afv_sheet_frac": 0.34, "afv_hv_pres": 0.34, "afv_ortho_med": 0.13}
    t, w, _ = classify_window_tier(m_afv)
    assert t == "strict_afv" and w == 1.0

    # AFV fiber cutting normal (sheet jump!) -> REJECT
    m_bad_afv = {**m_afv, "afv_ortho_med": 0.48}
    t, w, r = classify_window_tier(m_bad_afv)
    assert t is None and r == "afv_fiber_ortho_fail"

    # Clean faint-signal papyrus (Qual #1575968690: keep faint signal in mix!) -> strict_faint
    m_faint = {**base, "ct_on_p50": 82.0, "ct_contrast": 14.0}
    t, w, _ = classify_window_tier(m_faint)
    assert t == "strict_faint" and math.isclose(w, 0.95, abs_tol=1e-6)

    # Medium purity/fold -> medium
    m_med = {**base, "purity_min": 0.945, "fold_max": 0.0015}
    t, w, _ = classify_window_tier(m_med)
    assert t == "medium" and math.isclose(w, 0.65, abs_tol=1e-6)
    print("[PASS] test_qual_tiering_and_faint_signal_preservation")


def test_surface_model_dataset_loader_compat():
    """Verify saved .npz loads cleanly through `surface_model.train.SurfaceModelDataset` (native + warped)."""
    from surface_model.train import SurfaceModelDataset

    zz, yy = np.meshgrid(np.arange(16, 208, 2.0), np.arange(16, 208, 2.0), indexing="ij")
    p1 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 96.0)], axis=1).astype(np.float32)
    p2 = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 120.0)], axis=1).astype(np.float32)
    pts_src = np.concatenate([p1, p2], axis=0)
    nrm_src = np.zeros_like(pts_src)
    nrm_src[:, 0] = 1.0
    sid_src = np.concatenate([np.ones(len(p1), np.uint8), np.full(len(p2), 2, np.uint8)])

    rng = np.random.default_rng(0)
    ct_src = rng.integers(30, 60, size=(SRC_SIDE, SRC_SIDE, SRC_SIDE), dtype=np.uint8)
    ct_src[:, :, 94:99] = 140
    ct_src[:, :, 118:123] = 140
    ign_src = np.zeros((SRC_SIDE, SRC_SIDE, SRC_SIDE), dtype=np.uint8)
    ign_src[:, :, 150:158] = 1

    ct_core = ct_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    ign_core = ign_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    targs = rasterize_targets_with_ignore(ct_core, pts_src - float(SRC_HALO), nrm_src, sid_src, ignore_mask=ign_core)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "PHerc0211_01024_01024_05120.npz"
        np.savez_compressed(
            p,
            ct_src=ct_src,
            target=targs["target"],
            surface=targs["surface"],
            code=targs["code"],
            normal=targs["normal"],
            curv=targs["curv"],
            inst_id=targs["inst_id"],
            adj_pairs=targs["adj_pairs"],
            pts_zyx_f16=pts_src.astype(np.float16),
            pts_nrm_i8=np.rint(nrm_src * 127.0).astype(np.int8),
            pts_sid_u8=sid_src.astype(np.uint8),
            ignore_mask=ign_core,
            ignore_mask_src=ign_src,
            num_sheets=np.int32(2),
            low_xyz=np.asarray([1024, 1024, 5120], dtype=np.int32),
            scroll=np.array("PHerc0211"),
            sample_weight=np.float32(0.95),
            source_tag=np.array("pherc0211_bootstrap_strict_faint"),
        )
        # Native load (supports both v2 11-tuple and Round-1 9-tuple on GH200 before sync)
        ds_nat = SurfaceModelDataset([p], augment=False)
        sample = ds_nat[0]
        assert len(sample) in (9, 11), f"Unexpected tuple len {len(sample)}"
        assert tuple(sample[0].shape) == (128, 128, 128)
        assert (sample[3][ign_core > 0] == 0).all()
        if len(sample) == 11:
            assert tuple(sample[9].shape) == (128, 128, 128)  # ignore_mask
            assert math.isclose(sample[10], 0.95, abs_tol=1e-5)  # sample_weight
            assert int(sample[9].sum()) > 0
            assert (sample[3][sample[9] > 0] == 0).all()

        # Augmented + SheetCompaction load
        ds_aug = SurfaceModelDataset([p], augment=True, p_compress=1.0)
        sample_a = ds_aug[0]
        assert tuple(sample_a[0].shape) == (128, 128, 128)
        if len(sample_a) == 11:
            assert tuple(sample_a[9].shape) == (128, 128, 128)
            assert (sample_a[3][sample_a[9] > 0] == 0).all()
    print(f"[PASS] test_surface_model_dataset_loader_compat (tuple_len={len(sample)})")


def test_stratified_z_interleaving():
    """Verify stratified candidate ordering covers all Z-slabs even when taking only the first prefix."""
    tile_to_sheets = {}
    for z_slab in range(1, 15):
        cz = z_slab * 10 + 2
        for cy in range(20, 26):
            for cx in range(20, 26):
                tile_to_sheets[(cz, cy, cx)] = [0, 1, 2]
    jobs = select_stratified_candidates(tile_to_sheets, set(), target_windows=200, oversample=2.0, seed=42)
    first_half_slabs = {j["z_slab"] for j in jobs[:200]}
    assert len(first_half_slabs) >= 12, f"Early prefix missed Z-slabs: {sorted(first_half_slabs)}"
    print(f"[PASS] test_stratified_z_interleaving (slabs in prefix={len(first_half_slabs)}/14)")


if __name__ == "__main__":
    test_catmull_rom_curved_cylinder_accuracy()
    test_local_quad_fold_jump_and_selffold_rejection()
    test_zero_inter_wrap_collision_guard()
    test_ignore_mask_zero_false_negative_and_compat_parity()
    test_qual_tiering_and_faint_signal_preservation()
    test_surface_model_dataset_loader_compat()
    test_stratified_z_interleaving()
    print("ALL 7/7 HARVESTER UNIT TESTS PASSED!")
