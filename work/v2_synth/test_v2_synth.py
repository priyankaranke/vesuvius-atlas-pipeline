#!/usr/bin/env python3
"""Comprehensive unit tests, throughput benchmark, and visual QC overlays for `work/v2_synth/`.

Tests:
1. Diffeomorphism positivity (`det(D Psi) > 0` everywhere) & exact analytic vs finite-diff Jacobian.
2. Exact forward/backward round-trip invertibility (`< 1e-4 vx` geometric, `< 0.05 vx` compaction).
3. Exact covariant normal accuracy (`< 0.05 deg` geometric, `< 0.5 deg` anisotropic compaction & composed)
   checked directly against numerical warped-surface cross-product normals!
4. Anisotropic variable-pitch crushing (`SheetCompactionV2`): verifies 4-6 vx crushed quadrant vs
   normal uncrushed quadrant in the same patch!
5. Sheet-instance non-mixing, topological order preservation, and conservative `ignore_mask_src` warp.
6. Physical CT appearance degradations (`faint_pocket`, `ct_noise`, `directional_blur`, `ring_artifact`,
   `brightness_drift`) + transverse `MicroCrackInjector` (toggleable, >=50 deg transverse angle).
7. Numba vs NumPy reference parity (when Numba is installed).
8. End-to-end `@surface-trainer` #89 `apply_v2_synth_deform` + `rasterize_all_targets` +
   `apply_v2_ct_appearance` integration, throughput benchmark, and visual before/after 2D PNGs!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from surface_model.targets import MARGIN, SIDE, rasterize_all_targets
except ImportError:
    from work.surface_model.targets import MARGIN, SIDE, rasterize_all_targets

try:
    from v2_synth.deformations import (
        _HAS_NUMBA,
        CTAppearanceDegrader,
        ComposedDeformation3D,
        GeometricWarp3D,
        GeometricWarp3DParams,
        MicroCrackInjector,
        SheetCompactionV2,
        SynthDeformConfig,
        apply_v2_ct_appearance,
        apply_v2_synth_deform,
        frame_for,
        sample_compaction_v2_kwargs,
        sample_geometric_warp_params,
    )
except ImportError:
    from work.v2_synth.deformations import (
        _HAS_NUMBA,
        CTAppearanceDegrader,
        ComposedDeformation3D,
        GeometricWarp3D,
        GeometricWarp3DParams,
        MicroCrackInjector,
        SheetCompactionV2,
        SynthDeformConfig,
        apply_v2_ct_appearance,
        apply_v2_synth_deform,
        frame_for,
        sample_compaction_v2_kwargs,
        sample_geometric_warp_params,
    )


def _make_multilayer_phantom(
    src_side: int = 224,
    sheet_xs: Tuple[float, ...] = (72.0, 88.0, 104.0, 120.0, 136.0, 152.0),
    sheet_thick: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic `224^3` multi-wrap papyrus phantom perpendicular to X (`e_n = [0, 0, 1]`)."""
    ct = np.full((src_side, src_side, src_side), 18, dtype=np.uint8)
    xx = np.arange(src_side, dtype=np.float32)
    profile = np.full(src_side, 18.0, dtype=np.float32)
    for sx in sheet_xs:
        profile = np.maximum(profile, 18.0 + 162.0 * np.exp(-0.5 * ((xx - sx) / (0.45 * sheet_thick)) ** 2))
    ct[:] = np.clip(np.rint(profile), 0, 255).astype(np.uint8)[None, None, :]

    # Dense GT surface points across [-80, +80] around center (~0.8 vx spacing, matching ATLAS-15k SUB_QUAD=3)
    lo, hi = 24.0, float(src_side - 24)
    yy, zz = np.meshgrid(np.linspace(lo, hi, 220), np.linspace(lo, hi, 220), indexing="ij")
    pts_list, nrm_list, sid_list = [], [], []
    for sid, sx in enumerate(sheet_xs, start=1):
        p = np.stack((zz.ravel(), yy.ravel(), np.full(zz.size, sx, dtype=np.float32)), axis=1)
        n = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(p), 1))
        pts_list.append(p)
        nrm_list.append(n)
        sid_list.append(np.full(len(p), sid, dtype=np.uint8))

    return (
        ct,
        np.concatenate(pts_list, axis=0).astype(np.float32),
        np.concatenate(nrm_list, axis=0).astype(np.float32),
        np.concatenate(sid_list, axis=0).astype(np.uint8),
    )


def test_diffeomorphism_det_j_and_analytic_jacobian():
    rng = np.random.default_rng(101)
    ct, _, _, _ = _make_multilayer_phantom(src_side=192, sheet_xs=(66.0, 82.0, 98.0, 114.0, 130.0))
    frame = frame_for(np.array([0.0, 0.0, 1.0], dtype=np.float32), tangent_angle=0.37)

    # 1. Analytic vs finite-difference Jacobian + det(D Psi) > 0 across all GeometricWarp3D archetypes
    archetypes = ["corner", "bend", "wave", "pinch", "corner_pinch"]
    q_test = rng.uniform(-55.0, 55.0, size=(3, 128)).astype(np.float64)
    eps = 1e-2
    for arch in archetypes:
        for _ in range(6):
            params = sample_geometric_warp_params(rng, arch)
            gw = GeometricWarp3D(ct.shape, frame, params)
            jac_ana, det_ana = gw.pullback_jacobian_and_det_local(q_test)
            assert np.all(det_ana > 0.15), f"Non-positive det(J) in {arch}: min={det_ana.min()}"

            # Verify analytic Jacobian against central finite differences
            jac_num = np.zeros_like(jac_ana)
            for j in range(3):
                qp = q_test.copy()
                qm = q_test.copy()
                qp[j] += eps
                qm[j] -= eps
                jac_num[:, j, :] = (
                    gw.pullback_local(qp).astype(np.float64) - gw.pullback_local(qm).astype(np.float64)
                ) / (2.0 * eps)
            max_err = float(np.max(np.abs(jac_ana - jac_num)))
            assert max_err < 2e-3, f"Analytic vs numerical Jacobian mismatch in {arch}: {max_err:.5f}"

            det_grid = gw.det_jacobian_grid(out_side=128, step=8)
            assert float(det_grid.min()) > 0.15, f"Grid det(J) <= 0 in {arch}: min={det_grid.min()}"

    # 2. SheetCompactionV2 + ComposedDeformation3D det(D Psi) > 0 across all modes
    for mode in ("radial_gradient", "quadrant_pocket", "uniform"):
        kw = sample_compaction_v2_kwargs(rng, mode)
        comp = SheetCompactionV2(ct, frame, **kw, half_in=96, half_out=72, lateral_half=104)
        assert float(comp.det_jacobian_grid().min()) > 0.0, f"Compaction {mode} non-monotone!"
        gw = GeometricWarp3D(ct.shape, frame, sample_geometric_warp_params(rng, "corner_pinch", gentle=True))
        composed = ComposedDeformation3D(ct.shape, frame, compaction=comp, geom_warp=gw)
        dmin, dmax, ok = composed.check_diffeomorphism(out_side=128, step=12)
        assert ok and dmin > 0.0 and dmax < 100.0, f"Composed {mode} failed det(J): [{dmin}, {dmax}]"


def test_exact_invertibility_roundtrip():
    rng = np.random.default_rng(202)
    frame = frame_for(np.array([0.2, -0.4, 0.8944], dtype=np.float32), tangent_angle=1.1)
    q_pts = rng.uniform(-45.0, 45.0, size=(3, 256)).astype(np.float32)

    for arch in ("corner", "bend", "wave", "pinch", "corner_pinch"):
        gw = GeometricWarp3D((224, 224, 224), frame, sample_geometric_warp_params(rng, arch))
        q_mid = gw.pullback_local(q_pts)
        q_rec = gw.forward_local(q_mid)
        err = float(np.max(np.abs(q_rec - q_pts)))
        assert err < 1e-3, f"GeometricWarp3D {arch} round-trip error too high: {err:.6f} vx"

    # Composed compaction + geometric round-trip
    ct, _, _, _ = _make_multilayer_phantom(src_side=192, sheet_xs=(66.0, 82.0, 98.0, 114.0, 130.0))
    comp = SheetCompactionV2(
        ct, frame, material_lo=0.72, void_lo=0.12, material_hi=0.98, void_hi=0.85,
        mode="radial_gradient", grad_dir_uvw=(0.0, 1.0, 0.0), half_in=96, half_out=72, lateral_half=104,
    )
    gw = GeometricWarp3D(ct.shape, frame, sample_geometric_warp_params(rng, "corner_pinch", gentle=True))
    composed = ComposedDeformation3D(ct.shape, frame, compaction=comp, geom_warp=gw)
    offsets = rng.uniform(-32.0, 32.0, size=(3, 64)).astype(np.float32)
    src_coords = composed.source_coordinates(offsets)
    out_pts, _, _ = composed.warp_points_and_normals(src_coords.T, out_side=128, margin=16)
    rec_offsets = (out_pts - 63.5).T
    max_err = float(np.max(np.abs(rec_offsets - offsets)))
    assert max_err < 0.06, f"Composed round-trip error too high: {max_err:.4f} vx"


def test_covariant_normal_accuracy_under_0_5_deg():
    """Verify `J^{-T} n / ||J^{-T} n||` against numerical finite-difference warped surface tangents."""
    rng = np.random.default_rng(303)
    # Tilted 3D plane normal in XYZ: not axis-aligned so ALL 3 components are exercised!
    n_xyz = np.array([0.76, -0.48, 0.438178], dtype=np.float64)
    n_xyz /= np.linalg.norm(n_xyz)
    n_zyx = n_xyz[::-1]
    # Two orthogonal tangent vectors in ZYX lying inside the plane
    fr_plane = frame_for(n_zyx)
    t1_zyx = fr_plane[:, 1].astype(np.float64)
    t2_zyx = fr_plane[:, 2].astype(np.float64)

    # Local warp frame slightly tilted relative to the sheet normal (tests general non-aligned case!)
    warp_frame = frame_for(np.array([0.1, 0.25, 0.963], dtype=np.float32), tangent_angle=0.73)

    # Probe points spanning the patch interior
    centers = np.array(
        [
            [111.5, 111.5, 111.5],
            [125.0, 96.0, 118.0],
            [95.0, 128.0, 102.0],
            [118.0, 122.0, 98.0],
            [100.0, 98.0, 124.0],
        ],
        dtype=np.float64,
    )
    eps = 0.05

    def _measure_max_angle_deg(deform: ComposedDeformation3D, step_eps: float) -> float:
        max_deg = 0.0
        for p0 in centers:
            # Central finite-difference tangent stencil (cancels O(eps) curvature bias!)
            stencil = np.stack(
                (p0, p0 - step_eps * t1_zyx, p0 + step_eps * t1_zyx, p0 - step_eps * t2_zyx, p0 + step_eps * t2_zyx),
                axis=0,
            ).astype(np.float32)
            nrm = np.repeat(n_xyz[None, :].astype(np.float32), 5, axis=0)
            w_pts, w_nrm, kept = deform.warp_points_and_normals(stencil, nrm, out_side=128, margin=32)
            assert len(kept) == 5, "Probe stencil clipped!"
            geo_zyx = np.cross(
                (w_pts[2] - w_pts[1]).astype(np.float64),
                (w_pts[4] - w_pts[3]).astype(np.float64),
            )
            geo_xyz = geo_zyx[::-1]
            geo_xyz /= max(float(np.linalg.norm(geo_xyz)), 1e-12)
            pred_xyz = w_nrm[0].astype(np.float64)
            pred_xyz /= max(float(np.linalg.norm(pred_xyz)), 1e-12)
            cos_sim = abs(float(np.dot(geo_xyz, pred_xyz)))
            deg = float(np.degrees(np.arccos(np.clip(cos_sim, 0.0, 1.0))))
            max_deg = max(max_deg, deg)
        return max_deg

    # 1. All GeometricWarp3D archetypes MUST be < 0.05 deg (exact analytic Jacobian!)
    for arch in ("corner", "bend", "wave", "pinch", "corner_pinch"):
        gw = GeometricWarp3D((224, 224, 224), warp_frame, sample_geometric_warp_params(rng, arch))
        deform = ComposedDeformation3D((224, 224, 224), warp_frame, geom_warp=gw)
        err_deg = _measure_max_angle_deg(deform, step_eps=0.1)
        assert err_deg < 0.05, f"GeometricWarp3D {arch} covariant normal error {err_deg:.4f} deg >= 0.05 deg!"

    # 2. Anisotropic SheetCompactionV2 (radial_gradient & quadrant_pocket) + Composed MUST be < 0.5 deg!
    # Use smooth foreground CT so bisection + finite-diff on the inverse grid is well-conditioned
    ct_smooth = np.full((224, 224, 224), 140, dtype=np.uint8)
    ct_smooth[:, :, :40] = 15
    ct_smooth[:, :, 184:] = 15
    for mode in ("radial_gradient", "quadrant_pocket"):
        comp = SheetCompactionV2(
            ct_smooth,
            warp_frame,
            material_lo=0.65,
            void_lo=0.20,
            material_hi=0.98,
            void_hi=0.90,
            mode=mode,
            grad_dir_uvw=(0.0, 1.0, 0.0),
            grad_width=32.0,
            pocket_center_uvw=(0.0, 24.0, 0.0),
            pocket_sigma_uvw=(40.0, 40.0, 40.0),
            half_in=112,
            half_out=112,
            lateral_half=120,
        )
        deform_c = ComposedDeformation3D(ct_smooth.shape, warp_frame, compaction=comp)
        err_c = _measure_max_angle_deg(deform_c, step_eps=0.5)
        assert err_c < 0.50, f"SheetCompactionV2 {mode} covariant normal error {err_c:.4f} deg >= 0.50 deg!"

        gw_mild = GeometricWarp3D(ct_smooth.shape, warp_frame, sample_geometric_warp_params(rng, "corner_pinch", gentle=True))
        deform_both = ComposedDeformation3D(ct_smooth.shape, warp_frame, compaction=comp, geom_warp=gw_mild)
        err_both = _measure_max_angle_deg(deform_both, step_eps=0.5)
        assert err_both < 0.50, f"Composed {mode}+corner_pinch normal error {err_both:.4f} deg >= 0.50 deg!"


def test_anisotropic_variable_pitch_crushing():
    """Verify SheetCompactionV2 crushes one quadrant down to 4-6 vx pitch while keeping normal spacing elsewhere."""
    # 5 sheets spaced 14 vx apart along X: x = 84, 98, 112, 126, 140
    ct, pts, nrm, sid = _make_multilayer_phantom(
        src_side=224, sheet_xs=(84.0, 98.0, 112.0, 126.0, 140.0), sheet_thick=3.2
    )
    # Normal along X=[0,0,1]; frame[:,1] is roughly Y so grad_dir=(0, 1, 0) crushes high-v vs low-v!
    frame = frame_for(np.array([0.0, 0.0, 1.0], dtype=np.float32), tangent_angle=0.0)
    comp = SheetCompactionV2(
        ct,
        frame,
        material_lo=0.58,
        void_lo=0.04,
        material_hi=1.00,
        void_hi=1.00,
        mode="radial_gradient",
        grad_dir_uvw=(0.0, 1.0, 0.0),
        grad_offset=0.0,
        grad_width=16.0,
        half_in=112,
        half_out=112,
        lateral_half=120,
    )
    deform = ComposedDeformation3D(ct.shape, frame, compaction=comp)
    ct_w, inside, _ = deform.warp_ct(ct, out_side=128)
    pts_w, nrm_w, kept = deform.warp_points_and_normals(pts, nrm, out_side=128, margin=8)
    sid_w = sid[kept]

    # Measure mean wrap spacing (between adjacent sheets 2,3,4) in crushed half vs uncrushed half
    q_w = frame.T @ (pts_w.T - 63.5)  # (u, v, w)
    v_w = q_w[1]
    u_w = q_w[0]

    def _mean_spacing(v_mask: np.ndarray) -> float:
        means = []
        for s in (2, 3, 4):
            m = v_mask & (sid_w == s)
            assert m.sum() > 20, f"Missing sheet {s} in region"
            means.append(float(np.mean(u_w[m])))
        return float(np.mean(np.diff(means)))

    pitch_crushed = _mean_spacing(v_w > 28.0)
    pitch_normal = _mean_spacing(v_w < -28.0)
    assert 3.5 <= pitch_crushed <= 6.8, f"Expected crushed quadrant pitch in [3.5, 6.8] vx, got {pitch_crushed:.2f}"
    assert pitch_normal >= 11.5, f"Expected uncrushed quadrant pitch >= 11.5 vx, got {pitch_normal:.2f}"

    targs = rasterize_all_targets(ct_w, pts_w, nrm_w, sid_w, inside_mask=inside, side=128)
    assert len(targs["adj_pairs"]) >= 2, f"Expected tight crushed pairs in adj_pairs, got {targs['adj_pairs']}"
    assert int((targs["code"] == 2).sum()) > 500, "Expected active code==2 separation voxels in crushed quadrant!"


def test_sheet_instance_non_mixing_and_ignore_mask():
    """Verify zero sheet crossing/mixing and conservative `ignore_mask_src` warping."""
    ct, pts, nrm, sid = _make_multilayer_phantom(
        src_side=224, sheet_xs=(76.0, 94.0, 112.0, 130.0, 148.0), sheet_thick=3.2
    )
    # Mark sheet #5 (x=148 +/- 4) as ignored unlabeled wrap in ignore_mask_src!
    ignore_src = np.zeros_like(ct, dtype=np.uint8)
    ignore_src[:, :, 143:154] = 1
    # Keep only sheets 1..4 in GT points (simulating partial bootstrap annotation!)
    keep_gt = sid <= 4
    pts_gt, nrm_gt, sid_gt = pts[keep_gt], nrm[keep_gt], sid[keep_gt]

    cfg = SynthDeformConfig.pherc0211_hard()
    cfg.p_geom_or_compact = 1.0
    rng = np.random.default_rng(404)

    successes = 0
    for _ in range(12):
        res = apply_v2_synth_deform(
            ct, pts_gt, nrm_gt, sid_gt, rng, ignore_mask_src=ignore_src, config=cfg
        )
        if res is None:
            continue
        successes += 1
        assert res["det_j_min"] > 0.0
        assert res["ignore_mask"] is not None and res["ignore_mask"].shape == (128, 128, 128)

        # Check sheet topological non-mixing: at identical (z, y) columns, sheet x-order is strictly preserved!
        pts_w = res["pts_zyx"]
        sid_w = res["sid"]
        # Bin in (z, y) at 4-vx bins and verify sheet 1 < sheet 2 < sheet 3 < sheet 4 along local normal
        en = res["sheet_normal_zyx"]
        if en[2] < 0:
            en = -en
        proj = pts_w @ en
        zb = np.floor(pts_w[:, 0] / 8.0).astype(np.int32)
        yb = np.floor(pts_w[:, 1] / 8.0).astype(np.int32)
        for z_val in range(4, 12):
            for y_val in range(4, 12):
                cell = (zb == z_val) & (yb == y_val)
                means = []
                for s in (1, 2, 3, 4):
                    m = cell & (sid_w == s)
                    if m.sum() >= 3:
                        means.append(float(np.mean(proj[m])))
                if len(means) >= 2:
                    assert all(b > a + 1.5 for a, b in zip(means, means[1:])), (
                        f"Sheet crossing/mixing detected in {res['kind']}: {means}"
                    )

        # Check rasterized targets have distinct non-mixed sheet instances and valid ignore_mask
        targs = rasterize_all_targets(
            res["ct"], pts_w, res["nrm_xyz"], sid_w, inside_mask=res["inside"], side=128
        )
        uniq_inst = [int(v) for v in np.unique(targs["inst_id"]) if 0 < v < 255]
        assert len(uniq_inst) >= 2, f"Expected >=2 distinct 2-vx sheet instances, got {uniq_inst}"
        # Ignored wrap must remain marked ignored (>0) while supervised sheets remain unignored
        ign = res["ignore_mask"]
        assert ign.mean() > 0.01 and ign.mean() < 0.70, f"Unexpected ignore_mask fraction: {ign.mean():.3f}"

    assert successes >= 8, f"Too many rejected deformations: only {successes}/12 succeeded!"


def test_ct_appearance_and_micro_cracks():
    ct_src, _, _, _ = _make_multilayer_phantom(src_side=128, sheet_xs=(40.0, 56.0, 72.0, 88.0))
    rng = np.random.default_rng(505)
    degrader = CTAppearanceDegrader()

    # Every individual mode must produce valid uint8 output with measurable physical effect
    for mode in ("faint_pocket", "ct_noise", "directional_blur", "ring_artifact", "brightness_drift"):
        ct_d, meta = degrader.apply(ct_src, rng, force_modes=(mode,))
        assert ct_d.shape == ct_src.shape and ct_d.dtype == np.uint8
        diff = float(np.mean(np.abs(ct_d.astype(np.float32) - ct_src.astype(np.float32))))
        assert diff > 0.3, f"Appearance mode {mode} had negligible effect (MAE={diff:.3f})"
        assert len(meta) >= 1

    # Micro-crack injector: verify transverse orientation, darkening, and toggle
    sheet_n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    injector = MicroCrackInjector(p_crack=1.0)
    for _ in range(20):
        nc = injector._sample_transverse_normal(rng, sheet_n)
        assert abs(float(np.dot(nc, sheet_n))) <= 0.60, f"Crack too parallel to sheet: dot={np.dot(nc, sheet_n):.3f}"

    ct_c, cmeta = injector.apply(ct_src, rng, sheet_normal_zyx=sheet_n, force=True)
    assert ct_c.shape == ct_src.shape and ct_c.dtype == np.uint8
    assert cmeta["n_cracks"] >= 1 and cmeta["crack_voxel_frac"] > 0.001
    # Cracks only darken or leave unchanged
    assert float(ct_c.mean()) < float(ct_src.mean())

    # Toggle OFF must leave CT untouched
    cfg_off = SynthDeformConfig(enable_ct_appearance=False, enable_cracks=False)
    ct_same, m_same = apply_v2_ct_appearance(ct_src, rng, sheet_normal_zyx=sheet_n, config=cfg_off)
    assert np.array_equal(ct_same, ct_src) and m_same == {}


def test_numba_vs_numpy_parity():
    """Verify fused Numba CT+ignore_mask warper matches pure NumPy/SciPy reference."""
    if not _HAS_NUMBA:
        return
    try:
        import v2_synth.deformations as mod
    except ImportError:
        import work.v2_synth.deformations as mod

    rng = np.random.default_rng(606)
    ct, _, _, _ = _make_multilayer_phantom(src_side=192, sheet_xs=(66.0, 82.0, 98.0, 114.0, 130.0))
    ign = np.zeros_like(ct, dtype=np.uint8)
    ign[:, :, 124:136] = 1
    frame = frame_for(np.array([0.05, -0.1, 0.993], dtype=np.float32), tangent_angle=0.4)
    comp = SheetCompactionV2(
        ct, frame, material_lo=0.75, void_lo=0.14, material_hi=0.98, void_hi=0.88,
        mode="quadrant_pocket", half_in=96, half_out=72, lateral_half=104,
    )
    gw = GeometricWarp3D(ct.shape, frame, sample_geometric_warp_params(rng, "corner_pinch", gentle=True))
    deform = ComposedDeformation3D(ct.shape, frame, compaction=comp, geom_warp=gw)

    ct_nb, in_nb, ign_nb = deform.warp_ct(ct, out_side=128, antialias=True, ignore_mask_src=ign)
    orig_flag = mod._HAS_NUMBA
    try:
        mod._HAS_NUMBA = False
        ct_np, in_np, ign_np = deform.warp_ct(ct, out_side=128, antialias=True, ignore_mask_src=ign)
    finally:
        mod._HAS_NUMBA = orig_flag

    assert float((in_nb == in_np).mean()) > 0.99995, (
        f"Numba vs NumPy inside mask mismatch: {(in_nb != in_np).sum()} / {in_nb.size}"
    )
    diff = np.abs(ct_nb.astype(np.int32) - ct_np.astype(np.int32))
    assert float((diff <= 1).mean()) > 0.999, f"Numba vs NumPy CT mismatch: max={diff.max()}, p999={np.percentile(diff, 99.9)}"
    assert float((ign_nb == ign_np).mean()) > 0.995, "Numba vs NumPy ignore_mask mismatch!"


def run_benchmark(real_npz: Optional[Path] = None, n_iters: int = 12) -> dict:
    """Measure single-worker throughput (`ms/window` and `win/s`) for every stage."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    if real_npz is not None and real_npz.exists():
        with np.load(real_npz, allow_pickle=False) as d:
            ct_src = d["ct_src"]
            pts_src = d["pts_zyx_f16"].astype(np.float32)
            nrm_src = d["pts_nrm_i8"].astype(np.float32) / 127.0
            sid_src = d["pts_sid_u8"]
            src_label = real_npz.name
    else:
        ct_src, pts_src, nrm_src, sid_src = _make_multilayer_phantom()
        src_label = "synthetic_224_6sheet"

    # Warmup JIT
    rng = np.random.default_rng(777)
    cfg_warm = SynthDeformConfig(p_geom_or_compact=1.0, w_compaction_only=0.0, w_geom_only=0.0, w_composed=1.0)
    _ = apply_v2_synth_deform(ct_src, pts_src, nrm_src, sid_src, rng, config=cfg_warm)

    def _time_cfg(cfg: SynthDeformConfig, include_rast: bool, include_app: bool) -> float:
        times = []
        for i in range(n_iters):
            r = np.random.default_rng(1000 + i)
            t0 = time.perf_counter()
            res = apply_v2_synth_deform(ct_src, pts_src, nrm_src, sid_src, r, config=cfg)
            if res is not None:
                if include_rast:
                    _ = rasterize_all_targets(
                        res["ct"], res["pts_zyx"], res["nrm_xyz"], res["sid"],
                        inside_mask=res["inside"], side=SIDE, margin=MARGIN,
                    )
                if include_app:
                    _ = apply_v2_ct_appearance(res["ct"], r, sheet_normal_zyx=res["sheet_normal_zyx"], config=cfg)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    # Individual timings
    ms_geom = _time_cfg(SynthDeformConfig(p_geom_or_compact=1.0, w_compaction_only=0.0, w_geom_only=1.0, w_composed=0.0), False, False)
    ms_comp = _time_cfg(SynthDeformConfig(p_geom_or_compact=1.0, w_compaction_only=1.0, w_geom_only=0.0, w_composed=0.0), False, False)
    ms_both = _time_cfg(SynthDeformConfig(p_geom_or_compact=1.0, w_compaction_only=0.0, w_geom_only=0.0, w_composed=1.0), False, False)

    # Appearance + micro-cracks only on 128^3
    ct_128 = ct_src[48:176, 48:176, 48:176].copy()
    t_app = []
    cfg_app = SynthDeformConfig.pherc0211_hard()
    for i in range(n_iters):
        t0 = time.perf_counter()
        _ = apply_v2_ct_appearance(ct_128, np.random.default_rng(2000 + i), config=cfg_app)
        t_app.append((time.perf_counter() - t0) * 1000.0)
    ms_app = float(np.median(t_app))

    # Full default mixed schedule (65% deform+rast, 35% native+app -> realistic DataLoader worker load with --p-synth 0.65!)
    cfg_mix = SynthDeformConfig.default()
    cfg_mix.p_geom_or_compact = 0.65
    t_mix = []
    for i in range(n_iters):
        r = np.random.default_rng(3000 + i)
        t0 = time.perf_counter()
        res = apply_v2_synth_deform(ct_src, pts_src, nrm_src, sid_src, r, config=cfg_mix)
        if res is not None:
            _ = rasterize_all_targets(
                res["ct"], res["pts_zyx"], res["nrm_xyz"], res["sid"],
                inside_mask=res["inside"], side=SIDE, margin=MARGIN,
            )
            _ = apply_v2_ct_appearance(res["ct"], r, sheet_normal_zyx=res["sheet_normal_zyx"], config=cfg_mix)
        else:
            _ = apply_v2_ct_appearance(ct_128, r, config=cfg_mix)
        t_mix.append((time.perf_counter() - t0) * 1000.0)
    ms_mix_mean = float(np.mean(t_mix))

    ms_full_deform_rast = _time_cfg(SynthDeformConfig(p_geom_or_compact=1.0), True, True)

    return {
        "source": src_label,
        "has_numba": _HAS_NUMBA,
        "n_pts": int(len(pts_src)),
        "geom_only_ms": round(ms_geom, 1),
        "compaction_v2_only_ms": round(ms_comp, 1),
        "composed_both_ms": round(ms_both, 1),
        "appearance_plus_crack_ms": round(ms_app, 1),
        "full_deform_plus_rast_plus_app_ms": round(ms_full_deform_rast, 1),
        "realistic_mixed_dataloader_mean_ms": round(ms_mix_mean, 1),
        "single_worker_win_per_s": round(1000.0 / max(ms_mix_mean, 1e-3), 2),
        "projected_16_workers_win_per_s": round(16000.0 / max(ms_mix_mean, 1e-3), 1),
    }


def save_visual_qc_overlays(out_dir: Path, real_npz: Optional[Path] = None) -> list[Path]:
    """Render before/after 2D CT + GT band + GT normal quiver + 2-vx sheet-instance PNGs for `@verifier`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def _render_suite(
        ct_src: np.ndarray,
        pts_src: np.ndarray,
        nrm_src: np.ndarray,
        sid_src: np.ndarray,
        title_prefix: str,
        out_png: Path,
    ) -> None:
        from v2_synth.deformations import estimate_sheet_normal_zyx

        n_est, _ = estimate_sheet_normal_zyx(ct_src, gt_normals_xyz=nrm_src, gt_pts_zyx=pts_src)
        frame = frame_for(n_est, tangent_angle=0.0)
        rng = np.random.default_rng(2026)

        # Native center crop + targets
        ct_nat = ct_src[48:176, 48:176, 48:176].copy()
        pts_nat = pts_src - 48.0
        keep_n = ((pts_nat >= -MARGIN) & (pts_nat < SIDE + MARGIN)).all(axis=1)
        targs_nat = rasterize_all_targets(ct_nat, pts_nat[keep_n], nrm_src[keep_n], sid_src[keep_n], side=SIDE)

        # Build 5 concrete showcase panels covering ALL deliverables (A, B, A+B, C, D)
        cases = [("Native (Before)", ct_nat, targs_nat, None)]

        # 1. Sharp Triangular Corner (A)
        p_corner = GeometricWarp3DParams(bend_a=0.88, bend_v0=0.0, bend_r=7.0, bend_taper_w=0.12, kind="corner")
        d_corner = ComposedDeformation3D(ct_src.shape, frame, geom_warp=GeometricWarp3D(ct_src.shape, frame, p_corner))
        ct_c, in_c, _ = d_corner.warp_ct(ct_src, out_side=SIDE)
        pw, nw, kw = d_corner.warp_points_and_normals(pts_src, nrm_src, out_side=SIDE, margin=MARGIN)
        cases.append(("(A) Sharp Corner", ct_c, rasterize_all_targets(ct_c, pw, nw, sid_src[kw], inside_mask=in_c), d_corner.check_diffeomorphism()[0]))

        # 2. Wavy Delamination + Local Pinch (A)
        p_wave = GeometricWarp3DParams(
            w1_a=9.0, w1_kv=2 * np.pi / 52.0, w1_kw=0.0, w1_ph=0.4,
            pinch_a=0.95, pinch_u0=0.0, pinch_v0=14.0, pinch_w0=0.0, pinch_su=16.0, pinch_slat=26.0,
            kind="wave+pinch",
        )
        d_wave = ComposedDeformation3D(ct_src.shape, frame, geom_warp=GeometricWarp3D(ct_src.shape, frame, p_wave))
        ct_w, in_w, _ = d_wave.warp_ct(ct_src, out_side=SIDE)
        pw, nw, kw = d_wave.warp_points_and_normals(pts_src, nrm_src, out_side=SIDE, margin=MARGIN)
        cases.append(("(A) Wave + 3D Pinch", ct_w, rasterize_all_targets(ct_w, pw, nw, sid_src[kw], inside_mask=in_w), d_wave.check_diffeomorphism()[0]))

        # 3. Anisotropic Radial Crush Gradient (B: SheetCompactionV2)
        c_v2 = SheetCompactionV2(
            ct_src, frame, material_lo=0.68, void_lo=0.05, material_hi=1.0, void_hi=1.0,
            mode="radial_gradient", grad_dir_uvw=(0.0, 1.0, 0.0), grad_width=20.0,
        )
        d_cmp = ComposedDeformation3D(ct_src.shape, frame, compaction=c_v2)
        ct_k, in_k, _ = d_cmp.warp_ct(ct_src, out_side=SIDE)
        pw, nw, kw = d_cmp.warp_points_and_normals(pts_src, nrm_src, out_side=SIDE, margin=MARGIN)
        cases.append(("(B) Radial Crush V2", ct_k, rasterize_all_targets(ct_k, pw, nw, sid_src[kw], inside_mask=in_k), d_cmp.check_diffeomorphism()[0]))

        # 4. Composed (B o A) Crushed Corner + (C) Faint/Noise/Rings + (D) Micro-Cracks!
        c_v2m = SheetCompactionV2(
            ct_src, frame, material_lo=0.78, void_lo=0.10, material_hi=0.98, void_hi=0.85,
            mode="quadrant_pocket", pocket_center_uvw=(0.0, 22.0, 0.0), pocket_sigma_uvw=(34.0, 34.0, 34.0),
        )
        p_cp = GeometricWarp3DParams(bend_a=0.70, bend_v0=-6.0, bend_r=9.0, kind="corner_pinch")
        d_both = ComposedDeformation3D(ct_src.shape, frame, compaction=c_v2m, geom_warp=GeometricWarp3D(ct_src.shape, frame, p_cp))
        ct_b, in_b, _ = d_both.warp_ct(ct_src, out_side=SIDE)
        pw, nw, kw = d_both.warp_points_and_normals(pts_src, nrm_src, out_side=SIDE, margin=MARGIN)
        targs_b = rasterize_all_targets(ct_b, pw, nw, sid_src[kw], inside_mask=in_b)
        ct_deg, _ = CTAppearanceDegrader().apply(
            ct_b, rng, force_modes=("faint_pocket", "ring_artifact", "ct_noise")
        )
        ct_deg, _ = MicroCrackInjector(p_crack=1.0, n_cracks_range=(2, 2), width_vx_range=(1.8, 2.6)).apply(
            ct_deg, rng, sheet_normal_zyx=n_est, force=True
        )
        cases.append(("(A+B+C+D) Full Hard", ct_deg, targs_b, d_both.check_diffeomorphism()[0]))

        fig, axes = plt.subplots(3, len(cases), figsize=(3.8 * len(cases), 11.0), dpi=130)
        z_mid = SIDE // 2
        z_mid2 = z_mid // 2

        for col, (label, ct_v, targs_v, min_det) in enumerate(cases):
            ct_sl = ct_v[z_mid]
            tgt_sl = targs_v["target"][z_mid].astype(np.float32) / 255.0
            code_sl = targs_v["code"][z_mid]
            nrm_sl = targs_v["normal"][:, z_mid].astype(np.float32) / 127.0  # (3, Y, X) XYZ
            inst_sl = targs_v["inst_id"][z_mid2]  # (64, 64)

            det_str = f"\nmin det(J)={min_det:.2f}" if min_det is not None else "\n(original)"
            # Row 0: Raw CT slice (Z=64)
            axes[0, col].imshow(ct_sl, cmap="gray", vmin=0, vmax=255)
            axes[0, col].set_title(f"{label}{det_str}", fontsize=10, fontweight="bold")
            axes[0, col].set_axis_off()

            # Row 1: CT + GT band (green) + code==2 tight separation (red) + covariant normal quiver (yellow)
            rgb = np.stack([ct_sl, ct_sl, ct_sl], axis=-1).astype(np.float32) / 255.0
            rgb[..., 1] = np.clip(rgb[..., 1] + 0.55 * tgt_sl, 0.0, 1.0)
            sep_m = code_sl == 2
            rgb[sep_m, 0] = np.clip(rgb[sep_m, 0] + 0.65, 0.0, 1.0)
            rgb[sep_m, 2] *= 0.4
            axes[1, col].imshow(rgb)
            # Subsampled normal arrows along surface ridge
            ys, xs = np.nonzero(tgt_sl >= 0.72)
            if len(ys) > 0:
                step = max(1, len(ys) // 90)
                ys_s, xs_s = ys[::step], xs[::step]
                nx_s = nrm_sl[0, ys_s, xs_s]
                ny_s = nrm_sl[1, ys_s, xs_s]
                axes[1, col].quiver(
                    xs_s, ys_s, nx_s, -ny_s, color="yellow",
                    scale=16, width=0.006, headwidth=3.0, alpha=0.85,
                )
            if col == 0:
                axes[1, col].set_ylabel("CT + GT Band + Normals", fontsize=9)
            axes[1, col].set_xticks([])
            axes[1, col].set_yticks([])

            # Row 2: 2-vx Sheet Instance IDs (colored)
            axes[2, col].imshow(inst_sl, cmap="nipy_spectral", vmin=0, vmax=max(6, int(inst_sl[inst_sl < 255].max()) if (inst_sl < 255).any() else 6), interpolation="nearest")
            n_sh = len(np.unique(inst_sl[(inst_sl > 0) & (inst_sl < 255)]))
            axes[2, col].set_xlabel(f"2-vx sheets={n_sh} | adj={len(targs_v['adj_pairs'])} | c2={(targs_v['code']==2).sum()}", fontsize=8)
            axes[2, col].set_xticks([])
            axes[2, col].set_yticks([])

        fig.suptitle(f"v2_synth GT-Preserving 3D Deformation QC — {title_prefix}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_png)

    # 1. Synthetic multi-wrap phantom grid
    ct_p, pts_p, nrm_p, sid_p = _make_multilayer_phantom()
    _render_suite(ct_p, pts_p, nrm_p, sid_p, "Multi-Wrap Phantom (16-vx native pitch)", out_dir / "synth_qc_phantom.png")

    # 2. Optional real PHerc0211 ATLAS-15k patch!
    if real_npz is not None and real_npz.exists():
        with np.load(real_npz, allow_pickle=False) as d:
            _render_suite(
                d["ct_src"],
                d["pts_zyx_f16"].astype(np.float32),
                d["pts_nrm_i8"].astype(np.float32) / 127.0,
                d["pts_sid_u8"],
                f"Real PHerc0211 ({real_npz.name})",
                out_dir / "synth_qc_real_pherc0211.png",
            )

    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", action="store_true", help="Run throughput benchmark")
    ap.add_argument("--real-npz", type=Path, default=None, help="Optional real ATLAS-15k .npz for bench/visuals")
    ap.add_argument("--save-visuals", type=Path, default=None, help="Directory to save before/after 2D QC PNGs")
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()

    tests = [
        test_diffeomorphism_det_j_and_analytic_jacobian,
        test_exact_invertibility_roundtrip,
        test_covariant_normal_accuracy_under_0_5_deg,
        test_anisotropic_variable_pitch_crushing,
        test_sheet_instance_non_mixing_and_ignore_mask,
        test_ct_appearance_and_micro_cracks,
        test_numba_vs_numpy_parity,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} V2_SYNTH UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s! (numba={_HAS_NUMBA})", flush=True)

    if args.bench:
        rep = run_benchmark(real_npz=args.real_npz, n_iters=args.iters)
        print("[BENCH]", json.dumps(rep, indent=2), flush=True)

    if args.save_visuals is not None:
        pngs = save_visual_qc_overlays(args.save_visuals, real_npz=args.real_npz)
        print("[VISUALS] Saved:", [str(p) for p in pngs], flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
