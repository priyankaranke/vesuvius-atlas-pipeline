"""Comprehensive unit tests for Phase 3A `work/surface_model/`.

Covers:
1. Strict zero-leakage holdout verification (scroll-level + calibration slab bbox + guard band +
   val_bbox + guard band, checking the FULL 224^3 source fetch context).
2. Monotone void-first geometric compression augmentation (`SheetCompaction`):
   - Invertibility (`output_points(source_coordinates(p)) == p` to < 0.05 vx).
   - Void-first property (air gaps shrink MORE than papyrus sheets).
   - Exact covariant normal transformation (`n' = normalize(J^{-T} n)`) vs numerical warped-quad normal.
   - End-to-end GT preservation: compressed adjacent sheets trigger `code=2` & `adj_pairs` accurately.
3. 3D geometric augmentation normal equivariance across ALL 8 flip combinations & ALL 4 XY rotations.
4. `SurfaceModel` forward/backward + LLRD param groups + gradient flow from 2-vx embed loss to backbone +
   checkpoint round-trip + `load_surface_model` / `forward_fused` contract parity!
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

try:
    from surface_model.compression import SheetCompaction
    from surface_model.losses import ValidationAccumulator, surface_model_loss
    from surface_model.model import SurfaceModel, SurfaceModelConfig, compute_13dir_affinities, load_surface_model
    from surface_model.prepare_dataset import (
        DEFAULT_EXCLUDE_BBOXES,
        DEFAULT_VAL_BBOXES,
        ExclusionBox,
        assert_zero_leakage,
        window_overlaps_exclusion,
    )
    from surface_model.targets import apply_3d_geometric_augment, rasterize_all_targets
    from surface_model.train import (
        SurfaceModelDataset,
        WeightedMultiSourceDataset,
        build_exclusions_from_val_dirs,
        collate_surface,
        filter_paths_against_exclusions,
        verify_zero_leakage_against_exclusions,
    )
except ImportError:
    from work.surface_model.compression import SheetCompaction
    from work.surface_model.losses import ValidationAccumulator, surface_model_loss
    from work.surface_model.model import SurfaceModel, SurfaceModelConfig, compute_13dir_affinities, load_surface_model
    from work.surface_model.prepare_dataset import (
        DEFAULT_EXCLUDE_BBOXES,
        DEFAULT_VAL_BBOXES,
        ExclusionBox,
        assert_zero_leakage,
        window_overlaps_exclusion,
    )
    from work.surface_model.targets import apply_3d_geometric_augment, rasterize_all_targets
    from work.surface_model.train import (
        SurfaceModelDataset,
        WeightedMultiSourceDataset,
        build_exclusions_from_val_dirs,
        collate_surface,
        filter_paths_against_exclusions,
        verify_zero_leakage_against_exclusions,
    )


def test_zero_leakage_holdout():
    excl = [ExclusionBox.parse(s) for s in DEFAULT_EXCLUDE_BBOXES]
    valb = [ExclusionBox.parse(s) for s in DEFAULT_VAL_BBOXES]

    # Exact calibration slab Z=[11520, 12800) with guard=256 -> forbidden Z=[11264, 13056).
    # Window with src_side=224 has halo=48, so low_z=11088 covers [11040, 11264) -> JUST outside!
    assert not window_overlaps_exclusion("PHerc0211", (2000, 3000, 11088), excl, src_side=224)
    # low_z=11089 covers [11041, 11265) -> overlaps guard by 1 vx -> MUST be flagged!
    assert window_overlaps_exclusion("PHerc0211", (2000, 3000, 11089), excl, src_side=224)
    # Different scroll at same coordinates -> allowed
    assert not window_overlaps_exclusion("PHerc0125", (2000, 3000, 12000), excl, src_side=224)

    # Distant PHerc0211 train cluster Z=[4482, 8064] is cleanly allowed (>256 vx below val Z=8704)
    good_jobs = [
        {"scroll": "PHerc0211", "low_xyz": [2048, 3584, 7936]},
        {"scroll": "PHerc0800", "low_xyz": [1024, 1024, 12000]},
    ]
    assert_zero_leakage(good_jobs, ["PHerc0257"], excl, val_bboxes=valb, src_side=224)

    # Window in held-out val cluster Z=[8704, 9373] MUST fail zero-leakage assertion
    bad_val_leak = [{"scroll": "PHerc0211", "low_xyz": [2048, 3584, 8704]}]
    try:
        assert_zero_leakage(bad_val_leak, ["PHerc0257"], excl, val_bboxes=valb, src_side=224)
        raise AssertionError("Expected spatial leakage AssertionError!")
    except AssertionError as e:
        assert "SPATIAL LEAKAGE" in str(e)

    # Window in held-out scroll PHerc0257 MUST fail zero-leakage assertion
    bad_scroll_leak = [{"scroll": "PHerc0257", "low_xyz": [1024, 1024, 1024]}]
    try:
        assert_zero_leakage(bad_scroll_leak, ["PHerc0257"], excl, val_bboxes=valb, src_side=224)
        raise AssertionError("Expected scroll leakage AssertionError!")
    except AssertionError as e:
        assert "SCROLL LEAKAGE" in str(e)


def test_compression_invertibility_void_first_and_covariant_normals():
    # Build synthetic 192^3 CT with two papyrus sheets perpendicular to X separated by a 16-vx air gap:
    # Sheet A at x = 86 (thickness 4 vx: x in [84..88]), air gap x in [88..104], Sheet B at x = 106 ([104..108]).
    side_src = 192
    ct = np.zeros((side_src, side_src, side_src), dtype=np.uint8)
    ct[:, :, 84:88] = 160
    ct[:, :, 104:108] = 160

    # Compaction along X normal -> in ZYX order that is (0, 0, 1)
    warp = SheetCompaction(
        ct,
        normal_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        material_factor=0.90,
        void_factor=0.20,
        half_in=96,
        half_out=72,
    )

    # 1. Exact invertibility check
    test_offsets = np.array([[0.0, 10.0, -15.0], [5.0, -8.0, 12.0], [-20.0, 0.0, 20.0]], dtype=np.float32)
    src_coords = warp.source_coordinates(test_offsets)  # (3, 3) ZYX
    out_pts, _, _ = warp.warp_points_and_normals(src_coords.T, out_side=128, margin=16)
    recovered_offsets = (out_pts - 63.5).T
    assert np.allclose(recovered_offsets, test_offsets, atol=0.05), f"Inversion error: {recovered_offsets} vs {test_offsets}"

    # 2. Void-first check: air gap (16 vx) shrinks dramatically more than sheet thickness (4 vx)
    probe_pts = np.array(
        [[95.5, 95.5, 84.0], [95.5, 95.5, 88.0], [95.5, 95.5, 104.0], [95.5, 95.5, 108.0]],
        dtype=np.float32,
    )
    w_pts, _, _ = warp.warp_points_and_normals(probe_pts, out_side=128, margin=16)
    sheet_a_thick = w_pts[1, 2] - w_pts[0, 2]
    air_gap = w_pts[2, 2] - w_pts[1, 2]
    # Original sheet=4.0, gap=16.0 -> ratio gap_shrink / sheet_shrink must show void compresses much harder
    gap_ratio = air_gap / 16.0
    mat_ratio = sheet_a_thick / 4.0
    assert gap_ratio < mat_ratio * 0.65, f"Expected void-first compression! gap_ratio={gap_ratio:.3f}, mat_ratio={mat_ratio:.3f}"

    # 3. Exact covariant normal transformation check on a tilted 35-deg plane!
    # Build a dense quad patch on a plane: 0.8*x + 0.6*y = const (normal XYZ = [0.8, 0.6, 0.0])
    # Use a uniform-density CT so compaction varies smoothly and check analytic vs geometric cross-product normal
    ct_tilt = np.full((side_src, side_src, side_src), 10, dtype=np.uint8)
    ct_tilt[:, :, 70:122] = 140
    warp_t = SheetCompaction(
        ct_tilt,
        normal_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        material_factor=0.65,
        void_factor=0.25,
        half_in=96,
        half_out=72,
    )
    # Local patch tangent vectors along u_t = (z=1, y=0, x=0) and v_t = (z=0, y=0.8, x=-0.6) (orthogonal to n_zyx=[0, 0.6, 0.8])
    n_xyz_true = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    p0 = np.array([95.5, 95.5, 95.5], dtype=np.float32)
    t1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)       # Z
    t2 = np.array([0.0, 0.8, -0.6], dtype=np.float32)      # in Y-X plane perpendicular to [0, 0.6, 0.8]
    eps = 0.5
    tri_pts = np.stack([p0, p0 + eps * t1, p0 + eps * t2], axis=0)
    tri_nrm = np.repeat(n_xyz_true[None, :], 3, axis=0)
    w_tri, w_nrm_xyz, _ = warp_t.warp_points_and_normals(tri_pts, tri_nrm, out_side=128, margin=16)
    # Geometric normal in ZYX from warped tangent vectors
    geo_zyx = np.cross(w_tri[1] - w_tri[0], w_tri[2] - w_tri[0])
    geo_xyz = geo_zyx[::-1]
    geo_xyz /= np.linalg.norm(geo_xyz)
    cos_sim = abs(float(np.dot(geo_xyz, w_nrm_xyz[0])))
    ang_err_rad = float(np.arccos(np.clip(cos_sim, 0.0, 1.0)))
    assert ang_err_rad < 0.015, f"Covariant normal mismatch: ang_err={np.degrees(ang_err_rad):.3f} deg (geo={geo_xyz}, pred={w_nrm_xyz[0]})"

    # 4. End-to-end GT preservation: two distant sheets (14 vx apart -> not adjacent) compressed together
    #    should become adjacent (<8 vx apart -> adj_pairs non-empty & code==2 active)!
    yy, zz = np.meshgrid(np.linspace(56, 136, 120), np.linspace(56, 136, 120), indexing="ij")
    pts_a = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 86.0)], axis=1).astype(np.float32)
    pts_b = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 106.0)], axis=1).astype(np.float32)
    pts_all = np.concatenate([pts_a, pts_b], axis=0)
    nrm_all = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts_all), 1))
    sid_all = np.concatenate([np.ones(len(pts_a), dtype=np.uint8), np.full(len(pts_b), 2, dtype=np.uint8)])

    ct_w, inside = warp.warp_ct(ct, out_side=128)
    pts_w, nrm_w, kept = warp.warp_points_and_normals(pts_all, nrm_all, out_side=128, margin=8)
    targs = rasterize_all_targets(ct_w, pts_w, nrm_w, sid_all[kept], inside_mask=inside, side=128)
    assert len(targs["adj_pairs"]) == 1, f"Expected compressed sheets to become adjacent! got {targs['adj_pairs']}"
    assert (targs["code"] == 2).sum() > 100, "Expected code==2 tight-separation voxels after compression!"


def test_3d_rotation_and_flip_normal_equivariance():
    # Create an analytic tilted plane in 32^3: a*x + b*y + c*z = const -> exact gradient = (a, b, c)
    side = 32
    a, b, c = 0.72, -0.48, 0.50
    n_true = np.array([a, b, c], dtype=np.float32)
    n_true /= np.linalg.norm(n_true)

    zz, yy, xx = np.meshgrid(
        np.arange(side, dtype=np.float32),
        np.arange(side, dtype=np.float32),
        np.arange(side, dtype=np.float32),
        indexing="ij",
    )
    # Scalar ramp field f(z, y, x) = nx*x + ny*y + nz*z -> its spatial gradient is (nx, ny, nz) everywhere!
    ramp = n_true[0] * xx + n_true[1] * yy + n_true[2] * zz
    # Store normal at every voxel as int8 * 127
    nrm = np.broadcast_to(np.rint(n_true * 127.0).astype(np.int8)[:, None, None, None], (3, side, side, side)).copy()
    dummy = np.zeros((side, side, side), dtype=np.uint8)
    dummy_half = np.zeros((side // 2, side // 2, side // 2), dtype=np.uint8)

    for fz in (False, True):
        for fy in (False, True):
            for fx in (False, True):
                for rot_k in range(4):
                    r_aug, _, _, _, n_aug, _, _ = apply_3d_geometric_augment(
                        ramp, dummy, dummy, dummy, nrm, dummy, dummy_half,
                        flip_axes=(fz, fy, fx),
                        rot_k_xy=rot_k,
                    )
                    # Measure true gradient of transformed scalar field in the interior!
                    gz = float(r_aug[16, 16, 16] - r_aug[15, 16, 16])
                    gy = float(r_aug[16, 16, 16] - r_aug[16, 15, 16])
                    gx = float(r_aug[16, 16, 16] - r_aug[16, 16, 15])
                    grad_xyz = np.array([gx, gy, gz], dtype=np.float32)
                    grad_xyz /= np.linalg.norm(grad_xyz)

                    n_pred = n_aug[:, 16, 16, 16].astype(np.float32) / 127.0
                    n_pred /= np.linalg.norm(n_pred)
                    assert np.allclose(n_pred, grad_xyz, atol=0.02), (
                        f"Normal equivariance failed for flip={(fz, fy, fx)}, rot_k={rot_k}: "
                        f"expected {grad_xyz}, got {n_pred}"
                    )


def test_model_forward_backward_llrd_and_fused_contract():
    torch.manual_seed(0)
    cfg = SurfaceModelConfig(widths=(32, 24, 16, 16), embed_dim=16, embed_hidden=24, use_dummy_backbone=True)
    model = SurfaceModel(cfg, backbone_mode="all")
    model.train()

    # Check LLRD param groups strictly decrease from decoder -> blocks.9 -> blocks.0 -> down_projection
    groups = model.build_param_groups(lr_decoder=5e-4, lr_backbone=1.5e-4, llrd=0.85, weight_decay=1e-4)
    lrs = sorted({g["lr"] for g in groups}, reverse=True)
    assert lrs[0] == 5e-4 and abs(lrs[1] - 1.5e-4) < 1e-10 and len(lrs) >= 12, f"Unexpected LLRD LRs: {lrs}"

    # Forward + backward through ALL 4 losses (including 2-vx embed gradients reaching backbone!)
    b, side = 2, 32
    ct = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    target = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    surface = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    code = torch.randint(0, 4, (b, side, side, side), dtype=torch.uint8)
    normal = torch.zeros((b, 3, side, side, side), dtype=torch.int8)
    normal[:, 0] = 127
    curv = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    inst_id = torch.zeros((b, side // 2, side // 2, side // 2), dtype=torch.uint8)
    inst_id[:, :, :, 2:6] = 1
    inst_id[:, :, :, 8:12] = 2
    adj_pairs = [np.array([[1, 2]], dtype=np.uint8), np.array([[1, 2]], dtype=np.uint8)]

    out = model.forward_train(ct)
    assert out["band"].shape == (b, 1, side, side, side)
    assert out["surface"].shape == (b, 1, side, side, side)
    assert out["normal"].shape == (b, 3, side, side, side)
    assert out["embed"].shape == (b, 16, side // 2, side // 2, side // 2)

    loss, stats = surface_model_loss(
        out,
        target_u8=target,
        surface_u8=surface,
        code_u8=code,
        normal_i8=normal,
        curv_u8=curv,
        inst_id_u8=inst_id,
        adj_pairs_batch=adj_pairs,
    )
    assert torch.isfinite(loss), f"Non-finite loss: {stats}"
    loss.backward()

    # Verify gradients reach BOTH backbone blocks AND embed head!
    assert model.backbone.blocks[0].weight.grad is not None and model.backbone.blocks[0].weight.grad.abs().sum() > 0
    assert model.decoder.embed_proj.weight.grad is not None and model.decoder.embed_proj.weight.grad.abs().sum() > 0

    # Verify pure embed loss ALSO flows gradients into backbone (joint training property!)
    model.zero_grad()
    out2 = model.forward_train(ct)
    loss_emb_only, _ = surface_model_loss(
        out2,
        target_u8=target,
        surface_u8=surface,
        code_u8=torch.zeros_like(code),  # zero band/surface supervision
        normal_i8=torch.zeros_like(normal),
        curv_u8=curv,
        inst_id_u8=inst_id,
        adj_pairs_batch=adj_pairs,
    )
    loss_emb_only.backward()
    assert model.backbone.blocks[0].weight.grad is not None and model.backbone.blocks[0].weight.grad.abs().sum() > 0, (
        "2-vx embedding gradients did NOT reach the ViT backbone!"
    )

    # Checkpoint save + load_surface_model fused contract parity test
    model.eval()
    with torch.inference_mode():
        b_ref, n_ref, e_ref = model.forward_fused(ct)
        aff_ref = compute_13dir_affinities(e_ref)
        assert aff_ref.shape == (b, 13, side // 2, side // 2, side // 2)
        assert float(aff_ref.min()) >= 0.0 and float(aff_ref.max()) <= 1.0

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "surface_model_test.pt"
        model.save_checkpoint(ckpt_p, meta={"test": True})
        loaded = load_surface_model(ckpt_p, device="cpu")
        with torch.inference_mode():
            b2, n2, e2 = loaded.forward_fused(ct)
            b3, n3, e3 = loaded(ct)
        assert torch.allclose(b_ref, b2, atol=1e-6) and torch.allclose(b_ref, b3, atol=1e-6)
        assert torch.allclose(n_ref, n2, atol=1e-6) and torch.allclose(n_ref, n3, atol=1e-6)
        assert torch.allclose(e_ref, e2, atol=1e-6) and torch.allclose(e_ref, e3, atol=1e-6)

    # ValidationAccumulator smoke test
    acc = ValidationAccumulator()
    acc.update(
        b_ref, n_ref, e_ref,
        target_u8=target, code_u8=code, normal_i8=normal, inst_id_u8=inst_id, adj_pairs_batch=adj_pairs,
    )
    summary = acc.summary()
    assert 0.0 <= summary["band_dice"] <= 1.0 and 0.0 <= summary["embed_roc_auc"] <= 1.0


def test_ignore_mask_zero_gradient_leakage():
    """Verify arbitrary labels inside ignore_mask==1 produce EXACTLY zero loss & gradient change."""
    torch.manual_seed(7)
    cfg = SurfaceModelConfig(widths=(32, 24, 16, 16), embed_dim=16, embed_hidden=24, use_dummy_backbone=True)
    m_a = SurfaceModel(cfg, backbone_mode="all")
    m_b = SurfaceModel(cfg, backbone_mode="all")
    m_b.load_state_dict(m_a.state_dict())

    b, side = 2, 32
    ct = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    target_a = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    surface_a = torch.randint(0, 255, (b, side, side, side), dtype=torch.uint8)
    code_a = torch.ones((b, side, side, side), dtype=torch.uint8)
    normal_a = torch.zeros((b, 3, side, side, side), dtype=torch.int8)
    normal_a[:, 0] = 127
    curv_a = torch.zeros((b, side, side, side), dtype=torch.uint8)
    inst_a = torch.zeros((b, side // 2, side // 2, side // 2), dtype=torch.uint8)
    inst_a[:, :, :, 2:6] = 1
    inst_a[:, :, :, 8:12] = 2

    # Ignore the entire right half (x >= 16 at 1-vx => x2 >= 8 at 2-vx)
    ign = torch.zeros((b, side, side, side), dtype=torch.uint8)
    ign[:, :, :, 16:] = 1

    # Inject wildly corrupted targets strictly inside ign == 1
    target_b = target_a.clone()
    surface_b = surface_a.clone()
    code_b = code_a.clone()
    normal_b = normal_a.clone()
    curv_b = curv_a.clone()
    inst_b = inst_a.clone()
    target_b[ign > 0] = 255
    surface_b[ign > 0] = 255
    code_b[ign > 0] = 2
    normal_b[:, 0][ign > 0] = 0
    normal_b[:, 1][ign > 0] = 127
    curv_b[ign > 0] = 255
    inst_b[:, :, :, 8:] = 7  # bogus extra sheet strictly inside ignored 2-vx cells!

    adjs = [np.array([[1, 2]], dtype=np.uint8), np.array([[1, 2]], dtype=np.uint8)]
    sw = torch.tensor([1.0, 0.7], dtype=torch.float32)

    out_a = m_a.forward_train(ct)
    loss_a, stats_a = surface_model_loss(
        out_a, target_u8=target_a, surface_u8=surface_a, code_u8=code_a, normal_i8=normal_a,
        curv_u8=curv_a, inst_id_u8=inst_a, adj_pairs_batch=adjs, ignore_mask_u8=ign, sample_weights=sw,
    )
    loss_a.backward()

    out_b = m_b.forward_train(ct)
    loss_b, stats_b = surface_model_loss(
        out_b, target_u8=target_b, surface_u8=surface_b, code_u8=code_b, normal_i8=normal_b,
        curv_u8=curv_b, inst_id_u8=inst_b, adj_pairs_batch=adjs, ignore_mask_u8=ign, sample_weights=sw,
    )
    loss_b.backward()

    assert abs(float(loss_a.item()) - float(loss_b.item())) < 1e-6, f"Ignore mask leaked into loss! {stats_a} vs {stats_b}"
    for (na, pa), (nb, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        assert na == nb
        if pa.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6), f"Ignore mask leaked into grad of {na}!"


def test_ignore_mask_3d_augment_alignment():
    side = 16
    ct = np.zeros((side, side, side), dtype=np.uint8)
    ign = np.zeros((side, side, side), dtype=np.uint8)
    ct[3:6, 2:5, 10:13] = 200
    ign[3:6, 2:5, 10:13] = 1
    dummy = np.zeros((side, side, side), dtype=np.uint8)
    nrm = np.zeros((3, side, side, side), dtype=np.int8)
    half = np.zeros((side // 2, side // 2, side // 2), dtype=np.uint8)
    for fz in (False, True):
        for fy in (False, True):
            for fx in (False, True):
                for rk in range(4):
                    ct_a, _, _, _, _, _, _, ign_a = apply_3d_geometric_augment(
                        ct, dummy, dummy, dummy, nrm, dummy, half,
                        flip_axes=(fz, fy, fx), rot_k_xy=rk, ignore_mask=ign,
                    )
                    assert np.array_equal(ct_a > 0, ign_a > 0), f"ignore_mask misaligned for flip={(fz,fy,fx)}, rot={rk}"


def test_v2_multi_source_synth_hook_and_warmstart():
    """Verify WeightedMultiSourceDataset + synth_augment_fn + warm-start + channels_last_3d."""
    called = {"count": 0}

    def dummy_synth_fn(ct_src, pts_src, nrm_src, sid_src, rng, *, ignore_mask_src=None, out_side=128, margin=8):
        called["count"] += 1
        h = (ct_src.shape[0] - out_side) // 2
        ct_c = ct_src[h : h + out_side, h : h + out_side, h : h + out_side].copy()
        ign_c = ignore_mask_src[h : h + out_side, h : h + out_side, h : h + out_side].copy() if ignore_mask_src is not None else None
        return {
            "ct": ct_c,
            "inside": np.ones((out_side,) * 3, dtype=bool),
            "pts_zyx": pts_src - float(h),
            "nrm_xyz": nrm_src,
            "sid": sid_src,
            "ignore_mask": ign_c,
        }

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        d_gt = td_p / "gt"
        d_boot = td_p / "boot"
        d_gt.mkdir()
        d_boot.mkdir()

        yy, zz = np.meshgrid(np.linspace(56, 168, 60), np.linspace(56, 168, 60), indexing="ij")
        pts = np.stack([zz.ravel(), yy.ravel(), np.full(zz.size, 112.0)], axis=1).astype(np.float32)
        nrm = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
        sid = np.ones(len(pts), dtype=np.uint8)
        ct_src = np.full((224, 224, 224), 10, dtype=np.uint8)
        ct_src[:, :, 110:114] = 180
        ign_src = np.zeros((224, 224, 224), dtype=np.uint8)
        ign_src[:, :, :64] = 1
        targs = rasterize_all_targets(ct_src[48:176, 48:176, 48:176], pts - 48.0, nrm, sid, ignore_mask=ign_src[48:176, 48:176, 48:176])

        np.savez(
            d_gt / "PHerc0211_00000_00000_00000.npz",
            ct_src=ct_src, pts_zyx_f16=pts.astype(np.float16), pts_nrm_i8=(nrm * 127).astype(np.int8),
            pts_sid_u8=sid, scroll=np.array("PHerc0211"), sample_weight=np.float32(1.0), **targs,
        )
        np.savez(
            d_boot / "PHerc0211_00128_00000_00000.npz",
            ct_src=ct_src, pts_zyx_f16=pts.astype(np.float16), pts_nrm_i8=(nrm * 127).astype(np.int8),
            pts_sid_u8=sid, ignore_mask=ign_src[48:176, 48:176, 48:176], ignore_mask_src=ign_src,
            scroll=np.array("PHerc0211"), sample_weight=np.float32(0.7), **targs,
        )

        ds1 = SurfaceModelDataset(list(d_gt.glob("*.npz")), augment=True, p_compress=0.0, default_sample_weight=1.0, synth_augment_fn=dummy_synth_fn, p_synth=1.0)
        ds2 = SurfaceModelDataset(list(d_boot.glob("*.npz")), augment=True, p_compress=0.0, default_sample_weight=0.7, synth_augment_fn=dummy_synth_fn, p_synth=1.0)
        multi = WeightedMultiSourceDataset([ds1, ds2], [0.5, 0.5], epoch_length=4)
        batch = collate_surface([multi[0], multi[1]])
        assert len(batch) == 11 and batch[9].shape == (2, 128, 128, 128) and batch[10].shape == (2,)
        assert called["count"] == 2

        # Warm-start + upper6 + enable_grad_checkpointing + enable_channels_last_3d check
        cfg = SurfaceModelConfig(widths=(32, 24, 16, 16), embed_dim=16, embed_hidden=24, use_dummy_backbone=True)
        m = SurfaceModel(cfg, backbone_mode="upper6")
        ckpt_p = td_p / "r1_ema.pt"
        m.save_checkpoint(ckpt_p)
        m2 = load_surface_model(ckpt_p, device="cpu")
        m2.enable_grad_checkpointing(True)
        m2.set_backbone_trainable("upper6")
        m2.enable_channels_last_3d()
        m2.train()
        x = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
        out = m2.forward_train(x)
        assert out["band"].shape == (1, 1, 32, 32, 32) and out["embed"].shape == (1, 16, 16, 16, 16)


def test_exclude_val_dir_filter_and_v2_1545_preset():
    try:
        from v2_data.data_mix_presets import PRESETS
    except ImportError:
        from work.v2_data.data_mix_presets import PRESETS

    assert "v2_1545" in PRESETS
    tot_prob = sum(p for _, p, _, _ in PRESETS["v2_1545"])
    assert abs(tot_prob - 1.0) < 1e-6, f"v2_1545 probs should sum to 1.0, got {tot_prob}"
    assert all("bootstrap" not in rel for rel, _, _, _ in PRESETS["v2_1545"]), "v2_1545 must be clean GT only!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        val_dir = td_p / "val_pherc1545"
        train_dir = td_p / "train"
        val_dir.mkdir()
        train_dir.mkdir()

        # Val window at low_xyz=(2000, 3000, 10000), core=[10000, 10128), guard=256 -> forbidden Z=[9744, 10384)
        # Train window has halo=48 (224^3):
        #   - lz=9568 -> [9520, 9744) -> JUST outside (allowed!)
        #   - lz=9569 -> [9521, 9745) -> overlaps guard by 1 vx (MUST be excluded!)
        #   - lz=10000 -> exact duplicate (MUST be excluded!)
        #   - PHerc0211 at same coords -> different scroll (allowed!)
        (val_dir / "PHerc1545_02000_03000_10000.npz").touch()
        p_ok_edge = train_dir / "PHerc1545_02000_03000_09568.npz"
        p_leak_1vx = train_dir / "PHerc1545_02000_03000_09569.npz"
        p_leak_dup = train_dir / "PHerc1545_02000_03000_10000.npz"
        p_ok_other = train_dir / "PHerc0211_02000_03000_10000.npz"
        for p in (p_ok_edge, p_leak_1vx, p_leak_dup, p_ok_other):
            p.touch()

        exclusions = build_exclusions_from_val_dirs([val_dir], guard=256)
        assert len(exclusions) == 1
        kept, excl = filter_paths_against_exclusions([p_ok_edge, p_leak_1vx, p_leak_dup, p_ok_other], exclusions)
        assert set(kept) == {p_ok_edge, p_ok_other}, f"Unexpected kept: {kept}"
        assert set(excl) == {p_leak_1vx, p_leak_dup}, f"Unexpected excl: {excl}"

        verify_zero_leakage_against_exclusions(kept, exclusions)
        try:
            verify_zero_leakage_against_exclusions([p_leak_1vx], exclusions)
            raise AssertionError("Expected spatial leakage AssertionError!")
        except AssertionError as e:
            assert "SPATIAL LEAKAGE" in str(e)


def test_bf16_master_adamw_foreach_ema_and_97split_parity():
    try:
        from surface_model.train import BF16MasterAdamW, _foreach_ema_update
    except ImportError:
        from work.surface_model.train import BF16MasterAdamW, _foreach_ema_update

    torch.manual_seed(0)
    cfg = SurfaceModelConfig(widths=(32, 24, 16, 16), embed_dim=8, embed_hidden=16, use_dummy_backbone=True)
    m = SurfaceModel(cfg, backbone_mode="all").eval()
    ct = torch.randint(0, 255, (2, 32, 32, 32), dtype=torch.uint8)
    # Direct ResBlock3d 97=96+1 algebraic split parity (< 1e-5) + full model parity
    xb = torch.randn(1, 2 * cfg.widths[3] + 1, 16, 16, 16)
    with torch.no_grad():
        yb_split = m.decoder.block0a(xb)
        o_split = m.forward_fused(ct)
        m.decoder.block0a.split_in_channels = None
        yb_full = m.decoder.block0a(xb)
        o_full = m.forward_fused(ct)
    assert (yb_split - yb_full).abs().max().item() < 1e-5, f"block0a split mismatch: {(yb_split - yb_full).abs().max().item()}"
    assert (o_split[0] - o_full[0]).abs().max().item() < 1e-5, "band split mismatch"
    assert (o_split[2] - o_full[2]).abs().max().item() < 1e-5, "embed split mismatch"
    assert (o_split[1] - o_full[1]).abs().max().item() < 1e-3, "normal split mismatch"
    m.decoder.block0a.split_in_channels = 2 * cfg.widths[3]

    # Verify BF16MasterAdamW + _foreach_ema_update on CPU BF16 dummy model
    m_bf16 = SurfaceModel(cfg, backbone_mode="all").to(dtype=torch.bfloat16)
    m_bf16.set_backbone_trainable("all")
    ema = {k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone() for k, v in m_bf16.state_dict().items()}
    pg = m_bf16.build_param_groups(lr_decoder=1e-3, lr_backbone=1e-4)
    opt = BF16MasterAdamW(pg, fused=False)
    m_bf16.train()
    opt.zero_grad()
    out = m_bf16.forward_train(ct)
    loss = out["band"].mean() + out["normal"].mean() + out["embed"].mean() + out["surface"].mean()
    loss.backward()
    before_w = opt.master_params[0].detach().clone()
    opt.step_with_clip(max_norm=1.0)
    assert not torch.allclose(before_w, opt.master_params[0]), "BF16MasterAdamW did not update master params"
    _foreach_ema_update(ema, m_bf16.state_dict(), decay=0.9)
    assert ema["decoder.band_head.0.weight"].dtype == torch.float32

    # Verify hardware auto-detection profile & portable fallback
    try:
        from surface_model.train import detect_hardware_profile
    except ImportError:
        from work.surface_model.train import detect_hardware_profile
    p_cpu = detect_hardware_profile(torch.device("cpu"), requested="auto")
    assert p_cpu["tier"] == "portable" and not p_cpu["recommend_bf16_master"]
    p_gh = detect_hardware_profile(torch.device("cpu"), requested="gh200")
    assert p_gh["tier"] == "gh200" and p_gh["recommend_bf16_master"] and p_gh["max_unckpt_bs"] == 8
    p_h100 = detect_hardware_profile(torch.device("cpu"), requested="h100")
    assert p_h100["tier"] == "h100" and p_h100["max_unckpt_bs"] == 6

    # Verify hopper_train_kernels portable fallback on CPU (and Triton SM90 parity when on Hopper GPU)
    try:
        from surface_model.hopper_train_kernels import enable_hopper_ndhwc_decoder, triton_group_norm_silu
    except ImportError:
        from work.surface_model.hopper_train_kernels import enable_hopper_ndhwc_decoder, triton_group_norm_silu
    gn_cpu = torch.nn.GroupNorm(4, 16)
    xc = torch.randn(1, 16, 8, 8, 8, requires_grad=True)
    skc = torch.randn(1, 16, 8, 8, 8, requires_grad=True)
    yc = triton_group_norm_silu(xc, gn_cpu, skip=skc, apply_silu=True, c_out=32)
    assert yc.shape == (1, 32, 8, 8, 8)
    yc_ref = torch.nn.functional.silu(gn_cpu(xc) + skc)
    assert torch.allclose(yc[:, :16], yc_ref, atol=1e-5)
    assert (yc[:, 16:] == 0).all()
    assert enable_hopper_ndhwc_decoder(m) is False  # CPU cleanly falls back to False


if __name__ == "__main__":
    test_zero_leakage_holdout()
    print("[PASS] test_zero_leakage_holdout")
    test_compression_invertibility_void_first_and_covariant_normals()
    print("[PASS] test_compression_invertibility_void_first_and_covariant_normals")
    test_3d_rotation_and_flip_normal_equivariance()
    print("[PASS] test_3d_rotation_and_flip_normal_equivariance")
    test_model_forward_backward_llrd_and_fused_contract()
    print("[PASS] test_model_forward_backward_llrd_and_fused_contract")
    test_ignore_mask_zero_gradient_leakage()
    print("[PASS] test_ignore_mask_zero_gradient_leakage")
    test_ignore_mask_3d_augment_alignment()
    print("[PASS] test_ignore_mask_3d_augment_alignment")
    test_v2_multi_source_synth_hook_and_warmstart()
    print("[PASS] test_v2_multi_source_synth_hook_and_warmstart")
    test_exclude_val_dir_filter_and_v2_1545_preset()
    print("[PASS] test_exclude_val_dir_filter_and_v2_1545_preset")
    test_bf16_master_adamw_foreach_ema_and_97split_parity()
    print("[PASS] test_bf16_master_adamw_foreach_ema_and_97split_parity")
    print("ALL SURFACE-MODEL V2 UNIT TESTS PASSED (9/9)!")
