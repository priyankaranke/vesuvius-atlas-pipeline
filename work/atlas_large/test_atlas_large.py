"""Comprehensive unit tests for Phase 3A `work/atlas_large/`.

Covers:
1. Strict zero-leakage holdout verification (scroll-level + calibration slab bbox + guard band +
   val_bbox + guard band, checking the FULL 224^3 source fetch context).
2. Monotone void-first geometric compression augmentation (`SheetCompaction`):
   - Invertibility (`output_points(source_coordinates(p)) == p` to < 0.05 vx).
   - Void-first property (air gaps shrink MORE than papyrus sheets).
   - Exact covariant normal transformation (`n' = normalize(J^{-T} n)`) vs numerical warped-quad normal.
   - End-to-end GT preservation: compressed adjacent sheets trigger `code=2` & `adj_pairs` accurately.
3. 3D geometric augmentation normal equivariance across ALL 8 flip combinations & ALL 4 XY rotations.
4. `AtlasLarge` forward/backward + LLRD param groups + gradient flow from 2-vx embed loss to backbone +
   checkpoint round-trip + `load_atlas_large` / `forward_fused` contract parity!
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

try:
    from atlas_large.compression import SheetCompaction
    from atlas_large.losses import ValidationAccumulator, atlas_large_loss
    from atlas_large.model import AtlasLarge, AtlasLargeConfig, compute_13dir_affinities, load_atlas_large
    from atlas_large.prepare_dataset import (
        DEFAULT_EXCLUDE_BBOXES,
        DEFAULT_VAL_BBOXES,
        ExclusionBox,
        assert_zero_leakage,
        window_overlaps_exclusion,
    )
    from atlas_large.targets import apply_3d_geometric_augment, rasterize_all_targets
except ImportError:
    from work.atlas_large.compression import SheetCompaction
    from work.atlas_large.losses import ValidationAccumulator, atlas_large_loss
    from work.atlas_large.model import AtlasLarge, AtlasLargeConfig, compute_13dir_affinities, load_atlas_large
    from work.atlas_large.prepare_dataset import (
        DEFAULT_EXCLUDE_BBOXES,
        DEFAULT_VAL_BBOXES,
        ExclusionBox,
        assert_zero_leakage,
        window_overlaps_exclusion,
    )
    from work.atlas_large.targets import apply_3d_geometric_augment, rasterize_all_targets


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
    cfg = AtlasLargeConfig(widths=(32, 24, 16, 16), embed_dim=16, embed_hidden=24, use_dummy_backbone=True)
    model = AtlasLarge(cfg, backbone_mode="all")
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

    loss, stats = atlas_large_loss(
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
    loss_emb_only, _ = atlas_large_loss(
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

    # Checkpoint save + load_atlas_large fused contract parity test
    model.eval()
    with torch.inference_mode():
        b_ref, n_ref, e_ref = model.forward_fused(ct)
        aff_ref = compute_13dir_affinities(e_ref)
        assert aff_ref.shape == (b, 13, side // 2, side // 2, side // 2)
        assert float(aff_ref.min()) >= 0.0 and float(aff_ref.max()) <= 1.0

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "atlas_large_test.pt"
        model.save_checkpoint(ckpt_p, meta={"test": True})
        loaded = load_atlas_large(ckpt_p, device="cpu")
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


if __name__ == "__main__":
    test_zero_leakage_holdout()
    print("[PASS] test_zero_leakage_holdout")
    test_compression_invertibility_void_first_and_covariant_normals()
    print("[PASS] test_compression_invertibility_void_first_and_covariant_normals")
    test_3d_rotation_and_flip_normal_equivariance()
    print("[PASS] test_3d_rotation_and_flip_normal_equivariance")
    test_model_forward_backward_llrd_and_fused_contract()
    print("[PASS] test_model_forward_backward_llrd_and_fused_contract")
    print("ALL ATLAS-LARGE UNIT TESTS PASSED!")
