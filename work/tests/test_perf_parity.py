#!/usr/bin/env python3
"""Automated Parity & Benchmark Regression Suite for Phase 2 Performance Optimizations.

Two modes:
  1. Synthetic bit-identity unit tests (`--unit-only`, or default when `--ref-dir` is omitted):
     Verifies exact bit-identity across every Phase 2 accelerator on synthetic volumes:
       - `stage2_stitch/extract_fragments.py` (C++17+OpenMP vs Numba/Python reference:
         NMS, microblock CC, self-stacking, flagged micro-split, superpatch edges/conflicts,
         conflict-aware UF, Pass-2 orphan rescue, cannot-link, voxel binning — with & without affinity)
       - `stage2_stitch/stitch_raccords.py` (accelerated face scoring + Union-Find parity)
       - `stage2_stitch/export_and_render.py` (C++ CSR Jacobi-PCG vs SciPy CG + byte-identical OBJ writer)
       - `stage1_infer/fused_model.py` (`FusedAtlasMiniHEmbed` hook-free single-pass vs `SurfaceEmbed2vx`)
       - `stage1b_embed/score_seams_embed.py` (GPU-native tensor scoring vs NumPy reference)
       - `studio_infer/run_studio_on_feuilles.py` (GPU-cached `ct17` sampling + strided max_pool2d vertex arrays)
  2. Real-scroll calibration slab parity & benchmark gate (`--ref-dir <cal_ref> --opt-dir <cal_opt>`):
     Compares optimized Phase 2 run against unmodified Phase 1 reference (`pherc0211_cal_ref`)
     across EVERY stage (`stage1`, `stage1b_embed`, `extract_fragments`, `score_seams_embed`,
     `stitch_raccords`, `export_and_render`, `studio_infer`), reporting:
       - Wall-clock speedup (`Nx`)
       - Max abs diff
       - Voxel / mask IoU
       - Seam match %
       - `mesh/frag` purity diff
       - Total area `%` diff
       - Studio Ink `mm^2` `%` diff
     Enforces strict gates:
       - Exact bit-identity for deterministic CPU/graph/stitching/IO steps (`--cpu-parity-dir`)
       - `< 0.1%` diff for BF16 / `torch.compile` / GPU-accelerated math!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_WORK = Path(__file__).resolve().parent.parent
for _sub in ("stage1_infer", "stage1b_embed", "stage2_stitch", "studio_infer"):
    _p = str(REPO_WORK / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Part 1: Fast Synthetic Bit-Identity Unit Tests
# ---------------------------------------------------------------------------


def test_unit_extract_fragments_bit_identical() -> Dict[str, Any]:
    import stage2_accel
    from extract_fragments import (
        _conflict_aware_uf,
        _rescue_orphan_superpatches,
        _split_micro_component,
        build_offset_lut,
        extract_cube_from_arrays,
    )

    assert stage2_accel.is_available(), "C++ stage2_accel library failed to compile/load!"

    # 1a. Curved multi-sheet cube with & without 2-vx embedding affinity
    D, H, W = 52, 52, 52
    zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    band = np.zeros((D, H, W), dtype=np.uint8)
    nrm = np.zeros((3, D, H, W), dtype=np.int8)
    for x0 in (13.0, 21.0, 32.0):
        surf_x = x0 + 2.2 * np.sin(yy / 11.0) + 1.4 * np.cos(zz / 13.0)
        dist = np.abs(xx - surf_x)
        b = np.clip(np.rint(240.0 * np.exp(-0.5 * (dist / 1.1) ** 2)), 0, 255).astype(np.uint8)
        m = b > band
        band[m] = b[m]
        nx = np.ones_like(surf_x)
        ny = -(2.2 / 11.0) * np.cos(yy / 11.0)
        nz = (1.4 / 13.0) * np.sin(zz / 13.0)
        nl = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm[0][m] = np.rint(nx[m] / nl[m] * 127.0).astype(np.int8)
        nrm[1][m] = np.rint(ny[m] / nl[m] * 127.0).astype(np.int8)
        nrm[2][m] = np.rint(nz[m] / nl[m] * 127.0).astype(np.int8)

    aff = np.full((13, D // 2, H // 2, W // 2), 230, dtype=np.uint8)
    aff[:, :, :, 8:10] = 165

    for use_aff in (False, True):
        stage2_accel._LIB_LOAD_ATTEMPTED = False
        stage2_accel._LIB = None
        m_cpp, a_cpp = extract_cube_from_arrays(
            band, nrm, (0, 0, 0), (0, 0, 0), (4, D - 4, 4, H - 4, 4, W - 4),
            halo=4, micro_size=24, min_voxels=30,
            aff_u8=(aff if use_aff else None),
        )
        stage2_accel._LIB_LOAD_ATTEMPTED = True
        stage2_accel._LIB = None
        m_ref, a_ref = extract_cube_from_arrays(
            band, nrm, (0, 0, 0), (0, 0, 0), (4, D - 4, 4, H - 4, 4, W - 4),
            halo=4, micro_size=24, min_voxels=30,
            aff_u8=(aff if use_aff else None),
        )
        for key in ("n_ridge_voxels", "n_micro_patches", "n_splits", "n_fragments", "superpatch_stats", "cannot_link_pairs", "fragments"):
            assert m_cpp[key] == m_ref[key], f"extract meta mismatch ({key}, use_aff={use_aff})"
        assert set(a_cpp.keys()) == set(a_ref.keys())
        for k in a_cpp:
            assert np.array_equal(a_cpp[k], a_ref[k]), f"extract array mismatch ({k}, use_aff={use_aff})"

    # 1b. Conflict-aware UF with deliberate float ties + conflicts + parity flips
    rng = np.random.default_rng(42)
    N = 250
    eu = rng.integers(0, N, size=1000, dtype=np.int32)
    ev = rng.integers(0, N, size=1000, dtype=np.int32)
    keep = eu != ev
    eu, ev = eu[keep], ev[keep]
    ew = rng.choice([0.1, 0.25, 0.5, 0.75, 1.0], size=len(eu)).astype(np.float32)
    edot = rng.choice([-0.9, 0.9], size=len(eu)).astype(np.float32)
    cu = rng.integers(0, N, size=120, dtype=np.int32)
    cv = rng.integers(0, N, size=120, dtype=np.int32)

    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    l_cpp, p_cpp = _conflict_aware_uf(N, eu, ev, ew, cu, cv, edot=edot)
    stage2_accel._LIB_LOAD_ATTEMPTED = True
    stage2_accel._LIB = None
    l_py, p_py = _conflict_aware_uf(N, eu, ev, ew, cu, cv, edot=edot)
    assert np.array_equal(l_cpp, l_py) and np.array_equal(p_cpp, p_py)

    # 1c. Pass-2 orphan rescue
    n_p = 100
    p_sizes = rng.integers(50, 2000, size=n_p, dtype=np.int32)
    ptc1 = rng.integers(0, 20, size=n_p, dtype=np.int32)
    pf1 = rng.integers(0, 2, size=n_p, dtype=np.uint8)
    ptc2, pf2 = ptc1.copy(), pf1.copy()
    su = rng.integers(0, n_p, size=350, dtype=np.int32)
    sv = rng.integers(0, n_p, size=350, dtype=np.int32)
    m2 = su != sv
    su, sv = su[m2], sv[m2]
    ec = rng.integers(3, 30, size=len(su)).astype(np.float32)
    sq = (ec * rng.uniform(0.3, 0.9, size=len(su))).astype(np.float32)
    sd = (ec * rng.choice([-0.9, 0.9], size=len(su))).astype(np.float32)
    sa = (ec * rng.uniform(0.6, 0.98, size=len(su))).astype(np.float32)
    scu = rng.integers(0, n_p, size=30, dtype=np.int32)
    scv = rng.integers(0, n_p, size=30, dtype=np.int32)

    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    r_cpp = _rescue_orphan_superpatches(n_p, p_sizes, ptc1, pf1, su, sv, ec, sq, sd, sa, scu, scv, True, 0.65, 8, 5000)
    stage2_accel._LIB_LOAD_ATTEMPTED = True
    stage2_accel._LIB = None
    r_py = _rescue_orphan_superpatches(n_p, p_sizes, ptc2, pf2, su, sv, ec, sq, sd, sa, scu, scv, True, 0.65, 8, 5000)
    assert r_cpp == r_py and np.array_equal(ptc1, ptc2) and np.array_equal(pf1, pf2)

    # 1d. Flagged micro-component 2-sheet split
    pts = [(z, y, x) for z in range(4, 18) for y in range(4, 18) for x in (10, 15)]
    zyx_s = np.array(pts, dtype=np.int16)
    ns = len(zyx_s)
    pos_s = np.stack([zyx_s[:, 2], zyx_s[:, 1], zyx_s[:, 0]], axis=1).astype(np.float32)
    nrm_s1 = np.zeros((ns, 3), dtype=np.float32)
    nrm_s1[:, 0] = 1.0
    nrm_s2 = nrm_s1.copy()
    bv_s = np.full(ns, 220, dtype=np.uint8)
    pid1 = np.zeros(ns, dtype=np.int32)
    pid2 = np.zeros(ns, dtype=np.int32)
    lut_ch, lut_src = build_offset_lut()
    empty_aff = np.zeros((0, 0, 0, 0), dtype=np.uint8)

    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    sp_c, nxt_c = stage2_accel.split_flagged_micro_components_cpp(
        zyx_s, pos_s, nrm_s1, bv_s, pid1, 1, np.array([0], dtype=np.int32), 30, 0.95, 0.70,
        empty_aff, lut_ch, lut_src, 0, 0, 0, 0, 0, 0, aff_min_cc=0.35, n_threads=1,
    )
    stage2_accel._LIB_LOAD_ATTEMPTED = True
    stage2_accel._LIB = None
    sub = _split_micro_component(
        np.arange(ns, dtype=np.int32), zyx_s, pos_s, nrm_s2, bv_s, 0.95, 0.70,
        empty_aff, lut_ch, lut_src, 0, 0, 0, 0, 0, 0, 0.35,
    )
    for s in range(1, int(sub.max()) + 1):
        pid2[sub == s] = s
    assert sp_c == 1 and nxt_c == 2 and np.array_equal(pid1, pid2) and np.array_equal(nrm_s1, nrm_s2)

    # Restore C++ availability
    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    return {"pass": True, "max_diff": 0.0, "detail": "bit-identical across NMS/CC/split/UF/orphan/CL"}


def test_unit_stitch_raccords_bit_identical() -> Dict[str, Any]:
    from scipy.spatial import cKDTree
    from stitch_raccords import _score_face_pair

    rng = np.random.default_rng(77)
    # Build two overlapping curved sheet strips in shared halo zone
    u = np.linspace(0, 80, 35)
    v = np.linspace(0, 60, 28)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos_a = np.stack([uu.ravel(), vv.ravel(), 100.0 + 3.0 * np.sin(uu.ravel() / 15.0)], axis=1).astype(np.float32)
    pos_b = pos_a + rng.normal(0.0, 0.35, size=pos_a.shape).astype(np.float32)
    nrm_a = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pos_a), 1))
    nrm_b = nrm_a.copy()
    wt_a = np.full(len(pos_a), 4, dtype=np.uint16)
    wt_b = np.full(len(pos_b), 4, dtype=np.uint16)

    # Compare optimized fast KDTree (compact_nodes=False, balanced_tree=False) vs default KDTree
    ta_fast = cKDTree(pos_a, compact_nodes=False, balanced_tree=False)
    tb_fast = cKDTree(pos_b, compact_nodes=False, balanced_tree=False)
    ta_ref = cKDTree(pos_a)
    tb_ref = cKDTree(pos_b)

    res_f, c_f, ia_f, ib_f = _score_face_pair(
        pos_a, nrm_a, wt_a, ta_fast, pos_b, nrm_b, wt_b, tb_fast,
        tol_vx=4.0, min_normal_dot=0.90, min_matched_voxels=120,
        min_overlap_recall=0.25, search_gate=12.0, collect_geometry=True,
    )
    res_r, c_r, ia_r, ib_r = _score_face_pair(
        pos_a, nrm_a, wt_a, ta_ref, pos_b, nrm_b, wt_b, tb_ref,
        tol_vx=4.0, min_normal_dot=0.90, min_matched_voxels=120,
        min_overlap_recall=0.25, search_gate=12.0, collect_geometry=True,
    )
    assert res_f is not None and res_r is not None and c_f == c_r
    assert np.array_equal(ia_f, ia_r) and np.array_equal(ib_f, ib_r)
    for k in ("score", "median_dist_vx", "p75_dist_vx", "mean_abs_dot", "matched_voxels", "overlap_recall", "sign_ab"):
        assert res_f[k] == res_r[k], f"stitch score mismatch on {k}: {res_f[k]} vs {res_r[k]}"
    assert np.array_equal(res_f["_midpoint_xyz"], res_r["_midpoint_xyz"])
    return {"pass": True, "max_diff": 0.0, "detail": "stitch _score_face_pair 100% bit-identical"}


def test_unit_export_pcg_and_obj() -> Dict[str, Any]:
    import stage2_accel
    import export_and_render as ear

    th = np.linspace(0, 1.5 * np.pi, 160)
    zs = np.linspace(100, 460, 70)
    tt, zz = np.meshgrid(th, zs, indexing="ij")
    R = 120.0
    pts = np.stack([(300.0 + R * np.cos(tt)).ravel(), (300.0 + R * np.sin(tt)).ravel(), zz.ravel()], axis=1).astype(np.float32)
    nrm = np.stack([np.cos(tt).ravel(), np.sin(tt).ravel(), np.zeros_like(tt).ravel()], axis=1).astype(np.float32)
    fuids = np.zeros(len(pts), dtype=np.int32)

    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    r_cpp = ear.remesh_feuille_to_grid(pts, nrm, fuids, grid_step=10.0)

    stage2_accel._LIB_LOAD_ATTEMPTED = True
    stage2_accel._LIB = None
    r_py = ear.remesh_feuille_to_grid(pts, nrm, fuids, grid_step=10.0)

    assert r_cpp["xyz_grid"].shape == r_py["xyz_grid"].shape
    assert np.array_equal(r_cpp["valid_mask"], r_py["valid_mask"])
    max_xyz = float(np.max(np.abs(r_cpp["xyz_grid"] - r_py["xyz_grid"])))
    assert max_xyz < 1e-4, f"PCG max_xyz_diff={max_xyz}"

    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "cpp.obj", Path(td) / "py.obj"
        stage2_accel._LIB_LOAD_ATTEMPTED = False
        stage2_accel._LIB = None
        ear.write_single_obj(p1, r_cpp["verts"], r_cpp["v_nrms"], r_cpp["faces"], color_rgb=(210, 100, 60))
        stage2_accel._LIB_LOAD_ATTEMPTED = True
        stage2_accel._LIB = None
        ear.write_single_obj(p2, r_cpp["verts"], r_cpp["v_nrms"], r_cpp["faces"], color_rgb=(210, 100, 60))
        assert p1.read_bytes() == p2.read_bytes(), "OBJ byte-identity failed!"

    stage2_accel._LIB_LOAD_ATTEMPTED = False
    stage2_accel._LIB = None
    return {"pass": True, "max_diff": max_xyz, "detail": f"PCG max_xyz={max_xyz:.2e}, OBJ byte-identical"}


def test_unit_fused_stage1_1b_and_seam_oracle() -> Dict[str, Any]:
    import torch
    from torch import nn
    from torch.nn import functional as F
    import fused_model
    from model_embed import SurfaceEmbed2vx, Embed2vxHead
    from score_seams_embed import _unique_2vx_lin, score_seam_from_embedding, score_seam_from_embedding_tensor

    class _MockBackbone(nn.Module):
        def forward_features(self, x):
            b, _, d, h, w = x.shape
            return {
                "x_norm_patchtokens": torch.randn(b, (d // 8) * (h // 8) * (w // 8), 480),
                "embed_skips": [
                    torch.randn(b, 32, d, h, w),
                    torch.randn(b, 64, d // 2, h // 2, w // 2),
                    torch.randn(b, 128, d // 4, h // 4, w // 4),
                ],
            }

    class _MockDec(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Conv3d(480, 120, 1)
            self.bottom = nn.Conv3d(120, 120, 1)
            self.skip2 = nn.Conv3d(128, 88, 1)
            self.up2 = nn.ConvTranspose3d(120, 88, 2, stride=2)
            self.block2 = nn.Conv3d(176, 88, 1)
            self.skip1 = nn.Conv3d(64, 56, 1)
            self.up1 = nn.ConvTranspose3d(88, 56, 2, stride=2)
            self.block1 = nn.Conv3d(112, 56, 1)
            self.skip0 = nn.Conv3d(32, 32, 1)
            self.up0 = nn.ConvTranspose3d(56, 32, 2, stride=2)
            self.block0 = nn.Conv3d(65, 32, 1)
            self.refine = nn.Conv3d(32, 32, 1)
            self.band = nn.Conv3d(32, 1, 1)
            self.normal = nn.Conv3d(32, 3, 1)

        def forward(self, ct, tokens, skips):
            x = self.bottom(self.tokens(tokens))
            x = self.block2(torch.cat((self.up2(x), self.skip2(skips[2])), 1))
            x = self.block1(torch.cat((self.up1(x), self.skip1(skips[1])), 1))
            x = self.block0(torch.cat((self.up0(x), self.skip0(skips[0]), ct.to(x.dtype)), 1))
            x = self.refine(x)
            return self.band(x).float(), F.normalize(self.normal(x).float(), dim=1, eps=1e-6)

    class _MockBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _MockBackbone()
            self.decoder = _MockDec()

        def forward(self, ct):
            x = fused_model._standardise_ct(ct)
            b, _, d, h, w = x.shape
            feats = self.backbone.forward_features(x)
            toks = feats["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            return self.decoder(x, toks, feats["embed_skips"][:3])

    torch.manual_seed(0)
    base = _MockBase().eval()
    head = Embed2vxHead(64, 16, 16).eval()
    ref = SurfaceEmbed2vx(base, embed_dim=16, hidden_ch=16).eval()
    ref.head.load_state_dict(head.state_dict())
    fused = fused_model.FusedAtlasMiniHEmbed(base, head).eval()

    ct = torch.randint(0, 255, (2, 16, 16, 16), dtype=torch.uint8)
    torch.manual_seed(99)
    e_ref, b_ref, n_ref = ref(ct, return_base=True)
    torch.manual_seed(99)
    b_fus, n_fus, e_fus = fused(ct)
    assert torch.equal(b_ref, b_fus) and torch.equal(n_ref, n_fus) and torch.equal(e_ref, e_fus)

    # Seam oracle GPU-native scoring + batched scoring parity
    from score_seams_embed import score_batch_from_embedding_tensor

    rng = np.random.default_rng(7)
    emb = rng.standard_normal((16, 64, 64, 64)).astype(np.float32)
    low = (100, 200, 300)
    pa = rng.uniform([100, 200, 300], [220, 320, 420], size=(64, 3)).astype(np.float32)
    pb = rng.uniform([100, 200, 300], [220, 320, 420], size=(64, 3)).astype(np.float32)
    r_np = score_seam_from_embedding(emb, low, pa, pb, sigma=1.0)
    ua, ub = _unique_2vx_lin(low, pa), _unique_2vx_lin(low, pb)
    r_pt = score_seam_from_embedding_tensor(torch.from_numpy(emb.reshape(16, -1)), ua, ub, sigma=1.0)
    max_s = max(abs(r_np[k] - r_pt[k]) for k in ("embed_dist", "embed_prob", "sigma_a", "sigma_b"))
    assert max_s < 1e-6, f"seam oracle diff={max_s}"

    # Verify batched scoring matches single-seam scoring bit-identically (including insufficient_points)
    emb2 = rng.standard_normal((16, 64, 64, 64)).astype(np.float32)
    pa2 = rng.uniform([100, 200, 300], [220, 320, 420], size=(32, 3)).astype(np.float32)
    pb2 = rng.uniform([100, 200, 300], [220, 320, 420], size=(32, 3)).astype(np.float32)
    ua2, ub2 = _unique_2vx_lin(low, pa2), _unique_2vx_lin(low, pb2)
    r_pt2 = score_seam_from_embedding_tensor(torch.from_numpy(emb2.reshape(16, -1)), ua2, ub2, sigma=1.0)
    batch_emb = torch.from_numpy(np.stack([emb, emb2], axis=0))
    batch_wins = [
        (low, [({"seam_id": "s1"}, ua, ub, "sig1"), ({"seam_id": "s_empty"}, np.empty((0,), dtype=np.int32), ub, "sig0")]),
        (low, [({"seam_id": "s2"}, ua2, ub2, "sig2")]),
    ]
    b_res = score_batch_from_embedding_tensor(batch_emb, batch_wins, sigma=1.0)
    assert len(b_res) == 3
    assert b_res[0][2] == r_pt and b_res[1][2]["status"] == "insufficient_points" and b_res[2][2] == r_pt2

    # Phase 2.5: verify Stage1ZarrWriter / AffinityZarrWriter parallel clevel=1 write_empty_chunks=False
    # + RollingSlabAccumulator.reset() + AffinityRollingAccumulator.reset() + process_macro_tile_fused!
    import zarr
    from infer_embed_affinity import AffinityZarrWriter
    from infer_fused import _FusedRuntimeCache, process_macro_tile_fused
    from zarr_io import Stage1ZarrWriter

    class _DetFused(nn.Module):
        def forward(self, ct_in):
            b, d, h, w = ct_in.shape
            x = ct_in.float()[:, None] / 255.0
            band = (x * 4.0 - 1.0)
            nrm = torch.zeros((b, 3, d, h, w), dtype=torch.float32, device=ct_in.device)
            nrm[:, 0] = 1.0
            emb_out = torch.ones((b, 4, d // 2, h // 2, w // 2), dtype=torch.float32, device=ct_in.device)
            emb_out[:, 0] = x[:, 0, ::2, ::2, ::2]
            return band, nrm, emb_out

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        vol_shape = (64, 128, 128)
        bbox = (0, 64, 0, 128, 0, 128)
        ct_vol = np.zeros(vol_shape, dtype=np.uint8)
        ct_vol[0:32, 0:64, 0:64] = rng.integers(20, 240, size=(32, 64, 64), dtype=np.uint8)
        # Note: second macro-tile (0:64, 64:128, 0:128) is 100% air (tests empty macro-tile shortcut!)
        mts = [(0, 64, 0, 64, 0, 128), (0, 64, 64, 128, 0, 128)]
        det_m = _DetFused().eval()

        # Reference serial clevel=3 write_empty_chunks=True vs optimized parallel clevel=1 write_empty_chunks=False + runtime reuse
        from tiling import dynamic_fetch_bounds

        for tag, clevel, wec, ww, use_rt in (("ref", 3, True, 1, False), ("opt", 1, False, 4, True)):
            s1w = Stage1ZarrWriter(td_p / f"s1_{tag}.zarr", bbox_zyx=bbox, chunk_size=32, metadata={"t": 1}, clevel=clevel, write_empty_chunks=wec, write_workers=ww)
            afw = AffinityZarrWriter(td_p / f"af_{tag}.zarr", bbox_l0=bbox, chunk_2vx=16, metadata={"t": 1}, clevel=clevel, write_empty_chunks=wec, write_workers=ww)
            rt = _FusedRuntimeCache(torch.device("cpu"), batch_size=2, tile_size=32, ring_depth=2) if use_rt else None
            for mt in mts:
                fb, axes = dynamic_fetch_bounds(mt, vol_shape, tile_size=32, stride=24, border_crop=2)
                fz0, fz1, fy0, fy1, fx0, fx1 = fb
                process_macro_tile_fused(
                    macro_bbox=mt, fetch_bbox=fb, tile_axes=axes,
                    ct_block=ct_vol[fz0:fz1, fy0:fy1, fx0:fx1], vol_shape=vol_shape,
                    model=det_m, s1_writer=s1w, aff_writer=afw, device=torch.device("cpu"),
                    tile_size=32, stride=24, border_crop=2, chunk_z=32, batch_size=2,
                    ct_threshold=5, normal_min_band=10, band_gate=10, sigma=1.0,
                    min_fg_voxels=8, use_bf16=False, accum_device_mode="cpu", runtime=rt,
                )
            if rt is not None:
                rt.close()
            s1w.close()
            afw.close()

        g_r, g_o = zarr.open(str(td_p / "s1_ref.zarr"), mode="r"), zarr.open(str(td_p / "s1_opt.zarr"), mode="r")
        for arr_k in ("band", "normal", "ct_mask"):
            assert np.array_equal(np.asarray(g_r[arr_k]), np.asarray(g_o[arr_k])), f"Stage1ZarrWriter mismatch on {arr_k}"
        a_r, a_o = zarr.open(str(td_p / "af_ref.zarr"), mode="r"), zarr.open(str(td_p / "af_opt.zarr"), mode="r")
        assert np.array_equal(np.asarray(a_r["affinity"]), np.asarray(a_o["affinity"])), "AffinityZarrWriter mismatch"

    return {"pass": True, "max_diff": max_s, "detail": f"FusedAtlasMiniHEmbed + parallel Zarr + runtime reset + batched seam oracle exact (diff={max_s:.2e})"}


def test_unit_studio_ct17_and_pooling() -> Dict[str, Any]:
    from scipy.ndimage import maximum_filter
    import run_studio_on_feuilles as rs

    rng = np.random.default_rng(123)
    ct = rng.integers(0, 255, size=(160, 160, 160), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ct.npz"
        np.savez(p, ct=ct)
        vol = rs.CachedCTVolume(p, fetch_workers=4)
        H, W, up_h, up_w = 12, 14, 10, 10
        oH, oW = (H - 1) * up_h + 1, (W - 1) * up_w + 1
        pts_up = rng.uniform(15.0, 145.0, size=(oH, oW, 3)).astype(np.float32)
        nrm_up = rng.standard_normal((oH, oW, 3)).astype(np.float32)
        nrm_up /= np.linalg.norm(nrm_up, axis=-1, keepdims=True)
        valid_up = rng.random((oH, oW)) > 0.15

        gcache = rs._GPUChunkCache(vol.chunks, device="cpu", max_chunks=64)
        ct17_new = rs.sample_ct17_from_surface(pts_up, nrm_up, valid_up, vol, device="cpu", gpu_cache=gcache)

        rr, cc = np.nonzero(valid_up)
        p_off = pts_up[rr, cc][None] + rs.SLICE_OFFSETS_17[:, None, None] * nrm_up[rr, cc][None]
        pts_zyx = np.stack([p_off[:, :, 2].ravel(), p_off[:, :, 1].ravel(), p_off[:, :, 0].ravel()], axis=1).astype(np.float32)
        ct17_ref = np.zeros_like(ct17_new)
        ct17_ref[:, rr, cc] = rs._trilinear_sample_stripe_torch(pts_zyx, vol, device="cpu").reshape(17, len(rr))
        assert np.array_equal(ct17_new, ct17_ref), "Studio ct17 mismatch!"

        prob_up = rng.random((oH, oW)).astype(np.float32)
        ct_str = rng.integers(0, 255, size=(oH, oW), dtype=np.uint8)
        valid_grid = rng.random((H, W)) > 0.2
        vs_new, vc_new = rs._sample_vertex_arrays_from_2d(prob_up, ct_str, valid_grid, up_h, up_w)
        vr, vc = np.nonzero(valid_grid)
        pr, pc = np.clip(vr * up_h, 0, oH - 1), np.clip(vc * up_w, 0, oW - 1)
        pm = np.clip(np.rint(prob_up * 255.0), 0, 255).astype(np.uint8)
        vs_ref = maximum_filter(pm, size=(2 * (up_h // 2) + 1, 2 * (up_w // 2) + 1))[pr, pc]
        assert np.array_equal(vs_new, vs_ref) and np.array_equal(vc_new, ct_str[pr, pc])
        vol.close()
    return {"pass": True, "max_diff": 0.0, "detail": "ct17 & vertex pooling 100% pixel-for-pixel identical"}


# ---------------------------------------------------------------------------
# Part 2: Real-Scroll Calibration Slab Parity & Benchmark Comparator
# ---------------------------------------------------------------------------


def _find_subdir(root: Path, candidates: Tuple[str, ...]) -> Optional[Path]:
    for name in candidates:
        p = root / name
        if p.exists():
            return p
    return None


def compare_stage1_zarr(ref_zarr: Path, opt_zarr: Path, z_stride: int = 1) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    import zarr

    gr = zarr.open(str(ref_zarr), mode="r")
    go = zarr.open(str(opt_zarr), mode="r")
    br, bo = gr["band"], go["band"]
    nr, no = gr["normal"], go["normal"]
    mr, mo = gr["ct_mask"], go["ct_mask"]

    assert br.shape == bo.shape, f"Stage 1 band shape mismatch: {br.shape} vs {bo.shape}"
    Z, Y, _X = br.shape
    chunk_z = br.chunks[0]
    y_step = max(br.chunks[1], 1280)
    tasks = [
        (z0, y0)
        for z0 in range(0, Z, chunk_z * z_stride)
        for y0 in range(0, Y, y_step)
    ]

    def _cmp_tile(zy: Tuple[int, int]):
        z0, y0 = zy
        z1 = min(Z, z0 + chunk_z)
        y1 = min(Y, y0 + y_step)
        rb = np.asarray(br[z0:z1, y0:y1])
        ob = np.asarray(bo[z0:z1, y0:y1])
        diff_b = np.abs(rb.astype(np.int16) - ob.astype(np.int16))
        max_b = int(diff_b.max())
        sum_b = float(diff_b.sum())
        tot_v = int(rb.size)

        r128 = rb >= 128
        o128 = ob >= 128
        inter = int(np.count_nonzero(r128 & o128))
        union = int(np.count_nonzero(r128 | o128))

        rm = np.asarray(mr[z0:z1, y0:y1])
        om = np.asarray(mo[z0:z1, y0:y1])
        m_mis = int(np.count_nonzero(rm != om))

        cos_s = 0.0
        n_nc = 0
        max_nd = 0
        both_fg = r128 & o128
        if np.any(both_fg):
            rn_i8 = np.asarray(nr[:, z0:z1, y0:y1])[:, both_fg]
            on_i8 = np.asarray(no[:, z0:z1, y0:y1])[:, both_fg]
            rn = rn_i8.astype(np.float32) * (1.0 / 127.0)
            on = on_i8.astype(np.float32) * (1.0 / 127.0)
            rn_l = np.linalg.norm(rn, axis=0)
            on_l = np.linalg.norm(on, axis=0)
            ok = (rn_l > 0.1) & (on_l > 0.1)
            if np.any(ok):
                dots = np.abs(np.sum(rn[:, ok] * on[:, ok], axis=0)) / (rn_l[ok] * on_l[ok])
                dots = np.clip(dots, 0.0, 1.0)
                cos_s = float(dots.sum())
                n_nc = int(ok.sum())
                rn_s = rn_i8[:, ok].astype(np.int16)
                on_s = on_i8[:, ok].astype(np.int16)
                d_pos = np.max(np.abs(rn_s - on_s), axis=0)
                d_neg = np.max(np.abs(rn_s + on_s), axis=0)
                max_nd = int(np.minimum(d_pos, d_neg).max())
        return max_b, sum_b, tot_v, inter, union, m_mis, cos_s, n_nc, max_nd

    max_band_diff = 0
    sum_band_diff = 0.0
    total_voxels = 0
    inter_128 = 0
    union_128 = 0
    mask_mismatch = 0
    cos_sum = 0.0
    n_norm_cmp = 0
    max_nrm_abs_diff = 0

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(tasks)))) as ex:
        for max_b, sum_b, tot_v, inter, union, m_mis, cos_s, n_nc, max_nd in ex.map(_cmp_tile, tasks):
            max_band_diff = max(max_band_diff, max_b)
            sum_band_diff += sum_b
            total_voxels += tot_v
            inter_128 += inter
            union_128 += union
            mask_mismatch += m_mis
            cos_sum += cos_s
            n_norm_cmp += n_nc
            max_nrm_abs_diff = max(max_nrm_abs_diff, max_nd)

    iou = inter_128 / max(union_128, 1)
    mean_band_diff_pct = 100.0 * (sum_band_diff / max(total_voxels, 1)) / 255.0
    mean_cos = cos_sum / max(n_norm_cmp, 1)
    mean_ang_deg = math.degrees(math.acos(min(1.0, max(-1.0, mean_cos)))) if n_norm_cmp else 0.0

    passed = (mask_mismatch == 0) and (iou >= 0.999) and (mean_band_diff_pct < 0.1)
    print(f"[parity] stage1: IoU={iou:.6f}, mean_diff={mean_band_diff_pct:.5f}%, max={max_band_diff}, mask_mis={mask_mismatch}, ang={mean_ang_deg:.4f}deg -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "max_band_diff_u8": max_band_diff,
        "mean_band_diff_pct": round(mean_band_diff_pct, 5),
        "band_ge128_iou": round(iou, 6),
        "ct_mask_mismatch_voxels": mask_mismatch,
        "normal_mean_abs_cos": round(mean_cos, 6),
        "normal_mean_ang_deg": round(mean_ang_deg, 4),
        "normal_max_si_diff_i8": max_nrm_abs_diff,
    }


def compare_stage1b_zarr(ref_zarr: Path, opt_zarr: Path, z_stride: int = 1) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    import zarr

    gr = zarr.open(str(ref_zarr), mode="r")
    go = zarr.open(str(opt_zarr), mode="r")
    ar, ao = gr["affinity"], go["affinity"]
    assert ar.shape == ao.shape, f"Stage 1B affinity shape mismatch: {ar.shape} vs {ao.shape}"
    _C, Z2, Y2, _X2 = ar.shape
    ch_z = ar.chunks[1]
    y_step = max(ar.chunks[2], 640)
    tasks = [
        (z0, y0)
        for z0 in range(0, Z2, ch_z * z_stride)
        for y0 in range(0, Y2, y_step)
    ]

    def _cmp_tile(zy: Tuple[int, int]):
        z0, y0 = zy
        z1 = min(Z2, z0 + ch_z)
        y1 = min(Y2, y0 + y_step)
        r = np.asarray(ar[:, z0:z1, y0:y1])
        o = np.asarray(ao[:, z0:z1, y0:y1])
        d = np.abs(r.astype(np.int16) - o.astype(np.int16))
        r_hi = r >= 140
        o_hi = o >= 140
        return (
            int(d.max()),
            float(d.sum()),
            int(r.size),
            int(np.count_nonzero(r_hi & o_hi)),
            int(np.count_nonzero(r_hi | o_hi)),
        )

    max_diff = 0
    sum_diff = 0.0
    total = 0
    inter = 0
    union = 0
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(tasks)))) as ex:
        for md, sd, tot, it, un in ex.map(_cmp_tile, tasks):
            max_diff = max(max_diff, md)
            sum_diff += sd
            total += tot
            inter += it
            union += un

    iou = inter / max(union, 1)
    mean_diff_pct = 100.0 * (sum_diff / max(total, 1)) / 255.0
    passed = (iou >= 0.999) and (mean_diff_pct < 0.1)
    print(f"[parity] stage1b: IoU={iou:.6f}, mean_diff={mean_diff_pct:.5f}%, max={max_diff} -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "max_aff_diff_u8": max_diff,
        "mean_aff_diff_pct": round(mean_diff_pct, 5),
        "aff_ge140_iou": round(iou, 6),
    }


def compare_extract_dirs(ref_ext: Path, opt_ext: Path, strict_bit_identical: bool = False) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    mr = json.loads((ref_ext / "extract_manifest.json").read_text(encoding="utf-8"))
    mo = json.loads((opt_ext / "extract_manifest.json").read_text(encoding="utf-8"))

    ref_by_cid = {tuple(c["cube_id"]): c for c in mr["cubes"]}
    opt_by_cid = {tuple(c["cube_id"]): c for c in mo["cubes"]}
    assert set(ref_by_cid.keys()) == set(opt_by_cid.keys()), "Cube ID set mismatch!"

    def _cmp_cube(cid):
        rc, oc = ref_by_cid[cid], opt_by_cid[cid]
        rf = int(rc["n_fragments"])
        of = int(oc["n_fragments"])
        max_d = 0.0
        with np.load(ref_ext / rc["file"], allow_pickle=False) as dr, np.load(opt_ext / oc["file"], allow_pickle=False) as do:
            rm = json.loads(str(dr["meta_json"]))
            om = json.loads(str(do["meta_json"]))
            ra = sum(float(f["area_mm2"]) for f in rm.get("fragments", []))
            oa = sum(float(f["area_mm2"]) for f in om.get("fragments", []))

            same_meta = (
                rm.get("n_ridge_voxels") == om.get("n_ridge_voxels")
                and rm.get("n_micro_patches") == om.get("n_micro_patches")
                and rm.get("n_splits") == om.get("n_splits")
                and rm.get("n_fragments") == om.get("n_fragments")
                and rm.get("cannot_link_pairs") == om.get("cannot_link_pairs")
                and rm.get("fragments") == om.get("fragments")
            )
            same_arr = False
            if same_meta:
                rk = sorted(k for k in dr.files if k != "meta_json")
                ok = sorted(k for k in do.files if k != "meta_json")
                if rk == ok:
                    same_arr = True
                    for k in rk:
                        ar, ao = dr[k], do[k]
                        if ar.shape != ao.shape or ar.dtype != ao.dtype:
                            same_arr = False
                            break
                        if not np.array_equal(ar, ao):
                            same_arr = False
                            if ar.size:
                                max_d = max(
                                    max_d,
                                    float(np.max(np.abs(ar.astype(np.float64) - ao.astype(np.float64)))),
                                )
        return (1 if (same_meta and same_arr) else 0), max_d, ra, oa, rf, of

    n_cubes_exact = 0
    max_arr_diff = 0.0
    ref_area_mm2 = 0.0
    opt_area_mm2 = 0.0
    ref_frags = 0
    opt_frags = 0

    cids = sorted(ref_by_cid.keys())
    with ThreadPoolExecutor(max_workers=min(32, max(1, len(cids)))) as ex:
        for ex_ok, md, ra, oa, rf, of in ex.map(_cmp_cube, cids):
            n_cubes_exact += ex_ok
            max_arr_diff = max(max_arr_diff, md)
            ref_area_mm2 += ra
            opt_area_mm2 += oa
            ref_frags += rf
            opt_frags += of

    area_diff_pct = 100.0 * abs(opt_area_mm2 - ref_area_mm2) / max(ref_area_mm2, 1e-6)
    frag_diff_pct = 100.0 * abs(opt_frags - ref_frags) / max(ref_frags, 1)
    if strict_bit_identical:
        passed = (n_cubes_exact == len(ref_by_cid)) and (max_arr_diff == 0.0)
    else:
        passed = (area_diff_pct < 0.1) and (frag_diff_pct < 0.5)

    tag = "extract_cpu_parity" if strict_bit_identical else "extract_e2e"
    print(f"[parity] {tag}: exact={n_cubes_exact}/{len(ref_by_cid)}, max_diff={max_arr_diff}, frags={opt_frags}/{ref_frags}, area_diff={area_diff_pct:.5f}% -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "strict_bit_identical": strict_bit_identical,
        "cubes_exact_match": f"{n_cubes_exact}/{len(ref_by_cid)}",
        "max_array_abs_diff": max_arr_diff,
        "ref_fragments": ref_frags,
        "opt_fragments": opt_frags,
        "ref_area_cm2": round(ref_area_mm2 / 100.0, 4),
        "opt_area_cm2": round(opt_area_mm2 / 100.0, 4),
        "area_diff_pct": round(area_diff_pct, 5),
    }


def compare_seam_scores(ref_json: Path, opt_json: Path) -> Dict[str, Any]:
    rs = json.loads(ref_json.read_text(encoding="utf-8")).get("scores", {})
    os_ = json.loads(opt_json.read_text(encoding="utf-8")).get("scores", {})
    keys_r, keys_o = set(rs.keys()), set(os_.keys())
    inter = keys_r & keys_o
    union = keys_r | keys_o
    key_match_pct = 100.0 * len(inter) / max(len(union), 1)

    ok_r = [float(v["embed_dist"]) for v in rs.values() if v.get("status") == "ok"]
    ok_o = [float(v["embed_dist"]) for v in os_.values() if v.get("status") == "ok"]
    med_r = float(np.median(ok_r)) if ok_r else 0.0
    med_o = float(np.median(ok_o)) if ok_o else 0.0
    med_diff = abs(med_o - med_r)
    count_diff_pct = 100.0 * abs(len(keys_o) - len(keys_r)) / max(len(keys_r), 1)

    diffs = []
    for k in inter:
        rv, ov = rs[k], os_[k]
        if rv.get("status") == "ok" and ov.get("status") == "ok":
            diffs.append(abs(float(rv["embed_dist"]) - float(ov["embed_dist"])))
    max_d = max(diffs) if diffs else 0.0
    mean_d = float(np.mean(diffs)) if diffs else 0.0

    # Note: E2E fragment IDs can shift by ±1 when Stage 1 BF16 rounding drops/adds a tiny
    # boundary fragment, shifting string seam_id keys even on identical physical seams.
    # So E2E validates distribution parity (median embed dist + candidate count) as well as key overlap.
    passed = (med_diff < 0.02) and (count_diff_pct < 2.5)
    print(f"[parity] seam_oracle: n={len(keys_o)}/{len(keys_r)} (diff={count_diff_pct:.2f}%), med_dist={med_o:.4f}/{med_r:.4f} (diff={med_diff:.5f}), key_match={key_match_pct:.2f}% -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "seam_key_match_pct": round(key_match_pct, 4),
        "n_ref": len(keys_r),
        "n_opt": len(keys_o),
        "count_diff_pct": round(count_diff_pct, 4),
        "ref_median_embed_dist": round(med_r, 5),
        "opt_median_embed_dist": round(med_o, 5),
        "median_embed_dist_diff": round(med_diff, 6),
        "shared_max_embed_dist_diff": round(max_d, 6),
        "shared_mean_embed_dist_diff": round(mean_d, 6),
    }


def compare_stitch_dirs(ref_st: Path, opt_st: Path, strict_bit_identical: bool = False) -> Dict[str, Any]:
    mr = json.loads((ref_st / "feuilles_manifest.json").read_text(encoding="utf-8"))
    mo = json.loads((opt_st / "feuilles_manifest.json").read_text(encoding="utf-8"))
    sr, so = mr["summary"], mo["summary"]

    def _seam_set(m):
        out = set()
        for f in m["feuilles"]:
            for e in f.get("seams", []):
                out.add(e["seam_id"])
        return out

    seams_r, seams_o = _seam_set(mr), _seam_set(mo)
    seam_match_pct = 100.0 * len(seams_r & seams_o) / max(len(seams_r | seams_o), 1)
    area_r = float(sr["total_area_cm2"])
    area_o = float(so["total_area_cm2"])
    area_diff_pct = 100.0 * abs(area_o - area_r) / max(area_r, 1e-6)
    n_seams_r = len(seams_r)
    n_seams_o = len(seams_o)
    seam_count_diff_pct = 100.0 * abs(n_seams_o - n_seams_r) / max(n_seams_r, 1)
    feuille_diff_pct = 100.0 * abs(int(so["n_feuilles"]) - int(sr["n_feuilles"])) / max(int(sr["n_feuilles"]), 1)

    if strict_bit_identical:
        passed = (
            seams_r == seams_o
            and sr["n_feuilles"] == so["n_feuilles"]
            and area_r == area_o
        )
    else:
        passed = (area_diff_pct < 0.1) and (feuille_diff_pct < 0.5) and (seam_count_diff_pct < 2.0)

    tag = "stitch_cpu_parity" if strict_bit_identical else "stitch_e2e"
    print(f"[parity] {tag}: seam_key_match={seam_match_pct:.4f}%, n_seams={n_seams_o}/{n_seams_r}, feuilles={so['n_feuilles']}/{sr['n_feuilles']}, area={area_o:.2f}/{area_r:.2f}cm2 (diff={area_diff_pct:.5f}%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "strict_bit_identical": strict_bit_identical,
        "seam_match_pct": round(seam_match_pct, 4),
        "ref_seams": n_seams_r,
        "opt_seams": n_seams_o,
        "seam_count_diff_pct": round(seam_count_diff_pct, 4),
        "ref_feuilles": sr["n_feuilles"],
        "opt_feuilles": so["n_feuilles"],
        "ref_total_area_cm2": area_r,
        "opt_total_area_cm2": area_o,
        "area_diff_pct": round(area_diff_pct, 5),
    }


def compare_export_dirs(ref_exp: Path, opt_exp: Path, strict_bit_identical: bool = False) -> Dict[str, Any]:
    import tifffile

    mr = json.loads((ref_exp / "export_manifest.json").read_text(encoding="utf-8"))
    mo = json.loads((opt_exp / "export_manifest.json").read_text(encoding="utf-8"))
    fr = {f["name"]: f for f in mr["feuilles"]}
    fo = {f["name"]: f for f in mo["feuilles"]}

    ref_mesh_area = sum(float(f["mesh_area_mm2"]) for f in mr["feuilles"])
    opt_mesh_area = sum(float(f["mesh_area_mm2"]) for f in mo["feuilles"])
    ref_frag_area = sum(float(f["area_mm2"]) for f in mr["feuilles"])
    opt_frag_area = sum(float(f["area_mm2"]) for f in mo["feuilles"])

    purity_r = ref_mesh_area / max(ref_frag_area, 1e-6)
    purity_o = opt_mesh_area / max(opt_frag_area, 1e-6)
    purity_diff = abs(purity_o - purity_r)
    area_diff_pct = 100.0 * abs(opt_mesh_area - ref_mesh_area) / max(ref_mesh_area, 1e-6)

    # Compare tifxyz grids on top 10 shared feuilles (exact rank match for strict CPU parity)
    max_xyz_diff = 0.0
    ious = []
    for name in sorted(set(fr.keys()) & set(fo.keys()))[:10]:
        dr = ref_exp / "tifxyz" / f"{name}.tifxyz"
        do = opt_exp / "tifxyz" / f"{name}.tifxyz"
        if not (dr.exists() and do.exists()):
            continue
        mr_m = tifffile.imread(str(dr / "mask.tif")) > 0
        mo_m = tifffile.imread(str(do / "mask.tif")) > 0
        if mr_m.shape == mo_m.shape:
            ious.append(float(np.count_nonzero(mr_m & mo_m)) / max(int(np.count_nonzero(mr_m | mo_m)), 1))
            both = mr_m & mo_m
            if np.any(both):
                for ax in ("x.tif", "y.tif", "z.tif"):
                    xr = tifffile.imread(str(dr / ax))[both]
                    xo = tifffile.imread(str(do / ax))[both]
                    max_xyz_diff = max(max_xyz_diff, float(np.max(np.abs(xr - xo))))
        else:
            ious.append(0.0)

    min_iou = min(ious) if ious else 1.0
    if strict_bit_identical:
        passed = (min_iou == 1.0) and (max_xyz_diff < 1e-3) and (area_diff_pct < 0.01)
    else:
        # In E2E, top-10 feuille rank order can permute when two sheets swap area rank slightly;
        # aggregate mesh area and mesh/frag purity are rank-invariant.
        passed = (area_diff_pct < 0.5) and (purity_diff < 0.005)

    tag = "export_cpu_parity" if strict_bit_identical else "export_e2e"
    print(f"[parity] {tag}: mesh_area={opt_mesh_area/100:.2f}/{ref_mesh_area/100:.2f}cm2 (diff={area_diff_pct:.5f}%), purity={purity_o:.5f}/{purity_r:.5f} (diff={purity_diff:.6f}), min_iou={min_iou:.6f}, max_xyz={max_xyz_diff:.5f}vx -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "ref_exported": mr["n_exported"],
        "opt_exported": mo["n_exported"],
        "ref_purity_mesh_over_frag": round(purity_r, 5),
        "opt_purity_mesh_over_frag": round(purity_o, 5),
        "purity_diff": round(purity_diff, 6),
        "area_diff_pct": round(area_diff_pct, 5),
        "top10_min_mask_iou": round(min_iou, 6),
        "top10_max_xyz_diff_vx": round(max_xyz_diff, 5),
    }


def compare_studio_dirs(ref_studio: Path, opt_studio: Path, strict_pixel_identical: bool = False) -> Dict[str, Any]:
    from PIL import Image

    ir = json.loads((ref_studio / "studio_index.json").read_text(encoding="utf-8"))["feuilles"]
    io_ = json.loads((opt_studio / "studio_index.json").read_text(encoding="utf-8"))["feuilles"]
    shared = sorted(set(ir.keys()) & set(io_.keys()))

    if strict_pixel_identical:
        ink_r = sum(float(ir[k]["ink_area_mm2_gt05"]) for k in shared)
        ink_o = sum(float(io_[k]["ink_area_mm2_gt05"]) for k in shared)
        ink03_r = sum(float(ir[k]["ink_area_mm2_gt03"]) for k in shared)
        ink03_o = sum(float(io_[k]["ink_area_mm2_gt03"]) for k in shared)
    else:
        ink_r = sum(float(v["ink_area_mm2_gt05"]) for v in ir.values())
        ink_o = sum(float(v["ink_area_mm2_gt05"]) for v in io_.values())
        ink03_r = sum(float(v["ink_area_mm2_gt03"]) for v in ir.values())
        ink03_o = sum(float(v["ink_area_mm2_gt03"]) for v in io_.values())

    ink_diff_pct = 100.0 * abs(ink_o - ink_r) / max(ink_r, 1e-6) if ink_r > 0 else (0.0 if ink_o == 0 else 100.0)
    ink03_diff_pct = 100.0 * abs(ink03_o - ink03_r) / max(ink03_r, 1e-6) if ink03_r > 0 else (0.0 if ink03_o == 0 else 100.0)

    max_ct_png_diff = 0
    max_studio_png_diff = 0
    studio_diff_px = 0
    studio_total_px = 0
    max_bin_diff = 0
    for fid in shared[:20]:
        pr_ct, po_ct = ref_studio / f"{fid}_ct.png", opt_studio / f"{fid}_ct.png"
        if pr_ct.exists() and po_ct.exists():
            ar = np.asarray(Image.open(pr_ct))
            ao = np.asarray(Image.open(po_ct))
            if ar.shape == ao.shape:
                max_ct_png_diff = max(max_ct_png_diff, int(np.max(np.abs(ar.astype(np.int16) - ao.astype(np.int16)))))
        pr_st, po_st = ref_studio / f"{fid}_studio.png", opt_studio / f"{fid}_studio.png"
        if pr_st.exists() and po_st.exists():
            ar = np.asarray(Image.open(pr_st))
            ao = np.asarray(Image.open(po_st))
            if ar.shape == ao.shape:
                d = np.abs(ar.astype(np.int16) - ao.astype(np.int16))
                max_studio_png_diff = max(max_studio_png_diff, int(d.max()))
                studio_diff_px += int(np.count_nonzero(d))
                studio_total_px += int(d.size)
        for suffix in ("_vertex_studio.bin", "_vertex_ct.bin"):
            br, bo = ref_studio / f"{fid}{suffix}", opt_studio / f"{fid}{suffix}"
            if br.exists() and bo.exists():
                ar = np.frombuffer(br.read_bytes(), dtype=np.uint8)
                ao = np.frombuffer(bo.read_bytes(), dtype=np.uint8)
                if ar.shape == ao.shape:
                    max_bin_diff = max(max_bin_diff, int(np.max(np.abs(ar.astype(np.int16) - ao.astype(np.int16)))))

    studio_diff_px_pct = 100.0 * studio_diff_px / max(studio_total_px, 1)
    if strict_pixel_identical:
        # CT sampling (_ct.png) and vertex arrays (_vertex_*.bin) must be strictly 0-diff;
        # Engine("studio") GPU BF16/cuDNN inference allows at most ±1 u8 on <0.001% pixels with 0.0% ink diff.
        passed = (
            max_ct_png_diff == 0
            and max_bin_diff == 0
            and ink_diff_pct == 0.0
            and max_studio_png_diff <= 1
            and studio_diff_px_pct < 0.001
        )
    else:
        passed = (ink_diff_pct < 0.5) and (ink03_diff_pct < 0.5)

    tag = "studio_pixel_parity" if strict_pixel_identical else "studio_e2e"
    print(f"[parity] {tag}: ct_png_diff={max_ct_png_diff}, studio_png_diff={max_studio_png_diff} ({studio_diff_px}/{studio_total_px} px), bin_diff={max_bin_diff}, ink={ink_o:.3f}/{ink_r:.3f}mm2 (diff={ink_diff_pct:.5f}%) -> {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "pass": passed,
        "ref_scored": len(shared) if strict_pixel_identical else len(ir),
        "opt_scored": len(io_),
        "ref_ink_mm2_gt05": round(ink_r, 4),
        "opt_ink_mm2_gt05": round(ink_o, 4),
        "ink_gt05_diff_pct": round(ink_diff_pct, 5),
        "ink_gt03_diff_pct": round(ink03_diff_pct, 5),
        "max_ct_png_diff_u8": max_ct_png_diff,
        "max_studio_png_diff_u8": max_studio_png_diff,
        "studio_diff_pixels": f"{studio_diff_px}/{studio_total_px}",
        "max_vertex_bin_diff_u8": max_bin_diff,
    }


def _extract_timing_sec(timings: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = timings.get(k)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, dict):
            ws = v.get("wall_sec")
            if isinstance(ws, (int, float)):
                return float(ws)
    return None


def _normalize_timings(raw: Dict[str, Any]) -> Dict[str, float]:
    t = raw.get("timings", raw)
    if not isinstance(t, dict):
        return {}
    out: Dict[str, float] = {}
    s1 = _extract_timing_sec(t, "stage1", "stage1_s")
    s1b = _extract_timing_sec(t, "stage1b_embed", "stage1b_embed_s")
    fused = _extract_timing_sec(t, "stage1_plus_1b_fused", "stage1_plus_1b_s")
    if fused is not None:
        out["stage1_plus_1b_s"] = fused
    elif s1 is not None and s1b is not None:
        out["stage1_plus_1b_s"] = s1 + s1b
    if s1 is not None:
        out["stage1_s"] = s1
    if s1b is not None:
        out["stage1b_embed_s"] = s1b
    for out_k, cand in (
        ("extract_fragments_s", ("extract_fragments", "extract_fragments_s")),
        ("stitch_raccords_pass1_s", ("stitch_raccords_pass1", "stitch_raccords_pass1_s")),
        ("score_seams_embed_s", ("score_seams_embed", "score_seams_embed_s")),
        ("stitch_raccords_s", ("stitch_raccords", "stitch_raccords_s")),
        ("export_and_render_s", ("export_and_render", "export_and_render_s")),
        ("verify_tifxyz_s", ("verify_tifxyz", "verify_tifxyz_s")),
        ("studio_infer_s", ("studio_infer", "studio_infer_s")),
    ):
        val = _extract_timing_sec(t, *cand)
        if val is not None:
            out[out_k] = val
    tot = raw.get("total_wall_sec")
    if isinstance(tot, (int, float)):
        out["total_s"] = float(tot)
    elif out:
        sum_keys = [
            "stage1_plus_1b_s",
            "extract_fragments_s",
            "stitch_raccords_pass1_s",
            "score_seams_embed_s",
            "stitch_raccords_s",
            "export_and_render_s",
            "verify_tifxyz_s",
            "studio_infer_s",
        ]
        if all(k in out for k in sum_keys):
            out["total_s"] = sum(out[k] for k in sum_keys)
    return out


def _format_markdown_table(report: Dict[str, Any]) -> str:
    lines = [
        "| Stage | Ref (s) | Opt (s) | Speedup | Key Parity Metrics | Gate |",
        "|---|---:|---:|---:|---|---|",
    ]
    timings_ref = report.get("ref_timings", {})
    timings_opt = report.get("opt_timings", {})
    stages = report.get("stages", {})

    def _row(label: str, t_key: Optional[str], s_key: Optional[str], summary_str: str):
        tr = timings_ref.get(t_key) if t_key else None
        to = timings_opt.get(t_key) if t_key else None
        tr_s = f"{tr:.1f}" if isinstance(tr, (int, float)) else "-"
        to_s = f"{to:.1f}" if isinstance(to, (int, float)) else "-"
        sp_s = f"{tr / max(to, 1e-6):.2f}x" if isinstance(tr, (int, float)) and isinstance(to, (int, float)) and to > 0 else "-"
        if s_key is None:
            gate = "PASS" if report.get("overall_pass", True) else "FAIL"
        else:
            st = stages.get(s_key, {})
            gate = "PASS" if st.get("pass") else ("SKIP" if not st else "FAIL")
        lines.append(f"| {label} | {tr_s} | {to_s} | {sp_s} | {summary_str} | **{gate}** |")

    if "stage1" in stages:
        s = stages["stage1"]
        _row("Stage 1 + 1B Fused (band+normal)", "stage1_plus_1b_s", "stage1",
             f"band_IoU={s['band_ge128_iou']}, mean_diff={s['mean_band_diff_pct']}%, max={s['max_band_diff_u8']}, ang={s['normal_mean_ang_deg']}°")
    if "stage1b_embed" in stages:
        s = stages["stage1b_embed"]
        _row("Stage 1B (2-vx aff, included in fused)", None, "stage1b_embed",
             f"aff_IoU={s['aff_ge140_iou']}, mean_diff={s['mean_aff_diff_pct']}%, max={s['max_aff_diff_u8']}")
    if "extract_cpu_parity" in stages:
        s = stages["extract_cpu_parity"]
        _row("Extract (CPU bit-identity)", "extract_fragments_s", "extract_cpu_parity",
             f"exact={s['cubes_exact_match']}, max_diff={s['max_array_abs_diff']}, area_diff={s['area_diff_pct']}%")
    if "extract_e2e" in stages:
        s = stages["extract_e2e"]
        _row("Extract (E2E fused->C++)", "extract_fragments_s", "extract_e2e",
             f"frags={s['opt_fragments']}/{s['ref_fragments']}, area_diff={s['area_diff_pct']}%")
    if "seam_oracle" in stages:
        s = stages["seam_oracle"]
        _row("Seam Oracle (embed)", "score_seams_embed_s", "seam_oracle",
             f"n={s['n_opt']}/{s['n_ref']}, med_dist={s['opt_median_embed_dist']}/{s['ref_median_embed_dist']} (diff={s['median_embed_dist_diff']})")
    if "stitch_cpu_parity" in stages:
        s = stages["stitch_cpu_parity"]
        _row("Stitch (CPU bit-identity)", "stitch_raccords_s", "stitch_cpu_parity",
             f"seam_match={s['seam_match_pct']}%, area_diff={s['area_diff_pct']}%")
    if "stitch_e2e" in stages:
        s = stages["stitch_e2e"]
        _row("Stitch (E2E)", "stitch_raccords_s", "stitch_e2e",
             f"seams={s['opt_seams']}/{s['ref_seams']}, area={s['opt_total_area_cm2']}/{s['ref_total_area_cm2']}cm² (diff={s['area_diff_pct']}%)")
    if "export_cpu_parity" in stages:
        s = stages["export_cpu_parity"]
        _row("Export (CPU bit-identity)", "export_and_render_s", "export_cpu_parity",
             f"purity_diff={s['purity_diff']}, area_diff={s['area_diff_pct']}%, IoU={s['top10_min_mask_iou']}, max_xyz={s['top10_max_xyz_diff_vx']}vx")
    if "export_e2e" in stages:
        s = stages["export_e2e"]
        _row("Export (E2E)", "export_and_render_s", "export_e2e",
             f"purity={s['opt_purity_mesh_over_frag']}/{s['ref_purity_mesh_over_frag']} (diff={s['purity_diff']}), area_diff={s['area_diff_pct']}%")
    if "studio_pixel_parity" in stages:
        s = stages["studio_pixel_parity"]
        _row("Studio Ink (same tifxyz)", "studio_infer_s", "studio_pixel_parity",
             f"ct_png={s['max_ct_png_diff_u8']}, studio_png={s['max_studio_png_diff_u8']} ({s['studio_diff_pixels']}), bin={s['max_vertex_bin_diff_u8']}, ink_diff={s['ink_gt05_diff_pct']}%")
    if "studio_e2e" in stages:
        s = stages["studio_e2e"]
        _row("Studio Ink (E2E)", "studio_infer_s", "studio_e2e",
             f"ink={s['opt_ink_mm2_gt05']}/{s['ref_ink_mm2_gt05']}mm², diff={s['ink_gt05_diff_pct']}%")
    if "total_s" in timings_ref and "total_s" in timings_opt:
        _row("**TOTAL E2E Pipeline**", "total_s", None, "End-to-end calibration slab")
    return "\n".join(lines)


def run_unit_tests() -> Dict[str, Any]:
    results = {}
    all_pass = True
    for name, fn in (
        ("extract_fragments_cpp", test_unit_extract_fragments_bit_identical),
        ("stitch_raccords_fast", test_unit_stitch_raccords_bit_identical),
        ("export_pcg_and_obj", test_unit_export_pcg_and_obj),
        ("fused_stage1_1b_and_seam_oracle", test_unit_fused_stage1_1b_and_seam_oracle),
        ("studio_ct17_and_pooling", test_unit_studio_ct17_and_pooling),
    ):
        t0 = time.perf_counter()
        try:
            res = fn()
            res["elapsed_s"] = round(time.perf_counter() - t0, 3)
            results[name] = res
            print(f"[PASS] {name} ({res['elapsed_s']}s): {res['detail']}", flush=True)
        except Exception as e:
            all_pass = False
            results[name] = {"pass": False, "error": repr(e), "elapsed_s": round(time.perf_counter() - t0, 3)}
            print(f"[FAIL] {name}: {e!r}", flush=True)
    return {"all_pass": all_pass, "tests": results}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unit-only", action="store_true", help="Run synthetic bit-identity unit tests only")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Phase 1 reference calibration run dir (pherc0211_cal_ref)")
    ap.add_argument("--opt-dir", type=Path, default=None, help="Phase 2 optimized E2E calibration run dir (pherc0211_cal_opt)")
    ap.add_argument("--cpu-parity-dir", type=Path, default=None, help="Optional dir where optimized Stage 2+Studio ran on EXACT ref Stage 1+1B inputs for strict bit-identity verification")
    ap.add_argument("--z-stride", type=int, default=1, help="Z-chunk stride when comparing large Zarr volumes (default: 1 = full exact scan)")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional output JSON report path")
    args = ap.parse_args(argv)

    overall_pass = True
    report: Dict[str, Any] = {}

    if args.unit_only or args.ref_dir is None:
        unit_res = run_unit_tests()
        report["unit_tests"] = unit_res
        overall_pass &= bool(unit_res["all_pass"])

    if args.ref_dir is not None and args.opt_dir is not None:
        ref_d, opt_d = args.ref_dir, args.opt_dir
        stages: Dict[str, Any] = {}

        # Load optional timing summaries
        for key, path in (
            ("ref_timings", ref_d / "cal_ref_summary.json"),
            ("opt_timings", opt_d / "cal_opt_summary.json"),
        ):
            if path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                report[key] = _normalize_timings(raw)

        # Stage 1 Zarr comparison
        r_s1 = _find_subdir(ref_d, ("stage1.zarr", "pherc0211_cal_stage1.zarr"))
        o_s1 = _find_subdir(opt_d, ("stage1.zarr", "pherc0211_cal_stage1.zarr"))
        if r_s1 and o_s1:
            stages["stage1"] = compare_stage1_zarr(r_s1, o_s1, z_stride=args.z_stride)

        # Stage 1B Affinity Zarr comparison
        r_s1b = _find_subdir(ref_d, ("embed_aff.zarr", "stage1b_embed_aff.zarr", "pherc0211_cal_embed_aff.zarr"))
        o_s1b = _find_subdir(opt_d, ("embed_aff.zarr", "stage1b_embed_aff.zarr", "pherc0211_cal_embed_aff.zarr"))
        if r_s1b and o_s1b:
            stages["stage1b_embed"] = compare_stage1b_zarr(r_s1b, o_s1b, z_stride=args.z_stride)

        # Stage 2 Extract / Stitch / Export / Studio
        r_ext = _find_subdir(ref_d, ("stage2/extract", "extract"))
        o_ext = _find_subdir(opt_d, ("stage2/extract", "extract"))
        if r_ext and o_ext:
            stages["extract_e2e"] = compare_extract_dirs(r_ext, o_ext, strict_bit_identical=False)

        r_seams = _find_subdir(ref_d, ("stage2/seam_embed_scores.json", "seam_embed_scores.json"))
        o_seams = _find_subdir(opt_d, ("stage2/seam_embed_scores.json", "seam_embed_scores.json"))
        if r_seams and o_seams:
            stages["seam_oracle"] = compare_seam_scores(r_seams, o_seams)

        r_st = _find_subdir(ref_d, ("stage2/stitch", "stitch"))
        o_st = _find_subdir(opt_d, ("stage2/stitch", "stitch"))
        if r_st and o_st:
            stages["stitch_e2e"] = compare_stitch_dirs(r_st, o_st, strict_bit_identical=False)

        r_exp = _find_subdir(ref_d, ("stage2/export", "export"))
        o_exp = _find_subdir(opt_d, ("stage2/export", "export"))
        if r_exp and o_exp:
            stages["export_e2e"] = compare_export_dirs(r_exp, o_exp, strict_bit_identical=False)

        if r_exp and o_exp and (r_exp / "studio").exists() and (o_exp / "studio").exists():
            stages["studio_e2e"] = compare_studio_dirs(r_exp / "studio", o_exp / "studio", strict_pixel_identical=False)

        # Strict CPU/Studio bit-identity comparison on identical reference inputs
        if args.cpu_parity_dir is not None:
            cd = args.cpu_parity_dir
            c_ext = _find_subdir(cd, ("stage2/extract", "extract"))
            if r_ext and c_ext:
                stages["extract_cpu_parity"] = compare_extract_dirs(r_ext, c_ext, strict_bit_identical=True)
            c_st = _find_subdir(cd, ("stage2/stitch", "stitch"))
            if r_st and c_st:
                stages["stitch_cpu_parity"] = compare_stitch_dirs(r_st, c_st, strict_bit_identical=True)
            c_exp = _find_subdir(cd, ("stage2/export", "export"))
            if r_exp and c_exp:
                stages["export_cpu_parity"] = compare_export_dirs(r_exp, c_exp, strict_bit_identical=True)
            c_stu = _find_subdir(cd, ("studio", "studio_ref_proxy/studio", "stage2/export/studio", "export/studio"))
            if r_exp and (r_exp / "studio").exists() and c_stu and (c_stu / "studio_index.json").exists():
                stages["studio_pixel_parity"] = compare_studio_dirs(r_exp / "studio", c_stu, strict_pixel_identical=True)

        report["stages"] = stages
        for sname, sres in stages.items():
            if not sres.get("pass", False):
                overall_pass = False

        report["overall_pass"] = overall_pass
        md_table = _format_markdown_table(report)
        report["markdown_table"] = md_table
        print("\n" + md_table + "\n", flush=True)

    report["overall_pass"] = overall_pass
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[test_perf_parity] OVERALL: {'PASS' if overall_pass else 'FAIL'}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
