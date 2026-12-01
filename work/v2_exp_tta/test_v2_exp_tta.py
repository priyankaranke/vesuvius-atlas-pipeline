#!/usr/bin/env python3
"""Unit tests for work/v2_exp_tta (H3 micro-crack bridging & H4 TTA geometry transforms)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
for _p in (_THIS, _THIS.parent / "stage2_stitch", _THIS.parent / "stage1b_embed"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from io_utils import AffinityVolume, build_offset_lut, save_cube_fragments
from micro_crack_bridge import bridge_cube_npz


def _make_plane_pts(z_vals, y_vals, x0: float):
    zz, yy = np.meshgrid(z_vals, y_vals, indexing="ij")
    xx = np.full_like(zz, x0, dtype=np.float32)
    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1).astype(np.float32)
    nrm = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pos), 1))
    bv = np.full(len(pos), 200, dtype=np.uint8)
    wt = np.full(len(pos), 4, dtype=np.uint16)
    return pos, nrm, bv, wt


def test_h3_bridges_coplanar_crack_and_rejects_parallel_sheet():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Sheet 1 split into frag 0 (y in [10..30]) and frag 1 (y in [34..54]) at x=20 (4 vx crack!)
        # Sheet 2 parallel at x=24 (same y in [10..30], 4 vx away along NORMAL!)
        p0, n0, b0, w0 = _make_plane_pts(np.arange(10, 40, 2, dtype=np.float32), np.arange(10, 31, 2, dtype=np.float32), 20.0)
        p1, n1, b1, w1 = _make_plane_pts(np.arange(10, 40, 2, dtype=np.float32), np.arange(34, 55, 2, dtype=np.float32), 20.0)
        p2, n2, b2, w2 = _make_plane_pts(np.arange(10, 40, 2, dtype=np.float32), np.arange(10, 31, 2, dtype=np.float32), 24.0)
        # Flip frag 1 normals to test XOR normal-sign synchronization!
        n1 = -n1

        meta = {
            "cube_id": [0, 0, 0],
            "read_origin_zyx": [0, 0, 0],
            "core_bounds_zyx": [0, 64, 0, 64, 0, 64],
            "halo": 8,
            "micro_size": 32,
            "voxel_um": 9.362,
            "core_bin_size": 2,
            "strip_bin_size": 2,
            "n_ridge_voxels": 1000,
            "n_micro_patches": 3,
            "n_fragments": 3,
            "n_splits": 0,
            "fragments": [],
            "cannot_link_pairs": [],  # Even WITHOUT pre-populated cannot_link, normal-stack & coplanar guard must reject frag 2!
        }
        arrays = {}
        for fid, (p, n, b, w) in enumerate([(p0, n0, b0, w0), (p1, n1, b1, w1), (p2, n2, b2, w2)]):
            meta["fragments"].append({
                "frag_id": fid,
                "n_core_voxels": int(w.sum()),
                "n_total_voxels": int(w.sum()),
                "n_core_binned": len(p),
                "area_vx2": float(w.sum()),
                "area_mm2": float(w.sum()) * (9.362e-3) ** 2,
                "mean_band": 0.78,
                "residual_self_stack_hits": 0,
                "bbox_xyz_min": p.min(axis=0).tolist(),
                "bbox_xyz_max": p.max(axis=0).tolist(),
                "face_voxel_counts": {fn: 0 for fn in ("-Z", "+Z", "-Y", "+Y", "-X", "+X")},
            })
            arrays[f"f{fid}_core_pos"] = p
            arrays[f"f{fid}_core_nrm"] = np.clip(np.rint(n * 127.0), -127, 127).astype(np.int8)
            arrays[f"f{fid}_core_bv"] = b
            arrays[f"f{fid}_core_wt"] = w

        in_npz = td_p / "in.npz"
        out_npz = td_p / "out.npz"
        save_cube_fragments(in_npz, meta, arrays)

        # Synthetic 2-vx affinity volume: high affinity (250/255 = 0.98) everywhere in Y/Z tangent,
        # low affinity (50/255) in X normal direction (ch 0 = (0,0,1))
        aff_arr = np.full((13, 40, 40, 40), 250, dtype=np.uint8)
        aff_arr[0] = 50  # +X channel
        lut_ch, lut_src = build_offset_lut()
        aff_vol = AffinityVolume(
            affinity=aff_arr,
            shape_2vx_zyx=(40, 40, 40),
            origin_l0_zyx=(0, 0, 0),
            scale=2,
            lut_ch=lut_ch,
            lut_src=lut_src,
            sigma=1.0,
        )

        res = bridge_cube_npz(
            in_npz, out_npz, aff_vol,
            max_gap_vx=4.5, min_normal_dot=0.96, max_coplanar_vx=0.85,
            max_embed_dist=0.50, min_step_aff=0.88, min_bridge_pairs=6,
        )
        assert res["n_in"] == 3, res
        assert res["n_merges"] == 1, f"Expected exactly 1 coplanar merge (0+1), got {res}"
        assert res["n_out"] == 2, f"Expected 2 output frags (merged sheet1 + separate sheet2), got {res}"

        with np.load(out_npz, allow_pickle=False) as d:
            m2 = json.loads(str(d["meta_json"]))
            assert m2["n_fragments"] == 2
            # Largest frag should be merged sheet 1 (all normals aligned!)
            n_merged = d["f0_core_nrm"].astype(np.float32) / 127.0
            dots = n_merged @ n_merged[0]
            assert float(dots.min()) > 0.99, f"Normal sign sync failed: min dot={dots.min()}"
        print("PASS: test_h3_bridges_coplanar_crack_and_rejects_parallel_sheet")


def test_h4_tta_normal_and_scalar_equivariance():
    import torch
    from tta_transforms import apply_tta_input, invert_tta_normal_xyz, invert_tta_scalar

    # Analytical ramp f(z, y, x) = ax*x + ay*y + az*z has exact gradient (ax, ay, az)
    D, H, W = 16, 16, 16
    ax, ay, az = 0.3, -0.7, 0.5
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    ramp = (ax * xx + ay * yy + az * zz).unsqueeze(0)  # (1, D, H, W)
    # Random scalar field for spatial inversion check
    rng_field = torch.randn(2, 4, D, H, W)

    for mode in ("id", "flip_x", "flip_y", "flip_z", "flip_xy", "rot90_xy", "rot270_xy"):
        # 1. Scalar roundtrip
        t_s = apply_tta_input(rng_field.reshape(-1, D, H, W), mode).reshape(2, 4, D, H, W)
        inv_s = invert_tta_scalar(t_s, mode)
        assert torch.allclose(inv_s, rng_field, atol=1e-6), f"Scalar roundtrip failed for {mode}"

        # 2. Exact finite-difference gradient in transformed space -> inverse must recover (ax, ay, az)!
        rt = apply_tta_input(ramp, mode)[0]  # (D, H, W)
        gx = rt[1:-1, 1:-1, 2:] - rt[1:-1, 1:-1, :-2]
        gy = rt[1:-1, 2:, 1:-1] - rt[1:-1, :-2, 1:-1]
        gz = rt[2:, 1:-1, 1:-1] - rt[:-2, 1:-1, 1:-1]
        # Pad back to (1, 3, D, H, W) with constant interior gradient
        n_t = torch.zeros((1, 3, D, H, W), dtype=torch.float32)
        n_t[0, 0] = gx.mean() * 0.5
        n_t[0, 1] = gy.mean() * 0.5
        n_t[0, 2] = gz.mean() * 0.5
        n_inv = invert_tta_normal_xyz(n_t, mode)
        expected = torch.tensor([ax, ay, az], dtype=torch.float32).view(1, 3, 1, 1, 1).expand_as(n_inv)
        err = float((n_inv - expected).abs().max().item())
        assert err < 1e-5, f"Normal equivariance failed for {mode}: err={err}, got {n_inv[0,:,8,8,8]}"
    print("PASS: test_h4_tta_normal_and_scalar_equivariance (all 7 dihedral modes)")


if __name__ == "__main__":
    test_h3_bridges_coplanar_crack_and_rejects_parallel_sheet()
    test_h4_tta_normal_and_scalar_equivariance()
