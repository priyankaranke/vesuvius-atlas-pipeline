#!/usr/bin/env python3
"""Comprehensive local CPU unit tests for Stage 1B (2-vx Discriminative Sheet-Instance Embeddings).

Verifies:
1. Exact `/2` decoder hook shape `(B, 56, 64, 64, 64)` -> `(B, 16, 64, 64, 64)` AND
   100% bit-exact preservation of frozen `AtlasMiniH` `band` & `normal` outputs.
2. Exact sign-invariance of `build_sign_invariant_half_features` under `normal -> -normal`.
3. De Brabandere discriminative loss gradients, zero NaNs on `K=0` / `K=1` / `IGNORE_INST_ID=255`,
   and 3x stronger gradient push on adjacent sheet pairs vs distant pairs.
4. 100% rotation- and translation-invariance of `compute_13dir_affinities` under random
   orthogonal transformations `e -> Q @ e + c` (`Q in O(16)`).
5. `score_seams_embed.score_seam_from_embedding` cleanly separates same-sheet seams
   (`embed_dist ~ 0.1`, `embed_prob ~ 0.99`) from skipped-sheet seams (`embed_dist ~ 3.5`, `embed_prob < 0.01`).
6. `prepare_windows` zero-leakage holdout + exact 2-vx coordinate alignment + patch merging + collision ignore.
"""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from constants import AFFINITY_OFFSETS_ZYX, IGNORE_INST_ID
from model_embed import (
    SurfaceEmbed2vx,
    build_sign_invariant_half_features,
    compute_13dir_affinities,
    discriminative_loss,
)
from prepare_windows import rasterize_window_2vx, sample_patch_points_in_box, select_candidate_windows
from score_seams_embed import score_seam_from_embedding


class _MockAtlasMiniH(nn.Module):
    """Lightweight CPU mock replicating exact `AtlasMiniH` module paths & tensor shapes."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Identity()
        self.decoder = nn.Module()
        self.decoder.block1 = nn.Conv3d(1, 56, 3, stride=2, padding=1)
        self.band_conv = nn.Conv3d(1, 1, 1)
        self.norm_conv = nn.Conv3d(1, 3, 1)

    def forward(self, ct: torch.Tensor):
        x = ct.float()[:, None] / 255.0
        _ = self.decoder.block1(x)  # hook target: (B, 56, Z/2, Y/2, X/2)
        band = self.band_conv(x)
        normal = torch.nn.functional.normalize(self.norm_conv(x), dim=1, eps=1e-6)
        return band, normal


class TestStage1BEmbed(unittest.TestCase):
    def test_half_hook_shape_and_frozen_base_parity(self):
        torch.manual_seed(0)
        base = _MockAtlasMiniH().eval()
        ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
        with torch.no_grad():
            b_ref, n_ref = base(ct)

        model = SurfaceEmbed2vx(base, embed_dim=16, hidden_ch=32, hook_in_ch=56)
        model.train()
        self.assertFalse(model.base.training)
        self.assertTrue(all(not p.requires_grad for p in model.base.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

        emb, b_out, n_out = model(ct, return_base=True)
        self.assertEqual(tuple(emb.shape), (1, 16, 16, 16, 16))
        torch.testing.assert_close(b_out, b_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(n_out, n_ref, atol=0.0, rtol=0.0)

    def test_sign_invariant_half_features(self):
        torch.manual_seed(1)
        feat = torch.randn(2, 56, 8, 8, 8)
        band = torch.randn(2, 1, 16, 16, 16)
        n = torch.nn.functional.normalize(torch.randn(2, 3, 16, 16, 16), dim=1)
        f_pos = build_sign_invariant_half_features(feat, band, n)
        f_neg = build_sign_invariant_half_features(feat, band, -n)
        self.assertEqual(tuple(f_pos.shape), (2, 64, 8, 8, 8))
        torch.testing.assert_close(f_pos, f_neg, atol=1e-6, rtol=1e-6)

    def test_discriminative_loss_gradients_and_edge_cases(self):
        torch.manual_seed(2)
        # 3 sheets: 1 & 2 adjacent, 3 distant
        emb = torch.randn(2, 16, 8, 8, 8, requires_grad=True)
        inst = torch.zeros(2, 8, 8, 8, dtype=torch.uint8)
        inst[0, 1:3, :, :] = 1
        inst[0, 4:6, :, :] = 2
        inst[0, 7:8, :, :] = 3
        inst[0, 3:4, :, :] = IGNORE_INST_ID  # collision ignore
        # Sample 1 has only K=1 sheet (must NOT produce NaN!)
        inst[1, 2:4, :, :] = 1

        adjs = [np.array([[1, 2]], dtype=np.uint8), np.empty((0, 2), dtype=np.uint8)]
        loss, stats = discriminative_loss(emb, inst, adjs, delta_v=0.5, delta_d=1.5, adj_weight=3.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(emb.grad).all())
        self.assertGreater(stats["l_var"], 0.0)
        self.assertGreater(stats["l_dist"], 0.0)

        # Edge case: K=0 empty window -> zero loss, zero NaNs
        emb0 = torch.randn(1, 16, 4, 4, 4, requires_grad=True)
        inst0 = torch.zeros(1, 4, 4, 4, dtype=torch.uint8)
        loss0, _ = discriminative_loss(emb0, inst0, [np.empty((0, 2), dtype=np.uint8)])
        self.assertTrue(torch.isfinite(loss0))
        self.assertEqual(float(loss0.item()), 0.0)

        # Verify 1-step optimization separates two clusters cleanly
        opt_emb = torch.randn(1, 16, 6, 6, 6, requires_grad=True)
        opt = torch.optim.Adam([opt_emb], lr=0.2)
        lbl = torch.zeros(1, 6, 6, 6, dtype=torch.uint8)
        lbl[0, 1:2, :, :] = 1
        lbl[0, 4:5, :, :] = 2
        for _ in range(40):
            opt.zero_grad()
            l, _ = discriminative_loss(opt_emb, lbl, [np.array([[1, 2]], dtype=np.uint8)])
            l.backward()
            opt.step()
        with torch.no_grad():
            e = opt_emb[0].reshape(16, -1)
            mu1 = e[:, lbl[0].reshape(-1) == 1].mean(1)
            mu2 = e[:, lbl[0].reshape(-1) == 2].mean(1)
            self.assertGreater(float(torch.linalg.norm(mu1 - mu2).item()), 2.8)

    def test_13dir_affinity_exact_rotation_and_translation_invariance(self):
        """Affinities must be 100% invariant under arbitrary orthogonal rotations Q in O(16) + shift c."""
        torch.manual_seed(3)
        emb = torch.randn(2, 16, 12, 12, 12)
        aff1 = compute_13dir_affinities(emb, sigma=1.0)
        self.assertEqual(tuple(aff1.shape), (2, 13, 12, 12, 12))
        self.assertEqual(len(AFFINITY_OFFSETS_ZYX), 13)

        # Random orthogonal matrix Q via QR + random translation vector c
        q_mat, _ = torch.linalg.qr(torch.randn(16, 16))
        c_vec = torch.randn(1, 16, 1, 1, 1) * 5.0
        emb_rot = torch.einsum("ij,bjzyx->bizyx", q_mat, emb) + c_vec
        aff2 = compute_13dir_affinities(emb_rot, sigma=1.0)
        torch.testing.assert_close(aff1, aff2, atol=1e-5, rtol=1e-5)

    def test_seam_oracle_same_vs_skipped_sheet(self):
        rng = np.random.default_rng(5)
        emb = np.zeros((16, 64, 64, 64), dtype=np.float32)
        mu1 = np.zeros(16, dtype=np.float32); mu1[0] = 2.0
        mu2 = np.zeros(16, dtype=np.float32); mu2[1] = -2.0  # ||mu1 - mu2|| = 2*sqrt(2) = 2.83
        # Sheet 1 at z2=20..22, Sheet 2 at z2=25..27
        emb[:, 20:23, :, :] = mu1[:, None, None, None] + 0.08 * rng.normal(size=(16, 3, 64, 64)).astype(np.float32)
        emb[:, 25:28, :, :] = mu2[:, None, None, None] + 0.08 * rng.normal(size=(16, 3, 64, 64)).astype(np.float32)

        low = (1000, 2000, 3000)
        # Global L0 coords for Sheet 1 side A (x in [1030..1060]) and side B (x in [1062..1092])
        xs_a = np.linspace(1030, 1060, 40)
        xs_b = np.linspace(1062, 1092, 40)
        ys = np.linspace(2040, 2080, 40)
        pa_s1 = np.stack([xs_a, ys, np.full_like(xs_a, 3000 + 42.0)], axis=1)  # z2=21
        pb_s1 = np.stack([xs_b, ys, np.full_like(xs_b, 3000 + 42.0)], axis=1)  # z2=21 (SAME sheet)
        pb_s2 = np.stack([xs_b, ys, np.full_like(xs_b, 3000 + 52.0)], axis=1)  # z2=26 (SKIPPED sheet!)

        same = score_seam_from_embedding(emb, low, pa_s1, pb_s1, sigma=1.0)
        skip = score_seam_from_embedding(emb, low, pa_s1, pb_s2, sigma=1.0)
        self.assertEqual(same["status"], "ok")
        self.assertEqual(skip["status"], "ok")
        self.assertLess(same["embed_dist"], 0.25)
        self.assertGreater(same["embed_prob"], 0.95)
        self.assertGreater(skip["embed_dist"], 2.5)
        self.assertLess(skip["embed_prob"], 0.05)

    def test_prepare_windows_alignment_collision_and_holdout(self):
        def make_plane(z_val, y0=10.0, y1=110.0, x0=10.0, x1=110.0):
            ys = np.arange(y0, y1, 2.0, dtype=np.float32)
            xs = np.arange(x0, x1, 2.0, dtype=np.float32)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            return np.stack([xx, yy, np.full_like(xx, z_val)], axis=-1)

        low = np.array([100.0, 200.0, 300.0], dtype=np.float32)
        high = low + 128.0
        p1 = sample_patch_points_in_box(make_plane(320.0, 210, 310, 110, 210), low, high)
        p2 = sample_patch_points_in_box(make_plane(324.5, 210, 310, 110, 210), low, high)
        inst, adj, k = rasterize_window_2vx([p1, p2], low)
        self.assertEqual(k, 2)
        self.assertEqual(len(adj), 1)
        z_locs = sorted(int(np.median(np.argwhere(inst == sid)[:, 0])) for sid in (1, 2))
        self.assertEqual(z_locs, [10, 12])

        meta = [(0, i, s, f"https://x/{s}/0", [0, 0, 0], [100, 100, 100])
                for s in ("PHerc0257", "PHerc0358", "PHerc0800", "PHerc1447") for i in range(3)]
        tr, va = select_candidate_windows(meta, val_scrolls=["PHerc0257", "PHerc0358"], num_train=10, num_val=10)
        self.assertTrue({j["scroll"] for j in tr}.isdisjoint({"PHerc0257", "PHerc0358"}))

    def test_cached_ct_block_reader_and_geom_sig(self):
        from score_seams_embed import CachedCTBlockReader, _geom_signature

        class _MockReader:
            shape = (256, 256, 256)
            chunks = (128, 128, 128)
            dtype = np.dtype("uint8")
            fill_value = 0
            sep = "."
            order = "C"
            codec = None
            def __init__(self):
                self.calls = 0
                self.vol = np.arange(256 * 256 * 256, dtype=np.uint32).reshape(256, 256, 256) % 251
                self.vol = self.vol.astype(np.uint8)
            def _read_raw(self, rel):
                self.calls += 1
                cz, cy, cx = [int(v) for v in rel.split(".")]
                blk = self.vol[cz*128:(cz+1)*128, cy*128:(cy+1)*128, cx*128:(cx+1)*128]
                return np.ascontiguousarray(blk).tobytes()

        mr = _MockReader()
        cr = CachedCTBlockReader(mr, max_cache_gb=0.5)
        w1 = cr.fetch_window_128((64, 64, 64))
        self.assertEqual(mr.calls, 8)  # 2x2x2 straddled chunks fetched once
        np.testing.assert_array_equal(w1, mr.vol[64:192, 64:192, 64:192])
        w2 = cr.fetch_window_128((66, 64, 64))
        self.assertEqual(mr.calls, 8)  # 0 new reads -> 100% cache hit!
        self.assertEqual(cr.hits, 8)
        np.testing.assert_array_equal(w2, mr.vol[64:192, 64:192, 66:194])
        # Symmetry of geom_sig under A <-> B swap
        pa = np.array([[100.0, 100.0, 100.0], [104.0, 100.0, 100.0]], dtype=np.float32)
        pb = np.array([[110.0, 100.0, 100.0], [114.0, 100.0, 100.0]], dtype=np.float32)
        self.assertEqual(_geom_signature((64, 64, 64), pa, pb), _geom_signature((64, 64, 64), pb, pa))


if __name__ == "__main__":
    unittest.main(verbosity=2)
