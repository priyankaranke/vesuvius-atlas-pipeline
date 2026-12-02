#!/usr/bin/env python3
"""Unit tests for fast binary seam IPC (`seam_io.py`) and C++17 seam accelerator (`seam_accel.py`)."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from seam_accel import (
    is_available as seam_cpp_available,
    score_seams_from_face_cache_fast,
    write_scores_json_cpp,
)
from seam_io import (
    FlatCandidates,
    FlatScores,
    candidates_from_json_payload,
    is_binary_candidates_file,
    is_binary_scores_file,
    read_candidates_any,
    read_candidates_binary,
    read_scores_binary,
    write_candidates_binary,
    write_scores_binary,
)


def _write_synthetic_femb_cache(cache_dir: Path) -> None:
    """Write a real `.femb` shard via `perf_r2.face_embed_cache.FaceEmbedCacheWriter`."""
    import sys

    perf_r2_dir = str(Path(__file__).resolve().parent.parent / "perf_r2")
    if perf_r2_dir not in sys.path:
        sys.path.insert(0, perf_r2_dir)
    from face_embed_cache import FaceEmbedCacheWriter

    writer = FaceEmbedCacheWriter(
        cache_dir=cache_dir,
        bbox_origin_zyx=(0, 0, 0),
        cube_size=640,
        phase_zyx=(0, 0, 0),
        stride=96,
        tile_size=128,
        embed_dim=16,
        half_width_l0=24,
        band_thr=0.35,
    )
    # Build synthetic 128^3 tile centered at x=640 -> low_zyx=(96, 96, 576)
    band = np.ones((128, 128, 128), dtype=np.float32) * 0.9
    emb = np.zeros((16, 64, 64, 64), dtype=np.float32)
    emb[0, :, :, :32] = 1.0          # Side A (x < 640)
    emb[0, :, :, 32:] = 0.9          # Side B (x >= 640)
    emb[1, :, :, 32:] = 0.4          # L2 dist = sqrt(0.1^2 + 0.4^2) = 0.41231
    writer.maybe_capture_tile(96, 96, 576, band, emb)
    writer.flush()


class TestSeamFastIOAndAccel(unittest.TestCase):
    def test_binary_candidates_and_scores_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            payload = {
                "schema_version": 1,
                "extract_dir": "/tmp/ext",
                "voxel_um": 9.362,
                "origin_zyx": [0, 0, 0],
                "phase_zyx": [0, 0, 0],
                "cube_size": 640,
                "halo": 32,
                "candidates": [
                    {
                        "seam_id": "0_0_0:3__0_0_1:7",
                        "u": 10,
                        "v": 25,
                        "cube_a": [0, 0, 0],
                        "frag_a": 3,
                        "cube_b": [0, 0, 1],
                        "frag_b": 7,
                        "face_a": "+X",
                        "face_b": "-X",
                        "geom_score": 123.45,
                        "median_dist_vx": 0.75,
                        "p75_dist_vx": 1.25,
                        "mean_abs_dot": 0.99,
                        "matched_voxels": 320,
                        "overlap_recall": 0.85,
                        "midpoint_xyz": [640.0, 130.0, 130.0],
                        "points_a_xyz": [[630.0, 126.0, 126.0], [632.0, 128.0, 128.0], [634.0, 130.0, 130.0], [636.0, 132.0, 132.0]],
                        "points_b_xyz": [[644.0, 126.0, 126.0], [646.0, 128.0, 128.0], [648.0, 130.0, 130.0], [650.0, 132.0, 132.0]],
                    },
                    {
                        "seam_id": "0_0_0:4__0_1_0:9",
                        "u": 11,
                        "v": 40,
                        "cube_a": [0, 0, 0],
                        "frag_a": 4,
                        "cube_b": [0, 1, 0],
                        "frag_b": 9,
                        "face_a": "+Y",
                        "face_b": "-Y",
                        "geom_score": 55.0,
                        "median_dist_vx": 1.5,
                        "p75_dist_vx": 2.0,
                        "mean_abs_dot": 0.95,
                        "matched_voxels": 140,
                        "overlap_recall": 0.5,
                        "midpoint_xyz": [200.0, 640.0, 200.0],
                        "points_a_xyz": [[200.0, 635.0, 200.0]],
                        "points_b_xyz": [[200.0, 645.0, 200.0]],
                    },
                ],
            }
            fc = candidates_from_json_payload(payload)
            bin_p = td_p / "cands.bin"
            write_candidates_binary(bin_p, fc)
            self.assertTrue(is_binary_candidates_file(bin_p))

            fc2 = read_candidates_any(bin_p)
            self.assertEqual(fc2.n, 2)
            self.assertEqual(fc2.get_seam_id(0), "0_0_0:3__0_0_1:7")
            self.assertEqual(fc2.get_seam_id(1), "0_0_0:4__0_1_0:9")
            np.testing.assert_allclose(fc2.pts_a_xyz, fc.pts_a_xyz)
            np.testing.assert_allclose(fc2.pts_b_xyz, fc.pts_b_xyz)

            fs = FlatScores(
                meta={"n_total": 2, "n_ok": 1, "sigma": 1.0},
                u=fc.u,
                v=fc.v,
                cube_a=fc.cube_a,
                cube_b=fc.cube_b,
                frag_a=fc.frag_a,
                frag_b=fc.frag_b,
                embed_dist=np.array([0.4123, float("nan")], dtype=np.float32),
                embed_prob=np.array([0.9185, 0.5], dtype=np.float32),
                sigma_a=np.array([0.05, float("nan")], dtype=np.float32),
                sigma_b=np.array([0.06, float("nan")], dtype=np.float32),
                n_valid_a=np.array([4, 1], dtype=np.uint16),
                n_valid_b=np.array([4, 1], dtype=np.uint16),
                status_code=np.array([0, 1], dtype=np.uint8),
                source_code=np.array([1, 0], dtype=np.uint8),
            )
            sbin_p = td_p / "scores.bin"
            write_scores_binary(sbin_p, fs)
            self.assertTrue(is_binary_scores_file(sbin_p))
            fs2 = read_scores_binary(sbin_p)
            self.assertEqual(fs2.n, 2)
            self.assertAlmostEqual(float(fs2.embed_dist[0]), 0.4123, places=4)
            self.assertEqual(int(fs2.status_code[1]), 1)

            if seam_cpp_available():
                sjson_p = td_p / "scores.json"
                self.assertTrue(write_scores_json_cpp(sjson_p, fs))
                parsed = json.loads(sjson_p.read_text(encoding="utf-8"))
                self.assertEqual(parsed["scores"]["0_0_0:3__0_0_1:7"]["status"], "ok")
                self.assertEqual(parsed["scores"]["0_0_0:3__0_0_1:7"]["source"], "face_cache")
                self.assertAlmostEqual(parsed["scores"]["0_0_0:3__0_0_1:7"]["embed_dist"], 0.4123, places=3)
                self.assertEqual(parsed["scores"]["0_0_0:4__0_1_0:9"]["status"], "insufficient_points")

    def test_cpp_face_cache_lookup_and_tangential_recovery(self) -> None:
        if not seam_cpp_available():
            self.skipTest("C++17 seam_accel unavailable")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_dir = td_p / "face_cache"
            _write_synthetic_femb_cache(cache_dir)

            # Seam 0: midpoint directly inside tile (576, 96, 96)
            # Seam 1: midpoint shifted slightly toward adjacent tangential tile (y=196 -> canonical y=192,
            #         but points still sit inside tile (576, 96, 96) -> recovered via tangential neighbor!)
            pts_a = [[630.0, 126.0, 126.0], [632.0, 128.0, 128.0], [634.0, 130.0, 130.0], [636.0, 132.0, 132.0]]
            pts_b = [[644.0, 126.0, 126.0], [646.0, 128.0, 128.0], [648.0, 130.0, 130.0], [650.0, 132.0, 132.0]]
            payload = {
                "schema_version": 1,
                "origin_zyx": [0, 0, 0],
                "phase_zyx": [0, 0, 0],
                "cube_size": 640,
                "candidates": [
                    {
                        "seam_id": "0_0_0:1__0_0_1:2", "u": 1, "v": 2,
                        "cube_a": [0, 0, 0], "frag_a": 1, "cube_b": [0, 0, 1], "frag_b": 2,
                        "face_a": "+X", "face_b": "-X",
                        "geom_score": 100.0, "median_dist_vx": 0.5, "p75_dist_vx": 1.0,
                        "mean_abs_dot": 0.99, "matched_voxels": 200, "overlap_recall": 0.9,
                        "midpoint_xyz": [640.0, 130.0, 130.0],
                        "points_a_xyz": pts_a, "points_b_xyz": pts_b,
                    },
                    {
                        "seam_id": "0_0_0:3__0_0_1:4", "u": 3, "v": 4,
                        "cube_a": [0, 0, 0], "frag_a": 3, "cube_b": [0, 0, 1], "frag_b": 4,
                        "face_a": "+X", "face_b": "-X",
                        "geom_score": 100.0, "median_dist_vx": 0.5, "p75_dist_vx": 1.0,
                        "mean_abs_dot": 0.99, "matched_voxels": 200, "overlap_recall": 0.9,
                        "midpoint_xyz": [640.0, 210.0, 130.0],
                        "points_a_xyz": pts_a, "points_b_xyz": pts_b,
                    },
                ],
            }
            fc = candidates_from_json_payload(payload)
            dist, prob, _sa, _sb, na, nb, hit, stats = score_seams_from_face_cache_fast(
                fc, cache_dir, sigma=1.0, min_valid_pts=4, try_tangential_neighbors=True, max_shard_workers=2
            )
            self.assertEqual(int(hit[0]), 1)
            self.assertEqual(int(hit[1]), 1)
            expected_d = float(np.sqrt(0.1 ** 2 + 0.4 ** 2))
            self.assertAlmostEqual(float(dist[0]), expected_d, places=2)
            self.assertAlmostEqual(float(dist[1]), expected_d, places=2)
            self.assertEqual(int(na[0]), 4)
            self.assertEqual(int(nb[0]), 4)
            self.assertGreaterEqual(stats["n_cached_hits"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
