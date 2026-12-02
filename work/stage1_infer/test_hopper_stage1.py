#!/usr/bin/env python3
"""Unit tests for Stage 1+1B Hopper Fast Engine, RAM-Stream GC, & Dual-GH200 Z-Sharding."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_WORK_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_WORK_DIR / "perf_r2"), str(_WORK_DIR / "stage1b_embed")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from face_embed_cache import DEFAULT_HALF_WIDTH_L0, FaceEmbedCacheReader, FaceEmbedCacheWriter
from gpu_tile_postproc import (
    box_fg_upper_bound,
    build_coarse_fg_integral,
    triton_compute_13dir_affinities,
)
from infer_fused import compute_cost_balanced_z_shard
from merge_stage1_shards import merge_extract_shards, merge_face_embed_caches
from model_embed import compute_13dir_affinities
from slab_streamer import SlabExtractStreamer, _unlink_macro_tile_zarr_chunks


class TestHopperStage1Infra(unittest.TestCase):
    def test_coarse_fg_integral_exact_and_upper_bound(self) -> None:
        rng = np.random.default_rng(123)
        ct = rng.integers(0, 20, size=(140, 140, 140), dtype=np.uint8)
        ps = build_coarse_fg_integral(ct, ct_threshold=5, cell=8)
        # Aligned box -> strictly exact
        exact_np = int(np.count_nonzero(ct[16:128, 24:120, 8:136] > 5))
        exact_ps = box_fg_upper_bound(ps, 16, 128, 24, 120, 8, 136, cell=8)
        self.assertEqual(exact_np, exact_ps)
        # Unaligned box -> guaranteed >= exact count
        unaligned_np = int(np.count_nonzero(ct[3:125, 11:119, 5:123] > 5))
        unaligned_ps = box_fg_upper_bound(ps, 3, 125, 11, 119, 5, 123, cell=8)
        self.assertGreaterEqual(unaligned_ps, unaligned_np)

    def test_cost_balanced_z_shard_coverage_and_tta_balance(self) -> None:
        bbox = (0, 19416, 0, 7948, 0, 7948)
        l4 = np.ones((19416 // 16, 7948 // 16, 7948 // 16), dtype=bool)
        c0, i0 = compute_cost_balanced_z_shard(
            bbox, shard_id=0, num_shards=2, cube_size=640, tta_z_min=10240, tta_n_views=2, l4_mask=l4
        )
        c1, i1 = compute_cost_balanced_z_shard(
            bbox, shard_id=1, num_shards=2, cube_size=640, tta_z_min=10240, tta_n_views=2, l4_mask=l4
        )
        # Disjoint & exhaustive core coverage
        self.assertEqual(c0[0], 0)
        self.assertEqual(c0[1], c1[0])
        self.assertEqual(c1[1], 19416)
        # Exact 640-cube aligned split!
        self.assertEqual(c0[1] % 640, 0)
        # Because upper Z >= 10240 has 2x TTA cost, Shard 0 should get > half of Z!
        self.assertGreater(c0[1], 19416 // 2)
        # Exact 128-vx halo at internal boundary
        self.assertEqual(i0[0], 0)
        self.assertEqual(i0[1], c0[1] + 128)
        self.assertEqual(i1[0], c1[0] - 128)
        self.assertEqual(i1[1], 19416)

    def test_triton_aff13_matches_reference(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        emb = torch.randn((2, 16, 16, 16, 16), dtype=torch.float32, device=dev)
        ref = compute_13dir_affinities(emb, sigma=1.0)
        got = triton_compute_13dir_affinities(emb, sigma=1.0)
        self.assertLess(float((ref - got).abs().max().item()), 1e-5)

    def test_face_cache_hw32_and_shard_merge(self) -> None:
        self.assertEqual(DEFAULT_HALF_WIDTH_L0, 32)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s0 = root / "fc_s0"
            s1 = root / "fc_s1"
            merged = root / "fc_merged"
            rng = np.random.default_rng(7)
            band = np.full((128, 128, 128), 0.9, dtype=np.float32)
            emb0 = rng.standard_normal((16, 64, 64, 64)).astype(np.float32)
            emb1 = rng.standard_normal((16, 64, 64, 64)).astype(np.float32)

            w0 = FaceEmbedCacheWriter(s0, bbox_origin_zyx=(0, 0, 0), async_capture=False)
            w0.maybe_capture_tile(576, 0, 0, band, emb0)
            w0.close()

            w1 = FaceEmbedCacheWriter(s1, bbox_origin_zyx=(0, 0, 0), async_capture=False)
            w1.maybe_capture_tile(1248, 0, 0, band, emb1)
            w1.close()

            m = merge_face_embed_caches([s0, s1], merged)
            self.assertIn("0:640", m["shards"])
            self.assertIn("0:1280", m["shards"])
            reader = FaceEmbedCacheReader(merged)
            self.assertEqual(reader.half_width_l0, 32)
            sh0 = reader._load_shard(0, 640)
            sh1 = reader._load_shard(0, 1280)
            self.assertIn((576, 0, 0), sh0)
            self.assertIn((1248, 0, 0), sh1)

    def test_slab_streamer_unlink_gc_and_extract_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zarr_dir = root / "stage1.zarr"
            (zarr_dir / "band" / "0" / "0").mkdir(parents=True)
            (zarr_dir / "band" / "0" / "0" / "0").write_bytes(b"abc")
            (zarr_dir / "ct_mask" / "0" / "0").mkdir(parents=True)
            (zarr_dir / "ct_mask" / "0" / "0" / "0").write_bytes(b"def")
            (zarr_dir / "normal" / "0" / "0" / "0").mkdir(parents=True)
            (zarr_dir / "normal" / "0" / "0" / "0" / "0").write_bytes(b"ghi")
            (zarr_dir / ".zattrs").write_text(
                json.dumps({"bbox_zyx": [0, 1280, 0, 640, 0, 640], "slab_z": 640, "block_yx": 640, "chunk_size": 128})
            )
            (zarr_dir / ".completed_macro_tiles.json").write_text(
                json.dumps({"completed": ["0_640_0_640_0_640", "640_1280_0_640_0_640"]})
            )

            def _dummy_worker(job: dict) -> dict:
                cpath = Path(job["cpath"])
                cpath.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cpath, meta_json=json.dumps({"n_fragments": 3, "n_splits": 1, "elapsed_s": 0.01}))
                return {"n_fragments": 3, "n_splits": 1, "elapsed_s": 0.01}

            ext0 = root / "ext_s0"
            ext1 = root / "ext_s1"
            st0 = SlabExtractStreamer(
                pred_path=zarr_dir,
                out_dir=ext0,
                slab_z=640,
                block_yx=640,
                cube_size=640,
                halo=32,
                workers=1,
                use_process_pool=False,
                worker_fn=_dummy_worker,
                unlink_consumed_macro_tiles=False,
                global_origin_zyx=(0, 0, 0),
                core_z_range=(0, 640),
            )
            st0.run(once=True, verbose=False)

            st1 = SlabExtractStreamer(
                pred_path=zarr_dir,
                out_dir=ext1,
                slab_z=640,
                block_yx=640,
                cube_size=640,
                halo=32,
                workers=1,
                use_process_pool=False,
                worker_fn=_dummy_worker,
                unlink_consumed_macro_tiles=True,
                global_origin_zyx=(0, 0, 0),
                core_z_range=(640, 1280),
            )
            st1.run(once=True, verbose=False)
            # Chunk (0,0,0) in macro-tile 0_640_0_640_0_640 was depended on by cube (1,0,0) via halo=32,
            # so once cube (1,0,0) finished in st1, GC unlinked it!
            self.assertGreaterEqual(st1.n_chunks_unlinked, 3)
            self.assertFalse((zarr_dir / "band" / "0" / "0" / "0").exists())

            # Merge shard 0 (cz=0) + shard 1 (cz=1) -> unified 2-cube extract
            merged = root / "ext_merged"
            m = merge_extract_shards([ext0, ext1], merged, full_bbox_zyx=(0, 1280, 0, 640, 0, 640))
            self.assertEqual(m["summary"]["n_cubes_completed"], 2)
            self.assertEqual([c["cube_id"] for c in m["cubes"]], [[0, 0, 0], [1, 0, 0]])
            self.assertTrue((merged / "cubes" / "cube_000_000_000.npz").exists())
            self.assertTrue((merged / "cubes" / "cube_001_000_000.npz").exists())

    def test_slab_streamer_stop_event_aborts_cleanly(self) -> None:
        import threading
        import time as _time

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zarr_dir = root / "stage1.zarr"
            zarr_dir.mkdir(parents=True)
            (zarr_dir / ".zattrs").write_text(
                json.dumps({"bbox_zyx": [0, 640, 0, 640, 0, 640], "slab_z": 640, "block_yx": 640, "chunk_size": 128})
            )
            st = SlabExtractStreamer(
                pred_path=zarr_dir,
                out_dir=root / "ext",
                slab_z=640,
                block_yx=640,
                cube_size=640,
                halo=32,
                workers=1,
                use_process_pool=False,
                poll_sec=5.0,
            )
            evt = threading.Event()
            t0 = _time.perf_counter()
            t = threading.Thread(target=lambda: (_time.sleep(0.1), evt.set()))
            t.start()
            st.run(once=False, verbose=False, stop_event=evt)
            t.join()
            self.assertLess(_time.perf_counter() - t0, 2.0)

    def test_h3_fast_z1_npz_roundtrip(self) -> None:
        v2_tta = str(_WORK_DIR / "v2_exp_tta")
        if v2_tta not in sys.path:
            sys.path.insert(0, v2_tta)
        from micro_crack_bridge import _copy_npz_update_meta_z1, _save_npz_fast_z1

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "in.npz"
            p2 = root / "out.npz"
            arr = np.arange(24, dtype=np.float32).reshape(8, 3)
            _save_npz_fast_z1(p1, {"cube_id": [0, 0, 0], "n_fragments": 1}, {"f0_core_pos": arr})
            _copy_npz_update_meta_z1(p1, p2, {"cube_id": [0, 0, 0], "n_fragments": 1, "h3_bridge_stats": {"n_merges": 0}})
            with np.load(p2, allow_pickle=False) as d:
                meta = json.loads(str(d["meta_json"]))
                self.assertEqual(meta["h3_bridge_stats"]["n_merges"], 0)
                np.testing.assert_array_equal(d["f0_core_pos"], arr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
