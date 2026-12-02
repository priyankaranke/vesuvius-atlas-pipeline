#!/usr/bin/env python3
"""Unit & dry-run integration tests for generalized E2E runner and Stage 5 archiver."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import archive_scroll
import run_scroll_e2e as e2e
from test_scroll_config import _write_fake_zarr


class TestPipelineE2E(unittest.TestCase):
    def test_dual_host_z_split_alignment(self):
        bbox = [640, 18872, 0, 8230, 0, 8388]
        b0, b1 = e2e.split_z_bbox_for_dual_host(bbox, cube_size=640)
        # Contiguous, non-overlapping, even-aligned, cube-aligned split
        self.assertEqual(b0[0], 640)
        self.assertEqual(b0[1], b1[0])
        self.assertEqual(b1[1], 18872)
        self.assertEqual((b0[1] - b0[0]) % 640, 0)
        self.assertTrue(all(v % 2 == 0 for v in b0 + b1))

        # Small slab <= 640 stays on single host
        s0, s1 = e2e.split_z_bbox_for_dual_host([0, 512, 0, 1000, 0, 1000], cube_size=640)
        self.assertEqual(s0, [0, 512, 0, 1000, 0, 1000])
        self.assertEqual(s1[0], s1[1])

    def test_merge_extract_and_studio_manifests(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            m1 = p / "m1.json"
            m2 = p / "m2.json"
            m1.write_text(json.dumps({"params": {"aff_boost": 2.0}, "cubes": [{"cz": 0, "cy": 0, "cx": 0, "n_fragments": 12}]}))
            m2.write_text(json.dumps({"params": {"aff_boost": 2.0}, "cubes": [{"cz": 1, "cy": 0, "cx": 0, "n_fragments": 18}]}))
            out_m = p / "merged_ext.json"
            res = e2e.merge_extract_manifests([m1, m2], out_m)
            self.assertEqual(res["summary"]["n_cubes_total"], 2)
            self.assertEqual(res["summary"]["n_fragments_total"], 30)

            s1 = p / "s1.json"
            s2 = p / "s2.json"
            s1.write_text(json.dumps({"voxel_um": 8.64, "feuilles": {"f1": {"text_clarity_score": 71.2}}}))
            s2.write_text(json.dumps({"voxel_um": 8.64, "feuilles": {"f2": {"text_clarity_score": 88.5}}}))
            out_s = p / "merged_studio.json"
            sres = e2e.merge_studio_indices([s1, s2], out_s)
            self.assertEqual(sres["n_scored"], 2)
            self.assertAlmostEqual(sres["feuilles"]["f2"]["text_clarity_score"], 88.5)

    def test_archive_offload_and_rehydrate_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "runs" / "scroll_test_v2"
            exp = run_dir / "export"
            (exp / "tifxyz" / "feuille_001").mkdir(parents=True)
            (exp / "tifxyz" / "feuille_001" / "x.tif").write_bytes(b"FAKE_X_TIF")
            (exp / "tifxyz" / "feuille_001" / "meta.json").write_text('{"scale":[0.1,0.1]}', encoding="utf-8")
            (exp / "studio" / "thumbs").mkdir(parents=True)
            (exp / "studio" / "studio_index.json").write_text(
                json.dumps({"n_scored": 1, "voxel_um": 8.64, "feuilles": {"feuille_001": {"ink_area_mm2_gt05": 42.0, "text_clarity_score": 77.5}}}),
                encoding="utf-8",
            )
            (exp / "studio" / "feuille_001_ct.png").write_bytes(b"PNG_CT")
            (exp / "export_manifest.json").write_text(
                json.dumps({"scroll": "ScrollTest", "voxel_um": 8.64, "feuilles": [{"name": "feuille_001", "area_mm2": 500.0}]}),
                encoding="utf-8",
            )
            (exp / "verify_tifxyz.json").write_text(
                json.dumps({"n_ok": 1, "n_checked": 1, "vol_shape_zyx": [256, 128, 128]}),
                encoding="utf-8",
            )
            (run_dir / "scroll_config.json").write_text(
                json.dumps({"scroll": "ScrollTest", "vol_shape_zyx": [256, 128, 128], "voxel_um": 8.64}),
                encoding="utf-8",
            )
            # Plant heavy disposable intermediates
            (run_dir / "extract").mkdir()
            (run_dir / "extract" / "cube.npz").write_bytes(b"HEAVY")
            (exp / "meshes").mkdir()
            (exp / "meshes" / "feuille_001.obj").write_text("v 0 0 0\n", encoding="utf-8")

            arc_dir = Path(td) / "archive"
            res = archive_scroll.archive_scroll_run(
                run_dir, arc_dir, offload_intermediates=True, zstd_level=1
            )
            self.assertTrue((arc_dir / "SHA256SUMS.txt").is_file())
            self.assertTrue((arc_dir / "README.md").is_file())
            self.assertTrue((arc_dir / "rehydrate_scroll.py").is_file())
            self.assertIn("extract", res["offloaded"])
            self.assertIn("export/meshes", res["offloaded"])
            # Critical dashboard assets MUST still exist in run_dir after offload!
            self.assertTrue((exp / "tifxyz" / "feuille_001" / "x.tif").is_file())
            self.assertTrue((exp / "studio" / "studio_index.json").is_file())
            self.assertFalse((run_dir / "extract").exists())

            # Rehydrate into clean dir
            re_dir = Path(td) / "rehydrated"
            archive_scroll.rehydrate_bundle(arc_dir, re_dir)
            self.assertEqual((re_dir / "export" / "tifxyz" / "feuille_001" / "x.tif").read_bytes(), b"FAKE_X_TIF")
            self.assertEqual((re_dir / "export" / "studio" / "feuille_001_ct.png").read_bytes(), b"PNG_CT")

    def test_e2e_dry_run_single_and_dual_host(self):
        with tempfile.TemporaryDirectory() as td:
            zarr_grp = Path(td) / "ScrollDry" / "20260101000000-9.000um.zarr"
            _write_fake_zarr(zarr_grp, shape_zyx=(256, 128, 128))
            run_dir = Path(td) / "run_dual"
            rc = e2e.main(
                [
                    "--ct-url", str(zarr_grp),
                    "--run-dir", str(run_dir),
                    "--hosts", "172.26.0.1,172.26.0.2",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            plan = json.loads((run_dir / "e2e_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["topology"], "dual_gh200")
            self.assertEqual(plan["peer_host"], "172.26.0.2")
            self.assertEqual(plan["vol_shape_zyx"], [256, 128, 128])
            self.assertAlmostEqual(plan["voxel_um"], 9.0)
            self.assertIn("hw_profile", plan)

            # Verify GH200 vs portable generic fallback profile gating
            run_gh = Path(td) / "run_gh200"
            self.assertEqual(
                e2e.main(["--ct-url", str(zarr_grp), "--run-dir", str(run_gh), "--hw-profile", "gh200", "--fp8", "--dry-run"]),
                0,
            )
            plan_gh = json.loads((run_gh / "e2e_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_gh["hw_profile"]["name"], "gh200")
            self.assertTrue(plan_gh["effective_params"]["fp8"])
            self.assertEqual(plan_gh["effective_params"]["infer_batch_size"], 16)
            self.assertEqual(plan_gh["effective_params"]["stream_jobs"], 8)
            self.assertEqual(plan_gh["effective_params"]["stream_max_cpu_threads"], 64)
            self.assertFalse(plan_gh["effective_params"]["keep_stage1_zarr"])

            run_gen = Path(td) / "run_generic"
            self.assertEqual(
                e2e.main(["--ct-url", str(zarr_grp), "--run-dir", str(run_gen), "--hw-profile", "generic", "--fp8", "--dry-run"]),
                0,
            )
            plan_gen = json.loads((run_gen / "e2e_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_gen["hw_profile"]["name"], "generic")
            # Portable fallback must automatically disable Hopper FP8!
            self.assertFalse(plan_gen["effective_params"]["fp8"])
            self.assertEqual(plan_gen["effective_params"]["compile_mode"], "default")
            self.assertEqual(plan_gen["effective_params"]["studio_shards_per_gpu"], 1)


if __name__ == "__main__":
    unittest.main()
