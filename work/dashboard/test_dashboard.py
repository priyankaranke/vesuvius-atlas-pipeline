#!/usr/bin/env python3
"""End-to-end smoke test for `dashboard_server.py` (REST APIs, binary QOV1/QOS1/QFM1 parsing,
exact vertex alignment with `studio/*.bin`, and live hot-reload when Studio scores appear).

Runs locally on CPU with synthetic tifxyz + studio files:
  python3 test_dashboard.py
"""
from __future__ import annotations

import json
import struct
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile

from dashboard_server import DashboardRegistry, make_handler


def _make_synthetic_export(exp_dir: Path) -> None:
    (exp_dir / "tifxyz").mkdir(parents=True, exist_ok=True)
    (exp_dir / "unwraps").mkdir(parents=True, exist_ok=True)

    records = []
    for idx, name in enumerate(("feuille_001", "feuille_002")):
        H, W = 24, 30
        rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        x = 3000.0 + cc * 10.0
        y = 3200.0 + idx * 40.0 + 15.0 * np.sin(cc / 6.0)
        z = 12000.0 + rr * 10.0
        mask = np.full((H, W), 255, dtype=np.uint8)
        mask[0, 0] = 0  # one invalid corner to test non-trivial valid_mask indexing!
        x[0, 0] = y[0, 0] = z[0, 0] = -1.0

        seg_dir = exp_dir / "tifxyz" / f"{name}.tifxyz"
        seg_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(seg_dir / "x.tif"), x)
        tifffile.imwrite(str(seg_dir / "y.tif"), y)
        tifffile.imwrite(str(seg_dir / "z.tif"), z)
        tifffile.imwrite(str(seg_dir / "mask.tif"), mask)
        meta = {
            "name": name,
            "scale": [0.1, 0.1],
            "voxel_size_um": 9.362,
            "bbox": [[3000.0, 3200.0, 12000.0], [3290.0, 3300.0, 12230.0]],
        }
        (seg_dir / "meta.json").write_text(json.dumps(meta))

        Image.fromarray(np.full((64, 64), 140, dtype=np.uint8)).save(
            exp_dir / "unwraps" / f"unwrap_{name}.png"
        )
        records.append(
            {
                "name": name,
                "n_cubes": 4 + idx,
                "n_fragments": 5 + idx,
                "area_mm2": 120.5 - idx * 30.0,
                "mesh_area_mm2": 120.5 - idx * 30.0,
                "grid_shape_hw": [H, W],
                "n_verts": int((mask > 0).sum()),
                "n_faces": (H - 1) * (W - 1) * 2 - 2,
                "verts_per_mm2": 121.0,
                "tifxyz_dir": str(seg_dir),
                "color_rgb": [220, 80, 140] if idx == 0 else [70, 200, 230],
            }
        )

    manifest = {
        "grid_step": 10.0,
        "voxel_um": 9.362,
        "n_exported": len(records),
        "feuilles": records,
    }
    (exp_dir / "export_manifest.json").write_text(json.dumps(manifest))


class TestDashboardServer(unittest.TestCase):
    def test_all_endpoints_and_live_studio_hot_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "export"
            _make_synthetic_export(exp)

            static_dir = Path(__file__).resolve().parent / "static"
            reg = DashboardRegistry(explicit_tracks=[("demo", "Demo Track", exp)])
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(reg, static_dir))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. HTML + health + tracks
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("PHerc", html)
                health = json.loads(urllib.request.urlopen(f"{base}/api/health").read())
                self.assertEqual(health["status"], "ok")
                tracks = json.loads(urllib.request.urlopen(f"{base}/api/tracks").read())["tracks"]
                self.assertEqual(len(tracks), 1)
                self.assertEqual(tracks[0]["n_studio_scored"], 0)

                # 2. Manifest (pre-Studio)
                mf = json.loads(urllib.request.urlopen(f"{base}/api/track/demo/manifest").read())
                self.assertEqual(mf["n_feuilles"], 2)
                self.assertEqual(mf["n_studio_scored"], 0)
                self.assertFalse(mf["feuilles"][0]["has_studio"])

                # 3. Overview binary mesh (`QOV1`)
                ov = urllib.request.urlopen(f"{base}/api/track/demo/overview_mesh.bin").read()
                magic, nv, ni, nf = struct.unpack_from("<4sIII", ov, 0)
                self.assertEqual(magic, b"QOV1")
                self.assertEqual(nf, 2)
                self.assertEqual(nv, 2 * (24 * 30 - 1))
                self.assertGreater(ni, 1000)

                # 4. Single feuille binary mesh (`QFM1`) + fallback CT PNG
                fm = urllib.request.urlopen(f"{base}/api/track/demo/feuille/feuille_001/mesh.bin").read()
                fmagic, fnv, fni, fflags, gh, gw = struct.unpack_from("<4sIIIII", fm, 0)
                self.assertEqual(fmagic, b"QFM1")
                self.assertEqual(fnv, 24 * 30 - 1)
                self.assertEqual((gh, gw), (24, 30))
                self.assertTrue(bool(fflags & 1))   # fallback unwrap_feuille_001.png exists
                self.assertFalse(bool(fflags & 2))  # no studio.png yet
                ct_png = urllib.request.urlopen(f"{base}/api/track/demo/feuille/feuille_001/ct.png").read()
                self.assertTrue(ct_png.startswith(b"\x89PNG"))

                # 5. Drop in live Studio files matching #133 contract -> verify instant hot-reload!
                st_dir = exp / "studio"
                st_dir.mkdir(parents=True, exist_ok=True)
                n_valid = 24 * 30 - 1
                v_st = np.full(n_valid, 210, dtype=np.uint8)
                v_ct = np.full(n_valid, 155, dtype=np.uint8)
                v_st.tofile(st_dir / "feuille_001_vertex_studio.bin")
                v_ct.tofile(st_dir / "feuille_001_vertex_ct.bin")
                Image.fromarray(np.full((48, 60), 180, dtype=np.uint8)).save(st_dir / "feuille_001_ct.png")
                Image.fromarray(np.full((48, 60), 220, dtype=np.uint8)).save(st_dir / "feuille_001_studio.png")
                idx_payload = {
                    "schema_version": 1,
                    "model_name": "studio",
                    "updated_utc": "2026-11-28T18:00:00Z",
                    "n_scored": 1,
                    "feuilles": {
                        "feuille_001": {
                            "name": "feuille_001",
                            "n_valid_verts": n_valid,
                            "grid_shape_hw": [24, 30],
                            "png_shape_hw": [48, 60],
                            "max_prob": 0.94,
                            "p99_prob": 0.89,
                            "p95_prob": 0.72,
                            "mean_prob": 0.14,
                            "ink_area_mm2_gt05": 18.4,
                            "ink_area_mm2_gt03": 29.1,
                            "ct_png": "feuille_001_ct.png",
                            "studio_png": "feuille_001_studio.png",
                            "vertex_studio_bin": "feuille_001_vertex_studio.bin",
                            "vertex_ct_bin": "feuille_001_vertex_ct.bin",
                        }
                    },
                }
                (st_dir / "studio_index.json").write_text(json.dumps(idx_payload))

                # Re-query manifest, overview_studio.bin, feuille mesh.bin, and studio.png!
                mf2 = json.loads(urllib.request.urlopen(f"{base}/api/track/demo/manifest").read())
                self.assertEqual(mf2["n_studio_scored"], 1)
                self.assertTrue(mf2["feuilles"][0]["has_studio"])
                self.assertAlmostEqual(mf2["feuilles"][0]["studio_p99"], 0.89, places=3)

                os_bin = urllib.request.urlopen(f"{base}/api/track/demo/overview_studio.bin").read()
                omagic, onv, on_scored = struct.unpack_from("<4sII", os_bin, 0)
                self.assertEqual(omagic, b"QOS1")
                self.assertEqual(onv, nv)
                self.assertEqual(on_scored, 1)
                pad_nv = (nv + 3) & ~3
                st_arr = np.frombuffer(os_bin, dtype=np.uint8, count=nv, offset=12 + pad_nv)
                self.assertEqual(int(st_arr[0]), 210)
                self.assertEqual(int(st_arr[n_valid - 1]), 210)
                self.assertEqual(int(st_arr[n_valid]), 0)  # feuille_002 not scored yet

                fm2 = urllib.request.urlopen(f"{base}/api/track/demo/feuille/feuille_001/mesh.bin").read()
                _, _, _, fflags2, _, _ = struct.unpack_from("<4sIIIII", fm2, 0)
                self.assertEqual(fflags2, 1 | 2 | 4 | 8)  # all 4 flags lit up!
                st_png = urllib.request.urlopen(f"{base}/api/track/demo/feuille/feuille_001/studio.png").read()
                self.assertTrue(st_png.startswith(b"\x89PNG"))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_decimated_overview_maximum_filter_and_ply(self):
        """Verify stride > 1 decimation preserves thin ink strokes via maximum_filter
        and reads per-cube frag_rgb + normals from bundled_fragments.ply."""
        from dashboard_server import TrackState

        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "export"
            (exp / "tifxyz").mkdir(parents=True, exist_ok=True)
            H, W = 90, 90  # 8100 verts -> forces base_stride > 1 when target_overview_verts=1200
            rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
            x = 2000.0 + cc * 10.0
            y = 2500.0 + 10.0 * np.sin(cc / 10.0)
            z = 10000.0 + rr * 10.0
            mask = np.full((H, W), 255, dtype=np.uint8)
            seg_dir = exp / "tifxyz" / "feuille_001.tifxyz"
            seg_dir.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(str(seg_dir / "x.tif"), x)
            tifffile.imwrite(str(seg_dir / "y.tif"), y)
            tifffile.imwrite(str(seg_dir / "z.tif"), z)
            tifffile.imwrite(str(seg_dir / "mask.tif"), mask)
            (seg_dir / "meta.json").write_text(json.dumps({"scale": [0.1, 0.1], "voxel_size_um": 9.362}))

            n_v = H * W
            # Write synthetic bundled_fragments.ply with distinct frag_rgb=(11, 222, 33)
            v_dtype = np.dtype([
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ])
            v_arr = np.zeros(n_v, dtype=v_dtype)
            v_arr["x"] = x.ravel()
            v_arr["y"] = y.ravel()
            v_arr["z"] = z.ravel()
            v_arr["ny"] = 1.0
            v_arr["r"], v_arr["g"], v_arr["b"] = 11, 222, 33
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {n_v}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float nx\nproperty float ny\nproperty float nz\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode("ascii")
            (exp / "bundled_fragments.ply").write_bytes(header + v_arr.tobytes())

            (exp / "export_manifest.json").write_text(json.dumps({
                "grid_step": 10.0, "voxel_um": 9.362, "n_exported": 1,
                "feuilles": [{
                    "name": "feuille_001", "n_cubes": 3, "n_fragments": 3,
                    "area_mm2": 700.0, "mesh_area_mm2": 700.0, "grid_shape_hw": [H, W],
                    "n_verts": n_v, "n_faces": (H - 1) * (W - 1) * 2, "verts_per_mm2": 100.0,
                    "tifxyz_dir": str(seg_dir), "color_rgb": [200, 100, 50],
                }],
            }))

            # Place a thin 1-pixel ink stroke at row=1, col=1 (OFF the stride=3 grid sample!)
            st_dir = exp / "studio"
            st_dir.mkdir(parents=True, exist_ok=True)
            st_grid = np.zeros((H, W), dtype=np.uint8)
            st_grid[1, 1] = 250
            st_grid.ravel().tofile(st_dir / "feuille_001_vertex_studio.bin")
            (st_dir / "studio_index.json").write_text(json.dumps({
                "schema_version": 1, "model_name": "studio", "updated_utc": "2026-11-28T18:05:00Z",
                "n_scored": 1, "feuilles": {
                    "feuille_001": {
                        "max_prob": 0.98, "p99_prob": 0.5, "p95_prob": 0.1, "mean_prob": 0.01,
                        "ink_area_mm2_gt05": 0.1, "ink_area_mm2_gt03": 0.1, "best_sign": -1,
                        "vertex_studio_bin": "feuille_001_vertex_studio.bin",
                    }
                },
            }))

            ts = TrackState("decim", "Decim Track", exp, target_overview_verts=1200)
            ov = ts.build_overview_mesh_bin()
            magic, nv, ni, nf = struct.unpack_from("<4sIII", ov, 0)
            self.assertEqual(magic, b"QOV1")
            self.assertLess(nv, n_v)  # confirmed decimated (stride > 1)
            self.assertGreater(int(ts._overview_geom["strides_used"][0]), 1)
            # Parse frag_rgb and studio_u8 from exact wire offsets
            pad4 = lambda n: (n + 3) & ~3
            off = 40 + nv * 12 + pad4(nv * 3) + ni * 4 + pad4(nv * 2) + pad4(nv * 3)
            frag_rgb = np.frombuffer(ov, dtype=np.uint8, count=nv * 3, offset=off).reshape(nv, 3)
            self.assertTrue(np.all(frag_rgb[:, 0] == 11) and np.all(frag_rgb[:, 1] == 222))
            off += pad4(nv * 3) + pad4(nv)
            studio_u8 = np.frombuffer(ov, dtype=np.uint8, count=nv, offset=off)
            # Thin 1-px ink at (1, 1) must survive decimation via maximum_filter!
            self.assertEqual(int(studio_u8.max()), 250)
            # And manifest carries best_sign
            mf = ts.get_manifest_payload()
            self.assertEqual(mf["feuilles"][0]["studio_best_sign"], -1)

    def test_ablation_reference_and_cube_coverage_endpoints(self):
        """Verify /api/ablation, /api/reference(/<file>), path-traversal rejection,
        and /api/track/<tid>/cube_coverage.json with extract_manifest.json."""
        import urllib.error

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_dir = tmp_p / "run_demo"
            exp = run_dir / "export"
            _make_synthetic_export(exp)

            # Add extract_manifest.json with one active stitched cube + one ABSENT cube (has extracted frags, 0 stitched!)
            ext_dir = run_dir / "extract"
            ext_dir.mkdir(parents=True, exist_ok=True)
            (ext_dir / "extract_manifest.json").write_text(json.dumps({
                "cube_size": 640,
                "origin_zyx": [11520, 2560, 2560],
                "shape_zyx": [1280, 1280, 1280],
                "phase_zyx": [0, 0, 0],
                "cubes": [
                    {"cube_id": [0, 1, 0], "n_fragments": 12, "n_splits": 1},
                    {"cube_id": [1, 1, 1], "n_fragments": 9, "n_splits": 0},  # absent fit!
                ],
            }))

            # Add synthetic Qual reference PNGs
            ref_dir = tmp_p / "ref_demo"
            ref_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((32, 32), 120, dtype=np.uint8)).save(ref_dir / "frame_068.png")

            static_dir = Path(__file__).resolve().parent / "static"
            reg = DashboardRegistry(explicit_tracks=[("demo", "Demo Track", exp)])
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(reg, static_dir, ref_dir=ref_dir))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. /api/reference & allowlist security
                ref_meta = json.loads(urllib.request.urlopen(f"{base}/api/reference").read())
                self.assertEqual(ref_meta["n_feuilles"], 422)
                f068 = [f for f in ref_meta["frames"] if f["file"] == "frame_068.png"][0]
                self.assertTrue(f068["available"])
                png = urllib.request.urlopen(f"{base}/api/reference/frame_068.png").read()
                self.assertTrue(png.startswith(b"\x89PNG"))
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/reference/..%2Fsecret.png")
                self.assertEqual(ctx.exception.code, 404)

                # 2. /api/ablation
                ab = json.loads(urllib.request.urlopen(f"{base}/api/ablation").read())
                self.assertEqual(ab["qual_reference"]["mean_mm2_per_cube"], 35.9)
                self.assertEqual(len(ab["tracks"]), 1)
                row = ab["tracks"][0]
                self.assertEqual(row["n_feuilles"], 2)
                self.assertAlmostEqual(row["total_area_cm2"], (120.5 + 90.5) / 100.0, places=2)
                self.assertAlmostEqual(row["mean_mm2_per_cube"], (120.5 + 90.5) / 9.0, places=1)

                # 3. /api/track/demo/cube_coverage.json
                cov = json.loads(urllib.request.urlopen(f"{base}/api/track/demo/cube_coverage.json").read())
                self.assertTrue(cov["has_extract_manifest"])
                self.assertGreaterEqual(cov["counts"]["absent"], 1)
                absent_cubes = [c for c in cov["cubes"] if c["cube_id"] == [1, 1, 1]]
                self.assertEqual(len(absent_cubes), 1)
                self.assertEqual(absent_cubes[0]["status"], "absent")
                self.assertEqual(absent_cubes[0]["n_extracted_fragments"], 9)
                # Total stitched area across all cubes matches sum of exported feuille areas
                sum_area = sum(c["stitched_area_mm2"] for c in cov["cubes"])
                self.assertAlmostEqual(sum_area, 211.0, delta=0.5)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_pins_slice_gallery_thumb_and_scorecard(self):
        """Verify 4-metric scorecard, /thumb_overlay.png, GET/POST/DELETE /api/pins persistence,
        and live 3-panel /api/slice (CT + atlas-mini-h band)."""
        from dashboard_server import PinStore, SliceService

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exp = tmp_p / "pherc0211_test_run" / "export"
            _make_synthetic_export(exp)

            # Add synthetic Studio PNGs with low (0.32), mid (0.50), and high (0.94) ink bands
            # to verify exact Google Turbo RGB diversity (cyan/blue -> green -> crimson red, NOT flat yellow!)
            st_dir = exp / "studio"
            st_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((64, 96), 150, dtype=np.uint8)).save(st_dir / "feuille_001_ct.png")
            st_arr = np.zeros((64, 96), dtype=np.uint8)
            st_arr[10:54, 8:32] = 80    # p ~ 0.31 -> Turbo cyan/blue (B > R)
            st_arr[10:54, 34:60] = 128  # p ~ 0.50 -> Turbo green (G > R, G > B)
            st_arr[10:54, 62:88] = 240  # p ~ 0.94 -> Turbo crimson red (R > G, R > B)
            Image.fromarray(st_arr).save(st_dir / "feuille_001_studio.png")
            (st_dir / "studio_index.json").write_text(json.dumps({
                "schema_version": 1, "model_name": "studio", "updated_utc": "2026-11-30T00:00:00Z",
                "n_scored": 1, "feuilles": {
                    "feuille_001": {
                        "max_prob": 0.96, "p99_prob": 0.91, "p95_prob": 0.70, "mean_prob": 0.15,
                        "ink_area_mm2_gt05": 42.5, "ink_area_mm2_gt03": 60.0,
                        "ct_png": "feuille_001_ct.png", "studio_png": "feuille_001_studio.png",
                    }
                },
            }))

            # Synthetic NPZ CT & Stage 1 band volumes for local /api/slice verification
            ct_npz = tmp_p / "ct.npz"
            bd_npz = tmp_p / "band.npz"
            ct_vol = np.full((32, 64, 64), 120, dtype=np.uint8)
            bd_vol = np.zeros((32, 64, 64), dtype=np.uint8)
            bd_vol[:, 30:34, :] = 230
            meta_j = json.dumps({"z0": 1000, "y0": 2000, "x0": 3000})
            np.savez(ct_npz, ct=ct_vol, meta_json=meta_j)
            np.savez(bd_npz, band=bd_vol, meta_json=meta_j)

            pins_p = tmp_p / "pins.json"
            static_dir = Path(__file__).resolve().parent / "static"
            reg = DashboardRegistry(explicit_tracks=[("p211", "PHerc0211 Test", exp)])
            pstore = PinStore(pins_p)
            sserv = SliceService(reg, default_pred_zarr=bd_npz, default_ct_url=str(ct_npz))
            srv = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(reg, static_dir, pin_store=pstore, slice_service=sserv),
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Dynamic scroll detection (PHerc0211) & 4-metric scorecard
                mf = json.loads(urllib.request.urlopen(f"{base}/api/track/p211/manifest").read())
                self.assertEqual(mf["scroll"], "PHerc0211")
                sc = mf["scorecard"]
                self.assertAlmostEqual(sc["total_ink_cm2"], 0.425, places=3)
                self.assertEqual(sc["purity_pct"], 100.0)
                self.assertEqual(sc["top_sheet_id"], "feuille_001")

                # 2. First-Letters Ink Gallery thumbnail PNG — verify true Turbo RGB diversity (cyan/blue, green, crimson red!)
                import io
                from dashboard_server import THUMB_TURBO_VERSION, _TURBO_LUT
                self.assertEqual(THUMB_TURBO_VERSION, "turbo_v2")
                # Exact Anton Mikhailov Turbo stops: low blue/cyan, mid green, high crimson
                self.assertGreater(int(_TURBO_LUT[64, 2]), int(_TURBO_LUT[64, 0]) + 100)   # t=0.25 cyan-blue
                self.assertGreater(int(_TURBO_LUT[128, 1]), int(_TURBO_LUT[128, 2]) + 100) # t=0.50 green
                self.assertGreater(int(_TURBO_LUT[235, 0]), int(_TURBO_LUT[235, 1]) + 100) # t=0.92 red/crimson

                thumb = urllib.request.urlopen(f"{base}/api/track/p211/feuille/feuille_001/thumb_overlay.png?size=128").read()
                self.assertTrue(thumb.startswith(b"\x89PNG"))
                t_rgb = np.asarray(Image.open(io.BytesIO(thumb)).convert("RGB"))
                # Left band (p~0.31) must be blue/cyan-dominant (B > R), right band (p~0.94) crimson/red-dominant (R > G + 40)
                lo_px = t_rgb[32, 20]
                hi_px = t_rgb[32, 75]
                self.assertGreater(int(lo_px[2]), int(lo_px[0]), f"Expected blue/cyan at low prob, got {lo_px}")
                self.assertGreater(int(hi_px[0]), int(hi_px[1]) + 40, f"Expected crimson red at high prob, got {hi_px}")

                # 3. Click-to-Pin GET / POST / persistence / DELETE
                req = urllib.request.Request(
                    f"{base}/api/pins",
                    data=json.dumps({
                        "track_id": "p211", "scroll": "PHerc0211", "feuille_id": "feuille_001",
                        "xyz": [3032.0, 2032.0, 1016.0], "category": "bent_region", "note": "Sharp crease",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                created = json.loads(urllib.request.urlopen(req).read())["pin"]
                pid = created["id"]
                self.assertEqual(created["category"], "bent_region")
                self.assertTrue(pins_p.is_file())
                listed = json.loads(urllib.request.urlopen(f"{base}/api/pins?track=p211").read())["pins"]
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["id"], pid)

                del_req = urllib.request.Request(f"{base}/api/pins/{pid}", method="DELETE")
                del_res = json.loads(urllib.request.urlopen(del_req).read())
                self.assertEqual(del_res["deleted"], pid)
                listed2 = json.loads(urllib.request.urlopen(f"{base}/api/pins").read())["pins"]
                self.assertEqual(len(listed2), 0)

                # 4. Live 3-panel CT + Band Slice Inspector (/api/slice)
                with urllib.request.urlopen(f"{base}/api/slice?track=p211&x=3032&y=2032&z=1016&plane=xy&size=64") as resp:
                    self.assertEqual(resp.headers.get("X-Slice-Has-CT"), "1")
                    self.assertEqual(resp.headers.get("X-Slice-Has-Band"), "1")
                    sl_png = resp.read()
                self.assertTrue(sl_png.startswith(b"\x89PNG"))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_hot_reload_export_manifest_canonical_order_and_ink_area_sort(self):
        """Verify: (1) Wave 1->Wave 2 export_manifest.json re-export hot-reloads n_feuilles & overview,
        (2) DashboardRegistry keeps canonical DEFAULT_TRACK_SPECS priority when full_vcgrow appears late,
        (3) studio_ink_mm2 values merge cleanly and sort strictly descending by ink area."""
        import os, time

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            # Initially ONLY demo_v3 exists (0 Studio scores)
            demo_v3_exp = runs / "pherc0257_demo_slab_stage2_v3" / "export"
            _make_synthetic_export(demo_v3_exp)

            reg = DashboardRegistry(runs_dir=runs)
            tracks0 = reg.list_tracks()
            self.assertEqual([t["id"] for t in tracks0], ["demo_v3"])

            # Later, track_c Wave 1 appears with 2 feuilles
            tc_exp = runs / "pherc0257_demo_slab_stage2_embed" / "export"
            _make_synthetic_export(tc_exp)
            tracks1 = reg.list_tracks()
            # Canonical priority puts track_c FIRST ahead of demo_v3!
            self.assertEqual([t["id"] for t in tracks1], ["track_c", "demo_v3"])
            self.assertEqual(tracks1[0]["n_feuilles"], 2)

            # Build Wave 1 overview cache
            st = reg.get("track_c")
            ov1 = st.build_overview_mesh_bin()
            _, nv1, _, nf1 = struct.unpack_from("<4sIII", ov1, 0)
            self.assertEqual(nf1, 2)

            # Now Wave 2 re-exports track_c with a 3rd feuille + Studio scores (feuille_002 > feuille_001!)
            mf_p = tc_exp / "export_manifest.json"
            mf_data = json.loads(mf_p.read_text())
            f3_rec = dict(mf_data["feuilles"][0])
            f3_rec["name"] = "feuille_003"
            f3_rec["area_mm2"] = 50.0
            f3_rec["mesh_area_mm2"] = 50.0
            f3_dir = tc_exp / "tifxyz" / "feuille_003.tifxyz"
            f3_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
                (f3_dir / fn).write_bytes((tc_exp / "tifxyz" / "feuille_001.tifxyz" / fn).read_bytes())
            f3_rec["tifxyz_dir"] = str(f3_dir)
            mf_data["feuilles"].append(f3_rec)
            mf_data["n_exported"] = 3
            mf_p.write_text(json.dumps(mf_data))
            # Bump mtime cleanly to avoid 1-second FS granularity
            now = time.time() + 5.0
            os.utime(mf_p, (now, now))

            st_dir = tc_exp / "studio"
            st_dir.mkdir(parents=True, exist_ok=True)
            (st_dir / "studio_index.json").write_text(json.dumps({
                "schema_version": 1, "model_name": "studio", "updated_utc": "2026-11-30T05:45:00Z",
                "n_scored": 2, "feuilles": {
                    "feuille_001": {"max_prob": 0.92, "p99_prob": 0.85, "ink_area_mm2_gt05": 45.0, "ink_area_mm2_gt03": 70.0},
                    "feuille_002": {"max_prob": 0.97, "p99_prob": 0.94, "ink_area_mm2_gt05": 196.4, "ink_area_mm2_gt03": 260.0},
                },
            }))

            # Hot-reload MUST pick up 3 feuilles + 2 matched Studio scores + 3-feuille overview!
            tracks2 = reg.list_tracks()
            self.assertEqual(tracks2[0]["n_feuilles"], 3)
            self.assertEqual(tracks2[0]["n_studio_scored"], 2)
            mf2 = st.get_manifest_payload()
            self.assertEqual(mf2["n_feuilles"], 3)
            self.assertEqual(mf2["n_studio_scored"], 2)
            # Sort by ink_area matches JS comparator: feuille_002 (196.4) > feuille_001 (45.0) > feuille_003 (unscored)
            sorted_ids = [
                f["id"] for f in sorted(
                    mf2["feuilles"],
                    key=lambda f: (int(f["has_studio"]), f["studio_ink_mm2"], f["studio_p99"], f["area_mm2"]),
                    reverse=True,
                )
            ]
            self.assertEqual(sorted_ids, ["feuille_002", "feuille_001", "feuille_003"])
            ov2 = st.build_overview_mesh_bin()
            _, nv2, _, nf2 = struct.unpack_from("<4sIII", ov2, 0)
            self.assertEqual(nf2, 3)
            self.assertGreater(nv2, nv1)

    def test_pherc0211_default_track_priority_and_nested_stage1_slice(self):
        """Verify PHerc0211 full-scroll takes #1 default track priority while keeping
        PHerc0257 & PHerc0800 tracks intact, and /api/slice auto-discovers nested
        `pherc0211_full/stage1.zarr` returning X-Slice-Has-CT=1 & X-Slice-Has-Band=1."""
        import zarr
        from dashboard_server import SliceService

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            # Populate existing PHerc0257 + PHerc0800 + PHerc0211 cal + PHerc0211 full!
            for rel in (
                "pherc0257_demo_slab_stage2_embed/export",
                "pherc0800_demo_stage2_v3/export",
                "pherc0211_cal_ref/export",
                "pherc0211_cal_surface_model_v32/export",
                "pherc0211_full/export",
            ):
                _make_synthetic_export(runs / rel)

            # Create local synthetic CT NPZ and nested PHerc0211 sibling stage1.zarr!
            ct_npz = runs / "pherc0211_ct.npz"
            ct_vol = np.full((32, 64, 64), 135, dtype=np.uint8)
            np.savez(ct_npz, ct=ct_vol, meta_json=json.dumps({"z0": 11520, "y0": 2000, "x0": 3000}))

            s1_zarr = runs / "pherc0211_full" / "stage1.zarr"
            g = zarr.open_group(str(s1_zarr), mode="w")
            band = np.zeros((32, 64, 64), dtype=np.uint8)
            band[:, 28:36, :] = 220
            g.create_dataset("band", data=band, chunks=(16, 32, 32))
            g.attrs["scroll"] = "PHerc0211"
            g.attrs["model_type"] = "surface_model"
            g.attrs["z0"] = 11520
            g.attrs["y0"] = 2000
            g.attrs["x0"] = 3000
            g.attrs["bbox_zyx"] = [11520, 11552, 2000, 2064, 3000, 3064]
            g.attrs["scan_url"] = str(ct_npz)

            reg = DashboardRegistry(runs_dir=runs)
            tracks = reg.list_tracks()
            tids = [t["id"] for t in tracks]
            # PHerc0211 full-scroll MUST be #1 default track; ablations & PHerc0257/0800 all intact!
            self.assertEqual(tids[0], "pherc0211_full")
            self.assertIn("pherc0211_cal_surface_model_v32", tids)
            self.assertIn("pherc0211_cal_ref", tids)
            self.assertIn("track_c", tids)
            self.assertIn("pherc0800_v3", tids)

            # Live /api/slice with NO default_pred_zarr / default_ct_url -> must auto-discover sibling stage1.zarr!
            static_dir = Path(__file__).resolve().parent / "static"
            sserv = SliceService(reg)
            srv = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(reg, static_dir, slice_service=sserv),
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                mf = json.loads(urllib.request.urlopen(f"{base}/api/track/pherc0211_full/manifest").read())
                self.assertEqual(mf["scroll"], "PHerc0211")
                with urllib.request.urlopen(
                    f"{base}/api/slice?track=pherc0211_full&x=3032&y=2032&z=11536&plane=xy&size=64"
                ) as resp:
                    self.assertEqual(resp.headers.get("X-Slice-Has-CT"), "1")
                    self.assertEqual(resp.headers.get("X-Slice-Has-Band"), "1")
                    png = resp.read()
                self.assertTrue(png.startswith(b"\x89PNG"))
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
