#!/usr/bin/env python3
"""Unit & HTTP integration tests for Fast Ink Gallery (:8911) + prebake + :8910 bidirectional links."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import dashboard_server
import fast_gallery_server
import prebake_gallery_thumbs as pbt


def _make_fake_track(export_dir: Path, n_sheets: int = 3, scroll: str = "PHerc1545") -> None:
    studio_dir = export_dir / "studio"
    studio_dir.mkdir(parents=True, exist_ok=True)
    feuilles_mf = []
    feuilles_st = {}
    for i in range(1, n_sheets + 1):
        fid = f"feuille_{i:03d}"
        h, w = 240, 360
        ct = np.full((h, w), 110, dtype=np.uint8)
        ct[::12, :] = 160
        st = np.zeros((h, w), dtype=np.uint8)
        st[80:140, 100 : 100 + i * 40] = 220
        Image.fromarray(ct, mode="L").save(studio_dir / f"{fid}_ct.png")
        Image.fromarray(st, mode="L").save(studio_dir / f"{fid}_studio.png")
        feuilles_mf.append(
            {
                "name": fid,
                "area_mm2": 500.0 * i,
                "n_cubes": 10 * i,
                "bbox_zyx": [1000 * i, 1000 * i + 640, 2000, 3000, 2000, 3000],
            }
        )
        feuilles_st[fid] = {
            "name": fid,
            "ink_area_mm2_gt05": 12.5 * i,
            "ink_area_mm2_gt03": 24.0 * i,
            "p99_prob": min(0.99, 0.55 + 0.1 * i),
            "p95_prob": 0.40,
            "max_prob": 0.96,
            "mean_prob": 0.05 * i,
            "best_sign": 1,
            "png_shape_hw": [h, w],
            "ct_png": f"{fid}_ct.png",
            "studio_png": f"{fid}_studio.png",
        }
    (export_dir / "export_manifest.json").write_text(
        json.dumps({"scroll": scroll, "voxel_um": 9.362, "feuilles": feuilles_mf}),
        encoding="utf-8",
    )
    (studio_dir / "studio_index.json").write_text(
        json.dumps({"schema_version": 1, "voxel_um": 9.362, "n_scored": n_sheets, "feuilles": feuilles_st}),
        encoding="utf-8",
    )


class TestFastGallery(unittest.TestCase):
    def test_submission_turbo_exact_parity(self):
        rng = np.random.default_rng(20261201)
        ct = rng.integers(0, 256, size=(128, 192), dtype=np.uint8)
        st = rng.integers(0, 256, size=(128, 192), dtype=np.uint8)
        # Add uncovered border region (both ct=0 and st=0)
        ct[:16, :] = 0
        st[:16, :] = 0
        ct[:, :12] = 0
        st[:, :12] = 0

        ours = pbt.compose_submission_turbo_rgb(ct, st, opacity=0.48)
        self.assertEqual(ours.shape, (128, 192, 3))
        self.assertEqual(ours.dtype, np.uint8)
        # Uncovered pixels must remain pure CT (0, 0, 0)
        self.assertTrue(np.all(ours[:16, :] == 0))
        self.assertTrue(np.all(ours[:, :12] == 0))

        # Verify byte-for-byte parity against turbo_render.py when available on host (GH200)
        tr_dir = Path("/home/ubuntu/fiber-coherence-20261119/night21/hill22/fit_v2/atlas_discovery_dashboard")
        if (tr_dir / "turbo_render.py").is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location("_ref_turbo_render", tr_dir / "turbo_render.py")
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            p = st.astype(np.float64) / 255.0
            cov = (ct > 0) | (st > 0)
            ct_rgb = np.repeat(ct[..., None], 3, axis=-1)
            ref, _win = mod.submission_composite(p, cov, ct_rgb)
            diff = np.abs(ours.astype(np.int16) - ref.astype(np.int16))
            self.assertEqual(int(diff.max()), 0, f"Max pixel diff vs turbo_render.py = {int(diff.max())}")
            self.assertTrue(np.array_equal(pbt.TURBO_LUT, mod.LUT))

    def test_prebake_and_skip_and_version_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / "pherc1545_v2" / "export"
            _make_fake_track(exp, n_sheets=3)
            # Plant legacy gallery_v1 thumbs without .thumb_version
            thumbs_dir = exp / "studio" / "thumbs"
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            for i in range(1, 4):
                for m in ("overlay", "ct", "ink"):
                    (thumbs_dir / f"feuille_{i:03d}_{m}.{pbt.THUMB_EXT}").write_bytes(b"stale_v1")

            # GalleryTrack must report 0 ready thumbs for legacy v1 files
            tr = fast_gallery_server.GalleryTrack("pherc1545_v2", "PHerc1545 v2", exp)
            self.assertEqual(tr.summary()["n_thumbs_ready"], 0)

            # Prebake must automatically invalidate and rebake all 3 even with force=False
            rep1 = pbt.prebake_export_dir(exp, workers=1, max_size=256)
            self.assertEqual(rep1["n_total"], 3)
            self.assertEqual(rep1["baked"], 3)
            self.assertEqual(rep1["skipped"], 0)
            self.assertEqual((thumbs_dir / pbt.THUMB_VERSION_FILE).read_text(encoding="utf-8").strip(), pbt.THUMB_VERSION)
            for i in range(1, 4):
                for m in ("overlay", "ct", "ink"):
                    tp = thumbs_dir / f"feuille_{i:03d}_{m}.{pbt.THUMB_EXT}"
                    self.assertTrue(tp.is_file(), f"missing {tp}")
                    self.assertGreater(tp.stat().st_size, 100)
            # GalleryTrack now reports all 3 ready!
            self.assertEqual(tr.summary()["n_thumbs_ready"], 3)

            # Second pass should skip all 3
            rep2 = pbt.prebake_export_dir(exp, workers=1, max_size=256)
            self.assertEqual(rep2["baked"], 0)
            self.assertEqual(rep2["skipped"], 3)

    def test_http_endpoints_ondemand_stars_and_live_reload(self):
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td) / "runs"
            _make_fake_track(runs / "pherc0211_v2" / "export", n_sheets=2, scroll="PHerc0211")
            stars_file = runs / "gallery_stars.json"
            srv = fast_gallery_server.create_server("127.0.0.1", 0, runs, stars_file)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. HTML root + bidirectional link to :8910
                with urllib.request.urlopen(f"{base}/") as r:
                    self.assertEqual(r.status, 200)
                    html = r.read().decode("utf-8")
                    self.assertIn("Full 3D Dashboard (:8910)", html)
                    self.assertIn(":8910/", html)

                # 2. Health & tracks (scroll + fit_ts + fit_date + thumb_version)
                health = json.loads(urllib.request.urlopen(f"{base}/api/health").read())
                self.assertTrue(health["ok"])
                self.assertEqual(health["thumb_version"], pbt.THUMB_VERSION)
                tracks_payload = json.loads(urllib.request.urlopen(f"{base}/api/tracks").read())
                self.assertEqual(tracks_payload["thumb_version"], pbt.THUMB_VERSION)
                tracks = tracks_payload["tracks"]
                self.assertEqual([tr["id"] for tr in tracks], ["pherc0211_v2"])
                self.assertEqual(tracks[0]["scroll"], "PHerc0211")
                self.assertGreater(tracks[0]["fit_ts"], 0)
                self.assertRegex(tracks[0]["fit_date"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")

                # 3. Sheets JSON
                sh_resp = json.loads(urllib.request.urlopen(f"{base}/api/track/pherc0211_v2/sheets").read())
                self.assertEqual(len(sh_resp["sheets"]), 2)
                self.assertAlmostEqual(sh_resp["sheets"][0]["ink_mm2_gt05"], 12.5)

                # 4. On-demand thumb baking + ETag 304
                with urllib.request.urlopen(f"{base}/api/track/pherc0211_v2/thumb/feuille_001/overlay") as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.headers["Content-Type"], pbt.THUMB_MIME)
                    etag = r.headers["ETag"]
                    self.assertGreater(len(r.read()), 100)
                req304 = urllib.request.Request(
                    f"{base}/api/track/pherc0211_v2/thumb/feuille_001/overlay",
                    headers={"If-None-Match": etag},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req304)
                self.assertEqual(ctx.exception.code, 304)

                # 5. Full-res endpoints
                for mode in ("ct", "studio", "ink", "overlay"):
                    with urllib.request.urlopen(f"{base}/api/track/pherc0211_v2/full/feuille_001/{mode}") as r:
                        self.assertEqual(r.status, 200)
                        self.assertEqual(r.headers["Content-Type"], "image/png")

                # 6. Star toggle + disk persistence
                post_req = urllib.request.Request(
                    f"{base}/api/stars/toggle",
                    data=json.dumps({"track": "pherc0211_v2", "feuille": "feuille_002"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                st_res = json.loads(urllib.request.urlopen(post_req).read())
                self.assertTrue(st_res["starred"])
                self.assertTrue(stars_file.is_file())
                sh_resp2 = json.loads(urllib.request.urlopen(f"{base}/api/track/pherc0211_v2/sheets").read())
                by_name = {s["name"]: s for s in sh_resp2["sheets"]}
                self.assertTrue(by_name["feuille_002"]["starred"])

                # 7. Live auto-discovery when pherc1545_v2 lands on disk!
                _make_fake_track(runs / "pherc1545_v2" / "export", n_sheets=3, scroll="PHerc1545")
                tracks2 = json.loads(urllib.request.urlopen(f"{base}/api/tracks").read())["tracks"]
                self.assertEqual(tracks2[0]["id"], "pherc1545_v2")
                self.assertEqual(tracks2[0]["n_studio_scored"], 3)

                # 8. Path traversal safety
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(f"{base}/api/track/pherc0211_v2/thumb/..%2Fetc/overlay")
                self.assertEqual(ctx2.exception.code, 404)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_8910_registration_and_bidirectional_links(self):
        # Verify pherc1545_v2 is at the very top of dashboard_server.DEFAULT_TRACK_SPECS
        self.assertEqual(dashboard_server.DEFAULT_TRACK_SPECS[0][0], "pherc1545_v2")
        self.assertEqual(dashboard_server.DEFAULT_TRACK_SPECS[0][2], "pherc1545_v2/export")
        # Verify dashboard_server TrackRegistry handles missing pherc1545_v2 gracefully
        with tempfile.TemporaryDirectory() as td:
            reg = dashboard_server.DashboardRegistry(Path(td))
            self.assertEqual(reg.list_tracks(), [])
        # Verify :8910 static/index.html has unmistakable link to :8911
        idx_html = (_THIS_DIR / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Fast Ink Gallery (:8911)", idx_html)
        self.assertIn(":8911/", idx_html)
        # Verify :8911 static/gallery.html has unmistakable link to :8910 + all 3 UX upgrades
        gal_html = (_THIS_DIR / "static" / "gallery.html").read_text(encoding="utf-8")
        self.assertIn("Full 3D Dashboard (:8910)", gal_html)
        self.assertIn(":8910/", gal_html)
        self.assertIn('id="scroll-select"', gal_html)
        self.assertIn('id="track-select"', gal_html)
        self.assertIn('id="card-size-slider"', gal_html)
        self.assertIn("Submission Turbo (48%)", gal_html)
        self.assertIn('id="lb-opacity" type="range" min="0" max="100" value="48"', gal_html)

    def test_text_clarity_default_sort_both_dashboards(self):
        # 1. Verify BOTH frontends default to Text Clarity ↓
        gal_html = (_THIS_DIR / "static" / "gallery.html").read_text(encoding="utf-8")
        self.assertIn('<option value="text_clarity" selected>Text Clarity ↓</option>', gal_html)
        self.assertIn("sort: 'text_clarity'", gal_html)

        idx_html = (_THIS_DIR / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<option value="text_clarity" selected>Text Clarity ↓</option>', idx_html)
        self.assertIn('<option value="text_clarity" selected>Sort: Text Clarity ↓</option>', idx_html)
        self.assertIn("sortBy: 'text_clarity'", idx_html)

        # 2. Verify backend APIs expose text_clarity_score + sub-metrics AND handle missing clarity cleanly
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td) / "runs"
            exp = runs / "pherc9999_v2" / "export"
            _make_fake_track(exp, n_sheets=3, scroll="PHerc9999")
            st_p = exp / "studio" / "studio_index.json"
            sidx = json.loads(st_p.read_text(encoding="utf-8"))
            # Give feuille_001 highest clarity (82.4), feuille_003 mid (41.0), leave feuille_002 legacy/unscored
            sidx["feuilles"]["feuille_001"].update(
                {
                    "text_clarity_score": 82.4,
                    "stroke_crispness": 0.88,
                    "valley_dryness": 0.91,
                    "letter_cc_score": 0.77,
                    "row_regularity": 0.65,
                    "edge_contrast": 0.81,
                    "text_clarity_version": "v1",
                }
            )
            sidx["feuilles"]["feuille_003"].update(
                {
                    "text_clarity_score": 41.0,
                    "stroke_crispness": 0.50,
                    "valley_dryness": 0.60,
                    "letter_cc_score": 0.42,
                    "text_clarity_version": "v1",
                }
            )
            st_p.write_text(json.dumps(sidx), encoding="utf-8")

            # :8911 GalleryTrack check
            tr8911 = fast_gallery_server.GalleryTrack("pherc9999_v2", "PHerc9999 v2", exp)
            summ = tr8911.summary()
            self.assertEqual(summ["n_clarity_scored"], 2)
            self.assertAlmostEqual(summ["top_text_clarity"], 82.4)
            by_name = {s["name"]: s for s in tr8911.get_sheets()}
            self.assertTrue(by_name["feuille_001"]["has_text_clarity"])
            self.assertAlmostEqual(by_name["feuille_001"]["text_clarity_score"], 82.4)
            self.assertAlmostEqual(by_name["feuille_001"]["stroke_crispness"], 0.88)
            self.assertAlmostEqual(by_name["feuille_001"]["valley_dryness"], 0.91)
            self.assertAlmostEqual(by_name["feuille_001"]["letter_cc_score"], 0.77)
            self.assertFalse(by_name["feuille_002"]["has_text_clarity"])
            self.assertIsNone(by_name["feuille_002"]["text_clarity_score"])

            # :8910 TrackState check
            tr8910 = dashboard_server.TrackState("pherc9999_v2", "PHerc9999 v2", exp)
            mf = tr8910.get_manifest_payload()
            self.assertEqual(mf["scorecard"]["n_clarity_scored"], 2)
            m_by_id = {f["id"]: f for f in mf["feuilles"]}
            self.assertTrue(m_by_id["feuille_001"]["has_text_clarity"])
            self.assertAlmostEqual(m_by_id["feuille_001"]["text_clarity_score"], 82.4)
            self.assertAlmostEqual(m_by_id["feuille_001"]["valley_dryness"], 0.91)
            self.assertFalse(m_by_id["feuille_002"]["has_text_clarity"])
            self.assertIsNone(m_by_id["feuille_002"]["text_clarity_score"])

            ab = tr8910.get_ablation_summary()
            # Top ink sheet in ablation summary should now rank feuille_001 first by text_clarity_score!
            self.assertEqual(ab["top10_ink_sheets"][0]["id"], "feuille_001")
            self.assertAlmostEqual(ab["top10_ink_sheets"][0]["text_clarity_score"], 82.4)


if __name__ == "__main__":
    unittest.main()
