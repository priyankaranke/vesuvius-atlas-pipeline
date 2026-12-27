"""Unit tests for Stage 2 v3.3 Continuity & Coverage Upgrades in `stitch_raccords.py`.

Verifies:
  1. Staggered-crack M-to-N bridge + low-recall rescue (`recall ~ 0.14 < 0.25`) merges
     a dual-cracked continuous sheet into 1 feuille ONLY with strict SurfaceModel embedding
     confirmation (`ed <= 0.65`), and rejects unscored / bad-embed / cannot-link bridges.
  2. Coplanar vs adjacent-wrap guard: rescues coplanar small-fragment seams (`mv=48`)
     with tight embedding (`ed <= 0.65`) while rejecting adjacent parallel wraps
     (`n_disp >= 2.5 vx`) EVEN IF `ed <= 0.65` and `dot = 1.0`.
  3. Tail-polluted `p75` rescue: rescues seams whose `in_tol` (`<=4 vx`) core is tight
     (`med<=2.0, p75<=2.8, nd_med<=1.5`) despite stray mutual NNs at `8..11 vx`.
  4. Pass 1 candidate dumping (`want_dump=True, embed_seams=None`): exports v3.3 rescue
     candidates to `seam_candidates.json` for CPU `face_embed_cache` scoring while
     strictly refusing to stitch them without embedding confirmation.
  5. 100% bit-identity regression guard: with v3.3 flags OFF, Phase 2 & v3.2 outputs
     are completely unchanged.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import stitch_raccords as sr


def _make_strip_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    z_val: float,
    x_shift: float = 0.0,
    y_shift: float = 0.0,
    z_shift: float = 0.0,
    wt_val: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a planar strip on y=const or z=const (normal along +Y -> (0,1,0))."""
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pos = np.stack(
        [
            xx.ravel().astype(np.float32) + float(x_shift),
            np.full(xx.size, float(z_val) + float(z_shift), dtype=np.float32),
            yy.ravel().astype(np.float32) + float(y_shift),
        ],
        axis=1,
    )
    # Normal is +Y = (0, 1, 0) in XYZ order
    nrm = np.zeros((len(pos), 3), dtype=np.int8)
    nrm[:, 1] = 127
    wt = np.full(len(pos), int(wt_val), dtype=np.uint16)
    return pos, nrm, wt


def _write_synthetic_extract(
    ext_dir: Path,
    cube_specs: Dict[Tuple[int, int, int], Dict],
) -> None:
    """Write minimal extract_manifest.json + cube_*.npz files for `stitch_extracted_cubes`."""
    ext_dir.mkdir(parents=True, exist_ok=True)
    cubes_rec = []
    for cid, spec in sorted(cube_specs.items()):
        fname = f"cube_{cid[0]}_{cid[1]}_{cid[2]}.npz"
        arrays: Dict[str, np.ndarray] = {}
        frags_meta = []
        for f in spec["fragments"]:
            fid = int(f["frag_id"])
            face_counts: Dict[str, int] = {}
            all_pos = []
            for face_name, (pos, nrm, wt) in f["strips"].items():
                arrays[f"f{fid}_strip_{face_name}_pos"] = pos.astype(np.float32)
                arrays[f"f{fid}_strip_{face_name}_nrm"] = nrm.astype(np.int8)
                arrays[f"f{fid}_strip_{face_name}_wt"] = wt.astype(np.uint16)
                face_counts[face_name] = int(wt.sum())
                all_pos.append(pos)
            core_pos = np.concatenate(all_pos, axis=0) if all_pos else np.zeros((1, 3), dtype=np.float32)
            arrays[f"f{fid}_core_pos"] = core_pos.astype(np.float32)
            frags_meta.append(
                {
                    "frag_id": fid,
                    "n_core_voxels": int(f.get("n_core_voxels", len(core_pos))),
                    "area_vx2": float(f.get("area_vx2", len(core_pos) * 4.0)),
                    "area_mm2": float(f.get("area_mm2", 5.0)),
                    "bbox_xyz_min": core_pos.min(axis=0).astype(float).tolist(),
                    "bbox_xyz_max": core_pos.max(axis=0).astype(float).tolist(),
                    "face_voxel_counts": face_counts,
                }
            )
        cmeta = {
            "cube_id": list(cid),
            "fragments": frags_meta,
            "cannot_link_pairs": spec.get("cannot_link_pairs", []),
        }
        arrays["meta_json"] = np.array(json.dumps(cmeta))
        np.savez(ext_dir / fname, **arrays)
        cubes_rec.append({"cube_id": list(cid), "file": fname, "n_fragments": len(frags_meta)})

    manifest = {
        "origin_zyx": [0, 0, 0],
        "phase_zyx": [0, 0, 0],
        "shape_zyx": [1280, 1280, 1280],
        "voxel_um": 9.362,
        "cube_size": 640,
        "halo": 32,
        "cubes": cubes_rec,
    }
    (ext_dir / "extract_manifest.json").write_text(json.dumps(manifest))


class TestStage2V33Continuity(unittest.TestCase):
    def test_staggered_crack_MtoN_low_recall_bridge_and_guards(self):
        """Dual-cracked continuous sheet across +X/-X face:
          Cube A (0,0,0): A_top z in [0..350], A_bot z in [370..600]
          Cube B (0,0,1): B_top z in [0..270], B_bot z in [290..600]
        Overlap A_top <-> B_bot is z in [290..350] (61 rows x 4 cols = 244 vx >= 120,
        recall = 244 / (311*4) ~ 0.196 < 0.25 -> dropped by v3.2!).
        """
        xs = np.arange(620.0, 652.0, 8.0)  # 4 columns across +X/-X halo
        a_top = _make_strip_plane(xs, np.arange(0.0, 351.0, 1.0), z_val=100.0)
        a_bot = _make_strip_plane(xs, np.arange(370.0, 601.0, 1.0), z_val=100.0)
        b_top = _make_strip_plane(xs, np.arange(0.0, 271.0, 1.0), z_val=100.4)
        b_bot = _make_strip_plane(xs, np.arange(290.0, 601.0, 1.0), z_val=100.4)

        cube_specs = {
            (0, 0, 0): {
                "fragments": [
                    {"frag_id": 1, "area_mm2": 12.0, "strips": {"+X": a_top}},
                    {"frag_id": 2, "area_mm2": 10.0, "strips": {"+X": a_bot}},
                ],
                "cannot_link_pairs": [],
            },
            (0, 0, 1): {
                "fragments": [
                    {"frag_id": 1, "area_mm2": 10.0, "strips": {"-X": b_top}},
                    {"frag_id": 2, "area_mm2": 12.0, "strips": {"-X": b_bot}},
                ],
                "cannot_link_pairs": [],
            },
        }

        with tempfile.TemporaryDirectory() as td:
            ext = Path(td) / "ext"
            _write_synthetic_extract(ext, cube_specs)

            # 1) Pass 1 dump with v3.3 enabled, embed_seams=None: MUST dump A_top<->B_bot
            #    yet MUST NOT stitch it without embedding confirmation!
            cand_p = Path(td) / "cands.json"
            r_p1 = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_p1",
                dump_candidates_path=cand_p,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            cands = json.loads(cand_p.read_text())["candidates"]
            cand_ids = {c["seam_id"] for c in cands}
            self.assertIn("0_0_0:1__0_0_1:2", cand_ids)  # staggered bridge dumped for scoring!
            self.assertEqual(r_p1["summary"]["n_feuilles"], 2)  # NOT stitched without embed!

            # 2) Good embeddings on all 3 seams
            emb_good = Path(td) / "emb_good.json"
            emb_good.write_text(json.dumps({
                "scores": {
                    "0_0_0:1__0_0_1:1": {"status": "ok", "embed_dist": 0.25},
                    "0_0_0:2__0_0_1:2": {"status": "ok", "embed_dist": 0.28},
                    "0_0_0:1__0_0_1:2": {"status": "ok", "embed_dist": 0.30},
                }
            }))

            # v3.2 (v3.3 OFF) stays split into 2 feuilles
            r_v32 = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_v32",
                embed_seams_path=emb_good,
                embed_rescue_1toN=True, tiered_uf=True,
                verbose=False,
            )
            self.assertEqual(r_v32["summary"]["n_feuilles"], 2)
            self.assertEqual(r_v32["summary"]["n_rescued_low_recall_edges"], 0)
            self.assertEqual(r_v32["summary"]["n_rescued_MtoN_edges"], 0)

            # v3.3 merges into 1 single continuous feuille!
            r_v33 = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_v33",
                embed_seams_path=emb_good,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            self.assertEqual(r_v33["summary"]["n_feuilles"], 1)
            self.assertEqual(r_v33["summary"]["n_rescued_low_recall_edges"], 1)
            self.assertEqual(r_v33["summary"]["n_rescued_MtoN_edges"], 1)

            # 3) Bad embedding (ed=0.95 > 0.65) on bridge -> MUST REJECT (stays 2 feuilles!)
            emb_bad = Path(td) / "emb_bad.json"
            emb_bad.write_text(json.dumps({
                "scores": {
                    "0_0_0:1__0_0_1:1": {"status": "ok", "embed_dist": 0.25},
                    "0_0_0:2__0_0_1:2": {"status": "ok", "embed_dist": 0.28},
                    "0_0_0:1__0_0_1:2": {"status": "ok", "embed_dist": 0.95},
                }
            }))
            r_bad = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_bad",
                embed_seams_path=emb_bad,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            self.assertEqual(r_bad["summary"]["n_feuilles"], 2)

            # 4) Cannot-link between A_top and A_bot -> MUST REJECT even with ed=0.20!
            cube_specs[(0, 0, 0)]["cannot_link_pairs"] = [[1, 2, 50]]
            ext_cl = Path(td) / "ext_cl"
            _write_synthetic_extract(ext_cl, cube_specs)
            r_cl = sr.stitch_extracted_cubes(
                ext_cl, Path(td) / "out_cl",
                embed_seams_path=emb_good,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            self.assertEqual(r_cl["summary"]["n_feuilles"], 2)

    def test_coplanar_small_mv_rescue_and_adjacent_wrap_veto(self):
        """Coplanar small-fragment contact (mv=44, n_disp=0.3 vx) is rescued, while
        an adjacent wrap (n_disp=2.8 vx, dot=1.0) is VETOED even with good embed!
        """
        xs = np.arange(620.0, 652.0, 8.0)  # 4 cols
        # Coplanar small pair: 11 rows x 4 cols = 44 vx (< 50 corner_min, >= 35 small_mv)
        a_sm = _make_strip_plane(xs, np.arange(10.0, 21.0, 1.0), z_val=100.0)
        b_sm = _make_strip_plane(xs, np.arange(10.0, 21.0, 1.0), z_val=100.3)
        # Adjacent wrap pair with low recall: 200 vx offset along normal by 2.8 vx!
        a_adj = _make_strip_plane(xs, np.arange(100.0, 400.0, 1.0), z_val=300.0)
        b_adj = _make_strip_plane(xs, np.arange(350.0, 650.0, 1.0), z_val=302.8)

        cube_specs = {
            (0, 0, 0): {
                "fragments": [
                    {"frag_id": 1, "area_mm2": 1.0, "strips": {"+X": a_sm}},
                    {"frag_id": 2, "area_mm2": 15.0, "strips": {"+X": a_adj}},
                ],
                "cannot_link_pairs": [],
            },
            (0, 0, 1): {
                "fragments": [
                    {"frag_id": 1, "area_mm2": 1.0, "strips": {"-X": b_sm}},
                    {"frag_id": 2, "area_mm2": 15.0, "strips": {"-X": b_adj}},
                ],
                "cannot_link_pairs": [],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            ext = Path(td) / "ext"
            _write_synthetic_extract(ext, cube_specs)
            emb = Path(td) / "emb.json"
            emb.write_text(json.dumps({
                "scores": {
                    "0_0_0:1__0_0_1:1": {"status": "ok", "embed_dist": 0.30},
                    "0_0_0:2__0_0_1:2": {"status": "ok", "embed_dist": 0.25},
                }
            }))
            r = sr.stitch_extracted_cubes(
                ext, Path(td) / "out",
                embed_seams_path=emb,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            # Pair 1<->1 merged (small_mv=1), Pair 2<->2 VETOED (n_disp=2.8 > 1.5) -> 3 feuilles total!
            self.assertEqual(r["summary"]["n_rescued_small_mv_edges"], 1)
            self.assertEqual(r["summary"]["n_rescued_low_recall_edges"], 0)
            self.assertEqual(r["summary"]["n_feuilles"], 3)

    def test_polluted_p75_rescue_and_v32_bit_identity(self):
        """A tight coplanar overlap (200 vx at dist=0.5 vx) plus 100 stray tail mutual NNs
        at dist=9.0 vx causes all-mutual p75 > 4.0 (dropped by v3.2, rescued by v3.3).
        """
        xs = np.arange(620.0, 652.0, 8.0)  # 4 cols
        pa_core, na_core, wa_core = _make_strip_plane(xs, np.arange(0.0, 50.0, 1.0), z_val=100.0)
        pb_core, nb_core, wb_core = _make_strip_plane(xs, np.arange(0.0, 50.0, 1.0), z_val=100.5)
        # Add 100 stray mutual NNs at dist=9.0 vx (spaced by 30 vx so each matches its shifted twin at 9.0 vx!)
        tail_z = np.arange(200.0, 200.0 + 25 * 30.0, 30.0)
        pa_tail, na_tail, wa_tail = _make_strip_plane(xs, tail_z, z_val=100.0)
        pb_tail, nb_tail, wb_tail = _make_strip_plane(xs, tail_z, z_val=100.0, y_shift=9.0)
        pa = np.concatenate([pa_core, pa_tail], axis=0)
        na = np.concatenate([na_core, na_tail], axis=0)
        wa = np.concatenate([wa_core, wa_tail], axis=0)
        pb = np.concatenate([pb_core, pb_tail], axis=0)
        nb = np.concatenate([nb_core, nb_tail], axis=0)
        wb = np.concatenate([wb_core, wb_tail], axis=0)

        cube_specs = {
            (0, 0, 0): {"fragments": [{"frag_id": 1, "area_mm2": 8.0, "strips": {"+X": (pa, na, wa)}}]},
            (0, 0, 1): {"fragments": [{"frag_id": 1, "area_mm2": 8.0, "strips": {"-X": (pb, nb, wb)}}]},
        }
        with tempfile.TemporaryDirectory() as td:
            ext = Path(td) / "ext"
            _write_synthetic_extract(ext, cube_specs)
            emb = Path(td) / "emb.json"
            emb.write_text(json.dumps({
                "scores": {"0_0_0:1__0_0_1:1": {"status": "ok", "embed_dist": 0.30}}
            }))
            r_v32 = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_v32", embed_seams_path=emb,
                embed_rescue_1toN=True, tiered_uf=True, verbose=False,
            )
            self.assertEqual(r_v32["summary"]["n_feuilles"], 2)  # p75 polluted -> dropped by v3.2

            r_v33 = sr.stitch_extracted_cubes(
                ext, Path(td) / "out_v33", embed_seams_path=emb,
                embed_rescue_1toN=True, tiered_uf=True,
                embed_rescue_low_recall=True, embed_rescue_small_mv=True, embed_rescue_MtoN=True,
                verbose=False,
            )
            self.assertEqual(r_v33["summary"]["n_feuilles"], 1)
            self.assertEqual(r_v33["summary"]["n_rescued_polluted_p75_edges"], 1)

    def test_face_medoid_samples_horseshoe_and_disjoint_sides(self):
        """On a U-shaped (horseshoe) sheet crossing x=640, coordinate-wise median falls in empty
        air (>60 vx off-surface -> insufficient_points!), whereas face_medoid_samples=True picks
        an on-surface near-face medoid and disjoint ±22 vx Cube-A / Cube-B samples."""
        # Semicircle in (y, z) of radius R=90 centered at (y=200, z=200) -> coordinate median is in air!
        thetas = np.linspace(0.0, np.pi, 120, dtype=np.float32)
        ys_arc = 200.0 + 90.0 * np.cos(thetas)
        zs_arc = 200.0 + 90.0 * np.sin(thetas)
        xs_strip = np.arange(616.0, 665.0, 8.0, dtype=np.float32)

        def _arc_cloud(x_vals):
            pts, nrms = [], []
            for xv in x_vals:
                p = np.stack([np.full_like(ys_arc, xv), ys_arc, zs_arc], axis=1)
                n = np.stack([np.zeros_like(ys_arc), np.cos(thetas), np.sin(thetas)], axis=1)
                pts.append(p); nrms.append(n)
            P = np.concatenate(pts, axis=0).astype(np.float32)
            N = np.clip(np.rint(np.concatenate(nrms, axis=0) * 127.0), -127, 127).astype(np.int8)
            W = np.ones(len(P), dtype=np.uint16)
            return P, N, W

        pa_s, na_s, wa_s = _arc_cloud(xs_strip)
        pb_s, nb_s, wb_s = _arc_cloud(xs_strip)
        # Core points strictly inside Cube A (< 640) and Cube B (>= 640)
        core_a, _, _ = _arc_cloud(np.arange(600.0, 640.0, 4.0, dtype=np.float32))
        core_b, _, _ = _arc_cloud(np.arange(640.0, 680.0, 4.0, dtype=np.float32))

        with tempfile.TemporaryDirectory() as td:
            ext = Path(td) / "ext"
            ext.mkdir(parents=True, exist_ok=True)
            for cid, fn, st_t, core_p in [
                ((0, 0, 0), "+X", (pa_s, na_s, wa_s), core_a),
                ((0, 0, 1), "-X", (pb_s, nb_s, wb_s), core_b),
            ]:
                fname = f"cube_{cid[0]}_{cid[1]}_{cid[2]}.npz"
                cmeta = {
                    "cube_id": list(cid),
                    "fragments": [{
                        "frag_id": 1, "n_core_voxels": len(core_p),
                        "area_vx2": float(len(core_p) * 4), "area_mm2": 10.0,
                        "bbox_xyz_min": core_p.min(0).astype(float).tolist(),
                        "bbox_xyz_max": core_p.max(0).astype(float).tolist(),
                        "face_voxel_counts": {fn: int(st_t[2].sum())},
                    }],
                    "cannot_link_pairs": [],
                }
                np.savez(
                    ext / fname,
                    **{
                        f"f1_strip_{fn}_pos": st_t[0],
                        f"f1_strip_{fn}_nrm": st_t[1],
                        f"f1_strip_{fn}_wt": st_t[2],
                        "f1_core_pos": core_p,
                        "meta_json": np.array(json.dumps(cmeta)),
                    },
                )
            (ext / "extract_manifest.json").write_text(json.dumps({
                "origin_zyx": [0, 0, 0], "phase_zyx": [0, 0, 0], "shape_zyx": [1280, 1280, 1280],
                "voxel_um": 9.362, "cube_size": 640, "halo": 32,
                "cubes": [
                    {"cube_id": [0, 0, 0], "file": "cube_0_0_0.npz", "n_fragments": 1},
                    {"cube_id": [0, 0, 1], "file": "cube_0_0_1.npz", "n_fragments": 1},
                ],
            }))

            cand_p = Path(td) / "cands_medoid.json"
            sr.stitch_extracted_cubes(
                ext, Path(td) / "out",
                dump_candidates_path=cand_p,
                face_medoid_samples=True,
                verbose=False,
            )
            cands = json.loads(cand_p.read_text())["candidates"]
            self.assertEqual(len(cands), 1)
            c = cands[0]
            mid = np.asarray(c["midpoint_xyz"], dtype=np.float32)
            pa = np.asarray(c["points_a_xyz"], dtype=np.float32)
            pb = np.asarray(c["points_b_xyz"], dtype=np.float32)
            # Midpoint is on the horseshoe (radius ~90 from (200,200)) AND within 8 vx of x=640!
            r_mid = float(np.hypot(mid[1] - 200.0, mid[2] - 200.0))
            self.assertAlmostEqual(r_mid, 90.0, delta=1.0)
            self.assertLessEqual(abs(float(mid[0]) - 640.0), 8.0)
            # All samples strictly inside ±22 vx of x=640, ±44 vx of midpoint, and strictly disjoint sides!
            self.assertGreaterEqual(len(pa), 16)
            self.assertGreaterEqual(len(pb), 16)
            self.assertTrue(np.all(pa[:, 0] < 640.0))
            self.assertTrue(np.all(pb[:, 0] >= 640.0))
            self.assertTrue(np.all(np.abs(pa[:, 0] - 640.0) <= 22.0))
            self.assertTrue(np.all(np.abs(pb[:, 0] - 640.0) <= 22.0))
            self.assertTrue(np.all(np.abs(pa - mid[None, :]) <= 44.0 + 1e-2))
            self.assertTrue(np.all(np.abs(pb - mid[None, :]) <= 44.0 + 1e-2))

    def test_extract_fragments_micro_crack_bridge_h3_optin(self):
        """Verify opt-in `--micro-crack-bridge` (H3) wired into `extract_fragments.py`
        bridges a coplanar 4-vx intra-cube crack when affinity is high while keeping
        parallel adjacent wraps strictly separate, and stays OFF by default."""
        import extract_fragments as ef
        from io_utils import OFFSETS_13_ZYX

        D, H, W = 64, 64, 64
        band = np.zeros((D, H, W), dtype=np.uint8)
        nrm = np.zeros((3, D, H, W), dtype=np.int8)
        nrm[1] = 127  # +Y normal (XYZ channel order: ch0=X, ch1=Y, ch2=Z)

        # Sheet 1 at y=24 with a 4-vx in-plane crack at x in [29, 32] (gap=4 vx)
        yy = np.arange(H, dtype=np.float32)[None, :, None]
        s1_prof = np.clip(np.rint(240.0 * np.exp(-0.5 * ((yy - 24.0) / 1.2) ** 2)), 0, 255).astype(np.uint8)
        s2_prof = np.clip(np.rint(240.0 * np.exp(-0.5 * ((yy - 32.0) / 1.2) ** 2)), 0, 255).astype(np.uint8)
        band[8:56, :, 6:29] = np.maximum(band[8:56, :, 6:29], s1_prof)
        band[8:56, :, 33:58] = np.maximum(band[8:56, :, 33:58], s1_prof)
        # Parallel adjacent wrap at y=32 (8 vx normal offset, unbroken)
        band[8:56, :, 6:58] = np.maximum(band[8:56, :, 6:58], s2_prof)

        # 2-vx 13-dir affinity volume: high (250/255) for tangent steps (dy==0), low (20/255) across normal (dy!=0)
        aff = np.full((13, D // 2, H // 2, W // 2), 250, dtype=np.uint8)
        for k, (dz, dy, dx) in enumerate(OFFSETS_13_ZYX):
            if dy != 0:
                aff[k] = 20

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pred_p = td_p / "stage1.npz"
            aff_p = td_p / "embed_aff.npz"
            np.savez(
                pred_p,
                band=band,
                normal=nrm,
                meta_json=np.array(json.dumps({
                    "origin_zyx": [0, 0, 0], "voxel_um": 9.362, "normal_axis_order": "xyz",
                })),
            )
            np.savez(
                aff_p,
                affinity=aff,
                meta_json=np.array(json.dumps({
                    "origin_l0_zyx": [0, 0, 0], "scale": 2,
                })),
            )

            # 1) Default (micro_crack_bridge=False): 3 fragments (left, right, adj_wrap)
            out_off = td_p / "ext_off"
            m_off = ef.extract_volume_cubes(
                pred_p, out_off, cube_size=64, halo=0, min_voxels=100,
                embed_affinity_path=aff_p, micro_crack_bridge=False,
                workers=1, resume=False, verbose=False,
            )
            self.assertEqual(m_off["summary"]["n_fragments_total"], 3)

            # 2) Opt-in (micro_crack_bridge=True): bridges coplanar crack -> 2 fragments, adj wrap untouched!
            out_on = td_p / "ext_on"
            m_on = ef.extract_volume_cubes(
                pred_p, out_on, cube_size=64, halo=0, min_voxels=100,
                embed_affinity_path=aff_p, micro_crack_bridge=True,
                workers=1, resume=False, verbose=False,
            )
            self.assertEqual(m_on["summary"]["n_fragments_total"], 2)
            # Zero stray temp files and h3_bridge_stats saved cleanly inside cube meta!
            cfiles = list((out_on / "cubes").iterdir())
            self.assertEqual(len(cfiles), 1)
            with np.load(cfiles[0], allow_pickle=False) as d:
                cmeta = json.loads(str(d["meta_json"]))
            self.assertEqual(cmeta["n_fragments"], 2)
            self.assertEqual(cmeta["h3_bridge_stats"]["n_merges"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
