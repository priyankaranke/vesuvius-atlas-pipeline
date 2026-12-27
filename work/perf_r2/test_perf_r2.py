#!/usr/bin/env python3
"""Standalone CPU-Only Unit & Parity Test Suite for Round-2 Turbo (`work/perf_r2/`).

Zero GH200 GPU usage, zero external network calls, zero edits outside `/tmp` tempdirs.
Tests all 4 Round-2 performance modules:
  1. `face_embed_cache.py`          (O(16) rotation+shift invariance, fp16/int8 parity, fallback)
  2. `slab_streamer.py`             (halo-safe dependency DAG, progressive waves, resume, PHerc0211 overlap sim)
  3. `run_roi_iter.py`              (pin/bbox lattice snapping, ETA model, halo-safe incremental cube patching)
  4. `hopper_surface_model_analysis.py` (FLOP/VRAM analysis + real PyTorch `channels_last_3d` decoder parity)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from face_embed_cache import (
    FaceEmbedCacheReader,
    FaceEmbedCacheWriter,
    canonical_face_origin,
    find_straddled_faces_for_tile,
    score_seams_from_face_cache,
)
from hopper_surface_model_analysis import (
    analyze_surface_model_architecture,
    run_gpu_benchmark,
)
from run_roi_iter import (
    bbox_from_pin_xyz,
    build_roi_pipeline_commands,
    estimate_roi_runtime_sec,
    load_pin_xyz_from_json,
    patch_roi_into_full_run,
    snap_roi_to_lattice,
)
from slab_streamer import (
    SlabExtractStreamer,
    build_cube_dependency_graph,
    macro_tile_key,
    simulate_wave_overlap,
)


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.standard_normal((dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


def test_face_embed_cache_rotation_invariance_and_parity() -> dict:
    """Verify 100% O(16) rotation + shift invariance across the full 3-cycle of 640-faces."""
    rng = np.random.default_rng(2026)

    # Check the 3-cycle lattice property: gcd(640, 96) = 32 -> >=32 vx margin on BOTH sides
    for fc in (640, 1280, 1920, 2560, 3200, 3840):
        t0 = canonical_face_origin(fc, stride=96, tile_size=128)
        margin_left = fc - t0
        margin_right = (t0 + 128) - fc
        assert margin_left >= 32 and margin_right >= 32, f"Bad margins at fc={fc}: {margin_left}/{margin_right}"

    # Two distinct sheets in true canonical 16-D space:
    #   sheet 0 (y in [592, 624)): mu = [0, 0, ...]
    #   sheet 1 (y in [640, 672)): mu = [2.5, 0, ...] (true L2 dist = 2.500)
    dim = 16
    mu_sheet0 = np.zeros(dim, dtype=np.float32)
    mu_sheet1 = np.zeros(dim, dtype=np.float32)
    mu_sheet1[0] = 2.5

    results = {}
    for mode_name, quant_int8 in (("fp16", False), ("int8", True)):
        with tempfile.TemporaryDirectory(prefix=f"femb_{mode_name}_") as tmp:
            cache_dir = Path(tmp) / "face_cache"
            writer = FaceEmbedCacheWriter(
                cache_dir,
                bbox_origin_zyx=(0, 0, 0),
                cube_size=640,
                stride=96,
                half_width_l0=24,
                band_thr=0.25,
                quantize_int8=quant_int8,
                embed_dim=dim,
            )

            # Write canonical tiles straddling z=640 (t=576), z=1280 (t=1248), z=1920 (t=1824)
            # Each tile gets its OWN independent random orthogonal rotation Q_T and shift c_T!
            faces = (640, 1280, 1920)
            for fc in faces:
                tz = canonical_face_origin(fc)
                ty = canonical_face_origin(620)  # 576, covers [576, 704)
                tx = canonical_face_origin(620)  # 576
                hits = find_straddled_faces_for_tile(tz, ty, tx)
                assert any(ax == 0 and f == fc for ax, f, _, _ in hits), f"Expected face hit at z={fc}"

                Q = _random_orthogonal(dim, rng)
                c = rng.uniform(-3.0, 3.0, size=(dim,)).astype(np.float32)

                # Build synthetic 64^3 2-vx embedding & band volumes for tile (tz, ty, tx)
                emb = np.zeros((dim, 64, 64, 64), dtype=np.float32)
                band_max = np.zeros((64, 64, 64), dtype=np.float32)

                # Sheet 0 region: local y2 in [8, 24) -> global y in [592, 624)
                e0 = (Q @ mu_sheet0 + c)[:, None, None, None]
                emb[:, :, 8:24, 16:48] = e0
                band_max[:, 8:24, 16:48] = 0.90

                # Sheet 1 region: local y2 in [32, 48) -> global y in [640, 672)
                e1 = (Q @ mu_sheet1 + c)[:, None, None, None]
                emb[:, :, 32:48, 16:48] = e1
                band_max[:, 32:48, 16:48] = 0.90

                band_l0 = np.repeat(np.repeat(np.repeat(band_max, 2, axis=0), 2, axis=1), 2, axis=2)
                captured = writer.maybe_capture_tile(
                    tz, ty, tx,
                    band_prob=torch.from_numpy(band_l0),
                    emb_2vx=torch.from_numpy(emb),
                )
                assert captured >= 1, f"Expected >=1 captured face slab for {(tz, ty, tx)}"

            wstats = writer.flush()
            assert wstats["n_tiles_saved"] >= 3

            # Build candidate seams across z=640, 1280, 1920:
            # - same-sheet (sheet0 <-> sheet0, true dist = 0.0)
            # - cross-sheet (sheet0 <-> sheet1, true dist = 2.5)
            # - fallback seam (outside cached tile at x=4000)
            candidates = []
            for idx, fc in enumerate(faces):
                cz_a = fc // 640 - 1
                cz_b = fc // 640
                # Same-sheet seam (pts in [fc-16, fc-2] and [fc+2, fc+16], y in [600, 616], x in [620, 650])
                pts_a_same = [[632.0, 608.0, float(fc - dz)] for dz in range(4, 20, 2)]
                pts_b_same = [[632.0, 608.0, float(fc + dz)] for dz in range(4, 20, 2)]
                candidates.append(
                    {
                        "seam_id": f"same_{fc}",
                        "cube_a": [cz_a, 0, 0],
                        "cube_b": [cz_b, 0, 0],
                        "midpoint_xyz": [632.0, 608.0, float(fc)],
                        "samples_a_xyz": pts_a_same,
                        "samples_b_xyz": pts_b_same,
                    }
                )
                # Cross-sheet seam (side A on sheet 0 y=608, side B on sheet 1 y=656)
                pts_b_cross = [[632.0, 656.0, float(fc + dz)] for dz in range(4, 20, 2)]
                candidates.append(
                    {
                        "seam_id": f"cross_{fc}",
                        "cube_a": [cz_a, 0, 0],
                        "cube_b": [cz_b, 0, 0],
                        "midpoint_xyz": [632.0, 632.0, float(fc)],
                        "samples_a_xyz": pts_a_same,
                        "samples_b_xyz": pts_b_cross,
                    }
                )

            # Uncovered fallback seam
            candidates.append(
                {
                    "seam_id": "fallback_far",
                    "cube_a": [0, 0, 0],
                    "cube_b": [1, 0, 0],
                    "midpoint_xyz": [4000.0, 4000.0, 640.0],
                    "samples_a_xyz": [[4000.0, 4000.0, 632.0]] * 8,
                    "samples_b_xyz": [[4000.0, 4000.0, 648.0]] * 8,
                }
            )

            scores, fallback, rstats = score_seams_from_face_cache(candidates, cache_dir, min_valid_pts=4)
            assert len(scores) == 6, f"Expected 6 cached hits, got {len(scores)}"
            assert len(fallback) == 1 and fallback[0]["seam_id"] == "fallback_far"

            tol_same = 0.005 if not quant_int8 else 0.03
            tol_cross = 0.005 if not quant_int8 else 0.05
            max_err = 0.0
            for fc in faces:
                d_same = scores[f"same_{fc}"]["embed_dist"]
                d_cross = scores[f"cross_{fc}"]["embed_dist"]
                assert d_same <= tol_same, f"{mode_name} same_{fc} dist={d_same} > {tol_same}"
                assert abs(d_cross - 2.5) <= tol_cross, f"{mode_name} cross_{fc} dist={d_cross} vs 2.5"
                max_err = max(max_err, d_same, abs(d_cross - 2.5))

            results[mode_name] = {
                "max_dist_err": round(max_err, 5),
                "hits": len(scores),
                "fallback": len(fallback),
                "disk_bytes": wstats["total_bytes"],
            }
    return results


def test_slab_streamer_dependency_dag_and_wave_overlap() -> dict:
    """Verify zero premature cube reads, dual-Zarr synchronization, resume, and PHerc0211 wave sim."""
    vol_bbox = (0, 2560, 0, 2560, 0, 2560)  # 2x2x2 = 8 macro-tiles (1280^3), 4x4x4 = 64 cubes (640^3)
    macro_tiles, specs, grid = build_cube_dependency_graph(vol_bbox, slab_z=1280, block_yx=1280, cube_size=640, halo=32)
    assert len(macro_tiles) == 8
    assert grid == (4, 4, 4) and len(specs) == 64

    # Cube (0,0,0): core [0,640)^3, read [0,672)^3 -> strictly inside macro-tile (0,1280,0,1280,0,1280) (1 dep!)
    c000 = next(s for s in specs if s.cube_id == (0, 0, 0))
    assert len(c000.required_macro_keys) == 1
    # Cube (1,1,1): core [640,1280)^3, read [608,1312)^3 -> crosses Z=1280, Y=1280, X=1280 -> needs ALL 8 macro-tiles!
    c111 = next(s for s in specs if s.cube_id == (1, 1, 1))
    assert len(c111.required_macro_keys) == 8

    with tempfile.TemporaryDirectory(prefix="streamer_test_") as tmp:
        root = Path(tmp)
        s1_dir = root / "stage1.zarr"
        aff_dir = root / "embed_aff.zarr"
        out_dir = root / "stage2_extract"
        s1_dir.mkdir()
        aff_dir.mkdir()

        zattrs = {
            "bbox_zyx": list(vol_bbox),
            "voxel_um": 7.91,
            "scan_url": "mock://pherc0211",
            "slab_z": 1280,
            "block_yx": 1280,
        }
        (s1_dir / ".zattrs").write_text(json.dumps(zattrs), encoding="utf-8")
        (aff_dir / ".zattrs").write_text(json.dumps(zattrs), encoding="utf-8")

        def _mock_worker(job: dict) -> dict:
            cpath = Path(job["cpath"])
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cmeta = {"cube_id": list(job["cube_id"]), "n_fragments": 3, "n_splits": 1, "elapsed_s": 0.01}
            np.savez_compressed(cpath, meta_json=np.array(json.dumps(cmeta)))
            return {
                "cube_id": list(job["cube_id"]),
                "file": job["rel_file"],
                "n_fragments": 3,
                "n_splits": 1,
                "elapsed_s": 0.01,
            }

        streamer = SlabExtractStreamer(
            pred_path=s1_dir,
            embed_affinity_path=aff_dir,
            out_dir=out_dir,
            workers=1,
            use_process_pool=False,
            worker_fn=_mock_worker,
        )

        # Wave 0: Stage 1 finishes Z-slab 0 (4 macro-tiles), but Stage 1B hasn't yet -> 0 cubes ready!
        z0_keys = [macro_tile_key(mt) for mt in macro_tiles if mt[0] == 0]
        (s1_dir / ".completed_macro_tiles.json").write_text(json.dumps({"completed": z0_keys}), encoding="utf-8")
        assert len(streamer.find_newly_ready_cubes()) == 0, "Must wait for Stage 1B completion too!"

        # Now Stage 1B also finishes Z-slab 0 -> EXACTLY the 16 cubes with cz == 0 become ready!
        (aff_dir / ".completed_macro_tiles.json").write_text(json.dumps({"completed": z0_keys}), encoding="utf-8")
        ready_w0 = streamer.find_newly_ready_cubes()
        assert len(ready_w0) == 16 and all(s.cube_id[0] == 0 for s in ready_w0)
        streamer.run(once=True, verbose=False)
        assert len(streamer.completed_records) == 16

        # Wave 1: Remaining 4 macro-tiles finish -> restart streamer with resume=True!
        all_keys = [macro_tile_key(mt) for mt in macro_tiles]
        (s1_dir / ".completed_macro_tiles.json").write_text(json.dumps({"completed": all_keys}), encoding="utf-8")
        (aff_dir / ".completed_macro_tiles.json").write_text(json.dumps({"completed": all_keys}), encoding="utf-8")

        streamer_resumed = SlabExtractStreamer(
            pred_path=s1_dir,
            embed_affinity_path=aff_dir,
            out_dir=out_dir,
            workers=1,
            use_process_pool=False,
            worker_fn=_mock_worker,
            resume=True,
        )
        assert len(streamer_resumed.completed_records) == 16, "Resume must detect existing 16 cubes"
        manifest = streamer_resumed.run(once=True, verbose=False)
        assert manifest["summary"]["n_cubes_completed"] == 64
        assert manifest["summary"]["n_fragments_total"] == 64 * 3

    # Full PHerc0211 overlap projection (14464 x 7808 x 8192)
    sim_0211 = simulate_wave_overlap(
        (0, 14464, 0, 7808, 0, 8192),
        slab_z=1280,
        block_yx=1280,
        cube_size=640,
        halo=32,
        gpu_sec_per_macro_tile=42.0,
        cpu_sec_per_cube=2.0,
        cpu_workers=16,
    )
    assert sim_0211["all_cubes_reachable"] is True
    assert sim_0211["cpu_time_hidden_pct"] >= 85.0
    return {
        "toy_cubes_completed": 64,
        "pherc0211_macro_tiles": sim_0211["n_macro_tiles"],
        "pherc0211_cubes": sim_0211["n_cubes_total"],
        "pherc0211_cpu_hidden_pct": sim_0211["cpu_time_hidden_pct"],
        "pherc0211_exposed_tail_s": sim_0211["exposed_cpu_tail_s"],
    }


def test_roi_iter_lattice_snapping_and_incremental_patch() -> dict:
    """Verify pin/bbox snapping, ETA calibration, and halo-complete incremental cube patching."""
    vol_bbox = (0, 2560, 0, 2560, 0, 2560)  # 4x4x4 cubes

    # Pin JSON parsing + snapping with halo_collar=True
    with tempfile.TemporaryDirectory(prefix="roi_test_") as tmp:
        root = Path(tmp)
        pins_path = root / "pins.json"
        pins_path.write_text(json.dumps({"pins": [{"x": 1000, "y": 1000, "z": 960}]}), encoding="utf-8")
        px, py, pz = load_pin_xyz_from_json(pins_path, 0)
        assert (px, py, pz) == (1000.0, 1000.0, 960.0)

        req = bbox_from_pin_xyz(px, py, pz, size_zyx=(640, 1280, 1280))
        snapped_no_collar = snap_roi_to_lattice(req, vol_bbox=vol_bbox, halo_collar=False)
        snapped_collar = snap_roi_to_lattice(req, vol_bbox=vol_bbox, halo_collar=True)
        # Verify 128-chunk alignment on infer_bbox
        for v in snapped_collar.infer_bbox:
            assert v % 128 == 0, f"infer_bbox not 128-aligned: {snapped_collar.infer_bbox}"

        eta = estimate_roi_runtime_sec(snapped_no_collar, model_kind="surface_model", use_face_cache=True, run_studio=True)
        assert 1.0 <= eta["total_min"] <= 8.0, f"Unexpected ROI ETA: {eta}"

        cmds = build_roi_pipeline_commands(
            snapped_collar,
            work_root=Path("/work"),
            out_dir=root / "roi_out",
            surface_model_ckpt="/ckpt/surface_model.pt",
        )
        assert len(cmds) == 7 and cmds[0][0] == "stage1_fused" and cmds[-1][0] == "studio_ink"

        # Helper to create synthetic extract directory with cubes
        def _make_extract_dir(d: Path, bbox, phase_zyx, frag_val: int) -> None:
            from slab_streamer import axis_cube_bounds

            (d / "cubes").mkdir(parents=True, exist_ok=True)
            Z, Y, X = bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4]
            zb = axis_cube_bounds(Z, 640, phase_zyx[0])
            yb = axis_cube_bounds(Y, 640, phase_zyx[1])
            xb = axis_cube_bounds(X, 640, phase_zyx[2])
            recs = []
            for cz in range(len(zb)):
                for cy in range(len(yb)):
                    for cx in range(len(xb)):
                        rel = f"cubes/cube_{cz:03d}_{cy:03d}_{cx:03d}.npz"
                        cmeta = {"cube_id": [cz, cy, cx], "n_fragments": frag_val, "n_splits": 0, "elapsed_s": 0.1}
                        np.savez_compressed(d / rel, meta_json=np.array(json.dumps(cmeta)), dummy=np.array([frag_val]))
                        recs.append({"cube_id": [cz, cy, cx], "file": rel, "n_fragments": frag_val, "n_splits": 0, "elapsed_s": 0.1})
            manifest = {
                "origin_zyx": [bbox[0], bbox[2], bbox[4]],
                "shape_zyx": [Z, Y, X],
                "cube_size": 640,
                "halo": 32,
                "phase_zyx": list(phase_zyx),
                "grid_shape_zyx": [len(zb), len(yb), len(xb)],
                "summary": {"n_cubes_total": len(recs), "n_cubes_nonempty": len(recs), "n_fragments_total": len(recs) * frag_val},
                "cubes": recs,
            }
            (d / "extract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        full_ext = root / "full_extract"
        _make_extract_dir(full_ext, vol_bbox, (0, 0, 0), frag_val=10)

        # Case A: ROI without collar on interior cube [640,1280)^3 -> cube is halo-clamped on all 6 faces -> MUST skip!
        roi_clamped = root / "roi_clamped"
        _make_extract_dir(roi_clamped, (640, 1280, 640, 1280, 640, 1280), (0, 0, 0), frag_val=99)
        res_clamped = patch_roi_into_full_run(roi_clamped, full_ext, dry_run=True)
        assert res_clamped["n_patched"] == 0 and res_clamped["n_skipped_boundary"] == 1

        # Case B: ROI WITH 128-vx collar around [640,1280)^3 -> infer_bbox = [512,1408)^3, local phase = (128,128,128)
        # Cube (1,1,1) in ROI has exact global core [640,1280)^3 AND full +/-32 halo inside [512,1408)^3 -> PATCHED!
        s_one = snap_roi_to_lattice((700, 1200, 700, 1200, 700, 1200), vol_bbox=vol_bbox, halo_collar=True)
        assert s_one.core_bbox == (640, 1280, 640, 1280, 640, 1280)
        assert s_one.infer_bbox == (512, 1408, 512, 1408, 512, 1408)
        assert s_one.phase_zyx == (128, 128, 128)

        roi_ok = root / "roi_collar"
        _make_extract_dir(roi_ok, s_one.infer_bbox, s_one.phase_zyx, frag_val=42)
        res_ok = patch_roi_into_full_run(roi_ok, full_ext, dry_run=False, backup=True)
        assert res_ok["n_patched"] == 1
        assert res_ok["patched"][0]["full_cube_id"] == [1, 1, 1]

        # Verify patched cube meta_json & array updated, while neighbor (0,0,0) stayed untouched!
        with np.load(full_ext / "cubes" / "cube_001_001_001.npz", allow_pickle=False) as d:
            cm = json.loads(str(d["meta_json"]))
            assert cm["cube_id"] == [1, 1, 1] and cm["n_fragments"] == 42
            assert int(d["dummy"][0]) == 42
        with np.load(full_ext / "cubes" / "cube_000_000_000.npz", allow_pickle=False) as d:
            assert int(d["dummy"][0]) == 10

        m_after = json.loads((full_ext / "extract_manifest.json").read_text(encoding="utf-8"))
        assert m_after["summary"]["n_fragments_total"] == (63 * 10 + 42)
        assert res_ok["backup_dir"] is not None and Path(res_ok["backup_dir"]).exists()

    return {
        "pin_roi_eta_min": eta["total_min"],
        "clamped_rejected": res_clamped["n_skipped_boundary"],
        "collar_patched": res_ok["n_patched"],
    }


def test_hopper_surface_model_analysis_and_cl3d_parity() -> dict:
    """Verify FLOP/VRAM analysis and exact PyTorch `channels_last_3d` SurfaceModelDecoder parity."""
    ana = analyze_surface_model_architecture(tile_size=128)
    ms = ana["model_summary"]
    assert ms["total_gflops_per_tile"] > 3000.0
    assert ms["decoder_plus_embed_flop_pct"] > 65.0
    bs24 = next(r for r in ana["vram_batch_sweep"] if r["batch_size"] == 24)
    assert bs24["safe_on_gh200"] is True

    # Real PyTorch CPU smoke test verifying `channels_last_3d` decoder parity vs baseline NCDHW
    bench = run_gpu_benchmark(
        checkpoint_path=None,
        tile_size=32,
        batch_sizes=(2,),
        warmup_iters=1,
        bench_iters=1,
        dummy_backbone=True,
    )
    cl3d_res = next(r for r in bench["results"] if r["name"] == "cl3d_default_bs16")
    assert cl3d_res["parity"]["parity_pass"] is True, f"cl3d parity failed: {cl3d_res}"
    return {
        "total_gflops_per_tile": ms["total_gflops_per_tile"],
        "decoder_plus_embed_flop_pct": ms["decoder_plus_embed_flop_pct"],
        "vit_flop_pct": ms["vit_flop_pct"],
        "bs24_est_vram_gib": bs24["est_peak_vram_gib"],
        "cl3d_band_mean_diff_pct": cl3d_res["parity"]["band_mean_diff_pct"],
        "cl3d_normal_cos": cl3d_res["parity"]["normal_abs_cos_mean"],
    }


def test_live_wiring_fused_model_and_cli_roundtrip() -> dict:
    """Verify live wiring of channels_last_3d, compile_mode, and infer_fused -> score_seams_embed face cache."""
    work_root = _THIS_DIR.parent
    for sub in ("stage1_infer", "stage1b_embed", "surface_model"):
        p = str(work_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    import fused_model
    import infer_fused
    import score_seams_embed
    from model import SurfaceModel, SurfaceModelConfig
    from tiling import dynamic_fetch_bounds

    # 1. Verify CLI parsers accept all new opt-in flags cleanly
    a_inf = infer_fused.parse_args([
        "--bbox", "0", "64", "0", "64", "0", "64",
        "--output", "/tmp/s1.zarr",
        "--channels-last-3d",
        "--compile",
        "--compile-mode", "max-autotune-no-cudagraphs",
        "--face-embed-cache", "/tmp/fcache",
        "--face-cache-phase-zyx", "128,128,128",
    ])
    assert a_inf.channels_last_3d is True
    assert a_inf.compile_mode == "max-autotune-no-cudagraphs"
    assert a_inf.face_embed_cache == "/tmp/fcache"

    a_sc = score_seams_embed.parse_args([
        "--candidates", "/tmp/cands.json",
        "--out", "/tmp/scores.json",
        "--face-embed-cache", "/tmp/fcache",
        "--channels-last-3d",
        "--compile-mode", "max-autotune-no-cudagraphs",
    ])
    assert str(a_sc.output) == "/tmp/scores.json"
    assert str(a_sc.face_embed_cache) == "/tmp/fcache"
    assert a_sc.channels_last_3d is True
    assert a_sc.compile_mode == "max-autotune-no-cudagraphs"

    # 2. Verify load_fused_model(channels_last_3d=True) parity against channels_last_3d=False on SurfaceModel
    torch.manual_seed(123)
    cfg = SurfaceModelConfig(widths=(32, 24, 16, 8), embed_hidden=16, use_dummy_backbone=True)
    m_raw = SurfaceModel(cfg, backbone_mode="frozen").eval()
    ct_t = torch.randint(20, 230, (2, 32, 32, 32), dtype=torch.uint8)
    with tempfile.TemporaryDirectory(prefix="wire_test_") as tmp:
        td = Path(tmp)
        ckpt_p = td / "surface_model_dummy.pt"
        m_raw.save_checkpoint(ckpt_p)

        m_ref, info_ref = fused_model.load_fused_model(
            model_type="surface_model",
            surface_model_checkpoint=str(ckpt_p),
            device="cpu",
            compile_model=False,
            channels_last_3d=False,
        )
        m_cl3d, info_cl3d = fused_model.load_fused_model(
            model_type="surface_model",
            surface_model_checkpoint=str(ckpt_p),
            device="cpu",
            compile_model=False,
            channels_last_3d=True,
        )
        assert info_ref["channels_last_3d"] is False and info_cl3d["channels_last_3d"] is True
        with torch.inference_mode():
            b0, n0, e0 = m_ref(ct_t)
            b1, n1, e1 = m_cl3d(ct_t)
        max_b = float((b0 - b1).abs().max().item())
        max_n = float((n0 - n1).abs().max().item())
        max_e = float((e0 - e1).abs().max().item())
        assert max_b < 1e-4 and max_n < 1e-4 and max_e < 1e-4, f"cl3d mismatch: {max_b}, {max_n}, {max_e}"

        # 3. Verify process_macro_tile_fused -> FaceEmbedCacheWriter -> score_seams_embed.main (0 GPU / 0 S3!)
        # Use tile_size=128, stride=96, cube_size=640, phase_zyx=(128, 0, 0) on Z=[512, 768) -> face at z=640!
        class _TwoSheetDetModel(torch.nn.Module):
            def forward(self, ct_in):
                bsz, d, h, w = ct_in.shape
                band = torch.full((bsz, 1, d, h, w), 4.0, dtype=torch.float32)  # sigmoid ~ 0.982 > 0.25
                nrm = torch.zeros((bsz, 3, d, h, w), dtype=torch.float32)
                nrm[:, 0] = 1.0
                emb = torch.zeros((bsz, 16, d // 2, h // 2, w // 2), dtype=torch.float32)
                # Sheet 0: local y2 < 32 -> 0; Sheet 1: local y2 >= 32 -> [2.0, 0, ...]
                emb[:, 0, :, 32:, :] = 2.0
                return band, nrm, emb

        vol_shape = (768, 128, 128)
        mt = (512, 768, 0, 128, 0, 128)
        fb, axes = dynamic_fetch_bounds(mt, vol_shape, tile_size=128, stride=96, border_crop=4)
        fz0, fz1, fy0, fy1, fx0, fx1 = fb
        ct_blk = np.full((fz1 - fz0, fy1 - fy0, fx1 - fx0), 120, dtype=np.uint8)

        class _NoOpStage1Writer:
            def __init__(self):
                self.strips_written = 0

            def clear_macro_tile(self, _bbox):
                pass

            def write_strip(self, *_args, **_kwargs):
                self.strips_written += 1

            def close(self):
                pass

        fc_dir = td / "face_cache"
        s1w = _NoOpStage1Writer()
        fcw = FaceEmbedCacheWriter(
            fc_dir,
            bbox_origin_zyx=(mt[0], mt[2], mt[4]),
            cube_size=640,
            stride=96,
            tile_size=128,
            half_width_l0=24,
            band_thr=0.25,
            quantize_int8=True,
            embed_dim=16,
            phase_zyx=(128, 0, 0),
        )
        infer_fused.process_macro_tile_fused(
            macro_bbox=mt,
            fetch_bbox=fb,
            tile_axes=axes,
            ct_block=ct_blk,
            vol_shape=vol_shape,
            model=_TwoSheetDetModel().eval(),
            s1_writer=s1w,
            aff_writer=None,
            device=torch.device("cpu"),
            tile_size=128,
            stride=96,
            border_crop=4,
            chunk_z=128,
            batch_size=2,
            ct_threshold=5,
            normal_min_band=10,
            band_gate=10,
            sigma=1.0,
            min_fg_voxels=8,
            use_bf16=False,
            accum_device_mode="cpu",
            face_cache_writer=fcw,
        )
        s1w.close()
        fc_meta = fcw.flush()
        assert fc_meta["n_tiles_saved"] >= 1, f"Expected captured face tile at z=640, got {fc_meta}"

        # Now score seams across z=640 (cube 0 -> cube 1 with phase_z=128 -> face = 512 + 128 = 640!)
        # Strictly ZERO checkpoints & ZERO scan_url -> proves 100% CPU cache hit skips S3 & GPU!
        cands_p = td / "cands.json"
        out_scores_p = td / "scores.json"
        cands_payload = {
            "candidates": [
                {
                    "seam_id": "s_same",
                    "u": 1,
                    "v": 2,
                    "cube_a": [0, 0, 0],
                    "cube_b": [1, 0, 0],
                    "midpoint_xyz": [64.0, 32.0, 640.0],
                    "points_a_xyz": [[64.0, 32.0, float(640 - dz)] for dz in range(4, 20, 2)],
                    "points_b_xyz": [[64.0, 32.0, float(640 + dz)] for dz in range(4, 20, 2)],
                },
                {
                    "seam_id": "s_cross",
                    "u": 1,
                    "v": 3,
                    "cube_a": [0, 0, 0],
                    "cube_b": [1, 0, 0],
                    "midpoint_xyz": [64.0, 64.0, 640.0],
                    "points_a_xyz": [[64.0, 32.0, float(640 - dz)] for dz in range(4, 20, 2)],
                    "points_b_xyz": [[64.0, 96.0, float(640 + dz)] for dz in range(4, 20, 2)],
                },
            ]
        }
        cands_p.write_text(json.dumps(cands_payload), encoding="utf-8")
        rc = score_seams_embed.main([
            "--candidates", str(cands_p),
            "--out", str(out_scores_p),
            "--face-embed-cache", str(fc_dir),
            "--face-cache-min-pts", "4",
        ])
        assert rc == 0
        out_sc = json.loads(out_scores_p.read_text(encoding="utf-8"))
        assert out_sc["face_cache_stats"]["n_cached_hits"] == 2
        assert out_sc["face_cache_stats"]["n_fallback"] == 0
        assert out_sc["scores"]["s_same"]["embed_dist"] < 0.02
        assert abs(out_sc["scores"]["s_cross"]["embed_dist"] - 2.0) < 0.04

    return {
        "cl3d_max_band_diff": round(max_b, 7),
        "cl3d_max_emb_diff": round(max_e, 7),
        "cli_face_cache_hits": 2,
        "cli_cross_dist": round(out_sc["scores"]["s_cross"]["embed_dist"], 4),
    }


def test_tta_equivariance_and_z_min_in_infer_fused() -> dict:
    """Verify exact 3D dihedral TTA (mirror_x, rot90_4), --tta-z-min gating, and O(16) face_embed_cache safety."""
    work_root = _THIS_DIR.parent
    for sub in ("stage1_infer", "stage1b_embed", "v2_exp_tta"):
        p = str(work_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    import infer_fused
    from tiling import dynamic_fetch_bounds

    # 1. Verify CLI parser accepts --tta and --tta-z-min
    a_tta = infer_fused.parse_args([
        "--bbox", "0", "64", "0", "64", "0", "64",
        "--output", "/tmp/s1.zarr",
        "--tta", "mirror_x",
        "--tta-z-min", "10240",
    ])
    assert a_tta.tta == "mirror_x" and a_tta.tta_z_min == 10240

    # 2. Analytically dihedral-equivariant model: band = f(ct), normal = normalized finite-diff grad(ct) in XYZ
    class _EquivGradientModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n_forward_calls = 0

        def forward(self, ct_in):
            self.n_forward_calls += 1
            x = ct_in.float()  # (B, D, H, W)
            band = (x / 255.0) * 4.0 - 1.0
            # Central finite differences along X (dim=-1), Y (dim=-2), Z (dim=-3)
            gx = torch.zeros_like(x)
            gy = torch.zeros_like(x)
            gz = torch.zeros_like(x)
            gx[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
            gx[..., 0] = x[..., 1] - x[..., 0]
            gx[..., -1] = x[..., -1] - x[..., -2]
            gy[:, :, 1:-1, :] = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
            gy[:, :, 0, :] = x[:, :, 1, :] - x[:, :, 0, :]
            gy[:, :, -1, :] = x[:, :, -1, :] - x[:, :, -2, :]
            gz[:, 1:-1, :, :] = 0.5 * (x[:, 2:, :, :] - x[:, :-2, :, :])
            gz[:, 0, :, :] = x[:, 1, :, :] - x[:, 0, :, :]
            gz[:, -1, :, :] = x[:, -1, :, :] - x[:, -2, :, :]
            nrm = torch.stack((gx, gy, gz), dim=1)
            nrm = nrm / nrm.norm(dim=1, keepdim=True).clamp(min=1e-6)
            # Embedding at /2 res
            x2 = x[:, ::2, ::2, ::2] / 255.0
            emb = torch.zeros((x.shape[0], 16, x2.shape[1], x2.shape[2], x2.shape[3]), dtype=torch.float32)
            emb[:, 0] = x2 * 2.0
            return band[:, None], nrm, emb

    class _CaptureS1Writer:
        def __init__(self, shape_zyx):
            self.band = np.zeros(shape_zyx, dtype=np.uint8)
            self.normal = np.zeros((3, *shape_zyx), dtype=np.int8)

        def clear_macro_tile(self, _bbox):
            pass

        def write_strip(self, cz0, cz1, _my0, _my1, _mx0, _mx1, band_u8, normal_i8, _mask_u8):
            if band_u8 is not None:
                self.band[cz0:cz1] = band_u8
            if normal_i8 is not None:
                self.normal[:, cz0:cz1] = normal_i8

        def close(self):
            pass

    vol_shape = (128, 128, 128)
    mt = (0, 128, 0, 128, 0, 128)
    zz, yy, xx = np.meshgrid(np.arange(128), np.arange(128), np.arange(128), indexing="ij")
    ct_vol = np.clip(np.rint(30.0 + 0.9 * xx + 0.5 * yy + 0.3 * zz), 10, 245).astype(np.uint8)
    fb, axes = dynamic_fetch_bounds(mt, vol_shape, tile_size=128, stride=96, border_crop=4)

    def _run_mode(modes, tta_z_min=-1, fc_dir=None):
        m = _EquivGradientModel().eval()
        w = _CaptureS1Writer(vol_shape)
        fcw = (
            FaceEmbedCacheWriter(fc_dir, bbox_origin_zyx=(0, 0, 0), cube_size=64, stride=96, tile_size=128, half_width_l0=16)
            if fc_dir is not None
            else None
        )
        infer_fused.process_macro_tile_fused(
            macro_bbox=mt, fetch_bbox=fb, tile_axes=axes, ct_block=ct_vol, vol_shape=vol_shape,
            model=m, s1_writer=w, aff_writer=None, device=torch.device("cpu"),
            tile_size=128, stride=96, border_crop=4, chunk_z=128, batch_size=2,
            ct_threshold=5, normal_min_band=10, band_gate=10, sigma=1.0,
            min_fg_voxels=8, use_bf16=False, accum_device_mode="cpu",
            face_cache_writer=fcw, tta_modes=modes, tta_z_min=tta_z_min,
        )
        fc_tiles = fcw.flush()["n_tiles_saved"] if fcw is not None else 0
        return w.band, w.normal, m.n_forward_calls, fc_tiles

    with tempfile.TemporaryDirectory(prefix="tta_test_") as tmp:
        td = Path(tmp)
        b_id, n_id, calls_id, fc_id = _run_mode(("id",), fc_dir=td / "fc_id")
        b_mx, n_mx, calls_mx, fc_mx = _run_mode(("id", "flip_x"), fc_dir=td / "fc_mx")
        b_r4, n_r4, calls_r4, fc_r4 = _run_mode(("id", "rot90_xy", "flip_xy", "rot270_xy"), fc_dir=td / "fc_r4")
        # Selective --tta-z-min=10240 should skip extra views on Z=[0,128) -> exactly 1 forward call!
        b_zm, n_zm, calls_zm, _ = _run_mode(("id", "flip_x"), tta_z_min=10240)

    assert calls_id == 1 and calls_mx == 2 and calls_r4 == 4 and calls_zm == 1
    assert fc_id == fc_mx == fc_r4, f"Face cache should capture strictly canonical id view: {fc_id}/{fc_mx}/{fc_r4}"
    assert np.array_equal(b_id, b_zm) and np.array_equal(n_id, n_zm)

    # Interior check [4:124, 4:124, 4:124] for exact dihedral equivariance (band & sign-invariant normals)
    sl = (slice(4, 124), slice(4, 124), slice(4, 124))
    max_b_mx = int(np.abs(b_id[sl].astype(np.int16) - b_mx[sl].astype(np.int16)).max())
    max_b_r4 = int(np.abs(b_id[sl].astype(np.int16) - b_r4[sl].astype(np.int16)).max())
    assert max_b_mx <= 1 and max_b_r4 <= 1, f"Band TTA equivariance mismatch: {max_b_mx}, {max_b_r4}"

    def _min_abs_cos(na, nb):
        a = na[:, 4:124, 4:124, 4:124].astype(np.float32) / 127.0
        b = nb[:, 4:124, 4:124, 4:124].astype(np.float32) / 127.0
        dots = np.abs(np.sum(a * b, axis=0)) / np.maximum(np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0), 1e-6)
        return float(dots.min())

    cos_mx = _min_abs_cos(n_id, n_mx)
    cos_r4 = _min_abs_cos(n_id, n_r4)
    assert cos_mx >= 0.999 and cos_r4 >= 0.999, f"Normal TTA equivariance mismatch: {cos_mx}, {cos_r4}"
    return {
        "calls_id_mx_r4_zmin": [calls_id, calls_mx, calls_r4, calls_zm],
        "max_band_diff_mx_r4": [max_b_mx, max_b_r4],
        "min_norm_cos_mx_r4": [round(cos_mx, 6), round(cos_r4, 6)],
        "face_cache_tiles_invariant": fc_id,
    }


def main() -> int:
    t0 = time.perf_counter()
    tests = [
        ("1_face_embed_cache", test_face_embed_cache_rotation_invariance_and_parity),
        ("2_slab_streamer", test_slab_streamer_dependency_dag_and_wave_overlap),
        ("3_roi_iter_and_patch", test_roi_iter_lattice_snapping_and_incremental_patch),
        ("4_hopper_analysis_and_cl3d", test_hopper_surface_model_analysis_and_cl3d_parity),
        ("5_live_wiring_cli_roundtrip", test_live_wiring_fused_model_and_cli_roundtrip),
        ("6_tta_equivariance_and_z_min", test_tta_equivariance_and_z_min_in_infer_fused),
    ]
    summary = {}
    for name, fn in tests:
        ts = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - ts
        summary[name] = {"status": "PASS", "elapsed_s": round(dt, 3), **res}
        print(f"[PASS] {name} ({dt:.2f}s): {json.dumps(res)}")

    print(f"\nALL {len(tests)}/{len(tests)} ROUND-2 TURBO TESTS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
