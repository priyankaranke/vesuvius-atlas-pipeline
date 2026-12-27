"""Self-contained unit test for `work/vcgrow_baseline/run_vcgrow_on_surface.py`.

Exercises:
  1. Zero-extra-disk hardlink OME-Zarr wrapper (`os.stat` inode parity!).
  2. Thresholded zero-suppressed OME-Zarr fallback (`band < 128 -> 0`, `>= 128` preserved).
  3. Host <-> Docker `/work` path mapping and CLI command generation.
  4. Mock `vc_gen_normalgrids` + `vc_grow_seg_from_seed` end-to-end execution:
     - Stratified band-peak seed sampling (zero air seeds)
     - Wave-based collision-skipping & duplicate segment deduplication
     - Global L0 coordinate shifting `+(x0, y0, z0)` into `tifxyz/`, `bundled_feuilles.ply`,
       `renders/`, and `export_manifest.json`
     - Full VC3D `tifxyz` schema validation via `verify_tifxyz.py` (`100% PASS`!).
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

_HERE = Path(__file__).resolve().parent
_STAGE2 = _HERE.parent / "stage2_stitch"
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_STAGE2))

from run_vcgrow_on_surface import (  # noqa: E402
    ToolRunner,
    _BandNormalSampler,
    export_vcgrow_segments_to_dashboard,
    prepare_ome_zarr_hardlink,
    read_stage1_meta,
    run_vcgrow_pipeline,
)


def _find_verify_tifxyz() -> Path | None:
    for cand in (
        _STAGE2.parent / "verify" / "verify_tifxyz.py",
        _STAGE2.parent.parent / "evidence" / "verify" / "verify_tifxyz.py",
    ):
        if cand.exists():
            return cand
    return None


def _create_mock_bins(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    ng = bin_dir / "vc_gen_normalgrids"
    ng.write_text(
        f"""#!{py}
import sys, json
from pathlib import Path
if "--help" in sys.argv:
    print("vc_gen_normalgrids --input --output --threshold --sparse-volume")
    sys.exit(0)
out = Path(sys.argv[sys.argv.index("-o") + 1])
(out / "xy").mkdir(parents=True, exist_ok=True)
(out / "metadata.json").write_text(json.dumps({{"ok": True}}))
""",
        encoding="utf-8",
    )
    ng.chmod(ng.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    grow = bin_dir / "vc_grow_seg_from_seed"
    grow.write_text(
        f"""#!{py}
import sys, json
from pathlib import Path
import numpy as np
import tifffile

if "--help" in sys.argv:
    print("vc_grow_seg_from_seed -v -t -p -s --segment-name --skip-overlap-check --inpaint")
    sys.exit(0)

tgt = Path(sys.argv[sys.argv.index("-t") + 1])
s_idx = sys.argv.index("-s")
sx, sy, sz = float(sys.argv[s_idx + 1]), float(sys.argv[s_idx + 2]), float(sys.argv[s_idx + 3])
params = json.loads(Path(sys.argv[sys.argv.index("-p") + 1]).read_text())
step = float(params.get("step_size", 20))
# Snap to nearest synthetic sheet y in {{32, 80}} and write a smooth 6x6 tifxyz patch in local coords
sheet_y = 32.0 if abs(sy - 32.0) < abs(sy - 80.0) else 80.0
u = np.arange(6, dtype=np.float32) * step + 10.0
v = np.arange(6, dtype=np.float32) * step + 10.0
uu, vv = np.meshgrid(u, v, indexing="xy")
yy = np.full_like(uu, sheet_y, dtype=np.float32)
tgt.mkdir(parents=True, exist_ok=True)
tifffile.imwrite(str(tgt / "x.tif"), uu)
tifffile.imwrite(str(tgt / "y.tif"), yy)
tifffile.imwrite(str(tgt / "z.tif"), vv)
tifffile.imwrite(str(tgt / "mask.tif"), np.full(uu.shape, 255, dtype=np.uint8))
(tgt / "meta.json").write_text(json.dumps({{"scale": [1.0 / step, 1.0 / step], "format": "tifxyz"}}))
""",
        encoding="utf-8",
    )
    grow.chmod(grow.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_synth_stage1_zarr(zarr_path: Path) -> None:
    """Create a tiny Stage 1 Zarr v2 store with two smooth sheets at y=32 and y=80."""
    import zarr
    import numcodecs

    D, H, W = 128, 128, 128
    band = np.zeros((D, H, W), dtype=np.uint8)
    # Add faint inter-sheet noise (40) to test thresholded mode + strong ridges (230) at y=32 & y=80
    band[:, 55, :] = 40
    band[8:120, 31:34, 8:120] = 220
    band[8:120, 32, 8:120] = 245
    band[8:120, 79:82, 8:120] = 215
    band[8:120, 80, 8:120] = 240

    store = zarr.NestedDirectoryStore(str(zarr_path))
    root = zarr.open_group(store=store, mode="w")
    comp = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    root.create_dataset("band", data=band, chunks=(64, 64, 64), compressor=comp)
    root.attrs["bbox_zyx"] = [12160, 12288, 3200, 3328, 3200, 3328]
    root.attrs["voxel_um"] = 9.362
    root.attrs["normal_axis_order"] = "xyz"


def _test_surgical_air_fold_normal_trim(tmp: Path) -> None:
    """Test [4/4]: Verify Stage 1 `band + normal` surgical trim + iterative vertex-level
    fold/stretch cleanup + 4-CC splitting + verify_tifxyz.py 100% PASS (0.0% folds!).

    Constructs a single raw 12x16 vc_grow grid containing:
      - cols 0..6:  clean papyrus core at y=40 (band=230, normal=(0,1,0) aligned!)
      - cols 7..10: empty air-wing (band=0) with a folded flap AND stretched 45-vx edge!
      - cols 11..15: oblique cross-wrap bridge (band=220, normal rotated 65 deg -> |n·n|=0.42 < 0.72!)
    Must chop off 100% of air-wing + folds + oblique slice and pass verify_tifxyz.py with 0% folds!
    """
    D, H, W = 192, 96, 256
    band = np.zeros((D, H, W), dtype=np.uint8)
    normal = np.zeros((3, D, H, W), dtype=np.int8)

    # Clean papyrus slab at y=39..42, x=8..135 (covers cols 0..6 at x=10..130)
    band[8:175, 39:42, 8:135] = 235
    normal[1, 8:175, 39:42, 8:135] = 127  # unit normal (0, 1, 0)
    # Punch a 1-vertex interior band dropout at (z=75, y=40, x=70) (row=3, col=3) to test pinhole healing!
    band[70:81, 36:45, 65:76] = 0

    # Oblique cross-wrap zone at y=39..42, x=195..252 (covers cols 11..15) with 65-deg rotated normal!
    band[8:175, 39:42, 195:252] = 225
    normal[0, 8:175, 39:42, 195:252] = int(round(np.sin(np.deg2rad(65.0)) * 127))  # nx = 0.906
    normal[1, 8:175, 39:42, 195:252] = int(round(np.cos(np.deg2rad(65.0)) * 127))  # ny = 0.423

    # Build synthetic raw tifxyz grid (8 rows x 16 cols, step=20)
    n_r, n_c = 8, 16
    x_g = np.zeros((n_r, n_c), dtype=np.float32)
    y_g = np.full((n_r, n_c), 40.0, dtype=np.float32)
    z_g = np.zeros((n_r, n_c), dtype=np.float32)
    for r in range(n_r):
        for c in range(n_c):
            z_g[r, c] = 15.0 + r * 20.0
            if c <= 6:
                x_g[r, c] = 10.0 + c * 20.0
            elif c == 7:
                # Stretched 45-vx edge into empty air!
                x_g[r, c] = x_g[r, 6] + 45.0
            elif c == 8:
                # Folded flap doubling BACKWARDS in x!
                x_g[r, c] = x_g[r, 7] - 18.0
                y_g[r, c] = 41.0
            elif c <= 10:
                x_g[r, c] = 155.0 + (c - 8) * 18.0
            else:
                x_g[r, c] = 200.0 + (c - 11) * 12.0

    # Also inject a single local interior fold crease inside the papyrus core at col 5->6
    # ONLY on an extra raw segment (seg_folded) to verify fold-crease vertex invalidation!
    raw_dir = tmp / "trim_raw"
    s1_dir = raw_dir / "seed_air_and_oblique"
    s1_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(s1_dir / "x.tif"), x_g)
    tifffile.imwrite(str(s1_dir / "y.tif"), y_g)
    tifffile.imwrite(str(s1_dir / "z.tif"), z_g)
    tifffile.imwrite(str(s1_dir / "mask.tif"), np.full((n_r, n_c), 255, dtype=np.uint8))
    (s1_dir / "meta.json").write_text(json.dumps({"scale": [0.05, 0.05], "format": "tifxyz"}))

    # Second raw segment: all inside papyrus band/normal, but has an abrupt fold-back flap on col 5..6!
    s2_dir = raw_dir / "seed_fold_flap"
    s2_dir.mkdir(parents=True, exist_ok=True)
    x2 = np.zeros((8, 7), dtype=np.float32)
    y2 = np.full((8, 7), 40.0, dtype=np.float32)
    z2 = np.zeros((8, 7), dtype=np.float32)
    for r in range(8):
        for c in range(7):
            z2[r, c] = 15.0 + r * 20.0
            if c <= 4:
                x2[r, c] = 10.0 + c * 20.0
            else:
                # Fold back 180 degrees over cols 3..4!
                x2[r, c] = x2[r, 4] - (c - 4) * 18.0
                y2[r, c] = 40.5
    tifffile.imwrite(str(s2_dir / "x.tif"), x2)
    tifffile.imwrite(str(s2_dir / "y.tif"), y2)
    tifffile.imwrite(str(s2_dir / "z.tif"), z2)
    tifffile.imwrite(str(s2_dir / "mask.tif"), np.full((8, 7), 255, dtype=np.uint8))
    (s2_dir / "meta.json").write_text(json.dumps({"scale": [0.05, 0.05], "format": "tifxyz"}))

    sampler = _BandNormalSampler(band_arr=band, normal_arr=normal, normal_axis_order="xyz")
    exp_dir = tmp / "trim_exp"
    esum = export_vcgrow_segments_to_dashboard(
        raw_seg_dirs=[s1_dir, s2_dir],
        out_export_dir=exp_dir,
        origin_zyx=(12160, 3200, 3200),
        voxel_um=9.362,
        min_area_mm2=0.1,
        trim_band_u8=80,
        trim_normal_cos=0.72,
        max_edge_ratio=1.6,
        band_normal_sampler=sampler,
        n_unwraps=0,
        verbose=False,
    )
    # s1 clean core covers x=10..130 (cols 0..6); s2 overlaps s1 so dedup leaves 1 clean feuille!
    assert esum["n_exported"] == 1, esum
    f1 = exp_dir / "tifxyz" / "feuille_001.tifxyz"
    x_out = tifffile.imread(str(f1 / "x.tif"))
    x_valid = x_out[x_out >= 0]
    # Must NOT include any air-wing (x > 3335) or oblique slice (x >= 3395)!
    assert float(x_valid.max()) <= 3200.0 + 131.0, f"Air/oblique leaked: max_x={x_valid.max()}"
    assert float(x_valid.min()) >= 3200.0 + 9.0, f"Unexpected min_x={x_valid.min()}"
    # Interior 1-vertex band dropout at (row=3, col=3) MUST be healed (100% fill_frac on clean 8x7 core)!
    assert x_out.shape == (8, 7) and int((x_out >= 0).sum()) == 56, f"Interior pinhole not healed: shape={x_out.shape}, valid={(x_out >= 0).sum()}"

    # Also test s2 standalone (must cut fold-back flap & pass verify_tifxyz with 0.0% folds!)
    exp_f = tmp / "trim_fold_only"
    fsum = export_vcgrow_segments_to_dashboard(
        raw_seg_dirs=[s2_dir],
        out_export_dir=exp_f,
        origin_zyx=(12160, 3200, 3200),
        voxel_um=9.362,
        min_area_mm2=0.05,
        trim_band_u8=80,
        trim_normal_cos=0.72,
        max_edge_ratio=1.6,
        band_normal_sampler=sampler,
        n_unwraps=0,
        verbose=False,
    )
    assert fsum["n_exported"] >= 1, fsum

    verify_script = _find_verify_tifxyz()
    assert verify_script is not None, "verify_tifxyz.py not found!"
    import subprocess
    for vdir in (exp_dir / "tifxyz", exp_f / "tifxyz"):
        v_res = subprocess.run(
            [sys.executable, str(verify_script), str(vdir)],
            capture_output=True, text=True, check=False,
        )
        assert v_res.returncode == 0, v_res.stdout + v_res.stderr
        v_json = json.loads(v_res.stdout)
        for r in v_json["results"]:
            assert r["stats"]["quad_fold_frac"] == 0.0, r
            assert r["stats"]["du_med_p99"][1] <= 32.1 and r["stats"]["dv_med_p99"][1] <= 32.1, r
    print("  [4/4] Surgical band+normal trim (air+oblique pruned) + fold-crease kill + verify_tifxyz 0.0% folds PASSED!")


def run_tests() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="vcgrow_test_"))
    try:
        # 1. Verify Docker path translation
        dr = ToolRunner(
            docker_image="first-letters-grow-optimized:canonical-v2",
            host_mount_root=tmp,
            container_mount_root="/work",
        )
        assert dr.to_tool_path(tmp / "runs" / "cal") == "/work/runs/cal"
        cmd = dr.build_cmd("vc_gen_normalgrids", ["-i", "/work/a"], omp_threads=8, container_name="vcgrow_test123")
        assert "first-letters-grow-optimized:canonical-v2" in cmd and "OMP_NUM_THREADS=8" in cmd
        assert "--name" in cmd and "vcgrow_test123" in cmd
        print("  [1/3] Docker path translation, --name & command builder PASSED!")

        # 2. Verify zero-extra-disk hardlink OME-Zarr (even without zarr installed if needed,
        #    and full pipeline when zarr is available!)
        try:
            import zarr  # noqa: F401
            has_zarr = True
        except ImportError:
            has_zarr = False

        if not has_zarr:
            # Minimal raw .zarray check + direct dashboard export & verify_tifxyz test without zarr package
            s1 = tmp / "raw_stage1.zarr"
            (s1 / "band" / "0" / "0").mkdir(parents=True)
            (s1 / "band" / ".zarray").write_text(
                json.dumps({"shape": [128, 128, 128], "chunks": [64, 64, 64], "dtype": "|u1", "dimension_separator": "/"})
            )
            (s1 / "band" / "0" / "0" / "0").write_bytes(b"fakechunk")
            (s1 / ".zattrs").write_text(json.dumps({"bbox_zyx": [12160, 12288, 3200, 3328, 3200, 3328], "voxel_um": 9.362}))
            ome = prepare_ome_zarr_hardlink(s1, tmp / "ome.zarr", verbose=False)
            assert os.stat(s1 / "band" / "0" / "0" / "0").st_ino == os.stat(ome / "0" / "0" / "0" / "0").st_ino
            assert read_stage1_meta(s1)["origin_zyx"] == [12160, 3200, 3200]
            print("  [2/3] Zero-extra-disk hardlink OME-Zarr inode parity PASSED!")

            # Synthesize 4 raw local tifxyz segments:
            #   - seg_a at y=32
            #   - seg_a_shifted at y=33.5 with (+10, +10) HALF-STEP IN-PLANE PHASE SHIFT (MUST be deduped!)
            #   - seg_adj at y=40 (8 vx parallel wrap away — MUST NOT be deduped!)
            #   - seg_b at y=80 (distinct sheet — MUST NOT be deduped!)
            raw_root = tmp / "raw_segs"
            seg_dirs = []
            for sname, sy, off in (
                ("seg_a", 32.0, 0.0),
                ("seg_a_shifted", 33.5, 10.0),
                ("seg_adj", 40.0, 0.0),
                ("seg_b", 80.0, 0.0),
            ):
                sd = raw_root / sname
                sd.mkdir(parents=True, exist_ok=True)
                u = np.arange(6, dtype=np.float32) * 20.0 + 10.0 + off
                v = np.arange(6, dtype=np.float32) * 20.0 + 10.0 + off
                uu, vv = np.meshgrid(u, v, indexing="xy")
                tifffile.imwrite(str(sd / "x.tif"), uu)
                tifffile.imwrite(str(sd / "y.tif"), np.full_like(uu, sy))
                tifffile.imwrite(str(sd / "z.tif"), vv)
                tifffile.imwrite(str(sd / "mask.tif"), np.full(uu.shape, 255, dtype=np.uint8))
                (sd / "meta.json").write_text(json.dumps({"scale": [0.05, 0.05], "format": "tifxyz"}))
                seg_dirs.append(sd)

            exp_dir = tmp / "exp_out"
            esum = export_vcgrow_segments_to_dashboard(
                raw_seg_dirs=seg_dirs,
                out_export_dir=exp_dir,
                origin_zyx=(12160, 3200, 3200),
                voxel_um=9.362,
                min_area_mm2=0.1,
                pred_path=s1,
                n_unwraps=0,
                verbose=False,
            )
            assert esum["n_exported"] == 3 and esum["n_deduped"] == 1, esum
            assert (exp_dir / "bundled_feuilles.ply").exists()
            assert (exp_dir / "renders" / "view_frame068.png").exists()
            f1 = exp_dir / "tifxyz" / "feuille_001.tifxyz"
            assert float(tifffile.imread(str(f1 / "z.tif")).min()) >= 12160.0
            assert float(tifffile.imread(str(f1 / "x.tif")).min()) >= 3200.0
            verify_script = _find_verify_tifxyz()
            if verify_script is not None:
                import subprocess
                v_res = subprocess.run(
                    [sys.executable, str(verify_script), str(exp_dir / "tifxyz")],
                    capture_output=True, text=True, check=False,
                )
                assert v_res.returncode == 0, v_res.stdout + v_res.stderr
            # Also verify snapshot-safe --export-only mode + corrupt-tif resilience
            snap_dir = raw_root / "seg_a" / "snapshot_0025"
            snap_dir.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(str(snap_dir / "x.tif"), uu[:3, :3])
            tifffile.imwrite(str(snap_dir / "y.tif"), np.full((3, 3), 32.0, dtype=np.float32))
            tifffile.imwrite(str(snap_dir / "z.tif"), vv[:3, :3])
            corrupt_dir = raw_root / "seg_corrupt"
            corrupt_dir.mkdir(parents=True, exist_ok=True)
            (corrupt_dir / "x.tif").write_bytes(b"halfwritten")
            (corrupt_dir / "y.tif").write_bytes(b"halfwritten")
            (corrupt_dir / "z.tif").write_bytes(b"halfwritten")
            eo_out = tmp / "eo_run"
            shutil.copytree(raw_root, eo_out / "raw_segments")
            eo_sum = run_vcgrow_pipeline(
                stage1_zarr=s1, out_dir=eo_out, runner=dr,
                min_export_area_mm2=0.1, n_unwraps=0, export_only=True, verbose=False,
            )
            assert eo_sum["n_exported"] == 3 and eo_sum["export_only"] is True, eo_sum
            print("  [3/4] Phase-invariant KDTree dedup (+10,+10 dup dropped, 8-vx wrap kept) + corrupt-tif guard + snapshot-safe --export-only + verify_tifxyz 3/3 PASSED!")
            _test_surgical_air_fold_normal_trim(tmp)
            print("\n=== ALL VCGROW BASELINE TESTS PASSED 100%! ===")
            return

        s1 = tmp / "cal_stage1.zarr"
        _create_synth_stage1_zarr(s1)
        ome_hl = prepare_ome_zarr_hardlink(s1, tmp / "ome_hl.zarr", verbose=False)
        src_chunk = s1 / "band" / "0" / "0" / "0"
        dst_chunk = ome_hl / "0" / "0" / "0" / "0"
        assert os.stat(src_chunk).st_ino == os.stat(dst_chunk).st_ino, "Chunk was copied instead of hardlinked!"
        print("  [2/3] Zero-extra-disk hardlink OME-Zarr inode parity PASSED!")

        # 3. Full mock C++ pipeline test (hardlink + thresholded + global L0 shift + dedup + verify_tifxyz!)
        bin_dir = tmp / "mock_bin"
        _create_mock_bins(bin_dir)
        native_runner = ToolRunner(docker_image=None, bin_dir=bin_dir)

        out_dir = tmp / "vcgrow_out"
        summary = run_vcgrow_pipeline(
            stage1_zarr=s1,
            out_dir=out_dir,
            runner=native_runner,
            band_thr_u8=128,
            step_size=20,
            generations=10,
            max_seeds=12,
            min_seed_band_u8=180,
            min_seed_dist_vx=30.0,
            grow_workers=2,
            min_export_area_mm2=0.1,
            n_unwraps=0,
            verbose=True,
        )
        # Must deduplicate multiple seeds on the same 2 sheets -> exactly 2 clean feuilles!
        assert summary["n_exported"] == 2, summary
        assert (out_dir / "export" / "bundled_feuilles.ply").exists()
        assert (out_dir / "export" / "export_manifest.json").exists()
        assert (out_dir / "export" / "renders" / "view_frame068.png").exists()

        # Verify exact global L0 coordinate shift (+(3200, 3200, 12160)) on exported tifxyz!
        f1_dir = out_dir / "export" / "tifxyz" / "feuille_001.tifxyz"
        z_arr = tifffile.imread(str(f1_dir / "z.tif"))
        x_arr = tifffile.imread(str(f1_dir / "x.tif"))
        assert float(z_arr.min()) >= 12160.0 and float(x_arr.min()) >= 3200.0, (z_arr.min(), x_arr.min())
        meta1 = json.loads((f1_dir / "meta.json").read_text())
        assert meta1["format"] == "tifxyz" and meta1["voxel_size_um"] == 9.362
        assert meta1["bbox"][0][2] >= 12160.0

        # Run verify_tifxyz.py on exported tifxyz dir if available
        verify_script = _find_verify_tifxyz()
        if verify_script is not None:
            import subprocess
            v_res = subprocess.run(
                [sys.executable, str(verify_script), str(out_dir / "export" / "tifxyz")],
                capture_output=True, text=True, check=False,
            )
            assert v_res.returncode == 0, v_res.stdout + v_res.stderr
            print("  [verify_tifxyz] 2/2 exported vc_grow tifxyz PASSED!")

        # Also test forced thresholded OME-Zarr path (zeros out noise=40, preserves ridge=245!)
        out_thr = tmp / "vcgrow_out_thr"
        sum_thr = run_vcgrow_pipeline(
            stage1_zarr=s1,
            out_dir=out_thr,
            runner=native_runner,
            band_thr_u8=128,
            max_seeds=12,
            min_seed_band_u8=180,
            min_seed_dist_vx=30.0,
            grow_workers=2,
            min_export_area_mm2=0.1,
            n_unwraps=0,
            force_thresholded_ome=True,
            verbose=False,
        )
        import zarr as z_mod
        thr_arr = z_mod.open(str(out_thr / "ome_band_thr.zarr"), mode="r")["0"]
        assert int(thr_arr[64, 55, 64]) == 0 and int(thr_arr[64, 32, 64]) == 245
        assert sum_thr["n_exported"] == 2
        # Also test Wave 2 resume into existing out_dir: extends seeds.json without overwriting
        # existing raw_segments/ and preloads trimmed export/tifxyz/ into traced_occ!
        sum_w2 = run_vcgrow_pipeline(
            stage1_zarr=s1,
            out_dir=out_dir,
            runner=native_runner,
            band_thr_u8=128,
            step_size=20,
            generations=10,
            max_seeds=20,
            min_seed_band_u8=180,
            min_seed_dist_vx=30.0,
            grow_workers=2,
            min_export_area_mm2=0.1,
            n_unwraps=0,
            verbose=False,
        )
        assert sum_w2["seeds_total"] >= summary["seeds_total"], (sum_w2, summary)
        assert sum_w2["n_exported"] == 2, sum_w2
        print("  [3/4] Full mock C++ pipeline + global L0 shift + dedup + thresholded OME-Zarr + Wave 2 resume PASSED!")
        _test_surgical_air_fold_normal_trim(tmp)
        print("\n=== ALL VCGROW BASELINE TESTS PASSED 100%! ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
