#!/usr/bin/env python3
"""Full-Height, Full-Width PHerc1545 Baseline v2 Production Pipeline Runner (GH200).

Full unified Baseline v2 stack on PHerc1545 (shape=20961x7506x7506, voxel_um=9.362;
even-aligned inference bbox Z=[0,20960), Y=[0,7506), X=[0,7506)):
  1. Fused Stage 1+1B (SurfaceModel-v2-1545 EMA, cl3d, bs=24, max-autotune-no-cudagraphs,
     face_embed_cache half_width=16 band_thr=0.35, configurable TTA)
     CONCURRENTLY WITH SlabExtractStreamer (28w CPU, aff_boost=2.0, H3 --micro-crack-bridge)!
  2. Auto-delete disposable embed_aff.zarr ONLY after 100% of cubes verified extracted;
     STRICTLY PRESERVE stage1.zarr (band + normal) on disk!
  3. stitch_raccords pass 1 (--v33-stitch --dump-min-feuille-area-mm2 0, 48w)
  4. score_seams_embed (--face-embed-cache --channels-last-3d --batch-size 24 --compile --resume)
  5. stitch_raccords pass 2 (--v33-stitch --rescue-embed-dist 0.70, 48w)
  6. export_and_render (--v32-remesh, step=10 vx, max_feuilles=2400, min_area_mm2=40.0)
  7. verify_tifxyz (exact PHerc1545 dims 20961x7506x7506)
  8. fast_studio (100% of ALL exported sheets, --batch-size 32, --sign-mode both, 1.0 vx/px)
  9. Summary JSON (pherc1545_v2_summary.json) asserting 100% Studio Ink coverage & stage1.zarr preserved.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_ROOT = Path("/home/ubuntu/qual-reverse-eng/runs/pherc1545_v2")
PY = "/home/ubuntu/qual-reverse-eng/.venv/bin/python"
CT_1545 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0"
VOL_SHAPE_ZYX = (20961, 7506, 7506)
# infer_fused.py requires even-aligned bbox for 2-vx embed_aff.zarr (20961 -> 20960)
DEFAULT_BBOX = [0, 20960, 0, 7506, 0, 7506]
DEFAULT_CKPT = "/home/ubuntu/qual-reverse-eng/runs/surface_model_v2_1545/surface_model_v2_1545_ema.pt"
STUDIO_CKPT = "/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors"
FLI_REPO = "/home/ubuntu/first-letters-inference-optimized"
INDUCTOR_CACHE = "/home/ubuntu/qual-reverse-eng/runs/.inductor_cache"


def sample_vram_loop(stop_evt: threading.Event, state: dict):
    peak = 0
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            val = int(out.splitlines()[0].strip())
            if val > peak:
                peak = val
        except Exception:
            pass
        stop_evt.wait(1.0)
    state["peak_vram_mib"] = peak


def run_stage(
    root: Path,
    timings_path: Path,
    timings: dict,
    name: str,
    cmd: list[str],
    env_extra: dict[str, str],
    use_gpu: bool,
    allow_fail: bool = False,
) -> int:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"\n==================== [{name}] START {ts} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.update(env_extra)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = root / f"{name}.log"
    stop_evt = threading.Event()
    vram_state = {"peak_vram_mib": 0}
    t_mon = None
    if use_gpu:
        t_mon = threading.Thread(target=sample_vram_loop, args=(stop_evt, vram_state), daemon=True)
        t_mon.start()
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
    dt = time.perf_counter() - t0
    if t_mon is not None:
        stop_evt.set()
        t_mon.join(timeout=3)
    pv = vram_state.get("peak_vram_mib", 0) if use_gpu else 0
    timings[name] = {
        "wall_sec": round(dt, 3),
        "wall_min": round(dt / 60.0, 3),
        "returncode": rc,
        "peak_vram_mib": pv,
        "log": str(log_path),
    }
    timings_path.write_text(json.dumps(timings, indent=2))
    print(
        f"==================== [{name}] END rc={rc} wall={dt:.2f}s ({dt/60:.2f}m) peak_vram={pv} MiB ====================",
        flush=True,
    )
    if rc != 0 and not allow_fail:
        sys.exit(rc)
    return rc


def run_overlapped_stage1_and_extract(
    root: Path,
    timings_path: Path,
    timings: dict,
    args,
    bbox_str: list[str],
    stream_script: Path,
    gpu_env: dict,
    cpu_env: dict,
):
    """Run infer_fused (GPU) and SlabExtractStreamer (CPU) concurrently, then verify & reclaim embed_aff.zarr."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"\n==================== [stage1_plus_1b_fused || slab_streamer] START {ts} ====================", flush=True)

    infer_cmd = [
        PY, "/home/ubuntu/qual-reverse-eng/stage1_infer/infer_fused.py",
        "--scan-url", CT_1545,
        "--scroll", "PHerc1545",
        "--voxel-um", "9.362",
        "--bbox", *bbox_str,
        "--output", str(root / "stage1.zarr"),
        "--embed-output", str(root / "embed_aff.zarr"),
        "--surface-model-checkpoint", args.checkpoint,
        "--slab-z", "1280",
        "--block-yx", "1280",
        "--batch-size", str(args.infer_batch_size),
        "--stride", "96",
        "--normal-min-band", "15",
        "--band-gate", "10",
        "--clevel", "1",
        "--write-workers", "8",
        "--workers", "32",
        "--channels-last-3d",
        "--compile",
        "--compile-mode", args.compile_mode,
        "--face-embed-cache", str(root / "face_embed_cache"),
        "--face-cache-half-width", str(args.face_cache_half_width),
        "--face-cache-band-thr", str(args.face_cache_band_thr),
        "--tta", args.tta,
        "--tta-z-min", str(args.tta_z_min),
        "--stats-json", str(root / "fused_timing.json"),
        "--resume",
    ]
    stream_cmd = [
        PY, str(stream_script),
        "--pred", str(root / "stage1.zarr"),
        "--embed-affinity", str(root / "embed_aff.zarr"),
        "--out", str(root / "extract"),
        "--jobs", str(args.stream_jobs),
        "--max-cpu-threads", str(args.stream_jobs),
        "--poll-sec", "5.0",
        "--band-thr", str(args.band_thr),
        "--band-thr-low", str(args.band_thr_low),
        "--min-voxels", str(args.min_voxels),
        "--aff-min-cc", str(args.aff_min_cc),
        "--aff-min-sp", str(args.aff_min_sp),
    ]
    if args.micro_crack_bridge:
        stream_cmd.append("--micro-crack-bridge")

    print("INFER CMD:", " ".join(infer_cmd), flush=True)
    print("STREAM CMD:", " ".join(stream_cmd), flush=True)

    env_gpu = os.environ.copy()
    env_gpu.update(gpu_env)
    env_gpu["PYTHONUNBUFFERED"] = "1"
    env_cpu = os.environ.copy()
    env_cpu.update(cpu_env)
    env_cpu["PYTHONUNBUFFERED"] = "1"

    stop_evt = threading.Event()
    vram_state = {"peak_vram_mib": 0}
    t_mon = threading.Thread(target=sample_vram_loop, args=(stop_evt, vram_state), daemon=True)
    t_mon.start()

    t0 = time.perf_counter()
    s1_log = root / "stage1_plus_1b_fused.log"
    st_log = root / "extract_fragments_stream.log"

    def pump(proc, log_p, echo=True):
        with open(log_p, "w", encoding="utf-8") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()

    p_gpu = subprocess.Popen(infer_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_gpu, text=True, bufsize=1)
    p_cpu = subprocess.Popen(stream_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_cpu, text=True, bufsize=1)

    t_g = threading.Thread(target=pump, args=(p_gpu, s1_log, True), daemon=True)
    t_c = threading.Thread(target=pump, args=(p_cpu, st_log, False), daemon=True)
    t_g.start()
    t_c.start()

    rc_gpu = p_gpu.wait()
    t_gpu_done = time.perf_counter() - t0
    stop_evt.set()
    t_mon.join(timeout=3)
    t_g.join(timeout=5)
    peak_vram_mib = vram_state.get("peak_vram_mib", 0)
    print(
        f"==================== [stage1_plus_1b_fused] END rc={rc_gpu} wall={t_gpu_done:.2f}s "
        f"({t_gpu_done/60:.2f}m) peak_vram={peak_vram_mib} MiB ====================",
        flush=True,
    )
    if rc_gpu != 0:
        p_cpu.terminate()
        sys.exit(rc_gpu)

    print(f"[{args.run_id}] Waiting for overlapped slab_streamer tail to finish...", flush=True)
    rc_cpu = p_cpu.wait()
    t_all_done = time.perf_counter() - t0
    t_c.join(timeout=5)
    tail_s = t_all_done - t_gpu_done
    print(
        f"==================== [slab_streamer] END rc={rc_cpu} total_wall={t_all_done:.2f}s "
        f"exposed_tail={tail_s:.2f}s ====================",
        flush=True,
    )

    timings["stage1_plus_1b_fused"] = {
        "wall_sec": round(t_gpu_done, 3),
        "wall_min": round(t_gpu_done / 60.0, 3),
        "returncode": rc_gpu,
        "peak_vram_mib": peak_vram_mib,
        "log": str(s1_log),
    }
    timings["extract_fragments_stream_tail"] = {
        "wall_sec": round(max(0.0, tail_s), 3),
        "wall_min": round(max(0.0, tail_s) / 60.0, 3),
        "total_overlap_sec": round(t_all_done, 3),
        "returncode": rc_cpu,
        "peak_vram_mib": 0,
        "log": str(st_log),
    }
    timings_path.write_text(json.dumps(timings, indent=2))
    if rc_cpu != 0:
        sys.exit(rc_cpu)

    # Verify 100% cube extraction before deleting disposable embed_aff.zarr
    em_p = root / "extract/extract_manifest.json"
    em = json.loads(em_p.read_text())
    n_tot = int(em["summary"]["n_cubes_total"])
    n_done = int(em["summary"].get("n_cubes_completed", len(em.get("cubes", []))))
    assert n_done == n_tot and n_tot > 0, f"Extract incomplete: {n_done}/{n_tot}"
    aff_dir = root / "embed_aff.zarr"
    if aff_dir.exists() and not args.keep_embed_aff:
        print(
            f"[{args.run_id}] Verified {n_done}/{n_tot} cubes extracted -> "
            f"deleting disposable {aff_dir} (keeping stage1.zarr!)",
            flush=True,
        )
        shutil.rmtree(aff_dir)
        assert (root / "stage1.zarr/.zgroup").exists(), "stage1.zarr missing!"


def _parse_face_cache_hit_rate(root: Path) -> dict | None:
    log_p = root / "score_seams_embed.log"
    if not log_p.exists():
        return None
    text = log_p.read_text(errors="replace")
    m = re.search(r"hit[s]?[=:\s]+(\d+)\s*/\s*(\d+)\s*\(([0-9.]+)%\)", text, re.IGNORECASE)
    if m:
        return {
            "hits": int(m.group(1)),
            "total": int(m.group(2)),
            "hit_rate_pct": float(m.group(3)),
        }
    return None


def build_summary(root: Path, timings: dict, args, bbox_ints: list[int]):
    import numpy as np

    ext_m = json.loads((root / "extract/extract_manifest.json").read_text())
    st_m = json.loads((root / "stitch/feuilles_manifest.json").read_text())
    exp_m = json.loads((root / "export/export_manifest.json").read_text())
    vf = json.loads((root / "export/verify_tifxyz.json").read_text())
    si = json.loads((root / "export/studio/studio_index.json").read_text())
    ft_p = root / "fused_timing.json"
    fused_t = json.loads(ft_p.read_text()) if ft_p.exists() else {}

    fs = exp_m["feuilles"]
    ratios = [f["mesh_area_mm2"] / max(f["area_mm2"], 1e-6) for f in fs]
    mm2_cube = [f["mesh_area_mm2"] / max(f["n_cubes"], 1) for f in fs]
    vf_res = vf["results"]
    vf_ok = sum(1 for r in vf_res if r["ok"])
    vf_folds = [r["stats"].get("quad_fold_frac", 0.0) for r in vf_res]

    sf_dict = si["feuilles"]
    exp_by_name = {f["name"]: f for f in fs}
    ink05_tot = 0.0
    ink03_tot = 0.0
    scored_area_tot = 0.0
    top_ink = []
    for name, sv in sf_dict.items():
        ef = exp_by_name.get(name, {})
        ma = float(ef.get("mesh_area_mm2", 0.0))
        i05 = float(sv.get("ink_area_mm2_gt05", 0.0))
        i03 = float(sv.get("ink_area_mm2_gt03", 0.0))
        ink05_tot += i05
        ink03_tot += i03
        scored_area_tot += ma
        top_ink.append({
            "name": name,
            "n_cubes": ef.get("n_cubes"),
            "mesh_area_mm2": round(ma, 2),
            "purity": round(ma / max(ef.get("area_mm2", 1e-6), 1e-6), 4),
            "ink_mm2_gt05": round(i05, 2),
            "ink_mm2_gt03": round(i03, 2),
            "ink_density_pct_gt05": round(100.0 * i05 / ma, 2) if ma > 0 else 0.0,
            "p99_prob": sv.get("p99_prob"),
            "max_prob": sv.get("max_prob"),
        })
    top_ink.sort(key=lambda r: r["ink_mm2_gt05"], reverse=True)

    st_fs = st_m["feuilles"]
    areas_all = np.array([f["area_mm2"] for f in st_fs], dtype=np.float64)
    z_mins = [f["bbox_xyz_min"][2] for f in st_fs[:len(fs)] if "bbox_xyz_min" in f]
    z_maxs = [f["bbox_xyz_max"][2] for f in st_fs[:len(fs)] if "bbox_xyz_max" in f]

    ss = st_m["summary"]
    n_recip = int(ss["n_reciprocal_edges"])
    n_dropped_uf = (
        int(ss["n_rejected_same_cube_stack"])
        + int(ss["n_rejected_face_contradiction"])
        + int(ss["n_rejected_partner_conflict"])
    )
    total_wall_sec = sum(v["wall_sec"] for v in timings.values())

    summary = {
        "run_id": args.run_id,
        "phase": "Full-Height, Full-Width PHerc1545 Baseline v2 Production Run",
        "scroll": "PHerc1545",
        "volume_id": "20250821151648",
        "ct_l0_url": CT_1545,
        "vol_shape_zyx": list(VOL_SHAPE_ZYX),
        "bbox_zyx": bbox_ints,
        "voxel_size_um": 9.362,
        "checkpoint": args.checkpoint,
        "config": vars(args),
        "timings": timings,
        "fused_timing": fused_t,
        "face_embed_cache_stats": _parse_face_cache_hit_rate(root),
        "total_wall_sec": round(total_wall_sec, 2),
        "total_wall_min": round(total_wall_sec / 60.0, 2),
        "total_wall_hr": round(total_wall_sec / 3600.0, 3),
        "stage1_zarr_preserved": (root / "stage1.zarr/.zgroup").exists(),
        "embed_aff_deleted": not (root / "embed_aff.zarr").exists(),
        "quality_metrics": {
            "n_cubes_total": ext_m["summary"]["n_cubes_total"],
            "n_cubes_nonempty": ext_m["summary"]["n_cubes_nonempty"],
            "n_fragments_extracted": ext_m["summary"]["n_fragments_total"],
            "aff_boost_param": ext_m["params"].get("aff_boost"),
            "micro_crack_bridge_param": ext_m["params"].get("micro_crack_bridge"),
            "n_feuilles_stitched": ss["n_feuilles"],
            "n_feuilles_ge20": int((areas_all >= 20.0).sum()),
            "n_feuilles_ge50": int((areas_all >= 50.0).sum()),
            "area_ge20_cm2": round(float(areas_all[areas_all >= 20.0].sum()) / 100.0, 2),
            "area_ge50_cm2": round(float(areas_all[areas_all >= 50.0].sum()) / 100.0, 2),
            "n_feuilles_exported": len(fs),
            "exported_z_span": [round(min(z_mins), 1), round(max(z_maxs), 1)] if z_mins else None,
            "verify_tifxyz": {
                "vol_shape_zyx": vf["vol_shape_zyx"],
                "n_ok": vf_ok,
                "n_checked": len(vf_res),
                "pass_rate_pct": round(100.0 * vf_ok / max(len(vf_res), 1), 2),
                "quad_fold_frac_median": round(float(np.median(vf_folds)), 5) if vf_folds else 0.0,
                "quad_fold_frac_max": round(float(np.max(vf_folds)), 5) if vf_folds else 0.0,
                "n_failed": len(vf_res) - vf_ok,
            },
            "mesh_frag_purity": {
                "top30_median": round(float(np.median(ratios[:30])), 4) if ratios else 0.0,
                "top100_median": round(float(np.median(ratios[:100])), 4) if ratios else 0.0,
                "all_median": round(float(np.median(ratios)), 4) if ratios else 0.0,
                "top100_below_085": sum(1 for r in ratios[:100] if r < 0.85),
                "all_below_085": sum(1 for r in ratios if r < 0.85),
            },
            "area": {
                "total_stitched_all_cm2": round(float(ss["total_area_cm2"]), 2),
                "exported_mesh_cm2": round(sum(f["mesh_area_mm2"] for f in fs) / 100.0, 2),
                "exported_frag_cm2": round(sum(f["area_mm2"] for f in fs) / 100.0, 2),
                "top1_mesh_mm2": round(fs[0]["mesh_area_mm2"], 2) if fs else 0.0,
                "top1_cubes": fs[0]["n_cubes"] if fs else 0,
                "mm2_per_cube_mesh_top50_median": round(float(np.median(mm2_cube[:50])), 2) if mm2_cube else 0.0,
                "mm2_per_cube_mesh_all_median": round(float(np.median(mm2_cube)), 2) if mm2_cube else 0.0,
            },
            "cube_face_stitches": {
                "n_faces_evaluated": int(ss["n_faces_evaluated"]),
                "n_embed_scored": int(ss["n_embed_scored"]),
                "n_embed_rejected": int(ss["n_embed_rejected"]),
                "n_embed_boosted": int(ss["n_embed_boosted"]),
                "n_reciprocal_edges": n_recip,
                "n_one_to_many_edges": int(ss.get("n_one_to_many_edges", 0)),
                "n_accepted_total": int(ss["n_accepted_tree_edges"]) + int(ss["n_loop_closure_edges"]),
                "n_dropped_uf_total": n_dropped_uf,
                "dropped_uf_rate_pct": round(100.0 * n_dropped_uf / max(n_recip, 1), 2),
            },
            "studio_ink": {
                "n_feuilles_scored": int(si["n_scored"]),
                "n_feuilles_exported": len(fs),
                "coverage_pct": round(100.0 * int(si["n_scored"]) / max(len(fs), 1), 2),
                "scored_mesh_area_cm2_total": round(scored_area_tot / 100.0, 2),
                "ink_area_mm2_gt05_total": round(ink05_tot, 2),
                "ink_area_cm2_gt05_total": round(ink05_tot / 100.0, 2),
                "ink_area_mm2_gt03_total": round(ink03_tot, 2),
                "ink_area_cm2_gt03_total": round(ink03_tot / 100.0, 2),
                "ink_density_pct_gt05_area_weighted": round(100.0 * ink05_tot / max(scored_area_tot, 1e-6), 2),
                "ink_density_pct_gt03_area_weighted": round(100.0 * ink03_tot / max(scored_area_tot, 1e-6), 2),
                "sheets_with_ink_gt05_ge10mm2": sum(1 for r in top_ink if r["ink_mm2_gt05"] >= 10.0),
                "sheets_with_ink_gt05_ge50mm2": sum(1 for r in top_ink if r["ink_mm2_gt05"] >= 50.0),
                "top20_by_ink_mm2": top_ink[:20],
            },
        },
    }
    out_p = root / args.summary_name
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_p}", flush=True)
    assert int(si["n_scored"]) == len(fs), f"Studio Ink coverage mismatch: {si.get('n_scored')} != {len(fs)}"
    assert (root / "stage1.zarr/.zgroup").exists(), "stage1.zarr missing!"
    print("100% STUDIO INK COVERAGE & STAGE1.ZARR PRESERVATION VERIFIED!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(DEFAULT_ROOT))
    ap.add_argument("--run-id", default="pherc1545_v2")
    ap.add_argument("--summary-name", default="pherc1545_v2_summary.json")
    ap.add_argument("--bbox", type=int, nargs=6, default=DEFAULT_BBOX)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--infer-batch-size", type=int, default=24)
    ap.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    ap.add_argument("--tta", default="none")
    ap.add_argument("--tta-z-min", type=int, default=-1)
    ap.add_argument("--face-cache-half-width", type=int, default=16)
    ap.add_argument("--face-cache-band-thr", type=float, default=0.35)
    ap.add_argument("--stream-jobs", type=int, default=28)
    ap.add_argument("--stitch-jobs", type=int, default=48)
    ap.add_argument("--export-jobs", type=int, default=32)
    ap.add_argument("--micro-crack-bridge", action="store_true")
    ap.add_argument("--band-thr", type=float, default=0.50)
    ap.add_argument("--band-thr-low", type=float, default=0.35)
    ap.add_argument("--min-voxels", type=int, default=600)
    ap.add_argument("--aff-min-cc", type=float, default=0.55)
    ap.add_argument("--aff-min-sp", type=float, default=0.65)
    ap.add_argument("--v33-stitch", action="store_true")
    ap.add_argument("--rescue-embed-dist", type=float, default=0.70)
    ap.add_argument("--v32-remesh", action="store_true")
    ap.add_argument("--max-feuilles", type=int, default=2400)
    ap.add_argument("--min-area-mm2", type=float, default=40.0)
    ap.add_argument("--dump-min-feuille-area-mm2", type=float, default=0.0)
    ap.add_argument("--n-unwraps", type=int, default=0)
    ap.add_argument("--studio-batch-size", type=int, default=32)
    ap.add_argument("--sign-mode", default="both", choices=("both", "auto", "pos", "neg"))
    ap.add_argument("--keep-embed-aff", action="store_true")
    ap.add_argument("--skip-completed", action="store_true")
    args = ap.parse_args()

    bbox_ints = [int(v) for v in args.bbox]
    assert all(v % 2 == 0 for v in bbox_ints), f"BBox must be even-aligned for 2-vx embed_aff: {bbox_ints}"
    assert 0 <= bbox_ints[0] < bbox_ints[1] <= VOL_SHAPE_ZYX[0]
    assert 0 <= bbox_ints[2] < bbox_ints[3] <= VOL_SHAPE_ZYX[1]
    assert 0 <= bbox_ints[4] < bbox_ints[5] <= VOL_SHAPE_ZYX[2]
    bbox_str = [str(v) for v in bbox_ints]

    root = Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    Path(INDUCTOR_CACHE).mkdir(parents=True, exist_ok=True)
    timings_path = root / "stage_timings.json"
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}

    stream_script = root / "run_stream_extract_1545.py"
    if not stream_script.exists():
        stream_script = Path(__file__).resolve().parent / "run_stream_extract_1545.py"
    assert stream_script.exists(), f"Missing stream extract script: {stream_script}"

    GPU_ENV = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_CACHE_DIR": INDUCTOR_CACHE,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    CPU_ENV = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    def should_run(name: str) -> bool:
        return not (args.skip_completed and name in timings and timings[name].get("returncode") == 0)

    # 1+2. Overlapped Stage 1+1B Fused (GPU) || SlabExtractStreamer (28w CPU, aff_boost=2.0, H3)
    if should_run("stage1_plus_1b_fused") or should_run("extract_fragments_stream_tail"):
        run_overlapped_stage1_and_extract(
            root, timings_path, timings, args, bbox_str, stream_script, GPU_ENV, CPU_ENV
        )

    # 3. Stitch Pass 1 (dump 100% candidate seams with --v33-stitch)
    if should_run("stitch_raccords_pass1"):
        st1_cmd = [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/stitch_raccords.py",
            "--extract-dir", str(root / "extract"),
            "--out", str(root / "stitch_pass1"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--dump-candidates", str(root / "seam_candidates.json"),
            "--dump-min-feuille-area-mm2", str(args.dump_min_feuille_area_mm2),
            "--jobs", str(args.stitch_jobs),
        ]
        if args.v33_stitch:
            st1_cmd.append("--v33-stitch")
        run_stage(root, timings_path, timings, "stitch_raccords_pass1", st1_cmd, CPU_ENV, use_gpu=False)

    # 4. Seam Oracle with CPU face_embed_cache (~95% hit, ~5% GPU fallback)
    if should_run("score_seams_embed"):
        run_stage(
            root, timings_path, timings, "score_seams_embed",
            [
                PY, "/home/ubuntu/qual-reverse-eng/stage1b_embed/score_seams_embed.py",
                "--candidates", str(root / "seam_candidates.json"),
                "--surface-model-checkpoint", args.checkpoint,
                "--face-embed-cache", str(root / "face_embed_cache"),
                "--output", str(root / "seam_embed_scores.json"),
                "--scan-url", CT_1545,
                "--channels-last-3d",
                "--batch-size", str(args.infer_batch_size),
                "--workers", "32",
                "--max-cache-gb", "32",
                "--checkpoint-every", "5000",
                "--compile",
                "--resume",
            ],
            GPU_ENV, use_gpu=True,
        )

    # 5. Final Stitch Pass 2 (--v33-stitch --rescue-embed-dist 0.70)
    if should_run("stitch_raccords"):
        st2_cmd = [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/stitch_raccords.py",
            "--extract-dir", str(root / "extract"),
            "--out", str(root / "stitch"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--embed-seams", str(root / "seam_embed_scores.json"),
            "--max-embed-dist", "1.8",
            "--boost-embed-dist", "0.8",
            "--rescue-embed-dist", str(args.rescue_embed_dist),
            "--jobs", str(args.stitch_jobs),
        ]
        if args.v33_stitch:
            st2_cmd.append("--v33-stitch")
        else:
            st2_cmd.append("--v32-stitch")
        run_stage(root, timings_path, timings, "stitch_raccords", st2_cmd, CPU_ENV, use_gpu=False)

    # 6. Export & Render (--v32-remesh, step=10 vx, max_feuilles=2400, min_area_mm2=40.0)
    if should_run("export_and_render"):
        ex_cmd = [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/export_and_render.py",
            "--stitch-dir", str(root / "stitch"),
            "--out", str(root / "export"),
            "--pred", str(root / "stage1.zarr"),
            "--max-hole-cells", "64",
            "--grid-step", "10.0",
            "--max-feuilles", str(args.max_feuilles),
            "--min-area-mm2", str(args.min_area_mm2),
            "--n-unwraps", str(args.n_unwraps),
            "--jobs", str(args.export_jobs),
            "--ct-url", CT_1545,
        ]
        if args.v32_remesh:
            ex_cmd.append("--v32-remesh")
        run_stage(root, timings_path, timings, "export_and_render", ex_cmd, CPU_ENV, use_gpu=False)

    # 7. verify_tifxyz (exact PHerc1545 dims 20961x7506x7506)
    if should_run("verify_tifxyz"):
        verify_script = root / "run_verify_tifxyz.py"
        verify_script.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            'sys.path.insert(0, "/home/ubuntu/qual-reverse-eng/stage2_stitch")\n'
            "from verify_tifxyz import verify_one_tifxyz\n"
            f'target = Path("{root}/export/tifxyz")\n'
            'dirs = sorted(p for p in target.glob("*.tifxyz") if p.is_dir())\n'
            f"results = [verify_one_tifxyz(d, vol_shape_zyx={VOL_SHAPE_ZYX!r}, check_bounds=True) for d in dirs]\n"
            'n_ok = sum(1 for r in results if r["ok"])\n'
            "all_ok = (n_ok == len(results))\n"
            f'out = {{"scroll": "PHerc1545", "vol_shape_zyx": {list(VOL_SHAPE_ZYX)!r}, "n_checked": len(results), "n_ok": n_ok, "all_ok": all_ok, "results": results}}\n'
            f'Path("{root}/export/verify_tifxyz.json").write_text(json.dumps(out, indent=2))\n'
            'print(f"VERIFY_TIFXYZ: {n_ok}/{len(results)} PASS (all_ok={all_ok})")\n'
        )
        run_stage(root, timings_path, timings, "verify_tifxyz", [PY, str(verify_script)], CPU_ENV, use_gpu=False, allow_fail=True)

    # 8. Fast Studio Ink on 100% of ALL exported sheets (--sign-mode both, 1.0 vx/px)
    if should_run("studio_infer"):
        run_stage(
            root, timings_path, timings, "studio_infer",
            [
                PY, "/home/ubuntu/qual-reverse-eng/fast_refit/fast_studio.py",
                "--export-dir", str(root / "export"),
                "--ct-url", CT_1545,
                "--checkpoint", STUDIO_CKPT,
                "--fli-repo", FLI_REPO,
                "--batch-size", str(args.studio_batch_size),
                "--max-feuilles", "999999",
                "--min-area-mm2", "0.0",
                "--sign-mode", args.sign_mode,
                "--fetch-workers", "32",
                "--inductor-cache-dir", INDUCTOR_CACHE,
            ],
            GPU_ENV, use_gpu=True,
        )

    # 9. Build final Baseline v2 summary & assert 100% Studio Ink coverage
    build_summary(root, timings, args, bbox_ints)


if __name__ == "__main__":
    main()
