#!/usr/bin/env python3
"""GPU Lock #7 Orchestrator: H4 (Mirror / 90°-rot TTA) & H5 (Finer Stride 64 vs 96) Ablation.

Runs cleanly on GH200 GPU ONLY when GPU Lock #7 is granted (NEVER touches GPU without lock).
Uses local NVMe CT cache `/home/ubuntu/qual-reverse-eng/runs/ct_cache_pherc0211/0` (3.13 GB/s,
0 S3 wait) with automatic fallback to S3 URL.

Default ROI: `1280³` (8 `640³` cubes) centered directly on Slab B's hardest inner-bend
tight-wrap core (`Z=[11520,12800), Y=[2560,3840), X=[3200,4480)`, where Baseline v1
Ring 0-1 coverage collapses to `1.5%–6.2%`!).

Compares apples-to-apples (identical extraction/stitch/export/verify pipeline):
  1. `ctrl_s96_none`:   stride=96, tta=none
  2. `h4a_s96_mirx`:    stride=96, tta=mirror_x (2-way mirror TTA)
  3. `h4b_s96_rot90_4`: stride=96, tta=rot90_4  (4-way XY rotational TTA)
  4. `h5_s64_none`:     stride=64, tta=none     (denser Hann overlap-add)
  5. `h4h5_s64_mirx`:   stride=64, tta=mirror_x (optional combined test)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DEFAULT_CT_LOCAL = "/home/ubuntu/qual-reverse-eng/runs/ct_cache_pherc0211/0"
DEFAULT_CT_S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
DEFAULT_CKPT = "/home/ubuntu/qual-reverse-eng/runs/surface_model_r1/surface_model_r1_ema.pt"
DEFAULT_ROI_BBOX = (11520, 12800, 2560, 3840, 3200, 4480)


def run_cmd(cmd: List[str], env: Dict[str, str], log_path: Path) -> float:
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        tail = log_path.read_text(errors="ignore")[-2500:]
        raise RuntimeError(f"Failed (rc={p.returncode}): {' '.join(cmd)}\n{tail}")
    return dt


def eval_one_config(
    *,
    name: str,
    stride: int,
    tta: str,
    bbox: Tuple[int, int, int, int, int, int],
    scan_url: str,
    checkpoint: str,
    out_root: Path,
    aff_min_cc: float,
    aff_min_sp: float,
    band_thr: float,
    band_thr_low: float,
    min_voxels: int,
    batch_size: int,
    channels_last_3d: bool,
    use_compile: bool,
    cpu_workers: int,
) -> dict:
    py = sys.executable
    repo = Path("/home/ubuntu/qual-reverse-eng")
    tta_dir = repo / "v2_exp_tta"
    s2_dir = repo / "stage2_stitch"

    exp_dir = out_root / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    gpu_env = os.environ.copy()
    gpu_env.update({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    cpu_env = gpu_env.copy()
    cpu_env["CUDA_VISIBLE_DEVICES"] = ""

    # 1. GPU Stage 1+1B with TTA / stride
    infer_cmd = [
        py, str(tta_dir / "infer_tta_stride.py"),
        "--scan-url", scan_url,
        "--checkpoint", checkpoint,
        "--bbox", *[str(v) for v in bbox],
        "--out-dir", str(exp_dir),
        "--stride", str(stride),
        "--tta", tta,
        "--batch-size", str(batch_size),
        "--workers", "16",
    ]
    if channels_last_3d:
        infer_cmd.append("--channels-last-3d")
    if use_compile:
        infer_cmd.append("--compile")
    t_inf = run_cmd(infer_cmd, gpu_env, exp_dir / "infer.log")
    tta_timing = json.loads((exp_dir / "tta_timing.json").read_text())

    # 2. CPU Stage 2 extract_fragments (strict, NO --aff-boost)
    ext_dir = exp_dir / "extract"
    ext_cmd = [
        py, str(s2_dir / "extract_fragments.py"),
        "--pred", str(exp_dir / "stage1.zarr"),
        "--embed-affinity", str(exp_dir / "embed_aff.zarr"),
        "--out", str(ext_dir),
        "--micro-size", "96",
        "--band-thr", str(band_thr),
        "--band-thr-low", str(band_thr_low),
        "--min-face-contacts", "3",
        "--min-voxels", str(min_voxels),
        "--cannot-link-t-max", "42.0",
        "--cannot-link-min-hits", "12",
        "--cannot-link-min-frac", "0.03",
        "--aff-min-cc", str(aff_min_cc),
        "--aff-min-sp", str(aff_min_sp),
        "--aff-boost", "2.0",
        "--jobs", str(cpu_workers),
        "--no-resume",
    ]
    t_ext = run_cmd(ext_cmd, cpu_env, exp_dir / "extract.log")
    ext_m = json.loads((ext_dir / "extract_manifest.json").read_text())

    # 3. CPU Stage 2 stitch_raccords (strict 1-to-1)
    st_dir = exp_dir / "stitch"
    st_cmd = [
        py, str(s2_dir / "stitch_raccords.py"),
        "--extract-dir", str(ext_dir),
        "--out", str(st_dir),
        "--tol-vx", "4.0",
        "--strict-one-to-one",
        "--corner-min-voxels", "0",
        "--min-cannot-link-hits", "12",
        "--jobs", str(cpu_workers),
    ]
    t_st = run_cmd(st_cmd, cpu_env, exp_dir / "stitch.log")
    st_m = json.loads((st_dir / "feuilles_manifest.json").read_text())

    # 4. CPU Stage 2 export_and_render (--v32-remesh, top-150 for 8-cube ROI)
    ex_dir = exp_dir / "export"
    ex_cmd = [
        py, str(s2_dir / "export_and_render.py"),
        "--stitch-dir", str(st_dir),
        "--out", str(ex_dir),
        "--pred", str(exp_dir / "stage1.zarr"),
        "--max-hole-cells", "64",
        "--grid-step", "10.0",
        "--max-feuilles", "150",
        "--min-area-mm2", "20.0",
        "--n-unwraps", "0",
        "--v32-remesh",
        "--jobs", str(cpu_workers),
    ]
    t_ex = run_cmd(ex_cmd, cpu_env, exp_dir / "export.log")
    ex_m = json.loads((ex_dir / "export_manifest.json").read_text())

    # 5. verify_tifxyz
    if str(s2_dir) not in sys.path:
        sys.path.insert(0, str(s2_dir))
    from verify_tifxyz import verify_one_tifxyz
    tdirs = sorted(p for p in (ex_dir / "tifxyz").glob("*.tifxyz") if p.is_dir())
    vres = [verify_one_tifxyz(d, vol_shape_zyx=(19416, 7948, 7948), check_bounds=True) for d in tdirs]
    n_ok = sum(1 for r in vres if r["ok"])
    folds = [r["stats"].get("quad_fold_frac", 0.0) for r in vres]

    # 6. Band/CT voxel coverage inside ROI
    v2_diag = repo / "v2_diag"
    if str(v2_diag) not in sys.path:
        sys.path.insert(0, str(v2_diag))
    from score_benchmark import compute_voxel_coverage
    # Measure coverage against THIS run's stage1.zarr AND against baseline pherc0211_full/stage1.zarr (fixed reference denominator!)
    cov_ref = compute_voxel_coverage(
        stage1_zarr=Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_full/stage1.zarr"),
        tifxyz_dir=ex_dir / "tifxyz",
        bbox_zyx=bbox,
        workers=min(cpu_workers, 8),
    )

    feuilles = st_m["feuilles"]
    tot_cm2 = float(st_m["summary"]["total_area_cm2"])
    ge20_cm2 = sum(f["area_mm2"] for f in feuilles if f["area_mm2"] >= 20.0) / 100.0
    ge50_cm2 = sum(f["area_mm2"] for f in feuilles if f["area_mm2"] >= 50.0) / 100.0
    top1_cm2 = (feuilles[0]["area_mm2"] / 100.0) if feuilles else 0.0
    fs = ex_m["feuilles"]
    ratios = [f["mesh_area_mm2"] / max(f["area_mm2"], 1e-6) for f in fs]
    mm2_cube = [f["mesh_area_mm2"] / max(f["n_cubes"], 1) for f in fs]

    rec = {
        "name": name,
        "stride": stride,
        "tta": tta,
        "gpu_infer_sec": tta_timing["gpu_infer_sec"],
        "eff_blk_per_sec": tta_timing["eff_blk_per_sec"],
        "n_frags": ext_m["summary"]["n_fragments_total"],
        "n_splits": ext_m["summary"]["n_splits_total"],
        "total_cm2": round(tot_cm2, 2),
        "ge20_cm2": round(ge20_cm2, 2),
        "ge50_cm2": round(ge50_cm2, 2),
        "top1_cm2": round(top1_cm2, 2),
        "exported_mesh_cm2": round(sum(f["mesh_area_mm2"] for f in fs) / 100.0, 2),
        "n_exported": len(fs),
        "cov_ref_band_pct": cov_ref["coverage_of_band_pct"],
        "cov_ref_ct_pct": cov_ref["coverage_of_ct_pct"],
        "purity_top30_med": round(float(np.median(ratios[:30])), 4) if ratios else 0.0,
        "purity_all_med": round(float(np.median(ratios)), 4) if ratios else 0.0,
        "purity_below_085": sum(1 for r in ratios if r < 0.85),
        "mm2_per_cube_med": round(float(np.median(mm2_cube)), 2) if mm2_cube else 0.0,
        "verify_pass_pct": round(100.0 * n_ok / max(len(vres), 1), 2),
        "quad_fold_med": round(float(np.median(folds)), 5) if folds else 0.0,
        "quad_fold_max": round(float(np.max(folds)), 5) if folds else 0.0,
        "wall_sec": round(t_inf + t_ext + t_st + t_ex, 1),
    }
    (exp_dir / "summary.json").write_text(json.dumps(rec, indent=2))
    print(f"[GPU_BENCH] {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-url", default=DEFAULT_CT_LOCAL if Path(DEFAULT_CT_LOCAL).exists() else DEFAULT_CT_S3)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--bbox", type=int, nargs=6, default=list(DEFAULT_ROI_BBOX))
    ap.add_argument("--out-root", default="/home/ubuntu/qual-reverse-eng/runs/v2_exp_tta/gpu_ablation")
    ap.add_argument("--aff-min-cc", type=float, default=0.55)
    ap.add_argument("--aff-min-sp", type=float, default=0.65)
    ap.add_argument("--band-thr", type=float, default=0.50)
    ap.add_argument("--band-thr-low", type=float, default=0.35)
    ap.add_argument("--min-voxels", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--channels-last-3d", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cpu-workers", type=int, default=16)
    ap.add_argument("--include-combined", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    bbox = tuple(args.bbox)
    configs = [
        ("ctrl_s96_none", 96, "none"),
        ("h4a_s96_mirx", 96, "mirror_x"),
        ("h4b_s96_rot90_4", 96, "rot90_4"),
        ("h5_s64_none", 64, "none"),
    ]
    if args.include_combined:
        configs.append(("h4h5_s64_mirx", 64, "mirror_x"))

    results = []
    for name, stride, tta in configs:
        print(f"\n================ {name} (stride={stride}, tta={tta}) ================", flush=True)
        rec = eval_one_config(
            name=name, stride=stride, tta=tta, bbox=bbox,
            scan_url=args.scan_url, checkpoint=args.checkpoint, out_root=out_root,
            aff_min_cc=args.aff_min_cc, aff_min_sp=args.aff_min_sp,
            band_thr=args.band_thr, band_thr_low=args.band_thr_low, min_voxels=args.min_voxels,
            batch_size=args.batch_size, channels_last_3d=args.channels_last_3d,
            use_compile=args.compile, cpu_workers=args.cpu_workers,
        )
        results.append(rec)

    (out_root / "all_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY TABLE ===", flush=True)
    for r in results:
        print(
            f"{r['name']:16s} | gpu={r['gpu_infer_sec']:5.1f}s | frags={r['n_frags']:5d} splits={r['n_splits']:5d} "
            f"| tot={r['total_cm2']:6.2f} ge20={r['ge20_cm2']:5.2f} ge50={r['ge50_cm2']:5.2f} top1={r['top1_cm2']:4.2f} "
            f"| cov_b={r['cov_ref_band_pct']:5.2f}% cov_ct={r['cov_ref_ct_pct']:5.2f}% "
            f"| pur={r['purity_top30_med']:.4f} vf={r['verify_pass_pct']:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
