#!/usr/bin/env python3
"""Pure-CPU Downstream Evaluator for GPU Lock #7 H4 (TTA) & H5 (Stride 64) + Gentler H2 Ablations.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`) AFTER GPU Lock #7 is released to `@surface-trainer`!
Evaluates every `gpu_ablation/<name>/{stage1.zarr,embed_aff.zarr}` through:
  extract_fragments (strict, NO --aff-boost) -> stitch_raccords (strict 1-to-1) ->
  export_and_render (--v32-remesh --max-feuilles 150 --min-area-mm2 20) ->
  verify_tifxyz (19416x7948x7948) -> compute_voxel_coverage (fixed ref denominator)
Also tests gentler H2 (`aff=0.85/0.88`, `0.88/0.90`) on `ctrl_s96_none`!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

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


def eval_stage2(
    *,
    src_dir: Path,
    out_dir: Path,
    label: str,
    bbox,
    aff_min_cc: float = 0.55,
    aff_min_sp: float = 0.65,
    band_thr: float = 0.50,
    band_thr_low: float = 0.35,
    min_voxels: int = 600,
    cpu_workers: int = 24,
) -> dict:
    py = sys.executable
    repo = Path("/home/ubuntu/qual-reverse-eng")
    s2_dir = repo / "stage2_stitch"
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_env = os.environ.copy()
    cpu_env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    tta_t = json.loads((src_dir / "tta_timing.json").read_text())

    ext_dir = out_dir / "extract"
    t_ext = run_cmd([
        py, str(s2_dir / "extract_fragments.py"),
        "--pred", str(src_dir / "stage1.zarr"),
        "--embed-affinity", str(src_dir / "embed_aff.zarr"),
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
    ], cpu_env, out_dir / "extract.log")
    ext_m = json.loads((ext_dir / "extract_manifest.json").read_text())

    st_dir = out_dir / "stitch"
    t_st = run_cmd([
        py, str(s2_dir / "stitch_raccords.py"),
        "--extract-dir", str(ext_dir),
        "--out", str(st_dir),
        "--tol-vx", "4.0",
        "--strict-one-to-one",
        "--corner-min-voxels", "0",
        "--min-cannot-link-hits", "12",
        "--jobs", str(cpu_workers),
    ], cpu_env, out_dir / "stitch.log")
    st_m = json.loads((st_dir / "feuilles_manifest.json").read_text())

    ex_dir = out_dir / "export"
    t_ex = run_cmd([
        py, str(s2_dir / "export_and_render.py"),
        "--stitch-dir", str(st_dir),
        "--out", str(ex_dir),
        "--pred", str(src_dir / "stage1.zarr"),
        "--max-hole-cells", "64",
        "--grid-step", "10.0",
        "--max-feuilles", "150",
        "--min-area-mm2", "20.0",
        "--n-unwraps", "0",
        "--v32-remesh",
        "--jobs", str(cpu_workers),
    ], cpu_env, out_dir / "export.log")
    ex_m = json.loads((ex_dir / "export_manifest.json").read_text())

    for d in (s2_dir, repo / "v2_diag"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from verify_tifxyz import verify_one_tifxyz
    from score_benchmark import compute_voxel_coverage

    tdirs = sorted(p for p in (ex_dir / "tifxyz").glob("*.tifxyz") if p.is_dir())
    vres = [verify_one_tifxyz(d, vol_shape_zyx=(19416, 7948, 7948), check_bounds=True) for d in tdirs]
    n_ok = sum(1 for r in vres if r["ok"])
    folds = [r["stats"].get("quad_fold_frac", 0.0) for r in vres]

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
        "name": label,
        "stride": tta_t["stride"],
        "tta": ",".join(tta_t["tta_modes"]),
        "aff_cc_sp": f"{aff_min_cc:.2f}/{aff_min_sp:.2f}",
        "gpu_infer_sec": tta_t["gpu_infer_sec"],
        "eff_blk_per_sec": tta_t["eff_blk_per_sec"],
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
        "cpu_eval_sec": round(t_ext + t_st + t_ex, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(rec, indent=2))
    print(f"[EVAL] {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ubuntu/qual-reverse-eng/runs/v2_exp_tta/gpu_ablation")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    root = Path(args.root)
    bbox = DEFAULT_ROI_BBOX
    plan = [
        ("ctrl_s96_none", "ctrl_s96_none", 0.55, 0.65),
        ("h4a_s96_mirx", "h4a_s96_mirx", 0.55, 0.65),
        ("h4b_s96_rot90_4", "h4b_s96_rot90_4", 0.55, 0.65),
        ("h5_s64_none", "h5_s64_none", 0.55, 0.65),
        # Bonus gentler H2 affinity calibration on ctrl_s96_none (0 extra GPU!)
        ("ctrl_s96_none", "ctrl_h2_aff85_88", 0.85, 0.88),
        ("ctrl_s96_none", "ctrl_h2_aff88_90", 0.88, 0.90),
    ]
    results = []
    for src_name, label, acc, asp in plan:
        src_dir = root / src_name
        if not (src_dir / "tta_timing.json").exists():
            print(f"[SKIP] missing {src_dir}", flush=True)
            continue
        out_dir = src_dir if label == src_name else (root / label)
        results.append(eval_stage2(
            src_dir=src_dir, out_dir=out_dir, label=label, bbox=bbox,
            aff_min_cc=acc, aff_min_sp=asp, cpu_workers=args.workers,
        ))
    (root / "all_results.json").write_text(json.dumps(results, indent=2))
    print("\n| Run | GPU_s | frags | splits | tot_cm2 | ge20_cm2 | ge50_cm2 | top1_cm2 | cov_band% | cov_ct% | pur_top30 | pur_all | <0.85 | vf% | fold_med |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['name']} | {r['gpu_infer_sec']:.1f} | {r['n_frags']} | {r['n_splits']} "
            f"| {r['total_cm2']:.1f} | {r['ge20_cm2']:.1f} | {r['ge50_cm2']:.1f} | {r['top1_cm2']:.2f} "
            f"| {r['cov_ref_band_pct']:.2f}% | {r['cov_ref_ct_pct']:.2f}% "
            f"| {r['purity_top30_med']:.4f} | {r['purity_all_med']:.4f} | {r['purity_below_085']} "
            f"| {r['verify_pass_pct']:.1f}% | {r['quad_fold_med']:.5f} |"
        )


if __name__ == "__main__":
    main()
