#!/usr/bin/env python3
"""Standalone Z-Slab CPU Benchmark Harness for Workstream A (H1 / H2 / H3) Ablations.

Runs strictly read-only on `pherc0211_full/{stage1.zarr,embed_aff.zarr,extract}` and
writes all experiment outputs under `runs/v2_exp_tta/<exp_name>/`.
Zero GPU usage (`CUDA_VISIBLE_DEVICES=""`), capped CPU workers (`--workers <= 12`),
and NEVER relaxes `--aff-boost` (hard-locked to 2.0).

Supports:
  1. Extracting ONLY the active cubes in a target list of `cz` slices (e.g. `cz=14,15`)
     with custom H1 (`band_thr`, `band_thr_low`, `min_voxels`) and H2 (`aff_min_cc`, `aff_min_sp`).
  2. Symlinking/copying Baseline v1's existing cubes for `--from-extract-dir` to run
     pure H3 micro-crack bridging sweeps in seconds!
  3. Running Stage 2 `stitch_raccords` (strict 1-to-1 geometric Pass 1, or optional
     `--embed-seams` + `--v32-stitch`), `export_and_render --v32-remesh`, and
     exact `verify_tifxyz` (`19416x7948x7948`).
  4. Emitting a standardized `scorecard.json` for apples-to-apples comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "stage2_stitch", Path("/home/ubuntu/qual-reverse-eng/stage2_stitch")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from io_utils import open_affinity_volume, open_prediction_volume, save_cube_fragments
from extract_fragments import _init_single_thread_blas, extract_cube_from_arrays
import stage2_accel as _cpp_accel
from micro_crack_bridge import bridge_cube_npz


_W_VOL = None
_W_AFF = None


def _get_vols(pred_path: str, aff_path: Optional[str]):
    global _W_VOL, _W_AFF
    if _W_VOL is None:
        _W_VOL = open_prediction_volume(pred_path)
    if aff_path and _W_AFF is None:
        _W_AFF = open_affinity_volume(aff_path)
    return _W_VOL, _W_AFF


def _extract_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    vol, aff_vol = _get_vols(job["pred_path"], job["aff_path"])
    cz, cy, cx = job["cube_id"]
    rz0, rz1, ry0, ry1, rx0, rx1 = job["read_bounds"]
    lz0, lz1, ly0, ly1, lx0, lx1 = job["core_local"]
    cpath = Path(job["cpath"])
    thr_u8 = int(round(job["band_thr"] * 255.0))

    band_u8 = vol.read_band_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
    if int(band_u8.max()) < thr_u8:
        cmeta = {
            "cube_id": [cz, cy, cx],
            "read_origin_zyx": [vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0],
            "core_bounds_zyx": [
                vol.z0 + lz0, vol.z0 + lz1,
                vol.y0 + ly0, vol.y0 + ly1,
                vol.x0 + lx0, vol.x0 + lx1,
            ],
            "halo": int(job["halo"]),
            "micro_size": int(job["micro_size"]),
            "voxel_um": float(vol.voxel_um),
            "n_ridge_voxels": 0,
            "n_micro_patches": 0,
            "n_fragments": 0,
            "n_splits": 0,
            "fragments": [],
            "cannot_link_pairs": [],
            "elapsed_s": 0.0,
        }
        save_cube_fragments(cpath, cmeta, {})
    else:
        nrm_i8 = vol.read_normal_subvolume(rz0, rz1, ry0, ry1, rx0, rx1)
        aff_kwargs: Dict[str, Any] = {}
        if aff_vol is not None:
            aff_u8, off_l0, start_2vx = aff_vol.read_for_l0_box(
                vol.z0 + rz0, vol.z0 + rz1,
                vol.y0 + ry0, vol.y0 + ry1,
                vol.x0 + rx0, vol.x0 + rx1,
            )
            aff_kwargs = {
                "aff_u8": aff_u8,
                "aff_lut_ch": aff_vol.lut_ch,
                "aff_lut_src": aff_vol.lut_src,
                "aff_off_l0_zyx": off_l0,
                "aff_start_2vx_zyx": start_2vx,
                "aff_min_cc": job["aff_min_cc"],
                "aff_min_sp": job["aff_min_sp"],
                "aff_boost": 2.0,  # Hard-locked: NEVER relax with --aff-boost!
            }
        cmeta, arrays = extract_cube_from_arrays(
            band_u8=band_u8,
            normal_i8=nrm_i8,
            cube_id=(cz, cy, cx),
            read_origin_zyx=(vol.z0 + rz0, vol.y0 + ry0, vol.x0 + rx0),
            core_bounds_zyx=(
                vol.z0 + lz0, vol.z0 + lz1,
                vol.y0 + ly0, vol.y0 + ly1,
                vol.x0 + lx0, vol.x0 + lx1,
            ),
            halo=job["halo"],
            voxel_um=vol.voxel_um,
            band_thr=job["band_thr"],
            band_thr_low=job["band_thr_low"],
            normal_angle_deg=job["normal_angle"],
            coplanar_thr=job["coplanar_thr"],
            micro_size=job["micro_size"],
            min_face_contacts=job["min_face_contacts"],
            min_voxels=job["min_voxels"],
            core_bin_size=2,
            strip_bin_size=2,
            cannot_link_t_max=42.0,
            cannot_link_min_hits=12,
            cannot_link_min_frac=0.03,
            rescue_orphans=True,
            n_threads=job["cpp_threads"],
            **aff_kwargs,
        )
        save_cube_fragments(cpath, cmeta, arrays)

    tot_area = sum(float(f["area_mm2"]) for f in cmeta.get("fragments", []))
    res_stack = sum(int(f.get("residual_self_stack_hits", 0)) for f in cmeta.get("fragments", []))
    return {
        "cube_id": [cz, cy, cx],
        "file": job["rel_file"],
        "n_fragments": int(cmeta["n_fragments"]),
        "n_splits": int(cmeta.get("n_splits", 0)),
        "area_mm2": round(tot_area, 3),
        "res_stack_hits": int(res_stack),
        "elapsed_s": float(cmeta.get("elapsed_s", 0.0)),
    }


def _bridge_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    global _W_AFF
    if _W_AFF is None:
        _W_AFF = open_affinity_volume(job["aff_path"])
    res = bridge_cube_npz(
        Path(job["in_npz"]),
        Path(job["out_npz"]),
        _W_AFF,
        max_gap_vx=job["max_gap_vx"],
        min_normal_dot=job["min_normal_dot"],
        max_coplanar_vx=job["max_coplanar_vx"],
        max_embed_dist=job["max_embed_dist"],
        min_step_aff=job["min_step_aff"],
        min_bridge_pairs=job["min_bridge_pairs"],
    )
    res["file"] = job["rel_file"]
    return res


def run_cmd(cmd: List[str], env: Dict[str, str], log_path: Path) -> float:
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8")[-2000:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return dt


def main() -> None:
    ap = argparse.ArgumentParser(description="Z-Slab CPU Benchmark Evaluator for Workstream A (H1/H2/H3).")
    ap.add_argument("--name", required=True, help="Experiment name")
    ap.add_argument("--slab", choices=("A", "B"), default=None, help="Locked benchmark slab A or B (auto-sets cz-list, bbox filter, max-feuilles=600, and runs score_benchmark.py)")
    ap.add_argument("--cz-list", default=None, help="Comma-separated cube Z indices, e.g. 14,15 (optional if --slab is set)")
    ap.add_argument("--base-run", default="/home/ubuntu/qual-reverse-eng/runs/pherc0211_full")
    ap.add_argument("--aff-path", default=None, help="Optional override for embed_aff.zarr path")
    ap.add_argument("--out-root", default="/home/ubuntu/qual-reverse-eng/runs/v2_exp_tta")
    ap.add_argument("--from-extract-dir", default=None, help="Reuse existing extracted cubes instead of re-extracting (e.g. baseline or H3-only)")
    ap.add_argument("--resume", action="store_true", help="Skip already-extracted cube .npz files")
    ap.add_argument("--band-thr", type=float, default=0.50)
    ap.add_argument("--band-thr-low", type=float, default=0.35)
    ap.add_argument("--min-voxels", type=int, default=600)
    ap.add_argument("--aff-min-cc", type=float, default=0.55)
    ap.add_argument("--aff-min-sp", type=float, default=0.65)
    ap.add_argument("--micro-size", type=int, default=96)
    ap.add_argument("--min-face-contacts", type=int, default=3)
    ap.add_argument("--normal-angle", type=float, default=18.0)
    ap.add_argument("--coplanar-thr", type=float, default=0.70)
    # H3 micro-crack bridging options
    ap.add_argument("--h3-bridge", action="store_true", help="Apply H3 intra-cube micro-crack bridging")
    ap.add_argument("--h3-max-gap", type=float, default=4.5)
    ap.add_argument("--h3-min-dot", type=float, default=0.96)
    ap.add_argument("--h3-max-cop", type=float, default=0.85)
    ap.add_argument("--h3-max-embed-dist", type=float, default=0.50)
    ap.add_argument("--h3-min-step-aff", type=float, default=0.88)
    ap.add_argument("--h3-min-pairs", type=int, default=6)
    # Stitch / Export options
    ap.add_argument("--embed-seams", default=None, help="Optional seam_embed_scores.json for v3.2 stitch")
    ap.add_argument("--v32-stitch", action="store_true")
    ap.add_argument("--max-feuilles", type=int, default=600)
    ap.add_argument("--min-area-mm2", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--extract-only", action="store_true", help="Stop right after extract/H3 and manifest (for fast release of embed_aff.zarr)")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    slab_bbox = None
    if args.slab:
        v2_diag_dir = Path("/home/ubuntu/qual-reverse-eng/v2_diag")
        if not v2_diag_dir.is_dir():
            v2_diag_dir = _THIS_DIR.parent / "v2_diag"
        if str(v2_diag_dir) not in sys.path:
            sys.path.insert(0, str(v2_diag_dir))
        from benchmark_suite import SLABS
        spec = SLABS[args.slab]
        slab_bbox = spec["bbox_zyx"]
        cz_set = set(range(spec["cube_z_range"][0], spec["cube_z_range"][1]))
    else:
        if not args.cz_list:
            raise ValueError("Provide either --slab A|B or --cz-list")
        cz_set = {int(x.strip()) for x in args.cz_list.split(",") if x.strip()}

    base_p = Path(args.base_run)
    pred_p = base_p / "stage1.zarr"
    aff_p = Path(args.aff_path) if args.aff_path else (base_p / "embed_aff.zarr")
    base_ext_manifest = json.loads((base_p / "extract/extract_manifest.json").read_text())

    out_dir = Path(args.out_root) / args.name
    ext_dir = out_dir / "extract"
    cubes_dir = ext_dir / "cubes"
    cubes_dir.mkdir(parents=True, exist_ok=True)

    cube_size = int(base_ext_manifest["cube_size"])
    # Identify active cubes in cz_set (and inside slab_bbox if --slab is set)
    target_cubes = []
    for c in base_ext_manifest["cubes"]:
        cz, cy, cx = [int(v) for v in c["cube_id"]]
        if cz not in cz_set or int(c["n_fragments"]) <= 0:
            continue
        if slab_bbox is not None:
            z0, z1, y0, y1, x0, x1 = slab_bbox
            if not (y0 <= cy * cube_size < y1 and x0 <= cx * cube_size < x1):
                continue
        target_cubes.append(c)
    print(f"[{args.name}] slab={args.slab} cz={sorted(cz_set)} -> {len(target_cubes)} active cubes (workers={args.workers})", flush=True)
    halo = int(base_ext_manifest["halo"])
    Z, Y, X = [int(v) for v in base_ext_manifest["shape_zyx"]]

    t_ext = 0.0
    t_h3 = 0.0
    cube_records: List[Dict[str, Any]] = []
    h3_merges_tot = 0
    h3_veto_tot = 0

    if args.from_extract_dir:
        src_ext = Path(args.from_extract_dir)
        if not args.h3_bridge:
            # Symlink directly for fast baseline slab evaluation
            for c in target_cubes:
                src_f = src_ext / c["file"]
                dst_f = ext_dir / c["file"]
                if not dst_f.exists():
                    os.symlink(src_f, dst_f)
                cube_records.append({
                    "cube_id": c["cube_id"],
                    "file": c["file"],
                    "n_fragments": c["n_fragments"],
                    "n_splits": c.get("n_splits", 0),
                    "elapsed_s": 0.0,
                })
        else:
            t0 = time.perf_counter()
            bjobs = [
                {
                    "in_npz": str(src_ext / c["file"]),
                    "out_npz": str(ext_dir / c["file"]),
                    "rel_file": c["file"],
                    "aff_path": str(aff_p),
                    "max_gap_vx": args.h3_max_gap,
                    "min_normal_dot": args.h3_min_dot,
                    "max_coplanar_vx": args.h3_max_cop,
                    "max_embed_dist": args.h3_max_embed_dist,
                    "min_step_aff": args.h3_min_step_aff,
                    "min_bridge_pairs": args.h3_min_pairs,
                }
                for c in target_cubes
            ]
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_single_thread_blas) as ex:
                for res in ex.map(_bridge_worker, bjobs):
                    h3_merges_tot += int(res["n_merges"])
                    h3_veto_tot += int(res["n_veto_stack"])
                    cube_records.append({
                        "cube_id": res["cube_id"],
                        "file": res["file"],
                        "n_fragments": int(res["n_out"]),
                        "n_splits": 0,
                        "elapsed_s": res["elapsed_s"],
                    })
            t_h3 = time.perf_counter() - t0
            print(f"[{args.name}] H3 bridge done in {t_h3:.1f}s: merges={h3_merges_tot}, stack_vetoes={h3_veto_tot}", flush=True)
    else:
        t0 = time.perf_counter()
        raw_dir = out_dir / ("extract_raw" if args.h3_bridge else "extract")
        (raw_dir / "cubes").mkdir(parents=True, exist_ok=True)
        raw_recs = []
        jobs = []
        for c in target_cubes:
            cz, cy, cx = [int(v) for v in c["cube_id"]]
            cpath = raw_dir / c["file"]
            if args.resume and cpath.exists():
                try:
                    with np.load(cpath, allow_pickle=False) as d:
                        cm = json.loads(str(d["meta_json"]))
                    raw_recs.append({
                        "cube_id": [cz, cy, cx],
                        "file": c["file"],
                        "n_fragments": int(cm["n_fragments"]),
                        "n_splits": int(cm.get("n_splits", 0)),
                        "elapsed_s": float(cm.get("elapsed_s", 0.0)),
                    })
                    continue
                except Exception:
                    pass
            lz0, lz1 = cz * cube_size, min((cz + 1) * cube_size, Z)
            ly0, ly1 = cy * cube_size, min((cy + 1) * cube_size, Y)
            lx0, lx1 = cx * cube_size, min((cx + 1) * cube_size, X)
            rz0, rz1 = max(0, lz0 - halo), min(Z, lz1 + halo)
            ry0, ry1 = max(0, ly0 - halo), min(Y, ly1 + halo)
            rx0, rx1 = max(0, lx0 - halo), min(X, lx1 + halo)
            jobs.append({
                "pred_path": str(pred_p),
                "aff_path": str(aff_p),
                "cube_id": (cz, cy, cx),
                "cpath": str(cpath),
                "rel_file": c["file"],
                "read_bounds": (rz0, rz1, ry0, ry1, rx0, rx1),
                "core_local": (lz0, lz1, ly0, ly1, lx0, lx1),
                "halo": halo,
                "band_thr": args.band_thr,
                "band_thr_low": args.band_thr_low,
                "normal_angle": args.normal_angle,
                "coplanar_thr": args.coplanar_thr,
                "micro_size": args.micro_size,
                "min_face_contacts": args.min_face_contacts,
                "min_voxels": args.min_voxels,
                "aff_min_cc": args.aff_min_cc,
                "aff_min_sp": args.aff_min_sp,
                "cpp_threads": 1,
            })
        if jobs:
            _cpp_accel.is_available()
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_single_thread_blas) as ex:
                for rec in ex.map(_extract_worker, jobs):
                    raw_recs.append(rec)
        t_ext = time.perf_counter() - t0
        print(
            f"[{args.name}] extract done in {t_ext:.1f}s: "
            f"frags={sum(r['n_fragments'] for r in raw_recs)}, "
            f"splits={sum(r['n_splits'] for r in raw_recs)}",
            flush=True,
        )
        if args.h3_bridge:
            t1 = time.perf_counter()
            bjobs = [
                {
                    "in_npz": str(raw_dir / r["file"]),
                    "out_npz": str(ext_dir / r["file"]),
                    "rel_file": r["file"],
                    "aff_path": str(aff_p),
                    "max_gap_vx": args.h3_max_gap,
                    "min_normal_dot": args.h3_min_dot,
                    "max_coplanar_vx": args.h3_max_cop,
                    "max_embed_dist": args.h3_max_embed_dist,
                    "min_step_aff": args.h3_min_step_aff,
                    "min_bridge_pairs": args.h3_min_pairs,
                }
                for r in raw_recs
            ]
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_single_thread_blas) as ex:
                for res in ex.map(_bridge_worker, bjobs):
                    h3_merges_tot += int(res["n_merges"])
                    h3_veto_tot += int(res["n_veto_stack"])
                    cube_records.append({
                        "cube_id": res["cube_id"],
                        "file": res["file"],
                        "n_fragments": int(res["n_out"]),
                        "n_splits": 0,
                        "elapsed_s": res["elapsed_s"],
                    })
            t_h3 = time.perf_counter() - t1
            print(f"[{args.name}] H3 bridge done in {t_h3:.1f}s: merges={h3_merges_tot}, stack_vetoes={h3_veto_tot}", flush=True)
        else:
            cube_records = raw_recs

    # Aggregate fragment-level stats from final ext_dir cubes
    total_frags = 0
    total_splits = 0
    total_res_stack = 0
    frag_areas: List[float] = []
    for rec in cube_records:
        with np.load(ext_dir / rec["file"], allow_pickle=False) as d:
            m = json.loads(str(d["meta_json"]))
        total_frags += int(m["n_fragments"])
        total_splits += int(m.get("n_splits", 0))
        for f in m["fragments"]:
            frag_areas.append(float(f["area_mm2"]))
            total_res_stack += int(f.get("residual_self_stack_hits", 0))

    cube_records.sort(key=lambda r: tuple(r["cube_id"]))
    ext_manifest = {
        "pred_path": str(pred_p),
        "scan_url": base_ext_manifest.get("scan_url"),
        "origin_zyx": base_ext_manifest["origin_zyx"],
        "shape_zyx": base_ext_manifest["shape_zyx"],
        "voxel_um": float(base_ext_manifest["voxel_um"]),
        "cube_size": cube_size,
        "halo": halo,
        "micro_size": int(args.micro_size),
        "phase_zyx": base_ext_manifest.get("phase_zyx", [0, 0, 0]),
        "grid_shape_zyx": base_ext_manifest["grid_shape_zyx"],
        "params": vars(args),
        "summary": {
            "n_cubes_total": len(cube_records),
            "n_cubes_nonempty": sum(1 for r in cube_records if r["n_fragments"] > 0),
            "n_fragments_total": total_frags,
            "n_splits_total": total_splits,
            "elapsed_s": round(t_ext + t_h3, 2),
        },
        "cubes": cube_records,
    }
    (ext_dir / "extract_manifest.json").write_text(json.dumps(ext_manifest, indent=2))

    if args.extract_only:
        ext_summary = {
            "name": args.name,
            "slab": args.slab,
            "n_cubes": len(cube_records),
            "n_fragments": total_frags,
            "n_splits": total_splits,
            "total_cm2": round(sum(frag_areas) / 100.0, 2),
            "frag_ge20_cm2": round(sum(a for a in frag_areas if a >= 20.0) / 100.0, 2),
            "frag_ge20_cnt": sum(1 for a in frag_areas if a >= 20.0),
            "res_stack_per_cm2": round(total_res_stack / max(sum(frag_areas) / 100.0, 1e-6), 1),
            "h3_merges": h3_merges_tot,
            "h3_stack_vetoes": h3_veto_tot,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        (out_dir / "extract_summary.json").write_text(json.dumps(ext_summary, indent=2))
        print(f"[EXTRACT_ONLY] {json.dumps(ext_summary)}", flush=True)
        return

    # Stage 2 Stitch
    py = sys.executable
    s2_dir = Path("/home/ubuntu/qual-reverse-eng/stage2_stitch")
    if not s2_dir.is_dir():
        s2_dir = _THIS_DIR.parent / "stage2_stitch"
    cpu_env = os.environ.copy()
    cpu_env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    stitch_dir = out_dir / "stitch"
    st_cmd = [
        py, str(s2_dir / "stitch_raccords.py"),
        "--extract-dir", str(ext_dir),
        "--out", str(stitch_dir),
        "--tol-vx", "4.0",
        "--strict-one-to-one",
        "--corner-min-voxels", "0",
        "--min-cannot-link-hits", "12",
        "--jobs", str(args.workers),
    ]
    if args.embed_seams:
        st_cmd += ["--embed-seams", args.embed_seams, "--max-embed-dist", "1.8", "--boost-embed-dist", "0.8"]
    if args.v32_stitch:
        st_cmd += ["--v32-stitch", "--rescue-embed-dist", "0.70"]
    t_stitch = run_cmd(st_cmd, cpu_env, out_dir / "stitch.log")

    st_m = json.loads((stitch_dir / "feuilles_manifest.json").read_text())
    feuilles = st_m["feuilles"]
    tot_cm2 = float(st_m["summary"]["total_area_cm2"])
    ge20 = [f for f in feuilles if f["area_mm2"] >= 20.0]
    ge50 = [f for f in feuilles if f["area_mm2"] >= 50.0]
    ge100 = [f for f in feuilles if f["area_mm2"] >= 100.0]
    ge20_cm2 = sum(f["area_mm2"] for f in ge20) / 100.0
    ge50_cm2 = sum(f["area_mm2"] for f in ge50) / 100.0
    ge100_cm2 = sum(f["area_mm2"] for f in ge100) / 100.0
    top1_cm2 = (feuilles[0]["area_mm2"] / 100.0) if feuilles else 0.0
    top10_cm2 = sum(f["area_mm2"] for f in feuilles[:10]) / 100.0
    top100_cm2 = sum(f["area_mm2"] for f in feuilles[:100]) / 100.0

    exp_metrics: Dict[str, Any] = {}
    t_export = 0.0
    t_verify = 0.0
    if not args.skip_export:
        exp_dir = out_dir / "export"
        ex_cmd = [
            py, str(s2_dir / "export_and_render.py"),
            "--stitch-dir", str(stitch_dir),
            "--out", str(exp_dir),
            "--pred", str(pred_p),
            "--max-hole-cells", "64",
            "--grid-step", "10.0",
            "--max-feuilles", str(args.max_feuilles),
            "--min-area-mm2", str(args.min_area_mm2),
            "--n-unwraps", "0",
            "--v32-remesh",
            "--jobs", str(args.workers),
        ]
        t_export = run_cmd(ex_cmd, cpu_env, out_dir / "export.log")
        exp_m = json.loads((exp_dir / "export_manifest.json").read_text())
        fs = exp_m["feuilles"]
        ratios = [f["mesh_area_mm2"] / max(f["area_mm2"], 1e-6) for f in fs]
        mm2_cube = [f["mesh_area_mm2"] / max(f["n_cubes"], 1) for f in fs]

        # Run verify_tifxyz & write verify_tifxyz.json (consumed by score_benchmark.py!)
        t_v0 = time.perf_counter()
        from verify_tifxyz import verify_one_tifxyz
        tdirs = sorted(p for p in (exp_dir / "tifxyz").glob("*.tifxyz") if p.is_dir())
        vres = [verify_one_tifxyz(d, vol_shape_zyx=(Z, Y, X), check_bounds=True) for d in tdirs]
        t_verify = time.perf_counter() - t_v0
        n_ok = sum(1 for r in vres if r["ok"])
        folds = [r["stats"].get("quad_fold_frac", 0.0) for r in vres]
        vf_payload = {
            "scroll": "PHerc0211",
            "vol_shape_zyx": [Z, Y, X],
            "n_checked": len(vres),
            "n_ok": n_ok,
            "all_ok": (n_ok == len(vres)),
            "results": vres,
        }
        (exp_dir / "verify_tifxyz.json").write_text(json.dumps(vf_payload))
        exp_metrics = {
            "n_exported": len(fs),
            "exported_mesh_cm2": round(sum(f["mesh_area_mm2"] for f in fs) / 100.0, 2),
            "exported_frag_cm2": round(sum(f["area_mm2"] for f in fs) / 100.0, 2),
            "coverage_exported_pct": round(100.0 * sum(f["mesh_area_mm2"] for f in fs) / max(tot_cm2 * 100.0, 1e-6), 2),
            "purity_top30_med": round(float(np.median(ratios[:30])), 4) if ratios else 0.0,
            "purity_all_med": round(float(np.median(ratios)), 4) if ratios else 0.0,
            "purity_below_085": sum(1 for r in ratios if r < 0.85),
            "mm2_per_cube_top50_med": round(float(np.median(mm2_cube[:50])), 2) if mm2_cube else 0.0,
            "verify_n_ok": n_ok,
            "verify_n_checked": len(vres),
            "verify_pass_pct": round(100.0 * n_ok / max(len(vres), 1), 2),
            "quad_fold_med": round(float(np.median(folds)), 5) if folds else 0.0,
            "quad_fold_max": round(float(np.max(folds)), 5) if folds else 0.0,
        }

    scorecard = {
        "name": args.name,
        "cz_list": sorted(cz_set),
        "n_cubes": len(cube_records),
        "params": {
            "band_thr": args.band_thr,
            "band_thr_low": args.band_thr_low,
            "min_voxels": args.min_voxels,
            "aff_min_cc": args.aff_min_cc,
            "aff_min_sp": args.aff_min_sp,
            "micro_size": args.micro_size,
            "h3_bridge": args.h3_bridge,
            "h3_max_gap": args.h3_max_gap if args.h3_bridge else None,
            "h3_max_embed_dist": args.h3_max_embed_dist if args.h3_bridge else None,
        },
        "extract": {
            "n_fragments": total_frags,
            "n_splits": total_splits,
            "total_cm2": round(sum(frag_areas) / 100.0, 2),
            "frag_ge20_cm2": round(sum(a for a in frag_areas if a >= 20.0) / 100.0, 2),
            "frag_ge20_cnt": sum(1 for a in frag_areas if a >= 20.0),
            "res_stack_hits_total": total_res_stack,
            "res_stack_per_cm2": round(total_res_stack / max(sum(frag_areas) / 100.0, 1e-6), 1),
            "h3_merges": h3_merges_tot,
            "h3_stack_vetoes": h3_veto_tot,
        },
        "stitch": {
            "total_cm2": round(tot_cm2, 2),
            "n_feuilles": int(st_m["summary"]["n_feuilles"]),
            "n_ge20": len(ge20),
            "ge20_cm2": round(ge20_cm2, 2),
            "cov_ge20_pct": round(100.0 * ge20_cm2 / max(tot_cm2, 1e-6), 2),
            "n_ge50": len(ge50),
            "ge50_cm2": round(ge50_cm2, 2),
            "cov_ge50_pct": round(100.0 * ge50_cm2 / max(tot_cm2, 1e-6), 2),
            "n_ge100": len(ge100),
            "ge100_cm2": round(ge100_cm2, 2),
            "top1_cm2": round(top1_cm2, 2),
            "top1_cubes": feuilles[0]["n_cubes"] if feuilles else 0,
            "top10_cm2": round(top10_cm2, 2),
            "top100_cm2": round(top100_cm2, 2),
            "n_accepted_seams": int(st_m["summary"]["n_accepted_tree_edges"]) + int(st_m["summary"]["n_loop_closure_edges"]),
            "n_rejected_stack": int(st_m["summary"]["n_rejected_same_cube_stack"]),
        },
        "export": exp_metrics,
        "timings_sec": {
            "extract": round(t_ext, 2),
            "h3_bridge": round(t_h3, 2),
            "stitch": round(t_stitch, 2),
            "export": round(t_export, 2),
            "verify": round(t_verify, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2))
    print(json.dumps(scorecard, indent=2), flush=True)

    if args.slab and not args.skip_export:
        sb_script = Path("/home/ubuntu/qual-reverse-eng/v2_diag/score_benchmark.py")
        if sb_script.exists():
            print(f"\n[{args.name}] Running official score_benchmark.py --slab {args.slab} ...", flush=True)
            sb_cmd = [
                py, str(sb_script), str(out_dir),
                "--slab", args.slab,
                "--workers", str(min(args.workers, 8)),
                "--label", args.name,
                "--json-out", str(out_dir / "benchmark_score.json"),
            ]
            t_sb = run_cmd(sb_cmd, cpu_env, out_dir / "score_benchmark.log")
            print((out_dir / "score_benchmark.log").read_text(), flush=True)


if __name__ == "__main__":
    main()
