#!/usr/bin/env python3
"""Phase 3A Calibration Slab Ablation: Surface-Model Round 1 + Track C v3.1 + Studio Ink on held-out PHerc0211."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

OUT = Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_cal_surface_model")
OUT.mkdir(parents=True, exist_ok=True)
CKPT = "/home/ubuntu/qual-reverse-eng/runs/surface_model_r1/surface_model_r1_ema.pt"
PY = "/home/ubuntu/qual-reverse-eng/.venv/bin/python"
CT_211 = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
)
BBOX = ["11520", "12800", "640", "5760", "640", "7040"]
TIMINGS_PATH = OUT / "stage_timings.json"

timings: dict = {}
if TIMINGS_PATH.exists():
    try:
        timings = json.loads(TIMINGS_PATH.read_text())
    except Exception:
        timings = {}


def sample_vram_loop(stop_evt: threading.Event, state: dict) -> None:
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


def run_stage(name: str, cmd: list[str], env_extra: dict[str, str], use_gpu: bool) -> int:
    print(
        f"\n==================== [{name}] START {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ====================",
        flush=True,
    )
    print("CMD:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.update(env_extra)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = OUT / f"{name}.log"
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
    rec = {
        "wall_sec": round(dt, 3),
        "wall_min": round(dt / 60.0, 3),
        "returncode": rc,
        "peak_vram_mib": vram_state["peak_vram_mib"] if use_gpu else 0,
        "log": str(log_path),
    }
    timings[name] = rec
    TIMINGS_PATH.write_text(json.dumps(timings, indent=2))
    print(
        f"==================== [{name}] END rc={rc} wall={dt:.2f}s ({dt/60:.2f}m) peak_vram={rec['peak_vram_mib']} MiB ====================",
        flush=True,
    )
    if rc != 0:
        sys.exit(rc)
    return rc


GPU_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONPATH": (
        "/home/ubuntu/qual-reverse-eng:"
        "/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h:"
        "/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol:"
        "/home/ubuntu/qual-reverse-eng/stage1_infer:"
        "/home/ubuntu/qual-reverse-eng/stage1b_embed"
    ),
}
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def main() -> int:
    # 1. Fused Single-Pass Stage 1 + Stage 1B (Surface-Model + Phase 2.5 lossless parallel Zarr)
    run_stage(
        "stage1_plus_1b_fused",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage1_infer/infer_fused.py",
            "--scan-url", CT_211,
            "--scroll", "PHerc0211",
            "--voxel-um", "9.362",
            "--bbox", *BBOX,
            "--output", str(OUT / "stage1.zarr"),
            "--embed-output", str(OUT / "embed_aff.zarr"),
            "--surface-model-checkpoint", CKPT,
            "--slab-z", "1280",
            "--block-yx", "1280",
            "--batch-size", "16",
            "--stride", "96",
            "--normal-min-band", "15",
            "--band-gate", "10",
            "--clevel", "1",
            "--write-workers", "8",
            "--workers", "32",
            "--compile",
            "--stats-json", str(OUT / "fused_timing.json"),
            "--resume",
        ],
        GPU_ENV,
        use_gpu=True,
    )

    # 2. Track C v3.1 extract_fragments (exact same flags as cal_ref & cal_opt)
    run_stage(
        "extract_fragments",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/extract_fragments.py",
            "--pred", str(OUT / "stage1.zarr"),
            "--embed-affinity", str(OUT / "embed_aff.zarr"),
            "--out", str(OUT / "extract"),
            "--micro-size", "96",
            "--band-thr", "0.50",
            "--band-thr-low", "0.35",
            "--min-face-contacts", "3",
            "--min-voxels", "600",
            "--cannot-link-t-max", "42.0",
            "--cannot-link-min-hits", "12",
            "--cannot-link-min-frac", "0.03",
            "--aff-min-cc", "0.55",
            "--aff-min-sp", "0.65",
            "--aff-boost", "2.0",
            "--jobs", "32",
        ],
        CPU_ENV,
        use_gpu=False,
    )

    # 3. stitch_raccords pass 1
    run_stage(
        "stitch_raccords_pass1",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/stitch_raccords.py",
            "--extract-dir", str(OUT / "extract"),
            "--out", str(OUT / "stitch_pass1"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--dump-candidates", str(OUT / "seam_candidates.json"),
            "--dump-min-feuille-area-mm2", "20.0",
            "--jobs", "48",
        ],
        CPU_ENV,
        use_gpu=False,
    )

    # 4. GPU Seam Oracle (Surface-Model joint 2-vx embeddings!)
    run_stage(
        "score_seams_embed",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage1b_embed/score_seams_embed.py",
            "--candidates", str(OUT / "seam_candidates.json"),
            "--surface-model-checkpoint", CKPT,
            "--output", str(OUT / "seam_embed_scores.json"),
            "--scan-url", CT_211,
            "--batch-size", "24",
            "--workers", "32",
            "--max-cache-gb", "24",
            "--compile",
        ],
        GPU_ENV,
        use_gpu=True,
    )

    # 5. Final Track C v3.1 stitch_raccords
    run_stage(
        "stitch_raccords",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/stitch_raccords.py",
            "--extract-dir", str(OUT / "extract"),
            "--out", str(OUT / "stitch"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--embed-seams", str(OUT / "seam_embed_scores.json"),
            "--max-embed-dist", "1.8",
            "--boost-embed-dist", "0.8",
            "--jobs", "48",
        ],
        CPU_ENV,
        use_gpu=False,
    )

    # 6. Export & render (exact v3.1)
    run_stage(
        "export_and_render",
        [
            PY, "/home/ubuntu/qual-reverse-eng/stage2_stitch/export_and_render.py",
            "--stitch-dir", str(OUT / "stitch"),
            "--out", str(OUT / "export"),
            "--pred", str(OUT / "stage1.zarr"),
            "--max-hole-cells", "64",
            "--grid-step", "10.0",
            "--max-feuilles", "600",
            "--min-area-mm2", "20.0",
            "--n-unwraps", "15",
            "--jobs", "32",
            "--ct-url", CT_211,
        ],
        CPU_ENV,
        use_gpu=False,
    )

    # 7. verify_tifxyz (exact PHerc0211 dims)
    verify_code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, '/home/ubuntu/qual-reverse-eng/stage2_stitch')\n"
        "from verify_tifxyz import verify_one_tifxyz\n"
        f"target = Path('{OUT}/export/tifxyz')\n"
        "dirs = sorted(p for p in target.glob('*.tifxyz') if p.is_dir())\n"
        "results = [verify_one_tifxyz(d, vol_shape_zyx=(19416, 7948, 7948), check_bounds=True) for d in dirs]\n"
        "out = {'scroll': 'PHerc0211', 'vol_shape_zyx': [19416, 7948, 7948], "
        "'n_checked': len(results), 'n_ok': sum(1 for r in results if r['ok']), "
        "'all_ok': all(r['ok'] for r in results), 'results': results}\n"
        f"Path('{OUT}/export/verify_tifxyz.json').write_text(json.dumps(out, indent=2))\n"
        "print(f'VERIFY_TIFXYZ: {out[\"n_ok\"]}/{out[\"n_checked\"]} PASS (all_ok={out[\"all_ok\"]})')\n"
    )
    run_stage("verify_tifxyz", [PY, "-c", verify_code], CPU_ENV, use_gpu=False)

    # 8. Studio Ink (top 50 feuilles, exact Engine('studio'))
    run_stage(
        "studio_infer",
        [
            PY, "/home/ubuntu/qual-reverse-eng/studio_infer/run_studio_on_feuilles.py",
            "--export-dir", str(OUT / "export"),
            "--ct-url", CT_211,
            "--checkpoint", "/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors",
            "--fli-repo", "/home/ubuntu/first-letters-inference-optimized",
            "--max-feuilles", "50",
            "--min-area-mm2", "20.0",
            "--pixel-spacing", "1.0",
            "--sign-mode", "both",
            "--max-cache-gb", "32",
            "--fetch-workers", "32",
        ],
        GPU_ENV,
        use_gpu=True,
    )

    # 9. Build structured summary JSON
    em = json.loads((OUT / "export" / "export_manifest.json").read_text())
    vf = json.loads((OUT / "export" / "verify_tifxyz.json").read_text())
    si = json.loads((OUT / "export" / "studio" / "studio_index.json").read_text())
    se = json.loads((OUT / "seam_embed_scores.json").read_text())
    ft = json.loads((OUT / "fused_timing.json").read_text()) if (OUT / "fused_timing.json").exists() else {}

    feuilles = em.get("feuilles", [])
    mesh_by_name = {f["name"]: float(f["mesh_area_mm2"]) for f in feuilles}
    purities = [float(f["mesh_area_mm2"]) / max(float(f["area_mm2"]), 1e-6) for f in feuilles if f.get("area_mm2", 0) > 0]
    mm2_per_cube = [float(f["mesh_area_mm2"]) / max(int(f.get("n_cubes", 1)), 1) for f in feuilles]
    folds = [float(r["stats"]["quad_fold_frac"]) for r in vf["results"]]
    oob = sum(1 for r in vf["results"] if any("oob" in e.lower() or "bound" in e.lower() for e in r.get("errors", [])))

    s_entries = si.get("sheets", si.get("feuilles", []))
    if isinstance(s_entries, dict):
        s_entries = list(s_entries.values())
    ink05 = sum(float(e["ink_area_mm2_gt05"]) for e in s_entries)
    ink03 = sum(float(e["ink_area_mm2_gt03"]) for e in s_entries)
    ink_ge10 = sum(1 for e in s_entries if float(e["ink_area_mm2_gt05"]) >= 10.0)
    mesh50 = sum(mesh_by_name.get(e["name"], 0.0) for e in s_entries)
    sheet_pcts = [
        100.0 * float(e["ink_area_mm2_gt05"]) / max(mesh_by_name.get(e["name"], 1.0), 1e-6)
        for e in s_entries
    ]
    top_ink = sorted(s_entries, key=lambda e: -float(e["ink_area_mm2_gt05"]))[:5]

    dists = [
        float(v["embed_dist"])
        for v in se.get("scores", {}).values()
        if v.get("embed_dist") is not None and np.isfinite(float(v["embed_dist"]))
    ]
    seam_hist = {}
    if dists:
        da = np.asarray(dists, dtype=np.float64)
        seam_hist = {
            "n_scored_finite": len(dists),
            "p10": round(float(np.percentile(da, 10)), 4),
            "p25": round(float(np.percentile(da, 25)), 4),
            "p50": round(float(np.percentile(da, 50)), 4),
            "p75": round(float(np.percentile(da, 75)), 4),
            "p90": round(float(np.percentile(da, 90)), 4),
            "lt_0_8": int((da < 0.8).sum()),
            "gt_1_8": int((da > 1.8).sum()),
            "in_valley_1_2_to_2_0": int(((da >= 1.2) & (da <= 2.0)).sum()),
        }

    total_s = sum(v["wall_sec"] for v in timings.values())
    summary = {
        "model": "surface_model_r1_ema",
        "checkpoint": CKPT,
        "bbox": [int(v) for v in BBOX],
        "total_wall_sec": round(total_s, 3),
        "total_wall_min": round(total_s / 60.0, 3),
        "fused_timing": ft,
        "stages": timings,
        "verify_tifxyz": {
            "n_ok": vf["n_ok"],
            "n_checked": vf["n_checked"],
            "oob": oob,
            "fold_med": round(float(np.median(folds)), 6) if folds else 0.0,
            "fold_max": round(float(np.max(folds)), 6) if folds else 0.0,
        },
        "export": {
            "n_feuilles": len(feuilles),
            "total_mesh_cm2": round(sum(float(f["mesh_area_mm2"]) for f in feuilles) / 100.0, 2),
            "total_frag_cm2": round(sum(float(f["area_mm2"]) for f in feuilles) / 100.0, 2),
            "top50_mesh_cm2": round(mesh50 / 100.0, 2),
            "top1_mesh_mm2": round(float(feuilles[0]["mesh_area_mm2"]), 2) if feuilles else 0.0,
            "top1_frag_mm2": round(float(feuilles[0]["area_mm2"]), 2) if feuilles else 0.0,
            "top1_cubes": feuilles[0].get("n_cubes") if feuilles else 0,
            "purity_med_top30": round(float(np.median(purities[:30])), 4) if purities else 0.0,
            "purity_med_top50": round(float(np.median(purities[:50])), 4) if purities else 0.0,
            "purity_med_all": round(float(np.median(purities)), 4) if purities else 0.0,
            "purity_lt85_top50": sum(1 for p in purities[:50] if p < 0.85),
            "mm2_per_cube_top30": round(float(np.median(mm2_per_cube[:30])), 2) if mm2_per_cube else 0.0,
            "mm2_per_cube_top50": round(float(np.median(mm2_per_cube[:50])), 2) if mm2_per_cube else 0.0,
            "mm2_per_cube_all": round(float(np.median(mm2_per_cube)), 2) if mm2_per_cube else 0.0,
        },
        "seam_embed_hist": seam_hist,
        "studio_ink": {
            "n_sheets": len(s_entries),
            "ink_p05_mm2": round(ink05, 2),
            "ink_p05_pct": round(100.0 * ink05 / max(mesh50, 1e-6), 2),
            "ink_p05_sheet_med_pct": round(float(np.median(sheet_pcts)), 2) if sheet_pcts else 0.0,
            "ink_p03_mm2": round(ink03, 2),
            "ink_p03_pct": round(100.0 * ink03 / max(mesh50, 1e-6), 2),
            "sheets_ge_10mm2": ink_ge10,
            "top5": [
                {"name": e["name"], "ink_gt05": round(float(e["ink_area_mm2_gt05"]), 2), "p99": round(float(e["p99_prob"]), 3)}
                for e in top_ink
            ],
        },
    }
    (OUT / "cal_surface_model_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / ".done").write_text("ok\n")
    print("\n[DONE] cal_surface_model_summary.json written!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
