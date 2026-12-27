#!/usr/bin/env python3
"""10x-100x Faster End-to-End Z-Band Refit & Micro-Finetune Loop (Workstream B).

Chains the entire Z-band / ROI iteration pipeline into a single profiled command:

  [0] Local NVMe CT Cache resolution (`runs/ct_cache_pherc0211/0` -> zero S3 wait!)
  [1] Sub-90s Warm-Start Micro-Finetune (`micro_finetune.py`, Mode A `upper4` or Mode B `lora`)
  [2] Hopper-Optimized `infer_fused.py` (`channels_last_3d` + `bs=24` + `compile` + `face_embed_cache`)
      OVERLAPPED with CPU `slab_streamer.py` (`extract_fragments` 99% hidden behind GPU!)
  [3] `stitch_raccords` Pass 1 (`--dump-candidates`)
  [4] Instant CPU `face_embed_cache` Seam Scoring (`<15s` for 95-97% seams!) +
      Tiny GPU Fallback (`score_seams_embed.py` on ONLY remaining 3-5% fallback seams!)
  [5] `stitch_raccords` Pass 2 (`--v32-stitch --rescue-embed-dist 0.70`, or `--v33` passthrough)
  [6] `export_and_render` (`--v32-remesh --n-unwraps 0` skipping redundant 2-vx unwraps) + `verify_tifxyz`
  [7] Accelerated GPU-Resident `fast_studio.py` (`bs=64`, local NVMe CT, persistent Inductor cache)

Calibrated GH200 Wall-Clock Targets (vs 152 min baseline full-slab with retrain):
  - Targeted ROI (4-8 cubes / pin region, full loop + micro-FT + Studio): ~2.5 - 3.5 min (~45-55x!)
  - Full-XY 1280-vx Z-band (20 macro-tiles, full loop + micro-FT + Studio): ~12 - 15 min (~10-12x!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for _p in (str(_WORK_ROOT), str(_WORK_ROOT / "perf_r2"), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataclasses import dataclass

from cache_ct_slab import DEFAULT_CACHE_DIR, DEFAULT_PHERC0211_CT_URL, is_bbox_cached  # noqa: E402

BBox6 = Tuple[int, int, int, int, int, int]

try:
    from run_roi_iter import (  # noqa: E402
        SnappedROI,
        bbox_from_pin_xyz,
        snap_roi_to_lattice,
    )
except ImportError:
    # Self-contained fallback matching `work/perf_r2/run_roi_iter.py` exactly
    @dataclass(frozen=True)
    class SnappedROI:  # type: ignore[no-redef]
        requested_bbox: BBox6
        core_bbox: BBox6
        infer_bbox: BBox6
        phase_zyx: Tuple[int, int, int]
        n_target_cubes: int
        n_infer_cubes: int
        cube_size: int
        chunk_size: int
        halo: int

    def bbox_from_pin_xyz(  # type: ignore[misc]
        x: float, y: float, z: float, size_zyx: Tuple[int, int, int] = (640, 1280, 1280)
    ) -> BBox6:
        sz, sy, sx = (int(v) for v in size_zyx)
        zc, yc, xc = int(round(z)), int(round(y)), int(round(x))
        return (zc - sz // 2, zc - sz // 2 + sz, yc - sy // 2, yc - sy // 2 + sy, xc - sx // 2, xc - sx // 2 + sx)

    def _snap_axis(lo: int, hi: int, vol_lo: int, vol_hi: int, step: int, phase: int = 0) -> Tuple[int, int]:
        lo_c = max(int(vol_lo), min(int(vol_hi), int(lo)))
        hi_c = max(lo_c + 1, min(int(vol_hi), int(hi)))
        ticks = [int(vol_lo)]
        p = int(phase) % int(step)
        cur = int(vol_lo) + (p if p > 0 else int(step))
        while cur < int(vol_hi):
            ticks.append(cur)
            cur += int(step)
        if ticks[-1] != int(vol_hi):
            ticks.append(int(vol_hi))
        s_lo = max(t for t in ticks if t <= lo_c)
        s_hi = min(t for t in ticks if t >= hi_c)
        if s_hi <= s_lo:
            s_hi = ticks[min(ticks.index(s_lo) + 1, len(ticks) - 1)]
        return s_lo, s_hi

    def snap_roi_to_lattice(  # type: ignore[misc]
        requested_bbox: BBox6,
        *,
        vol_bbox: BBox6 = (0, 19416, 0, 7948, 0, 7948),
        cube_size: int = 640,
        chunk_size: int = 128,
        halo: int = 32,
        phase_zyx: Tuple[int, int, int] = (0, 0, 0),
        halo_collar: bool = False,
    ) -> SnappedROI:
        vz0, vz1, vy0, vy1, vx0, vx1 = (int(v) for v in vol_bbox)
        pz, py, px = (int(phase_zyx[0]) % cube_size, int(phase_zyx[1]) % cube_size, int(phase_zyx[2]) % cube_size)
        cz0, cz1 = _snap_axis(requested_bbox[0], requested_bbox[1], vz0, vz1, cube_size, pz)
        cy0, cy1 = _snap_axis(requested_bbox[2], requested_bbox[3], vy0, vy1, cube_size, py)
        cx0, cx1 = _snap_axis(requested_bbox[4], requested_bbox[5], vx0, vx1, cube_size, px)
        core_bbox: BBox6 = (cz0, cz1, cy0, cy1, cx0, cx1)
        if halo_collar:
            pad = max(int(chunk_size), int(halo))
            ad = lambda v, vl: vl + ((v - vl) // chunk_size) * chunk_size
            au = lambda v, vl, vh: min(vh, v if (v - vl) % chunk_size == 0 else v + chunk_size - (v - vl) % chunk_size)
            infer_bbox: BBox6 = (
                max(vz0, ad(cz0 - pad, vz0)) if cz0 > vz0 else vz0,
                min(vz1, au(cz1 + pad, vz0, vz1)) if cz1 < vz1 else vz1,
                max(vy0, ad(cy0 - pad, vy0)) if cy0 > vy0 else vy0,
                min(vy1, au(cy1 + pad, vy0, vy1)) if cy1 < vy1 else vy1,
                max(vx0, ad(cx0 - pad, vx0)) if cx0 > vx0 else vx0,
                min(vx1, au(cx1 + pad, vx0, vx1)) if cx1 < vx1 else vx1,
            )
        else:
            infer_bbox = core_bbox
        lp = lambda il, vl, pg: (cube_size - ((il - (vl + (pg % cube_size))) % cube_size)) % cube_size
        roi_phase = (lp(infer_bbox[0], vz0, pz), lp(infer_bbox[2], vy0, py), lp(infer_bbox[4], vx0, px))
        cc = lambda lo, hi, p: 0 if hi <= lo else (1 + math.ceil(max(0, hi - lo - p) / cube_size) if p > 0 else math.ceil((hi - lo) / cube_size))
        n_tgt = cc(cz0, cz1, lp(cz0, vz0, pz)) * cc(cy0, cy1, lp(cy0, vy0, py)) * cc(cx0, cx1, lp(cx0, vx0, px))
        n_inf = cc(infer_bbox[0], infer_bbox[1], roi_phase[0]) * cc(infer_bbox[2], infer_bbox[3], roi_phase[1]) * cc(infer_bbox[4], infer_bbox[5], roi_phase[2])
        return SnappedROI(
            requested_bbox=tuple(int(v) for v in requested_bbox),  # type: ignore[arg-type]
            core_bbox=core_bbox,
            infer_bbox=infer_bbox,
            phase_zyx=roi_phase,
            n_target_cubes=int(n_tgt),
            n_infer_cubes=int(n_inf),
            cube_size=int(cube_size),
            chunk_size=int(chunk_size),
            halo=int(halo),
        )

# Canonical full PHerc0211 volume bounds (matching pherc0211_full/stage1.zarr/.zattrs)
PHERC0211_FULL_VOL_BBOX: BBox6 = (0, 19416, 0, 7948, 0, 7948)
# Active XY foreground bounds used in PHerc0211 calibration slab Z=[11520, 12800)
PHERC0211_ACTIVE_XY: Tuple[int, int, int, int] = (640, 5760, 640, 7040)
# Locked 2-Slab PHerc0211 Benchmark Suite (from @coverage-analyst #102)
BENCHMARK_SLAB_BBOXES: Dict[str, BBox6] = {
    "A": (7680, 8960, 1280, 6400, 0, 6400),    # High-ink / ScrollFiesta regression guard (76 cubes)
    "B": (11520, 12800, 640, 5760, 640, 7040), # Hard tight-wrap shattering / cal slab (112 cubes)
}

DEFAULT_SURFACE_MODEL_CKPT = Path("/home/ubuntu/qual-reverse-eng/runs/surface_model_r1/surface_model_r1_ema.pt")
DEFAULT_ANCHOR_DIR = Path("/home/ubuntu/qual-reverse-eng/datasets/surface_model_windows/train")
DEFAULT_INDUCTOR_CACHE = "/home/ubuntu/qual-reverse-eng/runs/.inductor_cache"


def _repo_work_root() -> Path:
    """Resolve `work/` root on either local Mac or GH200 (`/home/ubuntu/qual-reverse-eng`)."""
    # On GH200, scripts live directly under /home/ubuntu/qual-reverse-eng/{stage1_infer,stage2_stitch,fast_refit,...}
    # Locally, scripts live under .../qual-reverse-eng/work/{stage1_infer,stage2_stitch,fast_refit,...}
    if (_WORK_ROOT / "stage1_infer" / "infer_fused.py").exists():
        return _WORK_ROOT
    gh_root = Path("/home/ubuntu/qual-reverse-eng")
    if (gh_root / "stage1_infer" / "infer_fused.py").exists():
        return gh_root
    return _WORK_ROOT


def detect_script_flags(script_path: Path, python_bin: str = sys.executable) -> set[str]:
    """Inspect `--help` output of a CLI script to detect supported optional flags cleanly."""
    if not script_path.exists():
        return set()
    try:
        res = subprocess.run(
            [python_bin, str(script_path), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        flags = set()
        for tok in text.replace(",", " ").replace("=", " ").split():
            if tok.startswith("--") and len(tok) > 2:
                flags.add(tok.rstrip("])}.:"))
        return flags
    except Exception:
        return set()


def resolve_ct_source(
    infer_bbox: BBox6,
    *,
    scan_url: str,
    ct_cache_dir: Optional[Path],
) -> Tuple[str, bool]:
    """Return `(resolved_ct_url_or_path, is_local_cache)`."""
    if ct_cache_dir is not None and is_bbox_cached(ct_cache_dir, infer_bbox):
        return str(Path(ct_cache_dir) / "0"), True
    return str(scan_url), False


def estimate_fast_refit_eta(
    snapped: SnappedROI,
    *,
    do_micro_ft: bool = True,
    ft_steps: int = 150,
    ft_mode: str = "upper4",
    stride: int = 96,
    active_fg_frac: float = 0.54,
    blk_per_sec: float = 34.0,  # Projected Hopper cl3d + bs=24 (vs 22.8 baseline)
    use_face_cache: bool = True,
    overlap_extract: bool = True,
    run_studio: bool = True,
    studio_sheets: int = 50,
    studio_speedup: float = 1.6,
    local_ct_cache: bool = True,
) -> Dict[str, float]:
    """Calibrated GH200 ETA model comparing fast_refit vs 152-min baseline."""
    z0, z1, y0, y1, x0, x1 = snapped.infer_bbox
    nz = max(1, math.ceil((z1 - z0) / stride) + 1)
    ny = max(1, math.ceil((y1 - y0) / stride) + 1)
    nx = max(1, math.ceil((x1 - x0) / stride) + 1)
    ran_tiles = int(round(nz * ny * nx * active_fg_frac))

    ft_s = (8.0 + ft_steps * (0.42 if ft_mode == "upper4" else 0.36)) if do_micro_ft else 0.0
    infer_s = 6.0 + (ran_tiles / max(blk_per_sec, 1.0)) + (0.0 if local_ct_cache else 8.0)

    extract_standalone_s = 3.0 + snapped.n_infer_cubes * 1.35
    extract_exposed_s = (
        min(6.0, max(2.0, extract_standalone_s * 0.03)) if overlap_extract else extract_standalone_s
    )

    stitch_p1_s = 2.0 + snapped.n_infer_cubes * 0.55
    if use_face_cache:
        # 96% CPU cache (<3-10s) + 4% tiny GPU fallback
        seam_s = 3.0 + snapped.n_infer_cubes * 0.12
    else:
        seam_s = 12.0 + snapped.n_infer_cubes * 3.5
    stitch_p2_s = 2.0 + snapped.n_infer_cubes * 0.50
    export_s = 4.0 + min(studio_sheets, max(10, snapped.n_target_cubes * 2)) * 0.65

    if run_studio:
        # Baseline: ~4.5s/sheet steady + 2s cached compile
        n_st = min(studio_sheets, max(4, snapped.n_target_cubes * 2))
        studio_s = 3.0 + (n_st * 4.2) / max(studio_speedup, 1.0)
    else:
        studio_s = 0.0

    total_s = ft_s + infer_s + extract_exposed_s + stitch_p1_s + seam_s + stitch_p2_s + export_s + studio_s
    return {
        "est_ran_tiles": float(ran_tiles),
        "micro_finetune_s": round(ft_s, 1),
        "infer_fused_s": round(infer_s, 1),
        "extract_exposed_s": round(extract_exposed_s, 1),
        "stitch_pass1_s": round(stitch_p1_s, 1),
        "seam_embed_s": round(seam_s, 1),
        "stitch_pass2_s": round(stitch_p2_s, 1),
        "export_verify_s": round(export_s, 1),
        "fast_studio_s": round(studio_s, 1),
        "total_s": round(total_s, 1),
        "total_min": round(total_s / 60.0, 2),
    }


def _run_cmd(
    cmd: Sequence[str],
    *,
    log_path: Path,
    env: Optional[Dict[str, str]] = None,
    stage_name: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = " ".join(shlex.quote(str(c)) for c in cmd)
    if verbose:
        print(f"[zband-loop] >>> [{stage_name}] {cmd_str}", flush=True)
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {cmd_str}\n\n")
        lf.flush()
        proc = subprocess.run(list(map(str, cmd)), stdout=lf, stderr=subprocess.STDOUT, env=env)
    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"[zband-loop] <<< [{stage_name}] rc={proc.returncode} wall={dt:.2f}s ({dt/60:.2f}m) log={log_path.name}",
            flush=True,
        )
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        raise RuntimeError(
            f"Stage '{stage_name}' failed (rc={proc.returncode}, wall={dt:.1f}s).\n"
            + "\n".join(tail)
        )
    return {
        "stage": stage_name,
        "wall_sec": round(dt, 3),
        "wall_min": round(dt / 60.0, 3),
        "returncode": int(proc.returncode),
        "log": str(log_path),
    }


def _run_overlapped_infer_and_extract(
    *,
    infer_cmd: Sequence[str],
    streamer_cmd: Sequence[str],
    infer_log: Path,
    streamer_log: Path,
    stage1_zarr: Path,
    env: Dict[str, str],
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run GPU `infer_fused.py` and CPU `slab_streamer.py` overlapped in parallel!"""
    infer_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if verbose:
        print(f"[zband-loop] >>> [infer_fused] {' '.join(shlex.quote(str(c)) for c in infer_cmd)}", flush=True)
        print(f"[zband-loop] >>> [slab_streamer (overlapped)] {' '.join(shlex.quote(str(c)) for c in streamer_cmd)}", flush=True)

    with open(infer_log, "w", encoding="utf-8") as lf_inf, open(streamer_log, "w", encoding="utf-8") as lf_str:
        p_inf = subprocess.Popen(list(map(str, infer_cmd)), stdout=lf_inf, stderr=subprocess.STDOUT, env=env)
        # Wait briefly until stage1.zarr/.zattrs appears so slab_streamer reads exact provenance immediately
        while p_inf.poll() is None and not (stage1_zarr / ".zattrs").exists():
            time.sleep(0.5)
        t_str0 = time.perf_counter()
        p_str = subprocess.Popen(list(map(str, streamer_cmd)), stdout=lf_str, stderr=subprocess.STDOUT, env=env)

        rc_inf = p_inf.wait()
        t_inf_done = time.perf_counter()
        inf_wall = t_inf_done - t0

        if rc_inf != 0:
            p_str.terminate()
            p_str.wait(timeout=15)
            tail = infer_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise RuntimeError(f"infer_fused failed (rc={rc_inf}):\n" + "\n".join(tail))

        rc_str = p_str.wait()
        t_str_done = time.perf_counter()
        exposed_tail = max(0.0, t_str_done - t_inf_done)
        str_wall = t_str_done - t_str0

        if rc_str != 0:
            tail = streamer_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise RuntimeError(f"slab_streamer failed (rc={rc_str}):\n" + "\n".join(tail))

    if verbose:
        print(
            f"[zband-loop] <<< [infer_fused + slab_streamer] infer={inf_wall:.1f}s "
            f"streamer_total={str_wall:.1f}s exposed_extract_tail={exposed_tail:.1f}s",
            flush=True,
        )
    return (
        {
            "stage": "infer_fused",
            "wall_sec": round(inf_wall, 3),
            "wall_min": round(inf_wall / 60.0, 3),
            "returncode": 0,
            "log": str(infer_log),
        },
        {
            "stage": "extract_overlapped_tail",
            "wall_sec": round(exposed_tail, 3),
            "wall_min": round(exposed_tail / 60.0, 3),
            "streamer_total_sec": round(str_wall, 3),
            "returncode": 0,
            "log": str(streamer_log),
        },
    )


def _score_seams_via_face_cache_and_fallback(
    *,
    candidates_json: Path,
    face_cache_dir: Path,
    out_scores_json: Path,
    work_root: Path,
    python_bin: str,
    checkpoint: Path,
    ct_source: str,
    stage1_zarr: Path,
    out_dir: Path,
    env: Dict[str, str],
    verbose: bool = True,
) -> Dict[str, Any]:
    """Score seams in <15s via CPU `face_embed_cache`, delegating ONLY the ~3-5% misses to GPU."""
    from face_embed_cache import score_candidates_from_cache

    t0 = time.perf_counter()
    cands = json.loads(candidates_json.read_text(encoding="utf-8"))
    cache_scores, fallback_cands, stats = score_candidates_from_cache(
        cands,
        face_cache_dir,
    )
    t_cpu = time.perf_counter() - t0
    if verbose:
        print(
            f"[zband-loop] [face_embed_cache] CPU scored {stats.get('hits', 0)}/{stats.get('total', 0)} "
            f"seams ({stats.get('hit_rate_pct', 0.0):.2f}%) in {t_cpu:.2f}s | fallback={len(fallback_cands)}",
            flush=True,
        )

    fallback_sec = 0.0
    merged_scores = dict(cache_scores)
    if fallback_cands:
        fb_cand_path = out_dir / "seam_candidates_fallback.json"
        fb_scores_path = out_dir / "seam_embed_scores_fallback.json"
        fb_payload = dict(cands) if isinstance(cands, dict) else {"candidates": fallback_cands}
        if isinstance(cands, dict):
            fb_payload["candidates"] = fallback_cands
        fb_cand_path.write_text(json.dumps(fb_payload), encoding="utf-8")

        score_script = work_root / "stage1b_embed" / "score_seams_embed.py"
        fb_cmd = [
            python_bin,
            str(score_script),
            "--candidates", str(fb_cand_path),
            "--output", str(fb_scores_path),
            "--scan-url", str(ct_source),
            "--model-type", "surface_model",
            "--surface-model-checkpoint", str(checkpoint),
            "--compile",
        ]
        fb_res = _run_cmd(
            fb_cmd,
            log_path=out_dir / "score_seams_fallback.log",
            env=env,
            stage_name="score_seams_fallback_gpu",
            verbose=verbose,
        )
        fallback_sec = fb_res["wall_sec"]
        fb_loaded = json.loads(fb_scores_path.read_text(encoding="utf-8"))
        if isinstance(fb_loaded, dict) and "scores" in fb_loaded and isinstance(merged_scores.get("scores"), dict):
            merged_scores["scores"].update(fb_loaded["scores"])
        elif isinstance(fb_loaded, dict):
            merged_scores.update(fb_loaded)

    tmp = out_scores_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged_scores), encoding="utf-8")
    os.replace(tmp, out_scores_json)

    total_s = time.perf_counter() - t0
    return {
        "stage": "score_seams_face_cache_plus_fallback",
        "wall_sec": round(total_s, 3),
        "wall_min": round(total_s / 60.0, 3),
        "cpu_cache_sec": round(t_cpu, 3),
        "gpu_fallback_sec": round(fallback_sec, 3),
        "cache_stats": stats,
        "fallback_count": len(fallback_cands),
    }


def run_zband_refit_loop(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute (or dry-run plan) the complete Workstream B Z-band refit loop."""
    t_all = time.perf_counter()
    work_root = _repo_work_root()
    python_bin = args.python or sys.executable

    # 1. Resolve target bbox & snap cleanly onto global 640^3 cube & 128^3 chunk lattice
    vol_bbox: BBox6 = tuple(int(v) for v in args.vol_bbox)  # type: ignore[assignment]
    if args.slab is not None:
        raw_bbox = BENCHMARK_SLAB_BBOXES[args.slab.upper()]
    elif args.pin_xyz is not None:
        raw_bbox = bbox_from_pin_xyz(
            args.pin_xyz[0],
            args.pin_xyz[1],
            args.pin_xyz[2],
            size_zyx=tuple(int(v) for v in args.roi_size),  # type: ignore[arg-type]
        )
    elif args.bbox is not None:
        raw_bbox = tuple(int(v) for v in args.bbox)  # type: ignore[assignment]
    elif args.z_band is not None:
        z0, z1 = int(args.z_band[0]), int(args.z_band[1])
        if args.full_xy:
            y0, y1, x0, x1 = vol_bbox[2], vol_bbox[3], vol_bbox[4], vol_bbox[5]
        else:
            y0, y1, x0, x1 = PHERC0211_ACTIVE_XY
        raw_bbox = (z0, z1, y0, y1, x0, x1)
    else:
        raise ValueError("Provide one of --slab A|B, --z-band Z0 Z1, --bbox Z0 Z1 Y0 Y1 X0 X1, or --pin-xyz X Y Z")

    snapped = snap_roi_to_lattice(
        raw_bbox,
        vol_bbox=vol_bbox,
        cube_size=640,
        chunk_size=128,
        halo=32,
        halo_collar=bool(args.halo_collar),
    )

    ct_cache_dir = None if args.no_ct_cache else args.ct_cache_dir
    ct_source, using_local_ct = resolve_ct_source(
        snapped.infer_bbox,
        scan_url=args.scan_url,
        ct_cache_dir=ct_cache_dir,
    )

    do_micro_ft = bool(args.target_dir)
    eta = estimate_fast_refit_eta(
        snapped,
        do_micro_ft=do_micro_ft,
        ft_steps=args.ft_steps,
        ft_mode=args.ft_mode,
        stride=args.stride,
        use_face_cache=(not args.no_face_cache),
        overlap_extract=(not args.no_overlap_extract),
        run_studio=(not args.skip_studio),
        studio_sheets=args.studio_max_feuilles,
        local_ct_cache=using_local_ct,
    )

    print(
        f"[zband-loop] requested={snapped.requested_bbox} core={snapped.core_bbox} infer={snapped.infer_bbox}\n"
        f"[zband-loop] cubes: target={snapped.n_target_cubes}, infer={snapped.n_infer_cubes}, "
        f"phase_zyx={snapped.phase_zyx} | ct_source={'LOCAL_NVME' if using_local_ct else 'REMOTE_S3'} ({ct_source})\n"
        f"[zband-loop] calibrated GH200 ETA: {eta['total_min']:.2f} min ({eta['total_s']:.0f}s) "
        f"[ft={eta['micro_finetune_s']}s infer={eta['infer_fused_s']}s ext_tail={eta['extract_exposed_s']}s "
        f"seam={eta['seam_embed_s']}s exp={eta['export_verify_s']}s studio={eta['fast_studio_s']}s]",
        flush=True,
    )

    if args.dry_run:
        return {
            "dry_run": True,
            "snapped_roi": {
                "requested_bbox": list(snapped.requested_bbox),
                "core_bbox": list(snapped.core_bbox),
                "infer_bbox": list(snapped.infer_bbox),
                "phase_zyx": list(snapped.phase_zyx),
                "n_target_cubes": snapped.n_target_cubes,
                "n_infer_cubes": snapped.n_infer_cubes,
            },
            "ct_source": ct_source,
            "using_local_ct_cache": using_local_ct,
            "eta": eta,
        }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    if args.inductor_cache_dir:
        env["TORCHINDUCTOR_CACHE_DIR"] = str(args.inductor_cache_dir)
        Path(args.inductor_cache_dir).mkdir(parents=True, exist_ok=True)

    timings: Dict[str, Any] = {}
    active_ckpt = Path(args.checkpoint)

    # -----------------------------------------------------------------------
    # Stage 0: Optional Sub-90s Warm-Start Micro-Finetune
    # -----------------------------------------------------------------------
    if do_micro_ft:
        ft_out = out_dir / "micro_ft"
        ft_cmd = [
            python_bin,
            str(_THIS_DIR / "micro_finetune.py"),
            "--checkpoint", str(active_ckpt),
            "--out", str(ft_out),
            "--mode", str(args.ft_mode),
            "--steps", str(args.ft_steps),
            "--batch-size", str(args.ft_batch_size),
            "--replay-ratio", str(args.ft_replay_ratio),
            "--max-anchors", str(args.ft_max_anchors),
            "--inductor-cache-dir", str(args.inductor_cache_dir),
        ]
        for td in args.target_dir:
            ft_cmd += ["--target-dir", str(td)]
        for ad in (args.anchor_dir or [DEFAULT_ANCHOR_DIR]):
            if Path(ad).exists():
                ft_cmd += ["--anchor-dir", str(ad)]
        if args.ft_compile:
            ft_cmd.append("--compile")
        if args.ft_extra:
            ft_cmd.extend(shlex.split(args.ft_extra))

        timings["micro_finetune"] = _run_cmd(
            ft_cmd,
            log_path=out_dir / "micro_finetune.log",
            env=env,
            stage_name=f"micro_finetune_{args.ft_mode}",
        )
        active_ckpt = ft_out / f"surface_model_micro_{args.ft_mode}_ema.pt"

    # -----------------------------------------------------------------------
    # Stage 1+1B (`infer_fused.py`) + Overlapped CPU Extract (`slab_streamer.py`)
    # -----------------------------------------------------------------------
    stage1_zarr = out_dir / "stage1.zarr"
    embed_zarr = out_dir / "embed_aff.zarr"
    extract_dir = out_dir / "extract"
    face_cache_dir = out_dir / "face_embed_cache"

    infer_script = work_root / "stage1_infer" / "infer_fused.py"
    infer_flags = detect_script_flags(infer_script, python_bin)

    iz0, iz1, iy0, iy1, ix0, ix1 = snapped.infer_bbox
    # For small targeted ROIs (<=8 cubes), use 640^3 macro-tiles so slab_streamer overlaps
    # cubes 1..N-1 behind GPU inference immediately! For full Z-bands, use 1280^3 macro-tiles.
    if snapped.n_infer_cubes <= 8:
        slab_z = 640
        block_yx = 640
    else:
        slab_z = 1280 if (iz1 - iz0) >= 1280 else 640
        block_yx = 1280 if min(iy1 - iy0, ix1 - ix0) >= 1280 else 640

    # Auto-pick compile_mode: `default` (~12s compile, 33.3 blk/s) for ROIs <= 8 macro-tiles;
    # `max-autotune-no-cudagraphs` (36.7 blk/s) only for large Z-bands where autotune amortizes!
    n_est_mt = (
        math.ceil((iz1 - iz0) / slab_z)
        * math.ceil((iy1 - iy0) / block_yx)
        * math.ceil((ix1 - ix0) / block_yx)
    )
    resolved_compile_mode = args.compile_mode
    if resolved_compile_mode == "auto":
        resolved_compile_mode = "max-autotune-no-cudagraphs" if n_est_mt >= 12 else "default"

    infer_cmd = [
        python_bin,
        str(infer_script),
        "--scan-url", str(ct_source),
        "--scroll", str(args.scroll),
        "--output", str(stage1_zarr),
        "--embed-output", str(embed_zarr),
        "--bbox", str(iz0), str(iz1), str(iy0), str(iy1), str(ix0), str(ix1),
        "--model-type", "surface_model",
        "--surface-model-checkpoint", str(active_ckpt),
        "--stride", str(args.stride),
        "--slab-z", str(slab_z),
        "--block-yx", str(block_yx),
        "--batch-size", str(args.infer_batch_size),
        "--compile",
    ]
    if "--channels-last-3d" in infer_flags and not args.no_channels_last_3d:
        infer_cmd.append("--channels-last-3d")
    if "--compile-mode" in infer_flags and resolved_compile_mode:
        infer_cmd += ["--compile-mode", str(resolved_compile_mode)]
    if "--face-embed-cache" in infer_flags and not args.no_face_cache:
        infer_cmd += ["--face-embed-cache", str(face_cache_dir)]
        if "--face-cache-phase-zyx" in infer_flags:
            infer_cmd += [
                "--face-cache-phase-zyx",
                f"{snapped.phase_zyx[0]},{snapped.phase_zyx[1]},{snapped.phase_zyx[2]}",
            ]
    if args.infer_extra:
        infer_cmd.extend(shlex.split(args.infer_extra))

    streamer_script = work_root / "perf_r2" / "slab_streamer.py"
    use_overlap = (not args.no_overlap_extract) and streamer_script.exists()
    phase_csv = f"{snapped.phase_zyx[0]},{snapped.phase_zyx[1]},{snapped.phase_zyx[2]}"
    if use_overlap:
        streamer_cmd = [
            python_bin,
            str(streamer_script),
            "--pred", str(stage1_zarr),
            "--embed-affinity", str(embed_zarr),
            "--out", str(extract_dir),
            "--jobs", str(args.extract_workers),
            "--max-cpu-threads", str(min(32, max(16, args.extract_workers))),
            "--poll-sec", "2",
            "--phase-zyx", phase_csv,
        ]
        inf_t, ext_t = _run_overlapped_infer_and_extract(
            infer_cmd=infer_cmd,
            streamer_cmd=streamer_cmd,
            infer_log=out_dir / "infer_fused.log",
            streamer_log=out_dir / "slab_streamer.log",
            stage1_zarr=stage1_zarr,
            env=env,
        )
        timings["infer_fused"] = inf_t
        timings["extract_fragments"] = ext_t
    else:
        timings["infer_fused"] = _run_cmd(
            infer_cmd,
            log_path=out_dir / "infer_fused.log",
            env=env,
            stage_name="infer_fused",
        )
        ext_script = work_root / "stage2_stitch" / "extract_fragments.py"
        ext_cmd = [
            python_bin,
            str(ext_script),
            "--pred", str(stage1_zarr),
            "--embed-affinity", str(embed_zarr),
            "--out", str(extract_dir),
            "--jobs", str(args.extract_workers),
            "--phase-zyx", str(snapped.phase_zyx[0]), str(snapped.phase_zyx[1]), str(snapped.phase_zyx[2]),
        ]
        timings["extract_fragments"] = _run_cmd(
            ext_cmd,
            log_path=out_dir / "extract_fragments.log",
            env=env,
            stage_name="extract_fragments",
        )

    # -----------------------------------------------------------------------
    # Stage 2A: Stitch Pass 1 (`--dump-candidates`)
    # -----------------------------------------------------------------------
    stitch_script = work_root / "stage2_stitch" / "stitch_raccords.py"
    stitch_p1_dir = out_dir / "stitch_pass1"
    cands_json = out_dir / "seam_candidates.json"
    dump_min_area = float(args.dump_min_area)
    p1_cmd = [
        python_bin,
        str(stitch_script),
        "--extract-dir", str(extract_dir),
        "--out", str(stitch_p1_dir),
        "--dump-candidates", str(cands_json),
        "--dump-min-feuille-area-mm2", str(dump_min_area),
        "--jobs", str(args.cpu_workers),
    ]
    timings["stitch_pass1"] = _run_cmd(
        p1_cmd,
        log_path=out_dir / "stitch_pass1.log",
        env=env,
        stage_name="stitch_pass1",
    )

    # -----------------------------------------------------------------------
    # Stage 2B: Instant CPU `face_embed_cache` Seam Scoring (+ Tiny GPU Fallback)
    # -----------------------------------------------------------------------
    seam_scores_json = out_dir / "seam_embed_scores.json"
    score_script = work_root / "stage1b_embed" / "score_seams_embed.py"
    score_flags = detect_script_flags(score_script, python_bin)
    has_face_cache = (not args.no_face_cache) and (face_cache_dir / "manifest.json").exists()

    if has_face_cache and "--face-embed-cache" in score_flags:
        # Use @perf-optimizer-2's unified score_seams_embed --face-embed-cache (0 GPU on 100% hit, ~3-5% fallback!)
        # Note: omit --compile for small ROIs (<=16 cubes) where fallback is <100 seams (avoids ~60s compile tax!).
        sc_cmd = [
            python_bin,
            str(score_script),
            "--candidates", str(cands_json),
            "--output", str(seam_scores_json),
            "--scan-url", str(ct_source),
            "--model-type", "surface_model",
            "--surface-model-checkpoint", str(active_ckpt),
            "--face-embed-cache", str(face_cache_dir),
        ]
        if snapped.n_infer_cubes > 16:
            sc_cmd.append("--compile")
            if "--compile-mode" in score_flags:
                sc_cmd += ["--compile-mode", "default"]
        if "--channels-last-3d" in score_flags and not args.no_channels_last_3d:
            sc_cmd.append("--channels-last-3d")
        timings["score_seams_embed"] = _run_cmd(
            sc_cmd,
            log_path=out_dir / "score_seams_embed.log",
            env=env,
            stage_name="score_seams_face_cache",
        )
    elif has_face_cache:
        timings["score_seams_embed"] = _score_seams_via_face_cache_and_fallback(
            candidates_json=cands_json,
            face_cache_dir=face_cache_dir,
            out_scores_json=seam_scores_json,
            work_root=work_root,
            python_bin=python_bin,
            checkpoint=active_ckpt,
            ct_source=ct_source,
            stage1_zarr=stage1_zarr,
            out_dir=out_dir,
            env=env,
        )
    else:
        sc_cmd = [
            python_bin,
            str(score_script),
            "--candidates", str(cands_json),
            "--output", str(seam_scores_json),
            "--scan-url", str(ct_source),
            "--model-type", "surface_model",
            "--surface-model-checkpoint", str(active_ckpt),
            "--compile",
        ]
        if "--channels-last-3d" in score_flags and not args.no_channels_last_3d:
            sc_cmd.append("--channels-last-3d")
        if "--compile-mode" in score_flags:
            sc_cmd += ["--compile-mode", "default"]
        timings["score_seams_embed"] = _run_cmd(
            sc_cmd,
            log_path=out_dir / "score_seams_embed.log",
            env=env,
            stage_name="score_seams_embed",
        )

    # -----------------------------------------------------------------------
    # Stage 2C: Stitch Pass 2 (`v3.2` default + optional `v3.3` passthrough)
    # -----------------------------------------------------------------------
    stitch_dir = out_dir / "stitch"
    p2_cmd = [
        python_bin,
        str(stitch_script),
        "--extract-dir", str(extract_dir),
        "--out", str(stitch_dir),
        "--embed-seams", str(seam_scores_json),
        "--v32-stitch",
        "--rescue-embed-dist", "0.70",
        "--jobs", str(args.cpu_workers),
    ]
    if args.stitch_extra:
        p2_cmd.extend(shlex.split(args.stitch_extra))
    timings["stitch_pass2"] = _run_cmd(
        p2_cmd,
        log_path=out_dir / "stitch_pass2.log",
        env=env,
        stage_name="stitch_pass2",
    )

    # -----------------------------------------------------------------------
    # Stage 2D: Export (`--v32-remesh --n-unwraps 0`) + `verify_tifxyz`
    # -----------------------------------------------------------------------
    export_dir = out_dir / "export"
    export_script = work_root / "stage2_stitch" / "export_and_render.py"
    exp_cmd = [
        python_bin,
        str(export_script),
        "--stitch-dir", str(stitch_dir),
        "--out", str(export_dir),
        "--pred", str(stage1_zarr),
        "--v32-remesh",
        "--n-unwraps", "0",
        "--max-feuilles", str(args.export_max_feuilles),
        "--jobs", str(args.cpu_workers),
    ]
    timings["export_and_render"] = _run_cmd(
        exp_cmd,
        log_path=out_dir / "export_and_render.log",
        env=env,
        stage_name="export_and_render",
    )

    verify_script = work_root / "stage2_stitch" / "verify_tifxyz.py"
    if verify_script.exists():
        ver_cmd = [
            python_bin,
            str(verify_script),
            str(export_dir / "tifxyz"),
        ]
        timings["verify_tifxyz"] = _run_cmd(
            ver_cmd,
            log_path=out_dir / "verify_tifxyz.log",
            env=env,
            stage_name="verify_tifxyz",
        )

    # -----------------------------------------------------------------------
    # Stage 3: Accelerated GPU-Resident Studio Ink (`fast_studio.py`)
    # -----------------------------------------------------------------------
    if not args.skip_studio:
        st_cmd = [
            python_bin,
            str(_THIS_DIR / "fast_studio.py"),
            "--export-dir", str(export_dir),
            "--ct-url", str(ct_source),
            "--batch-size", str(args.studio_batch_size),
            "--max-feuilles", str(args.studio_max_feuilles),
            "--inductor-cache-dir", str(args.inductor_cache_dir),
        ]
        if args.studio_png_top_k is not None:
            st_cmd += ["--png-top-k", str(args.studio_png_top_k)]
        if args.studio_metrics_only:
            st_cmd.append("--metrics-only")
        timings["fast_studio"] = _run_cmd(
            st_cmd,
            log_path=out_dir / "fast_studio.log",
            env=env,
            stage_name="fast_studio",
        )

    total_wall = time.perf_counter() - t_all
    report = {
        "schema_version": 1,
        "out_dir": str(out_dir),
        "checkpoint_used": str(active_ckpt),
        "snapped_roi": {
            "requested_bbox": list(snapped.requested_bbox),
            "core_bbox": list(snapped.core_bbox),
            "infer_bbox": list(snapped.infer_bbox),
            "phase_zyx": list(snapped.phase_zyx),
            "n_target_cubes": snapped.n_target_cubes,
            "n_infer_cubes": snapped.n_infer_cubes,
        },
        "ct_source": ct_source,
        "using_local_ct_cache": using_local_ct,
        "total_wall_sec": round(total_wall, 3),
        "total_wall_min": round(total_wall / 60.0, 3),
        "speedup_vs_152m_baseline": round(152.0 / max(total_wall / 60.0, 1e-6), 2),
        "timings": timings,
    }
    (out_dir / "fast_refit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n[zband-loop] === COMPLETE in {report['total_wall_min']:.2f} min ({report['total_wall_sec']:.1f}s) "
        f"| {report['speedup_vs_152m_baseline']:.1f}x vs 152m baseline ===\n"
        + "\n".join(
            f"  - {k:24s}: {v['wall_sec']:7.2f}s ({v['wall_min']:5.2f}m)"
            for k, v in timings.items()
        ),
        flush=True,
    )
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Output directory for this Z-band refit run")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_SURFACE_MODEL_CKPT, help="Base or warm-start surface_model .pt")
    p.add_argument("--scan-url", default=DEFAULT_PHERC0211_CT_URL, help="Remote fallback L0 CT Zarr URL")
    p.add_argument("--scroll", default="PHerc0211")
    p.add_argument("--ct-cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local NVMe CT cache root")
    p.add_argument("--no-ct-cache", action="store_true", help="Force remote scan-url even if cached locally")

    # Region selection
    p.add_argument("--slab", choices=("A", "B"), default=None, help="Locked PHerc0211 benchmark slab (A=Z[7680,8960), B=Z[11520,12800))")
    p.add_argument("--z-band", type=int, nargs=2, metavar=("Z0", "Z1"), default=None)
    p.add_argument("--full-xy", action="store_true", help="Use full 0..7948 XY instead of active XY box for --z-band")
    p.add_argument("--bbox", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), default=None)
    p.add_argument("--pin-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    p.add_argument("--roi-size", type=int, nargs=3, default=[640, 1280, 1280], metavar=("SZ", "SY", "SX"))
    p.add_argument("--vol-bbox", type=int, nargs=6, default=list(PHERC0211_FULL_VOL_BBOX))
    p.add_argument("--halo-collar", action="store_true", help="Add 128-vx collar for bit-identical --patch-into")

    # Optional Stage 0: Micro-Finetune
    p.add_argument("--target-dir", type=Path, action="append", default=None, help="Targeted .npz patch dir (enables micro-FT)")
    p.add_argument("--anchor-dir", type=Path, action="append", default=None, help="ATLAS-15k anchor .npz dir")
    p.add_argument("--ft-mode", choices=("upper4", "lora"), default="upper4")
    p.add_argument("--ft-steps", type=int, default=150)
    p.add_argument("--ft-batch-size", type=int, default=6)
    p.add_argument("--ft-replay-ratio", type=float, default=0.50)
    p.add_argument("--ft-max-anchors", type=int, default=512)
    p.add_argument("--ft-compile", action="store_true")
    p.add_argument("--ft-extra", default="")

    # Stage 1+1B + Stage 2 + Studio tuning
    p.add_argument("--stride", type=int, default=96)
    p.add_argument("--infer-batch-size", type=int, default=24)
    p.add_argument("--compile-mode", default="auto", help="auto (default for ROI, max-autotune for full slab) | default | max-autotune-no-cudagraphs")
    p.add_argument("--no-channels-last-3d", action="store_true")
    p.add_argument("--no-face-cache", action="store_true")
    p.add_argument("--no-overlap-extract", action="store_true")
    p.add_argument("--extract-workers", type=int, default=16)
    p.add_argument("--cpu-workers", type=int, default=32)
    p.add_argument("--dump-min-area", type=float, default=20.0, help="Pass-1 min feuille area mm^2 for seam dump (0.0 scores 100%% of seams via face_embed_cache!)")
    p.add_argument("--export-max-feuilles", type=int, default=600)
    p.add_argument("--studio-batch-size", type=int, default=32)
    p.add_argument("--studio-max-feuilles", type=int, default=50)
    p.add_argument("--studio-png-top-k", type=int, default=None)
    p.add_argument("--studio-metrics-only", action="store_true")
    p.add_argument("--skip-studio", action="store_true")
    p.add_argument("--infer-extra", default="")
    p.add_argument("--stitch-extra", default="")
    p.add_argument("--inductor-cache-dir", default=DEFAULT_INDUCTOR_CACHE)
    p.add_argument("--python", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_zband_refit_loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
