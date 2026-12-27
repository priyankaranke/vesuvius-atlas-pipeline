#!/usr/bin/env python3
"""Fast Targeted ROI & Incremental Dirty-Tile Runner (Round-2 Turbo).

Enables ~2-5 minute end-to-end iteration loops on any localized region of a scroll
(e.g., a `:8910` dashboard pin, a failure-mode ROI, or dirty tiles after a Round-2
model/stitcher tweak), with exact global 640^3 cube & 128^3 Zarr chunk lattice
alignment and safe incremental patching (`--patch-into <full_run_dir>`).

Key capabilities:
  1. Accepts `--bbox Z0 Z1 Y0 Y1 X0 X1`, `--pin-xyz X Y Z`, or `--pins-json <path>`.
  2. Snaps requested ROI cleanly onto the global `(cube_size=640, chunk_size=128)`
     lattice, preserving `phase_zyx` so extracted cubes line up 1:1 with full-scroll
     cubes.
  3. Optionally adds a `128`-vx (1 Zarr chunk >= 32-vx halo) interior context collar
     (`--halo-collar`) so EVERY target cube in the ROI has 100% halo-complete
     context, making incremental `--patch-into` bit-identical to full-scroll extraction!
  4. Orchestrates the complete `infer_fused -> extract -> stitch(pass1) ->
     score_seams -> stitch(v3.2) -> export(v3.2) -> verify -> studio` pipeline with
     calibrated GH200 wall-clock ETA reporting (`--dry-run` safe).
  5. `patch_roi_into_full_run()` safely patches ONLY halo-complete matching cubes
     into an existing full-scroll `stage2_extract/` directory (with backup + atomic
     `extract_manifest.json` update), leaving all clean regions untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BBox6 = Tuple[int, int, int, int, int, int]

DEFAULT_PHERC0211_SCAN_URL = "https://dl.ash2txt.org/full-scrolls/PHerc0211/PHerc0211.zarr/0"
DEFAULT_PHERC0211_VOL_BBOX: BBox6 = (0, 14464, 0, 7808, 0, 8192)


@dataclass(frozen=True)
class SnappedROI:
    requested_bbox: BBox6
    core_bbox: BBox6           # Snapped to global 640-cube lattice (target region)
    infer_bbox: BBox6          # core_bbox (+ optional 128-vx collar for halo-complete patch)
    phase_zyx: Tuple[int, int, int]
    n_target_cubes: int
    n_infer_cubes: int
    cube_size: int
    chunk_size: int
    halo: int


def _snap_axis_to_lattice(
    lo: int,
    hi: int,
    *,
    vol_lo: int,
    vol_hi: int,
    step: int,
    phase: int = 0,
) -> Tuple[int, int]:
    """Snap `[lo, hi)` outward to lattice points `vol_lo + phase + k * step`, clamped to `[vol_lo, vol_hi]`."""
    lo_c = max(int(vol_lo), min(int(vol_hi), int(lo)))
    hi_c = max(lo_c + 1, min(int(vol_hi), int(hi)))

    # Build exact lattice ticks in [vol_lo, vol_hi] matching extract_fragments._axis_cube_bounds
    ticks: List[int] = [int(vol_lo)]
    p = int(phase) % int(step)
    cur = int(vol_lo) + (p if p > 0 else int(step))
    while cur < int(vol_hi):
        ticks.append(cur)
        cur += int(step)
    if ticks[-1] != int(vol_hi):
        ticks.append(int(vol_hi))

    snap_lo = max(t for t in ticks if t <= lo_c)
    snap_hi = min(t for t in ticks if t >= hi_c)
    if snap_hi <= snap_lo:
        idx = ticks.index(snap_lo)
        snap_hi = ticks[min(idx + 1, len(ticks) - 1)]
    return snap_lo, snap_hi


def _align_down(val: int, vol_lo: int, chunk: int) -> int:
    return vol_lo + ((val - vol_lo) // chunk) * chunk


def _align_up(val: int, vol_lo: int, vol_hi: int, chunk: int) -> int:
    rem = (val - vol_lo) % chunk
    if rem == 0:
        return min(vol_hi, val)
    return min(vol_hi, val + (chunk - rem))


def snap_roi_to_lattice(
    requested_bbox: BBox6,
    *,
    vol_bbox: BBox6 = DEFAULT_PHERC0211_VOL_BBOX,
    cube_size: int = 640,
    chunk_size: int = 128,
    halo: int = 32,
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
    halo_collar: bool = False,
) -> SnappedROI:
    """Snap a requested ROI to global 640^3 cube & 128^3 chunk boundaries.

    If `halo_collar=True`, expands `infer_bbox` by one `chunk_size` (128 vx >= halo)
    on every interior face that doesn't touch `vol_bbox`, so every target cube inside
    `core_bbox` has 100% halo-complete context (exact bit-identity for `--patch-into`).
    """
    vz0, vz1, vy0, vy1, vx0, vx1 = (int(v) for v in vol_bbox)
    pz, py, px = (int(phase_zyx[0]) % cube_size, int(phase_zyx[1]) % cube_size, int(phase_zyx[2]) % cube_size)

    cz0, cz1 = _snap_axis_to_lattice(requested_bbox[0], requested_bbox[1], vol_lo=vz0, vol_hi=vz1, step=cube_size, phase=pz)
    cy0, cy1 = _snap_axis_to_lattice(requested_bbox[2], requested_bbox[3], vol_lo=vy0, vol_hi=vy1, step=cube_size, phase=py)
    cx0, cx1 = _snap_axis_to_lattice(requested_bbox[4], requested_bbox[5], vol_lo=vx0, vol_hi=vx1, step=cube_size, phase=px)
    core_bbox: BBox6 = (cz0, cz1, cy0, cy1, cx0, cx1)

    if halo_collar:
        pad = max(int(chunk_size), int(halo))
        iz0 = max(vz0, _align_down(cz0 - pad, vz0, chunk_size)) if cz0 > vz0 else vz0
        iz1 = min(vz1, _align_up(cz1 + pad, vz0, vz1, chunk_size)) if cz1 < vz1 else vz1
        iy0 = max(vy0, _align_down(cy0 - pad, vy0, chunk_size)) if cy0 > vy0 else vy0
        iy1 = min(vy1, _align_up(cy1 + pad, vy0, vy1, chunk_size)) if cy1 < vy1 else vy1
        ix0 = max(vx0, _align_down(cx0 - pad, vx0, chunk_size)) if cx0 > vx0 else vx0
        ix1 = min(vx1, _align_up(cx1 + pad, vx0, vx1, chunk_size)) if cx1 < vx1 else vx1
        infer_bbox: BBox6 = (iz0, iz1, iy0, iy1, ix0, ix1)
    else:
        infer_bbox = core_bbox

    # Compute local phase_zyx inside infer_bbox so extract_fragments aligns to global cube boundaries!
    def _local_phase(infer_lo: int, vol_lo: int, phase_global: int) -> int:
        # First global cube boundary strictly > infer_lo
        p_glob = phase_global % cube_size
        offset_from_anchor = (infer_lo - (vol_lo + p_glob)) % cube_size
        return (cube_size - offset_from_anchor) % cube_size

    roi_phase = (
        _local_phase(infer_bbox[0], vz0, pz),
        _local_phase(infer_bbox[2], vy0, py),
        _local_phase(infer_bbox[4], vx0, px),
    )

    def _count_cubes(lo: int, hi: int, local_p: int) -> int:
        length = hi - lo
        if length <= 0:
            return 0
        if local_p > 0:
            rem = max(0, length - local_p)
            return 1 + math.ceil(rem / cube_size)
        return math.ceil(length / cube_size)

    n_target = (
        _count_cubes(cz0, cz1, _local_phase(cz0, vz0, pz))
        * _count_cubes(cy0, cy1, _local_phase(cy0, vy0, py))
        * _count_cubes(cx0, cx1, _local_phase(cx0, vx0, px))
    )
    n_infer = (
        _count_cubes(infer_bbox[0], infer_bbox[1], roi_phase[0])
        * _count_cubes(infer_bbox[2], infer_bbox[3], roi_phase[1])
        * _count_cubes(infer_bbox[4], infer_bbox[5], roi_phase[2])
    )
    return SnappedROI(
        requested_bbox=tuple(int(v) for v in requested_bbox),  # type: ignore[arg-type]
        core_bbox=core_bbox,
        infer_bbox=infer_bbox,
        phase_zyx=roi_phase,
        n_target_cubes=int(n_target),
        n_infer_cubes=int(n_infer),
        cube_size=int(cube_size),
        chunk_size=int(chunk_size),
        halo=int(halo),
    )


def bbox_from_pin_xyz(
    x: float,
    y: float,
    z: float,
    size_zyx: Tuple[int, int, int] = (640, 1280, 1280),
) -> BBox6:
    """Create a centered `(z0, z1, y0, y1, x0, x1)` bbox around a `:8910` dashboard `(x, y, z)` pin."""
    sz, sy, sx = (int(v) for v in size_zyx)
    zc, yc, xc = int(round(z)), int(round(y)), int(round(x))
    return (
        zc - sz // 2,
        zc - sz // 2 + sz,
        yc - sy // 2,
        yc - sy // 2 + sy,
        xc - sx // 2,
        xc - sx // 2 + sx,
    )


def load_pin_xyz_from_json(pins_json: Path, pin_index: int = 0) -> Tuple[float, float, float]:
    """Load `(x, y, z)` pin coordinates from dashboard `:8910` pin JSON schemas."""
    raw = json.loads(Path(pins_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "pins" in raw and isinstance(raw["pins"], list):
            entry = raw["pins"][pin_index]
        else:
            entry = raw
    elif isinstance(raw, list):
        entry = raw[pin_index]
    else:
        raise ValueError(f"Unsupported pins JSON structure in {pins_json}")

    if isinstance(entry, dict):
        if "xyz" in entry and len(entry["xyz"]) == 3:
            return float(entry["xyz"][0]), float(entry["xyz"][1]), float(entry["xyz"][2])
        if all(k in entry for k in ("x", "y", "z")):
            return float(entry["x"]), float(entry["y"]), float(entry["z"])
        if "zyx" in entry and len(entry["zyx"]) == 3:
            return float(entry["zyx"][2]), float(entry["zyx"][1]), float(entry["zyx"][0])
    raise ValueError(f"Could not extract (x, y, z) from pin entry {entry!r}")


def estimate_roi_runtime_sec(
    snapped: SnappedROI,
    *,
    model_kind: str = "surface_model",
    stride: int = 96,
    active_fg_frac: float = 0.65,
    use_face_cache: bool = True,
    run_studio: bool = True,
) -> Dict[str, float]:
    """Calibrated GH200 wall-clock ETA model for an ROI iteration."""
    z0, z1, y0, y1, x0, x1 = snapped.infer_bbox
    nz = max(1, math.ceil((z1 - z0) / stride) + 1)
    ny = max(1, math.ceil((y1 - y0) / stride) + 1)
    nx = max(1, math.ceil((x1 - x0) / stride) + 1)
    total_tiles = nz * ny * nx
    ran_tiles = int(round(total_tiles * active_fg_frac))

    # Measured GH200 Phase 2.5 / Phase 4 rates
    blk_per_sec = 25.1 if model_kind == "surface_model" else 52.1
    stage1_load_s = 14.0
    stage1_infer_s = stage1_load_s + (ran_tiles / blk_per_sec)

    # Measured Phase 2 extract speed: ~2.0s/cube effective across 16 workers + 4s startup
    extract_s = 4.0 + snapped.n_infer_cubes * 1.4
    stitch_p1_s = 2.5 + snapped.n_infer_cubes * 0.25

    # Seam scoring: face cache < 2s vs GPU score_seams_embed (~15-35s for 4-8 cubes)
    seam_score_s = 2.0 if use_face_cache else (12.0 + snapped.n_infer_cubes * 2.5)
    stitch_p2_s = 2.5 + snapped.n_infer_cubes * 0.25
    export_s = 8.0 + snapped.n_target_cubes * 2.5
    studio_s = (18.0 + snapped.n_target_cubes * 3.5) if run_studio else 0.0

    total_s = stage1_infer_s + extract_s + stitch_p1_s + seam_score_s + stitch_p2_s + export_s + studio_s
    return {
        "total_tiles": float(total_tiles),
        "est_active_tiles": float(ran_tiles),
        "stage1_fused_s": round(stage1_infer_s, 1),
        "extract_s": round(extract_s, 1),
        "stitch_pass1_s": round(stitch_p1_s, 1),
        "seam_score_s": round(seam_score_s, 1),
        "stitch_pass2_s": round(stitch_p2_s, 1),
        "export_s": round(export_s, 1),
        "studio_s": round(studio_s, 1),
        "total_s": round(total_s, 1),
        "total_min": round(total_s / 60.0, 2),
    }


def _cube_global_core_and_read(
    manifest: Dict[str, Any],
    cube_id: Tuple[int, int, int],
) -> Tuple[BBox6, BBox6]:
    """Compute exact global core and halo-clamped read bounds for a cube in a manifest."""
    from slab_streamer import axis_cube_bounds

    oz, oy, ox = (int(v) for v in manifest["origin_zyx"])
    Z, Y, X = (int(v) for v in manifest["shape_zyx"])
    cs = int(manifest["cube_size"])
    halo = int(manifest["halo"])
    pz, py, px = (int(v) for v in manifest.get("phase_zyx", [0, 0, 0]))

    zb = axis_cube_bounds(Z, cs, pz)
    yb = axis_cube_bounds(Y, cs, py)
    xb = axis_cube_bounds(X, cs, px)
    cz, cy, cx = cube_id
    lz0, lz1 = zb[cz]
    ly0, ly1 = yb[cy]
    lx0, lx1 = xb[cx]
    core_g: BBox6 = (oz + lz0, oz + lz1, oy + ly0, oy + ly1, ox + lx0, ox + lx1)
    read_g: BBox6 = (
        oz + max(0, lz0 - halo),
        oz + min(Z, lz1 + halo),
        oy + max(0, ly0 - halo),
        oy + min(Y, ly1 + halo),
        ox + max(0, lx0 - halo),
        ox + min(X, lx1 + halo),
    )
    return core_g, read_g


def patch_roi_into_full_run(
    roi_extract_dir: Path,
    full_extract_dir: Path,
    *,
    allow_boundary_clamped: bool = False,
    backup: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Safely patch halo-complete extracted cubes from an ROI run into a full-scroll run.

    Matches cubes strictly by exact global `core_bounds_zyx`. By default, refuses to
    overwrite a full-scroll cube with an ROI boundary cube whose `read_bounds_global`
    was clamped shorter than the full run's `read_bounds_global` (preventing any
    halo truncation artifact!).

    Also rewrites the patched cube's `cube_id` metadata inside the copied `.npz` when
    the ROI's local `(rcz, rcy, rcx)` differs from the full run's `(fcz, fcy, fcx)`,
    and atomically updates `full_extract_dir/extract_manifest.json`.
    """
    import numpy as np

    roi_dir = Path(roi_extract_dir)
    full_dir = Path(full_extract_dir)
    roi_manifest = json.loads((roi_dir / "extract_manifest.json").read_text(encoding="utf-8"))
    full_manifest = json.loads((full_dir / "extract_manifest.json").read_text(encoding="utf-8"))

    # Index full-run cubes by exact global core_bounds_zyx
    full_by_core: Dict[BBox6, Tuple[Dict[str, Any], BBox6]] = {}
    for rec in full_manifest.get("cubes", []):
        cid = tuple(int(v) for v in rec["cube_id"])
        core_g, read_g = _cube_global_core_and_read(full_manifest, cid)  # type: ignore[arg-type]
        full_by_core[core_g] = (rec, read_g)

    patched: List[Dict[str, Any]] = []
    skipped_boundary: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []

    backup_dir = full_dir / f".patch_backup_{int(time.time())}"
    full_cubes_by_id: Dict[Tuple[int, int, int], Dict[str, Any]] = {
        tuple(int(v) for v in r["cube_id"]): dict(r)  # type: ignore[misc]
        for r in full_manifest.get("cubes", [])
    }

    for r_rec in roi_manifest.get("cubes", []):
        rcid = tuple(int(v) for v in r_rec["cube_id"])
        rcore_g, rread_g = _cube_global_core_and_read(roi_manifest, rcid)  # type: ignore[arg-type]
        if rcore_g not in full_by_core:
            unmatched.append({"roi_cube_id": list(rcid), "core_global": list(rcore_g)})
            continue

        f_rec, fread_g = full_by_core[rcore_g]
        fcid = tuple(int(v) for v in f_rec["cube_id"])
        halo_complete = (rread_g == fread_g)
        if not halo_complete and not allow_boundary_clamped:
            skipped_boundary.append(
                {
                    "roi_cube_id": list(rcid),
                    "full_cube_id": list(fcid),
                    "roi_read_global": list(rread_g),
                    "full_read_global": list(fread_g),
                }
            )
            continue

        entry = {
            "roi_cube_id": list(rcid),
            "full_cube_id": list(fcid),
            "core_global": list(rcore_g),
            "halo_complete": halo_complete,
            "n_fragments": int(r_rec.get("n_fragments", 0)),
        }
        patched.append(entry)

        if not dry_run:
            src_npz = roi_dir / r_rec["file"]
            dst_npz = full_dir / f_rec["file"]
            if backup and dst_npz.exists():
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst_npz, backup_dir / dst_npz.name)

            # Rewrite cube_id inside meta_json so full-run stitching sees exact (fcz, fcy, fcx)
            with np.load(src_npz, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files if k != "meta_json"}
                cmeta = json.loads(str(data["meta_json"]))
            cmeta["cube_id"] = list(fcid)
            tmp_npz = dst_npz.with_name(dst_npz.stem + ".tmp.npz")
            np.savez_compressed(tmp_npz, meta_json=np.array(json.dumps(cmeta)), **arrays)
            os.replace(tmp_npz, dst_npz)

            updated_rec = dict(r_rec)
            updated_rec["cube_id"] = list(fcid)
            updated_rec["file"] = f_rec["file"]
            full_cubes_by_id[fcid] = updated_rec  # type: ignore[index]

    if not dry_run and patched:
        new_cubes = sorted(full_cubes_by_id.values(), key=lambda r: tuple(r["cube_id"]))
        new_manifest = dict(full_manifest)
        new_manifest["cubes"] = new_cubes
        summary = dict(new_manifest.get("summary", {}))
        summary["n_cubes_nonempty"] = sum(1 for r in new_cubes if int(r.get("n_fragments", 0)) > 0)
        summary["n_fragments_total"] = sum(int(r.get("n_fragments", 0)) for r in new_cubes)
        summary["n_splits_total"] = sum(int(r.get("n_splits", 0)) for r in new_cubes)
        summary["last_roi_patch"] = {
            "roi_extract_dir": str(roi_dir),
            "n_patched_cubes": len(patched),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        new_manifest["summary"] = summary
        if backup:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(full_dir / "extract_manifest.json", backup_dir / "extract_manifest.json")
        tmp_m = full_dir / "extract_manifest.json.tmp"
        tmp_m.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        os.replace(tmp_m, full_dir / "extract_manifest.json")

    return {
        "dry_run": dry_run,
        "n_patched": len(patched),
        "n_skipped_boundary": len(skipped_boundary),
        "n_unmatched": len(unmatched),
        "patched": patched,
        "skipped_boundary": skipped_boundary,
        "unmatched": unmatched,
        "backup_dir": str(backup_dir) if (backup and not dry_run and patched) else None,
    }


def build_roi_pipeline_commands(
    snapped: SnappedROI,
    *,
    work_root: Path,
    out_dir: Path,
    python_bin: str = sys.executable,
    scan_url: str = DEFAULT_PHERC0211_SCAN_URL,
    surface_model_ckpt: Optional[str] = None,
    weights_path: Optional[str] = None,
    head_ckpt: Optional[str] = None,
    studio_ckpt: Optional[str] = None,
    batch_size: int = 16,
    jobs: int = 16,
    skip_studio: bool = False,
    use_face_cache: bool = True,
    channels_last_3d: bool = False,
    compile_mode: str = "default",
    tta: str = "none",
    tta_z_min: int = -1,
) -> List[Tuple[str, List[str]]]:
    """Build exact production CLI steps for a targeted ROI iteration."""
    out = Path(out_dir)
    s1_zarr = out / "stage1.zarr"
    aff_zarr = out / "embed_aff.zarr"
    face_cache_dir = out / "face_embed_cache"
    ext_dir = out / "stage2_extract"
    st1_dir = out / "stage2_stitch_p1"
    st2_dir = out / "stage2_stitch_v32"
    exp_dir = out / "stage2_export"
    cand_json = out / "seam_candidates.json"
    scores_json = out / "seam_embed_scores.json"

    b = snapped.infer_bbox
    phase_str = ",".join(str(v) for v in snapped.phase_zyx)

    cmd_s1 = [
        python_bin,
        str(work_root / "stage1_infer" / "infer_fused.py"),
        "--scan-url", scan_url,
        "--bbox", *(str(v) for v in b),
        "--output", str(s1_zarr),
        "--embed-output", str(aff_zarr),
        "--batch-size", str(batch_size),
        "--clevel", "1",
        "--write-workers", "8",
        "--compile",
        "--compile-mode", str(compile_mode),
        "--resume",
    ]
    if channels_last_3d:
        cmd_s1 += ["--channels-last-3d"]
    if tta and tta != "none":
        cmd_s1 += ["--tta", str(tta)]
        if int(tta_z_min) >= 0:
            cmd_s1 += ["--tta-z-min", str(int(tta_z_min))]
    if use_face_cache:
        cmd_s1 += [
            "--face-embed-cache", str(face_cache_dir),
            "--face-cache-cube-size", str(snapped.cube_size),
            "--face-cache-phase-zyx", phase_str,
        ]
    if surface_model_ckpt:
        cmd_s1 += ["--surface-model-checkpoint", str(surface_model_ckpt)]
    else:
        if weights_path:
            cmd_s1 += ["--weights-path", str(weights_path)]
        if head_ckpt:
            cmd_s1 += ["--head-checkpoint", str(head_ckpt)]

    cmd_extract = [
        python_bin,
        str(work_root / "stage2_stitch" / "extract_fragments.py"),
        "--pred", str(s1_zarr),
        "--embed-affinity", str(aff_zarr),
        "--out", str(ext_dir),
        "--cube-size", str(snapped.cube_size),
        "--halo", str(snapped.halo),
        "--phase-zyx", phase_str,
        "--jobs", str(jobs),
    ]

    cmd_stitch_p1 = [
        python_bin,
        str(work_root / "stage2_stitch" / "stitch_raccords.py"),
        "--extract-dir", str(ext_dir),
        "--out", str(st1_dir),
        "--dump-candidates", str(cand_json),
        "--jobs", str(jobs),
    ]

    cmd_score = [
        python_bin,
        str(work_root / "stage1b_embed" / "score_seams_embed.py"),
        "--candidates", str(cand_json),
        "--scan-url", scan_url,
        "--output", str(scores_json),
        "--batch-size", str(batch_size),
    ]
    if use_face_cache:
        cmd_score += ["--face-embed-cache", str(face_cache_dir)]
    if channels_last_3d:
        cmd_score += ["--channels-last-3d"]
    if surface_model_ckpt:
        cmd_score += ["--surface-model-checkpoint", str(surface_model_ckpt)]
    elif head_ckpt:
        cmd_score += ["--head-checkpoint", str(head_ckpt)]

    cmd_stitch_p2 = [
        python_bin,
        str(work_root / "stage2_stitch" / "stitch_raccords.py"),
        "--extract-dir", str(ext_dir),
        "--out", str(st2_dir),
        "--embed-seams", str(scores_json),
        "--v32-stitch",
        "--jobs", str(jobs),
    ]

    cmd_export = [
        python_bin,
        str(work_root / "stage2_stitch" / "export_and_render.py"),
        "--stitch-dir", str(st2_dir),
        "--out", str(exp_dir),
        "--pred", str(s1_zarr),
        "--ct-url", scan_url,
        "--v32-remesh",
        "--jobs", str(jobs),
    ]

    steps: List[Tuple[str, List[str]]] = [
        ("stage1_fused", cmd_s1),
        ("extract_fragments", cmd_extract),
        ("stitch_pass1", cmd_stitch_p1),
        ("score_seams", cmd_score),
        ("stitch_v32", cmd_stitch_p2),
        ("export_v32", cmd_export),
    ]

    if not skip_studio:
        cmd_studio = [
            python_bin,
            str(work_root / "studio_infer" / "run_studio_on_feuilles.py"),
            "--export-dir", str(exp_dir),
            "--ct-url", scan_url,
        ]
        if studio_ckpt:
            cmd_studio += ["--checkpoint", str(studio_ckpt)]
        steps.append(("studio_ink", cmd_studio))

    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast targeted ROI & incremental dirty-tile runner (Round-2 Turbo).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bbox", nargs=6, type=int, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    src.add_argument("--pin-xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help=":8910 dashboard pin in XYZ order")
    src.add_argument("--pins-json", type=str, help="Path to :8910 pins JSON file")
    ap.add_argument("--pin-index", type=int, default=0, help="Pin index in --pins-json (default: 0)")
    ap.add_argument("--size-zyx", nargs=3, type=int, default=[640, 1280, 1280], help="ROI size around pin (default: 640 1280 1280)")
    ap.add_argument("--vol-bbox", nargs=6, type=int, default=list(DEFAULT_PHERC0211_VOL_BBOX), help="Full-scroll volume bbox")
    ap.add_argument("--phase-zyx", type=str, default="0,0,0", help="Global cube-lattice phase offset")
    ap.add_argument("--cube-size", type=int, default=640)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--halo", type=int, default=32)
    ap.add_argument("--halo-collar", action="store_true", help="Add 128-vx interior collar so target cubes are 100%% halo-complete for --patch-into")
    ap.add_argument("--out", required=True, help="Output directory for this ROI iteration")
    ap.add_argument("--scan-url", default=DEFAULT_PHERC0211_SCAN_URL)
    ap.add_argument("--surface-model-checkpoint", default=None)
    ap.add_argument("--weights-path", default=None)
    ap.add_argument("--head-checkpoint", default=None)
    ap.add_argument("--studio-checkpoint", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--channels-last-3d", action="store_true")
    ap.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"),
        default="default",
    )
    ap.add_argument("--no-face-cache", action="store_true")
    ap.add_argument("--tta", type=str, default="none")
    ap.add_argument("--tta-z-min", type=int, default=-1)
    ap.add_argument("--skip-studio", action="store_true")
    ap.add_argument("--patch-into", type=str, default=None, help="Optional full-scroll stage2_extract/ dir to incrementally patch")
    ap.add_argument("--dry-run", action="store_true", help="Print snapped lattice plan, ETA, and commands without executing")
    args = ap.parse_args()

    vol_bbox: BBox6 = tuple(int(v) for v in args.vol_bbox)  # type: ignore[assignment]
    if args.bbox is not None:
        req_bbox: BBox6 = tuple(int(v) for v in args.bbox)  # type: ignore[assignment]
    elif args.pin_xyz is not None:
        req_bbox = bbox_from_pin_xyz(args.pin_xyz[0], args.pin_xyz[1], args.pin_xyz[2], tuple(args.size_zyx))  # type: ignore[arg-type]
    else:
        px, py, pz = load_pin_xyz_from_json(Path(args.pins_json), args.pin_index)
        req_bbox = bbox_from_pin_xyz(px, py, pz, tuple(args.size_zyx))  # type: ignore[arg-type]

    phase_parts = tuple(int(v.strip()) for v in args.phase_zyx.split(","))
    if len(phase_parts) != 3:
        raise ValueError(f"--phase-zyx must have 3 ints, got {args.phase_zyx!r}")

    halo_collar = bool(args.halo_collar or args.patch_into is not None)
    snapped = snap_roi_to_lattice(
        req_bbox,
        vol_bbox=vol_bbox,
        cube_size=args.cube_size,
        chunk_size=args.chunk_size,
        halo=args.halo,
        phase_zyx=phase_parts,  # type: ignore[arg-type]
        halo_collar=halo_collar,
    )
    model_kind = "surface_model" if args.surface_model_checkpoint else "atlas_mini_h"
    eta = estimate_roi_runtime_sec(snapped, model_kind=model_kind, run_studio=not args.skip_studio)

    work_root = Path(__file__).resolve().parent.parent
    steps = build_roi_pipeline_commands(
        snapped,
        work_root=work_root,
        out_dir=Path(args.out),
        scan_url=args.scan_url,
        surface_model_ckpt=args.surface_model_checkpoint,
        weights_path=args.weights_path,
        head_ckpt=args.head_checkpoint,
        studio_ckpt=args.studio_checkpoint,
        batch_size=args.batch_size,
        jobs=args.jobs,
        skip_studio=args.skip_studio,
        use_face_cache=not args.no_face_cache,
        channels_last_3d=args.channels_last_3d,
        compile_mode=args.compile_mode,
        tta=args.tta,
        tta_z_min=args.tta_z_min,
    )

    plan = {
        "snapped_roi": asdict(snapped),
        "eta_gh200": eta,
        "patch_into": args.patch_into,
        "steps": [{"name": name, "cmd": cmd} for name, cmd in steps],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    out_p = Path(args.out)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "roi_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for name, cmd in steps:
        t0 = time.perf_counter()
        print(f"[roi-iter] === {name} ===\n  {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, env=env)
        print(f"[roi-iter] {name} finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.patch_into:
        patch_res = patch_roi_into_full_run(out_p / "stage2_extract", Path(args.patch_into))
        (out_p / "patch_report.json").write_text(json.dumps(patch_res, indent=2), encoding="utf-8")
        print(f"[roi-iter] Patched {patch_res['n_patched']} halo-complete cubes into {args.patch_into}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
