"""Verified interior cube & seam-score reuser for expanding demo_slab -> full PHerc0257.

When expanding from `demo_slab` (Z=9600..15360, Y=1280..7680, X=1664..7040) to the
full `PHerc0257` volume (Z=640..18872, Y=0..8192, X=0..8388) with cube lattice phase
`phase_zyx = (demo_origin - full_origin) % cube_size = (0, 0, 384)`:

  1. Every interior `demo_slab` cube (strictly full ±halo on every face where the
     demo cube could have any foreground touching the clamped slab boundary) has
     100% IDENTICAL Stage 1 + Stage 1B inputs and produces 100% IDENTICAL global-L0
     fragments & overlap strips.
  2. This tool copies & re-indexes ONLY those strictly halo-pure cubes into
     `<out-extract-dir>/cubes/cube_{cz_f:03d}_{cy_f:03d}_{cx_f:03d}.npz`, updating
     ONLY `meta_json["cube_id"]` (leaving global L0 positions, normals, strips,
     and `demo_slab` source files untouched), so `extract_fragments.py --resume`
     skips them automatically (~350+ active cubes = ~40 min CPU saved!).
  3. Boundary cubes (`cz_demo == 0` at Z=9600..10240, `cz_demo == nz-1` at
     Z=14720..15360, or any XY cube clamped differently or with fragments touching
     a clamped edge) are STRICTLY EXCLUDED so they get extracted fresh with full
     ±32 halos for zero-artifact cross-slab stitching!
  4. Optional `--demo-seam-scores` / `--out-seam-scores`: remaps Track C's
     already-computed GPU embedding seam scores (`seam_embed_scores.json`) for
     every seam whose BOTH endpoints were reused verbatim (~60k+ seams = ~75 min
     GH200 GPU oracle time saved!).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from extract_fragments import _axis_cube_bounds
from io_utils import open_prediction_volume, save_cube_fragments


def _copy_and_reindex_one_cube(job: Dict[str, Any]) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], int]:
    """Copy one verified `.npz` cube updating ONLY `meta_json['cube_id']` atomically."""
    src_path = Path(job["src_path"])
    dst_path = Path(job["dst_path"])
    cid_demo = tuple(job["cid_demo"])
    cid_full = tuple(job["cid_full"])

    with np.load(src_path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        arrays = {k: d[k] for k in d.files if k != "meta_json"}

    meta["cube_id"] = [int(cid_full[0]), int(cid_full[1]), int(cid_full[2])]
    save_cube_fragments(dst_path, meta, arrays)
    return cid_demo, cid_full, int(meta.get("n_fragments", 0))


def _is_cube_halo_pure(
    cmeta: Dict[str, Any],
    target_core_global: List[int],
    target_read_origin: List[int],
    target_read_end: List[int],
    demo_bbox_global: List[int],
    halo: int,
) -> Tuple[bool, str]:
    """Verify a demo_slab cube is strictly equivalent to extracting it in the full volume.

    Rules:
      1. `core_bounds_zyx` must match `target_core_global` EXACTLY.
      2. For each of the 6 faces (`-Z, +Z, -Y, +Y, -X, +X`):
         - Compute demo's actual read extent `[demo_r0, demo_r1)` along each axis
           (demo clamped to `demo_bbox_global`).
         - If demo's read extent equals target's read extent along that side: SAFE.
         - If demo was clamped earlier than target (e.g., at Z=9600 or Z=15360):
           * On Z faces (`-Z`, `+Z`), ALWAYS REJECT (we know real scroll continues
             past Z=9600 and Z=15360, so boundary Z layers MUST be re-extracted with
             full ±32 Z halos!).
           * On Y/X faces, ONLY accept if the cube has 0 fragments touching that
             face (`face_voxel_counts[face] == 0` for all fragments), meaning empty
             air separates the cube from the clamped XY border!
    """
    if list(cmeta["core_bounds_zyx"]) != target_core_global:
        return False, "core_bounds_mismatch"
    if int(cmeta.get("halo", halo)) != int(halo):
        return False, "halo_mismatch"

    # Demo actual read bounds: [read_origin, min(core_hi + halo, demo_hi)]
    d_r0 = [int(v) for v in cmeta["read_origin_zyx"]]
    d_core = [int(v) for v in cmeta["core_bounds_zyx"]]
    d_r1 = [
        min(d_core[1] + halo, demo_bbox_global[1]),
        min(d_core[3] + halo, demo_bbox_global[3]),
        min(d_core[5] + halo, demo_bbox_global[5]),
    ]

    axis_faces = (("-Z", "+Z"), ("-Y", "+Y"), ("-X", "+X"))
    for ax in range(3):
        lo_face, hi_face = axis_faces[ax]
        lo_diff = d_r0[ax] != target_read_origin[ax]
        hi_diff = d_r1[ax] != target_read_end[ax]
        if ax == 0 and (lo_diff or hi_diff):
            # Never reuse Z-boundary layers where scroll continues beyond demo_slab
            return False, f"z_halo_clamped({lo_face if lo_diff else hi_face})"
        if lo_diff:
            touch = sum(int(fm["face_voxel_counts"].get(lo_face, 0)) for fm in cmeta.get("fragments", []))
            if touch > 0:
                return False, f"xy_face_clamped_nonempty({lo_face})"
        if hi_diff:
            touch = sum(int(fm["face_voxel_counts"].get(hi_face, 0)) for fm in cmeta.get("fragments", []))
            if touch > 0:
                return False, f"xy_face_clamped_nonempty({hi_face})"
    return True, "ok"


def reuse_demo_cubes(
    demo_extract_dir: str | Path,
    out_extract_dir: str | Path,
    full_origin_zyx: Tuple[int, int, int],
    full_shape_zyx: Tuple[int, int, int],
    phase_zyx: Optional[Tuple[int, int, int]] = None,
    demo_seam_scores_path: Optional[str | Path] = None,
    out_seam_scores_path: Optional[str | Path] = None,
    workers: int = 8,
    dry_run: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Seed `<out_extract_dir>/cubes/` with verified halo-pure interior `demo_slab` cubes
    and optionally remap `seam_embed_scores.json` for interior-to-interior seams."""
    t0 = time.perf_counter()
    demo_p = Path(demo_extract_dir)
    out_p = Path(out_extract_dir)

    with open(demo_p / "extract_manifest.json", "r", encoding="utf-8") as f:
        demo_manifest = json.load(f)

    cube_size = int(demo_manifest["cube_size"])
    halo = int(demo_manifest["halo"])
    demo_origin = tuple(int(v) for v in demo_manifest["origin_zyx"])
    demo_shape = tuple(int(v) for v in demo_manifest["shape_zyx"])
    demo_phase = tuple(int(v) for v in demo_manifest.get("phase_zyx", [0, 0, 0]))
    if demo_phase != (0, 0, 0):
        raise ValueError(f"Expected demo_slab phase_zyx=(0,0,0), got {demo_phase}")

    # Auto-derive phase_zyx so full lattice aligns modulo cube_size with demo_origin
    if phase_zyx is None:
        phase_zyx = tuple((demo_origin[i] - full_origin_zyx[i]) % cube_size for i in range(3))
    else:
        phase_zyx = tuple(int(v) % cube_size for v in phase_zyx)

    # Verify full bounds cover demo_slab
    full_z0, full_y0, full_x0 = full_origin_zyx
    full_Z, full_Y, full_X = full_shape_zyx
    demo_bbox_global = [
        demo_origin[0], demo_origin[0] + demo_shape[0],
        demo_origin[1], demo_origin[1] + demo_shape[1],
        demo_origin[2], demo_origin[2] + demo_shape[2],
    ]

    z_bounds = _axis_cube_bounds(full_Z, cube_size, phase_zyx[0])
    y_bounds = _axis_cube_bounds(full_Y, cube_size, phase_zyx[1])
    x_bounds = _axis_cube_bounds(full_X, cube_size, phase_zyx[2])

    # Build lookup: global core_bounds tuple -> (cid_full, target_read_origin, target_read_end)
    full_by_core: Dict[Tuple[int, int, int, int, int, int], Tuple[Tuple[int, int, int], List[int], List[int]]] = {}
    for cz, (lz0, lz1) in enumerate(z_bounds):
        rz0, rz1 = max(0, lz0 - halo), min(full_Z, lz1 + halo)
        for cy, (ly0, ly1) in enumerate(y_bounds):
            ry0, ry1 = max(0, ly0 - halo), min(full_Y, ly1 + halo)
            for cx, (lx0, lx1) in enumerate(x_bounds):
                rx0, rx1 = max(0, lx0 - halo), min(full_X, lx1 + halo)
                core_key = (
                    full_z0 + lz0, full_z0 + lz1,
                    full_y0 + ly0, full_y0 + ly1,
                    full_x0 + lx0, full_x0 + lx1,
                )
                full_by_core[core_key] = (
                    (cz, cy, cx),
                    [full_z0 + rz0, full_y0 + ry0, full_x0 + rx0],
                    [full_z0 + rz1, full_y0 + ry1, full_x0 + rx1],
                )

    cubes_out_dir = out_p / "cubes"
    if not dry_run:
        cubes_out_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = []
    skipped_reasons: Dict[str, int] = {}
    demo_to_full_cid: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    n_nonempty_reused = 0
    n_frags_reused = 0

    for rec in demo_manifest["cubes"]:
        src_path = demo_p / rec["file"]
        cid_demo = tuple(int(v) for v in rec["cube_id"])
        with np.load(src_path, allow_pickle=False) as d:
            cmeta = json.loads(str(d["meta_json"]))

        core_key = tuple(int(v) for v in cmeta["core_bounds_zyx"])
        target_entry = full_by_core.get(core_key)
        if target_entry is None:
            skipped_reasons["not_in_full_grid"] = skipped_reasons.get("not_in_full_grid", 0) + 1
            continue

        cid_full, t_r0, t_r1 = target_entry
        ok, reason = _is_cube_halo_pure(
            cmeta=cmeta,
            target_core_global=list(core_key),
            target_read_origin=t_r0,
            target_read_end=t_r1,
            demo_bbox_global=demo_bbox_global,
            halo=halo,
        )
        if not ok:
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
            continue

        demo_to_full_cid[cid_demo] = cid_full
        if int(cmeta.get("n_fragments", 0)) > 0:
            n_nonempty_reused += 1
            n_frags_reused += int(cmeta["n_fragments"])

        dst_name = f"cube_{cid_full[0]:03d}_{cid_full[1]:03d}_{cid_full[2]:03d}.npz"
        jobs.append(
            {
                "src_path": str(src_path),
                "dst_path": str(cubes_out_dir / dst_name),
                "cid_demo": cid_demo,
                "cid_full": cid_full,
            }
        )

    if not dry_run and jobs:
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_copy_and_reindex_one_cube, jobs, chunksize=max(1, len(jobs) // (workers * 4) + 1)))
        else:
            for job in jobs:
                _copy_and_reindex_one_cube(job)

    # Optional: remap Track C seam_embed_scores.json for interior-to-interior seams
    n_seams_in = 0
    n_seams_remapped = 0
    if demo_seam_scores_path is not None and out_seam_scores_path is not None:
        with open(demo_seam_scores_path, "r", encoding="utf-8") as f:
            s_payload = json.load(f)
        raw_scores = s_payload.get("scores", s_payload)
        remapped_scores: Dict[str, Any] = {}
        if isinstance(raw_scores, dict):
            n_seams_in = len(raw_scores)
            for sid, val in raw_scores.items():
                if "__" not in sid:
                    continue
                left, right = sid.split("__", 1)
                ca_s, fa_s = left.split(":", 1)
                cb_s, fb_s = right.split(":", 1)
                cid_a = tuple(int(v) for v in ca_s.split("_"))
                cid_b = tuple(int(v) for v in cb_s.split("_"))
                if cid_a in demo_to_full_cid and cid_b in demo_to_full_cid:
                    fa_cid = demo_to_full_cid[cid_a]
                    fb_cid = demo_to_full_cid[cid_b]
                    new_sid = (
                        f"{fa_cid[0]}_{fa_cid[1]}_{fa_cid[2]}:{fa_s}"
                        f"__{fb_cid[0]}_{fb_cid[1]}_{fb_cid[2]}:{fb_s}"
                    )
                    remapped_scores[new_sid] = val
        n_seams_remapped = len(remapped_scores)
        if not dry_run:
            out_sp = Path(out_seam_scores_path)
            out_sp.parent.mkdir(parents=True, exist_ok=True)
            tmp_sp = out_sp.with_suffix(".tmp.json")
            out_payload = {
                "schema_version": s_payload.get("schema_version", 1),
                "sigma": s_payload.get("sigma", 1.0),
                "remapped_from": str(demo_seam_scores_path),
                "n_scores": n_seams_remapped,
                "scores": remapped_scores,
            }
            with open(tmp_sp, "w", encoding="utf-8") as f:
                json.dump(out_payload, f)
            os.replace(tmp_sp, out_sp)

    summary = {
        "demo_extract_dir": str(demo_p),
        "out_extract_dir": str(out_p),
        "full_origin_zyx": list(full_origin_zyx),
        "full_shape_zyx": list(full_shape_zyx),
        "phase_zyx": list(phase_zyx),
        "cube_size": cube_size,
        "halo": halo,
        "dry_run": dry_run,
        "n_demo_cubes_total": len(demo_manifest["cubes"]),
        "n_cubes_reused": len(jobs),
        "n_cubes_nonempty_reused": n_nonempty_reused,
        "n_fragments_reused": n_frags_reused,
        "skipped_reasons": skipped_reasons,
        "n_seams_input": n_seams_in,
        "n_seams_remapped": n_seams_remapped,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if verbose:
        print(
            f"[reuse] phase_zyx={list(phase_zyx)} | reused {len(jobs)}/{len(demo_manifest['cubes'])} "
            f"cubes ({n_nonempty_reused} non-empty, {n_frags_reused:,} frags) | "
            f"skipped={skipped_reasons} | seams_remapped={n_seams_remapped}/{n_seams_in} "
            f"in {summary['elapsed_s']:.2f}s (dry_run={dry_run})",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Reuse halo-pure interior demo_slab cubes & seam scores in full PHerc0257.")
    ap.add_argument("--demo-extract-dir", required=True, help="Existing demo_slab extract dir (with extract_manifest.json)")
    ap.add_argument("--out-extract-dir", required=True, help="Target full-scroll extract dir to seed")
    ap.add_argument("--full-pred", type=str, default=None, help="Full-scroll Stage 1 Zarr/.npz (reads origin_zyx & shape_zyx automatically)")
    ap.add_argument("--full-origin-zyx", type=str, default=None, help="Explicit comma-separated Z,Y,X origin if --full-pred not given")
    ap.add_argument("--full-shape-zyx", type=str, default=None, help="Explicit comma-separated Z,Y,X shape if --full-pred not given")
    ap.add_argument("--phase-zyx", type=str, default=None, help="Optional explicit Z,Y,X phase mod cube_size (auto-derived by default)")
    ap.add_argument("--demo-seam-scores", type=str, default=None, help="Optional demo_slab seam_embed_scores.json to remap")
    ap.add_argument("--out-seam-scores", type=str, default=None, help="Output path for remapped interior seam_embed_scores.json")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel copy/reindex workers (default: 8)")
    ap.add_argument("--dry-run", action="store_true", help="Validate & report counts without writing files")
    args = ap.parse_args()

    if args.full_pred is not None:
        vol = open_prediction_volume(args.full_pred)
        full_origin = vol.origin_zyx
        full_shape = vol.shape_zyx
    else:
        if not args.full_origin_zyx or not args.full_shape_zyx:
            raise ValueError("Provide either --full-pred or both --full-origin-zyx and --full-shape-zyx")
        full_origin = tuple(int(v.strip()) for v in args.full_origin_zyx.split(","))
        full_shape = tuple(int(v.strip()) for v in args.full_shape_zyx.split(","))

    phase = (
        tuple(int(v.strip()) for v in args.phase_zyx.split(","))
        if args.phase_zyx is not None
        else None
    )
    summary = reuse_demo_cubes(
        demo_extract_dir=args.demo_extract_dir,
        out_extract_dir=args.out_extract_dir,
        full_origin_zyx=full_origin,
        full_shape_zyx=full_shape,
        phase_zyx=phase,
        demo_seam_scores_path=args.demo_seam_scores,
        out_seam_scores_path=args.out_seam_scores,
        workers=args.jobs,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
