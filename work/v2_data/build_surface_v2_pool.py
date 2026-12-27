#!/usr/bin/env python3
"""Build No-Holdout Full-103 PHerc0211 + PHerc0211-Twin Expanded ATLAS-15k Pool (SurfaceModel-v2 schema).

Produces two additive, zero-duplication source directories under `--out-root` (default `datasets/v2_data/`):
  1. `pherc0211_atlas_all103/`:
       ALL valid 224^3 windows across ALL 103 ATLAS-15k PHerc0211 patches (zero holdout! Includes all 25
       previously held-out patches in Z=[8704,9472] & [15104,15744] + all remaining tiles from the 78
       patches). Symlinks existing 218 windows from `surface_model_windows/train/` to avoid re-fetching.
  2. `atlas_twins_noholdout/`:
       - ALL valid 224^3 windows from previously 100%-held-out `PHerc0358` (#1 PHerc0211 twin, sim=0.843)
       - ALL valid 224^3 windows from previously 100%-held-out `PHerc0257` (#6 PHerc0211 twin, sim=0.653, high-ink)
       - Dense multi-sheet (`>=2` wraps) 224^3 expansion from top PHerc0211 9.362um twins & high-ink scrolls
         (excluding any tiles already present in `surface_model_windows/train/`).

Strict resource discipline: CPU/HTTP only (`--cpu-workers <= 8`, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`),
zero GPU usage, atomic `.tmp.npz -> .npz` writes, fully resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure parent work/ or repo root is on sys.path so `surface_model` imports cleanly both locally & on GH200
_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from surface_model.prepare_dataset import (  # noqa: E402
    MIN_PTS_IN_CORE,
    SRC_HALO,
    SRC_SIDE,
    draw_patch_in_box,
    extract_patch_grid,
    load_atlas_metadata,
    read_ct_block,
)
from surface_model.targets import (  # noqa: E402
    MARGIN,
    SIDE,
    merge_overlapping_sheets,
    rasterize_all_targets,
)

# Default expansion quotas for top PHerc0211 physical twins + high-ink scrolls (multi-sheet >=2 wraps)
DEFAULT_TWIN_EXPANSION: Dict[str, int] = {
    "PHerc0358": 2000,   # ALL valid windows (#1 twin sim=0.843, previously 100% held out!)
    "PHerc0257": 2000,   # ALL valid windows (#6 twin sim=0.653, known ink, previously 100% held out!)
    "PHerc0813": 300,    # #3 twin sim=0.797, 9.362um, gap=4.0vx (580 patches)
    "PHerc0191": 250,    # #4 twin sim=0.785, 9.362um, gap=4.0vx (68 patches)
    "PHerc1545": 300,    # #5 twin sim=0.714, 9.362um, gap=4.0vx (685 patches)
    "PHerc1203": 300,    # #7 twin sim=0.635, 9.362um, high-ink (812 patches)
    "PHerc0125": 300,    # #8 twin sim=0.597, 9.362um (1038 patches)
    "PHerc0846A": 250,   # #9 twin sim=0.492, 9.362um, high-ink (581 patches)
    "PHerc0846B": 200,   # #11 twin sim=0.471, 9.362um, high-ink (504 patches)
    "PHerc0814": 200,    # 9.362um high-ink (614 patches)
    "PHerc0139": 300,    # 9.362um Scroll 5 high-ink (1178 patches)
    "PHerc0800": 300,    # Gold-standard continuous scroll (2022 patches)
}


def _rasterize_v2_one(payload):
    (
        fpath_str,
        scroll,
        low_xyz,
        ct_arr,
        drawn_xyz_list,
        drawn_nrm_list,
        source_tag,
        sample_weight,
    ) = payload
    fpath = Path(fpath_str)
    low = np.asarray(low_xyz, dtype=np.float32)

    if not drawn_xyz_list:
        fpath.with_suffix(".skip").touch()
        return ("skip_empty", scroll, 0, 0)

    sheet_ids_per_patch = merge_overlapping_sheets(drawn_xyz_list)
    all_pts_xyz = np.concatenate(drawn_xyz_list, axis=0)
    all_nrm_xyz = np.concatenate(drawn_nrm_list, axis=0)
    all_sid = np.concatenate(
        [np.full(len(p), sid, dtype=np.uint8) for p, sid in zip(drawn_xyz_list, sheet_ids_per_patch)],
        axis=0,
    )

    pts_core_zyx = (all_pts_xyz - low[None, :])[:, ::-1]
    in_core = ((pts_core_zyx >= 0.0) & (pts_core_zyx < float(SIDE))).all(axis=1)
    if int(in_core.sum()) < MIN_PTS_IN_CORE:
        fpath.with_suffix(".skip").touch()
        return ("skip_sparse", scroll, 0, 0)

    ct_128 = ct_arr[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    targs = rasterize_all_targets(ct_128, pts_core_zyx, all_nrm_xyz, all_sid)
    k_sheets = int(targs["inst_id"][(targs["inst_id"] > 0) & (targs["inst_id"] < 255)].max(initial=0))

    pts_src_zyx = pts_core_zyx + float(SRC_HALO)
    in_src = ((pts_src_zyx >= 0.0) & (pts_src_zyx < float(SRC_SIDE))).all(axis=1)
    pts_src_zyx = pts_src_zyx[in_src]
    nrm_src = all_nrm_xyz[in_src]
    sid_src = all_sid[in_src]
    if len(pts_src_zyx) > 65000:
        step = int(np.ceil(len(pts_src_zyx) / 65000.0))
        pts_src_zyx = pts_src_zyx[::step]
        nrm_src = nrm_src[::step]
        sid_src = sid_src[::step]

    tmp = fpath.with_name(fpath.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        ct_src=ct_arr,
        target=targs["target"],
        surface=targs["surface"],
        code=targs["code"],
        normal=targs["normal"],
        curv=targs["curv"],
        inst_id=targs["inst_id"],
        adj_pairs=targs["adj_pairs"],
        pts_zyx_f16=pts_src_zyx.astype(np.float16),
        pts_nrm_i8=np.rint(np.clip(nrm_src, -1.0, 1.0) * 127.0).astype(np.int8),
        pts_sid_u8=sid_src.astype(np.uint8),
        num_sheets=np.int32(k_sheets),
        low_xyz=np.asarray(low_xyz, dtype=np.int32),
        scroll=np.array(scroll),
        source_tag=np.array(source_tag),
        sample_weight=np.float32(sample_weight),
    )
    os.replace(tmp, fpath)
    return ("ok", scroll, k_sheets, len(targs["adj_pairs"]))


def build_index(meta_rows):
    core_patches: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    scroll_scan: Dict[str, str] = {}
    scroll_boxes: Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)

    for idx, (_, _, scroll, scan, bmin, bmax) in enumerate(meta_rows):
        scroll_scan[scroll] = scan
        scroll_boxes[scroll].append(
            (idx, np.asarray(bmin, dtype=np.float32), np.asarray(bmax, dtype=np.float32))
        )
        x0, y0, z0 = (int(v) // SIDE for v in bmin)
        x1, y1, z1 = (int(v) // SIDE for v in bmax)
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    core_patches[(scroll, bx * SIDE, by * SIDE, bz * SIDE)].append(idx)

    scroll_box_arrays = {}
    for sc, items in scroll_boxes.items():
        idxs = np.array([it[0] for it in items], dtype=np.int32)
        bmins = np.stack([it[1] for it in items], axis=0)
        bmaxs = np.stack([it[2] for it in items], axis=0)
        scroll_box_arrays[sc] = (idxs, bmins, bmaxs)

    def patches_in_box(scroll: str, low_xyz: Tuple[int, int, int], halo: int) -> List[int]:
        idxs, bmins, bmaxs = scroll_box_arrays[scroll]
        lo = np.asarray(low_xyz, dtype=np.float32) - float(halo)
        hi = np.asarray(low_xyz, dtype=np.float32) + float(SIDE + halo)
        hit = (bmins < hi[None, :]).all(axis=1) & (bmaxs + 1.0 > lo[None, :]).all(axis=1)
        return idxs[hit].tolist()

    return core_patches, scroll_scan, patches_in_box


def run_jobs(
    tag: str,
    jobs: List[dict],
    out_dir: Path,
    shards: List[Path],
    meta_rows,
    *,
    source_tag: str,
    sample_weight: float = 1.0,
    fetch_workers: int = 16,
    cpu_workers: int = 8,
    batch_size: int = 96,
) -> dict:
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for j in jobs:
        lx, ly, lz = j["low_xyz"]
        fpath = out_dir / f"{j['scroll']}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
        if fpath.exists() or fpath.with_suffix(".skip").exists():
            continue
        pending.append((j, fpath))

    existing_n = len([p for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")])
    if not pending:
        print(f"[{tag}] All done! existing={existing_n}", flush=True)
        return {"tag": tag, "saved_new": 0, "total_npz": existing_n}

    needed_by_shard: Dict[int, set[int]] = defaultdict(set)
    for j, _ in pending:
        for midx in j["meta_indices"]:
            needed_by_shard[meta_rows[midx][0]].add(meta_rows[midx][1])

    print(
        f"[{tag}] Decoding {sum(len(v) for v in needed_by_shard.values())} patches "
        f"across {len(needed_by_shard)} shards for {len(pending)} pending windows...",
        flush=True,
    )
    patch_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for si in sorted(needed_by_shard.keys()):
        tbl = pq.read_table(shards[si], columns=["x", "y", "z"])
        for ri in sorted(needed_by_shard[si]):
            patch_cache[(si, ri)] = extract_patch_grid(tbl, ri)
        del tbl

    saved_new = 0
    skipped = 0
    scroll_counts: Counter = Counter()
    sheet_counts: List[int] = []
    t0 = time.perf_counter()

    def _fetch_one(item):
        j, fpath = item
        low_fetch = [v - SRC_HALO for v in j["low_xyz"]]
        ct = read_ct_block(j["scan"], low_fetch, SRC_SIDE)
        core = ct[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
        if float((core <= 5).mean()) > 0.65:
            fpath.with_suffix(".skip").touch()
            return None
        return (j, fpath, ct)

    with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ProcessPoolExecutor(
        max_workers=cpu_workers
    ) as cpu_pool:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            fetched = [r for r in net_pool.map(_fetch_one, chunk) if r is not None]
            skipped += len(chunk) - len(fetched)

            tasks = []
            for j, fpath, ct in fetched:
                low = np.asarray(j["low_xyz"], dtype=np.float32)
                box_lo = low - float(SRC_HALO)
                box_hi = low + float(SIDE + SRC_HALO)
                pts_list, nrm_list = [], []
                for midx in j["meta_indices"]:
                    si, ri = meta_rows[midx][0], meta_rows[midx][1]
                    pts, nrm = draw_patch_in_box(patch_cache[(si, ri)], box_lo, box_hi)
                    if len(pts) >= 32:
                        pts_list.append(pts)
                        nrm_list.append(nrm)
                tasks.append(
                    (
                        str(fpath),
                        j["scroll"],
                        j["low_xyz"],
                        ct,
                        pts_list,
                        nrm_list,
                        source_tag,
                        sample_weight,
                    )
                )

            for status, sc, k_sheets, _n_adj in cpu_pool.map(_rasterize_v2_one, tasks, chunksize=2):
                if status == "ok":
                    saved_new += 1
                    scroll_counts[sc] += 1
                    sheet_counts.append(k_sheets)
                else:
                    skipped += 1

            dt = time.perf_counter() - t0
            done_n = min(start + len(chunk), len(pending))
            print(
                f"[{tag}] {done_n}/{len(pending)} | new={saved_new} skip={skipped} "
                f"| {done_n / max(dt, 1e-6):.1f} win/s | {dt:.0f}s",
                flush=True,
            )

    del patch_cache
    total_npz = len([p for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")])
    return {
        "tag": tag,
        "saved_new": saved_new,
        "skipped": skipped,
        "total_npz": total_npz,
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "multi_sheet_frac": float(np.mean([k >= 2 for k in sheet_counts])) if sheet_counts else 0.0,
        "scroll_counts": dict(sorted(scroll_counts.items())),
    }


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"))
    p.add_argument(
        "--existing-train-dir",
        type=Path,
        default=Path("/home/ubuntu/qual-reverse-eng/datasets/surface_model_windows/train"),
    )
    p.add_argument("--out-root", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/v2_data"))
    p.add_argument("--fetch-workers", type=int, default=16)
    p.add_argument("--cpu-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--skip-twins", action="store_true")
    args = p.parse_args()

    shards, meta_rows = load_atlas_metadata(args.atlas_dir)
    core_patches, scroll_scan, patches_in_box = build_index(meta_rows)

    existing_names = set()
    if args.existing_train_dir.is_dir():
        for f in args.existing_train_dir.glob("*.npz"):
            if not f.name.endswith(".tmp.npz"):
                existing_names.add(f.name)
    print(f"[v2_pool] Existing R1 train windows: {len(existing_names)}", flush=True)

    # 1. FULL NO-HOLDOUT PHerc0211 (ALL 103 patches!)
    p211_dir = args.out_root / "pherc0211_atlas_all103"
    p211_dir.mkdir(parents=True, exist_ok=True)
    # Symlink existing 218 PHerc0211 windows from R1 train so pherc0211_atlas_all103 is 100% self-contained
    n_linked = 0
    if args.existing_train_dir.is_dir():
        for f in sorted(args.existing_train_dir.glob("PHerc0211_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            dst = p211_dir / f.name
            if not dst.exists():
                os.symlink(f.resolve(), dst)
                n_linked += 1
    print(f"[v2_pool] Symlinked {n_linked} existing R1 PHerc0211 windows into {p211_dir}", flush=True)

    p211_jobs = []
    for (sc, lx, ly, lz), p_ids in sorted(core_patches.items()):
        if sc != "PHerc0211":
            continue
        p211_jobs.append(
            {
                "scroll": sc,
                "scan": scroll_scan[sc],
                "low_xyz": [lx, ly, lz],
                "n_core_patches": len(p_ids),
                "meta_indices": patches_in_box(sc, (lx, ly, lz), SRC_HALO + MARGIN),
            }
        )
    # Sort multi-sheet first
    p211_jobs.sort(key=lambda j: (-j["n_core_patches"], j["low_xyz"]))
    print(f"[v2_pool] PHerc0211 total candidate tiles across all 103 patches: {len(p211_jobs)}", flush=True)

    rep_211 = run_jobs(
        "pherc0211_all103",
        p211_jobs,
        p211_dir,
        shards,
        meta_rows,
        source_tag="atlas15k_pherc0211_all103",
        sample_weight=1.0,
        fetch_workers=args.fetch_workers,
        cpu_workers=args.cpu_workers,
    )

    # 2. Previously held-out PHerc0358 + PHerc0257 + Top PHerc0211-Twin / High-Ink Expansion
    rep_twins = None
    if not args.skip_twins:
        rng = random.Random(args.seed)
        twins_dir = args.out_root / "atlas_twins_noholdout"
        twin_jobs = []
        for sc, quota in DEFAULT_TWIN_EXPANSION.items():
            # For previously held-out scrolls (0358, 0257), take ALL valid tiles (multi first, then single).
            # For other twins, take dense multi-sheet (>=2 patches) tiles NOT already in R1 train!
            held_out = sc in ("PHerc0358", "PHerc0257")
            cands = []
            for (s, lx, ly, lz), p_ids in core_patches.items():
                if s != sc:
                    continue
                fname = f"{sc}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
                if fname in existing_names:
                    continue
                if not held_out and len(p_ids) < 2:
                    continue
                cands.append((len(p_ids), (lx, ly, lz)))
            # Prioritize dense >=3 wraps, then 2 wraps, then 1 wrap (with deterministic shuffle within tier)
            tiers = defaultdict(list)
            for np_, low in cands:
                tiers[min(np_, 3)].append((np_, low))
            ordered = []
            for t in (3, 2, 1):
                items = tiers.get(t, [])
                rng.shuffle(items)
                ordered.extend(items)
            # Oversample by 1.35x for empty-CT skips when capped by quota
            cap = len(ordered) if held_out else min(len(ordered), int(quota * 1.35))
            for np_, low in ordered[:cap]:
                twin_jobs.append(
                    {
                        "scroll": sc,
                        "scan": scroll_scan[sc],
                        "low_xyz": list(low),
                        "n_core_patches": np_,
                        "meta_indices": patches_in_box(sc, low, SRC_HALO + MARGIN),
                    }
                )
        rng.shuffle(twin_jobs)
        print(f"[v2_pool] Twin/no-holdout candidate windows: {len(twin_jobs)}", flush=True)
        rep_twins = run_jobs(
            "atlas_twins_noholdout",
            twin_jobs,
            twins_dir,
            shards,
            meta_rows,
            source_tag="atlas15k_twins_noholdout",
            sample_weight=1.0,
            fetch_workers=args.fetch_workers,
            cpu_workers=args.cpu_workers,
        )

    summary = {
        "pherc0211_atlas_all103": rep_211,
        "atlas_twins_noholdout": rep_twins,
    }
    (args.out_root / "atlas_v2_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
