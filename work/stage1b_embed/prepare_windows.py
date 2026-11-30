#!/usr/bin/env python3
"""Prepare multi-sheet 128^3 CT + 64^3 (2-vx) instance-ID training/val windows from ATLAS-15k.

CPU & network only — runs on GH200 while GPU executes Stage 1!

Guarantees:
1. Strict zero-leakage scroll holdout: `PHerc0257`, `PHerc0358`, `PHerc0826` (configurable)
   are strictly held out in `val/` and NEVER appear in `train/`.
2. Exact physical-sheet deduplication (`merged()` union-find from `Qualzz/atlas-mini-h/train.py`,
   >=30 points within 1.5 L0 voxels -> same sheet ID) so overlapping ATLAS-15k patches on
   the same physical sheet are NEVER treated as distinct instances.
3. Exact 2-vx rasterization aligned to `AtlasMiniH` `/2` decoder grid (`floor((coord - low) / 2)`),
   with `0` = background/ignore, `1..K` = distinct physical sheets, `255` = collision ignore
   where >=2 distinct sheets hit the same 2-vx cell.
4. Precomputes spatially adjacent sheet pairs (`adj_pairs`, min 2-vx distance < 4.0, i.e., < 8 L0 vx)
   for 3x hard adjacent-sheet weighting during discriminative loss training.

Example (on GH200):
  python prepare_windows.py \
    --atlas-dir /home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta \
    --out /home/ubuntu/qual-reverse-eng/datasets/embed2vx_windows \
    --num-train 3600 --num-val 260 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from constants import DEFAULT_VAL_SCROLLS, IGNORE_INST_ID

SIDE = 128
HALF_SIDE = SIDE // 2  # 64 (exact 2-vx grid matching AtlasMiniH decoder.block1)
SUB = 2                # 2x2 samples per 2-vx grid quad => 1.0 L0 voxel sampling (zero gaps in 2-vx raster)
JUMP = 6.0             # cut quad edges >= 6.0 L0 voxels (matches Qualzz/atlas-mini-h/train.py)
MIN_SHEET_VOXELS_2VX = 32
ADJ_DIST_2VX = 4.0     # < 4.0 cells at 2-vx = < 8.0 L0 voxels (adjacent compressed wraps)

_HTTP_POOL = None


def _get_pool():
    global _HTTP_POOL
    if _HTTP_POOL is None:
        try:
            import urllib3
            _HTTP_POOL = urllib3.PoolManager(
                num_pools=32,
                maxsize=64,
                headers={"User-Agent": "qual-reverse-eng-embed2vx/1.0"},
            )
        except ImportError:
            _HTTP_POOL = False
    return _HTTP_POOL


def fetch_bytes(url: str, retries: int = 6, timeout: float = 60.0) -> Optional[bytes]:
    pool = _get_pool()
    if pool:
        for attempt in range(retries):
            try:
                r = pool.request("GET", url, timeout=timeout, retries=False)
                if r.status == 200:
                    return r.data
                if r.status in (403, 404):
                    return None
            except Exception:
                pass
            time.sleep(min(8.0, 0.5 * (attempt + 1)))
        raise RuntimeError(f"HTTP fetch failed after {retries} tries: {url}")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except OSError:
            pass
        time.sleep(min(8.0, 0.5 * (attempt + 1)))
    raise RuntimeError(f"HTTP fetch failed after {retries} tries: {url}")


_ZARRAY_SPECS: Dict[str, Tuple[np.ndarray, str, object]] = {}


def read_ct_window(scan_url: str, low_xyz: Sequence[int]) -> np.ndarray:
    """Read uint8 (128, 128, 128) CT block in (Z, Y, X) order at global L0 `low_xyz=(x,y,z)`."""
    scan = scan_url.rstrip("/")
    if scan not in _ZARRAY_SPECS:
        raw = fetch_bytes(f"{scan}/.zarray")
        if raw is None:
            raise RuntimeError(f"Missing .zarray at {scan}")
        spec = json.loads(raw.decode("utf-8"))
        codec = None
        if spec.get("compressor"):
            from numcodecs import get_codec
            codec = get_codec(spec["compressor"])
        _ZARRAY_SPECS[scan] = (
            np.array(spec["chunks"], dtype=np.int64),
            spec.get("dimension_separator", "."),
            codec,
        )
    chunk, sep, codec = _ZARRAY_SPECS[scan]
    low_zyx = np.asarray([low_xyz[2], low_xyz[1], low_xyz[0]], dtype=np.int64)
    out = np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)

    keys = list(
        product(*(range(int(a // c), int((a + SIDE - 1) // c) + 1) for a, c in zip(low_zyx, chunk)))
    )
    for key in keys:
        body = fetch_bytes(f"{scan}/{sep.join(map(str, key))}")
        if body is None:
            continue
        buf = codec.decode(body) if codec is not None else body
        block = np.frombuffer(buf, dtype=np.uint8).reshape(tuple(int(v) for v in chunk))
        start = np.array(key, dtype=np.int64) * chunk
        lo = np.maximum(start, low_zyx)
        hi = np.minimum(start + chunk, low_zyx + SIDE)
        out[
            lo[0] - low_zyx[0] : hi[0] - low_zyx[0],
            lo[1] - low_zyx[1] : hi[1] - low_zyx[1],
            lo[2] - low_zyx[2] : hi[2] - low_zyx[2],
        ] = block[
            lo[0] - start[0] : hi[0] - start[0],
            lo[1] - start[1] : hi[1] - start[1],
            lo[2] - start[2] : hi[2] - start[2],
        ]
    return out


def sample_patch_points_in_box(
    grid_xyz: np.ndarray,
    low_xyz: np.ndarray,
    high_xyz: np.ndarray,
    *,
    sub: int = SUB,
    jump: float = JUMP,
) -> np.ndarray:
    """Sample valid quads of a `(R, C, 3)` patch grid inside `[low_xyz, high_xyz)` at `sub x sub` density.

    Returns float32 `(N, 3)` points in global L0 `(X, Y, Z)` order.
    """
    valid = (grid_xyz >= 0).all(axis=-1)
    a = grid_xyz[:-1, :-1]
    b = grid_xyz[1:, :-1]
    c = grid_xyz[:-1, 1:]
    d = grid_xyz[1:, 1:]
    ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        ok &= np.linalg.norm(p - q, axis=-1) < jump
    ok &= ((a >= low_xyz - 4.0) & (a < high_xyz + 4.0)).all(axis=-1)
    if not ok.any():
        return np.empty((0, 3), dtype=np.float32)

    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    t = (np.arange(sub, dtype=np.float32) + 0.5) / float(sub)
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    pts = (
        a[:, None] * (1.0 - u) * (1.0 - v)
        + b[:, None] * u * (1.0 - v)
        + c[:, None] * (1.0 - u) * v
        + d[:, None] * u * v
    ).reshape(-1, 3)
    inside = ((pts >= low_xyz) & (pts < high_xyz)).all(axis=1)
    return pts[inside].astype(np.float32, copy=False)


def merge_overlapping_sheets(
    patch_points_list: List[np.ndarray],
    *,
    dist_thr: float = 1.5,
    min_close: int = 30,
) -> List[int]:
    """Union-find merging overlapping ATLAS-15k patches belonging to the same physical sheet.

    Exact match to `Qualzz/atlas-mini-h/train.py:merged()` so overlapping patches on the
    same papyrus sheet receive ONE unified instance ID rather than being pushed apart.
    """
    n = len(patch_points_list)
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    trees = [cKDTree(p) for p in patch_points_list]
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            small, big = (i, j) if len(patch_points_list[i]) <= len(patch_points_list[j]) else (j, i)
            query_pts = patch_points_list[small][:: max(1, (SUB * SUB) // 4)]
            close = int(np.isfinite(trees[big].query(query_pts, distance_upper_bound=dist_thr)[0]).sum())
            if close >= min_close:
                root[ri] = rj
    return [find(i) for i in range(n)]


def rasterize_window_2vx(
    patch_points_list: List[np.ndarray],
    low_xyz: np.ndarray,
    *,
    min_sheet_voxels: int = MIN_SHEET_VOXELS_2VX,
    adj_dist_2vx: float = ADJ_DIST_2VX,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Rasterize merged physical sheets onto the exact 64^3 (2-vx) grid.

    Coordinate alignment:
      L0 local coordinate `local_xyz = pts_xyz - low_xyz` in `[0, 128)`.
      2-vx grid index `(z2, y2, x2) = floor(local_zyx / 2.0)` in `[0, 64)`, matching
      `AtlasMiniH` stride-2 conv stem & `decoder.block1` `(64, 64, 64)`.

    Returns:
      inst_id:   uint8 `(64, 64, 64)` with `0`=bg, `1..K`=distinct sheets, `255`=collision ignore.
      adj_pairs: uint8 `(M, 2)` distinct adjacent sheet ID pairs `(a, b)` with `a < b` (1-indexed).
      num_sheets: int `K`.
    """
    if not patch_points_list:
        return (
            np.zeros((HALF_SIDE, HALF_SIDE, HALF_SIDE), dtype=np.uint8),
            np.empty((0, 2), dtype=np.uint8),
            0,
        )

    roots = merge_overlapping_sheets(patch_points_list)
    grouped: Dict[int, List[np.ndarray]] = defaultdict(list)
    for r, pts in zip(roots, patch_points_list):
        grouped[r].append(pts)

    # Convert each physical sheet to unique 2-vx voxel coordinates (z2, y2, x2)
    sheet_voxels: List[np.ndarray] = []
    for pts_list in grouped.values():
        pts = np.concatenate(pts_list, axis=0)
        loc_xyz = np.floor((pts - low_xyz[None, :]) * 0.5).astype(np.int32)
        ok = ((loc_xyz >= 0) & (loc_xyz < HALF_SIDE)).all(axis=1)
        if not ok.any():
            continue
        loc_zyx = loc_xyz[ok][:, ::-1]
        # Unique 2-vx cells via packed linear index
        lin = loc_zyx[:, 0] * (HALF_SIDE * HALF_SIDE) + loc_zyx[:, 1] * HALF_SIDE + loc_zyx[:, 2]
        uniq = np.unique(lin)
        if uniq.size >= min_sheet_voxels:
            z2 = uniq // (HALF_SIDE * HALF_SIDE)
            rem = uniq % (HALF_SIDE * HALF_SIDE)
            y2 = rem // HALF_SIDE
            x2 = rem % HALF_SIDE
            sheet_voxels.append(np.stack([z2, y2, x2], axis=1).astype(np.int16))

    # Sort descending by voxel count and cap at 250 sheets (well below 255 ignore sentinel)
    sheet_voxels.sort(key=lambda v: len(v), reverse=True)
    sheet_voxels = sheet_voxels[:250]

    inst_id = np.zeros((HALF_SIDE, HALF_SIDE, HALF_SIDE), dtype=np.uint8)
    for k, vox in enumerate(sheet_voxels, start=1):
        z2, y2, x2 = vox[:, 0], vox[:, 1], vox[:, 2]
        cur = inst_id[z2, y2, x2]
        # Any cell already claimed by a different sheet becomes IGNORE_INST_ID (255)
        coll = (cur != 0) & (cur != k)
        inst_id[z2[~coll], y2[~coll], x2[~coll]] = np.uint8(k)
        inst_id[z2[coll], y2[coll], x2[coll]] = np.uint8(IGNORE_INST_ID)

    # Re-filter surviving non-colliding sheets with >= min_sheet_voxels and compact IDs 1..K
    surviving_vox: List[np.ndarray] = []
    clean_inst = np.zeros_like(inst_id)
    clean_inst[inst_id == IGNORE_INST_ID] = np.uint8(IGNORE_INST_ID)
    new_k = 0
    for k in range(1, len(sheet_voxels) + 1):
        coords = np.argwhere(inst_id == k)
        if len(coords) >= min_sheet_voxels:
            new_k += 1
            clean_inst[coords[:, 0], coords[:, 1], coords[:, 2]] = np.uint8(new_k)
            surviving_vox.append(coords.astype(np.float32))

    # Compute spatially adjacent distinct sheet pairs (min 2-vx distance < adj_dist_2vx)
    adj: List[Tuple[int, int]] = []
    if new_k >= 2:
        trees = [cKDTree(v) for v in surviving_vox]
        for i in range(new_k):
            for j in range(i + 1, new_k):
                small, big = (i, j) if len(surviving_vox[i]) <= len(surviving_vox[j]) else (j, i)
                # Subsample query slightly for speed if huge; step=2 still catches any 4-cell proximity
                q = surviving_vox[small][::2]
                d = trees[big].query(q, distance_upper_bound=adj_dist_2vx)[0]
                if np.isfinite(d).any():
                    adj.append((i + 1, j + 1))

    adj_arr = np.array(adj, dtype=np.uint8) if adj else np.empty((0, 2), dtype=np.uint8)
    return clean_inst, adj_arr, new_k


def load_atlas_metadata(atlas_dir: Path):
    """Load lightweight metadata columns from local ATLAS-15k parquet shards."""
    import pyarrow.parquet as pq

    parquet_dir = atlas_dir / "data" if (atlas_dir / "data").is_dir() else atlas_dir
    shards = sorted(parquet_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found under {parquet_dir}")

    meta_rows = []  # (shard_idx, row_idx_in_shard, scroll, scan, box_min, box_max)
    for si, sp in enumerate(shards):
        tbl = pq.read_table(sp, columns=["scroll", "scan", "box_min_xyz", "box_max_xyz"])
        scrolls = tbl.column("scroll").to_pylist()
        scans = tbl.column("scan").to_pylist()
        bmin = tbl.column("box_min_xyz").to_pylist()
        bmax = tbl.column("box_max_xyz").to_pylist()
        for ri in range(len(scrolls)):
            meta_rows.append((si, ri, scrolls[ri], scans[ri], bmin[ri], bmax[ri]))
    return shards, meta_rows


def select_candidate_windows(
    meta_rows,
    *,
    val_scrolls: Sequence[str],
    num_train: int,
    num_val: int,
    seed: int = 42,
) -> Tuple[List[dict], List[dict]]:
    """Select stratified multi-sheet 128^3 candidate windows with strict scroll holdout."""
    val_set = set(val_scrolls)
    # Map (scroll, lx, ly, lz) -> list of global meta indices + scan_url
    tile_patches: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    scroll_scan: Dict[str, str] = {}

    for idx, (_, _, scroll, scan, bmin, bmax) in enumerate(meta_rows):
        scroll_scan[scroll] = scan
        x0, y0, z0 = (int(v) // SIDE for v in bmin)
        x1, y1, z1 = (int(v) // SIDE for v in bmax)
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    tile_patches[(scroll, bx * SIDE, by * SIDE, bz * SIDE)].append(idx)

    # Group multi-sheet (>=2 patches) candidate tiles by scroll
    by_scroll: Dict[str, List[Tuple[int, Tuple[int, int, int], List[int]]]] = defaultdict(list)
    for (scroll, lx, ly, lz), p_ids in tile_patches.items():
        if len(p_ids) >= 2:
            by_scroll[scroll].append((len(p_ids), (lx, ly, lz), p_ids))

    rng = random.Random(seed)

    def _sample_scroll_pool(scroll_names: List[str], total_target: int, priority_scroll: Optional[str] = None):
        selected = []
        # Always include ALL multi-sheet tiles of priority_scroll (e.g. PHerc0257) first!
        if priority_scroll and priority_scroll in by_scroll:
            items = list(by_scroll[priority_scroll])
            items.sort(key=lambda x: (-x[0], x[1]))
            for n_p, low, p_ids in items:
                selected.append({
                    "scroll": priority_scroll,
                    "scan": scroll_scan[priority_scroll],
                    "low_xyz": list(low),
                    "n_bbox_patches": n_p,
                    "meta_indices": p_ids,
                })

        other_scrolls = [s for s in sorted(scroll_names) if s in by_scroll and s != priority_scroll]
        if not other_scrolls or len(selected) >= total_target:
            return selected[:total_target] if not priority_scroll else selected

        # Stratified round-robin weighted toward denser multi-sheet tiles (K >= 3..10)
        queues: Dict[str, List] = {}
        for s in other_scrolls:
            dense = [x for x in by_scroll[s] if x[0] >= 3]
            pair = [x for x in by_scroll[s] if x[0] == 2]
            rng.shuffle(dense)
            rng.shuffle(pair)
            # 80% dense (K>=3), 20% pairs (K==2) interleaved
            merged_q = []
            di = pi = 0
            while di < len(dense) or pi < len(pair):
                for _ in range(4):
                    if di < len(dense):
                        merged_q.append(dense[di])
                        di += 1
                if pi < len(pair):
                    merged_q.append(pair[pi])
                    pi += 1
            queues[s] = merged_q

        cursors = {s: 0 for s in other_scrolls}
        while len(selected) < total_target:
            progressed = False
            for s in other_scrolls:
                if len(selected) >= total_target:
                    break
                cur = cursors[s]
                if cur < len(queues[s]):
                    n_p, low, p_ids = queues[s][cur]
                    cursors[s] += 1
                    selected.append({
                        "scroll": s,
                        "scan": scroll_scan[s],
                        "low_xyz": list(low),
                        "n_bbox_patches": n_p,
                        "meta_indices": p_ids,
                    })
                    progressed = True
            if not progressed:
                break
        return selected

    all_scrolls = sorted(by_scroll.keys())
    train_scrolls = [s for s in all_scrolls if s not in val_set]
    present_val_scrolls = [s for s in all_scrolls if s in val_set]

    # Oversample candidates by 1.35x because some bbox overlaps drop below 2 sheets after exact clipping/merging
    train_jobs = _sample_scroll_pool(train_scrolls, int(num_train * 1.35))
    val_jobs = _sample_scroll_pool(
        present_val_scrolls,
        max(num_val, int(num_val * 1.35)),
        priority_scroll="PHerc0257" if "PHerc0257" in val_set else None,
    )

    # Strict zero-leakage invariant assertion
    train_s_check = {j["scroll"] for j in train_jobs}
    val_s_check = {j["scroll"] for j in val_jobs}
    assert train_s_check.isdisjoint(val_set), f"LEAKAGE in train: {train_s_check & val_set}"
    assert val_s_check.issubset(val_set), f"Unexpected val scrolls: {val_s_check - val_set}"

    return train_jobs, val_jobs


def extract_patch_grid_from_parquet(pq_table, row_idx: int) -> np.ndarray:
    """Decode one ATLAS-15k parquet row into `(rows, cols, 3)` float32 XYZ grid."""
    out = []
    for axis in ("x", "y", "z"):
        rows = pq_table.slice(row_idx, 1).column(axis)[0].values
        out.append(rows.flatten().to_numpy(zero_copy_only=False).reshape(len(rows), -1))
    return np.stack(out, axis=-1).astype(np.float32, copy=False)


def build_split(
    split_name: str,
    jobs: List[dict],
    target_count: int,
    shards: List[Path],
    meta_rows,
    out_dir: Path,
    *,
    workers: int = 16,
) -> dict:
    """Rasterize 2-vx instance masks and fetch 128^3 CT for a split, saving atomic .npz files."""
    import pyarrow.parquet as pq

    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # Check already built valid windows on resume
    existing = sorted(p for p in split_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if len(existing) >= target_count:
        print(f"[prepare:{split_name}] Already have {len(existing)} >= {target_count} windows; skipping.", flush=True)
        return {"split": split_name, "built": len(existing), "skipped_existing": len(existing)}

    # Step 1: Collect unique needed (shard_idx, row_idx) patches and decode their grids once in memory
    # (only decode patches referenced by our candidate jobs — keeps RAM small & fast!)
    needed_by_shard: Dict[int, set[int]] = defaultdict(set)
    for j in jobs:
        for midx in j["meta_indices"]:
            si, ri = meta_rows[midx][0], meta_rows[midx][1]
            needed_by_shard[si].add(ri)

    print(
        f"[prepare:{split_name}] Decoding {sum(len(v) for v in needed_by_shard.values())} "
        f"unique patches across {len(needed_by_shard)} shards...",
        flush=True,
    )
    patch_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for si in sorted(needed_by_shard.keys()):
        tbl = pq.read_table(shards[si], columns=["x", "y", "z"])
        for ri in sorted(needed_by_shard[si]):
            patch_cache[(si, ri)] = extract_patch_grid_from_parquet(tbl, ri)
        del tbl

    # Step 2: Filter jobs by exact 2-vx rasterization (fast CPU) BEFORE fetching CT from S3!
    print(f"[prepare:{split_name}] Rasterizing 2-vx instance masks for {len(jobs)} candidates...", flush=True)
    ready_jobs = []
    for j in jobs:
        lx, ly, lz = j["low_xyz"]
        fname = f"{j['scroll']}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
        fpath = split_dir / fname
        if fpath.exists():
            ready_jobs.append((j, fpath, None, None, None))
            continue
        if fpath.with_suffix(".skip").exists():
            continue
        low = np.array([lx, ly, lz], dtype=np.float32)
        high = low + float(SIDE)
        pts_list = []
        for midx in j["meta_indices"]:
            si, ri = meta_rows[midx][0], meta_rows[midx][1]
            g = patch_cache[(si, ri)]
            pts = sample_patch_points_in_box(g, low, high)
            if len(pts) >= 50:
                pts_list.append(pts)
        if len(pts_list) < 2:
            fpath.with_suffix(".skip").touch()
            continue
        inst_id, adj_pairs, k_sheets = rasterize_window_2vx(pts_list, low)
        if k_sheets < 2:
            fpath.with_suffix(".skip").touch()
            continue
        ready_jobs.append((j, fpath, inst_id, adj_pairs, k_sheets))
        if len(ready_jobs) >= target_count:
            break

    del patch_cache
    to_fetch = [item for item in ready_jobs if item[2] is not None]
    already_done = len(ready_jobs) - len(to_fetch)
    print(
        f"[prepare:{split_name}] {len(ready_jobs)} verified multi-sheet windows "
        f"({already_done} cached, {len(to_fetch)} to fetch CT from S3 with {workers} threads)...",
        flush=True,
    )

    t0 = time.perf_counter()
    saved = already_done
    skipped_ct = 0
    sheet_counts = []
    adj_counts = []

    def _fetch_and_save(item):
        j, fpath, inst_id, adj_pairs, k_sheets = item
        ct = read_ct_window(j["scan"], j["low_xyz"])
        if float((ct <= 5).mean()) > 0.65:
            fpath.with_suffix(".skip").touch()
            return ("skip_ct", j["scroll"], 0, 0)
        tmp = fpath.with_name(fpath.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            ct=ct,
            inst_id=inst_id,
            adj_pairs=adj_pairs,
            num_sheets=np.int32(k_sheets),
            low_xyz=np.array(j["low_xyz"], dtype=np.int32),
            scroll=np.array(j["scroll"]),
        )
        os.replace(tmp, fpath)
        return ("ok", j["scroll"], k_sheets, len(adj_pairs))

    scroll_hist: Dict[str, int] = defaultdict(int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (status, scroll, k_sheets, n_adj) in enumerate(pool.map(_fetch_and_save, to_fetch), 1):
            if status == "ok":
                saved += 1
                scroll_hist[scroll] += 1
                sheet_counts.append(k_sheets)
                adj_counts.append(n_adj)
            else:
                skipped_ct += 1
            if idx % 200 == 0 or idx == len(to_fetch):
                dt = time.perf_counter() - t0
                rate = idx / max(dt, 1e-6)
                print(
                    f"[prepare:{split_name}] {idx}/{len(to_fetch)} fetched "
                    f"(saved={saved}, skip_ct={skipped_ct}, {rate:.1f} win/s, {dt:.0f}s)",
                    flush=True,
                )

    summary = {
        "split": split_name,
        "saved_total": saved,
        "skipped_ct": skipped_ct,
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "median_adj_pairs": float(np.median(adj_counts)) if adj_counts else 0.0,
        "scroll_counts": dict(sorted(scroll_hist.items())),
    }
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--atlas-dir",
        type=Path,
        default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"),
        help="Directory containing ATLAS-15k parquet shards (or data/*.parquet)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("/home/ubuntu/qual-reverse-eng/datasets/embed2vx_windows"),
        help="Output directory for cached train/ and val/ .npz windows",
    )
    p.add_argument(
        "--val-scrolls",
        default=",".join(DEFAULT_VAL_SCROLLS),
        help="Comma-separated scrolls strictly held out for validation",
    )
    p.add_argument("--num-train", type=int, default=3600)
    p.add_argument("--num-val", type=int, default=260)
    p.add_argument("--workers", type=int, default=16, help="S3 fetch threads (16 keeps stage1 GPU fed)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    val_scrolls = [s.strip() for s in args.val_scrolls.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[prepare] Loading ATLAS-15k metadata from {args.atlas_dir}...", flush=True)
    shards, meta_rows = load_atlas_metadata(args.atlas_dir)
    print(f"[prepare] Loaded {len(meta_rows)} patch records from {len(shards)} shards.", flush=True)

    train_jobs, val_jobs = select_candidate_windows(
        meta_rows,
        val_scrolls=val_scrolls,
        num_train=args.num_train,
        num_val=args.num_val,
        seed=args.seed,
    )
    print(
        f"[prepare] Selected candidates: train={len(train_jobs)} "
        f"(scrolls={len({j['scroll'] for j in train_jobs})}), "
        f"val={len(val_jobs)} (scrolls={sorted({j['scroll'] for j in val_jobs})}, "
        f"PHerc0257={sum(1 for j in val_jobs if j['scroll']=='PHerc0257')})",
        flush=True,
    )

    # Build val FIRST (~30s!) so held-out PHerc0257 validation windows are ready immediately
    val_summary = build_split("val", val_jobs, args.num_val, shards, meta_rows, args.out, workers=args.workers)
    train_summary = build_split("train", train_jobs, args.num_train, shards, meta_rows, args.out, workers=args.workers)

    manifest = {
        "schema_version": 1,
        "val_scrolls": val_scrolls,
        "side_l0": SIDE,
        "side_2vx": HALF_SIDE,
        "ignore_inst_id": IGNORE_INST_ID,
        "adj_dist_2vx": ADJ_DIST_2VX,
        "val": val_summary,
        "train": train_summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[prepare] DONE. Manifest written to {args.out / 'manifest.json'}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
