#!/usr/bin/env python3
"""Scroll-Agnostic High-Throughput Stage 0 Surface Miner, Filter & Packer (SurfaceModel-v2 schema).

Generalizes and accelerates Stage 0 training/validation window extraction for ANY scroll:
  - Zero hardcoded scroll names, volume shapes, Z-ranges, S3 URLs, or umbilicus coordinates.
  - Supports BOTH remote HTTP/HTTPS S3 Zarr and local filesystem Zarr arrays.
  - Reads ATLAS-15k parquet metadata (and optional extra `.tifxyz`/`.npz` seed surfaces).
  - Auto-selects diverse-Z multi-sheet spatial holdout boxes (`--auto-val-boxes N`) with
    strict `guard`-voxel (default 256 vx) zero-leakage verification, OR uses explicit
    `--val-bbox` specs, OR `--no-val` for full-scroll production training pools.
  - 64-core parallelization (`fork` + `SharedMemory` Z-band chunk arena -> ZERO IPC pickling
    of 224^3 CT arrays or surface patches) + double-buffered async Z-band HTTP/Zarr prefetch
    (network I/O 100% overlapped with CPU rasterization!).
  - Fast packing (`--compress none` uncompressed `.npz` by default, or `zlib1` / `default`),
    atomic `.tmp.npz -> .npz` writes, fully resumable.

Example:
  python -m v2_data.mine_scroll_pool \
    --scroll <SCROLL_ID> \
    --atlas-dir /path/to/ATLAS-15k-meta \
    --out-root /path/to/datasets/v2_data \
    --workers 56 --fetch-workers 48
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import random
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from multiprocessing import shared_memory
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure parent work/ or repo root is on sys.path
_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from surface_model.prepare_dataset import (  # noqa: E402
    MIN_PTS_IN_CORE,
    SRC_HALO,
    SRC_SIDE,
    ExclusionBox,
    draw_patch_in_box,
    extract_patch_grid,
    fetch_bytes,
    load_atlas_metadata,
    window_core_in_box,
    window_overlaps_exclusion,
)
from surface_model.targets import (  # noqa: E402
    MARGIN,
    SIDE,
    merge_overlapping_sheets,
    rasterize_all_targets,
)
from v2_data.build_surface_v2_pool import build_index  # noqa: E402

# Fork-inherited read-only globals (zero IPC pickling across 56+ workers on Linux)
_G_PATCH_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_G_META_ROWS: List[Tuple[int, int]] = []
_G_CHUNK_SHAPE: Tuple[int, int, int] = (128, 128, 128)


def _is_http_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def _read_url_or_file(path_or_url: str) -> Optional[bytes]:
    if _is_http_url(path_or_url):
        return fetch_bytes(path_or_url)
    p = Path(path_or_url)
    if not p.is_file():
        return None
    return p.read_bytes()


def load_zarr_spec(scan_url: str) -> Tuple[str, np.ndarray, np.ndarray, str, object]:
    """Load Zarr v2 `.zarray` metadata from HTTP/S3 or local filesystem."""
    scan = scan_url.rstrip("/")
    raw = _read_url_or_file(f"{scan}/.zarray")
    if raw is None:
        raise RuntimeError(f"Missing .zarray at {scan}")
    spec = json.loads(raw.decode("utf-8"))
    codec = None
    if spec.get("compressor"):
        from numcodecs import get_codec
        codec = get_codec(spec["compressor"])
    return (
        scan,
        np.array(spec["shape"], dtype=np.int64),
        np.array(spec["chunks"], dtype=np.int64),
        spec.get("dimension_separator", "."),
        codec,
    )


def _parse_low_xyz_from_name(name: str, scroll: str) -> Optional[Tuple[int, int, int]]:
    stem = name[:-4] if name.endswith(".npz") else name
    parts = stem.rsplit("_", 3)
    if len(parts) != 4 or parts[0] != scroll:
        return None
    try:
        return (int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None


def auto_select_val_boxes(
    scroll: str,
    core_patches: Dict[Tuple[str, int, int, int], List[int]],
    *,
    num_boxes: int = 4,
    box_z: int = 512,
    box_xy: int = 640,
    guard: int = 256,
    min_tiles_per_box: int = 4,
) -> List[ExclusionBox]:
    """Scroll-agnostically pick `num_boxes` diverse-Z multi-sheet spatial holdout boxes."""
    tiles = [
        (lx, ly, lz, len(pids))
        for (sc, lx, ly, lz), pids in core_patches.items()
        if sc == scroll
    ]
    if not tiles or num_boxes <= 0:
        return []

    zs = sorted({t[2] for t in tiles})
    z_min, z_max = zs[0], zs[-1]
    if z_max <= z_min:
        strata = [(z_min, z_min + box_z)]
    else:
        edges = np.linspace(z_min, z_max + SIDE, num_boxes + 1)
        strata = [(int(edges[i]), int(edges[i + 1])) for i in range(num_boxes)]

    chosen: List[ExclusionBox] = []
    for s_z0, s_z1 in strata:
        in_stratum = [t for t in tiles if s_z0 <= t[2] < s_z1]
        if not in_stratum:
            continue
        # Score candidate anchor tiles by nearby multi-sheet density inside a (box_z, box_xy, box_xy) box
        best_score = -1.0
        best_box: Optional[ExclusionBox] = None
        # Bin tiles onto coarse grid to find rich local clusters quickly
        grid_bins: Dict[Tuple[int, int, int], List[Tuple[int, int, int, int]]] = defaultdict(list)
        for lx, ly, lz, np_cnt in in_stratum:
            bz = (lz // box_z) * box_z
            by = (ly // box_xy) * box_xy
            bx = (lx // box_xy) * box_xy
            grid_bins[(bz, by, bx)].append((lx, ly, lz, np_cnt))

        for (bz, by, bx), members in sorted(grid_bins.items()):
            if len(members) < min_tiles_per_box and len(in_stratum) >= min_tiles_per_box:
                continue
            cand = ExclusionBox(
                scroll=scroll,
                z0=bz,
                z1=bz + box_z,
                y0=by,
                y1=by + box_xy,
                x0=bx,
                x1=bx + box_xy,
                guard=guard,
            )
            # Ensure well-separated from previously chosen boxes
            overlap = False
            for prev in chosen:
                if (
                    cand.z0 < prev.z1 + guard and cand.z1 > prev.z0 - guard
                    and cand.y0 < prev.y1 + guard and cand.y1 > prev.y0 - guard
                    and cand.x0 < prev.x1 + guard and cand.x1 > prev.x0 - guard
                ):
                    overlap = True
                    break
            if overlap:
                continue
            multi_n = sum(1 for m in members if m[3] >= 2)
            # Prefer moderate-sized clusters (10-40 tiles) with high multi-sheet fraction
            score = multi_n * 2.0 + min(len(members), 40) * 0.5
            if score > best_score:
                best_score = score
                best_box = cand

        if best_box is not None:
            chosen.append(best_box)
    return chosen


def save_npz_fast(path: Path, arrays: Dict[str, np.ndarray], compress_mode: str = "none") -> None:
    """Atomic `.tmp.npz -> .npz` write supporting `none` (fastest), `zlib1`, or `default`."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    if compress_mode == "none":
        np.savez(tmp, **arrays)
    elif compress_mode == "zlib1":
        with zipfile.ZipFile(tmp, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for k, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, np.asanyarray(arr), allow_pickle=False)
                zf.writestr(f"{k}.npy", buf.getvalue())
    else:
        np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _assemble_box_from_shm(
    arena: np.ndarray,
    slot_map: Dict[Tuple[int, int, int], int],
    chunk_shape: Tuple[int, int, int],
    low_zyx: np.ndarray,
    side: int,
) -> np.ndarray:
    """Assemble a `(side, side, side)` uint8 CT cube directly from SharedMemory chunk arena."""
    out = np.zeros((side, side, side), dtype=np.uint8)
    cz, cy, cx = chunk_shape
    k0z, k1z = max(0, int(low_zyx[0] // cz)), int((low_zyx[0] + side - 1) // cz)
    k0y, k1y = max(0, int(low_zyx[1] // cy)), int((low_zyx[1] + side - 1) // cy)
    k0x, k1x = max(0, int(low_zyx[2] // cx)), int((low_zyx[2] + side - 1) // cx)
    if k1z < 0 or k1y < 0 or k1x < 0:
        return out

    lz0, ly0, lx0 = int(low_zyx[0]), int(low_zyx[1]), int(low_zyx[2])
    lz1, ly1, lx1 = lz0 + side, ly0 + side, lx0 + side
    for kz in range(k0z, k1z + 1):
        sz0 = kz * cz
        lo_z = max(sz0, lz0)
        hi_z = min(sz0 + cz, lz1)
        if lo_z >= hi_z:
            continue
        for ky in range(k0y, k1y + 1):
            sy0 = ky * cy
            lo_y = max(sy0, ly0)
            hi_y = min(sy0 + cy, ly1)
            if lo_y >= hi_y:
                continue
            for kx in range(k0x, k1x + 1):
                slot = slot_map.get((kz, ky, kx))
                if slot is None:
                    continue
                sx0 = kx * cx
                lo_x = max(sx0, lx0)
                hi_x = min(sx0 + cx, lx1)
                if lo_x >= hi_x:
                    continue
                out[
                    lo_z - lz0 : hi_z - lz0,
                    lo_y - ly0 : hi_y - ly0,
                    lo_x - lx0 : hi_x - lx0,
                ] = arena[
                    slot,
                    lo_z - sz0 : hi_z - sz0,
                    lo_y - sy0 : hi_y - sy0,
                    lo_x - sx0 : hi_x - sx0,
                ]
    return out


# Per-worker attached SharedMemory handle (reused across tasks within the same Z-band!)
_W_SHM_NAME: Optional[str] = None
_W_SHM: Optional[shared_memory.SharedMemory] = None
_W_ARENA: Optional[np.ndarray] = None


def _get_worker_arena(shm_name: str, arena_shape: Tuple[int, int, int, int]) -> np.ndarray:
    global _W_SHM_NAME, _W_SHM, _W_ARENA
    if _W_SHM_NAME != shm_name:
        if _W_SHM is not None:
            try:
                _W_SHM.close()
            except Exception:
                pass
        _W_SHM = shared_memory.SharedMemory(name=shm_name, create=False)
        _W_ARENA = np.ndarray(arena_shape, dtype=np.uint8, buffer=_W_SHM.buf)
        _W_SHM_NAME = shm_name
    return _W_ARENA  # type: ignore[return-value]


def _worker_process_batch(payload):
    """Process a chunk of windows in one worker using zero-copy SharedMemory CT & fork-inherited patches."""
    (
        shm_name,
        arena_shape,
        slot_map,
        chunk_shape,
        items,
        source_tag,
        sample_weight,
        include_ct_128,
        compress_mode,
        air_max_frac,
    ) = payload

    arena = _get_worker_arena(shm_name, arena_shape)
    results = []
    for fpath_str, scroll, low_xyz, meta_indices in items:
        fpath = Path(fpath_str)
        lx, ly, lz = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])

        # 1) Fast core air check BEFORE assembling the full 224^3 halo!
        core_zyx = np.array([lz, ly, lx], dtype=np.int64)
        ct_128 = _assemble_box_from_shm(arena, slot_map, chunk_shape, core_zyx, SIDE)
        if float((ct_128 <= 5).mean()) > air_max_frac:
            fpath.with_suffix(".skip").touch()
            results.append(("skip_air", 0, 0))
            continue

        # 2) Sample patches overlapping the 224^3 + MARGIN box (all inside worker!)
        low = np.asarray(low_xyz, dtype=np.float32)
        box_lo = low - float(SRC_HALO)
        box_hi = low + float(SIDE + SRC_HALO)
        pts_list: List[np.ndarray] = []
        nrm_list: List[np.ndarray] = []
        for midx in meta_indices:
            si, ri = _G_META_ROWS[midx]
            pts, nrm = draw_patch_in_box(_G_PATCH_CACHE[(si, ri)], box_lo, box_hi)
            if len(pts) >= 32:
                pts_list.append(pts)
                nrm_list.append(nrm)

        if not pts_list:
            fpath.with_suffix(".skip").touch()
            results.append(("skip_empty", 0, 0))
            continue

        sheet_ids_per_patch = merge_overlapping_sheets(pts_list)
        all_pts_xyz = np.concatenate(pts_list, axis=0)
        all_nrm_xyz = np.concatenate(nrm_list, axis=0)
        all_sid = np.concatenate(
            [np.full(len(p), sid, dtype=np.uint8) for p, sid in zip(pts_list, sheet_ids_per_patch)],
            axis=0,
        )

        pts_core_zyx = (all_pts_xyz - low[None, :])[:, ::-1]
        in_core = ((pts_core_zyx >= 0.0) & (pts_core_zyx < float(SIDE))).all(axis=1)
        if int(in_core.sum()) < MIN_PTS_IN_CORE:
            fpath.with_suffix(".skip").touch()
            results.append(("skip_sparse", 0, 0))
            continue

        # 3) Assemble full 224^3 source cube ONLY for surviving valid windows
        src_zyx = np.array([lz - SRC_HALO, ly - SRC_HALO, lx - SRC_HALO], dtype=np.int64)
        ct_src = _assemble_box_from_shm(arena, slot_map, chunk_shape, src_zyx, SRC_SIDE)

        # 4) Rasterize all SurfaceModel targets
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

        save_kwargs: Dict[str, np.ndarray] = {
            "ct_src": ct_src,
            "target": targs["target"],
            "surface": targs["surface"],
            "code": targs["code"],
            "normal": targs["normal"],
            "curv": targs["curv"],
            "inst_id": targs["inst_id"],
            "adj_pairs": targs["adj_pairs"],
            "pts_zyx_f16": pts_src_zyx.astype(np.float16),
            "pts_nrm_i8": np.rint(np.clip(nrm_src, -1.0, 1.0) * 127.0).astype(np.int8),
            "pts_sid_u8": sid_src.astype(np.uint8),
            "num_sheets": np.int32(k_sheets),
            "low_xyz": np.asarray(low_xyz, dtype=np.int32),
            "scroll": np.array(scroll),
            "source_tag": np.array(source_tag),
            "sample_weight": np.float32(sample_weight),
        }
        if include_ct_128:
            save_kwargs["ct"] = ct_128

        save_npz_fast(fpath, save_kwargs, compress_mode=compress_mode)
        results.append(("ok", k_sheets, len(targs["adj_pairs"])))
    return results


def _decode_shard_patches(args: Tuple[int, str, List[int]]) -> List[Tuple[Tuple[int, int], np.ndarray]]:
    import pyarrow.parquet as pq

    si, shard_path, row_indices = args
    tbl = pq.read_table(shard_path, columns=["x", "y", "z"])
    out = []
    for ri in row_indices:
        out.append(((si, ri), extract_patch_grid(tbl, ri)))
    return out


def _needed_chunk_keys_for_band(
    band_items: Sequence[Tuple[dict, Path]],
    chunk_shape: np.ndarray,
) -> List[Tuple[int, int, int]]:
    needed = set()
    cz, cy, cx = int(chunk_shape[0]), int(chunk_shape[1]), int(chunk_shape[2])
    for j, _ in band_items:
        lx, ly, lz = j["low_xyz"]
        k0z, k1z = max(0, (lz - SRC_HALO) // cz), (lz - SRC_HALO + SRC_SIDE - 1) // cz
        k0y, k1y = max(0, (ly - SRC_HALO) // cy), (ly - SRC_HALO + SRC_SIDE - 1) // cy
        k0x, k1x = max(0, (lx - SRC_HALO) // cx), (lx - SRC_HALO + SRC_SIDE - 1) // cx
        for key in product(range(k0z, k1z + 1), range(k0y, k1y + 1), range(k0x, k1x + 1)):
            needed.add(key)
    return sorted(needed)


def run_fast_zband_mining(
    tag: str,
    jobs: List[dict],
    out_dir: Path,
    shards: List[Path],
    meta_rows,
    *,
    ct_url_override: Optional[str] = None,
    source_tag: str,
    sample_weight: float = 1.0,
    include_ct_128: bool = False,
    fetch_workers: int = 48,
    cpu_workers: int = 56,
    z_band_size: int = 512,
    compress_mode: str = "none",
    air_max_frac: float = 0.65,
) -> dict:
    """Double-buffered async Z-band fetch + 64-core SharedMemory zero-IPC-copy rasterization."""
    global _G_PATCH_CACHE, _G_META_ROWS, _G_CHUNK_SHAPE

    out_dir.mkdir(parents=True, exist_ok=True)
    pending: List[Tuple[dict, Path]] = []
    for j in jobs:
        lx, ly, lz = j["low_xyz"]
        fpath = out_dir / f"{j['scroll']}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
        if fpath.exists() or fpath.with_suffix(".skip").exists():
            continue
        pending.append((j, fpath))

    existing_n = sum(1 for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not pending:
        print(f"[{tag}] All done! existing={existing_n}", flush=True)
        return {"tag": tag, "saved_new": 0, "skipped": 0, "total_npz": existing_n, "elapsed_sec": 0.0}

    t_all0 = time.perf_counter()

    # 1) Parallel decode of all needed ATLAS-15k patches into fork-inherited global dict
    needed_by_shard: Dict[int, set[int]] = defaultdict(set)
    for j, _ in pending:
        for midx in j["meta_indices"]:
            needed_by_shard[meta_rows[midx][0]].add(meta_rows[midx][1])

    t_dec = time.perf_counter()
    _G_PATCH_CACHE = {}
    _G_META_ROWS = [(r[0], r[1]) for r in meta_rows]
    shard_tasks = [(si, str(shards[si]), sorted(ris)) for si, ris in sorted(needed_by_shard.items())]
    if len(shard_tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(16, len(shard_tasks))) as dec_pool:
            for pairs in dec_pool.map(_decode_shard_patches, shard_tasks):
                for k, arr in pairs:
                    _G_PATCH_CACHE[k] = arr
    else:
        for st in shard_tasks:
            for k, arr in _decode_shard_patches(st):
                _G_PATCH_CACHE[k] = arr
    print(
        f"[{tag}] Decoded {len(_G_PATCH_CACHE)} patches across {len(shard_tasks)} shard(s) "
        f"in {time.perf_counter() - t_dec:.2f}s for {len(pending)} pending windows",
        flush=True,
    )

    scan_url = ct_url_override if ct_url_override else pending[0][0]["scan"]
    scan, vol_shape, chunk_shape, sep, codec = load_zarr_spec(scan_url)
    max_keys = (vol_shape + chunk_shape - 1) // chunk_shape
    _G_CHUNK_SHAPE = tuple(int(v) for v in chunk_shape)

    bands: Dict[int, List[Tuple[dict, Path]]] = defaultdict(list)
    for item in pending:
        lz = item[0]["low_xyz"][2]
        bands[lz // z_band_size].append(item)
    sorted_bidxs = sorted(bands.keys())

    def _fetch_chunk(key: Tuple[int, int, int]) -> Tuple[Tuple[int, int, int], Optional[np.ndarray]]:
        if (
            key[0] < 0 or key[1] < 0 or key[2] < 0
            or key[0] >= max_keys[0] or key[1] >= max_keys[1] or key[2] >= max_keys[2]
        ):
            return (key, None)
        body = _read_url_or_file(f"{scan}/{sep.join(map(str, key))}")
        if body is None:
            return (key, None)
        buf = codec.decode(body) if codec is not None else body
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(_G_CHUNK_SHAPE)
        return (key, arr)

    # Pre-plan chunk keys per band so we know exact overlap across adjacent bands
    band_keys = {b: _needed_chunk_keys_for_band(bands[b], chunk_shape) for b in sorted_bidxs}

    # Fork context on Linux -> workers inherit _G_PATCH_CACHE & _G_META_ROWS with zero serialization!
    ctx_name = "fork" if "fork" in mp.get_all_start_methods() and sys.platform != "darwin" else "spawn"
    mp_ctx = mp.get_context(ctx_name)
    eff_workers = max(1, min(int(cpu_workers), os.cpu_count() or 1))
    if ctx_name != "fork":
        # On macOS spawn fallback, run single-process or fork if explicitly supported
        eff_workers = 1

    saved_new = 0
    skipped = 0
    total_unique_chunks = 0
    sheet_counts: List[int] = []
    done_n = 0
    t0 = time.perf_counter()

    # Keep small sliding cache of already-decoded chunks shared between adjacent Z-bands
    sliding_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}

    def _fetch_band_chunks(bidx: int, known_keys: set) -> Tuple[List[Tuple[Tuple[int, int, int], Optional[np.ndarray]]], float]:
        tf0 = time.perf_counter()
        to_fetch = [k for k in band_keys[bidx] if k not in known_keys]
        fetched = list(net_pool.map(_fetch_chunk, to_fetch)) if to_fetch else []
        return fetched, time.perf_counter() - tf0

    with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ThreadPoolExecutor(max_workers=1) as prefetch_mgr:
        cpu_pool = ProcessPoolExecutor(max_workers=eff_workers, mp_context=mp_ctx) if eff_workers > 1 else None
        try:
            # Kick off fetch for band 0
            prefetch_fut = prefetch_mgr.submit(_fetch_band_chunks, sorted_bidxs[0], set())

            for bi_pos, bidx in enumerate(sorted_bidxs):
                fetched_list, dt_f = prefetch_fut.result()
                for k, arr in fetched_list:
                    sliding_cache[k] = arr
                total_unique_chunks += len(fetched_list)

                # Evict chunks below this band's min kz
                needed_now = band_keys[bidx]
                min_kz = min(k[0] for k in needed_now)
                for old_k in [k for k in list(sliding_cache.keys()) if k[0] < min_kz]:
                    del sliding_cache[old_k]

                # IMMEDIATELY launch async prefetch for NEXT Z-band while CPUs rasterize THIS Z-band!
                if bi_pos + 1 < len(sorted_bidxs):
                    next_bidx = sorted_bidxs[bi_pos + 1]
                    known_for_next = set(sliding_cache.keys())
                    prefetch_fut = prefetch_mgr.submit(_fetch_band_chunks, next_bidx, known_for_next)

                # Pack non-None chunks for this Z-band into a single contiguous SharedMemory arena
                valid_keys = [k for k in needed_now if sliding_cache.get(k) is not None]
                n_slots = max(1, len(valid_keys))
                arena_shape = (n_slots, *_G_CHUNK_SHAPE)
                nbytes = int(np.prod(arena_shape))
                shm = shared_memory.SharedMemory(create=True, size=nbytes)
                try:
                    arena = np.ndarray(arena_shape, dtype=np.uint8, buffer=shm.buf)
                    slot_map: Dict[Tuple[int, int, int], int] = {}
                    for idx_k, k in enumerate(valid_keys):
                        arena[idx_k] = sliding_cache[k]
                        slot_map[k] = idx_k

                    band_items = bands[bidx]
                    # Split band_items into fine balanced mini-batches across all workers
                    n_batches = max(1, min(len(band_items), eff_workers * 4))
                    batch_sz = max(1, (len(band_items) + n_batches - 1) // n_batches)
                    worker_payloads = []
                    for s0 in range(0, len(band_items), batch_sz):
                        sub = [
                            (str(fp), j["scroll"], j["low_xyz"], j["meta_indices"])
                            for j, fp in band_items[s0 : s0 + batch_sz]
                        ]
                        worker_payloads.append(
                            (
                                shm.name,
                                arena_shape,
                                slot_map,
                                _G_CHUNK_SHAPE,
                                sub,
                                source_tag,
                                sample_weight,
                                include_ct_128,
                                compress_mode,
                                air_max_frac,
                            )
                        )

                    t_r = time.perf_counter()
                    if cpu_pool is not None:
                        for batch_res in cpu_pool.map(_worker_process_batch, worker_payloads):
                            for status, k_sheets, _n_adj in batch_res:
                                if status == "ok":
                                    saved_new += 1
                                    sheet_counts.append(k_sheets)
                                else:
                                    skipped += 1
                    else:
                        for pl in worker_payloads:
                            for status, k_sheets, _n_adj in _worker_process_batch(pl):
                                if status == "ok":
                                    saved_new += 1
                                    sheet_counts.append(k_sheets)
                                else:
                                    skipped += 1
                    dt_r = time.perf_counter() - t_r
                    done_n += len(band_items)
                    dt_tot = time.perf_counter() - t0
                    print(
                        f"[{tag}] Z-band {bidx*z_band_size:5d}..{(bidx+1)*z_band_size:5d} | "
                        f"{done_n:5d}/{len(pending)} | new={saved_new} skip={skipped} | "
                        f"chunks={len(fetched_list):4d} (fetch={dt_f:.1f}s) rast={dt_r:.1f}s | "
                        f"{done_n / max(dt_tot, 1e-6):.1f} win/s | total={dt_tot:.1f}s",
                        flush=True,
                    )
                finally:
                    shm.close()
                    shm.unlink()
        finally:
            if cpu_pool is not None:
                cpu_pool.shutdown(wait=True)

    sliding_cache.clear()
    _G_PATCH_CACHE.clear()
    total_npz = sum(1 for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    return {
        "tag": tag,
        "saved_new": saved_new,
        "skipped": skipped,
        "total_npz": total_npz,
        "unique_zarr_chunks_fetched": total_unique_chunks,
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "multi_sheet_frac": float(np.mean([k >= 2 for k in sheet_counts])) if sheet_counts else 0.0,
        "elapsed_sec": round(time.perf_counter() - t_all0, 2),
        "compress_mode": compress_mode,
        "workers": eff_workers,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scroll", required=True, help="Target scroll identifier (e.g. ScrollXXXX)")
    p.add_argument("--ct-url", default=None, help="Optional CT Zarr array URL or local path (overrides ATLAS metadata scan)")
    p.add_argument("--atlas-dir", type=Path, required=True, help="Directory containing ATLAS-15k parquet shards")
    p.add_argument("--out-root", type=Path, required=True, help="Output root directory for train/val pools")
    p.add_argument("--train-subdir", default=None, help="Optional train pool subdir name (default: <scroll_lower>_atlas_pool)")
    p.add_argument("--val-subdir", default=None, help="Optional val pool subdir name (default: val_<scroll_lower>)")
    p.add_argument("--existing-dirs", type=Path, nargs="*", default=[], help="Existing .npz pools to audit/symlink")
    p.add_argument("--val-bbox", action="append", default=[], help="Explicit holdout box scroll:z0:z1:y0:y1:x0:x1[:guard]")
    p.add_argument("--auto-val-boxes", type=int, default=4, help="Auto-pick N diverse-Z holdout boxes if --val-bbox omitted (0 to disable)")
    p.add_argument("--no-val", action="store_true", help="Disable holdout split (put all windows into train pool)")
    p.add_argument("--guard", type=int, default=256, help="Spatial guard band in L0 voxels around val boxes")
    p.add_argument("--workers", type=int, default=56, help="CPU worker processes for rasterization + packing")
    p.add_argument("--fetch-workers", type=int, default=48, help="Async HTTP/Zarr chunk fetch threads")
    p.add_argument("--z-band-size", type=int, default=512, help="L0 Z slices per Z-band chunk arena")
    p.add_argument("--compress", choices=("none", "zlib1", "default"), default="none", help="NPZ compression mode (default: none for max throughput)")
    p.add_argument("--z-range", default=None, help="Optional L0 Z filter `z0:z1` (inclusive start, exclusive end)")
    p.add_argument("--max-train-windows", type=int, default=0, help="Optional cap on train candidate windows (0 = unlimited)")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    args = parse_args(argv)
    t_start = time.perf_counter()

    scroll = args.scroll.strip()
    scroll_slug = scroll.lower()
    shards, meta_rows = load_atlas_metadata(args.atlas_dir)
    core_patches, scroll_scan, patches_in_box = build_index(meta_rows)

    if scroll not in scroll_scan and not args.ct_url:
        raise RuntimeError(f"Scroll {scroll!r} not found in ATLAS metadata at {args.atlas_dir} and --ct-url not set")
    scan_url = args.ct_url if args.ct_url else scroll_scan[scroll]

    # Resolve spatial holdout boxes (explicit, auto-selected, or disabled)
    if args.no_val:
        val_boxes: List[ExclusionBox] = []
    elif args.val_bbox:
        val_boxes = [ExclusionBox.parse(s) for s in args.val_bbox]
    elif args.auto_val_boxes > 0:
        val_boxes = auto_select_val_boxes(
            scroll,
            core_patches,
            num_boxes=args.auto_val_boxes,
            guard=args.guard,
        )
    else:
        val_boxes = []

    val_jobs: List[dict] = []
    train_jobs: List[dict] = []
    guard_dropped = 0
    val_patch_ids = set()
    train_patch_ids = set()

    z_filter: Optional[Tuple[int, int]] = None
    if args.z_range:
        zp = args.z_range.split(":")
        z_filter = (int(zp[0]), int(zp[1]))

    for (sc, lx, ly, lz), p_ids in sorted(core_patches.items()):
        if sc != scroll:
            continue
        if z_filter is not None and not (z_filter[0] <= lz < z_filter[1]):
            continue
        low = [lx, ly, lz]
        job = {
            "scroll": sc,
            "scan": scan_url,
            "low_xyz": low,
            "n_core_patches": len(p_ids),
            "meta_indices": patches_in_box(sc, (lx, ly, lz), SRC_HALO + MARGIN),
        }
        if val_boxes and window_core_in_box(sc, low, val_boxes, core_side=SIDE):
            val_jobs.append(job)
            val_patch_ids.update(p_ids)
        elif val_boxes and window_overlaps_exclusion(sc, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
            guard_dropped += 1
        else:
            train_jobs.append(job)
            train_patch_ids.update(p_ids)

    if args.max_train_windows > 0 and len(train_jobs) > args.max_train_windows:
        # Keep deterministic spatial stride across Z so subset spans the full scroll
        idxs = np.linspace(0, len(train_jobs) - 1, args.max_train_windows, dtype=int)
        train_jobs = [train_jobs[int(i)] for i in idxs]

    # Hard zero-leakage assertion BEFORE any I/O
    if val_boxes:
        for j in train_jobs:
            if window_overlaps_exclusion(j["scroll"], j["low_xyz"], val_boxes, src_side=SRC_SIDE, core_side=SIDE):
                raise AssertionError(f"LEAKAGE DETECTED in train_jobs: {j['low_xyz']}")

    print(
        f"[mine:{scroll}] Partition: val={len(val_jobs)} tiles ({len(val_patch_ids)} patches, {len(val_boxes)} boxes) | "
        f"guard_dropped={guard_dropped} tiles | train={len(train_jobs)} tiles ({len(train_patch_ids)} patches)",
        flush=True,
    )

    train_dir = args.out_root / (args.train_subdir or f"{scroll_slug}_atlas_pool")
    val_dir = args.out_root / (args.val_subdir or f"val_{scroll_slug}")
    train_dir.mkdir(parents=True, exist_ok=True)
    if val_jobs:
        val_dir.mkdir(parents=True, exist_ok=True)

    train_allowed_names = {
        f"{scroll}_{j['low_xyz'][0]:05d}_{j['low_xyz'][1]:05d}_{j['low_xyz'][2]:05d}.npz"
        for j in train_jobs
    }
    existing_leak_audit = {}
    n_symlinked = 0
    for ex_dir in args.existing_dirs:
        if not ex_dir.is_dir():
            continue
        core_hits, guard_hits = [], []
        for f in sorted(ex_dir.glob(f"{scroll}_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            low = _parse_low_xyz_from_name(f.name, scroll)
            if low is None:
                continue
            if val_boxes and window_core_in_box(scroll, low, val_boxes, core_side=SIDE):
                core_hits.append(f.name)
            elif val_boxes and window_overlaps_exclusion(scroll, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
                guard_hits.append(f.name)
            elif f.name in train_allowed_names:
                dst = train_dir / f.name
                if not dst.exists():
                    os.symlink(f.resolve(), dst)
                    n_symlinked += 1
        existing_leak_audit[str(ex_dir)] = {
            "core_overlap_files": core_hits,
            "guard_overlap_files": guard_hits,
            "exclude_all": sorted(set(core_hits + guard_hits)),
        }

    rep_val = None
    if val_jobs:
        rep_val = run_fast_zband_mining(
            f"val_{scroll_slug}",
            val_jobs,
            val_dir,
            shards,
            meta_rows,
            ct_url_override=args.ct_url,
            source_tag=f"atlas15k_val_{scroll_slug}",
            sample_weight=1.0,
            include_ct_128=True,
            fetch_workers=args.fetch_workers,
            cpu_workers=args.workers,
            z_band_size=args.z_band_size,
            compress_mode=args.compress,
        )

    rep_train = run_fast_zband_mining(
        train_dir.name,
        train_jobs,
        train_dir,
        shards,
        meta_rows,
        ct_url_override=args.ct_url,
        source_tag=f"atlas15k_{scroll_slug}",
        sample_weight=1.0,
        include_ct_128=False,
        fetch_workers=args.fetch_workers,
        cpu_workers=args.workers,
        z_band_size=args.z_band_size,
        compress_mode=args.compress,
    )

    # Final hard on-disk zero-leakage check
    train_files = sorted(p for p in train_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    val_files = sorted(p for p in val_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")) if val_dir.is_dir() else []
    if val_boxes:
        for tf in train_files:
            low = _parse_low_xyz_from_name(tf.name, scroll)
            if low is not None and window_overlaps_exclusion(scroll, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
                raise AssertionError(f"ON-DISK LEAKAGE in {train_dir}: {tf.name}")

        holdout_spec = {
            "scroll": scroll,
            "val_bboxes": [b.to_dict() for b in val_boxes],
            "val_patch_count": len(val_patch_ids),
            "val_window_count": len(val_files),
            "train_patch_count": len(train_patch_ids),
            "train_window_count": len(train_files),
            "guard_dropped_candidate_tiles": guard_dropped,
            "symlinked_existing_train_windows": n_symlinked,
            "existing_pool_leak_audit": existing_leak_audit,
            "verified_zero_overlap_train_vs_val": True,
        }
        (val_dir / "holdout_spec.json").write_text(json.dumps(holdout_spec, indent=2), encoding="utf-8")

    summary = {
        "scroll": scroll,
        "ct_url": scan_url,
        "train_dir": str(train_dir),
        "val_dir": str(val_dir) if val_jobs else None,
        "val": rep_val,
        "train": rep_train,
        "symlinked_existing": n_symlinked,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (args.out_root / f"{scroll_slug}_mine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
