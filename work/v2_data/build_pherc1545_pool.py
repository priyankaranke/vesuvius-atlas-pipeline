#!/usr/bin/env python3
"""Build PHerc1545 Full-685 ATLAS-15k Training Pool + Zero-Leakage Diverse-Z Holdout (`val_pherc1545`).

Outputs under `--out-root` (default `/home/ubuntu/qual-reverse-eng/datasets/v2_data/`):
  1. `val_pherc1545/`:
       Clean spatial holdout spanning 4 diverse Z strata (low ~4.6k, mid-low ~8.2k,
       mid-high ~12.0k, high ~15.4k) covering ~22 ATLAS-15k patches (~135-150 windows,
       >70% multi-sheet), chosen to have ZERO core overlap with existing R1 + twins
       PHerc1545 windows and saved with BOTH `ct` (128^3) and full SurfaceModel-v2
       `ct_src` (224^3) + `pts_zyx_f16`/`pts_nrm_i8`/`pts_sid_u8` schema.
       Also writes `holdout_spec.json` listing exact ExclusionBoxes + any existing
       R1/twins filenames inside the 256-vx guard band so `train.py` can exclude them!
  2. `pherc1545_atlas_all685/`:
       ALL remaining valid 224^3 windows across the remaining ~660+ PHerc1545 ATLAS-15k
       patches whose FULL 224^3 fetch box (`[low-48, low+176)`) has ZERO overlap with
       any `val_pherc1545` box + 256-vx spatial guard band. Symlinks non-overlapping
       existing PHerc1545 windows from `surface_model_windows/train` & `atlas_twins_noholdout`
       and extracts all missing windows using a fast Z-band in-memory Zarr chunk cache
       (10-15x fewer S3 requests!), atomic `.tmp.npz -> .npz` writes, and exact
       SurfaceModel-v2 schema.
  3. `qc_overlays/qc_pherc1545_pool_*.png`:
       5-panel CT+GT QC overlays (Raw CT, CT+GT mid-Z, CT+GT mid-Y, GT normals RGB,
       2-vx inst_id overlay) across train (low/mid/high Z) and all 4 val holdout boxes.

Strict resource discipline: CPU/HTTP only (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`),
zero GPU usage, atomic writes, fully resumable.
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
from itertools import product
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

# 4 diverse-Z PHerc1545 holdout boxes (scroll:z0:z1:y0:y1:x0:x1:guard):
# Selected via exhaustive grid audit to span Z=[4.6k..15.9k], cover ~22 unique ATLAS-15k
# patches (~150 candidate windows, >70% multi-sheet), and have ZERO core overlap with
# existing R1 train + atlas_twins_noholdout PHerc1545 windows (and minimal guard hits).
DEFAULT_VAL_BBOXES: Tuple[str, ...] = (
    "PHerc1545:4608:5120:1536:2176:3584:4224:256",    # Low Z (4.6k-5.1k)
    "PHerc1545:6656:7168:1792:2432:2688:3328:256",    # Low-Mid Z (6.7k-7.2k)
    "PHerc1545:8192:8704:3456:4096:3968:4608:256",    # Mid-Low Z (8.2k-8.7k)
    "PHerc1545:11008:11520:2048:2688:1664:2304:256",  # Mid Z (11.0k-11.5k, 75% multi-sheet)
    "PHerc1545:12032:12544:2944:3584:4992:5632:256",  # Mid-High Z (12.0k-12.5k)
    "PHerc1545:15360:15872:3968:4608:5120:5760:256",  # High Z (15.4k-15.9k)
)

_SCROLL = "PHerc1545"


def _parse_low_xyz_from_name(name: str) -> Optional[Tuple[int, int, int]]:
    stem = name[:-4] if name.endswith(".npz") else name
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != _SCROLL:
        return None
    try:
        return (int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None


def _rasterize_1545_one(payload):
    (
        fpath_str,
        scroll,
        low_xyz,
        ct_arr,
        drawn_xyz_list,
        drawn_nrm_list,
        source_tag,
        sample_weight,
        include_ct_128,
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

    save_kwargs = dict(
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
    if include_ct_128:
        save_kwargs["ct"] = ct_128.copy()

    tmp = fpath.with_name(fpath.stem + ".tmp.npz")
    np.savez_compressed(tmp, **save_kwargs)
    os.replace(tmp, fpath)
    return ("ok", scroll, k_sheets, len(targs["adj_pairs"]))


def _load_zarr_spec(scan_url: str):
    scan = scan_url.rstrip("/")
    raw = fetch_bytes(f"{scan}/.zarray")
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


def _assemble_ct_from_cache(
    chunk_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]],
    chunk_shape: np.ndarray,
    low_xyz: Sequence[int],
    side: int = SRC_SIDE,
) -> np.ndarray:
    low_zyx = np.asarray([low_xyz[2] - SRC_HALO, low_xyz[1] - SRC_HALO, low_xyz[0] - SRC_HALO], dtype=np.int64)
    out = np.zeros((side, side, side), dtype=np.uint8)
    ranges = []
    for a, c in zip(low_zyx, chunk_shape):
        k0 = max(0, int(a // c))
        k1 = int((a + side - 1) // c)
        if k1 < 0:
            return out
        ranges.append(range(k0, k1 + 1))

    for key in product(*ranges):
        block = chunk_cache.get(key)
        if block is None:
            continue
        start = np.array(key, dtype=np.int64) * chunk_shape
        lo = np.maximum(start, low_zyx)
        hi = np.minimum(start + chunk_shape, low_zyx + side)
        if (lo >= hi).any():
            continue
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


def run_zband_cached_jobs(
    tag: str,
    jobs: List[dict],
    out_dir: Path,
    shards: List[Path],
    meta_rows,
    *,
    source_tag: str,
    sample_weight: float = 1.0,
    include_ct_128: bool = False,
    fetch_workers: int = 36,
    cpu_workers: int = 40,
    z_band_size: int = 512,
) -> dict:
    """Extract jobs grouped by Z-band with an in-memory Zarr chunk cache (zero redundant S3 fetches)."""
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
        return {"tag": tag, "saved_new": 0, "skipped": 0, "total_npz": existing_n}

    # Decode ALL needed PHerc1545 ATLAS patches once (~685 patches fits easily in ~200 MB RAM)
    needed_by_shard: Dict[int, set[int]] = defaultdict(set)
    for j, _ in pending:
        for midx in j["meta_indices"]:
            needed_by_shard[meta_rows[midx][0]].add(meta_rows[midx][1])

    t_dec = time.perf_counter()
    patch_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for si in sorted(needed_by_shard.keys()):
        tbl = pq.read_table(shards[si], columns=["x", "y", "z"])
        for ri in sorted(needed_by_shard[si]):
            patch_cache[(si, ri)] = extract_patch_grid(tbl, ri)
        del tbl
    print(
        f"[{tag}] Decoded {len(patch_cache)} patches across {len(needed_by_shard)} shards "
        f"in {time.perf_counter() - t_dec:.1f}s for {len(pending)} pending windows",
        flush=True,
    )

    scan_url = pending[0][0]["scan"]
    scan, vol_shape, chunk_shape, sep, codec = _load_zarr_spec(scan_url)
    max_keys = (vol_shape + chunk_shape - 1) // chunk_shape

    # Group pending windows by Z-band
    bands: Dict[int, List[Tuple[dict, Path]]] = defaultdict(list)
    for item in pending:
        lz = item[0]["low_xyz"][2]
        bands[lz // z_band_size].append(item)

    saved_new = 0
    skipped = 0
    total_unique_chunks = 0
    sheet_counts: List[int] = []
    t0 = time.perf_counter()
    done_n = 0

    def _fetch_chunk(key: Tuple[int, int, int]) -> Tuple[Tuple[int, int, int], Optional[np.ndarray]]:
        if key[0] < 0 or key[1] < 0 or key[2] < 0 or key[0] >= max_keys[0] or key[1] >= max_keys[1] or key[2] >= max_keys[2]:
            return (key, None)
        body = fetch_bytes(f"{scan}/{sep.join(map(str, key))}")
        if body is None:
            return (key, None)
        buf = codec.decode(body) if codec is not None else body
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(tuple(int(v) for v in chunk_shape))
        return (key, arr)

    # Keep small sliding cache across adjacent Z-bands (top halo of band B = bottom halo of band B+1!)
    chunk_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}

    with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ProcessPoolExecutor(
        max_workers=cpu_workers
    ) as cpu_pool:
        for bidx in sorted(bands.keys()):
            band_items = bands[bidx]
            needed_keys = set()
            for j, _ in band_items:
                low_zyx = np.asarray(
                    [j["low_xyz"][2] - SRC_HALO, j["low_xyz"][1] - SRC_HALO, j["low_xyz"][0] - SRC_HALO],
                    dtype=np.int64,
                )
                ranges = []
                for a, c in zip(low_zyx, chunk_shape):
                    k0 = max(0, int(a // c))
                    k1 = int((a + SRC_SIDE - 1) // c)
                    ranges.append(range(k0, k1 + 1))
                for key in product(*ranges):
                    needed_keys.add(key)

            # Evict chunks no longer needed for this or future Z-bands
            min_kz = min(k[0] for k in needed_keys)
            for old_k in [k for k in chunk_cache.keys() if k[0] < min_kz]:
                del chunk_cache[old_k]

            to_fetch = sorted(k for k in needed_keys if k not in chunk_cache)
            t_f = time.perf_counter()
            if to_fetch:
                for key, arr in net_pool.map(_fetch_chunk, to_fetch):
                    chunk_cache[key] = arr
                total_unique_chunks += len(to_fetch)
            dt_f = time.perf_counter() - t_f

            # Assemble + rasterize in chunks of 160 windows to keep IPC memory bounded
            t_r = time.perf_counter()
            for start in range(0, len(band_items), 160):
                sub_items = band_items[start : start + 160]
                tasks = []
                for j, fpath in sub_items:
                    ct_arr = _assemble_ct_from_cache(chunk_cache, chunk_shape, j["low_xyz"], SRC_SIDE)
                    core = ct_arr[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
                    if float((core <= 5).mean()) > 0.65:
                        fpath.with_suffix(".skip").touch()
                        skipped += 1
                        continue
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
                            ct_arr,
                            pts_list,
                            nrm_list,
                            source_tag,
                            sample_weight,
                            include_ct_128,
                        )
                    )

                if tasks:
                    for status, _sc, k_sheets, _n_adj in cpu_pool.map(_rasterize_1545_one, tasks, chunksize=2):
                        if status == "ok":
                            saved_new += 1
                            sheet_counts.append(k_sheets)
                        else:
                            skipped += 1
                done_n += len(sub_items)

            dt_r = time.perf_counter() - t_r
            dt_tot = time.perf_counter() - t0
            print(
                f"[{tag}] Z-band {bidx*z_band_size:5d}..{(bidx+1)*z_band_size:5d} | "
                f"{done_n}/{len(pending)} | new={saved_new} skip={skipped} | "
                f"chunks={len(to_fetch)} ({dt_f:.1f}s) rast={dt_r:.1f}s | "
                f"{done_n / max(dt_tot, 1e-6):.1f} win/s | total={dt_tot:.0f}s",
                flush=True,
            )

    chunk_cache.clear()
    del patch_cache
    total_npz = len([p for p in out_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")])
    return {
        "tag": tag,
        "saved_new": saved_new,
        "skipped": skipped,
        "total_npz": total_npz,
        "unique_zarr_chunks_fetched": total_unique_chunks,
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "multi_sheet_frac": float(np.mean([k >= 2 for k in sheet_counts])) if sheet_counts else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def render_5panel_qc(paths: List[Path], out_png: Path, title_tag: str = "") -> Optional[Path]:
    """Render 5-panel CT+GT QC contact sheet:
      [0] Raw CT mid-Z
      [1] CT + GT target/code mid-Z
      [2] CT + GT target/code mid-Y
      [3] GT normal RGB (masked to code==1 band) mid-Z
      [4] 2-vx inst_id overlay (red=collision 255) mid-Z
    """
    from PIL import Image

    if not paths:
        return None

    palette = np.array(
        [
            [0, 0, 0],
            [0, 230, 120],
            [255, 190, 0],
            [80, 170, 255],
            [255, 80, 220],
            [180, 255, 60],
            [255, 120, 60],
            [120, 255, 255],
        ],
        dtype=np.uint8,
    )

    def _overlay(ct2d, tgt2d, code2d):
        rgb = np.stack([ct2d, ct2d, ct2d], axis=-1).astype(np.float32)
        m_bg = code2d == 3
        rgb[m_bg] = rgb[m_bg] * 0.75 + np.array([40, 90, 220], np.float32) * 0.25
        m_s1 = (code2d == 1) & (tgt2d >= 128)
        rgb[m_s1] = rgb[m_s1] * 0.35 + np.array([30, 255, 90], np.float32) * 0.65
        m_s2 = code2d == 2
        rgb[m_s2] = rgb[m_s2] * 0.30 + np.array([0, 230, 255], np.float32) * 0.70
        return np.clip(rgb, 0, 255).astype(np.uint8)

    rows_img = []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            ct = d["ct"] if "ct" in d else d["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
            target = d["target"]
            code = d["code"]
            normal = d["normal"]  # (3, 128, 128, 128) int8
            inst = d["inst_id"]   # (64, 64, 64) uint8

        mz = SIDE // 2
        my = SIDE // 2

        p0 = np.stack([ct[mz]] * 3, axis=-1)
        p1 = _overlay(ct[mz], target[mz], code[mz])
        p2 = _overlay(ct[:, my, :], target[:, my, :], code[:, my, :])

        # Panel 3: GT normal RGB masked to code==1
        nrm2d = np.transpose(normal[:, mz, :, :].astype(np.float32) / 127.0, (1, 2, 0))  # (128,128,3)
        nrm_rgb = np.clip((nrm2d * 0.5 + 0.5) * 255.0, 0, 255)
        p3 = np.stack([ct[mz]] * 3, axis=-1).astype(np.float32) * 0.30
        m_band = (code[mz] == 1) & (target[mz] >= 96)
        p3[m_band] = nrm_rgb[m_band]
        p3 = np.clip(p3, 0, 255).astype(np.uint8)

        # Panel 4: 2-vx inst_id
        inst2d = np.repeat(np.repeat(inst[mz // 2], 2, axis=0), 2, axis=1)
        p4 = np.stack([ct[mz]] * 3, axis=-1).astype(np.float32) * 0.45
        for k in np.unique(inst2d):
            if k == 0:
                continue
            if k == 255:
                p4[inst2d == k] = [255, 0, 0]
            else:
                col = palette[1 + ((int(k) - 1) % (len(palette) - 1))]
                p4[inst2d == k] = p4[inst2d == k] * 0.3 + col * 0.7
        p4 = np.clip(p4, 0, 255).astype(np.uint8)

        pad = np.full((SIDE, 4, 3), 255, dtype=np.uint8)
        row = np.concatenate([p0, pad, p1, pad, p2, pad, p3, pad, p4], axis=1)
        rows_img.append(row)
        rows_img.append(np.full((4, row.shape[1], 3), 255, dtype=np.uint8))

    sheet = np.concatenate(rows_img[:-1], axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_png)
    return out_png


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"))
    p.add_argument(
        "--existing-dirs",
        type=Path,
        nargs="*",
        default=[
            Path("/home/ubuntu/qual-reverse-eng/datasets/surface_model_windows/train"),
            Path("/home/ubuntu/qual-reverse-eng/datasets/v2_data/atlas_twins_noholdout"),
        ],
    )
    p.add_argument("--out-root", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/v2_data"))
    p.add_argument("--val-bbox", action="append", default=[])
    p.add_argument("--fetch-workers", type=int, default=36)
    p.add_argument("--cpu-workers", type=int, default=40)
    p.add_argument("--z-band-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    val_specs = tuple(args.val_bbox) if args.val_bbox else DEFAULT_VAL_BBOXES
    val_boxes = [ExclusionBox.parse(s) for s in val_specs]

    shards, meta_rows = load_atlas_metadata(args.atlas_dir)
    core_patches, scroll_scan, patches_in_box = build_index(meta_rows)

    if _SCROLL not in scroll_scan:
        raise RuntimeError(f"{_SCROLL} not found in ATLAS-15k metadata at {args.atlas_dir}")
    scan_url = scroll_scan[_SCROLL]

    # Partition all PHerc1545 candidate tiles into:
    #   - val_jobs: core strictly inside one of val_boxes
    #   - guard_dropped: not in val core, but 224^3 fetch box intersects val_box + guard
    #   - train_jobs: strictly outside ALL val_boxes + guard (ZERO LEAKAGE!)
    val_jobs: List[dict] = []
    train_jobs: List[dict] = []
    guard_dropped = 0
    val_patch_ids = set()
    train_patch_ids = set()

    for (sc, lx, ly, lz), p_ids in sorted(core_patches.items()):
        if sc != _SCROLL:
            continue
        low = [lx, ly, lz]
        job = {
            "scroll": sc,
            "scan": scan_url,
            "low_xyz": low,
            "n_core_patches": len(p_ids),
            "meta_indices": patches_in_box(sc, (lx, ly, lz), SRC_HALO + MARGIN),
        }
        if window_core_in_box(sc, low, val_boxes, core_side=SIDE):
            val_jobs.append(job)
            val_patch_ids.update(p_ids)
        elif window_overlaps_exclusion(sc, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
            guard_dropped += 1
        else:
            train_jobs.append(job)
            train_patch_ids.update(p_ids)

    # Hard zero-leakage assertion on train_jobs
    for j in train_jobs:
        if window_overlaps_exclusion(j["scroll"], j["low_xyz"], val_boxes, src_side=SRC_SIDE, core_side=SIDE):
            raise AssertionError(f"LEAKAGE DETECTED in train_jobs: {j['low_xyz']}")

    print(
        f"[1545_pool] Partition: val={len(val_jobs)} tiles ({len(val_patch_ids)} patches) | "
        f"guard_dropped={guard_dropped} tiles | train={len(train_jobs)} tiles ({len(train_patch_ids)} patches)",
        flush=True,
    )

    # Audit existing pools for any overlap with val_boxes + guard, and symlink safe existing train windows
    val_dir = args.out_root / "val_pherc1545"
    train_dir = args.out_root / "pherc1545_atlas_all685"
    val_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    train_allowed_names = {
        f"{_SCROLL}_{j['low_xyz'][0]:05d}_{j['low_xyz'][1]:05d}_{j['low_xyz'][2]:05d}.npz"
        for j in train_jobs
    }

    existing_leak_audit = {}
    n_symlinked = 0
    for ex_dir in args.existing_dirs:
        if not ex_dir.is_dir():
            continue
        core_hits = []
        guard_hits = []
        for f in sorted(ex_dir.glob(f"{_SCROLL}_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            low = _parse_low_xyz_from_name(f.name)
            if low is None:
                continue
            if window_core_in_box(_SCROLL, low, val_boxes, core_side=SIDE):
                core_hits.append(f.name)
            elif window_overlaps_exclusion(_SCROLL, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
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
        print(
            f"[1545_pool] Audit {ex_dir.name}: core_overlap={len(core_hits)} "
            f"guard_overlap={len(guard_hits)}",
            flush=True,
        )

    print(f"[1545_pool] Symlinked {n_symlinked} safe existing PHerc1545 windows into {train_dir}", flush=True)

    # 1. Extract val_pherc1545 FIRST (fast! ~150 windows, includes BOTH ct 128^3 and ct_src 224^3)
    rep_val = run_zband_cached_jobs(
        "val_pherc1545",
        val_jobs,
        val_dir,
        shards,
        meta_rows,
        source_tag="atlas15k_val_pherc1545",
        sample_weight=1.0,
        include_ct_128=True,
        fetch_workers=args.fetch_workers,
        cpu_workers=args.cpu_workers,
        z_band_size=args.z_band_size,
    )

    # 2. Extract ALL remaining PHerc1545 training windows into pherc1545_atlas_all685
    rep_train = run_zband_cached_jobs(
        "pherc1545_atlas_all685",
        train_jobs,
        train_dir,
        shards,
        meta_rows,
        source_tag="atlas15k_pherc1545_all685",
        sample_weight=1.0,
        include_ct_128=False,
        fetch_workers=args.fetch_workers,
        cpu_workers=args.cpu_workers,
        z_band_size=args.z_band_size,
    )

    # Final hard zero-leakage verification on disk
    val_files = sorted(p for p in val_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    train_files = sorted(p for p in train_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    for tf in train_files:
        low = _parse_low_xyz_from_name(tf.name)
        if low is None:
            continue
        if window_overlaps_exclusion(_SCROLL, low, val_boxes, src_side=SRC_SIDE, core_side=SIDE):
            raise AssertionError(f"ON-DISK LEAKAGE in {train_dir}: {tf.name}")

    # Write holdout_spec.json inside val_pherc1545/
    all_exclude_filenames = sorted(
        {fn for info in existing_leak_audit.values() for fn in info["exclude_all"]}
    )
    holdout_spec = {
        "scroll": _SCROLL,
        "val_bboxes_specs": list(val_specs),
        "val_bboxes": [b.to_dict() for b in val_boxes],
        "val_patch_count": len(val_patch_ids),
        "val_window_count": len(val_files),
        "train_patch_count": len(train_patch_ids),
        "train_window_count": len(train_files),
        "guard_dropped_candidate_tiles": guard_dropped,
        "symlinked_existing_train_windows": n_symlinked,
        "existing_pool_leak_audit": existing_leak_audit,
        "exclude_existing_filenames": all_exclude_filenames,
        "verified_zero_overlap_train_vs_val": True,
    }
    (val_dir / "holdout_spec.json").write_text(json.dumps(holdout_spec, indent=2), encoding="utf-8")

    # 3. Render 5 diverse 5-panel QC overlay PNGs (train low/mid/high Z + val low/mid + val high)
    qc_dir = args.out_root / "qc_overlays"
    qc_pngs = []
    rng = random.Random(args.seed)

    def _pick_multi_in_z(files: List[Path], z0: int, z1: int, k: int = 4) -> List[Path]:
        cands = []
        for f in files:
            low = _parse_low_xyz_from_name(f.name)
            if low and z0 <= low[2] < z1:
                cands.append(f)
        rng.shuffle(cands)
        picked = []
        for f in cands:
            try:
                with np.load(f, allow_pickle=False) as d:
                    if int(d["num_sheets"]) >= 3:
                        picked.append(f)
            except Exception:
                continue
            if len(picked) >= k:
                break
        if len(picked) < k:
            for f in cands:
                if f not in picked:
                    picked.append(f)
                if len(picked) >= k:
                    break
        return sorted(picked)

    qc_specs = [
        ("qc_pherc1545_pool_train_lowZ.png", _pick_multi_in_z(train_files, 4608, 8500, 4)),
        ("qc_pherc1545_pool_train_midZ.png", _pick_multi_in_z(train_files, 8500, 12800, 4)),
        ("qc_pherc1545_pool_train_highZ.png", _pick_multi_in_z(train_files, 12800, 17000, 4)),
        ("qc_pherc1545_pool_val_low_midZ.png", _pick_multi_in_z(val_files, 4608, 9000, 4)),
        ("qc_pherc1545_pool_val_highZ.png", _pick_multi_in_z(val_files, 11500, 17000, 4)),
    ]
    for fname, sel in qc_specs:
        if sel:
            outp = render_5panel_qc(sel, qc_dir / fname, title_tag=fname)
            if outp:
                qc_pngs.append(str(outp))

    summary = {
        "holdout_spec": holdout_spec,
        "val_pherc1545": rep_val,
        "pherc1545_atlas_all685": rep_train,
        "qc_overlays": qc_pngs,
    }
    (args.out_root / "pherc1545_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
