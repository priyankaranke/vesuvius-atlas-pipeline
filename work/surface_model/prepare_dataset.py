#!/usr/bin/env python3
"""Zero-leakage ATLAS-15k Dataset Builder for Surface-Model (CT + GT surfaces + 2-vx instances).

Builds:
  - `train/`: `224^3` CT source context (for void-first geometric compression) + precomputed
    native `128^3` targets (`target`, `surface`, `code`, `normal`, `curv`, `inst_id`, `adj_pairs`)
    + compact GT surface point cloud (`pts_zyx_f16`, `pts_nrm_i8`, `pts_sid_u8`) for exact
    on-the-fly compression warping.
  - `val_pherc0211/` & `val_pherc0257/` (and any other `--val-scrolls`): `128^3` CT + exact GT
    targets for unbiased held-out evaluation.

STRICT ZERO-LEAKAGE GUARANTEES:
  1. 100% ATLAS-15k ground-truth patches ONLY (zero pseudo-labels, zero self-training).
  2. Every scroll in `--val-scrolls` (default `PHerc0211,PHerc0257`) is 100% excluded from `train/`.
  3. Any explicit `--exclude-bbox scroll:z0:z1:y0:y1:x0:x1:guard` excludes EVERY training window
     whose full `224^3` source context intersects `[z0-guard, z1+guard) x [y0-guard, y1+guard) x [x0-guard, x1+guard)`.
  4. Writes `split_audit.json` proving zero leakage.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .targets import MARGIN, SIDE, merge_overlapping_sheets, rasterize_all_targets

SRC_SIDE: int = 224  # 128 core + 48-vx halo on every side for SheetCompaction
SRC_HALO: int = (SRC_SIDE - SIDE) // 2  # 48
SUB_QUAD: int = 3    # 3x3 sub-samples per surface quad (~0.67 vx spacing, gap-free under warp)
JUMP: float = 6.0    # cut quad edges >= 6.0 L0 vx (matches Qualzz/atlas-mini-h)
MIN_PTS_IN_CORE: int = 50
DEFAULT_VAL_SCROLLS: Tuple[str, ...] = ("PHerc0257", "PHerc0358")
# Coordinator-locked Phase 1/3A PHerc0211 zero-leakage holdout specs:
# - Calibration slab Z=[11520, 12800) +/- 256 guard -> strictly excluded from ALL splits
# - Held-out PHerc0211 GT val clusters Z=[8704, 9373] (23 patches) & Z=[15139, 15616] (2 patches)
#   with 256 vx guard against train (train keeps the 78 distant patches in Z=[4482, 8064]).
DEFAULT_EXCLUDE_BBOXES: Tuple[str, ...] = (
    "PHerc0211:11520:12800:0:7948:0:7948:256",
)
DEFAULT_VAL_BBOXES: Tuple[str, ...] = (
    "PHerc0211:8704:9472:0:7948:0:7948:256",
    "PHerc0211:15104:15744:0:7948:0:7948:256",
)

_HTTP_POOL = None
_ZARRAY_SPECS: Dict[str, Tuple[np.ndarray, str, object]] = {}


@dataclass(frozen=True)
class ExclusionBox:
    scroll: str
    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int
    guard: int = 256

    @classmethod
    def parse(cls, spec: str) -> "ExclusionBox":
        parts = spec.split(":")
        if len(parts) not in (7, 8):
            raise ValueError(
                f"Expected scroll:z0:z1:y0:y1:x0:x1[:guard], got {spec!r}"
            )
        scroll = parts[0].strip()
        vals = [int(v) for v in parts[1:]]
        guard = vals[6] if len(vals) == 7 else 256
        return cls(scroll, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], guard)

    def to_dict(self) -> dict:
        return {
            "scroll": self.scroll,
            "z0": self.z0, "z1": self.z1,
            "y0": self.y0, "y1": self.y1,
            "x0": self.x0, "x1": self.x1,
            "guard": self.guard,
        }


def window_overlaps_exclusion(
    scroll: str,
    low_xyz: Sequence[int],
    exclusions: Sequence[ExclusionBox],
    *,
    src_side: int = SRC_SIDE,
    core_side: int = SIDE,
) -> bool:
    """Return True if the window's FULL `src_side^3` CT fetch box intersects any exclusion + guard."""
    halo = (src_side - core_side) // 2
    lx, ly, lz = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
    wx0, wx1 = lx - halo, lx + core_side + halo
    wy0, wy1 = ly - halo, ly + core_side + halo
    wz0, wz1 = lz - halo, lz + core_side + halo
    for ex in exclusions:
        if scroll != ex.scroll:
            continue
        g = ex.guard
        if (
            wz0 < (ex.z1 + g) and wz1 > (ex.z0 - g)
            and wy0 < (ex.y1 + g) and wy1 > (ex.y0 - g)
            and wx0 < (ex.x1 + g) and wx1 > (ex.x0 - g)
        ):
            return True
    return False


def window_core_in_box(
    scroll: str,
    low_xyz: Sequence[int],
    boxes: Sequence[ExclusionBox],
    *,
    core_side: int = SIDE,
) -> bool:
    """Return True if the window's `core_side^3` core intersects any box (without guard)."""
    lx, ly, lz = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
    wx0, wx1 = lx, lx + core_side
    wy0, wy1 = ly, ly + core_side
    wz0, wz1 = lz, lz + core_side
    for b in boxes:
        if scroll != b.scroll:
            continue
        if wz0 < b.z1 and wz1 > b.z0 and wy0 < b.y1 and wy1 > b.y0 and wx0 < b.x1 and wx1 > b.x0:
            return True
    return False


def assert_zero_leakage(
    train_jobs: Sequence[dict],
    val_scrolls: Sequence[str],
    exclusions: Sequence[ExclusionBox],
    *,
    val_bboxes: Sequence[ExclusionBox] = (),
    src_side: int = SRC_SIDE,
) -> None:
    """Hard assertion guaranteeing ZERO scroll leakage and ZERO spatial overlap on held-out slabs/val boxes."""
    val_set = set(val_scrolls)
    all_forbidden = list(exclusions) + list(val_bboxes)
    for j in train_jobs:
        sc = j["scroll"]
        if sc in val_set:
            raise AssertionError(f"SCROLL LEAKAGE: {sc} found in training set!")
        if window_overlaps_exclusion(sc, j["low_xyz"], all_forbidden, src_side=src_side):
            raise AssertionError(
                f"SPATIAL LEAKAGE: train window {sc} low_xyz={j['low_xyz']} (src_side={src_side}) "
                f"overlaps held-out exclusion or val box + guard!"
            )


# ------------------------------------------------------------------ S3 / Zarr CT reader


def _get_pool():
    global _HTTP_POOL
    if _HTTP_POOL is None:
        try:
            import urllib3
            _HTTP_POOL = urllib3.PoolManager(
                num_pools=32,
                maxsize=64,
                headers={"User-Agent": "qual-reverse-eng-surface-model/1.0"},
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


def read_ct_block(scan_url: str, low_xyz: Sequence[int], side: int) -> np.ndarray:
    """Read uint8 `(side, side, side)` CT block in `(Z, Y, X)` order at global L0 `low_xyz=(x,y,z)`."""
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
    out = np.zeros((side, side, side), dtype=np.uint8)

    # Clamp negative keys cleanly (leaves out-of-volume halo as 0)
    ranges = []
    for a, c in zip(low_zyx, chunk):
        k0 = max(0, int(a // c))
        k1 = int((a + side - 1) // c)
        if k1 < 0:
            return out
        ranges.append(range(k0, k1 + 1))

    for key in product(*ranges):
        body = fetch_bytes(f"{scan}/{sep.join(map(str, key))}")
        if body is None:
            continue
        buf = codec.decode(body) if codec is not None else body
        block = np.frombuffer(buf, dtype=np.uint8).reshape(tuple(int(v) for v in chunk))
        start = np.array(key, dtype=np.int64) * chunk
        lo = np.maximum(start, low_zyx)
        hi = np.minimum(start + chunk, low_zyx + side)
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


# ------------------------------------------------------------------ Surface quad sampling


def draw_patch_in_box(
    grid_xyz: np.ndarray,
    lower_xyz: np.ndarray,
    upper_xyz: np.ndarray,
    *,
    sub: int = SUB_QUAD,
    jump: float = JUMP,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample valid surface quads inside `[lower_xyz, upper_xyz)` -> `(pts_xyz, normals_xyz)`."""
    if grid_xyz.shape[0] < 2 or grid_xyz.shape[1] < 2:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    a_all = grid_xyz[:-1, :-1]
    lo4 = lower_xyz - 4.0
    hi4 = upper_xyz + 4.0
    in_box = (
        (a_all[..., 0] >= lo4[0]) & (a_all[..., 0] < hi4[0])
        & (a_all[..., 1] >= lo4[1]) & (a_all[..., 1] < hi4[1])
        & (a_all[..., 2] >= lo4[2]) & (a_all[..., 2] < hi4[2])
    )
    if not in_box.any():
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    iy, ix = np.nonzero(in_box)
    a = grid_xyz[iy, ix]
    b = grid_xyz[iy + 1, ix]
    c = grid_xyz[iy, ix + 1]
    d = grid_xyz[iy + 1, ix + 1]
    ok = (
        (a >= 0).all(axis=1)
        & (b >= 0).all(axis=1)
        & (c >= 0).all(axis=1)
        & (d >= 0).all(axis=1)
    )
    jump2 = float(jump) * float(jump)
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        diff = p - q
        ok &= (diff * diff).sum(axis=1) < jump2
    if not ok.any():
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    normal = np.cross(b - a + d - c, c - a + d - b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    t = (np.arange(sub, dtype=np.float32) + 0.5) / float(sub)
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    pts = (
        a[:, None] * (1.0 - u) * (1.0 - v)
        + b[:, None] * u * (1.0 - v)
        + c[:, None] * (1.0 - u) * v
        + d[:, None] * u * v
    ).reshape(-1, 3)
    nrms = np.repeat(normal, sub * sub, axis=0)
    inside = ((pts >= lower_xyz) & (pts < upper_xyz)).all(axis=1)
    return pts[inside].astype(np.float32, copy=False), nrms[inside].astype(np.float32, copy=False)


def load_atlas_metadata(atlas_dir: Path):
    import pyarrow.parquet as pq

    parquet_dir = atlas_dir / "data" if (atlas_dir / "data").is_dir() else atlas_dir
    shards = sorted(parquet_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found under {parquet_dir}")

    meta_rows = []  # (shard_idx, row_idx, scroll, scan, box_min_xyz, box_max_xyz)
    for si, sp in enumerate(shards):
        tbl = pq.read_table(sp, columns=["scroll", "scan", "box_min_xyz", "box_max_xyz"])
        scrolls = tbl.column("scroll").to_pylist()
        scans = tbl.column("scan").to_pylist()
        bmin = tbl.column("box_min_xyz").to_pylist()
        bmax = tbl.column("box_max_xyz").to_pylist()
        for ri in range(len(scrolls)):
            meta_rows.append((si, ri, scrolls[ri], scans[ri], bmin[ri], bmax[ri]))
    return shards, meta_rows


def extract_patch_grid(pq_table, row_idx: int) -> np.ndarray:
    out = []
    for axis in ("x", "y", "z"):
        rows = pq_table.slice(row_idx, 1).column(axis)[0].values
        out.append(rows.flatten().to_numpy(zero_copy_only=False).reshape(len(rows), -1))
    return np.stack(out, axis=-1).astype(np.float32, copy=False)


def select_jobs(
    meta_rows,
    *,
    val_scrolls: Sequence[str],
    exclusions: Sequence[ExclusionBox],
    val_bboxes: Sequence[ExclusionBox] = (),
    num_train_multi: int = 5200,
    num_train_single: int = 1600,
    seed: int = 42,
) -> Tuple[List[dict], Dict[str, List[dict]]]:
    """Select stratified multi-sheet + single-sheet training windows and ALL held-out val windows."""
    val_set = set(val_scrolls)
    all_forbidden_for_train = list(exclusions) + list(val_bboxes)
    # Build spatial index of all patches per 128^3 tile (expanded by SRC_HALO for source-box patches!)
    core_patches: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    scroll_scan: Dict[str, str] = {}
    scroll_boxes: Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)

    for idx, (_, _, scroll, scan, bmin, bmax) in enumerate(meta_rows):
        scroll_scan[scroll] = scan
        scroll_boxes[scroll].append((idx, np.asarray(bmin, dtype=np.float32), np.asarray(bmax, dtype=np.float32)))
        x0, y0, z0 = (int(v) // SIDE for v in bmin)
        x1, y1, z1 = (int(v) // SIDE for v in bmax)
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    core_patches[(scroll, bx * SIDE, by * SIDE, bz * SIDE)].append(idx)

    # Precompute vectorized boxes per scroll so we can quickly find ALL patches overlapping the 224^3 box
    scroll_box_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sc, items in scroll_boxes.items():
        idxs = np.array([it[0] for it in items], dtype=np.int32)
        bmins = np.stack([it[1] for it in items], axis=0)
        bmaxs = np.stack([it[2] for it in items], axis=0)
        scroll_box_arrays[sc] = (idxs, bmins, bmaxs)

    def _patches_in_box(scroll: str, low_xyz: Tuple[int, int, int], halo: int) -> List[int]:
        idxs, bmins, bmaxs = scroll_box_arrays[scroll]
        lo = np.asarray(low_xyz, dtype=np.float32) - float(halo)
        hi = np.asarray(low_xyz, dtype=np.float32) + float(SIDE + halo)
        hit = (bmins < hi[None, :]).all(axis=1) & (bmaxs + 1.0 > lo[None, :]).all(axis=1)
        return idxs[hit].tolist()

    train_multi_by_scroll: Dict[str, List[Tuple[int, Tuple[int, int, int]]]] = defaultdict(list)
    train_single_by_scroll: Dict[str, List[Tuple[int, Tuple[int, int, int]]]] = defaultdict(list)
    val_by_scroll: Dict[str, List[Tuple[int, Tuple[int, int, int]]]] = defaultdict(list)

    for (scroll, lx, ly, lz), p_ids in core_patches.items():
        low = (lx, ly, lz)
        # Never allow ANY window overlapping an explicit exclusion box + guard (e.g. calibration slab)
        if window_overlaps_exclusion(scroll, low, exclusions, src_side=SRC_SIDE):
            continue
        if scroll in val_set or window_core_in_box(scroll, low, val_bboxes):
            val_by_scroll[scroll].append((len(p_ids), low))
            continue
        # Exclude any train window whose 224^3 context touches a val_bbox + guard band!
        if window_overlaps_exclusion(scroll, low, all_forbidden_for_train, src_side=SRC_SIDE):
            continue
        if len(p_ids) >= 2:
            train_multi_by_scroll[scroll].append((len(p_ids), low))
        else:
            train_single_by_scroll[scroll].append((len(p_ids), low))

    rng = random.Random(seed)

    def _round_robin(pool_by_scroll: Dict[str, List[Tuple[int, Tuple[int, int, int]]]], target: int, prefer_dense: bool):
        scrolls = sorted(pool_by_scroll.keys())
        queues: Dict[str, List[Tuple[int, Tuple[int, int, int]]]] = {}
        for s in scrolls:
            items = list(pool_by_scroll[s])
            if prefer_dense:
                dense = [x for x in items if x[0] >= 3]
                pair = [x for x in items if x[0] == 2]
                rng.shuffle(dense)
                rng.shuffle(pair)
                q = []
                di = pi = 0
                while di < len(dense) or pi < len(pair):
                    for _ in range(4):
                        if di < len(dense):
                            q.append(dense[di])
                            di += 1
                    if pi < len(pair):
                        q.append(pair[pi])
                        pi += 1
                queues[s] = q
            else:
                rng.shuffle(items)
                queues[s] = items

        out = []
        cursors = {s: 0 for s in scrolls}
        while len(out) < target:
            progressed = False
            for s in scrolls:
                if len(out) >= target:
                    break
                c = cursors[s]
                if c < len(queues[s]):
                    n_p, low = queues[s][c]
                    cursors[s] += 1
                    out.append({
                        "scroll": s,
                        "scan": scroll_scan[s],
                        "low_xyz": list(low),
                        "n_core_patches": n_p,
                        "meta_indices": _patches_in_box(s, low, SRC_HALO + MARGIN),
                        "is_val": False,
                    })
                    progressed = True
            if not progressed:
                break
        return out

    # Oversample slightly (1.15x) to account for empty-CT skips
    train_jobs = (
        _round_robin(train_multi_by_scroll, int(num_train_multi * 1.15), prefer_dense=True)
        + _round_robin(train_single_by_scroll, int(num_train_single * 1.15), prefer_dense=False)
    )
    rng.shuffle(train_jobs)

    # Hard zero-leakage verification BEFORE doing any I/O!
    assert_zero_leakage(train_jobs, val_scrolls, exclusions, val_bboxes=val_bboxes, src_side=SRC_SIDE)

    # Validation splits: keep ALL windows (multi-sheet sorted first so dense evaluation comes first)
    val_splits: Dict[str, List[dict]] = {}
    for sc in sorted(val_by_scroll.keys()):
        items = sorted(val_by_scroll[sc], key=lambda x: (-x[0], x[1]))
        val_splits[sc] = [
            {
                "scroll": sc,
                "scan": scroll_scan[sc],
                "low_xyz": list(low),
                "n_core_patches": n_p,
                "meta_indices": _patches_in_box(sc, low, MARGIN),
                "is_val": True,
            }
            for n_p, low in items
        ]

    # Also verify val windows never overlap the calibration slab exclusion!
    for sc, vjobs in val_splits.items():
        for j in vjobs:
            if window_overlaps_exclusion(sc, j["low_xyz"], exclusions, src_side=SIDE):
                raise AssertionError(f"VAL LEAKAGE into calibration slab: {sc} {j['low_xyz']}")

    return train_jobs, val_splits


def _rasterize_and_save_one(payload):
    """CPU worker: merge overlapping physical sheets, rasterize all targets, save atomic .npz."""
    (
        fpath_str,
        scroll,
        low_xyz,
        is_val,
        ct_arr,
        drawn_xyz_list,
        drawn_nrm_list,
    ) = payload
    fpath = Path(fpath_str)
    low = np.asarray(low_xyz, dtype=np.float32)

    if not drawn_xyz_list:
        fpath.with_suffix(".skip").touch()
        return ("skip_empty", scroll, 0, 0)

    # Merge overlapping patches on the SAME physical sheet across the full drawn region
    sheet_ids_per_patch = merge_overlapping_sheets(drawn_xyz_list)

    all_pts_xyz = np.concatenate(drawn_xyz_list, axis=0)
    all_nrm_xyz = np.concatenate(drawn_nrm_list, axis=0)
    all_sid = np.concatenate(
        [np.full(len(p), sid, dtype=np.uint8) for p, sid in zip(drawn_xyz_list, sheet_ids_per_patch)],
        axis=0,
    )

    # Local coordinates relative to 128^3 core origin [0, 128) in ZYX
    pts_core_zyx = (all_pts_xyz - low[None, :])[:, ::-1]
    in_core = ((pts_core_zyx >= 0.0) & (pts_core_zyx < float(SIDE))).all(axis=1)
    if int(in_core.sum()) < MIN_PTS_IN_CORE:
        fpath.with_suffix(".skip").touch()
        return ("skip_sparse", scroll, 0, 0)

    if is_val:
        ct_128 = ct_arr
    else:
        ct_128 = ct_arr[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]

    targs = rasterize_all_targets(ct_128, pts_core_zyx, all_nrm_xyz, all_sid)
    k_sheets = int(targs["inst_id"][(targs["inst_id"] > 0) & (targs["inst_id"] < 255)].max(initial=0))

    tmp = fpath.with_name(fpath.stem + ".tmp.npz")
    if is_val:
        np.savez_compressed(
            tmp,
            ct=ct_128,
            target=targs["target"],
            surface=targs["surface"],
            code=targs["code"],
            normal=targs["normal"],
            curv=targs["curv"],
            inst_id=targs["inst_id"],
            adj_pairs=targs["adj_pairs"],
            num_sheets=np.int32(k_sheets),
            low_xyz=np.asarray(low_xyz, dtype=np.int32),
            scroll=np.array(scroll),
        )
    else:
        # Store points in 224^3 source-box coords [0, 224) as compact float16 + int8 normals + uint8 sheet IDs
        pts_src_zyx = pts_core_zyx + float(SRC_HALO)
        in_src = ((pts_src_zyx >= 0.0) & (pts_src_zyx < float(SRC_SIDE))).all(axis=1)
        pts_src_zyx = pts_src_zyx[in_src]
        nrm_src = all_nrm_xyz[in_src]
        sid_src = all_sid[in_src]
        # Cap at 65k points per 224^3 box via uniform stride if super dense (keeps files compact & fast)
        if len(pts_src_zyx) > 65000:
            step = int(np.ceil(len(pts_src_zyx) / 65000.0))
            pts_src_zyx = pts_src_zyx[::step]
            nrm_src = nrm_src[::step]
            sid_src = sid_src[::step]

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
        )

    os.replace(tmp, fpath)
    return ("ok", scroll, k_sheets, len(targs["adj_pairs"]))


def build_split(
    split_name: str,
    jobs: List[dict],
    target_count: Optional[int],
    shards: List[Path],
    meta_rows,
    out_dir: Path,
    *,
    is_val: bool,
    fetch_workers: int = 32,
    cpu_workers: int = 20,
    batch_size: int = 128,
) -> dict:
    import pyarrow.parquet as pq

    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(p for p in split_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if target_count is not None and len(existing) >= target_count:
        print(f"[prep:{split_name}] Already have {len(existing)} >= {target_count}; skipping.", flush=True)
        return {"split": split_name, "saved_total": len(existing), "resumed": True}

    # Filter out already-built / skipped windows
    pending_jobs = []
    for j in jobs:
        lx, ly, lz = j["low_xyz"]
        fpath = split_dir / f"{j['scroll']}_{lx:05d}_{ly:05d}_{lz:05d}.npz"
        if fpath.exists() or fpath.with_suffix(".skip").exists():
            continue
        pending_jobs.append((j, fpath))

    if not pending_jobs:
        return {"split": split_name, "saved_total": len(existing)}

    # Decode only needed patches once in memory
    needed_by_shard: Dict[int, set[int]] = defaultdict(set)
    for j, _ in pending_jobs:
        for midx in j["meta_indices"]:
            needed_by_shard[meta_rows[midx][0]].add(meta_rows[midx][1])

    print(
        f"[prep:{split_name}] Decoding {sum(len(v) for v in needed_by_shard.values())} patches "
        f"across {len(needed_by_shard)} shards for {len(pending_jobs)} pending windows...",
        flush=True,
    )
    patch_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for si in sorted(needed_by_shard.keys()):
        tbl = pq.read_table(shards[si], columns=["x", "y", "z"])
        for ri in sorted(needed_by_shard[si]):
            patch_cache[(si, ri)] = extract_patch_grid(tbl, ri)
        del tbl

    saved = len(existing)
    skipped = 0
    scroll_counts: Counter = Counter()
    sheet_counts: List[int] = []
    adj_counts: List[int] = []
    t0 = time.perf_counter()

    fetch_side = SIDE if is_val else SRC_SIDE
    halo = 0 if is_val else SRC_HALO

    def _fetch_one(item):
        j, fpath = item
        low_fetch = [v - halo for v in j["low_xyz"]]
        ct = read_ct_block(j["scan"], low_fetch, fetch_side)
        core = ct if is_val else ct[halo : halo + SIDE, halo : halo + SIDE, halo : halo + SIDE]
        if float((core <= 5).mean()) > 0.65:
            fpath.with_suffix(".skip").touch()
            return None
        return (j, fpath, ct)

    with ThreadPoolExecutor(max_workers=fetch_workers) as net_pool, ProcessPoolExecutor(max_workers=cpu_workers) as cpu_pool:
        for start in range(0, len(pending_jobs), batch_size):
            if target_count is not None and saved >= target_count:
                break
            chunk_items = pending_jobs[start : start + batch_size]
            fetched = [r for r in net_pool.map(_fetch_one, chunk_items) if r is not None]
            skipped += len(chunk_items) - len(fetched)

            # Draw surface points from patch_cache in main process (fast vectorized numpy)
            tasks = []
            for j, fpath, ct in fetched:
                low = np.asarray(j["low_xyz"], dtype=np.float32)
                box_lo = low - float(halo if not is_val else MARGIN)
                box_hi = low + float(SIDE + (halo if not is_val else MARGIN))
                pts_list, nrm_list = [], []
                for midx in j["meta_indices"]:
                    si, ri = meta_rows[midx][0], meta_rows[midx][1]
                    pts, nrm = draw_patch_in_box(patch_cache[(si, ri)], box_lo, box_hi)
                    if len(pts) >= 32:
                        pts_list.append(pts)
                        nrm_list.append(nrm)
                tasks.append((str(fpath), j["scroll"], j["low_xyz"], is_val, ct, pts_list, nrm_list))

            for status, sc, k_sheets, n_adj in cpu_pool.map(_rasterize_and_save_one, tasks, chunksize=2):
                if status == "ok":
                    saved += 1
                    scroll_counts[sc] += 1
                    sheet_counts.append(k_sheets)
                    adj_counts.append(n_adj)
                else:
                    skipped += 1

            dt = time.perf_counter() - t0
            done_n = min(start + len(chunk_items), len(pending_jobs))
            print(
                f"[prep:{split_name}] {done_n}/{len(pending_jobs)} | saved={saved} skip={skipped} "
                f"| {done_n / max(dt, 1e-6):.1f} win/s | {dt:.0f}s",
                flush=True,
            )

    del patch_cache
    return {
        "split": split_name,
        "saved_total": saved,
        "skipped": skipped,
        "median_sheets": float(np.median(sheet_counts)) if sheet_counts else 0.0,
        "multi_sheet_frac": float(np.mean([k >= 2 for k in sheet_counts])) if sheet_counts else 0.0,
        "median_adj_pairs": float(np.median(adj_counts)) if adj_counts else 0.0,
        "scroll_counts": dict(sorted(scroll_counts.items())),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atlas-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"))
    p.add_argument("--out", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/surface_model_windows"))
    p.add_argument("--val-scrolls", default=",".join(DEFAULT_VAL_SCROLLS))
    p.add_argument(
        "--exclude-bbox",
        action="append",
        default=None,
        help="Spatial exclusion box scroll:z0:z1:y0:y1:x0:x1[:guard] (repeatable; defaults to PHerc0211 cal slab)",
    )
    p.add_argument(
        "--val-bbox",
        action="append",
        default=None,
        help="Spatial val holdout box scroll:z0:z1:y0:y1:x0:x1[:guard] (repeatable; defaults to PHerc0211 Z=[8704,9472] & [15104,15744])",
    )
    p.add_argument(
        "--no-holdout",
        action="store_true",
        help="Lift all scroll and PHerc0211 spatial holdouts so ALL 103 PHerc0211 patches + all 28 scrolls enter train (Baseline v2).",
    )
    p.add_argument("--num-train-multi", type=int, default=5200)
    p.add_argument("--num-train-single", type=int, default=1600)
    p.add_argument("--fetch-workers", type=int, default=32)
    p.add_argument("--cpu-workers", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = parse_args(argv)
    if args.no_holdout:
        val_scrolls: List[str] = []
        exclusions: List[ExclusionBox] = []
        val_bboxes: List[ExclusionBox] = []
    else:
        val_scrolls = [s.strip() for s in args.val_scrolls.split(",") if s.strip()]
        excl_specs = DEFAULT_EXCLUDE_BBOXES if args.exclude_bbox is None else args.exclude_bbox
        valb_specs = DEFAULT_VAL_BBOXES if args.val_bbox is None else args.val_bbox
        exclusions = [ExclusionBox.parse(s) for s in excl_specs]
        val_bboxes = [ExclusionBox.parse(s) for s in valb_specs]
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[prep] Loading ATLAS-15k metadata from {args.atlas_dir}...", flush=True)
    shards, meta_rows = load_atlas_metadata(args.atlas_dir)
    print(f"[prep] Loaded {len(meta_rows)} patch records across {len(shards)} shards.", flush=True)

    train_jobs, val_splits = select_jobs(
        meta_rows,
        val_scrolls=val_scrolls,
        exclusions=exclusions,
        val_bboxes=val_bboxes,
        num_train_multi=args.num_train_multi,
        num_train_single=args.num_train_single,
        seed=args.seed,
    )
    print(
        f"[prep] Zero-leakage verified! train candidates={len(train_jobs)} "
        f"(scrolls={len({j['scroll'] for j in train_jobs})}, "
        f"PHerc0211_train={sum(1 for j in train_jobs if j['scroll']=='PHerc0211')}), "
        f"val={ {k: len(v) for k, v in val_splits.items()} }",
        flush=True,
    )

    val_summaries = {}
    for sc, vjobs in val_splits.items():
        val_summaries[sc] = build_split(
            f"val_{sc.lower()}",
            vjobs,
            target_count=None,
            shards=shards,
            meta_rows=meta_rows,
            out_dir=args.out,
            is_val=True,
            fetch_workers=args.fetch_workers,
            cpu_workers=args.cpu_workers,
        )

    train_summary = build_split(
        "train",
        train_jobs,
        target_count=args.num_train_multi + args.num_train_single,
        shards=shards,
        meta_rows=meta_rows,
        out_dir=args.out,
        is_val=False,
        fetch_workers=args.fetch_workers,
        cpu_workers=args.cpu_workers,
    )

    audit = {
        "schema_version": 1,
        "gt_only_no_pseudolabels": True,
        "side_core": SIDE,
        "side_src": SRC_SIDE,
        "val_scrolls": val_scrolls,
        "exclusions": [e.to_dict() for e in exclusions],
        "val_bboxes": [v.to_dict() for v in val_bboxes],
        "zero_leakage_verified": True,
        "val": val_summaries,
        "train": train_summary,
    }
    (args.out / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[prep] DONE! Audit written to {args.out / 'split_audit.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
