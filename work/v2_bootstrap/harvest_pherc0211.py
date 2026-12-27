#!/usr/bin/env python3
"""Qual-Style Multi-Signal Filtered PHerc0211 Surface Harvester for SurfaceModel-v2.

Harvests ultra-clean, multi-wrap 224^3 (128^3 core) training windows from
`runs/pherc0211_full/{export/,stage1.zarr}` using Qual's multi-criterion filter:
  1. Feuille-level geometry: verify_tifxyz PASS, zero OOB, mesh/frag purity in [0.94, 1.05],
     quad_fold_frac < 0.002.
  2. Local quad geometry & smoothness: edge length in [2, 22] vx, zero local quad fold/twist
     (tri_dot >= 0.85), smooth 4-neighbor normal coherence (mean >= 0.85, min >= 0.70),
     zero intra-sheet self-folding, and bicubic Catmull-Rom sub-voxel sampling (~0.67 vx).
  3. Stage 1 ridge & normal coherence: strong Stage 1 band ridge support & normal agreement
     (|n_mesh . n_stage1| med >= 0.90).
  4. Zero inter-wrap collision: hard reject any window with distinct-sheet proximity < 1.5 L0 vx
     or 2-vx cell collision > 0.5%.
  5. Qual's H/V fiber-presence & CT coherence:
     - Uses precomputed Qual `afv_fiber_9um_v2` tiles (`night21/fibre/tiles/20250821151803/`)
       where available (`P_sheet`, `P_V + P_H`, fiber-direction orthogonality `|e_fiber . n|`).
     - Preserves clean low-contrast faint-signal papyrus (`strict_faint`) per Qual's note while
       rejecting dead-air / exterior artifacts.
  6. Exact `ignore_mask` & `ignore_mask_src`: masks every background papyrus voxel where
     `stage1 band > 0.25` is NOT covered by a kept filtered sheet (dilated by 2 vx outside
     kept ridge cores) so SurfaceModel-v2 NEVER receives false-negative gradients on missed wraps.

Produces canonical `@surface-trainer` #89 `.npz` windows directly consumable by
`work/surface_model/train.py --source-dir`. Pure CPU/IO only (ZERO GPU usage).
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

# Enforce single-threaded BLAS/OpenMP inside workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SIDE: int = 128
HALF_SIDE: int = 64
SRC_SIDE: int = 224
SRC_HALO: int = (SRC_SIDE - SIDE) // 2  # 48
MARGIN: int = 8
IGNORE_INST_ID: int = 255
MIN_SHEET_VOXELS_2VX: int = 24
ADJ_DIST_2VX: float = 4.0

# PHerc0211 volume geometry & URLs
PHERC0211_SHAPE_ZYX: Tuple[int, int, int] = (19416, 7948, 7948)
PHERC0211_CENTER_XY: Tuple[float, float] = (3974.0, 3974.0)
PHERC0211_CT_URL: str = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
)
DEFAULT_L0_CACHE_DIRS: Tuple[str, ...] = (
    "/home/ubuntu/fiber-coherence-20261119/night21/multistep/l0cache/20250821151803",
    "/home/ubuntu/fiber-coherence-20261119/night21/l0cache/20250821151803",
    "/home/ubuntu/fiber-coherence-20261119/work/l0cache/20250821151803",
)
DEFAULT_AFV_TILES_DIR: str = (
    "/home/ubuntu/fiber-coherence-20261119/night21/fibre/tiles/20250821151803"
)

# ------------------------------------------------------------------ Surface-Model targets import + compat


def _import_surface_targets():
    """Import `surface_model.targets` cleanly from either local `work/` or GH200 root."""
    here = Path(__file__).resolve()
    for cand in (here.parent.parent, here.parent.parent.parent):
        if (cand / "surface_model" / "targets.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    from surface_model import targets as at_targets
    return at_targets


def rasterize_targets_with_ignore(
    ct_128: np.ndarray,
    pts_core_zyx: np.ndarray,
    normals_xyz: np.ndarray,
    sheet_ids: np.ndarray,
    *,
    ignore_mask: Optional[np.ndarray] = None,
    inside_mask: Optional[np.ndarray] = None,
    side: int = SIDE,
    margin: int = MARGIN,
) -> Dict[str, np.ndarray]:
    """Exact `surface_model.targets.rasterize_all_targets` with bit-for-bit `ignore_mask` compat.

    If the installed `surface_model.targets.rasterize_all_targets` already accepts `ignore_mask`,
    delegates directly to it. Otherwise applies the exact identical `ignore_mask` masking rules
    to `code`, `normal`, `curv`, `inst_id`, and `adj_pairs` (verified bit-for-bit in unit tests).
    """
    at_targets = _import_surface_targets()
    sig = inspect.signature(at_targets.rasterize_all_targets)
    if "ignore_mask" in sig.parameters:
        return at_targets.rasterize_all_targets(
            ct_128,
            pts_core_zyx,
            normals_xyz,
            sheet_ids,
            inside_mask=inside_mask,
            ignore_mask=ignore_mask,
            side=side,
            margin=margin,
        )

    # Compatibility path when GH200 still has Round-1 `surface_model/targets.py` during live run
    targs = at_targets.rasterize_all_targets(
        ct_128,
        pts_core_zyx,
        normals_xyz,
        sheet_ids,
        inside_mask=inside_mask,
        side=side,
        margin=margin,
    )
    if ignore_mask is None:
        return targs

    ign_bool = np.asarray(ignore_mask) > 0
    if not ign_bool.any():
        return targs

    half_side = side // 2
    code = targs["code"].copy()
    code[ign_bool] = 0

    normal = targs["normal"].copy()
    normal[:, ign_bool] = 0
    normal_f32 = normal.astype(np.float32) / 127.0
    normal_valid = (normal_f32 ** 2).sum(axis=0) > 0.25
    curv = at_targets.compute_curvature_map(normal_f32, normal_valid)

    # Exact 2-vx ignore masking + compaction matching work/surface_model/targets.py lines 235-295
    ign_2vx = ign_bool.reshape(half_side, 2, half_side, 2, half_side, 2).any(axis=(1, 3, 5))
    inst_id = targs["inst_id"].copy()
    inst_id[ign_2vx] = np.where(inst_id[ign_2vx] > 0, np.uint8(IGNORE_INST_ID), np.uint8(0))

    max_k = int(inst_id[inst_id < IGNORE_INST_ID].max(initial=0))
    surviving_vox: List[np.ndarray] = []
    clean_inst = np.zeros_like(inst_id)
    clean_inst[inst_id == IGNORE_INST_ID] = np.uint8(IGNORE_INST_ID)
    new_k = 0
    for k in range(1, max_k + 1):
        coords = np.argwhere(inst_id == k)
        if len(coords) >= MIN_SHEET_VOXELS_2VX:
            new_k += 1
            clean_inst[coords[:, 0], coords[:, 1], coords[:, 2]] = np.uint8(new_k)
            surviving_vox.append(coords.astype(np.float32))

    adj: List[Tuple[int, int]] = []
    if new_k >= 2:
        trees = [cKDTree(v) for v in surviving_vox]
        for i in range(new_k):
            for j in range(i + 1, new_k):
                small, big = (i, j) if len(surviving_vox[i]) <= len(surviving_vox[j]) else (j, i)
                d = trees[big].query(surviving_vox[small][::2], distance_upper_bound=ADJ_DIST_2VX)[0]
                if np.isfinite(d).any():
                    adj.append((i + 1, j + 1))

    targs["code"] = code
    targs["normal"] = normal
    targs["curv"] = curv
    targs["inst_id"] = clean_inst
    targs["adj_pairs"] = np.array(adj, dtype=np.uint8) if adj else np.empty((0, 2), dtype=np.uint8)
    return targs


# ------------------------------------------------------------------ AFV v2 Fiber Tile Reader


class AFVFiberReader:
    """Read-only LRU reader for precomputed Qual `afv_fiber_9um_v2` 128^3 tiles."""

    def __init__(self, tiles_dir: Optional[str], lru_size: int = 128) -> None:
        self.tiles_dir = Path(tiles_dir) if tiles_dir and os.path.isdir(tiles_dir) else None
        self.lru_size = int(lru_size)
        self._cache: OrderedDict[Tuple[int, int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = OrderedDict()
        self.available_keys: Set[Tuple[int, int, int]] = set()
        if self.tiles_dir is not None:
            for fn in os.listdir(self.tiles_dir):
                if fn.endswith(".afv"):
                    parts = fn[:-4].split("_")
                    if len(parts) == 3:
                        try:
                            self.available_keys.add((int(parts[0]), int(parts[1]), int(parts[2])))
                        except ValueError:
                            pass

    def get_tile(self, key: Tuple[int, int, int]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return `(P uint8 (3,128,128,128), D int8 (6,64,64,64))` or None if absent."""
        if self.tiles_dir is None or key not in self.available_keys:
            return None
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        p = self.tiles_dir / f"{key[0]}_{key[1]}_{key[2]}.afv"
        try:
            raw = p.read_bytes()
            n_hdr = int.from_bytes(raw[:4], "little")
            o = 4 + n_hdr
            m_body = int.from_bytes(raw[o : o + 8], "little")
            o += 8
            if m_body == 0:
                val = (
                    np.zeros((3, 128, 128, 128), dtype=np.uint8),
                    np.zeros((6, 64, 64, 64), dtype=np.int8),
                )
            else:
                P = np.frombuffer(zlib.decompress(raw[o : o + m_body]), dtype=np.uint8).reshape(3, 128, 128, 128)
                D = np.frombuffer(zlib.decompress(raw[o + m_body :]), dtype=np.int8).reshape(6, 64, 64, 64)
                val = (P, D)
        except Exception:
            val = None
        self._cache[key] = val
        while len(self._cache) > self.lru_size:
            self._cache.popitem(last=False)
        return val

    def sample_points_with_normal_ridge(
        self,
        pts_xyz: np.ndarray,
        nrm_xyz: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate Qual AFV v2 H/V fiber support & fiber-tangent orthogonality on sheet points.

        Because individual H/V papyrus fibers sit as sparse 1-2 vx strands offset +/-1..3 vx
        inside the papyrus relative to the recto face, takes max P_sheet / P_V+H across offsets
        {-3..+3} vx along `nrm_xyz`, and evaluates principal fiber axis orthogonality
        `|e_fiber . n_sheet|` strictly on actual fiber voxels (`P_sheet >= 0.30`).
        """
        nan = float("nan")
        if self.tiles_dir is None or len(pts_xyz) == 0:
            return {"afv_cov": 0.0, "afv_sheet_frac": nan, "afv_hv_pres": nan, "afv_ortho_med": nan}

        step = max(1, len(pts_xyz) // 2500)
        p0 = pts_xyz[::step].astype(np.float32, copy=False)
        n0 = nrm_xyz[::step].astype(np.float32, copy=False)
        n_pts = len(p0)

        best_sheet = np.full(n_pts, -1.0, dtype=np.float32)
        best_hv = np.full(n_pts, -1.0, dtype=np.float32)
        best_dt = np.full((n_pts, 6), np.nan, dtype=np.float32)
        hit_any = np.zeros(n_pts, dtype=bool)

        for off in (0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0):
            q = p0 + off * n0
            iz = np.floor(q[:, 2] + 0.5).astype(np.int64)
            iy = np.floor(q[:, 1] + 0.5).astype(np.int64)
            ix = np.floor(q[:, 0] + 0.5).astype(np.int64)
            cz, cy, cx = iz // 128, iy // 128, ix // 128
            keys = np.stack([cz, cy, cx], axis=1)
            uniq_keys = np.unique(keys, axis=0)
            for k_arr in uniq_keys:
                key = (int(k_arr[0]), int(k_arr[1]), int(k_arr[2]))
                tile = self.get_tile(key)
                if tile is None:
                    continue
                P, D = tile
                m = (cz == key[0]) & (cy == key[1]) & (cx == key[2])
                idx_m = np.flatnonzero(m)
                lz = iz[idx_m] - key[0] * 128
                ly = iy[idx_m] - key[1] * 128
                lx = ix[idx_m] - key[2] * 128
                pv = P[0, lz, ly, lx].astype(np.float32) / 255.0
                ph = P[1, lz, ly, lx].astype(np.float32) / 255.0
                ps = P[2, lz, ly, lx].astype(np.float32) / 255.0
                improved = ps > best_sheet[idx_m]
                if improved.any():
                    imp_i = idx_m[improved]
                    best_sheet[imp_i] = ps[improved]
                    best_dt[imp_i] = D[:, lz[improved] // 2, ly[improved] // 2, lx[improved] // 2].T.astype(np.float32) / 127.0
                best_hv[idx_m] = np.maximum(best_hv[idx_m], pv + ph)
                hit_any[idx_m] = True

        cov = float(hit_any.mean())
        if cov < 0.05:
            return {"afv_cov": cov, "afv_sheet_frac": nan, "afv_hv_pres": nan, "afv_ortho_med": nan}

        sheet_frac = float((best_sheet[hit_any] >= 0.25).mean())
        hv_pres = float((best_hv[hit_any] >= 0.25).mean())

        # Evaluate fiber direction orthogonality STRICTLY on actual fiber voxels (best_sheet >= 0.30)!
        fiber_vox = hit_any & (best_sheet >= 0.30) & np.isfinite(best_dt).all(axis=1)
        ortho_med = nan
        if fiber_vox.sum() >= 16:
            d = best_dt[fiber_vox].astype(np.float64)
            M = np.empty((len(d), 3, 3), dtype=np.float64)
            M[:, 0, 0] = d[:, 0]
            M[:, 0, 1] = M[:, 1, 0] = d[:, 1]
            M[:, 0, 2] = M[:, 2, 0] = d[:, 2]
            M[:, 1, 1] = d[:, 3]
            M[:, 1, 2] = M[:, 2, 1] = d[:, 4]
            M[:, 2, 2] = d[:, 5]
            w, v = np.linalg.eigh(M)
            coh = w[:, 2] >= 0.35
            if coh.sum() >= 12:
                e_fib = v[coh, :, 2]  # XYZ principal fiber axis
                n_sub = n0[fiber_vox][coh]
                dots = np.abs((e_fib * n_sub).sum(axis=1))
                ortho_med = float(np.median(dots))

        return {
            "afv_cov": cov,
            "afv_sheet_frac": sheet_frac,
            "afv_hv_pres": hv_pres,
            "afv_ortho_med": ortho_med,
        }


# ------------------------------------------------------------------ CT L0 Chunk Reader (Local Cache + S3)


class CTChunkReader:
    """Fast thread-safe PHerc0211 L0 CT reader using local SSD l0cache + S3 Zarr fallback."""

    def __init__(
        self,
        scan_url: str = PHERC0211_CT_URL,
        local_cache_dirs: Sequence[str] = DEFAULT_L0_CACHE_DIRS,
        lru_chunks: int = 512,
    ) -> None:
        self.scan_url = scan_url.rstrip("/")
        self.local_dirs = [Path(d) for d in local_cache_dirs if d and os.path.isdir(d)]
        self.lru_chunks = int(lru_chunks)
        self._lock = threading.Lock()
        self._cache: OrderedDict[Tuple[int, int, int], Optional[np.ndarray]] = OrderedDict()
        self._zarray_spec = None
        self._http_pool = None
        self.hits_local = 0
        self.hits_mem = 0
        self.hits_s3 = 0

    def _get_pool(self):
        if self._http_pool is None:
            try:
                import urllib3
                self._http_pool = urllib3.PoolManager(
                    num_pools=16,
                    maxsize=32,
                    headers={"User-Agent": "qual-reverse-eng-v2-bootstrap/1.0"},
                )
            except ImportError:
                self._http_pool = False
        return self._http_pool

    def _fetch_bytes(self, url: str, retries: int = 6, timeout: float = 60.0) -> Optional[bytes]:
        pool = self._get_pool()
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
                time.sleep(min(6.0, 0.4 * (attempt + 1)))
            raise RuntimeError(f"HTTP fetch failed after {retries} retries: {url}")
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except OSError:
                pass
            time.sleep(min(6.0, 0.4 * (attempt + 1)))
        raise RuntimeError(f"HTTP fetch failed after {retries} retries: {url}")

    def _ensure_zarray(self):
        if self._zarray_spec is not None:
            return self._zarray_spec
        raw = self._fetch_bytes(f"{self.scan_url}/.zarray")
        if raw is None:
            raise RuntimeError(f"Missing .zarray at {self.scan_url}")
        spec = json.loads(raw.decode("utf-8"))
        codec = None
        if spec.get("compressor"):
            from numcodecs import get_codec
            codec = get_codec(spec["compressor"])
        self._zarray_spec = (
            tuple(int(v) for v in spec["chunks"]),
            spec.get("dimension_separator", "/"),
            codec,
            tuple(int(v) for v in spec["shape"]),
        )
        return self._zarray_spec

    def get_chunk(self, key: Tuple[int, int, int]) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits_mem += 1
                return self._cache[key]

        cz, cy, cx = key
        arr: Optional[np.ndarray] = None
        if cz < 0 or cy < 0 or cx < 0:
            return None

        # 1) Try fast local SSD raw cache (e.g. night21/multistep/l0cache)
        fname = f"{cz}.{cy}.{cx}"
        found_local = False
        for d in self.local_dirs:
            fp = d / fname
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            if sz == 128 * 128 * 128:
                arr = np.fromfile(fp, dtype=np.uint8).reshape(128, 128, 128)
                found_local = True
                self.hits_local += 1
                break
            elif sz == 0:
                found_local = True
                self.hits_local += 1
                arr = None
                break

        # 2) S3 Zarr fallback
        if not found_local:
            chunks, sep, codec, shape = self._ensure_zarray()
            if cz * chunks[0] < shape[0] and cy * chunks[1] < shape[1] and cx * chunks[2] < shape[2]:
                body = self._fetch_bytes(f"{self.scan_url}/{sep.join(map(str, key))}")
                self.hits_s3 += 1
                if body is not None:
                    buf = codec.decode(body) if codec is not None else body
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape(chunks)

        with self._lock:
            self._cache[key] = arr
            while len(self._cache) > self.lru_chunks:
                self._cache.popitem(last=False)
        return arr

    def read_block(self, low_xyz: Sequence[int], side: int = SRC_SIDE) -> np.ndarray:
        """Read uint8 `(side, side, side)` CT volume in `(Z, Y, X)` order at global L0 `low_xyz`."""
        low_zyx = np.array([int(low_xyz[2]), int(low_xyz[1]), int(low_xyz[0])], dtype=np.int64)
        out = np.zeros((side, side, side), dtype=np.uint8)
        c = 128
        ranges = []
        for a in low_zyx:
            k0 = max(0, int(a // c))
            k1 = int((a + side - 1) // c)
            if k1 < 0:
                return out
            ranges.append(range(k0, k1 + 1))

        for key in product(*ranges):
            blk = self.get_chunk(key)
            if blk is None:
                continue
            start = np.array(key, dtype=np.int64) * c
            lo = np.maximum(start, low_zyx)
            hi = np.minimum(start + c, low_zyx + side)
            if (lo >= hi).any():
                continue
            out[
                lo[0] - low_zyx[0] : hi[0] - low_zyx[0],
                lo[1] - low_zyx[1] : hi[1] - low_zyx[1],
                lo[2] - low_zyx[2] : hi[2] - low_zyx[2],
            ] = blk[
                lo[0] - start[0] : hi[0] - start[0],
                lo[1] - start[1] : hi[1] - start[1],
                lo[2] - start[2] : hi[2] - start[2],
            ]
        return out


# ------------------------------------------------------------------ Local Quad Filtering & Catmull-Rom Sampling


def _catmull_rom_weights_and_deriv(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic Catmull-Rom basis weights W(t) and derivatives dW/dt(t) for shape (S, 4)."""
    t2 = t * t
    t3 = t2 * t
    w0 = 0.5 * (-t + 2.0 * t2 - t3)
    w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w2 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w3 = 0.5 * (-t2 + t3)
    dw0 = 0.5 * (-1.0 + 4.0 * t - 3.0 * t2)
    dw1 = 0.5 * (-10.0 * t + 9.0 * t2)
    dw2 = 0.5 * (1.0 + 8.0 * t - 9.0 * t2)
    dw3 = 0.5 * (-2.0 * t + 3.0 * t2)
    return np.stack([w0, w1, w2, w3], axis=-1).astype(np.float32), np.stack([dw0, dw1, dw2, dw3], axis=-1).astype(np.float32)


def sample_tifxyz_grid_in_box(
    grid_xyz: np.ndarray,
    valid_mask: np.ndarray,
    lower_xyz: np.ndarray,
    upper_xyz: np.ndarray,
    *,
    vol_shape_zyx: Tuple[int, int, int] = PHERC0211_SHAPE_ZYX,
    sub: int = 15,
    min_edge: float = 2.0,
    max_edge: float = 22.0,
    min_tri_dot: float = 0.85,
    min_quad_area: float = 10.0,
    min_nb_normal_mean: float = 0.85,
    min_nb_normal_min: float = 0.70,
    check_self_fold: bool = True,
    self_fold_dist: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Locally filter a `.tifxyz` surface grid inside `[lower_xyz, upper_xyz)` and densely sample it.

    Uses bicubic Catmull-Rom interpolation (with analytical tangent cross-product normals) where
    the 4x4 grid stencil is valid & smooth, falling back cleanly to bilinear on boundary quads.
    Eliminates chord sag on tight bends while rejecting folded, stretched, or kinking quads.
    """
    H, W = valid_mask.shape
    stats = {
        "n_quads_raw": 0,
        "n_quads_kept": 0,
        "n_quads_bicubic": 0,
        "self_fold_detected": 0.0,
        "nb_dot_med": float("nan"),
    }
    if H < 2 or W < 2:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    # Coarse spatial crop of grid indices intersecting [lower_xyz - 32, upper_xyz + 32)
    pad = 32.0
    in_roi = (
        valid_mask
        & np.isfinite(grid_xyz).all(axis=-1)
        & (grid_xyz[..., 0] >= lower_xyz[0] - pad)
        & (grid_xyz[..., 0] < upper_xyz[0] + pad)
        & (grid_xyz[..., 1] >= lower_xyz[1] - pad)
        & (grid_xyz[..., 1] < upper_xyz[1] + pad)
        & (grid_xyz[..., 2] >= lower_xyz[2] - pad)
        & (grid_xyz[..., 2] < upper_xyz[2] + pad)
    )
    if not in_roi.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    rs, cs = np.nonzero(in_roi)
    r0 = max(0, int(rs.min()) - 2)
    r1 = min(H, int(rs.max()) + 3)
    c0 = max(0, int(cs.min()) - 2)
    c1 = min(W, int(cs.max()) + 3)

    g = grid_xyz[r0:r1, c0:c1].astype(np.float32, copy=False)
    m = valid_mask[r0:r1, c0:c1].copy()
    # Enforce zero OOB against volume dimensions (X, Y, Z)
    vol_xyz = np.array([vol_shape_zyx[2], vol_shape_zyx[1], vol_shape_zyx[0]], dtype=np.float32)
    m &= np.isfinite(g).all(axis=-1) & (g >= 0.0).all(axis=-1) & (g < vol_xyz[None, None, :]).all(axis=-1)
    gh, gw = m.shape
    if gh < 2 or gw < 2:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    # Intra-sheet self-folding check on local valid grid vertices
    if check_self_fold:
        vr, vc = np.nonzero(m)
        if len(vr) >= 10:
            vpts = g[vr, vc]
            tree = cKDTree(vpts)
            pairs = tree.query_pairs(r=self_fold_dist, output_type="ndarray")
            if len(pairs) > 0:
                grid_l1 = np.abs(vr[pairs[:, 0]] - vr[pairs[:, 1]]) + np.abs(vc[pairs[:, 0]] - vc[pairs[:, 1]])
                if (grid_l1 > 3).any():
                    stats["self_fold_detected"] = 1.0
                    return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    a = g[:-1, :-1]
    b = g[1:, :-1]
    c = g[:-1, 1:]
    d = g[1:, 1:]
    q_valid = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    if not q_valid.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    # Edge length guards (all 4 edges must be well-behaved, no crack jumps)
    for p, q in ((a, b), (b, d), (d, c), (c, a)):
        el = np.linalg.norm(p - q, axis=-1)
        q_valid &= (el >= min_edge) & (el <= max_edge)

    stats["n_quads_raw"] = int(q_valid.sum())
    if stats["n_quads_raw"] == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats

    # Local quad fold / twist check via two consistently oriented triangles: (a,b,c) & (d,c,b)
    t1 = np.cross(b - a, c - a)
    t2 = np.cross(c - d, b - d)
    a1 = np.linalg.norm(t1, axis=-1)
    a2 = np.linalg.norm(t2, axis=-1)
    area = 0.5 * (a1 + a2)
    n1 = t1 / np.maximum(a1[..., None], 1e-6)
    n2 = t2 / np.maximum(a2[..., None], 1e-6)
    tri_dot = (n1 * n2).sum(axis=-1)
    q_valid &= (area >= min_quad_area) & (tri_dot >= min_tri_dot)

    q_nrm = np.cross(b - a + d - c, c - a + d - b)
    q_nrm /= np.maximum(np.linalg.norm(q_nrm, axis=-1, keepdims=True), 1e-6)

    # Smooth 4-neighbor normal coherence (catches sharp kinks / sheet jumps!)
    qh, qw = q_valid.shape
    nb_sum = np.zeros((qh, qw), dtype=np.float32)
    nb_cnt = np.zeros((qh, qw), dtype=np.int32)
    nb_min = np.ones((qh, qw), dtype=np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r_src = slice(max(0, -dr), qh - max(0, dr))
        c_src = slice(max(0, -dc), qw - max(0, dc))
        r_dst = slice(max(0, dr), qh - max(0, -dr))
        c_dst = slice(max(0, dc), qw - max(0, -dc))
        both = q_valid[r_dst, c_dst] & q_valid[r_src, c_src]
        dot = np.abs((q_nrm[r_dst, c_dst] * q_nrm[r_src, c_src]).sum(axis=-1))
        nb_sum[r_dst, c_dst] += np.where(both, dot, 0.0)
        nb_cnt[r_dst, c_dst] += both.astype(np.int32)
        nb_min[r_dst, c_dst] = np.where(both, np.minimum(nb_min[r_dst, c_dst], dot), nb_min[r_dst, c_dst])

    nb_mean = np.where(nb_cnt > 0, nb_sum / np.maximum(nb_cnt, 1), 1.0)
    # Require >= 1 valid neighbor and smooth normal transition
    q_smooth = q_valid & (nb_cnt >= 1) & (nb_mean >= min_nb_normal_mean) & (nb_min >= min_nb_normal_min)

    # Spatial filter to quads near `[lower_xyz, upper_xyz)`
    q_mid = 0.25 * (a + b + c + d)
    q_keep = (
        q_smooth
        & (q_mid[..., 0] >= lower_xyz[0] - 12.0)
        & (q_mid[..., 0] < upper_xyz[0] + 12.0)
        & (q_mid[..., 1] >= lower_xyz[1] - 12.0)
        & (q_mid[..., 1] < upper_xyz[1] + 12.0)
        & (q_mid[..., 2] >= lower_xyz[2] - 12.0)
        & (q_mid[..., 2] < upper_xyz[2] + 12.0)
    )
    stats["n_quads_kept"] = int(q_keep.sum())
    if stats["n_quads_kept"] == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), stats
    stats["nb_dot_med"] = float(np.median(nb_mean[q_keep]))

    # Determine which kept quads have a complete smooth 4x4 Catmull-Rom stencil
    # A quad at (r, c) needs vertices (r-1..r+2, c-1..c+2) all valid and no jump edges in the 3x3 quads around it
    can_bicubic = np.zeros_like(q_keep)
    if qh >= 3 and qw >= 3:
        # 3x3 neighborhood of q_valid (centered at r,c) guarantees all 16 stencil vertices + smooth edges
        q_ok_3x3 = (
            q_valid[:-2, :-2] & q_valid[:-2, 1:-1] & q_valid[:-2, 2:]
            & q_valid[1:-1, :-2] & q_valid[1:-1, 1:-1] & q_valid[1:-1, 2:]
            & q_valid[2:, :-2] & q_valid[2:, 1:-1] & q_valid[2:, 2:]
        )
        can_bicubic[1:-1, 1:-1] = q_keep[1:-1, 1:-1] & q_ok_3x3

    use_bilinear = q_keep & (~can_bicubic)
    stats["n_quads_bicubic"] = int(can_bicubic.sum())

    t = (np.arange(sub, dtype=np.float32) + 0.5) / float(sub)
    pts_parts: List[np.ndarray] = []
    nrm_parts: List[np.ndarray] = []

    # 1) Bicubic Catmull-Rom evaluation (zero chord sag on curved wraps!)
    br, bc = np.nonzero(can_bicubic)
    if len(br) > 0:
        W_u, dW_u = _catmull_rom_weights_and_deriv(t)  # (S, 4)
        W_v, dW_v = W_u, dW_u
        # Gather 4x4 control grid: shape (Q, 4, 4, 3)
        dr_off = np.array([-1, 0, 1, 2], dtype=np.int32)
        dc_off = np.array([-1, 0, 1, 2], dtype=np.int32)
        P = g[br[:, None, None] + dr_off[None, :, None], bc[:, None, None] + dc_off[None, None, :]]  # (Q, 4, 4, 3)
        # Separable tensor contraction:
        # A[q, u, j, d] = sum_i W_u[u, i] * P[q, i, j, d]
        # pts[q, u, v, d] = sum_j W_v[v, j] * A[q, u, j, d]
        A = np.einsum("ui,qijd->qujd", W_u, P, optimize=True)
        dA_du = np.einsum("ui,qijd->qujd", dW_u, P, optimize=True)
        pts_bc = np.einsum("vj,qujd->quvd", W_v, A, optimize=True).reshape(-1, 3)
        dP_du = np.einsum("vj,qujd->quvd", W_v, dA_du, optimize=True).reshape(-1, 3)
        dP_dv = np.einsum("vj,qujd->quvd", dW_v, A, optimize=True).reshape(-1, 3)
        nrm_bc = np.cross(dP_du, dP_dv)
        nrm_bc /= np.maximum(np.linalg.norm(nrm_bc, axis=-1, keepdims=True), 1e-6)
        pts_parts.append(pts_bc.astype(np.float32, copy=False))
        nrm_parts.append(nrm_bc.astype(np.float32, copy=False))

    # 2) Bilinear fallback on boundary quads
    lr, lc = np.nonzero(use_bilinear)
    if len(lr) > 0:
        aa, bb, cc, dd = a[lr, lc], b[lr, lc], c[lr, lc], d[lr, lc]
        uu, vv = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
        pts_bl = (
            aa[:, None] * (1.0 - uu) * (1.0 - vv)
            + bb[:, None] * uu * (1.0 - vv)
            + cc[:, None] * (1.0 - uu) * vv
            + dd[:, None] * uu * vv
        ).reshape(-1, 3)
        nrm_bl = np.repeat(q_nrm[lr, lc], sub * sub, axis=0)
        pts_parts.append(pts_bl.astype(np.float32, copy=False))
        nrm_parts.append(nrm_bl.astype(np.float32, copy=False))

    pts_all = np.concatenate(pts_parts, axis=0)
    nrm_all = np.concatenate(nrm_parts, axis=0)
    inside = ((pts_all >= lower_xyz[None, :]) & (pts_all < upper_xyz[None, :])).all(axis=1)
    return pts_all[inside], nrm_all[inside], stats


# ------------------------------------------------------------------ Core Window Quality Gate & Ignore Mask


def build_ignore_mask_src(
    band_src_u8: np.ndarray,
    kept_pts_src_zyx: np.ndarray,
    *,
    src_side: int = SRC_SIDE,
    band_thr_u8: int = 64,       # stage1 band > 0.25
    keep_cover_r: float = 3.0,   # voxels within 3.0 vx of kept sheets are considered covered
    keep_core_protect_r: float = 2.0,  # never erode kept sheet's own 2-vx ridge core
    dilate_iters: int = 2,       # expand uncovered papyrus band by 2 vx to cover its SHELL
    oob_mask_src: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float]:
    """Compute `ignore_mask_src (224,224,224) u8` protecting uncovered Stage 1 papyrus wraps.

    Returns:
        ignore_mask_src: uint8 (224,224,224) (1=ignore, 0=supervised)
        covered_band_frac: fraction of core `band > 0.25` voxels covered by kept filtered sheets
        ignore_core_frac: fraction of core 128^3 voxels marked ignored
    """
    pts_mask = np.zeros((src_side, src_side, src_side), dtype=bool)
    if len(kept_pts_src_zyx) > 0:
        vi = np.rint(kept_pts_src_zyx).astype(np.int32)
        ok = ((vi >= 0) & (vi < src_side)).all(axis=1)
        vi = vi[ok]
        pts_mask[vi[:, 0], vi[:, 1], vi[:, 2]] = True

    edt = nd.distance_transform_edt(~pts_mask).astype(np.float32) if pts_mask.any() else np.full((src_side,) * 3, 999.0, np.float32)
    papyrus = band_src_u8 > band_thr_u8
    uncovered = papyrus & (edt > keep_cover_r)

    if uncovered.any():
        struct = nd.generate_binary_structure(3, 1)  # 6-connected ball
        dilated = nd.binary_dilation(uncovered, structure=struct, iterations=dilate_iters)
        ign = dilated & (edt > keep_core_protect_r)
    else:
        ign = np.zeros((src_side,) * 3, dtype=bool)

    if oob_mask_src is not None:
        ign |= oob_mask_src

    sl = slice(SRC_HALO, SRC_HALO + SIDE)
    pap_core = papyrus[sl, sl, sl]
    n_pap = int(pap_core.sum())
    if n_pap > 0:
        cov_core = (edt[sl, sl, sl] <= keep_cover_r) & pap_core
        covered_band_frac = float(cov_core.sum() / n_pap)
    else:
        covered_band_frac = 0.0
    ignore_core_frac = float(ign[sl, sl, sl].mean())
    return ign.astype(np.uint8), covered_band_frac, ignore_core_frac


def find_colliding_sheet_indices(
    sheet_pts_core_zyx: Sequence[np.ndarray],
    *,
    min_dist_1vx: float = 1.5,
    side: int = SIDE,
) -> Set[int]:
    """Identify indices of ANY sheets involved in an inter-sheet collision (< `min_dist_1vx` L0 vx).

    Dropping BOTH sheets of any colliding pair (and masking their Stage 1 band voxels via
    `ignore_mask = 1`) guarantees ZERO wrap-merges while rescuing dense 8-12 sheet windows
    where only one pair touched!
    """
    n_sheets = len(sheet_pts_core_zyx)
    if n_sheets < 2:
        return set()
    subs: List[Optional[np.ndarray]] = []
    trees: List[Optional[cKDTree]] = []
    for pts in sheet_pts_core_zyx:
        in_c = ((pts >= 0.0) & (pts < float(side))).all(axis=1)
        pc = pts[in_c]
        if len(pc) == 0:
            subs.append(None)
            trees.append(None)
        else:
            step = max(1, len(pc) // 2500)
            sub = pc[::step].astype(np.float32, copy=False)
            subs.append(sub)
            trees.append(cKDTree(sub))

    bad: Set[int] = set()
    for i in range(n_sheets):
        if subs[i] is None:
            continue
        for j in range(i + 1, n_sheets):
            if subs[j] is None:
                continue
            small, big = (i, j) if len(subs[i]) <= len(subs[j]) else (j, i)
            d = trees[big].query(subs[small], distance_upper_bound=min_dist_1vx)[0]
            if np.isfinite(d).any():
                bad.add(i)
                bad.add(j)
    return bad


def check_inter_sheet_collisions(
    sheet_pts_core_zyx: Sequence[np.ndarray],
    *,
    min_dist_1vx: float = 1.5,
    max_coll_2vx_frac: float = 0.005,
    side: int = SIDE,
) -> Tuple[bool, float, int]:
    """Verify ZERO inter-wrap collision / crossing between distinct filtered sheets in 128^3 core.

    Returns `(ok, collision_2vx_frac, n_close_1vx)`.
    """
    n_sheets = len(sheet_pts_core_zyx)
    if n_sheets < 2:
        return True, 0.0, 0

    half = side // 2
    grid_2vx = np.zeros((half, half, half), dtype=np.uint16)
    coll_2vx = 0
    total_2vx = 0
    core_sub_list: List[np.ndarray] = []

    for sid_idx, pts in enumerate(sheet_pts_core_zyx, start=1):
        in_c = ((pts >= 0.0) & (pts < float(side))).all(axis=1)
        pc = pts[in_c]
        if len(pc) == 0:
            continue
        p2 = np.floor(pc * 0.5).astype(np.int32)
        p2 = np.clip(p2, 0, half - 1)
        lin2 = p2[:, 0] * (half * half) + p2[:, 1] * half + p2[:, 2]
        u2 = np.unique(lin2)
        z2 = u2 // (half * half)
        rem = u2 % (half * half)
        y2 = rem // half
        x2 = rem % half
        cur = grid_2vx[z2, y2, x2]
        hit = (cur != 0) & (cur != sid_idx)
        coll_2vx += int(hit.sum())
        total_2vx += len(u2)
        grid_2vx[z2[~hit], y2[~hit], x2[~hit]] = sid_idx

        # Subsample points for fast exact 1-vx KD-tree crossing check
        step = max(1, len(pc) // 2500)
        core_sub_list.append(pc[::step].astype(np.float32, copy=False))

    coll_frac = float(coll_2vx / max(total_2vx, 1))
    if coll_frac > max_coll_2vx_frac:
        return False, coll_frac, -1

    # Exact 1-vx proximity check: reject any pair of sheets approaching < 1.5 L0 vx
    n_close_1vx = 0
    if len(core_sub_list) >= 2:
        trees = [cKDTree(p) for p in core_sub_list]
        for i in range(len(core_sub_list)):
            for j in range(i + 1, len(core_sub_list)):
                small, big = (i, j) if len(core_sub_list[i]) <= len(core_sub_list[j]) else (j, i)
                d = trees[big].query(core_sub_list[small], distance_upper_bound=min_dist_1vx)[0]
                n_close_1vx += int(np.isfinite(d).sum())
                if n_close_1vx > 0:
                    return False, coll_frac, n_close_1vx

    return True, coll_frac, n_close_1vx


def evaluate_sheet_against_stage1(
    pts_src_zyx: np.ndarray,
    nrm_xyz: np.ndarray,
    band_src_u8: np.ndarray,
    norm_src_i8: np.ndarray,
    *,
    src_side: int = SRC_SIDE,
) -> Dict[str, float]:
    """Check one sheet's core points against Stage 1 `band` ridge (within +/-1 vx) & `normal`."""
    in_c = (
        (pts_src_zyx[:, 0] >= SRC_HALO) & (pts_src_zyx[:, 0] < SRC_HALO + SIDE)
        & (pts_src_zyx[:, 1] >= SRC_HALO) & (pts_src_zyx[:, 1] < SRC_HALO + SIDE)
        & (pts_src_zyx[:, 2] >= SRC_HALO) & (pts_src_zyx[:, 2] < SRC_HALO + SIDE)
    )
    pc = pts_src_zyx[in_c]
    nc = nrm_xyz[in_c]
    n_core = len(pc)
    if n_core < 50:
        return {"n_core": n_core, "band_med": 0.0, "band_frac035": 0.0, "norm_dot_med": 0.0, "norm_dot_p10": 0.0}

    step = max(1, n_core // 2000)
    p = pc[::step]
    n = nc[::step]  # XYZ
    n_zyx = n[:, ::-1]

    # Max Stage 1 band across {-1, 0, +1} vx along surface normal
    best_b = np.zeros(len(p), dtype=np.float32)
    for off in (0.0, -1.0, 1.0):
        q = np.clip(np.rint(p + off * n_zyx).astype(np.int32), 0, src_side - 1)
        bv = band_src_u8[q[:, 0], q[:, 1], q[:, 2]].astype(np.float32) / 255.0
        best_b = np.maximum(best_b, bv)

    # Normal agreement at nearest ridge voxel (check offset 0, else +/-1 where band is max)
    q0 = np.clip(np.rint(p).astype(np.int32), 0, src_side - 1)
    sn = norm_src_i8[:, q0[:, 0], q0[:, 1], q0[:, 2]].T.astype(np.float32) / 127.0  # (M, 3) XYZ
    sn_len = np.linalg.norm(sn, axis=1)
    valid_sn = sn_len > 0.35
    if valid_sn.sum() >= 16:
        dots = np.abs((n[valid_sn] * (sn[valid_sn] / sn_len[valid_sn, None])).sum(axis=1))
        norm_dot_med = float(np.median(dots))
        norm_dot_p10 = float(np.quantile(dots, 0.10))
    else:
        norm_dot_med = 0.0
        norm_dot_p10 = 0.0

    return {
        "n_core": n_core,
        "band_med": float(np.median(best_b)),
        "band_frac035": float((best_b >= 0.35).mean()),
        "norm_dot_med": norm_dot_med,
        "norm_dot_p10": norm_dot_p10,
    }


def classify_window_tier(metrics: Dict[str, float]) -> Tuple[Optional[str], float, str]:
    """Qual-style multi-criterion window acceptance & tiering (strict_afv / strict_clean / strict_faint / medium).

    Returns `(tier_or_None, sample_weight, reject_reason)`.
    Explicitly preserves clean low-contrast faint-signal papyrus (`strict_faint`) per Qual's note!
    """
    if metrics["n_kept_sheets"] < 1:
        return None, 0.0, "no_kept_sheets"
    if not metrics["collision_ok"]:
        return None, 0.0, "inter_wrap_collision"
    if metrics["covered_band_frac"] < 0.32:
        return None, 0.0, "low_band_coverage"
    if metrics["band_med"] < 0.50 or metrics["band_frac035"] < 0.72:
        return None, 0.0, "weak_stage1_band"
    if metrics["norm_dot_med"] < 0.90 or metrics["norm_dot_p10"] < 0.72:
        return None, 0.0, "poor_normal_coherence"
    if metrics["ct_on_p50"] < 25.0 or metrics["ct_on_std"] < 6.0 or metrics["ct_nonzero_frac"] < 0.35:
        return None, 0.0, "empty_or_dead_ct"

    # Qual AFV H/V fiber gate (when AFV tiles cover >= 40% of core sheet points)
    afv_cov = metrics.get("afv_cov", 0.0)
    afv_sheet_frac = metrics.get("afv_sheet_frac", float("nan"))
    afv_hv = metrics.get("afv_hv_pres", float("nan"))
    afv_ortho = metrics.get("afv_ortho_med", float("nan"))
    afv_verified = False
    if afv_cov >= 0.40 and math.isfinite(afv_sheet_frac):
        # Reject sheet-jumps whose normal tilts toward fiber axis! (Real PHerc0211 sheets ~ 0.13)
        if math.isfinite(afv_ortho) and afv_ortho > 0.35:
            return None, 0.0, "afv_fiber_ortho_fail"
        # Reject bright non-fiber artifacts (allow faint papyrus with lower AFV presence)
        if afv_sheet_frac < 0.08 and metrics["ct_on_p50"] >= 65.0:
            return None, 0.0, "afv_no_fiber_on_bright_ct"
        if afv_sheet_frac >= 0.20 and afv_hv >= 0.20 and (not math.isfinite(afv_ortho) or afv_ortho <= 0.25):
            afv_verified = True

    strict_geom = (
        0.96 <= metrics["purity_min"]
        and metrics["purity_max"] <= 1.04
        and metrics["fold_max"] < 0.001
    )

    # Tier 1: Strict + Qual AFV H/V fiber verified
    if (
        afv_verified
        and strict_geom
        and metrics["band_med"] >= 0.62
        and metrics["norm_dot_med"] >= 0.94
        and metrics["covered_band_frac"] >= 0.45
    ):
        return "strict_afv", 1.0, "ok"

    # Tier 2: Strict clean FAINT-SIGNAL / low-contrast papyrus (Qual #1575968690: keep faint signal in mix!)
    if (
        strict_geom
        and metrics["band_med"] >= 0.60
        and metrics["norm_dot_med"] >= 0.94
        and metrics["covered_band_frac"] >= 0.42
        and (metrics["ct_on_p50"] < 108.0 or metrics["ct_contrast"] < 24.0)
    ):
        return "strict_faint", 0.95, "ok"

    # Tier 3: Strict clean high-SNR papyrus
    if (
        strict_geom
        and metrics["band_med"] >= 0.68
        and metrics["norm_dot_med"] >= 0.95
        and metrics["covered_band_frac"] >= 0.50
        and metrics["ct_on_p50"] >= 108.0
        and metrics["ct_contrast"] >= 24.0
    ):
        return "strict_clean", 1.0, "ok"

    # Tier 4: Medium clean tier (still zero-collision, purity [0.94,1.05], fold < 0.002)
    return "medium", 0.65, "ok"


# ------------------------------------------------------------------ Feuille Indexing & Candidate Selection


@dataclass
class FeuilleMeta:
    idx: int
    name: str
    tifxyz_dir: str
    purity: float
    fold: float
    area_mm2: float
    bbox_min_xyz: Tuple[float, float, float]
    bbox_max_xyz: Tuple[float, float, float]


def index_filtered_feuilles(
    export_dir: Path,
    *,
    purity_lo: float = 0.94,
    purity_hi: float = 1.05,
    max_fold: float = 0.002,
    min_valid_verts: int = 100,
    z_min: int = 1280,
    z_max: int = 19416,
) -> Tuple[List[FeuilleMeta], Dict[Tuple[int, int, int], List[int]], Dict[str, int]]:
    """Filter verified feuilles and build exact 128^3 tile -> feuille spatial index."""
    import tifffile

    em = json.loads((export_dir / "export_manifest.json").read_text())
    vt = json.loads((export_dir / "verify_tifxyz.json").read_text())
    vt_map = {
        Path(r["stats"]["dir"]).name.replace(".tifxyz", ""): r
        for r in vt["results"]
    }

    kept: List[FeuilleMeta] = []
    reject_counts: Counter = Counter()
    for f in em["feuilles"]:
        nm = f["name"]
        vr = vt_map.get(nm)
        if vr is None or not vr.get("ok", False):
            reject_counts["verify_fail"] += 1
            continue
        st = vr["stats"]
        pur = float(f["mesh_area_mm2"]) / max(float(f["area_mm2"]), 1e-6)
        fold = float(st["quad_fold_frac"])
        if not (purity_lo <= pur <= purity_hi):
            reject_counts["purity_oob"] += 1
            continue
        if fold >= max_fold:
            reject_counts["fold_high"] += 1
            continue
        if int(st["n_valid"]) < min_valid_verts:
            reject_counts["too_small"] += 1
            continue
        bmin, bmax = st["bbox_actual"]
        kept.append(
            FeuilleMeta(
                idx=len(kept),
                name=nm,
                tifxyz_dir=str(f["tifxyz_dir"]),
                purity=pur,
                fold=fold,
                area_mm2=float(f["mesh_area_mm2"]),
                bbox_min_xyz=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                bbox_max_xyz=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            )
        )

    tile_to_sheets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    cz_min = max(0, z_min // SIDE)
    cz_max = (z_max - 1) // SIDE

    for fm in kept:
        tdir = Path(fm.tifxyz_dir)
        m = tifffile.imread(tdir / "mask.tif") > 0
        if not m.any():
            continue
        x = tifffile.imread(tdir / "x.tif")[m]
        y = tifffile.imread(tdir / "y.tif")[m]
        z = tifffile.imread(tdir / "z.tif")[m]
        cz = (z // SIDE).astype(np.int32)
        cy = (y // SIDE).astype(np.int32)
        cx = (x // SIDE).astype(np.int32)
        ok = (cz >= cz_min) & (cz <= cz_max) & (cy >= 0) & (cx >= 0)
        if not ok.any():
            continue
        keys = np.unique(np.stack([cz[ok], cy[ok], cx[ok]], axis=1), axis=0)
        for k in keys:
            tile_to_sheets[(int(k[0]), int(k[1]), int(k[2]))].append(fm.idx)

    summary = {
        "n_total_feuilles": len(em["feuilles"]),
        "n_kept_feuilles": len(kept),
        "n_tiles_touched": len(tile_to_sheets),
        **{f"reject_{k}": int(v) for k, v in reject_counts.items()},
    }
    return kept, dict(tile_to_sheets), summary


def select_stratified_candidates(
    tile_to_sheets: Dict[Tuple[int, int, int], List[int]],
    afv_keys: Set[Tuple[int, int, int]],
    *,
    target_windows: int = 3200,
    oversample: float = 1.65,
    min_sheets_per_tile: int = 2,
    seed: int = 42,
) -> List[dict]:
    """Select spatially diverse candidate 128^3 windows stratified by AFV overlap, Z-slab, and radial depth.

    Avoids adjacent overlapping cores where possible (checkerboard / >=2-tile spacing preference)
    while prioritizing multi-wrap (>=3 sheets) and AFV-fiber-covered regions.
    """
    rng = random.Random(seed)
    n_cand = int(math.ceil(target_windows * oversample))

    # Build source-box sheet union for every candidate tile: all sheets touching its 3x3x3 neighbor tiles
    def _src_sheets(cz: int, cy: int, cx: int) -> List[int]:
        s: Set[int] = set()
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    lst = tile_to_sheets.get((cz + dz, cy + dy, cx + dx))
                    if lst:
                        s.update(lst)
        return sorted(s)

    # Stratify into (z_slab, radial_bin, has_afv) buckets
    # radial_bin: 0 = inner (<1400 vx, tight bends), 1 = mid (1400..2300), 2 = outer (>=2300)
    afv_buckets: Dict[Tuple[int, int], List[Tuple[int, Tuple[int, int, int]]]] = defaultdict(list)
    non_afv_buckets: Dict[Tuple[int, int], List[Tuple[int, Tuple[int, int, int]]]] = defaultdict(list)

    for key, sids in tile_to_sheets.items():
        n_s = len(sids)
        if n_s < min_sheets_per_tile:
            continue
        cz, cy, cx = key
        # Ensure core is well inside volume (keep full 128^3 core inside PHerc0211)
        lz, ly, lx = cz * SIDE, cy * SIDE, cx * SIDE
        if lz + SIDE > PHERC0211_SHAPE_ZYX[0] or ly + SIDE > PHERC0211_SHAPE_ZYX[1] or lx + SIDE > PHERC0211_SHAPE_ZYX[2]:
            continue
        z_slab = lz // 1280
        rx = (lx + 64.0) - PHERC0211_CENTER_XY[0]
        ry = (ly + 64.0) - PHERC0211_CENTER_XY[1]
        r = math.hypot(rx, ry)
        r_bin = 0 if r < 1400.0 else (1 if r < 2300.0 else 2)
        if key in afv_keys:
            afv_buckets[(z_slab, r_bin)].append((n_s, key))
        else:
            non_afv_buckets[(z_slab, r_bin)].append((n_s, key))

    def _order_bucket(items: List[Tuple[int, Tuple[int, int, int]]]) -> List[Tuple[int, int, int]]:
        # Prefer >=3 sheets, then 2 sheets; within each, shuffle with parity preference (reduces overlap)
        dense = [k for n, k in items if n >= 3]
        pair = [k for n, k in items if n == 2]
        rng.shuffle(dense)
        rng.shuffle(pair)
        # Put even-parity tiles first to reduce adjacent 224^3 halo overlap
        dense.sort(key=lambda k: (k[0] + k[1] + k[2]) & 1)
        pair.sort(key=lambda k: (k[0] + k[1] + k[2]) & 1)
        out = []
        di = pi = 0
        while di < len(dense) or pi < len(pair):
            for _ in range(4):
                if di < len(dense):
                    out.append(dense[di])
                    di += 1
            if pi < len(pair):
                out.append(pair[pi])
                pi += 1
        return out

    def _round_robin_pick(
        buckets: Dict[Tuple[int, int], List[Tuple[int, Tuple[int, int, int]]]],
        quota: int,
        chosen_set: Set[Tuple[int, int, int]],
    ) -> List[Tuple[int, int, int]]:
        bkeys = sorted(buckets.keys())
        queues = {bk: _order_bucket(buckets[bk]) for bk in bkeys}
        cursors = {bk: 0 for bk in bkeys}
        picked: List[Tuple[int, int, int]] = []
        while len(picked) < quota:
            progressed = False
            for bk in bkeys:
                if len(picked) >= quota:
                    break
                # 2x weight for upper-scroll tight-wrap slabs (Z >= 10240, z_slab >= 8) where ATLAS-15k has 0 patches!
                reps = 2 if bk[0] >= 8 else 1
                q = queues[bk]
                c = cursors[bk]
                for _ in range(reps):
                    if len(picked) >= quota:
                        break
                    while c < len(q) and q[c] in chosen_set:
                        c += 1
                    if c < len(q):
                        k = q[c]
                        c += 1
                        chosen_set.add(k)
                        picked.append(k)
                        progressed = True
                cursors[bk] = c
            if not progressed:
                break
        return picked

    chosen_set: Set[Tuple[int, int, int]] = set()
    # Reserve ~35% of candidate quota for AFV H/V fiber-verified tiles, ~65% across ALL 14 Z-slabs & radii!
    afv_quota = min(int(n_cand * 0.35), sum(len(v) for v in afv_buckets.values()))
    picked_afv = _round_robin_pick(afv_buckets, afv_quota, chosen_set)
    picked_rest = _round_robin_pick(non_afv_buckets, n_cand - len(picked_afv), chosen_set)
    raw_keys = picked_afv + picked_rest

    # Group by Z-slab, sort spatially inside each slab, and round-robin interleave 16-tile
    # micro-clusters across ALL Z-slabs so early stopping preserves uniform Z coverage AND hot chunk locality!
    slab_groups: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for k in raw_keys:
        slab_groups[(k[0] * SIDE) // 1280].append(k)
    for zb in slab_groups:
        slab_groups[zb].sort()

    cluster_sz = 16
    all_keys: List[Tuple[int, int, int]] = []
    slab_ids = sorted(slab_groups.keys())
    slab_cursors = {zb: 0 for zb in slab_ids}
    while len(all_keys) < len(raw_keys):
        progressed = False
        for zb in slab_ids:
            c = slab_cursors[zb]
            g = slab_groups[zb]
            if c < len(g):
                all_keys.extend(g[c : c + cluster_sz])
                slab_cursors[zb] = c + cluster_sz
                progressed = True
        if not progressed:
            break

    jobs = []
    for cz, cy, cx in all_keys:
        lz, ly, lx = cz * SIDE, cy * SIDE, cx * SIDE
        rx = (lx + 64.0) - PHERC0211_CENTER_XY[0]
        ry = (ly + 64.0) - PHERC0211_CENTER_XY[1]
        jobs.append({
            "key_zyx": [cz, cy, cx],
            "low_xyz": [lx, ly, lz],
            "z_slab": lz // 1280,
            "radial_r_vx": round(math.hypot(rx, ry), 1),
            "has_afv_tile": (cz, cy, cx) in afv_keys,
            "core_sheet_ids": list(tile_to_sheets[(cz, cy, cx)]),
            "src_sheet_ids": _src_sheets(cz, cy, cx),
        })
    return jobs


# ------------------------------------------------------------------ Worker Process State & Window Builder

_W_STATE: dict = {}


def _worker_init(
    feuilles_dicts: List[dict],
    stage1_zarr_path: str,
    afv_tiles_dir: Optional[str],
    scan_url: str,
    local_cache_dirs: Sequence[str],
    out_dir_str: str,
    sub_quad: int,
) -> None:
    import zarr

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    s1 = zarr.open(stage1_zarr_path, mode="r")
    _W_STATE["feuilles"] = feuilles_dicts
    _W_STATE["band"] = s1["band"]
    _W_STATE["normal"] = s1["normal"]
    _W_STATE["afv"] = AFVFiberReader(afv_tiles_dir, lru_size=64)
    _W_STATE["ct"] = CTChunkReader(scan_url=scan_url, local_cache_dirs=local_cache_dirs, lru_chunks=256)
    _W_STATE["tif_cache"] = OrderedDict()
    _W_STATE["tif_lru"] = 48
    _W_STATE["out_dir"] = Path(out_dir_str)
    _W_STATE["sub_quad"] = int(sub_quad)


def _load_tifxyz_cached(f_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    import tifffile

    cache: OrderedDict = _W_STATE["tif_cache"]
    if f_idx in cache:
        cache.move_to_end(f_idx)
        return cache[f_idx]
    fm = _W_STATE["feuilles"][f_idx]
    tdir = Path(fm["tifxyz_dir"])
    x = tifffile.imread(tdir / "x.tif")
    y = tifffile.imread(tdir / "y.tif")
    z = tifffile.imread(tdir / "z.tif")
    m = tifffile.imread(tdir / "mask.tif") > 0
    grid = np.stack([x, y, z], axis=-1).astype(np.float32, copy=False)
    val = (grid, m)
    cache[f_idx] = val
    while len(cache) > _W_STATE["tif_lru"]:
        cache.popitem(last=False)
    return val


def _read_stage1_box(low_xyz: Sequence[int], side: int = SRC_SIDE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read `(band_u8 (side^3), norm_i8 (3,side^3), oob_mask (side^3))` from local stage1.zarr."""
    band_z = _W_STATE["band"]
    norm_z = _W_STATE["normal"]
    Z, Y, X = band_z.shape
    lz0, ly0, lx0 = int(low_xyz[2]), int(low_xyz[1]), int(low_xyz[0])
    band_out = np.zeros((side, side, side), dtype=np.uint8)
    norm_out = np.zeros((3, side, side, side), dtype=np.int8)
    oob = np.ones((side, side, side), dtype=bool)

    sz0, sz1 = max(0, lz0), min(Z, lz0 + side)
    sy0, sy1 = max(0, ly0), min(Y, ly0 + side)
    sx0, sx1 = max(0, lx0), min(X, lx0 + side)
    if sz0 < sz1 and sy0 < sy1 and sx0 < sx1:
        dz = slice(sz0 - lz0, sz1 - lz0)
        dy = slice(sy0 - ly0, sy1 - ly0)
        dx = slice(sx0 - lx0, sx1 - lx0)
        band_out[dz, dy, dx] = band_z[sz0:sz1, sy0:sy1, sx0:sx1]
        norm_out[:, dz, dy, dx] = norm_z[:, sz0:sz1, sy0:sy1, sx0:sx1]
        oob[dz, dy, dx] = False
    return band_out, norm_out, oob


def _process_one_window(job: dict) -> dict:
    """Process one candidate 224^3 (128^3 core) PHerc0211 window on CPU."""
    lx, ly, lz = job["low_xyz"]
    src_low_xyz = np.array([lx - SRC_HALO, ly - SRC_HALO, lz - SRC_HALO], dtype=np.float32)
    src_hi_xyz = src_low_xyz + float(SRC_SIDE)
    core_low_xyz = np.array([lx, ly, lz], dtype=np.float32)

    out_dir: Path = _W_STATE["out_dir"]
    fname = f"PHerc0211_{lx:05d}_{ly:05d}_{lz:05d}.npz"
    # Resume check
    for sub_t in ("strict", "medium"):
        existing = out_dir / sub_t / fname
        if existing.exists():
            return {"status": "exists", "low_xyz": [lx, ly, lz], "tier_dir": sub_t, "path": str(existing)}

    # 1) Read local Stage 1 band + normal (fast local SSD zarr, ZERO S3!)
    band_src, norm_src, oob_src = _read_stage1_box((lx - SRC_HALO, ly - SRC_HALO, lz - SRC_HALO), side=SRC_SIDE)
    band_core = band_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    if int((band_core > 64).sum()) < 512:
        return {"status": "reject", "reason": "empty_stage1_band", "low_xyz": [lx, ly, lz]}

    # 2) Sample & locally filter every candidate feuille in the 224^3 source box
    feuilles = _W_STATE["feuilles"]
    sub_quad = _W_STATE["sub_quad"]
    core_sheets_src_zyx: List[np.ndarray] = []
    core_sheets_core_zyx: List[np.ndarray] = []
    core_sheets_nrm_xyz: List[np.ndarray] = []
    core_sheets_xyz: List[np.ndarray] = []
    kept_sheet_stats: List[dict] = []
    kept_fmeta: List[dict] = []

    halo_sheets_src_zyx: List[np.ndarray] = []
    halo_sheets_nrm_xyz: List[np.ndarray] = []

    for f_idx in job["src_sheet_ids"]:
        grid, mask = _load_tifxyz_cached(f_idx)
        pts_xyz, nrm_xyz, qst = sample_tifxyz_grid_in_box(
            grid,
            mask,
            src_low_xyz - float(MARGIN),
            src_hi_xyz + float(MARGIN),
            sub=sub_quad,
        )
        if qst["self_fold_detected"] > 0.0 or len(pts_xyz) < 64:
            continue

        pts_src_zyx = (pts_xyz - src_low_xyz[None, :])[:, ::-1]
        in_src = ((pts_src_zyx >= 0.0) & (pts_src_zyx < float(SRC_SIDE))).all(axis=1)
        pts_src_zyx = pts_src_zyx[in_src]
        nrm_xyz = nrm_xyz[in_src]
        pts_xyz = pts_xyz[in_src]
        if len(pts_src_zyx) < 64:
            continue

        # Check if this sheet has points in the 128^3 core
        s1_st = evaluate_sheet_against_stage1(pts_src_zyx, nrm_xyz, band_src, norm_src)
        if s1_st["n_core"] >= 100:
            # Core sheet: enforce Stage 1 ridge & normal coherence!
            if s1_st["band_med"] < 0.48 or s1_st["band_frac035"] < 0.70 or s1_st["norm_dot_med"] < 0.88:
                continue
            core_sheets_src_zyx.append(pts_src_zyx)
            core_sheets_core_zyx.append(pts_src_zyx - float(SRC_HALO))
            core_sheets_nrm_xyz.append(nrm_xyz)
            core_sheets_xyz.append(pts_xyz)
            kept_sheet_stats.append(s1_st)
            kept_fmeta.append(feuilles[f_idx])
        elif len(pts_src_zyx) >= 150:
            # Halo-only sheet: keep for accurate d2 & 224^3 warp context if well-supported
            q0 = np.clip(np.rint(pts_src_zyx[::max(1, len(pts_src_zyx)//400)]).astype(np.int32), 0, SRC_SIDE - 1)
            if float(np.median(band_src[q0[:, 0], q0[:, 1], q0[:, 2]])) / 255.0 >= 0.45:
                halo_sheets_src_zyx.append(pts_src_zyx)
                halo_sheets_nrm_xyz.append(nrm_xyz)

    n_core_sheets = len(kept_sheet_stats)
    if n_core_sheets < 2:
        return {"status": "reject", "reason": "lt2_clean_core_sheets", "low_xyz": [lx, ly, lz]}

    # 3) Hard ZERO inter-wrap collision resolution: drop BOTH sheets of any colliding pair (<1.5 L0 vx)
    #    so their Stage 1 band voxels are safely masked via `ignore_mask=1`, then verify zero remaining collisions!
    bad_coll = find_colliding_sheet_indices(core_sheets_core_zyx, min_dist_1vx=1.5)
    if bad_coll:
        keep_idx = [i for i in range(len(core_sheets_core_zyx)) if i not in bad_coll]
        core_sheets_src_zyx = [core_sheets_src_zyx[i] for i in keep_idx]
        core_sheets_core_zyx = [core_sheets_core_zyx[i] for i in keep_idx]
        core_sheets_nrm_xyz = [core_sheets_nrm_xyz[i] for i in keep_idx]
        core_sheets_xyz = [core_sheets_xyz[i] for i in keep_idx]
        kept_sheet_stats = [kept_sheet_stats[i] for i in keep_idx]
        kept_fmeta = [kept_fmeta[i] for i in keep_idx]

    n_core_sheets = len(kept_sheet_stats)
    if n_core_sheets < 2:
        return {"status": "reject", "reason": "inter_wrap_collision" if bad_coll else "lt2_clean_core_sheets", "low_xyz": [lx, ly, lz]}

    coll_ok, coll_2vx_frac, n_close_1vx = check_inter_sheet_collisions(core_sheets_core_zyx)
    if not coll_ok:
        return {
            "status": "reject",
            "reason": "inter_wrap_collision",
            "low_xyz": [lx, ly, lz],
            "coll_2vx_frac": coll_2vx_frac,
            "n_close_1vx": n_close_1vx,
        }

    # Combine core + halo sheets with core sheets guaranteed first (IDs 1..n_core_sheets)
    kept_sheets_src_zyx = core_sheets_src_zyx + halo_sheets_src_zyx
    kept_sheets_nrm_xyz = core_sheets_nrm_xyz + halo_sheets_nrm_xyz
    kept_sheets_xyz = core_sheets_xyz

    # 4) Build exact `ignore_mask_src (224^3)` protecting ALL uncovered Stage 1 papyrus wraps!
    all_pts_src_zyx = np.concatenate(kept_sheets_src_zyx, axis=0)
    all_nrm_xyz = np.concatenate(kept_sheets_nrm_xyz, axis=0)
    all_sid = np.concatenate(
        [np.full(len(p), sid, dtype=np.uint8) for sid, p in enumerate(kept_sheets_src_zyx, start=1)],
        axis=0,
    )
    ignore_mask_src, covered_band_frac, ignore_core_frac = build_ignore_mask_src(
        band_src, all_pts_src_zyx, oob_mask_src=oob_src
    )
    if covered_band_frac < 0.32:
        return {"status": "reject", "reason": "low_band_coverage", "low_xyz": [lx, ly, lz], "cov": covered_band_frac}

    # Aggregate Stage 1 metrics across core sheets (weighted by core point count)
    w_pts = np.array([s["n_core"] for s in kept_sheet_stats], dtype=np.float64)
    w_pts /= w_pts.sum()
    band_med = float(sum(w * s["band_med"] for w, s in zip(w_pts, kept_sheet_stats)))
    band_frac035 = float(sum(w * s["band_frac035"] for w, s in zip(w_pts, kept_sheet_stats)))
    norm_dot_med = float(sum(w * s["norm_dot_med"] for w, s in zip(w_pts, kept_sheet_stats)))
    norm_dot_p10 = float(min(s["norm_dot_p10"] for s in kept_sheet_stats))
    pur_min = float(min(fm["purity"] for fm in kept_fmeta))
    pur_max = float(max(fm["purity"] for fm in kept_fmeta))
    fold_max = float(max(fm["fold"] for fm in kept_fmeta))

    # 5) Evaluate Qual AFV v2 H/V fiber coherence BEFORE touching S3 CT (fast local .afv read!)
    afv_reader: AFVFiberReader = _W_STATE["afv"]
    core_pts_xyz = np.concatenate(kept_sheets_xyz[:n_core_sheets], axis=0)
    core_nrm_xyz = np.concatenate(kept_sheets_nrm_xyz[:n_core_sheets], axis=0)
    in_c_xyz = ((core_pts_xyz >= core_low_xyz[None, :]) & (core_pts_xyz < core_low_xyz[None, :] + float(SIDE))).all(axis=1)
    afv_st = afv_reader.sample_points_with_normal_ridge(core_pts_xyz[in_c_xyz], core_nrm_xyz[in_c_xyz])

    # Pre-check AFV ortho veto before spending S3 bandwidth
    if afv_st["afv_cov"] >= 0.40 and math.isfinite(afv_st["afv_ortho_med"]) and afv_st["afv_ortho_med"] > 0.35:
        return {"status": "reject", "reason": "afv_fiber_ortho_fail", "low_xyz": [lx, ly, lz]}

    # 6) Read 224^3 CT volume (local SSD l0cache + S3 fallback)
    ct_reader: CTChunkReader = _W_STATE["ct"]
    ct_src = ct_reader.read_block((lx - SRC_HALO, ly - SRC_HALO, lz - SRC_HALO), side=SRC_SIDE)
    ct_core = ct_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    ct_nonzero_frac = float((ct_core > 0).mean())
    if ct_nonzero_frac < 0.35:
        return {"status": "reject", "reason": "empty_or_dead_ct", "low_xyz": [lx, ly, lz]}

    # Measure CT papyrus intensity on kept sheets vs local inter-sheet gap / dark bg
    core_pts_zyx_only = (core_pts_xyz[in_c_xyz] - core_low_xyz[None, :])[:, ::-1]
    qi = np.clip(np.rint(core_pts_zyx_only).astype(np.int32), 0, SIDE - 1)
    ct_on = ct_core[qi[:, 0], qi[:, 1], qi[:, 2]].astype(np.float32)
    ct_on_p50 = float(np.median(ct_on)) if len(ct_on) else 0.0
    ct_on_std = float(np.std(ct_on)) if len(ct_on) else 0.0
    bg_mask = (band_core < 38) & (ct_core > 0)
    ct_off_p25 = float(np.quantile(ct_core[bg_mask], 0.25)) if bg_mask.sum() >= 64 else 0.0
    ct_contrast = ct_on_p50 - ct_off_p25

    metrics = {
        "n_kept_sheets": n_core_sheets,
        "collision_ok": True,
        "coll_2vx_frac": coll_2vx_frac,
        "covered_band_frac": covered_band_frac,
        "ignore_core_frac": ignore_core_frac,
        "band_med": band_med,
        "band_frac035": band_frac035,
        "norm_dot_med": norm_dot_med,
        "norm_dot_p10": norm_dot_p10,
        "purity_min": pur_min,
        "purity_max": pur_max,
        "fold_max": fold_max,
        "ct_on_p50": ct_on_p50,
        "ct_on_std": ct_on_std,
        "ct_contrast": ct_contrast,
        "ct_nonzero_frac": ct_nonzero_frac,
        **afv_st,
    }

    tier, sample_weight, reason = classify_window_tier(metrics)
    if tier is None:
        return {"status": "reject", "reason": reason, "low_xyz": [lx, ly, lz]}

    # 7) Rasterize native 128^3 targets with exact `ignore_mask`!
    ignore_mask_core = ignore_mask_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
    pts_core_zyx = all_pts_src_zyx - float(SRC_HALO)
    targs = rasterize_targets_with_ignore(
        ct_core,
        pts_core_zyx,
        all_nrm_xyz,
        all_sid,
        ignore_mask=ignore_mask_core,
    )
    if int((targs["code"] > 0).sum()) < 512:
        return {"status": "reject", "reason": "sparse_supervised_code", "low_xyz": [lx, ly, lz]}

    k_sheets = int(targs["inst_id"][(targs["inst_id"] > 0) & (targs["inst_id"] < IGNORE_INST_ID)].max(initial=0))
    if k_sheets < 2:
        return {"status": "reject", "reason": "lt2_surviving_2vx_sheets", "low_xyz": [lx, ly, lz]}

    curv_valid = targs["curv"][targs["code"] == 1]
    curv_p90 = float(np.quantile(curv_valid, 0.90) / 255.0) if len(curv_valid) else 0.0

    # 8) Cap 224^3 point cloud to <= 65k points (matching prepare_dataset.py) & atomic save!
    pts_save = all_pts_src_zyx
    nrm_save = all_nrm_xyz
    sid_save = all_sid
    if len(pts_save) > 65000:
        step = int(math.ceil(len(pts_save) / 65000.0))
        pts_save = pts_save[::step]
        nrm_save = nrm_save[::step]
        sid_save = sid_save[::step]

    tier_dir = "strict" if tier.startswith("strict") else "medium"
    source_tag = f"pherc0211_bootstrap_{tier}"
    fpath = out_dir / tier_dir / fname
    fpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = fpath.with_name(f".{fpath.stem}.{os.getpid()}.tmp.npz")

    np.savez_compressed(
        tmp,
        ct_src=ct_src,
        target=targs["target"],
        surface=targs["surface"],
        code=targs["code"],
        normal=targs["normal"],
        curv=targs["curv"],
        inst_id=targs["inst_id"],
        adj_pairs=targs["adj_pairs"],
        pts_zyx_f16=pts_save.astype(np.float16),
        pts_nrm_i8=np.rint(np.clip(nrm_save, -1.0, 1.0) * 127.0).astype(np.int8),
        pts_sid_u8=sid_save.astype(np.uint8),
        ignore_mask=ignore_mask_core.astype(np.uint8),
        ignore_mask_src=ignore_mask_src.astype(np.uint8),
        num_sheets=np.int32(k_sheets),
        low_xyz=np.asarray([lx, ly, lz], dtype=np.int32),
        scroll=np.array("PHerc0211"),
        sample_weight=np.float32(sample_weight),
        source_tag=np.array(source_tag),
    )
    os.replace(tmp, fpath)

    return {
        "status": "ok",
        "path": str(fpath),
        "filename": fname,
        "tier": tier,
        "tier_dir": tier_dir,
        "source_tag": source_tag,
        "sample_weight": float(sample_weight),
        "low_xyz": [lx, ly, lz],
        "z_slab": int(job["z_slab"]),
        "radial_r_vx": float(job["radial_r_vx"]),
        "num_sheets": int(k_sheets),
        "n_adj_pairs": int(len(targs["adj_pairs"])),
        "curv_p90": round(curv_p90, 4),
        "n_pts_saved": int(len(pts_save)),
        **{
            k: (round(float(v), 4) if isinstance(v, (float, np.floating)) and math.isfinite(float(v)) else v)
            for k, v in metrics.items()
            if k not in ("collision_ok",)
        },
    }


# ------------------------------------------------------------------ Visual 2D Slice QC PNG Generator


def render_qc_overlays(
    manifest_records: List[dict],
    stage1_zarr_path: Path,
    qc_dir: Path,
    *,
    max_per_tier: int = 3,
    seed: int = 123,
) -> List[str]:
    """Save 5-panel 2D mid-Z slice QC PNGs (CT | Multi-Sheet GT | Stage 1 Band | GT + ignore_mask | 2-vx inst_id).

    Designed for `@verifier` to visually confirm ZERO wrap-merges and ZERO false-negative papyrus erasures!
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import zarr

    qc_dir.mkdir(parents=True, exist_ok=True)
    s1 = zarr.open(str(stage1_zarr_path), mode="r")["band"]

    by_tier: Dict[str, List[dict]] = defaultdict(list)
    for rec in manifest_records:
        by_tier[rec["tier"]].append(rec)

    rng = random.Random(seed)
    selected: List[Tuple[str, dict]] = []
    for tier in ("strict_afv", "strict_clean", "strict_faint", "medium"):
        pool = list(by_tier.get(tier, []))
        if not pool:
            continue
        # Pick 1 high-curvature, 1 high-sheet-count, 1 random
        pool_curv = sorted(pool, key=lambda r: -r.get("curv_p90", 0.0))
        picks = [pool_curv[0]]
        pool_dense = [r for r in sorted(pool, key=lambda r: -r.get("num_sheets", 0)) if r["filename"] != picks[0]["filename"]]
        if pool_dense:
            picks.append(pool_dense[0])
        rem = [r for r in pool if r["filename"] not in {p["filename"] for p in picks}]
        if rem:
            rng.shuffle(rem)
            picks.extend(rem[: max(0, max_per_tier - len(picks))])
        for p in picks[:max_per_tier]:
            selected.append((tier, p))

    # Distinct vivid sheet palette
    rng_col = np.random.default_rng(7)
    palette = rng_col.uniform(0.25, 1.0, size=(256, 3)).astype(np.float32)
    palette[0] = 0.0
    palette[255] = np.array([1.0, 0.0, 1.0], dtype=np.float32)  # magenta for collision/ignore

    saved_paths: List[str] = []
    for idx, (tier, rec) in enumerate(selected):
        npz_path = Path(rec["path"])
        if not npz_path.exists():
            continue
        with np.load(npz_path, allow_pickle=False) as d:
            ct_core = d["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE]
            target = d["target"]
            surface = d["surface"]
            code = d["code"]
            inst_id = d["inst_id"]
            ign = d["ignore_mask"]
            lx, ly, lz = [int(v) for v in d["low_xyz"]]

        band_core = s1[lz : lz + SIDE, ly : ly + SIDE, lx : lx + SIDE]
        z_mid = SIDE // 2
        ct_sl = ct_core[z_mid].astype(np.float32) / 255.0
        rgb_base = np.stack([ct_sl, ct_sl, ct_sl], axis=-1)

        # Upsample 2-vx inst_id to 128x128 for crisp sheet color overlay
        inst_sl = np.repeat(np.repeat(inst_id[z_mid // 2], 2, axis=0), 2, axis=1)
        surf_m = surface[z_mid] > 90
        band_m = target[z_mid] > 100
        ign_sl = ign[z_mid] > 0

        # Panel 2: CT + multi-sheet colored GT
        gt_ov = rgb_base.copy()
        for sid in np.unique(inst_sl):
            if sid == 0 or sid == 255:
                continue
            m = (inst_sl == sid) & band_m
            gt_ov[m] = 0.35 * gt_ov[m] + 0.65 * palette[int(sid)]
        gt_ov[surf_m & (inst_sl == 0)] = np.array([0.0, 1.0, 1.0], dtype=np.float32)

        # Panel 4: CT + GT (green) + ignore_mask (red) + uncovered Stage 1 band check
        ign_ov = rgb_base.copy()
        ign_ov[band_m & (~ign_sl)] = 0.35 * ign_ov[band_m & (~ign_sl)] + 0.65 * np.array([0.1, 0.95, 0.25])
        ign_ov[ign_sl] = 0.45 * ign_ov[ign_sl] + 0.55 * np.array([1.0, 0.15, 0.15])

        # Panel 5: 2-vx inst_id direct render
        inst_rgb = palette[inst_id[z_mid // 2]]

        fig, axes = plt.subplots(1, 5, figsize=(21, 4.4), dpi=130)
        axes[0].imshow(ct_sl, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"CT z={lz+z_mid}\nmed={rec['ct_on_p50']:.0f} c={rec['ct_contrast']:.0f}")

        axes[1].imshow(np.clip(gt_ov, 0, 1))
        axes[1].set_title(f"Colored GT ({rec['num_sheets']} sheets)\nadj={rec['n_adj_pairs']} curv90={rec['curv_p90']:.2f}")

        axes[2].imshow(band_core[z_mid].astype(np.float32) / 255.0, cmap="magma", vmin=0, vmax=1)
        axes[2].set_title(f"Stage 1 Band\nmed={rec['band_med']:.2f} cov={rec['covered_band_frac']:.2f}")

        axes[3].imshow(np.clip(ign_ov, 0, 1))
        axes[3].set_title(f"Green=GT | Red=ignore_mask\nign={rec['ignore_core_frac']:.2f} ndot={rec['norm_dot_med']:.3f}")

        axes[4].imshow(np.clip(inst_rgb, 0, 1), interpolation="nearest")
        afv_f = rec.get("afv_sheet_frac", float("nan"))
        afv_o = rec.get("afv_ortho_med", float("nan"))
        afv_s = f"AFV={afv_f:.2f}/{afv_o:.2f}" if isinstance(afv_f, (int, float)) and math.isfinite(afv_f) else "AFV=n/a"
        axes[4].set_title(f"2-vx inst_id (64x64)\n{tier} (w={rec['sample_weight']}) {afv_s}")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"PHerc0211 Bootstrap v2 QC | {rec['filename']} | low_xyz={rec['low_xyz']} | r={rec['radial_r_vx']:.0f}vx | pur=[{rec['purity_min']:.3f},{rec['purity_max']:.3f}] fold<={rec['fold_max']:.5f}",
            fontsize=10,
            y=0.99,
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        out_png = qc_dir / f"qc_{idx:02d}_{tier}_{rec['filename'].replace('.npz', '.png')}"
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(out_png))

    return saved_paths


# ------------------------------------------------------------------ Main Orchestrator


def build_all_symlinks(out_dir: Path) -> int:
    """Create `out_dir/all/*.npz` relative symlinks pointing to `../strict/*.npz` & `../medium/*.npz`."""
    all_dir = out_dir / "all"
    all_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale symlinks first
    for old in all_dir.glob("*.npz"):
        if old.is_symlink():
            old.unlink()
    count = 0
    for tier_dir in ("strict", "medium"):
        tpath = out_dir / tier_dir
        if not tpath.is_dir():
            continue
        for f in sorted(tpath.glob("*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            dst = all_dir / f.name
            if not dst.exists():
                os.symlink(os.path.join("..", tier_dir, f.name), dst)
            count += 1
    return count


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs/pherc0211_full"))
    p.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/pherc0211_bootstrap_v2"))
    p.add_argument("--afv-tiles-dir", type=str, default=DEFAULT_AFV_TILES_DIR)
    p.add_argument("--scan-url", type=str, default=PHERC0211_CT_URL)
    p.add_argument("--target-windows", type=int, default=3200, help="Target clean multi-wrap windows (2000-4000)")
    p.add_argument("--oversample", type=float, default=2.0, help="Candidate oversampling multiplier for filter attrition")
    p.add_argument("--workers", type=int, default=16, help="Max CPU workers (<=16 per swarm discipline)")
    p.add_argument("--sub-quad", type=int, default=15, help="Sub-samples per 10-vx quad (15 -> ~0.67 vx spacing)")
    p.add_argument("--purity-lo", type=float, default=0.94)
    p.add_argument("--purity-hi", type=float, default=1.05)
    p.add_argument("--max-fold", type=float, default=0.002)
    p.add_argument("--z-min", type=int, default=1400)
    p.add_argument("--z-max", type=int, default=19400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qc-per-tier", type=int, default=3)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()
    workers = min(max(1, int(args.workers)), 16)

    export_dir = args.run_dir / "export"
    stage1_zarr = args.run_dir / "stage1.zarr"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "strict").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "medium").mkdir(parents=True, exist_ok=True)

    print(f"[harvest] Indexing filtered feuilles from {export_dir} ...", flush=True)
    feuilles, tile_to_sheets, idx_summary = index_filtered_feuilles(
        export_dir,
        purity_lo=args.purity_lo,
        purity_hi=args.purity_hi,
        max_fold=args.max_fold,
        z_min=args.z_min,
        z_max=args.z_max,
    )
    print(f"[harvest] Feuille index done in {time.monotonic()-t0:.1f}s: {idx_summary}", flush=True)

    afv_reader = AFVFiberReader(args.afv_tiles_dir, lru_size=1)
    print(f"[harvest] Precomputed AFV v2 H/V fiber tiles available: {len(afv_reader.available_keys)}", flush=True)

    candidates = select_stratified_candidates(
        tile_to_sheets,
        afv_reader.available_keys,
        target_windows=args.target_windows,
        oversample=args.oversample,
        min_sheets_per_tile=2,
        seed=args.seed,
    )
    print(
        f"[harvest] Selected {len(candidates)} stratified candidates "
        f"(AFV-overlapping={sum(1 for c in candidates if c['has_afv_tile'])}) for target={args.target_windows} windows",
        flush=True,
    )

    feuilles_dicts = [
        {
            "idx": f.idx,
            "name": f.name,
            "tifxyz_dir": f.tifxyz_dir,
            "purity": f.purity,
            "fold": f.fold,
            "area_mm2": f.area_mm2,
        }
        for f in feuilles
    ]

    accepted: List[dict] = []
    rejects: Counter = Counter()
    tiers: Counter = Counter()
    z_hist: Counter = Counter()
    n_done = 0
    t_run = time.monotonic()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(
            feuilles_dicts,
            str(stage1_zarr),
            args.afv_tiles_dir,
            args.scan_url,
            DEFAULT_L0_CACHE_DIRS,
            str(args.out_dir),
            args.sub_quad,
        ),
    ) as pool:
        # Submit in rolling batches so we stop cleanly once target_windows is reached
        batch_sz = max(workers * 8, 128)
        cursor = 0
        while cursor < len(candidates) and len(accepted) < args.target_windows:
            batch = candidates[cursor : cursor + batch_sz]
            cursor += len(batch)
            futs = [pool.submit(_process_one_window, j) for j in batch]
            for fut in as_completed(futs):
                res = fut.result()
                n_done += 1
                st = res["status"]
                if st == "ok":
                    accepted.append(res)
                    tiers[res["tier"]] += 1
                    z_hist[res["z_slab"]] += 1
                elif st == "exists":
                    accepted.append(res)
                    tiers["resumed"] += 1
                else:
                    rejects[res.get("reason", "unknown")] += 1

            elapsed = time.monotonic() - t_run
            rate = n_done / max(elapsed, 1e-3)
            print(
                f"[harvest] processed={n_done}/{len(candidates)} ({rate:.1f}/s) "
                f"accepted={len(accepted)}/{args.target_windows} "
                f"tiers={dict(tiers)} top_rejects={rejects.most_common(4)}",
                flush=True,
            )

    n_all = build_all_symlinks(args.out_dir)

    # Render QC PNGs for @verifier
    fresh_records = [r for r in accepted if r["status"] == "ok"]
    qc_pngs: List[str] = []
    if fresh_records and args.qc_per_tier > 0:
        print(f"[harvest] Rendering visual 2D slice QC PNGs into {args.out_dir / 'qc_overlays'} ...", flush=True)
        qc_pngs = render_qc_overlays(
            fresh_records,
            stage1_zarr,
            args.out_dir / "qc_overlays",
            max_per_tier=args.qc_per_tier,
        )

    # Summary statistics
    def _q(vals):
        if not vals:
            return {}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "p10": round(float(np.quantile(a, 0.10)), 4),
            "p50": round(float(np.quantile(a, 0.50)), 4),
            "p90": round(float(np.quantile(a, 0.90)), 4),
            "mean": round(float(a.mean()), 4),
        }

    manifest = {
        "scroll": "PHerc0211",
        "run_dir": str(args.run_dir),
        "out_dir": str(args.out_dir),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "workers": workers,
        "feuille_index": idx_summary,
        "n_candidates_evaluated": n_done,
        "n_accepted": len(accepted),
        "n_all_symlinks": n_all,
        "tier_counts": dict(tiers),
        "reject_counts": dict(rejects),
        "z_slab_counts": {f"{k*1280}_{(k+1)*1280}": int(v) for k, v in sorted(z_hist.items())},
        "quality_quantiles": {
            "num_sheets": _q([r["num_sheets"] for r in fresh_records]),
            "n_adj_pairs": _q([r["n_adj_pairs"] for r in fresh_records]),
            "band_med": _q([r["band_med"] for r in fresh_records]),
            "norm_dot_med": _q([r["norm_dot_med"] for r in fresh_records]),
            "covered_band_frac": _q([r["covered_band_frac"] for r in fresh_records]),
            "ignore_core_frac": _q([r["ignore_core_frac"] for r in fresh_records]),
            "ct_on_p50": _q([r["ct_on_p50"] for r in fresh_records]),
            "curv_p90": _q([r["curv_p90"] for r in fresh_records]),
            "afv_sheet_frac": _q([r["afv_sheet_frac"] for r in fresh_records if isinstance(r.get("afv_sheet_frac"), (int, float)) and math.isfinite(r["afv_sheet_frac"])]),
            "afv_hv_pres": _q([r["afv_hv_pres"] for r in fresh_records if isinstance(r.get("afv_hv_pres"), (int, float)) and math.isfinite(r["afv_hv_pres"])]),
            "afv_ortho_med": _q([r["afv_ortho_med"] for r in fresh_records if isinstance(r.get("afv_ortho_med"), (int, float)) and math.isfinite(r["afv_ortho_med"])]),
        },
        "qc_pngs": qc_pngs,
        "windows": fresh_records,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[harvest] COMPLETE in {manifest['elapsed_s']}s: {len(accepted)} windows "
        f"(strict={len(list((args.out_dir/'strict').glob('*.npz')))}, "
        f"medium={len(list((args.out_dir/'medium').glob('*.npz')))}, "
        f"qc_pngs={len(qc_pngs)}) -> {manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
